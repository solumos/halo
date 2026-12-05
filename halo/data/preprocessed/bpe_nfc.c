/*
 * Unicode 15.0.0 General Category tables (exported for bpe_utf8.h) and inline
 * NFC normalizer (bpe_nfc_normalize_utf8), isolated in a dedicated data TU so
 * bpe_model.c compiles leanly in parallel.
 */
#include "bpe_types.h"
#include "bpe_unicode_table.h"

#if !defined(BPE_NO_NFC)
#include "bpe_nfc_table.h"

#define HANGUL_SBASE  0xAC00u
#define HANGUL_LBASE  0x1100u
#define HANGUL_VBASE  0x1161u
#define HANGUL_TBASE  0x11A7u
#define HANGUL_LCOUNT 19u
#define HANGUL_VCOUNT 21u
#define HANGUL_TCOUNT 28u
#define HANGUL_NCOUNT (HANGUL_VCOUNT * HANGUL_TCOUNT)
#define HANGUL_SCOUNT (HANGUL_LCOUNT * HANGUL_NCOUNT)

static uint8_t nfc_ccc(uint32_t cp) {
    if (cp < 0x0300u) return 0u;
    uint32_t lo = 0u, hi = NFC_CCC_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t k = NFC_CCC[mid] >> 8;
        if (k < cp) lo = mid + 1u;
        else if (k > cp) hi = mid;
        else return (uint8_t)(NFC_CCC[mid] & 0xFFu);
    }
    return 0u;
}

static const NfcDecompEntry *nfc_find_decomp(uint32_t cp) {
    if (cp < 0x00C0u) return NULL;
    uint32_t lo = 0u, hi = NFC_DECOMP_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t k = NFC_DECOMP[mid].cp;
        if (k < cp) lo = mid + 1u;
        else if (k > cp) hi = mid;
        else return &NFC_DECOMP[mid];
    }
    return NULL;
}

static uint32_t nfc_find_compose(uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 21) | (uint64_t)b;
    uint32_t lo = 0u, hi = NFC_COMPOSE_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t k = NFC_COMPOSE[mid].pair;
        if (k < key) lo = mid + 1u;
        else if (k > key) hi = mid;
        else return NFC_COMPOSE[mid].cp;
    }
    return 0u;
}

static void nfc_decompose_cp(uint32_t cp, uint32_t *out, size_t *out_n) {
    if (cp >= HANGUL_SBASE && cp < HANGUL_SBASE + HANGUL_SCOUNT) {
        uint32_t sidx = cp - HANGUL_SBASE;
        out[(*out_n)++] = HANGUL_LBASE + sidx / HANGUL_NCOUNT;
        out[(*out_n)++] = HANGUL_VBASE + (sidx % HANGUL_NCOUNT) / HANGUL_TCOUNT;
        uint32_t t = sidx % HANGUL_TCOUNT;
        if (t != 0u) out[(*out_n)++] = HANGUL_TBASE + t;
        return;
    }
    const NfcDecompEntry *e = nfc_find_decomp(cp);
    if (!e) {
        out[(*out_n)++] = cp;
        return;
    }
    nfc_decompose_cp(e->d0, out, out_n);
    if (e->d1 != 0u) nfc_decompose_cp(e->d1, out, out_n);
}

int bpe_nfc_normalize_utf8(
    const uint8_t *src, size_t len, uint8_t *stack_buf, size_t stack_cap,
    uint8_t **out_buf, size_t *out_len
) {
    *out_buf = stack_buf;
    *out_len = 0;
    if (len == 0) return 0;
    if (len > (SIZE_MAX / 4u) / sizeof(uint32_t)) return -1;

    uint32_t stack_cps[1024];
    size_t max_cps = len * 4u;
    uint32_t *cps = (max_cps <= 1024u) ? stack_cps : (uint32_t *)malloc(max_cps * sizeof(uint32_t));
    if (!cps) return -1;

    /* 1. UTF-8 decode + canonical decomposition (NFD). */
    size_t n = 0, p = 0;
    while (p < len) {
        uint8_t b0 = src[p];
        if (b0 < 0x80u) {
            cps[n++] = (uint32_t)b0;
            p++;
            continue;
        }
        uint32_t cp = 0;
        size_t clen = decode_utf8_cp(src, p, len, &cp);
        if (clen == 0) {
            if (cps != stack_cps) free(cps);
            return -1;
        }
        nfc_decompose_cp(cp, cps, &n);
        p += clen;
    }

    /* 2. Canonical ordering (stable insertion sort over non-starter runs). */
    size_t i = 0;
    while (i < n) {
        if (nfc_ccc(cps[i]) == 0u) { i++; continue; }
        size_t j = i + 1u;
        while (j < n && nfc_ccc(cps[j]) != 0u) {
            uint32_t c = cps[j];
            uint8_t cc = nfc_ccc(c);
            size_t k = j;
            while (k > i && nfc_ccc(cps[k - 1u]) > cc) {
                cps[k] = cps[k - 1u];
                k--;
            }
            cps[k] = c;
            j++;
        }
        i = j;
    }

    /* 3. Canonical composition in place (Hangul L/V/T + NFC_COMPOSE). */
    size_t out_n = 0;
    if (n > 0) {
        out_n = 1u;
        uint8_t last_cc = nfc_ccc(cps[0]);
        size_t starter_idx = (last_cc == 0u) ? 0u : SIZE_MAX;
        for (size_t idx = 1u; idx < n; idx++) {
            uint32_t ch = cps[idx];
            uint8_t ch_cc = nfc_ccc(ch);
            if (starter_idx != SIZE_MAX && (last_cc == 0u || last_cc < ch_cc)) {
                uint32_t st = cps[starter_idx];
                if (st >= HANGUL_LBASE && st < HANGUL_LBASE + HANGUL_LCOUNT &&
                    ch >= HANGUL_VBASE && ch < HANGUL_VBASE + HANGUL_VCOUNT) {
                    cps[starter_idx] =
                        HANGUL_SBASE + ((st - HANGUL_LBASE) * HANGUL_VCOUNT + (ch - HANGUL_VBASE)) * HANGUL_TCOUNT;
                    continue;
                }
                if (st >= HANGUL_SBASE && st < HANGUL_SBASE + HANGUL_SCOUNT &&
                    ((st - HANGUL_SBASE) % HANGUL_TCOUNT) == 0u &&
                    ch > HANGUL_TBASE && ch < HANGUL_TBASE + HANGUL_TCOUNT) {
                    cps[starter_idx] = st + (ch - HANGUL_TBASE);
                    continue;
                }
                uint32_t comp = nfc_find_compose(st, ch);
                if (comp != 0u) {
                    cps[starter_idx] = comp;
                    continue;
                }
            }
            if (ch_cc == 0u) starter_idx = out_n;
            cps[out_n++] = ch;
            last_cc = ch_cc;
        }
    }

    /* 4. Encode NFC codepoints back to UTF-8. */
    size_t max_bytes = out_n * 4u;
    uint8_t *dst = (max_bytes <= stack_cap) ? stack_buf : (uint8_t *)malloc(max_bytes ? max_bytes : 1u);
    if (!dst) {
        if (cps != stack_cps) free(cps);
        return -1;
    }
    size_t w = 0;
    for (size_t idx = 0; idx < out_n; idx++) {
        w += bpe_encode_utf8(cps[idx], dst + w);
    }
    if (cps != stack_cps) free(cps);
    *out_buf = dst;
    *out_len = w;
    return 0;
}
#endif
