/*
 * Shared ByteLevel-BPE and SentencePiece-BPE UTF-8 classifier, contraction matcher, and fast-path
 * word emitter used by bpe_encode_qwen.c, bpe_encode.c, bpe_encode_tekken.c, bpe_encode_sp.c,
 * bpe_scan.c, and bpe_doc.c.
 */
#ifndef HALO_BPE_UTF8_H
#define HALO_BPE_UTF8_H

#include "bpe_types.h"

#define CC_UPPER        1u
#define CC_LOWER        2u
#define CC_DIGIT        4u
#define CC_SPACE        8u
#define CC_NL           16u
#define CC_OTHER_LETTER 32u
#define CC_MARK         64u
#define CC_PUNCT        128u
#define CC_LETTER       (CC_UPPER | CC_LOWER | CC_OTHER_LETTER)
#define CC_ALNUM        (CC_LETTER | CC_DIGIT)
#define CC_NON_WS_ALNUM (CC_MARK | CC_PUNCT)

static const uint8_t ASCII_CLASS[128] = {
    /* 0x00..0x07 */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x08..0x0F */ CC_PUNCT, CC_SPACE, CC_SPACE | CC_NL, CC_SPACE, CC_SPACE, CC_SPACE | CC_NL, CC_PUNCT, CC_PUNCT,
    /* 0x10..0x17 */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x18..0x1F */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x20..0x27 */ CC_SPACE, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x28..0x2F */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x30..0x37 */ CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT,
    /* 0x38..0x3F */ CC_DIGIT, CC_DIGIT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x40..0x47 */ CC_PUNCT, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x48..0x4F */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x50..0x57 */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x58..0x5F */ CC_UPPER, CC_UPPER, CC_UPPER, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x60..0x67 */ CC_PUNCT, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x68..0x6F */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x70..0x77 */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x78..0x7F */ CC_LOWER, CC_LOWER, CC_LOWER, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
};

static const uint8_t NIBBLE_TO_CC[8] = {
    0u, CC_UPPER, CC_LOWER, CC_OTHER_LETTER, CC_MARK, CC_DIGIT, CC_SPACE, CC_PUNCT
};

static inline uint8_t classify_utf8_non_ascii(
    const uint8_t *s, size_t p, size_t end, int has_nfc, size_t *out_len
) {
    uint32_t cp = 0;
    size_t clen = decode_utf8_cp(s, p, end, &cp);
    if (clen == 0) return 0;
    uint8_t page = UNI_STAGE1[cp >> 8];
    uint8_t packed = UNI_STAGE2[((size_t)page << 7) + ((cp & 0xFFu) >> 1)];
    uint8_t nib = (cp & 1u) ? (packed >> 4) : (packed & 0x0Fu);
    uint8_t cls_idx = nib & 7u;
    if (cls_idx == 0u) return 0;
    if (has_nfc && (nib & 8u) != 0u) return 0;
    *out_len = clen;
    return NIBBLE_TO_CC[cls_idx];
}

static inline size_t decode_cls(const uint8_t *s, size_t p, size_t end, int has_nfc, uint8_t *out_cls) {
    uint8_t b0 = s[p];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        *out_cls = ASCII_CLASS[b0];
        return 1;
    }
    size_t clen = 1;
    *out_cls = classify_utf8_non_ascii(s, p, end, has_nfc, &clen);
    return clen;
}

static inline uint8_t tolower_ascii(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }

static inline size_t scan_ascii_alpha(const uint8_t *s, size_t q, size_t end) {
#ifdef HALO_BPE_SSE2
    const bpe_v16u v20 = bpe_v16u_splat(0x20u);
    const bpe_v16u v31 = bpe_v16u_splat(31u);
    const bpe_v16s vlim = bpe_v16s_splat(-102);
    while (q + 16 <= end) {
        bpe_v16u v;
        memcpy(&v, s + q, 16);
        bpe_v16s shifted = (bpe_v16s)((v | v20) + v31);
        bpe_v16c cmp = (bpe_v16c)(shifted < vlim);
        unsigned non_alpha = bpe_v16_movemask(cmp) ^ 0xFFFFu;
        if (__builtin_expect(non_alpha != 0u, 1)) return q + (size_t)__builtin_ctz(non_alpha);
        q += 16;
    }
#endif
    while (q < end && is_ascii_letter(s[q])) q++;
    return q;
}

static inline size_t scan_ascii_lower(const uint8_t *s, size_t q, size_t end) {
#ifdef HALO_BPE_SSE2
    const bpe_v16u v31 = bpe_v16u_splat(31u);
    const bpe_v16s vlim = bpe_v16s_splat(-102);
    while (q + 16 <= end) {
        bpe_v16u v;
        memcpy(&v, s + q, 16);
        bpe_v16s shifted = (bpe_v16s)(v + v31);
        bpe_v16c cmp = (bpe_v16c)(shifted < vlim);
        unsigned non_lower = bpe_v16_movemask(cmp) ^ 0xFFFFu;
        if (__builtin_expect(non_lower != 0u, 1)) return q + (size_t)__builtin_ctz(non_lower);
        q += 16;
    }
#endif
    while (q < end && (unsigned)(s[q] - 'a') <= 25u) q++;
    return q;
}

static inline size_t scan_ascii_upper(const uint8_t *s, size_t q, size_t end) {
#ifdef HALO_BPE_SSE2
    const bpe_v16u v63 = bpe_v16u_splat(63u);
    const bpe_v16s vlim = bpe_v16s_splat(-102);
    while (q + 16 <= end) {
        bpe_v16u v;
        memcpy(&v, s + q, 16);
        bpe_v16s shifted = (bpe_v16s)(v + v63);
        bpe_v16c cmp = (bpe_v16c)(shifted < vlim);
        unsigned non_upper = bpe_v16_movemask(cmp) ^ 0xFFFFu;
        if (__builtin_expect(non_upper != 0u, 1)) return q + (size_t)__builtin_ctz(non_upper);
        q += 16;
    }
#endif
    while (q < end && (unsigned)(s[q] - 'A') <= 25u) q++;
    return q;
}

static inline size_t match_contraction(const uint8_t *s, size_t p, size_t end) {
    if (p + 1 >= end || s[p] != '\'') return 0;
    uint8_t c1 = tolower_ascii(s[p + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 2 < end) {
        if (s[p + 1] == 0xC5u && s[p + 2] == 0xBFu) return 3; /* U+017F long s case-folds to 's' */
        uint8_t c2 = tolower_ascii(s[p + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

/* Shared ByteLevel-BPE and SentencePiece-BPE 4-way same-cache-line fast-cache (2..8B 1/2-token) and
 * 2-way same-cache-line WordCacheSlot (9..16B 1/2/3-token) lookahead emitter. */
typedef struct {
    size_t   p;
    size_t   q;
    uint64_t w0;
    uint64_t w1;
    uint32_t idx;
    uint8_t  kind; /* 0=1B, 1=fast4(2..8B), 2=slots2(9..16B), 3=slow, 4=2B ASCII ascii_pair */
} PretokLookahead8;

static inline void pretok8_fill_one(
    const BpeModel *m, const BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t q, size_t end,
    int use_ascii_pair, PretokLookahead8 *dst
) {
    size_t wlen = q - p;
    dst->p = p;
    dst->q = q;
    if (wlen == 1u) {
        dst->kind = 0u;
    } else if (wlen == 2u && use_ascii_pair && ((s[p] | s[p + 1]) < 0x80u)) {
        uint32_t idx = ((uint32_t)s[p] << 7) | (uint32_t)s[p + 1];
        dst->idx = idx;
        dst->kind = 4u;
        __builtin_prefetch(&m->ascii_pair[idx], 0, 3);
    } else if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
        uint64_t a;
        memcpy(&a, s + p, 8);
        uint64_t w0 = a & FAST_LEN_MASK[wlen];
        uint32_t idx = fast_cache_index(w0, wlen);
        dst->w0 = w0;
        dst->idx = idx;
        dst->kind = 1u;
        __builtin_prefetch(&cache->fast[idx], 0, 3);
    } else if (__builtin_expect(wlen <= 16u && end - p >= 16u, 1)) {
        uint64_t w0, w1;
        memcpy(&w0, s + p, 8);
        memcpy(&w1, s + p + 8, 8);
        w1 &= FAST_LEN_MASK[wlen - 8u];
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        uint32_t idx = (uint32_t)h & WORD_CACHE_SET_MASK;
        dst->w0 = w0;
        dst->w1 = w1;
        dst->idx = idx;
        dst->kind = 2u;
        __builtin_prefetch(&cache->slots[idx], 0, 3);
    } else {
        dst->kind = 3u;
    }
}

static inline int pretok8_emit_batch(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t end,
    const PretokLookahead8 *batch, int n, int is_sp, int64_t stop_at_len,
    IdVec *out, int32_t **wp_ptr, int32_t **wp_end_ptr, int *stopped
) {
    int32_t *wp = *wp_ptr;
    int32_t *wp_end = *wp_end_ptr;
    if (__builtin_expect((wp_end - wp) < 32, 0)) {
        out->len = (int64_t)(wp - out->data);
        if (idvec_reserve(out, 256) != 0) return -1;
        wp = out->data + out->len;
        wp_end = out->data + out->cap;
    }
    for (int k = 0; k < n; k++) {
        if (__builtin_expect(stop_at_len >= 0 && (int64_t)(wp - out->data) >= stop_at_len, 0)) {
            *stopped = 1;
            break;
        }
        uint8_t kind = batch[k].kind;
        size_t bp = batch[k].p;
        size_t wlen = batch[k].q - bp;
        if (__builtin_expect(kind == 1u, 1)) {
            const FastWordSlot *set = &cache->fast[batch[k].idx];
            uint64_t w0 = batch[k].w0;
            uint32_t want_len = (uint32_t)wlen;
            unsigned eq =
                (unsigned)((set[0].k0 == w0) & ((set[0].meta >> FAST_META_LEN_SHIFT) == want_len))
                | ((unsigned)((set[1].k0 == w0) & ((set[1].meta >> FAST_META_LEN_SHIFT) == want_len)) << 1)
                | ((unsigned)((set[2].k0 == w0) & ((set[2].meta >> FAST_META_LEN_SHIFT) == want_len)) << 2)
                | ((unsigned)((set[3].k0 == w0) & ((set[3].meta >> FAST_META_LEN_SHIFT) == want_len)) << 3);
            if (__builtin_expect(eq != 0u, 1)) {
                const FastWordSlot *h = &set[__builtin_ctz(eq)];
                uint32_t meta = h->meta;
                wp[0] = (int32_t)(meta & FAST_META_VAL0_MASK);
                wp[1] = h->val1;
                wp += 1u + ((meta >> FAST_META_PAIR_SHIFT) & 1u);
                continue;
            }
        } else if (kind == 0u) {
            uint8_t c = s[bp];
            *wp++ = is_sp ? (c < 0x80u ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c]) : m->byte_to_id[c];
            continue;
        } else if (kind == 4u) {
            AsciiPairMerge ap = m->ascii_pair[batch[k].idx];
            if (ap.rank != UINT32_MAX) {
                *wp++ = ap.merged;
            } else {
                const int32_t *lut = is_sp ? m->sp_ascii_to_id : m->byte_to_id;
                wp[0] = lut[s[bp]];
                wp[1] = lut[s[bp + 1]];
                wp += 2;
            }
            continue;
        } else if (kind == 2u) {
            const WordCacheSlot *sl = &cache->slots[batch[k].idx];
            uint64_t w0 = batch[k].w0;
            uint64_t w1 = batch[k].w1;
            uint16_t wl16 = (uint16_t)wlen;
            unsigned eq2 =
                (unsigned)((sl[0].k0 == w0) & (sl[0].k1 == w1) & (sl[0].key_len == wl16) & ((unsigned)(sl[0].val_len - 1u) <= 2u))
                | ((unsigned)((sl[1].k0 == w0) & (sl[1].k1 == w1) & (sl[1].key_len == wl16) & ((unsigned)(sl[1].val_len - 1u) <= 2u)) << 1);
            if (__builtin_expect(eq2 != 0u, 1)) {
                const WordCacheSlot *h = &sl[(eq2 & 1u) ? 0 : 1];
                wp[0] = h->val0;
                wp[1] = h->val1;
                wp[2] = h->val2;
                wp += h->val_len;
                continue;
            }
        }
        out->len = (int64_t)(wp - out->data);
        if (bpe_encode_word_slow(m, cache, s + bp, wlen, end - bp, out) != 0) return -1;
        wp = out->data + out->len;
        wp_end = out->data + out->cap;
        if (__builtin_expect((wp_end - wp) < 32 && k + 1 < n, 0)) {
            if (idvec_reserve(out, 256) != 0) return -1;
            wp = out->data + out->len;
            wp_end = out->data + out->cap;
        }
    }
    *wp_ptr = wp;
    *wp_end_ptr = wp_end;
    return 0;
}

#endif
