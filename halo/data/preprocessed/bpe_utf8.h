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

#if defined(HALO_BPE_AVX512BW) || defined(HALO_BPE_AVX2)
#define HALO_BPE_BLOCK64 1

static inline uint64_t bpe_block64_added_lut_mask(const uint8_t *p, const uint8_t *added_lut) {
    uint8_t lo32[32];
    memcpy(lo32, added_lut, 16);
    memcpy(lo32 + 16, added_lut, 16);
    static const uint8_t hi32[32] = {
        1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0
    };
    bpe_v32c lut_lo = bpe_v32_loadu(lo32);
    bpe_v32c lut_hi = bpe_v32_loadu(hi32);
    bpe_v32c mask0f = bpe_v32_splat(0x0F);
    bpe_v32c zero = bpe_v32_splat(0);
    bpe_v32c v0 = bpe_v32_loadu(p);
    bpe_v32c v1 = bpe_v32_loadu(p + 32);
    bpe_v32c m0 = ((__builtin_ia32_pshufb256(lut_lo, v0 & mask0f) &
                    __builtin_ia32_pshufb256(lut_hi, (bpe_v32c)((bpe_v32u)v0 >> 4) & mask0f)) != zero);
    bpe_v32c m1 = ((__builtin_ia32_pshufb256(lut_lo, v1 & mask0f) &
                    __builtin_ia32_pshufb256(lut_hi, (bpe_v32c)((bpe_v32u)v1 >> 4) & mask0f)) != zero);
    return bpe_v32_movemask64(m0, m1);
}

static inline void bpe_block64_alpha_space_masks_scan(
    const uint8_t *p, uint64_t *out_alpha, uint64_t *out_space, uint64_t *out_non_ascii,
    uint64_t *out_add, int scan_mode, uint8_t a0, uint8_t a1, const uint8_t *added_lut
) {
#if defined(HALO_BPE_AVX512BW)
    bpe_v64u v = bpe_v64u_loadu(p);
    bpe_v64s vlim = bpe_v64s_splat(-102);
    bpe_v64s v0 = bpe_v64s_splat(0);
    bpe_v64c vsp = bpe_v64c_splat(' ');
    bpe_v64s sh = (bpe_v64s)((v | bpe_v64u_splat(0x20u)) + bpe_v64u_splat(31u));
    *out_alpha = (uint64_t)__builtin_ia32_pcmpgtb512_mask((bpe_v64c)vlim, (bpe_v64c)sh, (uint64_t)-1);
    *out_space = (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, vsp, (uint64_t)-1);
    *out_non_ascii = (uint64_t)__builtin_ia32_pcmpgtb512_mask((bpe_v64c)v0, (bpe_v64c)v, (uint64_t)-1);
    if (scan_mode == 4) {
        *out_add = bpe_block64_added_lut_mask(p, added_lut);
    } else if (scan_mode >= 2) {
        uint64_t ma = (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, bpe_v64c_splat((char)a0), (uint64_t)-1);
        if (scan_mode >= 3) {
            ma |= (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, bpe_v64c_splat((char)a1), (uint64_t)-1);
        }
        *out_add = ma;
    } else {
        *out_add = 0ULL;
    }
#else
    bpe_v32u v0 = bpe_v32u_loadu(p);
    bpe_v32u v1 = bpe_v32u_loadu(p + 32);
    bpe_v32u v20 = bpe_v32u_splat(0x20u);
    bpe_v32u v31 = bpe_v32u_splat(31u);
    bpe_v32s vlim = bpe_v32s_splat(-102);
    bpe_v32c vsp = bpe_v32_splat(' ');
    *out_alpha = bpe_v32_movemask64(
        (bpe_v32c)((bpe_v32s)((v0 | v20) + v31) < vlim),
        (bpe_v32c)((bpe_v32s)((v1 | v20) + v31) < vlim)
    );
    *out_space = bpe_v32_movemask64((bpe_v32c)v0 == vsp, (bpe_v32c)v1 == vsp);
    *out_non_ascii = bpe_v32_movemask64((bpe_v32c)v0, (bpe_v32c)v1);
    if (scan_mode == 4) {
        *out_add = bpe_block64_added_lut_mask(p, added_lut);
    } else if (scan_mode >= 2) {
        bpe_v32c va0 = bpe_v32_splat((char)a0);
        bpe_v32c c0 = ((bpe_v32c)v0 == va0);
        bpe_v32c c1 = ((bpe_v32c)v1 == va0);
        if (scan_mode >= 3) {
            bpe_v32c va1 = bpe_v32_splat((char)a1);
            c0 = c0 | ((bpe_v32c)v0 == va1);
            c1 = c1 | ((bpe_v32c)v1 == va1);
        }
        *out_add = bpe_v32_movemask64(c0, c1);
    } else {
        *out_add = 0ULL;
    }
#endif
}

static inline void bpe_block64_case_space_masks_scan(
    const uint8_t *p, uint64_t *out_upper, uint64_t *out_lower, uint64_t *out_space, uint64_t *out_non_ascii,
    uint64_t *out_add, int scan_mode, uint8_t a0, uint8_t a1, const uint8_t *added_lut
) {
#if defined(HALO_BPE_AVX512BW)
    bpe_v64u v = bpe_v64u_loadu(p);
    bpe_v64s vlim = bpe_v64s_splat(-102);
    bpe_v64s v0 = bpe_v64s_splat(0);
    bpe_v64c vsp = bpe_v64c_splat(' ');
    bpe_v64s sh_u = (bpe_v64s)(v + bpe_v64u_splat(63u));
    bpe_v64s sh_l = (bpe_v64s)(v + bpe_v64u_splat(31u));
    *out_upper = (uint64_t)__builtin_ia32_pcmpgtb512_mask((bpe_v64c)vlim, (bpe_v64c)sh_u, (uint64_t)-1);
    *out_lower = (uint64_t)__builtin_ia32_pcmpgtb512_mask((bpe_v64c)vlim, (bpe_v64c)sh_l, (uint64_t)-1);
    *out_space = (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, vsp, (uint64_t)-1);
    *out_non_ascii = (uint64_t)__builtin_ia32_pcmpgtb512_mask((bpe_v64c)v0, (bpe_v64c)v, (uint64_t)-1);
    if (scan_mode == 4) {
        *out_add = bpe_block64_added_lut_mask(p, added_lut);
    } else if (scan_mode >= 2) {
        uint64_t ma = (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, bpe_v64c_splat((char)a0), (uint64_t)-1);
        if (scan_mode >= 3) {
            ma |= (uint64_t)__builtin_ia32_pcmpeqb512_mask((bpe_v64c)v, bpe_v64c_splat((char)a1), (uint64_t)-1);
        }
        *out_add = ma;
    } else {
        *out_add = 0ULL;
    }
#else
    bpe_v32u v0 = bpe_v32u_loadu(p);
    bpe_v32u v1 = bpe_v32u_loadu(p + 32);
    bpe_v32u v31 = bpe_v32u_splat(31u);
    bpe_v32u v63 = bpe_v32u_splat(63u);
    bpe_v32s vlim = bpe_v32s_splat(-102);
    bpe_v32c vsp = bpe_v32_splat(' ');
    *out_upper = bpe_v32_movemask64(
        (bpe_v32c)((bpe_v32s)(v0 + v63) < vlim),
        (bpe_v32c)((bpe_v32s)(v1 + v63) < vlim)
    );
    *out_lower = bpe_v32_movemask64(
        (bpe_v32c)((bpe_v32s)(v0 + v31) < vlim),
        (bpe_v32c)((bpe_v32s)(v1 + v31) < vlim)
    );
    *out_space = bpe_v32_movemask64((bpe_v32c)v0 == vsp, (bpe_v32c)v1 == vsp);
    *out_non_ascii = bpe_v32_movemask64((bpe_v32c)v0, (bpe_v32c)v1);
    if (scan_mode == 4) {
        *out_add = bpe_block64_added_lut_mask(p, added_lut);
    } else if (scan_mode >= 2) {
        bpe_v32c va0 = bpe_v32_splat((char)a0);
        bpe_v32c c0 = ((bpe_v32c)v0 == va0);
        bpe_v32c c1 = ((bpe_v32c)v1 == va0);
        if (scan_mode >= 3) {
            bpe_v32c va1 = bpe_v32_splat((char)a1);
            c0 = c0 | ((bpe_v32c)v0 == va1);
            c1 = c1 | ((bpe_v32c)v1 == va1);
        }
        *out_add = bpe_v32_movemask64(c0, c1);
    } else {
        *out_add = 0ULL;
    }
#endif
}

static inline int bpe_block64_check_non_ascii(
    const uint8_t *s, size_t blk, size_t end, uint64_t non_ascii_m, int has_nfc, size_t *out_checked_end
) {
    size_t checked = blk + 64u;
    while (non_ascii_m != 0ULL) {
        unsigned bit = (unsigned)__builtin_ctzll(non_ascii_m);
        size_t clen = 0;
        if (classify_utf8_non_ascii(s, blk + (size_t)bit, end, has_nfc, &clen) == 0u) return 0;
        unsigned next_bit = bit + (unsigned)clen;
        if (next_bit >= 64u) {
            checked = blk + (size_t)next_bit;
            break;
        }
        non_ascii_m &= (~0ULL << next_bit);
    }
    *out_checked_end = checked;
    return 1;
}

static inline int bpe_check_added_triggers_u64(
    const BpeModel *m, const uint8_t *s, size_t base, size_t end, uint64_t m_add
) {
    while (m_add != 0ULL) {
        unsigned bit = (unsigned)__builtin_ctzll(m_add);
        size_t pos = base + (size_t)bit;
        uint8_t b0 = s[pos];
        uint8_t t = m->trig1[b0];
        if ((t & 1u) != 0u) return 1;
        if ((t & 2u) != 0u && pos + 1u < end) {
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[pos + 1u];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 1;
        }
        m_add &= m_add - 1ULL;
    }
    return 0;
}
#endif

static inline int bpe_is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1], curr = s[b], next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
}

static inline int bpe_byte_is_clean(
    const BpeModel *m, const uint8_t *s, size_t pos, size_t end, int check_added, int reject_non_ascii
) {
    uint8_t c = s[pos];
    if (reject_non_ascii && c >= 0x80u) return 0;
    if (check_added && (m->scan_flags[c] & 1u)) {
        uint8_t t = m->trig1[c];
        if ((t & 1u) != 0u) return 0;
        if ((t & 2u) != 0u && pos + 1u < end) {
            uint32_t pair = ((uint32_t)c << 8) | (uint32_t)s[pos + 1u];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 0;
        }
    }
    return 1;
}

static inline int bpe_span_is_clean(
    const BpeModel *m, const uint8_t *s, size_t lo, size_t hi, size_t end, int check_added, int reject_non_ascii
) {
    for (size_t k = lo; k < hi; k++) {
        if (!bpe_byte_is_clean(m, s, k, end, check_added, reject_non_ascii)) return 0;
    }
    return 1;
}

/* ByteLevel variant starting at a UTF-8 codepoint boundary: validates non-ASCII codepoints inline when
 * reject_non_ascii == 0 (matching bpe_scan_document's classify_utf8_non_ascii predicate). */
static inline int bpe_span_is_clean_utf8(
    const BpeModel *m, const uint8_t *s, size_t lo, size_t hi, size_t end,
    int check_added, int reject_non_ascii, int has_nfc
) {
    size_t k = lo;
    while (k < hi) {
        uint8_t c = s[k];
        if (c >= 0x80u) {
            if (reject_non_ascii) return 0;
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, k, end, has_nfc, &clen) == 0u) return 0;
            k += clen;
            continue;
        }
        if (check_added && (m->scan_flags[c] & 1u)) {
            uint8_t t = m->trig1[c];
            if ((t & 1u) != 0u) return 0;
            if ((t & 2u) != 0u && k + 1u < end) {
                uint32_t pair = ((uint32_t)c << 8) | (uint32_t)s[k + 1u];
                if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 0;
            }
        }
        k++;
    }
    return 1;
}

/* On early stop_at_len exit in O200K/Tekken with has_nfc==1, bpe_next_pretoken_o200k_tekken_slow may have
 * scanned past an uppercase run and backtracked to last_a_end upon hitting an NFC_UNSAFE byte. Advance past
 * any CC_UPPER run starting at p so bpe_span_is_clean_utf8 inspects its terminating byte + 2 codepoints. */
static inline size_t bpe_o200k_stop_check_end(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    size_t q = p;
    while (q < end) {
        uint8_t c = s[q];
        if (c < 0x80u) {
            if (c >= 'A' && c <= 'Z') { q++; continue; }
            break;
        }
        size_t clen = 0;
        uint8_t cls = classify_utf8_non_ascii(s, q, end, has_nfc, &clen);
        if (cls == CC_UPPER) { q += clen; continue; }
        break;
    }
    return (q + 5u <= end) ? (q + 5u) : end;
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

/* Shared ByteLevel-BPE and SentencePiece-BPE inline direct-mapped fast-cache (2..8B 1/2-token) and
 * 2-way same-cacheline WordCacheSlot (9..16B 1/2/3-token) emitter. Caller handles wlen == 1 first so wlen >= 2. */
static inline int emit_pretoken_fast_cached(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t q, size_t end,
    IdVec *out, int32_t **wp_ptr
) {
    size_t wlen = q - p;
    int32_t *wp = *wp_ptr;
    if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
        uint64_t a;
        memcpy(&a, s + p, 8);
        uint64_t w0 = bpe_mask_low_bytes(a, wlen);
        const FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
        uint32_t meta = fsl->meta;
        if (__builtin_expect(fsl->k0 == w0 && (meta >> FAST_META_LEN_SHIFT) == (uint32_t)wlen, 1)) {
            /* Callers reserve >= (end - start) ids (or stop_at_len + 16), so wp[1] is strictly in bounds. */
            wp[0] = (int32_t)(meta & FAST_META_VAL0_MASK);
            wp[1] = fsl->val1;
            *wp_ptr = wp + 1u + ((meta >> FAST_META_PAIR_SHIFT) & 1u);
            return 0;
        }
    } else if (__builtin_expect(wlen > 8u && wlen <= 16u && end - p >= 16u, 1)) {
        uint64_t w0, w1;
        memcpy(&w0, s + p, 8);
        memcpy(&w1, s + p + 8, 8);
        w1 = bpe_mask_low_bytes(w1, wlen - 8u);
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        const WordCacheSlot *sl = &cache->slots[(uint32_t)h & WORD_CACHE_SET_MASK];
        /* Ways 0 and 1 share one 64B cache line (sizeof(WordCacheSlot) == 32). */
        if (__builtin_expect(
                sl[0].k0 == w0 && sl[0].k1 == w1 && sl[0].key_len == (uint16_t)wlen &&
                (unsigned)(sl[0].val_len - 1u) <= 2u, 1
            )) {
            wp[0] = sl[0].val0;
            wp[1] = sl[0].val1;
            wp[2] = sl[0].val2;
            *wp_ptr = wp + sl[0].val_len;
            return 0;
        }
        if (sl[1].k0 == w0 && sl[1].k1 == w1 && sl[1].key_len == (uint16_t)wlen &&
            (unsigned)(sl[1].val_len - 1u) <= 2u) {
            wp[0] = sl[1].val0;
            wp[1] = sl[1].val1;
            wp[2] = sl[1].val2;
            *wp_ptr = wp + sl[1].val_len;
            return 0;
        }
    }
    out->len = (int64_t)(wp - out->data);
    if (bpe_encode_word_slow(m, cache, s + p, wlen, end - p, out) != 0) return -1;
    *wp_ptr = out->data + out->len;
    return 0;
}

static inline int emit_pretoken_fast(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t q, size_t end,
    IdVec *out, int32_t **wp_ptr
) {
    if (q - p == 1u) {
        *(*wp_ptr)++ = m->byte_to_id[s[p]];
        return 0;
    }
    return emit_pretoken_fast_cached(m, cache, s, p, q, end, out, wp_ptr);
}

typedef struct {
    uint64_t w0;
    uint64_t w1;
    uint32_t idx;
    uint8_t  kind; /* 0=other/slow, 1=1-byte, 2=fast(2..8B), 3=word(9..16B) */
    uint8_t  wlen;
} PreHashSlot;

static inline __attribute__((always_inline)) void bpe_prehash_prefetch_slot(
    const BpeWorkerCache *cache, const uint8_t *p, size_t wlen, size_t avail, PreHashSlot *slot
) {
    slot->wlen = (uint8_t)wlen;
    if (wlen == 1u) {
        slot->kind = 1u;
    } else if (__builtin_expect(wlen <= 8u && avail >= 8u, 1)) {
        uint64_t a;
        memcpy(&a, p, 8);
        uint64_t w0 = bpe_mask_low_bytes(a, wlen);
        uint32_t idx = fast_cache_index(w0, wlen);
        __builtin_prefetch(&cache->fast[idx], 0, 3);
        slot->w0 = w0;
        slot->idx = idx;
        slot->kind = 2u;
    } else if (__builtin_expect(wlen <= 16u && avail >= 16u, 1)) {
        uint64_t w0, w1;
        memcpy(&w0, p, 8);
        memcpy(&w1, p + 8, 8);
        w1 = bpe_mask_low_bytes(w1, wlen - 8u);
        uint32_t idx = (uint32_t)hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56))
                       & WORD_CACHE_SET_MASK;
        __builtin_prefetch(&cache->slots[idx], 0, 3);
        slot->w0 = w0;
        slot->w1 = w1;
        slot->idx = idx;
        slot->kind = 3u;
    } else {
        slot->kind = 0u;
    }
}

static inline int emit_pretoken_block64(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t blk, size_t end,
    const uint8_t *offs, unsigned n_tok, IdVec *out, int32_t **wp_ptr, int is_sp
) {
    PreHashSlot ring[4];
    unsigned pf_init = n_tok < 4u ? n_tok : 4u;
    for (unsigned i = 0; i < pf_init; i++) {
        size_t p_pf = blk + (size_t)offs[i];
        bpe_prehash_prefetch_slot(cache, s + p_pf, (size_t)(offs[i + 1u] - offs[i]), end - p_pf, &ring[i]);
    }
    int32_t *wp = *wp_ptr;
    for (unsigned i = 0; i < n_tok; i++) {
        PreHashSlot cur = ring[i & 3u];
        if (i + 4u < n_tok) {
            size_t p_pf = blk + (size_t)offs[i + 4u];
            bpe_prehash_prefetch_slot(
                cache, s + p_pf, (size_t)(offs[i + 5u] - offs[i + 4u]), end - p_pf, &ring[i & 3u]
            );
        }
        size_t p = blk + (size_t)offs[i];
        if (__builtin_expect(cur.kind == 2u, 1)) {
            const FastWordSlot *fsl = &cache->fast[cur.idx];
            uint32_t meta = fsl->meta;
            if (__builtin_expect(fsl->k0 == cur.w0 && (meta >> FAST_META_LEN_SHIFT) == (uint32_t)cur.wlen, 1)) {
                wp[0] = (int32_t)(meta & FAST_META_VAL0_MASK);
                wp[1] = fsl->val1;
                wp += 1u + ((meta >> FAST_META_PAIR_SHIFT) & 1u);
                continue;
            }
        } else if (cur.kind == 1u) {
            uint8_t c = s[p];
            *wp++ = is_sp ? ((c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c]) : m->byte_to_id[c];
            continue;
        } else if (cur.kind == 3u) {
            const WordCacheSlot *sl = &cache->slots[cur.idx];
            if (__builtin_expect(
                    sl[0].k0 == cur.w0 && sl[0].k1 == cur.w1 && sl[0].key_len == (uint16_t)cur.wlen &&
                    (unsigned)(sl[0].val_len - 1u) <= 2u, 1
                )) {
                wp[0] = sl[0].val0;
                wp[1] = sl[0].val1;
                wp[2] = sl[0].val2;
                wp += sl[0].val_len;
                continue;
            }
            if (sl[1].k0 == cur.w0 && sl[1].k1 == cur.w1 && sl[1].key_len == (uint16_t)cur.wlen &&
                (unsigned)(sl[1].val_len - 1u) <= 2u) {
                wp[0] = sl[1].val0;
                wp[1] = sl[1].val1;
                wp[2] = sl[1].val2;
                wp += sl[1].val_len;
                continue;
            }
        }
        out->len = (int64_t)(wp - out->data);
        if (bpe_encode_word_slow(m, cache, s + p, (size_t)cur.wlen, end - p, out) != 0) return -1;
        wp = out->data + out->len;
    }
    *wp_ptr = wp;
    return 0;
}

#endif
