/*
 * Shared ByteLevel-BPE UTF-8 character classifier, contraction matcher, and cached word emitter
 * used by bpe_encode_qwen.c and bpe_encode.c.
 */
#ifndef HALO_BPE_UTF8_H
#define HALO_BPE_UTF8_H

#include "bpe_cache.h"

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

static inline int encode_word(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
    if (wlen == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->byte_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen <= 16u, 1)) {
        uint64_t w0, w1;
        load_short_key16(word, wlen, avail, &w0, &w1);
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        uint32_t h32 = (uint32_t)(h >> 32) | 1u;
        uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
        if (__builtin_expect(cache != NULL, 1)) {
            if (wlen <= 8u) {
                const FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
                if (fsl->k0 == w0 && fsl->key_len == (uint32_t)wlen) {
                    if (idvec_reserve(out, 1) != 0) return -1;
                    out->data[out->len++] = fsl->val;
                    return 0;
                }
            }
            for (int probe = 0; probe < 4; probe++) {
                const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
                if (sl->hash32 == 0u) break;
                if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                    if (wlen <= 8u && sl->val_len == 1u) fast_cache_put(cache, w0, wlen, sl->val0);
                    return emit_cache_slot(cache, sl, out);
                }
            }
        }
        int32_t syms[16];
        int n = 0;
        if (m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (vocab_seg_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                syms[0] = direct_id;
                n = 1;
            }
        }
        if (n == 0) {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
        if (idvec_reserve(out, (int64_t)n) != 0) return -1;
        memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
        out->len += (int64_t)n;
        if (cache != NULL) {
            if (wlen <= 8u && n == 1) fast_cache_put(cache, w0, wlen, syms[0]);
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
        return 0;
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        if (m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (vocab_seg_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                if (idvec_reserve(out, 1) != 0) return -1;
                out->data[out->len++] = direct_id;
                return 0;
            }
        }
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
        int rc = bpe_merge_long_ids(m, init_ids, wlen, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
    if (cache != NULL) {
        for (int probe = 0; probe < 4; probe++) {
            const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
            if (sl->hash32 == 0u) break;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    if (m->ignore_merges && m->direct_vocab != NULL) {
        int32_t direct_id = -1;
        if (vocab_seg_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
        n = bpe_merge_stack_ids(m, syms, (int)wlen);
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}

static inline int emit_pretoken_fast(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t q, size_t end,
    IdVec *out, int32_t **wp_ptr
) {
    size_t wlen = q - p;
    int32_t *wp = *wp_ptr;
    if (wlen == 1u) {
        *wp++ = m->byte_to_id[s[p]];
        *wp_ptr = wp;
        return 0;
    }
    if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
        uint64_t a;
        memcpy(&a, s + p, 8);
        uint64_t w0 = a & FAST_LEN_MASK[wlen];
        const FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
        if (__builtin_expect(fsl->k0 == w0 && fsl->key_len == (uint32_t)wlen, 1)) {
            *wp++ = fsl->val;
            *wp_ptr = wp;
            return 0;
        }
    }
    out->len = (int64_t)(wp - out->data);
    if (encode_word(m, cache, s + p, wlen, end - p, out) != 0) return -1;
    *wp_ptr = out->data + out->len;
    return 0;
}

#endif
