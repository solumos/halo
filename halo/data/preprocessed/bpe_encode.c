/*
 * O200K ByteLevel-BPE pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t scan_ascii_ws_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
    while (q < end) {
        uint8_t b = s[q];
        if (b >= 0x80u) {
            return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 1, 3, has_nfc);
        }
        uint8_t cls = ASCII_CLASS[b];
        if (!(cls & CC_SPACE)) break;
        if (cls & CC_NL) last_nl_end = q + 1;
        prev_q = q;
        q++;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    return (count > 1) ? prev_q : q;
}

static inline size_t next_pretoken_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    uint8_t c0 = s[p];
    if (__builtin_expect(c0 == ' ', 1)) {
        if (__builtin_expect(p + 1 < end, 1)) {
            uint8_t c1 = s[p + 1];
            if (__builtin_expect(is_ascii_letter(c1), 1)) {
                size_t q = p + 2;
                if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                    q = scan_ascii_upper(s, q + 1, end);
                }
                q = scan_ascii_lower(s, q, end);
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                    return q;
                }
            } else if ((unsigned)(c1 - '0') <= 9u) {
                return p + 1;
            } else if (c1 < 0x80u) {
                uint8_t cl1 = ASCII_CLASS[c1];
                if (cl1 == CC_PUNCT) {
                    size_t q = p + 2;
                    while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                    if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                        return q;
                    }
                } else if (cl1 & CC_SPACE) {
                    return scan_ascii_ws_o200k(s, p, end, has_nfc);
                }
            }
        } else {
            return p + 1;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q = p + 1;
        if (__builtin_expect(c0 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
            q = scan_ascii_upper(s, q + 1, end);
        }
        q = scan_ascii_lower(s, q, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
            if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
            return q;
        }
    } else if (c0 < 0x80u) {
        uint8_t cl0 = ASCII_CLASS[c0];
        if (cl0 == CC_PUNCT) {
            if (p + 1 < end) {
                uint8_t c1 = s[p + 1];
                if (is_ascii_letter(c1)) {
                    size_t q = p + 2;
                    if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                        q = scan_ascii_upper(s, q + 1, end);
                    }
                    q = scan_ascii_lower(s, q, end);
                    if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                        if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                        return q;
                    }
                } else if (c1 == ' ') {
                    return p + 1;
                } else if (c1 < 0x80u) {
                    uint8_t cl1 = ASCII_CLASS[c1];
                    if (cl1 == CC_PUNCT) {
                        size_t q = p + 2;
                        while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                            while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                            return q;
                        }
                    } else if (c1 == '\n' || c1 == '\r') {
                        size_t q = p + 2;
                        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                        return q;
                    } else {
                        return p + 1;
                    }
                }
            } else {
                return p + 1;
            }
        } else if (cl0 == CC_DIGIT) {
            size_t q = p + 1;
            int taken = 1;
            while (taken < 3 && q < end && (unsigned)(s[q] - '0') <= 9u) { q++; taken++; }
            if (__builtin_expect(taken == 3 || q >= end || s[q] < 0x80u, 1)) return q;
        } else if (c0 == '\n') {
            size_t q = p + 1;
            while (q < end && s[q] == '\n') q++;
            if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
            if (s[q] < 0x80u) return scan_ascii_ws_o200k(s, p, end, has_nfc);
        } else if (cl0 & CC_SPACE) {
            /* Non-newline ASCII whitespace (\t, \v, \f) attaches to a following ASCII letter per [^\r\n\p{L}\p{N}]?\p{L}+. */
            if (!(cl0 & CC_NL) && p + 1 < end && is_ascii_letter(s[p + 1])) {
                uint8_t c1 = s[p + 1];
                size_t q = p + 2;
                if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                    q = scan_ascii_upper(s, q + 1, end);
                }
                q = scan_ascii_lower(s, q, end);
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                    return q;
                }
            } else if ((cl0 & CC_NL) || p + 1 >= end || s[p + 1] < 0x80u) {
                return scan_ascii_ws_o200k(s, p, end, has_nfc);
            }
        }
    }
    return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 1, 3, has_nfc);
}

typedef struct {
    size_t p;
    size_t q;
    uint64_t w0;
    uint64_t w1;
    uint32_t idx;
    uint8_t kind;
} PretokLookahead8;

int bpe_encode_segment_o200k(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc
) {
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        PretokLookahead8 batch[8];
        while (p < end) {
            int n = 0;
            for (; n < 8 && p < end; n++) {
                size_t q = next_pretoken_o200k(s, p, end, has_nfc);
                size_t wlen = q - p;
                batch[n].p = p;
                batch[n].q = q;
                if (wlen == 1u) {
                    batch[n].kind = 0u;
                } else if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
                    uint64_t a;
                    memcpy(&a, s + p, 8);
                    uint64_t w0 = a & FAST_LEN_MASK[wlen];
                    uint32_t idx = fast_cache_index(w0, wlen);
                    batch[n].w0 = w0;
                    batch[n].idx = idx;
                    batch[n].kind = 1u;
                    __builtin_prefetch(&cache->fast[idx], 0, 3);
                } else if (__builtin_expect(wlen <= 16u && end - p >= 16u, 1)) {
                    uint64_t w0, w1;
                    memcpy(&w0, s + p, 8);
                    memcpy(&w1, s + p + 8, 8);
                    w1 &= FAST_LEN_MASK[wlen - 8u];
                    uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
                    uint32_t idx = (uint32_t)h & WORD_CACHE_SET_MASK;
                    batch[n].w0 = w0;
                    batch[n].w1 = w1;
                    batch[n].idx = idx;
                    batch[n].kind = 2u;
                    __builtin_prefetch(&cache->slots[idx], 0, 3);
                } else {
                    batch[n].kind = 3u;
                }
                p = q;
            }
            for (int k = 0; k < n; k++) {
                uint8_t kind = batch[k].kind;
                size_t bp = batch[k].p;
                size_t wlen = batch[k].q - bp;
                if (kind == 0u) {
                    *wp++ = m->byte_to_id[s[bp]];
                    continue;
                }
                if (kind == 1u) {
                    const FastWordSlot *fsl = &cache->fast[batch[k].idx];
                    uint32_t meta = fsl->meta;
                    if (__builtin_expect(fsl->k0 == batch[k].w0 && (meta >> FAST_META_LEN_SHIFT) == (uint32_t)wlen, 1)) {
                        wp[0] = (int32_t)(meta & FAST_META_VAL0_MASK);
                        wp[1] = fsl->val1;
                        wp += 1u + ((meta >> FAST_META_PAIR_SHIFT) & 1u);
                        continue;
                    }
                } else if (kind == 2u) {
                    const WordCacheSlot *sl = &cache->slots[batch[k].idx];
                    if (__builtin_expect(
                            sl->k0 == batch[k].w0 && sl->k1 == batch[k].w1 && sl->key_len == (uint16_t)wlen &&
                            (unsigned)(sl->val_len - 1u) <= 2u, 1
                        )) {
                        wp[0] = sl->val0;
                        wp[1] = sl->val1;
                        wp[2] = sl->val2;
                        wp += sl->val_len;
                        continue;
                    }
                    const WordCacheSlot *sl1 = sl + 1;
                    if (__builtin_expect(
                            sl1->k0 == batch[k].w0 && sl1->k1 == batch[k].w1 && sl1->key_len == (uint16_t)wlen &&
                            (unsigned)(sl1->val_len - 1u) <= 2u, 1
                        )) {
                        wp[0] = sl1->val0;
                        wp[1] = sl1->val1;
                        wp[2] = sl1->val2;
                        wp += sl1->val_len;
                        continue;
                    }
                }
                out->len = (int64_t)(wp - out->data);
                if (bpe_encode_word_slow(m, cache, s + bp, wlen, end - bp, out) != 0) return -1;
                wp = out->data + out->len;
            }
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_o200k(s, p, end, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
