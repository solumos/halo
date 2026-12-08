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

static inline int encode_o200k_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int has_nfc, int64_t stop_at_len, int has_stop
) {
    int32_t *wp = *wp_ptr;
    int32_t *wp_stop = has_stop ? (out->data + stop_at_len) : NULL;
#ifdef HALO_BPE_BLOCK64
    while (p + 64u <= end && (!has_stop || wp < wp_stop)) {
        size_t blk = p;
        uint64_t upper_m, lower_m, space_m, non_ascii_m;
        bpe_block64_case_space_masks(s + blk, &upper_m, &lower_m, &space_m, &non_ascii_m);
        unsigned safe_end = (non_ascii_m == 0ULL) ? 64u : (unsigned)__builtin_ctzll(non_ascii_m);
        size_t blk_safe = blk + (size_t)safe_end;
        while (p < blk_safe) {
            unsigned off = (unsigned)(p - blk);
            size_t q;
            if ((space_m >> off) & 1ULL) {
                if (off + 1u < safe_end && ((lower_m >> (off + 1u)) & 1ULL)) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                        if (s[q] == '\'') q += match_contraction(s, q, end);
                    } else {
                        break;
                    }
                } else if (off + 2u < safe_end && ((upper_m >> (off + 1u)) & 1ULL) &&
                           !((upper_m >> (off + 2u)) & 1ULL)) {
                    unsigned q_off = off + 2u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 2u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                        if (s[q] == '\'') q += match_contraction(s, q, end);
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_o200k(s, p, end, has_nfc);
                }
            } else if ((lower_m >> off) & 1ULL) {
                uint64_t shifted = lower_m >> off;
                if (shifted != ~0ULL) {
                    unsigned q_off = off + (unsigned)__builtin_ctzll(~shifted);
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                        if (s[q] == '\'') q += match_contraction(s, q, end);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else if ((upper_m >> off) & 1ULL) {
                if (off + 1u < safe_end && !((upper_m >> (off + 1u)) & 1ULL)) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                        if (s[q] == '\'') q += match_contraction(s, q, end);
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_o200k(s, p, end, has_nfc);
                }
            } else if (off + 1u < safe_end && ((space_m >> (off + 1u)) & 1ULL) && ASCII_CLASS[s[p]] == CC_PUNCT) {
                q = p + 1u;
            } else {
                q = next_pretoken_o200k(s, p, end, has_nfc);
            }
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
            if (has_stop) {
                wp_stop = out->data + stop_at_len;
                if (wp >= wp_stop) break;
            }
        }
        if (p < end && (!has_stop || wp < wp_stop)) {
            size_t q = next_pretoken_o200k(s, p, end, has_nfc);
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
            if (has_stop) wp_stop = out->data + stop_at_len;
        }
    }
#endif
    while (p < end && (!has_stop || wp < wp_stop)) {
        size_t q = next_pretoken_o200k(s, p, end, has_nfc);
        if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
        if (has_stop) wp_stop = out->data + stop_at_len;
        p = q;
    }
    *wp_ptr = wp;
    return 0;
}

int bpe_encode_segment_o200k(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc
) {
    size_t p = start;
    if (__builtin_expect(cache != NULL, 1)) {
        if (__builtin_expect(
                stop_at_len < 0 || (!has_nfc && (int64_t)(end - start) <= (stop_at_len - out->len)), 1
            )) {
            if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
            int32_t *wp = out->data + out->len;
            if (encode_o200k_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, 0, 0) != 0) return -1;
            out->len = (int64_t)(wp - out->data);
            return 0;
        }
        int64_t need = stop_at_len - out->len;
        if (need <= 0) return 0;
        int64_t est = (int64_t)(end - start) + 4;
        int64_t resv = (est < need + 128) ? est : (need + 128);
        if (idvec_reserve(out, resv) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (encode_o200k_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, stop_at_len, 1) != 0) return -1;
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
