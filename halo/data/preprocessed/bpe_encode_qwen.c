/*
 * Qwen3 / Llama-3 UTF-8 pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t next_pretoken_qwen3_llama3(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if (c0 == ' ' && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        } else if ((unsigned)(c1 - '0') <= 9u) {
            return p + 1;
        } else if (c1 < 0x80u && ASCII_CLASS[c1] == CC_PUNCT) {
            size_t q = p + 2;
            while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            }
        }
    } else if (is_ascii_letter(c0)) {
        size_t q = scan_ascii_alpha(s, p + 1, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
    } else if ((unsigned)(c0 - '0') <= 9u) {
        if (max_digits == 1) return p + 1;
        size_t q = p + 1;
        int taken = 1;
        while (taken < max_digits && q < end && (unsigned)(s[q] - '0') <= 9u) { q++; taken++; }
        if (__builtin_expect(taken == max_digits || q >= end || s[q] < 0x80u, 1)) return q;
    } else if (c0 < 0x80u && c0 != '\'' && ASCII_CLASS[c0] == CC_PUNCT) {
        if (p + 1 >= end || s[p + 1] == ' ') return p + 1;
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        } else if (c1 < 0x80u) {
            if (ASCII_CLASS[c1] == CC_PUNCT) {
                size_t q = p + 2;
                while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                    return q;
                }
            } else if (c1 == '\n' || c1 == '\r') {
                size_t q = p + 2;
                while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            } else {
                return p + 1;
            }
        }
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    } else if (c0 == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    return bpe_next_pretoken_qwen3_llama3_slow(s, p, end, max_digits, has_nfc);
}

static inline int encode_qwen_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int has_nfc, int max_digits, int64_t stop_at_len, int has_stop
) {
    int32_t *wp = *wp_ptr;
    int32_t *wp_stop = has_stop ? (out->data + stop_at_len) : NULL;
#ifdef HALO_BPE_BLOCK64
    while (p + 64u <= end && (!has_stop || wp < wp_stop)) {
        size_t blk = p;
        uint64_t alpha_m, space_m, non_ascii_m;
        bpe_block64_alpha_space_masks(s + blk, &alpha_m, &space_m, &non_ascii_m);
        unsigned safe_end = (non_ascii_m == 0ULL) ? 64u : (unsigned)__builtin_ctzll(non_ascii_m);
        size_t blk_safe = blk + (size_t)safe_end;
        while (p < blk_safe) {
            unsigned off = (unsigned)(p - blk);
            size_t q;
            if ((space_m >> off) & 1ULL) {
                if (off + 1u < safe_end && ((alpha_m >> (off + 1u)) & 1ULL)) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(alpha_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                }
            } else if ((alpha_m >> off) & 1ULL) {
                uint64_t shifted = alpha_m >> off;
                if (shifted != ~0ULL) {
                    unsigned q_off = off + (unsigned)__builtin_ctzll(~shifted);
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                uint8_t c0 = s[p];
                if (max_digits == 1 && (unsigned)(c0 - '0') <= 9u) {
                    q = p + 1u;
                } else if (c0 != '\'' && ASCII_CLASS[c0] == CC_PUNCT && off + 1u < safe_end) {
                    if ((space_m >> (off + 1u)) & 1ULL) {
                        q = p + 1u;
                    } else if ((alpha_m >> (off + 1u)) & 1ULL) {
                        unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(alpha_m >> (off + 1u)));
                        if (q_off < safe_end) {
                            q = blk + (size_t)q_off;
                        } else {
                            break;
                        }
                    } else {
                        q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                    }
                } else {
                    q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                }
            }
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
            if (has_stop) {
                wp_stop = out->data + stop_at_len;
                if (wp >= wp_stop) break;
            }
        }
        if (p < end && (!has_stop || wp < wp_stop)) {
            size_t q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
            if (has_stop) wp_stop = out->data + stop_at_len;
        }
    }
#endif
    while (p < end && (!has_stop || wp < wp_stop)) {
        size_t q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
        if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
        if (has_stop) wp_stop = out->data + stop_at_len;
        p = q;
    }
    *wp_ptr = wp;
    return 0;
}

int bpe_encode_segment_qwen3_llama3(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int max_digits
) {
    size_t p = start;
    if (__builtin_expect(cache != NULL, 1)) {
        if (__builtin_expect(
                stop_at_len < 0 || (!has_nfc && (int64_t)(end - start) <= (stop_at_len - out->len)), 1
            )) {
            if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
            int32_t *wp = out->data + out->len;
            if (max_digits == 1) {
                if (encode_qwen_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, 1, 0, 0) != 0) return -1;
            } else {
                if (encode_qwen_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, 3, 0, 0) != 0) return -1;
            }
            out->len = (int64_t)(wp - out->data);
            return 0;
        }
        int64_t need = stop_at_len - out->len;
        if (need <= 0) return 0;
        int64_t est = (int64_t)(end - start) + 4;
        int64_t resv = (est < need + 128) ? est : (need + 128);
        if (idvec_reserve(out, resv) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (max_digits == 1) {
            if (encode_qwen_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, 1, stop_at_len, 1) != 0) return -1;
        } else {
            if (encode_qwen_fast_loop(m, cache, s, p, end, out, &wp, has_nfc, 3, stop_at_len, 1) != 0) return -1;
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
