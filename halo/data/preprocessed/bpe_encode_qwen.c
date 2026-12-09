/*
 * Qwen3 / Llama-3 UTF-8 pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline int encode_qwen_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len, int has_nfc, int max_digits
) {
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    while (p + 64u <= end && (int64_t)(wp - out->data) < stop_at_len) {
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
                } else if (off + 1u < safe_end && (unsigned)(s[p + 1u] - '0') <= 9u) {
                    q = p + 1u;
                } else {
                    q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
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
                } else if (c0 == '\n') {
                    size_t qn = p + 1u;
                    while (qn < blk_safe && s[qn] == '\n') qn++;
                    if (qn < blk_safe && !(ASCII_CLASS[s[qn]] & CC_SPACE)) {
                        q = qn;
                    } else {
                        q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                    }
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
                        q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                    }
                } else {
                    q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
                }
            }
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
        if (p < blk + 64u && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
    }
#endif
    while (p < end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
        if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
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
        int64_t eff_stop;
        int64_t resv;
        if (stop_at_len < 0) {
            eff_stop = INT64_MAX;
            resv = (int64_t)(end - start) + 4;
        } else {
            int64_t need = stop_at_len - out->len;
            if (need <= 0) return 0;
            eff_stop = stop_at_len;
            int64_t est = (int64_t)(end - start) + 4;
            resv = (est < need + 128) ? est : (need + 128);
        }
        if (idvec_reserve(out, resv) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (encode_qwen_fast_loop(m, cache, s, p, end, out, &wp, eff_stop, has_nfc, max_digits) != 0) return -1;
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = bpe_next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
