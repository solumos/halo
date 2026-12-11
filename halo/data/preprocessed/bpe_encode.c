/*
 * O200K ByteLevel-BPE pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline int encode_o200k_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len, int has_nfc
) {
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    while (p + 64u <= end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t blk = p;
        uint64_t upper_m, lower_m, space_m, non_ascii_m;
        bpe_block64_case_space_masks(s + blk, &upper_m, &lower_m, &space_m, &non_ascii_m);
        unsigned safe_end = (non_ascii_m == 0ULL) ? 64u : (unsigned)__builtin_ctzll(non_ascii_m);
        uint64_t inv_lower = bpe_mask_low_bits(~lower_m, safe_end);
        uint64_t inv_upper = bpe_mask_low_bits(~upper_m, safe_end);
        size_t blk_safe = blk + (size_t)safe_end;
        while (p < blk_safe) {
            unsigned off = (unsigned)(p - blk);
            size_t q;
            int check_apos = 0;
            if ((space_m >> off) & 1ULL) {
                if (off + 1u < safe_end && ((lower_m >> (off + 1u)) & 1ULL)) {
                    uint64_t rem = inv_lower >> (off + 1u);
                    if (!rem) break;
                    q = blk + (size_t)(off + 1u + (unsigned)__builtin_ctzll(rem));
                    check_apos = 1;
                } else if (off + 1u < safe_end && ((upper_m >> (off + 1u)) & 1ULL)) {
                    uint64_t rem_u = inv_upper >> (off + 1u);
                    if (!rem_u) break;
                    unsigned u_end = off + 1u + (unsigned)__builtin_ctzll(rem_u);
                    uint64_t rem_l = inv_lower >> u_end;
                    if (!rem_l) break;
                    q = blk + (size_t)(u_end + (unsigned)__builtin_ctzll(rem_l));
                    check_apos = 1;
                } else if (off + 1u < safe_end && (unsigned)(s[p + 1u] - '0') <= 9u) {
                    q = p + 1u;
                } else {
                    q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
                }
            } else if ((lower_m >> off) & 1ULL) {
                uint64_t rem = inv_lower >> off;
                if (!rem) break;
                q = blk + (size_t)(off + (unsigned)__builtin_ctzll(rem));
                check_apos = 1;
            } else if ((upper_m >> off) & 1ULL) {
                uint64_t rem_u = inv_upper >> off;
                if (!rem_u) break;
                unsigned u_end = off + (unsigned)__builtin_ctzll(rem_u);
                uint64_t rem_l = inv_lower >> u_end;
                if (!rem_l) break;
                q = blk + (size_t)(u_end + (unsigned)__builtin_ctzll(rem_l));
                check_apos = 1;
            } else {
                uint8_t c0 = s[p];
                if (off + 1u < safe_end && ASCII_CLASS[c0] == CC_PUNCT) {
                    if ((space_m >> (off + 1u)) & 1ULL) {
                        q = p + 1u;
                    } else if ((lower_m >> (off + 1u)) & 1ULL) {
                        uint64_t rem = inv_lower >> (off + 1u);
                        if (!rem) break;
                        q = blk + (size_t)(off + 1u + (unsigned)__builtin_ctzll(rem));
                        check_apos = 1;
                    } else if ((upper_m >> (off + 1u)) & 1ULL) {
                        uint64_t rem_u = inv_upper >> (off + 1u);
                        if (!rem_u) break;
                        unsigned u_end = off + 1u + (unsigned)__builtin_ctzll(rem_u);
                        uint64_t rem_l = inv_lower >> u_end;
                        if (!rem_l) break;
                        q = blk + (size_t)(u_end + (unsigned)__builtin_ctzll(rem_l));
                        check_apos = 1;
                    } else {
                        q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
                    }
                } else if ((unsigned)(c0 - '0') <= 9u) {
                    size_t qd = p + 1u;
                    if (qd < blk_safe && (unsigned)(s[qd] - '0') <= 9u) {
                        qd++;
                        if (qd < blk_safe && (unsigned)(s[qd] - '0') <= 9u) qd++;
                    }
                    if (qd < blk_safe || qd - p == 3u) {
                        q = qd;
                    } else {
                        break;
                    }
                } else if (c0 == '\n') {
                    size_t qn = p + 1u;
                    while (qn < blk_safe && s[qn] == '\n') qn++;
                    if (qn < blk_safe && !(ASCII_CLASS[s[qn]] & CC_SPACE)) {
                        q = qn;
                    } else {
                        q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
                    }
                } else {
                    q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
                }
            }
            if (__builtin_expect(check_apos && s[q] == '\'', 0)) {
                q += match_contraction(s, q, end);
            }
            if (emit_pretoken_fast_inline(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
        if (p < blk + 64u && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
            if (emit_pretoken_cold(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
    }
#endif
    while (p < end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
        if (emit_pretoken_cold(m, cache, s, p, q, end, out, &wp) != 0) return -1;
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
        if (encode_o200k_fast_loop(m, cache, s, p, end, out, &wp, eff_stop, has_nfc) != 0) return -1;
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = bpe_next_pretoken_o200k(s, p, end, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
