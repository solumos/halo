/*
 * Tekken ByteLevel-BPE pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static __attribute__((noinline)) size_t next_pretoken_tekken(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    uint8_t c0 = s[p];
    if ((c0 == ' ' || (c0 < 0x80u && ASCII_CLASS[c0] == CC_PUNCT)) && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = p + 2;
            if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                q = scan_ascii_upper(s, q + 1, end);
            }
            q = scan_ascii_lower(s, q, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        } else if (c0 != ' ' && c1 == ' ') {
            return p + 1;
        } else if (c0 == ' ') {
            if ((unsigned)(c1 - '0') <= 9u) return p + 1;
            if (c1 < 0x80u && ASCII_CLASS[c1] == CC_PUNCT) {
                size_t q = p + 2;
                while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                    return q;
                }
            }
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
    } else if (is_ascii_letter(c0)) {
        size_t q = p + 1;
        if (__builtin_expect(c0 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
            q = scan_ascii_upper(s, q + 1, end);
        }
        q = scan_ascii_lower(s, q, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
    } else if ((unsigned)(c0 - '0') <= 9u) {
        return p + 1;
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    }
    return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 0, 1, has_nfc);
}

static inline int encode_tekken_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len, int has_nfc, int scan_mode
) {
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    uint8_t a0 = (scan_mode >= 2) ? m->added_starts[0] : 0u;
    uint8_t a1 = (scan_mode >= 3) ? m->added_starts[1] : 0u;
    while (p + 64u <= end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t blk = p;
        uint64_t upper_m, lower_m, space_m, non_ascii_m, add_m;
        bpe_block64_case_space_masks_scan(
            s + blk, &upper_m, &lower_m, &space_m, &non_ascii_m, &add_m, scan_mode, a0, a1
        );
        if (scan_mode > 0) {
            if (__builtin_expect(non_ascii_m != 0ULL, 0)) return 1;
            if (__builtin_expect(add_m != 0ULL, 0) && bpe_check_added_triggers_u64(m, s, blk, end, add_m)) return 1;
        }
        unsigned safe_end = (non_ascii_m == 0ULL) ? 64u : (unsigned)__builtin_ctzll(non_ascii_m);
        size_t blk_safe = blk + (size_t)safe_end;
        uint8_t offs[65];
        unsigned n_tok = 0;
        size_t overflow_q = 0;
        offs[0] = 0;
        while (p < blk_safe) {
            unsigned off = (unsigned)(p - blk);
            size_t q;
            if ((space_m >> off) & 1ULL) {
                if (off + 1u < safe_end && ((lower_m >> (off + 1u)) & 1ULL)) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                    } else {
                        break;
                    }
                } else if (off + 2u < safe_end && ((upper_m >> (off + 1u)) & 1ULL) &&
                           !((upper_m >> (off + 2u)) & 1ULL)) {
                    unsigned q_off = off + 2u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 2u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_tekken(s, p, end, has_nfc);
                }
            } else if ((lower_m >> off) & 1ULL) {
                uint64_t shifted = lower_m >> off;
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
            } else if ((upper_m >> off) & 1ULL) {
                if (off + 1u < safe_end && !((upper_m >> (off + 1u)) & 1ULL)) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_tekken(s, p, end, has_nfc);
                }
            } else if ((unsigned)(s[p] - '0') <= 9u) {
                q = p + 1u;
            } else if (off + 1u < safe_end && ((space_m >> (off + 1u)) & 1ULL) && ASCII_CLASS[s[p]] == CC_PUNCT) {
                q = p + 1u;
            } else {
                q = next_pretoken_tekken(s, p, end, has_nfc);
            }
            if (q > blk_safe) {
                if (scan_mode > 0) {
                    if (p > blk) break;
                    size_t chk_hi = (q + 2u <= end) ? (q + 2u) : end;
                    if (chk_hi > blk + 64u && !bpe_span_is_clean(m, s, blk + 64u, chk_hi, end, scan_mode >= 2, 1)) {
                        return 1;
                    }
                }
                overflow_q = q;
                break;
            }
            offs[++n_tok] = (uint8_t)(q - blk);
            p = q;
        }
        if (n_tok > 0 && emit_pretoken_block64(m, cache, s, blk, end, offs, n_tok, out, &wp, 0) != 0) return -1;
        if (overflow_q != 0) {
            if (emit_pretoken_fast(m, cache, s, p, overflow_q, end, out, &wp) != 0) return -1;
            p = overflow_q;
        }
        if (p == blk && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = next_pretoken_tekken(s, p, end, has_nfc);
            if (scan_mode > 0) {
                size_t chk_hi = (q + 2u <= end) ? (q + 2u) : end;
                if (chk_hi > blk + 64u && !bpe_span_is_clean(m, s, blk + 64u, chk_hi, end, scan_mode >= 2, 1)) {
                    return 1;
                }
            }
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
    }
    if (scan_mode > 0) {
        if ((int64_t)(wp - out->data) >= stop_at_len) {
            size_t chk_hi = (p + 2u <= end) ? (p + 2u) : end;
            if (p < end && !bpe_span_is_clean(m, s, p, chk_hi, end, scan_mode >= 2, 1)) return 1;
            *wp_ptr = wp;
            return 0;
        }
        if (p < end && !bpe_span_is_clean(m, s, p, end, end, scan_mode >= 2, 1)) return 1;
    }
#else
    if (scan_mode > 0) return 1;
#endif
    while (p < end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t q = next_pretoken_tekken(s, p, end, has_nfc);
        if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
        p = q;
    }
    *wp_ptr = wp;
    return 0;
}

int bpe_encode_segment_tekken(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int scan_mode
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
        int rc = encode_tekken_fast_loop(m, cache, s, p, end, out, &wp, eff_stop, has_nfc, scan_mode);
        if (rc != 0) return rc;
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    if (scan_mode > 0) return 1;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_tekken(s, p, end, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
