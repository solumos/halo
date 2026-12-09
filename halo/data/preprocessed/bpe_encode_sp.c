/*
 * SentencePiece-BPE pre-tokenizer and segment encoder (exact sp_cross pair-cut mode)
 * compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static __attribute__((noinline)) size_t next_pretoken_sp(const BpeModel *m, const uint8_t *s, size_t p, size_t end) {
    uint8_t c0 = s[p];
    size_t q = p + 1;
    if (c0 == ' ' && q < end) {
        uint8_t c1 = s[q];
        if (is_ascii_letter(c1) && (m->sp_cross[' '][c1 >> 6] & (1ULL << (c1 & 63u)))) {
            size_t q_alpha = scan_ascii_alpha(s, p + 2, end);
            q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
            if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q_alpha = scan_ascii_alpha(s, p + 1, end);
        q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
        if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
    }
    uint8_t prev = s[q - 1];
    while (q < end) {
        uint8_t cur = s[q];
        if (cur == ' ') {
            if (!m->sp_u_left_ok[prev]) break;
        } else if (cur < 0x80u && prev < 0x80u) {
            if ((!is_ascii_letter(prev) || !is_ascii_letter(cur) || q - p >= 16u) &&
                !(m->sp_cross[prev][cur >> 6] & (1ULL << (cur & 63u)))) {
                break;
            }
        }
        prev = cur;
        q++;
    }
    return q;
}

static inline int encode_sp_fast_loop(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len, int scan_mode, size_t *out_resume_pos
) {
    size_t p = start;
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    uint8_t a0 = (scan_mode >= 2) ? m->added_starts[0] : 0u;
    uint8_t a1 = (scan_mode >= 3) ? m->added_starts[1] : 0u;
    int sp_fast_alpha = (m->sp_space_all_alpha && m->sp_u_left_no_alpha);
    size_t safe_p = start;
    int64_t safe_len = (int64_t)(wp - out->data);
    while (p + 64u <= end && (int64_t)(wp - out->data) < stop_at_len) {
        if (scan_mode >= 2 && out_resume_pos != NULL && p > start &&
            s[p] == ' ' && s[p - 1u] < 0x80u && !m->sp_u_left_ok[s[p - 1u]]) {
            safe_p = p;
            safe_len = (int64_t)(wp - out->data);
        }
        size_t blk = p;
        uint64_t alpha_m, space_m, non_ascii_m, add_m;
        bpe_block64_alpha_space_masks_scan(
            s + blk, &alpha_m, &space_m, &non_ascii_m, &add_m, scan_mode, a0, a1, m->added_ascii_lut
        );
        if (scan_mode >= 2) {
            if (__builtin_expect(add_m != 0ULL, 0) && bpe_check_added_triggers_u64(m, s, blk, end, add_m)) {
                if (out_resume_pos != NULL && safe_p > start) {
                    *out_resume_pos = safe_p;
                    *wp_ptr = out->data + safe_len;
                }
                return 1;
            }
            if (__builtin_expect(non_ascii_m != 0ULL && m->added_has_non_ascii, 0)) {
                if (out_resume_pos != NULL && safe_p > start) {
                    *out_resume_pos = safe_p;
                    *wp_ptr = out->data + safe_len;
                }
                return 1;
            }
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
                if (off + 1u < safe_end && ((alpha_m >> (off + 1u)) & 1ULL) &&
                    (sp_fast_alpha || (m->sp_cross[' '][s[p + 1u] >> 6] & (1ULL << (s[p + 1u] & 63u))))) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(alpha_m >> (off + 1u)));
                    if (q_off - off > 16u) q_off = off + 16u;
                    if (q_off < safe_end) {
                        if ((space_m >> q_off) & 1ULL) {
                            if (sp_fast_alpha || !m->sp_u_left_ok[s[blk + q_off - 1u]]) {
                                q = blk + (size_t)q_off;
                            } else {
                                q = next_pretoken_sp(m, s, p, end);
                            }
                        } else {
                            uint8_t prev_c = s[blk + q_off - 1u];
                            uint8_t cur_c = s[blk + q_off];
                            if (!(m->sp_cross[prev_c][cur_c >> 6] & (1ULL << (cur_c & 63u)))) {
                                q = blk + (size_t)q_off;
                            } else {
                                q = next_pretoken_sp(m, s, p, end);
                            }
                        }
                    } else {
                        break;
                    }
                } else {
                    q = next_pretoken_sp(m, s, p, end);
                }
            } else if ((alpha_m >> off) & 1ULL) {
                uint64_t shifted = alpha_m >> off;
                unsigned run = (shifted == ~0ULL) ? 16u : (unsigned)__builtin_ctzll(~shifted);
                if (run > 16u) run = 16u;
                unsigned q_off = off + run;
                if (q_off < safe_end) {
                    if ((space_m >> q_off) & 1ULL) {
                        if (sp_fast_alpha || !m->sp_u_left_ok[s[blk + q_off - 1u]]) {
                            q = blk + (size_t)q_off;
                        } else {
                            q = next_pretoken_sp(m, s, p, end);
                        }
                    } else {
                        uint8_t prev_c = s[blk + q_off - 1u];
                        uint8_t cur_c = s[blk + q_off];
                        if (!(m->sp_cross[prev_c][cur_c >> 6] & (1ULL << (cur_c & 63u)))) {
                            q = blk + (size_t)q_off;
                        } else {
                            q = next_pretoken_sp(m, s, p, end);
                        }
                    }
                } else {
                    break;
                }
            } else {
                uint8_t c0 = s[p];
                if (off + 1u < safe_end &&
                    (((space_m >> (off + 1u)) & 1ULL)
                         ? !m->sp_u_left_ok[c0]
                         : !(m->sp_cross[c0][s[p + 1u] >> 6] & (1ULL << (s[p + 1u] & 63u))))) {
                    q = p + 1u;
                } else {
                    q = next_pretoken_sp(m, s, p, end);
                }
            }
            if (q > blk_safe) {
                if (scan_mode >= 2) {
                    if (p > blk) break;
                    size_t chk_hi = (q < end) ? (q + 1u) : q;
                    if (chk_hi > blk + 64u &&
                        !bpe_span_is_clean(m, s, blk + 64u, chk_hi, end, 1, m->added_has_non_ascii)) {
                        if (out_resume_pos != NULL && safe_p > start) {
                            *out_resume_pos = safe_p;
                            *wp_ptr = out->data + safe_len;
                        }
                        return 1;
                    }
                }
                overflow_q = q;
                break;
            }
            offs[++n_tok] = (uint8_t)(q - blk);
            p = q;
        }
        if (n_tok > 0 && bpe_emit_pretoken_block64(m, cache, s, blk, end, offs, n_tok, out, &wp, 1) != 0) return -1;
        if (overflow_q != 0) {
            if (overflow_q - p == 1u) {
                uint8_t c = s[p];
                *wp++ = (c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c];
            } else if (emit_pretoken_fast_cached(m, cache, s, p, overflow_q, end, out, &wp) != 0) {
                return -1;
            }
            p = overflow_q;
        }
        if (p == blk && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = next_pretoken_sp(m, s, p, end);
            if (scan_mode >= 2) {
                size_t chk_hi = (q < end) ? (q + 1u) : q;
                if (chk_hi > blk + 64u &&
                    !bpe_span_is_clean(m, s, blk + 64u, chk_hi, end, 1, m->added_has_non_ascii)) {
                    if (out_resume_pos != NULL && safe_p > start) {
                        *out_resume_pos = safe_p;
                        *wp_ptr = out->data + safe_len;
                    }
                    return 1;
                }
            }
            if (q - p == 1u) {
                uint8_t c = s[p];
                *wp++ = (c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c];
            } else if (emit_pretoken_fast_cached(m, cache, s, p, q, end, out, &wp) != 0) {
                return -1;
            }
            p = q;
        }
    }
    if (scan_mode >= 2) {
        if ((int64_t)(wp - out->data) >= stop_at_len) {
            if (p < end && !bpe_span_is_clean(m, s, p, p + 1u, end, 1, m->added_has_non_ascii)) {
                if (out_resume_pos != NULL && safe_p > start) {
                    *out_resume_pos = safe_p;
                    *wp_ptr = out->data + safe_len;
                }
                return 1;
            }
            *wp_ptr = wp;
            return 0;
        }
        if (p < end && !bpe_span_is_clean(m, s, p, end, end, 1, m->added_has_non_ascii)) {
            if (out_resume_pos != NULL && safe_p > start) {
                *out_resume_pos = safe_p;
                *wp_ptr = out->data + safe_len;
            }
            return 1;
        }
    }
#else
    (void)out_resume_pos;
    if (scan_mode >= 2) return 1;
#endif
    while (p < end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t q = next_pretoken_sp(m, s, p, end);
        if (q - p == 1u) {
            uint8_t c = s[p];
            *wp++ = (c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c];
        } else if (emit_pretoken_fast_cached(m, cache, s, p, q, end, out, &wp) != 0) {
            return -1;
        }
        p = q;
    }
    *wp_ptr = wp;
    return 0;
}

int bpe_encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len, int scan_mode,
    size_t *out_resume_pos
) {
    if (out_resume_pos != NULL) *out_resume_pos = 0;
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
        int rc = encode_sp_fast_loop(m, cache, s, p, end, out, &wp, eff_stop, scan_mode, out_resume_pos);
        if (rc != 0) {
            if (rc == 1 && out_resume_pos != NULL && *out_resume_pos > start) {
                out->len = (int64_t)(wp - out->data);
            }
            return rc;
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    if (scan_mode >= 2) return 1;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_sp(m, s, p, end);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
