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

static __attribute__((noinline)) size_t next_pretoken_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc) {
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
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len, int has_nfc, int scan_mode, size_t *out_resume_pos
) {
    size_t p = start;
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    uint8_t a0 = (scan_mode >= 2) ? m->added_starts[0] : 0u;
    uint8_t a1 = (scan_mode >= 3) ? m->added_starts[1] : 0u;
    int reject_non_ascii = (scan_mode >= 2) ? (int)m->added_has_non_ascii : 0;
    size_t safe_p = start;
    int64_t safe_len = (int64_t)(wp - out->data);
    while (p + 64u <= end && (int64_t)(wp - out->data) < stop_at_len) {
        if (scan_mode > 0 && out_resume_pos != NULL && p > start && bpe_is_safe_boundary(s, p, end)) {
            safe_p = p;
            safe_len = (int64_t)(wp - out->data);
        }
        size_t blk = p;
        size_t checked_end = blk + 64u;
        uint64_t upper_m, lower_m, space_m, non_ascii_m, add_m;
        bpe_block64_case_space_masks_scan(
            s + blk, &upper_m, &lower_m, &space_m, &non_ascii_m, &add_m, scan_mode, a0, a1, m->added_ascii_lut
        );
        if (scan_mode > 0) {
            if (__builtin_expect(non_ascii_m != 0ULL, 0)) {
                if (reject_non_ascii || !bpe_block64_check_non_ascii(s, blk, end, non_ascii_m, has_nfc, &checked_end)) {
                    if (out_resume_pos != NULL && safe_p > start) {
                        *out_resume_pos = safe_p;
                        *wp_ptr = out->data + safe_len;
                    }
                    return 1;
                }
            }
            if (__builtin_expect(add_m != 0ULL, 0) && bpe_check_added_triggers_u64(m, s, blk, end, add_m)) {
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
                if (off + 1u >= safe_end) break;
                if ((lower_m >> (off + 1u)) & 1ULL) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                    if (q_off < safe_end) {
                        q = blk + (size_t)q_off;
                        if (s[q] == '\'') q += match_contraction(s, q, end);
                    } else {
                        break;
                    }
                } else if ((upper_m >> (off + 1u)) & 1ULL) {
                    unsigned u_off = off + 1u + (unsigned)__builtin_ctzll(~(upper_m >> (off + 1u)));
                    if (u_off < safe_end) {
                        unsigned q_off = u_off + (unsigned)__builtin_ctzll(~(lower_m >> u_off));
                        if (q_off < safe_end) {
                            q = blk + (size_t)q_off;
                            if (s[q] == '\'') q += match_contraction(s, q, end);
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                } else if ((unsigned)(s[p + 1u] - '0') <= 9u) {
                    q = p + 1u;
                } else if (ASCII_CLASS[s[p + 1u]] == CC_PUNCT) {
                    size_t pq = p + 2u;
                    while (pq < blk_safe && ASCII_CLASS[s[pq]] == CC_PUNCT) pq++;
                    if (pq < blk_safe) {
                        if (s[pq] == '\r' || s[pq] == '\n') {
                            pq++;
                            while (pq < blk_safe && (s[pq] == '\r' || s[pq] == '\n' || s[pq] == '/')) pq++;
                        }
                        if (pq < blk_safe) {
                            q = pq;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                } else if ((space_m >> (off + 1u)) & 1ULL) {
                    uint64_t shifted_sp = space_m >> off;
                    if (shifted_sp != ~0ULL) {
                        unsigned sp_off = off + (unsigned)__builtin_ctzll(~shifted_sp);
                        if (sp_off < safe_end && !(ASCII_CLASS[s[blk + sp_off]] & CC_SPACE)) {
                            q = blk + (size_t)(sp_off - 1u);
                        } else if (sp_off >= safe_end) {
                            break;
                        } else {
                            q = next_pretoken_o200k(s, p, end, has_nfc);
                        }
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
                uint64_t shifted_u = upper_m >> off;
                if (shifted_u != ~0ULL) {
                    unsigned u_off = off + (unsigned)__builtin_ctzll(~shifted_u);
                    if (u_off < safe_end) {
                        unsigned q_off = u_off + (unsigned)__builtin_ctzll(~(lower_m >> u_off));
                        if (q_off < safe_end) {
                            q = blk + (size_t)q_off;
                            if (s[q] == '\'') q += match_contraction(s, q, end);
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                uint8_t c0 = s[p];
                if ((unsigned)(c0 - '0') <= 9u) {
                    size_t dq = p + 1u;
                    if (dq < blk_safe && (unsigned)(s[dq] - '0') <= 9u) {
                        dq++;
                        if (dq < blk_safe && (unsigned)(s[dq] - '0') <= 9u) dq++;
                    }
                    if (dq - p == 3u || dq < blk_safe) {
                        q = dq;
                    } else {
                        break;
                    }
                } else if (c0 == '\n') {
                    size_t nl = p + 1u;
                    while (nl < blk_safe && s[nl] == '\n') nl++;
                    if (nl < blk_safe && !(ASCII_CLASS[s[nl]] & CC_SPACE)) {
                        q = nl;
                    } else {
                        q = next_pretoken_o200k(s, p, end, has_nfc);
                    }
                } else if (ASCII_CLASS[c0] == CC_PUNCT) {
                    if (off + 1u >= safe_end) break;
                    if ((space_m >> (off + 1u)) & 1ULL) {
                        q = p + 1u;
                    } else if ((lower_m >> (off + 1u)) & 1ULL) {
                        unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(lower_m >> (off + 1u)));
                        if (q_off < safe_end) {
                            q = blk + (size_t)q_off;
                            if (s[q] == '\'') q += match_contraction(s, q, end);
                        } else {
                            break;
                        }
                    } else if ((upper_m >> (off + 1u)) & 1ULL) {
                        unsigned u_off = off + 1u + (unsigned)__builtin_ctzll(~(upper_m >> (off + 1u)));
                        if (u_off < safe_end) {
                            unsigned q_off = u_off + (unsigned)__builtin_ctzll(~(lower_m >> u_off));
                            if (q_off < safe_end) {
                                q = blk + (size_t)q_off;
                                if (s[q] == '\'') q += match_contraction(s, q, end);
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    } else if (ASCII_CLASS[s[p + 1u]] == CC_PUNCT) {
                        size_t pq = p + 2u;
                        while (pq < blk_safe && ASCII_CLASS[s[pq]] == CC_PUNCT) pq++;
                        if (pq < blk_safe) {
                            if (s[pq] == '\r' || s[pq] == '\n') {
                                pq++;
                                while (pq < blk_safe && (s[pq] == '\r' || s[pq] == '\n' || s[pq] == '/')) pq++;
                            }
                            if (pq < blk_safe) {
                                q = pq;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    } else if (s[p + 1u] == '\n' || s[p + 1u] == '\r') {
                        size_t pq = p + 2u;
                        while (pq < blk_safe && (s[pq] == '\r' || s[pq] == '\n' || s[pq] == '/')) pq++;
                        if (pq < blk_safe) {
                            q = pq;
                        } else {
                            break;
                        }
                    } else {
                        q = p + 1u;
                    }
                } else {
                    q = next_pretoken_o200k(s, p, end, has_nfc);
                }
            }
            if (q > blk_safe) {
                if (scan_mode > 0) {
                    if (p > blk) break;
                    size_t chk_hi = (q + 5u <= end) ? (q + 5u) : end;
                    if (chk_hi > checked_end &&
                        !bpe_span_is_clean_utf8(m, s, checked_end, chk_hi, end, scan_mode >= 2, reject_non_ascii, has_nfc)) {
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
        if (n_tok > 0 && bpe_emit_pretoken_block64(m, cache, s, blk, end, offs, n_tok, out, &wp, 0) != 0) return -1;
        if (overflow_q != 0) {
            if (emit_pretoken_fast(m, cache, s, p, overflow_q, end, out, &wp) != 0) return -1;
            p = overflow_q;
        }
        if (p == blk && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = next_pretoken_o200k(s, p, end, has_nfc);
            if (scan_mode > 0) {
                size_t chk_hi = (q + 5u <= end) ? (q + 5u) : end;
                if (chk_hi > checked_end &&
                    !bpe_span_is_clean_utf8(m, s, checked_end, chk_hi, end, scan_mode >= 2, reject_non_ascii, has_nfc)) {
                    if (out_resume_pos != NULL && safe_p > start) {
                        *out_resume_pos = safe_p;
                        *wp_ptr = out->data + safe_len;
                    }
                    return 1;
                }
            }
            if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
            p = q;
        }
    }
    if (scan_mode > 0) {
        if ((int64_t)(wp - out->data) >= stop_at_len) {
            size_t chk_hi = has_nfc ? bpe_o200k_stop_check_end(s, p, end, has_nfc) : ((p + 5u <= end) ? (p + 5u) : end);
            if (p < end && !bpe_span_is_clean_utf8(m, s, p, chk_hi, end, scan_mode >= 2, reject_non_ascii, has_nfc)) {
                if (out_resume_pos != NULL && safe_p > start) {
                    *out_resume_pos = safe_p;
                    *wp_ptr = out->data + safe_len;
                }
                return 1;
            }
            *wp_ptr = wp;
            return 0;
        }
        if (p < end && !bpe_span_is_clean_utf8(m, s, p, end, end, scan_mode >= 2, reject_non_ascii, has_nfc)) {
            if (out_resume_pos != NULL && safe_p > start) {
                *out_resume_pos = safe_p;
                *wp_ptr = out->data + safe_len;
            }
            return 1;
        }
    }
#else
    (void)out_resume_pos;
    if (scan_mode > 0) return 1;
#endif
    while (p < end && (int64_t)(wp - out->data) < stop_at_len) {
        size_t q = next_pretoken_o200k(s, p, end, has_nfc);
        if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
        p = q;
    }
    *wp_ptr = wp;
    return 0;
}

int bpe_encode_segment_o200k(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int scan_mode, size_t *out_resume_pos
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
        int rc = encode_o200k_fast_loop(m, cache, s, p, end, out, &wp, eff_stop, has_nfc, scan_mode, out_resume_pos);
        if (rc != 0) {
            if (rc > 0 && out_resume_pos != NULL && *out_resume_pos > start) {
                out->len = (int64_t)(wp - out->data);
            }
            return rc;
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    if (scan_mode > 0) return 1;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_o200k(s, p, end, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
