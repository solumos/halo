/*
 * SentencePiece-BPE pre-tokenizer and segment encoder (exact sp_cross pair-cut mode)
 * compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t next_pretoken_sp(const BpeModel *m, const uint8_t *s, size_t p, size_t end) {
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
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t p, size_t end,
    IdVec *out, int32_t **wp_ptr, int64_t stop_at_len
) {
    int32_t *wp = *wp_ptr;
#ifdef HALO_BPE_BLOCK64
    const uint8_t sp_space_all_alpha = m->sp_space_all_alpha;
    const uint8_t sp_u_left_no_alpha = m->sp_u_left_no_alpha;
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
                if (off + 1u < safe_end && ((alpha_m >> (off + 1u)) & 1ULL) &&
                    (sp_space_all_alpha || (m->sp_cross[' '][s[p + 1u] >> 6] & (1ULL << (s[p + 1u] & 63u))))) {
                    unsigned q_off = off + 1u + (unsigned)__builtin_ctzll(~(alpha_m >> (off + 1u)));
                    if (q_off - off > 16u) q_off = off + 16u;
                    if (q_off < safe_end) {
                        if ((space_m >> q_off) & 1ULL) {
                            if (sp_u_left_no_alpha || !m->sp_u_left_ok[s[blk + q_off - 1u]]) {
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
                        if (sp_u_left_no_alpha || !m->sp_u_left_ok[s[blk + q_off - 1u]]) {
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
            } else if (off + 1u < safe_end) {
                uint8_t prev_c = s[p];
                uint8_t cur_c = s[p + 1u];
                if (((space_m >> (off + 1u)) & 1ULL)
                        ? !m->sp_u_left_ok[prev_c]
                        : !(m->sp_cross[prev_c][cur_c >> 6] & (1ULL << (cur_c & 63u)))) {
                    q = p + 1u;
                } else {
                    q = next_pretoken_sp(m, s, p, end);
                }
            } else {
                q = next_pretoken_sp(m, s, p, end);
            }
            if (q - p == 1u) {
                uint8_t c = s[p];
                *wp++ = (c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c];
            } else if (emit_pretoken_fast_cached(m, cache, s, p, q, end, out, &wp) != 0) {
                return -1;
            }
            p = q;
        }
        if (p < blk + 64u && (int64_t)(wp - out->data) < stop_at_len) {
            size_t q = next_pretoken_sp(m, s, p, end);
            if (q - p == 1u) {
                uint8_t c = s[p];
                *wp++ = (c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c];
            } else if (emit_pretoken_fast_cached(m, cache, s, p, q, end, out, &wp) != 0) {
                return -1;
            }
            p = q;
        }
    }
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
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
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
        if (encode_sp_fast_loop(m, cache, s, p, end, out, &wp, eff_stop) != 0) return -1;
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_sp(m, s, p, end);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
