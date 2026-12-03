/*
 * O200K / Tekken ByteLevel-BPE encoder, AVX2/SSE2 document scanner, and document dispatcher
 * compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"
#ifdef __SSE2__
#include <emmintrin.h>
#endif

static inline int is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1], curr = s[b], next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
}

static inline size_t next_pretoken_o200k_tekken(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if (c0 == ' ' && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if ((unsigned)(c1 - 'a') <= 25u) {
            size_t q = p + 2;
            while (q < end && (unsigned)(s[q] - 'a') <= 25u) q++;
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
                return q;
            }
        } else if ((unsigned)(c1 - 'A') <= 25u) {
            size_t q = p + 2;
            while (q < end && (unsigned)(s[q] - 'A') <= 25u) q++;
            while (q < end && (unsigned)(s[q] - 'a') <= 25u) q++;
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
                return q;
            }
        }
    } else if ((unsigned)(c0 - 'a') <= 25u) {
        size_t q = p + 1;
        while (q < end && (unsigned)(s[q] - 'a') <= 25u) q++;
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
            if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
            return q;
        }
    }

    const uint8_t ula = CC_LETTER | CC_MARK;
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

    size_t letter_start = end;
    if (cls0 & ula) {
        letter_start = p;
    } else if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        (void)decode_cls(s, p + len0, end, has_nfc, &cls1);
        if (cls1 & ula) letter_start = p + len0;
    }
    if (letter_start < end) {
        size_t q = letter_start;
        int seen_lower = 0;
        size_t last_a_end = 0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (cq & CC_UPPER) {
                if (seen_lower) break;
                q += lq;
            } else if (cq & CC_LOWER) {
                seen_lower = 1;
                q += lq;
            } else if (cq & (CC_OTHER_LETTER | CC_MARK)) {
                if (!seen_lower) last_a_end = q + lq;
                q += lq;
            } else {
                break;
            }
        }
        size_t match_end = (seen_lower || last_a_end == 0) ? q : last_a_end;
        if (allow_contraction && match_end == q) match_end += match_contraction(s, match_end, end);
        return match_end;
    }
    if (cls0 & CC_DIGIT) {
        size_t q = p + len0;
        int taken = 1;
        while (taken < max_digits && q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    if (cls0 & CC_NON_WS_ALNUM) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_NON_WS_ALNUM)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
        return q;
    }
    if (c0 == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, has_nfc, &cls1);
        if (cls1 & CC_NON_WS_ALNUM) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_NON_WS_ALNUM)) break;
                q += lq;
            }
            while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
            return q;
        }
    }
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
    while (q < end) {
        uint8_t cq;
        size_t lq = decode_cls(s, q, end, has_nfc, &cq);
        if (!(cq & CC_SPACE)) break;
        if (cq & CC_NL) last_nl_end = q + lq;
        prev_q = q;
        q += lq;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    return (count > 1) ? prev_q : q;
}

static int encode_segment(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len, int has_nfc
) {
    int mode = m->regex_mode;
    if (mode == BPE_REGEX_SP_REPLACE_SPACE) {
        return bpe_encode_segment_sp(m, cache, s, start, end, out, stop_at_len);
    }
    if (mode == BPE_REGEX_QWEN3) {
        return bpe_encode_segment_qwen3_llama3(m, cache, s, start, end, out, stop_at_len, has_nfc, 1);
    }
    if (mode == BPE_REGEX_LLAMA3) {
        return bpe_encode_segment_qwen3_llama3(m, cache, s, start, end, out, stop_at_len, has_nfc, 3);
    }
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (mode == BPE_REGEX_O200K) {
            while (p < end) {
                size_t q = next_pretoken_o200k_tekken(s, p, end, 1, 3, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        } else {
            while (p < end) {
                size_t q = next_pretoken_o200k_tekken(s, p, end, 0, 1, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    if (mode == BPE_REGEX_O200K) {
        while (p < end) {
            if (stop_at_len >= 0 && out->len >= stop_at_len) break;
            size_t q = next_pretoken_o200k_tekken(s, p, end, 1, 3, has_nfc);
            if (encode_word(m, cache, s + p, q - p, end - p, out) != 0) return -1;
            p = q;
        }
    } else {
        while (p < end) {
            if (stop_at_len >= 0 && out->len >= stop_at_len) break;
            size_t q = next_pretoken_o200k_tekken(s, p, end, 0, 1, has_nfc);
            if (encode_word(m, cache, s + p, q - p, end - p, out) != 0) return -1;
            p = q;
        }
    }
    return 0;
}

/* ---------------------- Fused added-token & UTF-8 scan ------------------- */

static inline int match_added_at(const BpeModel *m, const uint8_t *s, size_t i, size_t len) {
    uint8_t b0 = s[i];
    uint8_t t = m->trig1[b0];
    if (t & 1u) return 1;
    if ((t & 2u) && i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
        if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
            uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
            for (int32_t e = m->added_pair_head[bucket]; e >= 0; e = m->added_entries[e].next) {
                uint32_t alen = m->added_entries[e].len;
                if (i + alen <= len && memcmp(s + i, m->added_arena + m->added_entries[e].off, alen) == 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int scan_document(
    const BpeModel *m, const uint8_t *s, size_t len, int has_nfc, int skip_added, size_t *first_unhandled
) {
    size_t unhandled = len;
    const uint8_t *flags = m->scan_flags;
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
    int check_added = (!skip_added && m->num_added > 0);
    if (is_sp && !check_added) {
        *first_unhandled = len;
        return 0;
    }
    size_t i = 0;
#ifdef __SSE2__
    int n_starts = check_added ? m->num_added_starts : 0;
    int use_simd = (n_starts <= 4);
    __m128i va0 = _mm_set1_epi8((char)(n_starts >= 1 ? m->added_starts[0] : 0));
    __m128i va1 = _mm_set1_epi8((char)(n_starts >= 2 ? m->added_starts[1] : 0));
    __m128i va2 = _mm_set1_epi8((char)(n_starts >= 3 ? m->added_starts[2] : 0));
    __m128i va3 = _mm_set1_epi8((char)(n_starts >= 4 ? m->added_starts[3] : 0));
#endif
    while (i < len) {
#ifdef __SSE2__
        if (use_simd) {
            while (i + 16 <= len) {
                __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
                __m128i hit = is_sp ? _mm_setzero_si128() : v;
                if (n_starts >= 1) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va0));
                if (n_starts >= 2) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va1));
                if (n_starts >= 3) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va2));
                if (n_starts >= 4) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va3));
                int mask = _mm_movemask_epi8(hit);
                if (mask != 0) {
                    i += (size_t)__builtin_ctz((unsigned)mask);
                    break;
                }
                i += 16;
            }
            if (i >= len) break;
        }
#endif
        uint8_t f = flags[s[i]];
        if (!f) { i++; continue; }
        if (check_added && (f & 1u) && match_added_at(m, s, i, len)) return 1;
        if (f & 2u) {
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, i, len, has_nfc, &clen) != 0) {
                i += clen;
                continue;
            }
            if (unhandled == len) {
                unhandled = i;
                if (!check_added) break;
            }
        }
        i++;
    }
    *first_unhandled = unhandled;
    return 0;
}

static size_t find_next_unhandled(const uint8_t *s, size_t start, size_t end, int has_nfc) {
    size_t i = start;
    while (i < end) {
        while (i + 8 <= end) {
            uint64_t w;
            memcpy(&w, s + i, 8);
            if (w & 0x8080808080808080ULL) break;
            i += 8;
        }
        while (i < end && s[i] < 0x80u) i++;
        if (i >= end) break;
        size_t clen = 0;
        if (classify_utf8_non_ascii(s, i, end, has_nfc, &clen) != 0) {
            i += clen;
            continue;
        }
        return i;
    }
    return end;
}

/* ---------------------- Shared single-document encoder ------------------- */

int bpe_encode_one_doc_flags(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, int64_t b0, int64_t b1,
    int32_t doc_idx, int32_t chunk_id, int32_t eos_id, int32_t cap, int32_t flags,
    IdVec *ids, FbVec *fb, int32_t *doc_offs, int *has_empty_doc
) {
    size_t dlen = (size_t)(b1 - b0);
    int64_t doc_id_start = ids->len;
    int eff_nfc = (flags & BPE_FLAG_SKIP_NFC) ? 0 : m->has_nfc;
    int skip_added = (flags & BPE_FLAG_SKIP_ADDED) ? 1 : 0;

    if (dlen == 0) {
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        } else {
            *has_empty_doc = 1;
        }
        if (ids->len > INT32_MAX - 16) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    size_t first_uh = dlen;
    if (scan_document(m, s, dlen, eff_nfc, skip_added, &first_uh)) {
        if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    if (first_uh == dlen) {
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
        if (encode_segment(m, cache, s, 0, dlen, ids, stop_at, eff_nfc) != 0) return -1;
        if (cap >= 0 && ids->len > doc_id_start + (int64_t)cap) {
            ids->len = doc_id_start + (int64_t)cap;
        }
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        }
        if (ids->len == doc_id_start) *has_empty_doc = 1;
        if (ids->len > INT32_MAX - 16) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    size_t seg_start = 0, k = first_uh;
    while (seg_start < dlen) {
        if (k >= dlen) {
            if (encode_segment(m, cache, s, seg_start, dlen, ids, -1, eff_nfc) != 0) return -1;
            break;
        }
        size_t b_lo = seg_start;
        for (size_t bp = k; bp > seg_start; bp--) {
            if (is_safe_boundary(s, bp, dlen)) { b_lo = bp; break; }
        }
        if (b_lo > seg_start) {
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, -1, eff_nfc) != 0) return -1;
        }
        size_t b_hi = dlen;
        size_t scan = k + 1;
        while (scan < dlen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
            scan++;
        }
        int32_t ins_pos = (int32_t)(ids->len - doc_id_start);
        if (fbvec_push(fb, doc_idx, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi, chunk_id) != 0) return -1;
        seg_start = b_hi;
        if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, eff_nfc);
    }
    if (ids->len > INT32_MAX - 16) return -1;
    doc_offs[doc_idx + 1] = (int32_t)ids->len;
    return 0;
}
