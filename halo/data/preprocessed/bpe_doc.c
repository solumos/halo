/*
 * Single-document BPE dispatch, inline added-token splitting, and NFC gap resolution (compiled at -O0).
 */
#include "bpe_utf8.h"

static inline int is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1], curr = s[b], next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
}

static inline int is_safe_window_cut(const BpeModel *m, const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b >= end) return 0;
    uint8_t prev = s[b - 1];
    if (prev >= 0x80u || (ASCII_CLASS[prev] & CC_ALNUM) == 0) return 0;
    uint8_t curr = s[b];
    if (curr == ' ') {
        if (b + 1 >= end || s[b + 1] >= 0x80u || (ASCII_CLASS[s[b + 1]] & CC_LETTER) == 0) return 0;
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
        if (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE && m->sp_u_left_ok[prev]) return 0;
#else
        (void)m;
#endif
        return 1;
    }
    if (curr == '\n') {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
        if (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE &&
            (m->sp_cross[prev]['\n' >> 6] & (1ULL << ('\n' & 63u)))) {
            return 0;
        }
#else
        (void)m;
#endif
        return 1;
    }
    return 0;
}

static inline int encode_segment(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len, int has_nfc
) {
    int mode = m->regex_mode;
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
    if (mode == BPE_REGEX_SP_REPLACE_SPACE) {
        return bpe_encode_segment_sp(m, cache, s, start, end, out, stop_at_len);
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 1
    if (mode == BPE_REGEX_QWEN3) {
        return bpe_encode_segment_qwen3_llama3(m, cache, s, start, end, out, stop_at_len, has_nfc, 1);
    }
    if (mode == BPE_REGEX_LLAMA3) {
        return bpe_encode_segment_qwen3_llama3(m, cache, s, start, end, out, stop_at_len, has_nfc, 3);
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 3
    if (mode == BPE_REGEX_O200K) {
        return bpe_encode_segment_o200k(m, cache, s, start, end, out, stop_at_len, has_nfc);
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 4
    if (mode == BPE_REGEX_TEKKEN) {
        return bpe_encode_segment_tekken(m, cache, s, start, end, out, stop_at_len, has_nfc);
    }
#endif
    (void)cache;
    (void)s;
    (void)start;
    (void)end;
    (void)out;
    (void)stop_at_len;
    (void)has_nfc;
    return -1;
}

/* Encode a piece [0, plen) guaranteed free of added tokens, resolving NFC gaps inline; sets *hit_unhandled if any
 * gap cannot be resolved natively. */
static int encode_piece_no_added(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t plen, size_t first_uh,
    int eff_nfc, int64_t stop_at, IdVec *ids, int *hit_unhandled
) {
    if (plen == 0) return 0;
    if (first_uh >= plen) {
        return encode_segment(m, cache, s, 0, plen, ids, stop_at, eff_nfc);
    }
    if (!eff_nfc || m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE) {
        *hit_unhandled = 1;
        return 0;
    }
    size_t seg_start = 0, k = first_uh;
    uint8_t nfc_stack[1024];
    while (seg_start < plen) {
        if (k >= plen) {
            return encode_segment(m, cache, s, seg_start, plen, ids, stop_at, eff_nfc);
        }
        size_t b_lo = seg_start;
        for (size_t bp = k; bp > seg_start; bp--) {
            if (is_safe_boundary(s, bp, plen)) { b_lo = bp; break; }
        }
        if (b_lo > seg_start) {
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, stop_at, eff_nfc) != 0) return -1;
            if (stop_at >= 0 && (int64_t)ids->len >= stop_at) break;
        }
        size_t b_hi = plen;
        size_t scan = k + 1;
        while (scan < plen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, plen)) { b_hi = scan; break; }
            scan++;
        }
        int handled_inline = 0;
#if !defined(BPE_NO_NFC)
        if (eff_nfc && m->regex_mode != BPE_REGEX_SP_REPLACE_SPACE) {
            uint8_t *nfc_buf = NULL;
            size_t nfc_len = 0;
            if (bpe_nfc_normalize_utf8(s + b_lo, b_hi - b_lo, nfc_stack, sizeof(nfc_stack), &nfc_buf, &nfc_len) == 0) {
                size_t nfc_uh = nfc_len;
                if (bpe_scan_document(m, nfc_buf, nfc_len, 0, 0, &nfc_uh, NULL, NULL, NULL) == 0 && nfc_uh == nfc_len) {
                    int rc = encode_segment(m, cache, nfc_buf, 0, nfc_len, ids, -1, 0);
                    if (nfc_buf != nfc_stack) free(nfc_buf);
                    if (rc != 0) return -1;
                    handled_inline = 1;
                } else if (nfc_buf != nfc_stack) {
                    free(nfc_buf);
                }
            }
        }
#else
        (void)nfc_stack;
#endif
        if (!handled_inline) {
            *hit_unhandled = 1;
            return 0;
        }
        seg_start = b_hi;
        if (stop_at >= 0 && ids->len >= stop_at) break;
        if (seg_start < plen) k = bpe_find_next_unhandled(s, seg_start, plen, eff_nfc);
    }
    return 0;
}

/* Return 1 if [0, cut) encoded >= cap tokens cleanly without added tokens or unhandled UTF-8/NFC,
 * 0 to fall through to full-document scan, or -1 on error. */
static int try_encode_capped_window(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t dlen,
    int32_t cap, int eff_nfc, int skip_added, int64_t doc_id_start, IdVec *ids
) {
    if (cap <= 0 || cap > (1 << 20)) return 0;
    size_t target = (size_t)cap * 8u;
    if (target < 4096u) target = 4096u;
    size_t pad = (size_t)m->max_added_len + 1u;
    if (dlen <= target + pad + 4096u) return 0;
    size_t cut = 0;
    size_t search_lim = target + 4096u;
    if (search_lim >= dlen) search_lim = dlen - 1u;
    for (size_t p = target; p < search_lim; p++) {
        if (is_safe_window_cut(m, s, p, dlen)) {
            cut = p;
            break;
        }
    }
    if (cut == 0) return 0;
    size_t scan_end = cut + pad;
    if (scan_end > dlen) scan_end = dlen;
    size_t w_uh = scan_end, w_apos = 0, w_alen = 0;
    int32_t w_aid = -1;
    int w_found = bpe_scan_document(
        m, s, scan_end, eff_nfc, skip_added, &w_uh, &w_apos, &w_alen, &w_aid
    );
    if ((w_found && w_apos < cut) || w_uh < cut) return 0;
    int64_t stop_at = doc_id_start + (int64_t)cap;
    if (encode_segment(m, cache, s, 0, cut, ids, stop_at, eff_nfc) != 0) return -1;
    if (ids->len >= stop_at) {
        ids->len = stop_at;
        return 1;
    }
    ids->len = doc_id_start;
    return 0;
}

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

    int w_rc = try_encode_capped_window(m, cache, s, dlen, cap, eff_nfc, skip_added, doc_id_start, ids);
    if (w_rc < 0) return -1;
    if (w_rc > 0) {
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        }
        if (ids->len == doc_id_start) *has_empty_doc = 1;
        if (ids->len > INT32_MAX - 16) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    size_t first_uh = dlen, add_pos = 0, add_len = 0;
    int32_t add_id = -1;
    if (bpe_scan_document(m, s, dlen, eff_nfc, skip_added, &first_uh, &add_pos, &add_len, &add_id)) {
        if (!m->inline_simple_added || (flags & BPE_FLAG_NO_INLINE_ADDED) || add_id < 0) {
            if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
            doc_offs[doc_idx + 1] = (int32_t)ids->len;
            return 0;
        }
        /* Mode 2 means an lstrip=True token exists in the model: scan full doc before truncating. */
        int64_t stop_at = (cap >= 0 && m->inline_simple_added == 1) ? (doc_id_start + (int64_t)cap) : -1;
        size_t piece_start = 0;
        size_t piece_uh = first_uh;
        int hit_unhandled = 0;
        for (;;) {
            size_t plen = add_pos - piece_start;
            size_t rel_uh = (piece_uh < add_pos) ? (piece_uh - piece_start) : plen;
            if (encode_piece_no_added(
                    m, cache, s + piece_start, plen, rel_uh, eff_nfc, stop_at, ids, &hit_unhandled
                ) != 0) {
                return -1;
            }
            if (hit_unhandled) {
                ids->len = doc_id_start;
                if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
                doc_offs[doc_idx + 1] = (int32_t)ids->len;
                return 0;
            }
            if (stop_at >= 0 && ids->len >= stop_at) break;
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = add_id;
            piece_start = add_pos + add_len;
            if (piece_start >= dlen || (stop_at >= 0 && ids->len >= stop_at)) break;
            size_t next_uh = dlen - piece_start, next_apos = 0, next_alen = 0;
            int32_t next_aid = -1;
            if (!bpe_scan_document(
                    m, s + piece_start, dlen - piece_start, eff_nfc, 0,
                    &next_uh, &next_apos, &next_alen, &next_aid
                )) {
                if (encode_piece_no_added(
                        m, cache, s + piece_start, dlen - piece_start, next_uh, eff_nfc, stop_at, ids, &hit_unhandled
                    ) != 0) {
                    return -1;
                }
                if (hit_unhandled) {
                    ids->len = doc_id_start;
                    if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
                    doc_offs[doc_idx + 1] = (int32_t)ids->len;
                    return 0;
                }
                break;
            }
            if (next_aid < 0) {
                ids->len = doc_id_start;
                if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
                doc_offs[doc_idx + 1] = (int32_t)ids->len;
                return 0;
            }
            piece_uh = (next_uh < dlen - piece_start) ? (piece_start + next_uh) : dlen;
            add_pos = piece_start + next_apos;
            add_len = next_alen;
            add_id = next_aid;
        }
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

    if (first_uh == dlen) {
        /* Clean doc (no added tokens or non-ASCII NFC hazards): safe to stop once cap tokens are emitted. */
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

    int32_t doc_fb_start = fb->len;
    size_t seg_start = 0, k = first_uh;
    uint8_t nfc_stack[1024];
    while (seg_start < dlen) {
        if (k >= dlen) {
            int64_t tail_stop = (cap >= 0 && fb->len == doc_fb_start) ? (doc_id_start + (int64_t)cap) : -1;
            if (encode_segment(m, cache, s, seg_start, dlen, ids, tail_stop, eff_nfc) != 0) return -1;
            break;
        }
        size_t b_lo = seg_start;
        for (size_t bp = k; bp > seg_start; bp--) {
            if (is_safe_boundary(s, bp, dlen)) { b_lo = bp; break; }
        }
        if (b_lo > seg_start) {
            int64_t pre_stop = (cap >= 0 && fb->len == doc_fb_start) ? (doc_id_start + (int64_t)cap) : -1;
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, pre_stop, eff_nfc) != 0) return -1;
            if (pre_stop >= 0 && (int64_t)ids->len >= pre_stop) break;
        }
        size_t b_hi = dlen;
        size_t scan = k + 1;
        while (scan < dlen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
            scan++;
        }
        int handled_inline = 0;
#if !defined(BPE_NO_NFC)
        if (eff_nfc && m->regex_mode != BPE_REGEX_SP_REPLACE_SPACE) {
            uint8_t *nfc_buf = NULL;
            size_t nfc_len = 0;
            if (bpe_nfc_normalize_utf8(s + b_lo, b_hi - b_lo, nfc_stack, sizeof(nfc_stack), &nfc_buf, &nfc_len) == 0) {
                size_t nfc_uh = nfc_len;
                if (bpe_scan_document(m, nfc_buf, nfc_len, 0, skip_added, &nfc_uh, NULL, NULL, NULL) == 0 &&
                    nfc_uh == nfc_len) {
                    int rc = encode_segment(m, cache, nfc_buf, 0, nfc_len, ids, -1, 0);
                    if (nfc_buf != nfc_stack) free(nfc_buf);
                    if (rc != 0) return -1;
                    handled_inline = 1;
                } else if (nfc_buf != nfc_stack) {
                    free(nfc_buf);
                }
            }
        }
#else
        (void)nfc_stack;
#endif
        if (!handled_inline) {
            int32_t ins_pos = (int32_t)(ids->len - doc_id_start);
            if (fbvec_push(fb, doc_idx, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi, chunk_id) != 0) return -1;
        }
        seg_start = b_hi;
        if (cap >= 0 && fb->len == doc_fb_start && ids->len >= doc_id_start + (int64_t)cap) break;
        if (seg_start < dlen) k = bpe_find_next_unhandled(s, seg_start, dlen, eff_nfc);
    }
    if (fb->len == doc_fb_start) {
        if (cap >= 0 && ids->len > doc_id_start + (int64_t)cap) {
            ids->len = doc_id_start + (int64_t)cap;
        }
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        }
        if (ids->len == doc_id_start) *has_empty_doc = 1;
    }
    if (ids->len > INT32_MAX - 16) return -1;
    doc_offs[doc_idx + 1] = (int32_t)ids->len;
    return 0;
}

int bpe_encode_span_for_chat(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t dlen,
    int32_t cap, int32_t flags, IdVec *ids, int *out_fallback
) {
    *out_fallback = 0;
    if (dlen == 0) return 0;
    int64_t doc_id_start = ids->len;
    int eff_nfc = (flags & BPE_FLAG_SKIP_NFC) ? 0 : m->has_nfc;
    int skip_added = (flags & BPE_FLAG_SKIP_ADDED) ? 1 : 0;

    int w_rc = try_encode_capped_window(m, cache, s, dlen, cap, eff_nfc, skip_added, doc_id_start, ids);
    if (w_rc < 0) return -1;
    if (w_rc > 0) return (ids->len > INT32_MAX - 16) ? -1 : 0;

    size_t first_uh = dlen, add_pos = 0, add_len = 0;
    int32_t add_id = -1;
    if (bpe_scan_document(m, s, dlen, eff_nfc, skip_added, &first_uh, &add_pos, &add_len, &add_id)) {
        if (!m->inline_simple_added || (flags & BPE_FLAG_NO_INLINE_ADDED) || add_id < 0) {
            *out_fallback = 1;
            return 0;
        }
        int64_t stop_at = (cap >= 0 && m->inline_simple_added == 1) ? (doc_id_start + (int64_t)cap) : -1;
        size_t piece_start = 0;
        size_t piece_uh = first_uh;
        int hit_unhandled = 0;
        for (;;) {
            size_t plen = add_pos - piece_start;
            size_t rel_uh = (piece_uh < add_pos) ? (piece_uh - piece_start) : plen;
            if (encode_piece_no_added(
                    m, cache, s + piece_start, plen, rel_uh, eff_nfc, stop_at, ids, &hit_unhandled
                ) != 0) {
                return -1;
            }
            if (hit_unhandled) {
                ids->len = doc_id_start;
                *out_fallback = 1;
                return 0;
            }
            if (stop_at >= 0 && ids->len >= stop_at) break;
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = add_id;
            piece_start = add_pos + add_len;
            if (piece_start >= dlen || (stop_at >= 0 && ids->len >= stop_at)) break;
            size_t next_uh = dlen - piece_start, next_apos = 0, next_alen = 0;
            int32_t next_aid = -1;
            if (!bpe_scan_document(
                    m, s + piece_start, dlen - piece_start, eff_nfc, 0,
                    &next_uh, &next_apos, &next_alen, &next_aid
                )) {
                if (encode_piece_no_added(
                        m, cache, s + piece_start, dlen - piece_start, next_uh, eff_nfc, stop_at, ids, &hit_unhandled
                    ) != 0) {
                    return -1;
                }
                if (hit_unhandled) {
                    ids->len = doc_id_start;
                    *out_fallback = 1;
                    return 0;
                }
                break;
            }
            if (next_aid < 0) {
                ids->len = doc_id_start;
                *out_fallback = 1;
                return 0;
            }
            piece_uh = (next_uh < dlen - piece_start) ? (piece_start + next_uh) : dlen;
            add_pos = piece_start + next_apos;
            add_len = next_alen;
            add_id = next_aid;
        }
    } else {
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
        int hit_unhandled = 0;
        if (encode_piece_no_added(m, cache, s, dlen, first_uh, eff_nfc, stop_at, ids, &hit_unhandled) != 0) {
            return -1;
        }
        if (hit_unhandled) {
            ids->len = doc_id_start;
            *out_fallback = 1;
            return 0;
        }
    }
    if (cap >= 0 && ids->len > doc_id_start + (int64_t)cap) {
        ids->len = doc_id_start + (int64_t)cap;
    }
    if (ids->len > INT32_MAX - 16) return -1;
    return 0;
}
