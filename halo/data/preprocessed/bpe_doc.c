/*
 * Single-document BPE dispatch, inline added-token splitting, and NFC gap resolution (compiled at -O2).
 */
#include "bpe_utf8.h"

static inline int encode_segment_mode(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len, int has_nfc, int scan_mode,
    size_t *out_resume_pos
) {
    if (out_resume_pos != NULL) *out_resume_pos = 0;
    int mode = m->regex_mode;
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
    if (mode == BPE_REGEX_SP_REPLACE_SPACE) {
        return bpe_encode_segment_sp(m, cache, s, start, end, out, stop_at_len, scan_mode, out_resume_pos);
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 1
    if (mode == BPE_REGEX_QWEN3) {
        return bpe_encode_segment_qwen3_llama3(
            m, cache, s, start, end, out, stop_at_len, has_nfc, 1, scan_mode, out_resume_pos
        );
    }
    if (mode == BPE_REGEX_LLAMA3) {
        return bpe_encode_segment_qwen3_llama3(
            m, cache, s, start, end, out, stop_at_len, has_nfc, 3, scan_mode, out_resume_pos
        );
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 3
    if (mode == BPE_REGEX_O200K) {
        return bpe_encode_segment_o200k(
            m, cache, s, start, end, out, stop_at_len, has_nfc, scan_mode, out_resume_pos
        );
    }
#endif
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 4
    if (mode == BPE_REGEX_TEKKEN) {
        return bpe_encode_segment_tekken(
            m, cache, s, start, end, out, stop_at_len, has_nfc, scan_mode, out_resume_pos
        );
    }
#endif
    (void)cache;
    (void)s;
    (void)start;
    (void)end;
    (void)out;
    (void)stop_at_len;
    (void)has_nfc;
    (void)scan_mode;
    return -1;
}

static inline int encode_segment(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len, int has_nfc
) {
    return encode_segment_mode(m, cache, s, start, end, out, stop_at_len, has_nfc, 0, NULL);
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
            if (bpe_is_safe_boundary(s, bp, plen)) { b_lo = bp; break; }
        }
        if (b_lo > seg_start) {
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, stop_at, eff_nfc) != 0) return -1;
            if (stop_at >= 0 && (int64_t)ids->len >= stop_at) break;
        }
        size_t b_hi = plen;
        size_t scan = k + 1;
        while (scan < plen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (bpe_is_safe_boundary(s, scan, plen)) { b_hi = scan; break; }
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

    int check_added = (!skip_added && m->num_added > 0);
    size_t resume_pos = 0;
    int can_resume = (!check_added || m->inline_simple_added == 1) && !(flags & BPE_FLAG_NO_INLINE_ADDED);
    if (cache != NULL && dlen >= 64u &&
        (!check_added || m->num_added_starts >= 1) &&
        (cap < 0 || !check_added || (m->inline_simple_added == 1 && !(flags & BPE_FLAG_NO_INLINE_ADDED)))) {
        int scan_mode = !check_added ? 1 : (m->num_added_starts <= 2 ? (1 + m->num_added_starts) : 4);
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap + 2) : -1;
        int rc = encode_segment_mode(
            m, cache, s, 0, dlen, ids, stop_at, eff_nfc, scan_mode, can_resume ? &resume_pos : NULL
        );
        if (rc < 0) return -1;
        if (rc == 0) {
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
        if (!can_resume || resume_pos == 0 || resume_pos >= dlen) {
            ids->len = doc_id_start;
            resume_pos = 0;
        }
    }

    const uint8_t *s_rem = s + resume_pos;
    size_t rem_len = dlen - resume_pos;
    size_t first_uh = rem_len, add_pos = 0, add_len = 0;
    int32_t add_id = -1;
    if (bpe_scan_document(m, s_rem, rem_len, eff_nfc, skip_added, &first_uh, &add_pos, &add_len, &add_id)) {
        if (!m->inline_simple_added || (flags & BPE_FLAG_NO_INLINE_ADDED) || add_id < 0) {
            ids->len = doc_id_start;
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
                    m, cache, s_rem + piece_start, plen, rel_uh, eff_nfc, stop_at, ids, &hit_unhandled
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
            if (piece_start >= rem_len || (stop_at >= 0 && ids->len >= stop_at)) break;
            size_t next_uh = rem_len - piece_start, next_apos = 0, next_alen = 0;
            int32_t next_aid = -1;
            if (!bpe_scan_document(
                    m, s_rem + piece_start, rem_len - piece_start, eff_nfc, 0,
                    &next_uh, &next_apos, &next_alen, &next_aid
                )) {
                if (encode_piece_no_added(
                        m, cache, s_rem + piece_start, rem_len - piece_start, next_uh, eff_nfc, stop_at, ids, &hit_unhandled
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
            piece_uh = (next_uh < rem_len - piece_start) ? (piece_start + next_uh) : rem_len;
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

    if (first_uh == rem_len) {
        /* Clean suffix (no added tokens or non-ASCII NFC hazards): safe to stop once cap tokens are emitted. */
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
        if (encode_segment(m, cache, s_rem, 0, rem_len, ids, stop_at, eff_nfc) != 0) return -1;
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
    size_t seg_start = resume_pos, k = resume_pos + first_uh;
    uint8_t nfc_stack[1024];
    while (seg_start < dlen) {
        if (cap >= 0 && fb->len == doc_fb_start && (int64_t)ids->len >= doc_id_start + (int64_t)cap) break;
        if (k >= dlen) {
            int64_t tail_stop = (cap >= 0 && fb->len == doc_fb_start) ? (doc_id_start + (int64_t)cap) : -1;
            if (encode_segment(m, cache, s, seg_start, dlen, ids, tail_stop, eff_nfc) != 0) return -1;
            break;
        }
        size_t b_lo = seg_start;
        for (size_t bp = k; bp > seg_start; bp--) {
            if (bpe_is_safe_boundary(s, bp, dlen)) { b_lo = bp; break; }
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
            if (bpe_is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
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

    int check_added = (!skip_added && m->num_added > 0);
    size_t resume_pos = 0;
    int can_resume = (!check_added || m->inline_simple_added == 1) && !(flags & BPE_FLAG_NO_INLINE_ADDED);
    if (cache != NULL && dlen >= 64u &&
        (!check_added || m->num_added_starts >= 1) &&
        (cap < 0 || !check_added || (m->inline_simple_added == 1 && !(flags & BPE_FLAG_NO_INLINE_ADDED)))) {
        int scan_mode = !check_added ? 1 : (m->num_added_starts <= 2 ? (1 + m->num_added_starts) : 4);
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap + 2) : -1;
        int rc = encode_segment_mode(
            m, cache, s, 0, dlen, ids, stop_at, eff_nfc, scan_mode, can_resume ? &resume_pos : NULL
        );
        if (rc < 0) return -1;
        if (rc == 0) {
            if (cap >= 0 && ids->len > doc_id_start + (int64_t)cap) {
                ids->len = doc_id_start + (int64_t)cap;
            }
            if (ids->len > INT32_MAX - 16) return -1;
            return 0;
        }
        if (!can_resume || resume_pos == 0 || resume_pos >= dlen) {
            ids->len = doc_id_start;
            resume_pos = 0;
        }
    }

    const uint8_t *s_rem = s + resume_pos;
    size_t rem_len = dlen - resume_pos;
    size_t first_uh = rem_len, add_pos = 0, add_len = 0;
    int32_t add_id = -1;
    if (bpe_scan_document(m, s_rem, rem_len, eff_nfc, skip_added, &first_uh, &add_pos, &add_len, &add_id)) {
        if (!m->inline_simple_added || (flags & BPE_FLAG_NO_INLINE_ADDED) || add_id < 0) {
            ids->len = doc_id_start;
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
                    m, cache, s_rem + piece_start, plen, rel_uh, eff_nfc, stop_at, ids, &hit_unhandled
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
            if (piece_start >= rem_len || (stop_at >= 0 && ids->len >= stop_at)) break;
            size_t next_uh = rem_len - piece_start, next_apos = 0, next_alen = 0;
            int32_t next_aid = -1;
            if (!bpe_scan_document(
                    m, s_rem + piece_start, rem_len - piece_start, eff_nfc, 0,
                    &next_uh, &next_apos, &next_alen, &next_aid
                )) {
                if (encode_piece_no_added(
                        m, cache, s_rem + piece_start, rem_len - piece_start, next_uh, eff_nfc, stop_at, ids, &hit_unhandled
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
            piece_uh = (next_uh < rem_len - piece_start) ? (piece_start + next_uh) : rem_len;
            add_pos = piece_start + next_apos;
            add_len = next_alen;
            add_id = next_aid;
        }
    } else {
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
        int hit_unhandled = 0;
        if (encode_piece_no_added(m, cache, s_rem, rem_len, first_uh, eff_nfc, stop_at, ids, &hit_unhandled) != 0) {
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
