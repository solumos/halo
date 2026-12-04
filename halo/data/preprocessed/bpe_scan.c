/*
 * AVX2/SSE2 added-token & UTF-8 document scanner and single-document encoding dispatcher.
 */
#include "bpe_utf8.h"

static inline int is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1], curr = s[b], next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
}

static inline int encode_segment(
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
    if (mode == BPE_REGEX_O200K) {
        return bpe_encode_segment_o200k_tekken(m, cache, s, start, end, out, stop_at_len, has_nfc, 1, 3);
    }
    return bpe_encode_segment_o200k_tekken(m, cache, s, start, end, out, stop_at_len, has_nfc, 0, 1);
}

static inline int match_added_at(
    const BpeModel *m, const uint8_t *s, size_t i, size_t len, size_t *out_len, int32_t *out_id
) {
    uint8_t b0 = s[i];
    uint8_t t = m->trig1[b0];
    size_t best_len = 0;
    int32_t best_id = -1;
    if ((t & 2u) && i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
        if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
            uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
            for (int32_t e = m->added_pair_head[bucket]; e >= 0; e = m->added_entries[e].next) {
                uint32_t alen = m->added_entries[e].len;
                if (alen > best_len && i + alen <= len &&
                    memcmp(s + i, m->added_arena + m->added_entries[e].off, alen) == 0) {
                    best_len = (size_t)alen;
                    best_id = m->added_entries[e].id;
                    if (!out_len) return 1;
                }
            }
        }
    }
    if (best_len == 0 && (t & 1u)) {
        best_len = 1u;
        best_id = m->added_1b_id[b0];
    }
    if (best_len > 0) {
        if (out_len) *out_len = best_len;
        if (out_id) *out_id = best_id;
        return 1;
    }
    return 0;
}

#ifdef __GNUC__
static __attribute__((noinline)) int scan_document(
#else
static int scan_document(
#endif
    const BpeModel *m, const uint8_t *s, size_t len, int has_nfc, int skip_added,
    size_t *first_unhandled, size_t *added_pos, size_t *added_len, int32_t *added_id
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
#if defined(HALO_BPE_AVX2)
    int n_starts = check_added ? m->num_added_starts : 0;
    int use_simd = (n_starts <= 8);
    bpe_v32c va[8];
    if (use_simd) {
        for (int k = 0; k < n_starts; k++) va[k] = bpe_v32_splat((char)m->added_starts[k]);
    }
#elif defined(HALO_BPE_SSE2)
    int n_starts = check_added ? m->num_added_starts : 0;
    int use_simd = (n_starts <= 8);
    bpe_v16c vs[8];
    if (use_simd) {
        for (int k = 0; k < n_starts; k++) vs[k] = bpe_v16_splat((char)m->added_starts[k]);
    }
#endif
    while (i < len) {
#if defined(HALO_BPE_AVX2)
        if (use_simd) {
            if (!is_sp && n_starts == 1) {
                while (i + 32 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    unsigned mask = bpe_v32_movemask(v | (v == va[0]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            } else if (!is_sp && n_starts == 2) {
                while (i + 32 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    unsigned mask = bpe_v32_movemask(v | (v == va[0]) | (v == va[1]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            } else if (!is_sp && n_starts == 0) {
                while (i + 32 <= len) {
                    unsigned mask = bpe_v32_movemask(bpe_v32_loadu(s + i));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            } else if (is_sp && n_starts == 1) {
                while (i + 32 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    unsigned mask = bpe_v32_movemask(v == va[0]);
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            } else {
                while (i + 32 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    bpe_v32c hit = is_sp ? bpe_v32_splat(0) : v;
                    for (int k = 0; k < n_starts; k++) hit |= (v == va[k]);
                    unsigned mask = bpe_v32_movemask(hit);
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            }
            if (i >= len) break;
        }
#elif defined(HALO_BPE_SSE2)
        if (use_simd) {
            if (!is_sp && n_starts == 1) {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    unsigned mask = bpe_v16_movemask(v | (v == vs[0]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else if (!is_sp && n_starts == 2) {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    unsigned mask = bpe_v16_movemask(v | (v == vs[0]) | (v == vs[1]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else if (!is_sp && n_starts == 0) {
                while (i + 16 <= len) {
                    unsigned mask = bpe_v16_movemask(bpe_v16_loadu(s + i));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    bpe_v16c hit = is_sp ? bpe_v16_splat(0) : v;
                    for (int k = 0; k < n_starts; k++) hit |= (v == vs[k]);
                    unsigned mask = bpe_v16_movemask(hit);
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            }
            if (i >= len) break;
        }
#endif
        uint8_t f = flags[s[i]];
        if (!f) { i++; continue; }
        if (check_added && (f & 1u) && match_added_at(m, s, i, len, added_len, added_id)) {
            *first_unhandled = unhandled;
            if (added_pos) *added_pos = i;
            return 1;
        }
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
#if defined(HALO_BPE_AVX2)
        while (i + 32 <= end) {
            unsigned mask = bpe_v32_movemask(bpe_v32_loadu(s + i));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 32;
        }
#elif defined(HALO_BPE_SSE2)
        while (i + 16 <= end) {
            unsigned mask = bpe_v16_movemask(bpe_v16_loadu(s + i));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 16;
        }
#else
        while (i + 8 <= end) {
            uint64_t w;
            memcpy(&w, s + i, 8);
            if (w & 0x8080808080808080ULL) break;
            i += 8;
        }
#endif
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

/* Encode a piece [0, plen) guaranteed free of added tokens, resolving NFC gaps inline; sets *hit_unhandled if any
 * gap cannot be resolved natively. */
#ifdef __GNUC__
static __attribute__((noinline)) int encode_piece_no_added(
#else
static int encode_piece_no_added(
#endif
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
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, -1, eff_nfc) != 0) return -1;
        }
        size_t b_hi = plen;
        size_t scan = k + 1;
        while (scan < plen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, plen)) { b_hi = scan; break; }
            scan++;
        }
        int handled_inline = 0;
        if (eff_nfc && m->regex_mode != BPE_REGEX_SP_REPLACE_SPACE) {
            uint8_t *nfc_buf = NULL;
            size_t nfc_len = 0;
            if (bpe_nfc_normalize_utf8(s + b_lo, b_hi - b_lo, nfc_stack, sizeof(nfc_stack), &nfc_buf, &nfc_len) == 0) {
                size_t nfc_uh = nfc_len;
                if (scan_document(m, nfc_buf, nfc_len, 0, 0, &nfc_uh, NULL, NULL, NULL) == 0 && nfc_uh == nfc_len) {
                    int rc = encode_segment(m, cache, nfc_buf, 0, nfc_len, ids, -1, 0);
                    if (nfc_buf != nfc_stack) free(nfc_buf);
                    if (rc != 0) return -1;
                    handled_inline = 1;
                } else if (nfc_buf != nfc_stack) {
                    free(nfc_buf);
                }
            }
        }
        if (!handled_inline) {
            *hit_unhandled = 1;
            return 0;
        }
        seg_start = b_hi;
        if (stop_at >= 0 && ids->len >= stop_at) break;
        if (seg_start < plen) k = find_next_unhandled(s, seg_start, plen, eff_nfc);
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

    size_t first_uh = dlen, add_pos = 0, add_len = 0;
    int32_t add_id = -1;
    if (scan_document(m, s, dlen, eff_nfc, skip_added, &first_uh, &add_pos, &add_len, &add_id)) {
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
            if (!scan_document(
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
        /* Mode 2 means an lstrip=True token exists in the model: scan full doc before truncating. */
        int64_t stop_at = (cap >= 0 && m->inline_simple_added == 1) ? (doc_id_start + (int64_t)cap) : -1;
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
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, -1, eff_nfc) != 0) return -1;
        }
        size_t b_hi = dlen;
        size_t scan = k + 1;
        while (scan < dlen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
            scan++;
        }
        int handled_inline = 0;
        if (eff_nfc && m->regex_mode != BPE_REGEX_SP_REPLACE_SPACE) {
            uint8_t *nfc_buf = NULL;
            size_t nfc_len = 0;
            if (bpe_nfc_normalize_utf8(s + b_lo, b_hi - b_lo, nfc_stack, sizeof(nfc_stack), &nfc_buf, &nfc_len) == 0) {
                size_t nfc_uh = nfc_len;
                if (scan_document(m, nfc_buf, nfc_len, 0, skip_added, &nfc_uh, NULL, NULL, NULL) == 0 &&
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
        if (!handled_inline) {
            int32_t ins_pos = (int32_t)(ids->len - doc_id_start);
            if (fbvec_push(fb, doc_idx, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi, chunk_id) != 0) return -1;
        }
        seg_start = b_hi;
        if (cap >= 0 && fb->len == doc_fb_start && ids->len >= doc_id_start + (int64_t)cap) break;
        if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, eff_nfc);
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
