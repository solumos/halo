/*
 * Bit-exact C99 Best-Fit Decreasing (BFD) sequence packers (single-column int32 and
 * multi-column 1/2/4/8-byte primitive Arrow lists) matching trl.data_utils._pack_bfd.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_types.h"
#ifdef __linux__
#include <sys/mman.h>
#endif

static void *alloc_pack_buf(size_t nbytes) {
    if (nbytes == 0) nbytes = 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 65536u, nbytes) != 0) return NULL;
        (void)madvise(ptr, nbytes, MADV_HUGEPAGE);
        return ptr;
    }
#endif
    return malloc(nbytes);
}

void bpe_packed_result_free(BpePackedResult *res) {
    if (!res) return;
    free(res->ids);
    free(res->offsets);
    free(res->seq_lengths);
    free(res->seq_offsets);
    free(res);
}

void bpe_copy_packed_result(
    const BpePackedResult *res, int32_t *out_ids, int32_t *out_offsets,
    int32_t *out_seq_lengths, int32_t *out_seq_offsets
) {
    if (res->num_ids > 0) memcpy(out_ids, res->ids, (size_t)res->num_ids * sizeof(int32_t));
    memcpy(out_offsets, res->offsets, (size_t)(res->num_bins + 1) * sizeof(int32_t));
    if (res->num_frags > 0) memcpy(out_seq_lengths, res->seq_lengths, (size_t)res->num_frags * sizeof(int32_t));
    memcpy(out_seq_offsets, res->seq_offsets, (size_t)(res->num_bins + 1) * sizeof(int32_t));
}

void bpe_multi_packed_result_free(BpeMultiPackedResult *res) {
    if (!res) return;
    if (res->col_data) {
        for (int32_t c = 0; c < res->num_cols; c++) free(res->col_data[c]);
        free(res->col_data);
    }
    free(res->offsets);
    free(res->seq_lengths);
    free(res->seq_offsets);
    free(res);
}

void bfd_scratch_free(BfdScratch *sc) {
    if (!sc) return;
    free(sc->frag_start);
    free(sc->frag_len);
    free(sc->bin_doc_head);
    free(sc->frag_next);
    free(sc->sorted_idx);
    free(sc->count);
    free(sc->sp_head);
    free(sc->sp_tail);
    free(sc->bin_sp_next);
    free(sc->bin_doc_tail);
    free(sc->tree);
    memset(sc, 0, sizeof(*sc));
}

static int bfd_scratch_ensure(BfdScratch *sc, int32_t num_frags, int32_t seq_length, int32_t tree_size) {
    if (num_frags > sc->frag_cap) {
        int64_t ncap64 = sc->frag_cap ? (int64_t)sc->frag_cap * 2 : 2048;
        while (ncap64 < (int64_t)num_frags) ncap64 *= 2;
        if (ncap64 > INT32_MAX) ncap64 = INT32_MAX;
        int32_t ncap = (int32_t)ncap64;
        int32_t *a0 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a1 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a2 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a3 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a4 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a5 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        int32_t *a6 = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        if (!a0 || !a1 || !a2 || !a3 || !a4 || !a5 || !a6) {
            free(a0); free(a1); free(a2); free(a3); free(a4); free(a5); free(a6);
            return -1;
        }
        free(sc->frag_start); sc->frag_start = a0;
        free(sc->frag_len); sc->frag_len = a1;
        free(sc->bin_doc_head); sc->bin_doc_head = a2;
        free(sc->frag_next); sc->frag_next = a3;
        free(sc->sorted_idx); sc->sorted_idx = a4;
        free(sc->bin_sp_next); sc->bin_sp_next = a5;
        free(sc->bin_doc_tail); sc->bin_doc_tail = a6;
        sc->frag_cap = ncap;
    }
    if (seq_length > sc->seq_cap) {
        int32_t *c0 = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        int32_t *c1 = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        int32_t *c2 = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
        if (!c0 || !c1 || !c2) {
            free(c0); free(c1); free(c2);
            return -1;
        }
        free(sc->count); sc->count = c0;
        free(sc->sp_head); sc->sp_head = c1;
        free(sc->sp_tail); sc->sp_tail = c2;
        sc->seq_cap = seq_length;
    }
    if (tree_size > sc->tree_cap) {
        int32_t *tr = (int32_t *)malloc((size_t)tree_size * 2u * sizeof(int32_t));
        if (!tr) return -1;
        free(sc->tree);
        sc->tree = tr;
        sc->tree_cap = tree_size;
    }
    return 0;
}

static inline void seg_set(int32_t *tree, int32_t tree_size, int32_t val, int32_t set_val) {
    int32_t i = tree_size + val - 1;
    tree[i] = set_val;
    while (i > 1) {
        i >>= 1;
        int32_t l = tree[i << 1], r = tree[(i << 1) + 1];
        tree[i] = l >= r ? l : r;
    }
}

static inline int32_t seg_search(const int32_t *tree, int32_t tree_size, int32_t val) {
    int32_t i = 1;
    while (i < tree_size) {
        if (tree[i << 1] >= val) i = i << 1;
        else i = (i << 1) + 1;
    }
    return tree[i];
}

typedef struct {
    int32_t num_frags;
    int32_t num_bins;
    int64_t total_ids;
} BfdPlan;

/* Plan BFD bin assignments into sc's buffers matching trl.data_utils._pack_bfd bit-for-bit. */
static int bfd_plan_bins(
    const int32_t *in_offsets, int64_t arr_offset, int32_t num_rows,
    int32_t seq_length, int32_t split_overflow, BfdScratch *sc, BfdPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    if (seq_length <= 0 || seq_length > (1 << 29)) return -1;
    int64_t num_frags_64 = 0;
    int64_t total_ids = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            num_frags_64 += ((int64_t)rlen + (int64_t)seq_length - 1) / (int64_t)seq_length;
            total_ids += (int64_t)rlen;
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            num_frags_64 += 1;
            total_ids += (int64_t)flen;
        }
    }
    if (num_frags_64 == 0) return 0;
    if (num_frags_64 > INT32_MAX - 1 || total_ids > INT32_MAX - 1) return -1;

    int32_t num_frags = (int32_t)num_frags_64;
    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    if (bfd_scratch_ensure(sc, num_frags, seq_length, tree_size) != 0) return -1;

    int32_t *frag_start = sc->frag_start;
    int32_t *frag_len = sc->frag_len;
    int32_t *bin_doc_head = sc->bin_doc_head;
    int32_t *frag_next = sc->frag_next;
    int32_t *sorted_idx = sc->sorted_idx;
    int32_t *count = sc->count;
    int32_t *sp_head = sc->sp_head;
    int32_t *sp_tail = sc->sp_tail;
    int32_t *bin_sp_next = sc->bin_sp_next;
    int32_t *bin_doc_tail = sc->bin_doc_tail;
    int32_t *tree = sc->tree;

    memset(count, 0, ((size_t)seq_length + 1u) * sizeof(int32_t));
    memset(tree, 0, (size_t)tree_size * 2u * sizeof(int32_t));

    int32_t fcur = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            int32_t pos = s0;
            while (pos < s1) {
                int32_t rem = s1 - pos;
                int32_t flen = rem < seq_length ? rem : seq_length;
                frag_start[fcur] = pos;
                frag_len[fcur] = flen;
                count[flen]++;
                fcur++;
                pos += flen;
            }
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            frag_start[fcur] = s0;
            frag_len[fcur] = flen;
            count[flen]++;
            fcur++;
        }
    }

    /* Stable descending counting sort (ties preserve ascending fragment index). */
    int32_t acc = 0;
    for (int32_t L = seq_length; L >= 1; L--) {
        int32_t c = count[L];
        count[L] = acc;
        acc += c;
    }
    for (int32_t f = 0; f < num_frags; f++) sorted_idx[count[frag_len[f]]++] = f;

    memset(sp_head, 0xFF, (size_t)(seq_length + 1) * sizeof(int32_t));
    memset(sp_tail, 0xFF, (size_t)(seq_length + 1) * sizeof(int32_t));
    seg_set(tree, tree_size, seq_length, seq_length);
    int32_t num_bins = 0;

    for (int32_t k = 0; k < num_frags; k++) {
        int32_t f = sorted_idx[k];
        int32_t L = frag_len[f];
        int32_t space = seg_search(tree, tree_size, L);
        int32_t b;
        if (space < seq_length) {
            b = sp_head[space];
            sp_head[space] = bin_sp_next[b];
            if (sp_head[space] < 0) {
                sp_tail[space] = -1;
                seg_set(tree, tree_size, space, 0);
            }
            bin_sp_next[b] = -1;
        } else {
            b = num_bins++;
            bin_doc_head[b] = -1;
            bin_doc_tail[b] = -1;
            bin_sp_next[b] = -1;
        }

        frag_next[f] = -1;
        if (bin_doc_tail[b] < 0) bin_doc_head[b] = f;
        else frag_next[bin_doc_tail[b]] = f;
        bin_doc_tail[b] = f;

        int32_t new_space = space - L;
        if (new_space > 0) {
            if (sp_tail[new_space] < 0) {
                sp_head[new_space] = b;
                seg_set(tree, tree_size, new_space, new_space);
            } else {
                bin_sp_next[sp_tail[new_space]] = b;
            }
            sp_tail[new_space] = b;
        }
    }

    plan->num_frags = num_frags;
    plan->num_bins = num_bins;
    plan->total_ids = total_ids;
    return 0;
}

BpePackedResult *bpe_pack_bfd_with_scratch(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow, BfdScratch *sc
) {
    if (seq_length <= 0 || num_rows < 0) return NULL;
    BpePackedResult *res = (BpePackedResult *)calloc(1, sizeof(BpePackedResult));
    if (!res) return NULL;

    BfdScratch local_sc = {0};
    BfdScratch *use_sc = sc ? sc : &local_sc;

    BfdPlan plan;
    if (bfd_plan_bins(in_offsets, arr_offset, num_rows, seq_length, split_overflow, use_sc, &plan) != 0) {
        if (!sc) bfd_scratch_free(&local_sc);
        bpe_packed_result_free(res);
        return NULL;
    }
    if (plan.num_frags == 0) {
        if (!sc) bfd_scratch_free(&local_sc);
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->offsets || !res->seq_offsets) { bpe_packed_result_free(res); return NULL; }
        return res;
    }

    res->ids = (int32_t *)alloc_pack_buf((size_t)plan.total_ids * sizeof(int32_t));
    res->offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)plan.num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    if (!res->ids || !res->offsets || !res->seq_lengths || !res->seq_offsets) {
        if (!sc) bfd_scratch_free(&local_sc);
        bpe_packed_result_free(res);
        return NULL;
    }

    int32_t id_w = 0, sq_w = 0;
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;
    const int32_t *bin_doc_head = use_sc->bin_doc_head;
    const int32_t *frag_next = use_sc->frag_next;
    const int32_t *frag_len = use_sc->frag_len;
    const int32_t *frag_start = use_sc->frag_start;
    for (int32_t b = 0; b < plan.num_bins; b++) {
        for (int32_t f = bin_doc_head[b]; f >= 0; f = frag_next[f]) {
            int32_t flen = frag_len[f];
            memcpy(res->ids + id_w, in_ids + frag_start[f], (size_t)flen * sizeof(int32_t));
            id_w += flen;
            res->seq_lengths[sq_w++] = flen;
        }
        res->offsets[b + 1] = id_w;
        res->seq_offsets[b + 1] = sq_w;
    }
    res->num_ids = (int64_t)id_w;
    res->num_frags = sq_w;
    res->num_bins = plan.num_bins;
    if (!sc) bfd_scratch_free(&local_sc);
    return res;
}

BpePackedResult *bpe_pack_bfd(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow
) {
    return bpe_pack_bfd_with_scratch(in_ids, in_offsets, arr_offset, num_rows, seq_length, split_overflow, NULL);
}

BpeMultiPackedResult *bpe_pack_bfd_columns(
    const uint8_t * const *col_vals,
    const int32_t *col_elem_bytes,
    int32_t num_cols,
    const int32_t *in_offsets,
    int64_t arr_offset,
    int32_t num_rows,
    int32_t seq_length,
    int32_t split_overflow
) {
    if (num_cols <= 0 || seq_length <= 0 || num_rows < 0) return NULL;
    for (int32_t c = 0; c < num_cols; c++) {
        int32_t eb = col_elem_bytes[c];
        if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return NULL;
    }

    BpeMultiPackedResult *res = (BpeMultiPackedResult *)calloc(1, sizeof(BpeMultiPackedResult));
    if (!res) return NULL;
    res->num_cols = num_cols;

    BfdScratch sc = {0};
    BfdPlan plan;
    if (bfd_plan_bins(in_offsets, arr_offset, num_rows, seq_length, split_overflow, &sc, &plan) != 0) {
        bfd_scratch_free(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    if (plan.num_frags == 0) {
        bfd_scratch_free(&sc);
        res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->col_data || !res->offsets || !res->seq_offsets) {
            bpe_multi_packed_result_free(res);
            return NULL;
        }
        return res;
    }

    res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
    res->offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)plan.num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    if (!res->col_data || !res->offsets || !res->seq_lengths || !res->seq_offsets) {
        bfd_scratch_free(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    for (int32_t c = 0; c < num_cols; c++) {
        size_t nbytes = (size_t)plan.total_ids * (size_t)col_elem_bytes[c];
        res->col_data[c] = (uint8_t *)malloc(nbytes ? nbytes : 1u);
        if (!res->col_data[c]) {
            bfd_scratch_free(&sc);
            bpe_multi_packed_result_free(res);
            return NULL;
        }
    }

    int32_t id_w = 0, sq_w = 0;
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;
    for (int32_t b = 0; b < plan.num_bins; b++) {
        for (int32_t f = sc.bin_doc_head[b]; f >= 0; f = sc.frag_next[f]) {
            int32_t flen = sc.frag_len[f];
            int32_t fstart = sc.frag_start[f];
            for (int32_t c = 0; c < num_cols; c++) {
                size_t eb = (size_t)col_elem_bytes[c];
                memcpy(res->col_data[c] + (size_t)id_w * eb, col_vals[c] + (size_t)fstart * eb, (size_t)flen * eb);
            }
            id_w += flen;
            res->seq_lengths[sq_w++] = flen;
        }
        res->offsets[b + 1] = id_w;
        res->seq_offsets[b + 1] = sq_w;
    }
    res->num_ids = (int64_t)id_w;
    res->num_frags = sq_w;
    res->num_bins = plan.num_bins;
    bfd_scratch_free(&sc);
    return res;
}

/* ---------------------- Chat finalize & completion-only labels ------------ */

int32_t bpe_finalize_chat_ids(
    const int32_t *in_ids, const int32_t *in_offs, int32_t num_rows,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t *out_ids, int32_t *out_offs
) {
    int64_t w = 0;
    int32_t kept = 0;
    out_offs[0] = 0;
    int32_t add_bos = (bos_id >= 0) ? 1 : 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offs[i];
        int32_t s1 = in_offs[i + 1];
        int32_t rlen = s1 - s0;
        int32_t closer = (row_closer_id != NULL) ? row_closer_id[i] : -1;
        int32_t add_close = (closer >= 0) ? 1 : 0;
        int64_t flen = (int64_t)rlen + (int64_t)add_bos + (int64_t)add_close;
        if (flen <= 0 || flen > (int64_t)max_length) continue;
        if (w + flen > INT32_MAX - 16) return -1;
        if (add_bos) out_ids[w++] = bos_id;
        if (rlen > 0) {
            memcpy(out_ids + w, in_ids + s0, (size_t)rlen * sizeof(int32_t));
            w += rlen;
        }
        if (add_close) out_ids[w++] = closer;
        kept++;
        out_offs[kept] = (int32_t)w;
    }
    return kept;
}

static inline int is_eos_tok(int32_t tok, const int32_t *eos, int32_t n_eos) {
    for (int32_t k = 0; k < n_eos; k++) {
        if (eos[k] == tok) return 1;
    }
    return 0;
}

typedef struct {
    const int32_t *ids;
    const int32_t *offs;
    const int32_t *resp;
    int32_t resp_len;
    const int32_t *eos;
    int32_t n_eos;
    int32_t include_marker;
    int32_t eos_fallback_to_end;
    int32_t turn_opener;
    int32_t inj_opener;
    int32_t inj_head;
    int32_t inj_closer;
    int32_t ignore_index;
    int32_t *out_labels;
    uint8_t *out_miss;
    int32_t row_start;
    int32_t row_end;
    int err;
} ChatLabelsTask;

static void *chat_labels_worker(void *arg) {
    ChatLabelsTask *t = (ChatLabelsTask *)arg;
    const int32_t *ids = t->ids;
    const int32_t *offs = t->offs;
    const int32_t *resp = t->resp;
    int32_t m = t->resp_len;
    int32_t resp0 = (m > 0) ? resp[0] : -1;
    const int32_t *eos = t->eos;
    int32_t n_eos = t->n_eos;
    int32_t offset = t->include_marker ? 0 : m;
    int32_t eos_fb = t->eos_fallback_to_end;
    int32_t turn_opener = t->turn_opener;
    int32_t inj_opener = t->inj_opener;
    int32_t inj_head = t->inj_head;
    int32_t inj_closer = t->inj_closer;
    int32_t ignore_index = t->ignore_index;
    int32_t *out_labels = t->out_labels;
    uint8_t *out_miss = t->out_miss;

    int32_t m_stack[64];
    int32_t *markers = m_stack;
    int32_t m_cap = 64;

    for (int32_t r = t->row_start; r < t->row_end; r++) {
        int32_t s0 = offs[r];
        int32_t s1 = offs[r + 1];
        int32_t n = s1 - s0;
        const int32_t *seq = ids + s0;
        int32_t *lbl = out_labels + s0;
        for (int32_t k = 0; k < n; k++) lbl[k] = ignore_index;
        if (n <= 0 || m <= 0) {
            out_miss[r] = 0u;
            continue;
        }
        int32_t n_markers = 0;
        for (int32_t i = 0; i <= n - m; i++) {
            if (seq[i] == resp0 && (m == 1 || memcmp(seq + i, resp, (size_t)m * sizeof(int32_t)) == 0)) {
                if (n_markers == m_cap) {
                    int32_t ncap = m_cap * 2;
                    int32_t *nb = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
                    if (!nb) { t->err = 1; break; }
                    memcpy(nb, markers, (size_t)n_markers * sizeof(int32_t));
                    if (markers != m_stack) free(markers);
                    markers = nb;
                    m_cap = ncap;
                }
                markers[n_markers++] = i;
            }
        }
        if (t->err) break;
        if (n_markers == 0) {
            out_miss[r] = 1u;
            continue;
        }
        int has_any_eos = 1;
        if (eos_fb) {
            has_any_eos = 0;
            for (int32_t k = n - 1; k >= 0; k--) {
                if (is_eos_tok(seq[k], eos, n_eos)) { has_any_eos = 1; break; }
            }
        }
        int any_valid_end = 0;
        for (int32_t j = 0; j < n_markers; j++) {
            int32_t start = markers[j];
            int32_t next_start = (j + 1 < n_markers) ? markers[j + 1] : n;
            int32_t upper = next_start;
            if (turn_opener >= 0) {
                for (int32_t k = start + m; k < next_start; k++) {
                    if (seq[k] == turn_opener) {
                        int is_resp = (k + m <= n && memcmp(seq + k, resp, (size_t)m * sizeof(int32_t)) == 0);
                        if (!is_resp) { upper = k; break; }
                    }
                }
            }
            int32_t end = -1;
            if (eos_fb && !has_any_eos) {
                if (n - 1 > start && n - 1 < upper) end = n - 1;
            } else {
                for (int32_t k = start + 1; k < upper; k++) {
                    if (is_eos_tok(seq[k], eos, n_eos)) { end = k; break; }
                }
            }
            if (end >= 0) {
                any_valid_end = 1;
                int32_t sp_s = start + offset;
                if (sp_s <= end) {
                    memcpy(lbl + sp_s, seq + sp_s, (size_t)(end - sp_s + 1) * sizeof(int32_t));
                }
            }
            int32_t stop = end;
            while (inj_opener >= 0 && stop != -1 && seq[stop] == inj_opener) {
                int32_t pos = stop;
                int ok = 1;
                while (pos < upper && (seq[pos] == inj_opener || (inj_head >= 0 && seq[pos] == inj_head))) {
                    int32_t lim = upper;
                    for (int32_t k = pos + 1; k < upper; k++) {
                        if (is_eos_tok(seq[k], eos, n_eos)) { lim = k; break; }
                    }
                    int32_t closer = -1;
                    for (int32_t k = pos + 1; k < lim; k++) {
                        if (seq[k] == inj_closer) { closer = k; break; }
                    }
                    if (closer < 0) { ok = 0; break; }
                    pos = closer + 1;
                }
                if (!ok || pos >= upper) break;
                int32_t resume = pos;
                stop = -1;
                for (int32_t k = resume; k < upper; k++) {
                    if (is_eos_tok(seq[k], eos, n_eos)) { stop = k; break; }
                }
                if (stop >= 0) {
                    any_valid_end = 1;
                    memcpy(lbl + resume, seq + resume, (size_t)(stop - resume + 1) * sizeof(int32_t));
                }
            }
        }
        out_miss[r] = any_valid_end ? 0u : 2u;
    }
    if (markers != m_stack) free(markers);
    return NULL;
}

int bpe_build_chat_labels(
    const int32_t *ids, const int32_t *offs, int32_t num_rows,
    const int32_t *resp, int32_t resp_len, const int32_t *eos, int32_t n_eos,
    int32_t include_marker, int32_t eos_fallback_to_end, int32_t turn_opener,
    int32_t inj_opener, int32_t inj_head, int32_t inj_closer, int32_t ignore_index,
    int32_t num_threads, int32_t *out_labels, uint8_t *out_miss
) {
    if (num_rows <= 0) return 0;
    int32_t threads = num_threads > 1 ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (num_rows < 256) threads = 1;
    if (threads > num_rows) threads = num_rows;

    ChatLabelsTask tasks[16];
    pthread_t tids[16];
    int32_t spawned = 0;
    for (int32_t t = 0; t < threads; t++) {
        int32_t r0 = (int32_t)(((int64_t)num_rows * t) / threads);
        int32_t r1 = (int32_t)(((int64_t)num_rows * (t + 1)) / threads);
        tasks[t].ids = ids;
        tasks[t].offs = offs;
        tasks[t].resp = resp;
        tasks[t].resp_len = resp_len;
        tasks[t].eos = eos;
        tasks[t].n_eos = n_eos;
        tasks[t].include_marker = include_marker;
        tasks[t].eos_fallback_to_end = eos_fallback_to_end;
        tasks[t].turn_opener = turn_opener;
        tasks[t].inj_opener = inj_opener;
        tasks[t].inj_head = inj_head;
        tasks[t].inj_closer = inj_closer;
        tasks[t].ignore_index = ignore_index;
        tasks[t].out_labels = out_labels;
        tasks[t].out_miss = out_miss;
        tasks[t].row_start = r0;
        tasks[t].row_end = r1;
        tasks[t].err = 0;
    }
    for (int32_t t = 1; t < threads; t++) {
        if (pthread_create(&tids[spawned], NULL, chat_labels_worker, &tasks[t]) == 0) spawned++;
        else chat_labels_worker(&tasks[t]);
    }
    chat_labels_worker(&tasks[0]);
    for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    for (int32_t t = 0; t < threads; t++) {
        if (tasks[t].err) return -1;
    }
    return 0;
}
