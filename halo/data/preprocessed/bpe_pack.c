/*
 * Bit-exact C99 Best-Fit Decreasing (BFD) sequence packers (single-column int32 and
 * multi-column 1/2/4/8-byte primitive Arrow lists) matching trl.data_utils._pack_bfd.
 */
#include "bpe_types.h"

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
    if (seq_length <= 0 || seq_length > (1 << 30)) return -1;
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

    res->ids = (int32_t *)malloc((size_t)plan.total_ids * sizeof(int32_t));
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
