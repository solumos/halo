/*
 * Bit-exact C99 single-column int32 Best-Fit Decreasing (BFD) sequence packer
 * matching trl.data_utils._pack_bfd. Multi-column and chat-label helpers live in
 * bpe_pack_chat.c so raw-text bakes do not compile them.
 */
#define _DEFAULT_SOURCE
#include "bpe_bfd.h"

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

void bfd_scratch_free(BfdScratch *sc) {
    bfd_scratch_free_inline(sc);
}

BpePackedResult *bpe_pack_bfd_with_slab(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow, BfdScratch *sc,
    BpeWorkerSlab *slab, int *out_ids_from_slab
) {
    if (out_ids_from_slab) *out_ids_from_slab = 0;
    if (seq_length <= 0 || num_rows < 0) return NULL;
    BpePackedResult *res = (BpePackedResult *)calloc(1, sizeof(BpePackedResult));
    if (!res) return NULL;

    BfdScratch local_sc = {0};
    BfdScratch *use_sc = sc ? sc : &local_sc;

    BfdPlan plan;
    if (bfd_plan_bins(in_offsets, arr_offset, num_rows, seq_length, split_overflow, use_sc, &plan) != 0) {
        if (!sc) bfd_scratch_free_inline(&local_sc);
        bpe_packed_result_free(res);
        return NULL;
    }
    if (plan.num_frags == 0) {
        if (!sc) bfd_scratch_free_inline(&local_sc);
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->offsets || !res->seq_offsets) { bpe_packed_result_free(res); return NULL; }
        return res;
    }

    int from_slab = 0;
    if (slab != NULL && out_ids_from_slab != NULL) {
        res->ids = bpe_slab_alloc_ids(slab, (int64_t)plan.total_ids, &from_slab);
    } else {
        res->ids = (int32_t *)alloc_pack_buf((size_t)plan.total_ids * sizeof(int32_t));
    }
    res->offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)plan.num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    if (!res->ids || !res->offsets || !res->seq_lengths || !res->seq_offsets) {
        if (from_slab) res->ids = NULL;
        if (!sc) bfd_scratch_free_inline(&local_sc);
        bpe_packed_result_free(res);
        return NULL;
    }
    if (out_ids_from_slab) *out_ids_from_slab = from_slab;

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
    if (!sc) bfd_scratch_free_inline(&local_sc);
    return res;
}

BpePackedResult *bpe_pack_bfd_with_scratch(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow, BfdScratch *sc
) {
    return bpe_pack_bfd_with_slab(in_ids, in_offsets, arr_offset, num_rows, seq_length, split_overflow, sc, NULL, NULL);
}

BpePackedResult *bpe_pack_bfd(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow
) {
    return bpe_pack_bfd_with_scratch(in_ids, in_offsets, arr_offset, num_rows, seq_length, split_overflow, NULL);
}
