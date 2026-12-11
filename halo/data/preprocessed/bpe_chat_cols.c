/*
 * Lazy-compiled C99 multi-column BFD packer and chat completion-label builders.
 * Isolated from bpe_pack.c so raw-text tokenization never pays compile latency for chat helpers.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_bfd.h"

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
        bfd_scratch_free_inline(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    if (plan.num_frags == 0) {
        bfd_scratch_free_inline(&sc);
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
        bfd_scratch_free_inline(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    for (int32_t c = 0; c < num_cols; c++) {
        size_t nbytes = (size_t)plan.total_ids * (size_t)col_elem_bytes[c];
        res->col_data[c] = (uint8_t *)malloc(nbytes ? nbytes : 1u);
        if (!res->col_data[c]) {
            bfd_scratch_free_inline(&sc);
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
    bfd_scratch_free_inline(&sc);
    return res;
}

