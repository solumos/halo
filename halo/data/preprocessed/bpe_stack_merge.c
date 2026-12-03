/*
 * Stack-allocated BPE pair merger for short words (<=64 initial symbols).
 */
#include "bpe_types.h"

int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n) {
    if (n <= 1) return n;
    uint32_t pair_rank[STACK_BPE_LIMIT];
    int32_t pair_merged[STACK_BPE_LIMIT];
    for (int i = 0; i < n - 1; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup(m, syms[i], syms[i + 1], &r, &nid)) {
            pair_rank[i] = r;
            pair_merged[i] = nid;
        } else {
            pair_rank[i] = UINT32_MAX;
            pair_merged[i] = 0;
        }
    }
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        int best_pos = -1;
        for (int i = 0; i < n - 1; i++) {
            if (pair_rank[i] < best_rank) {
                best_rank = pair_rank[i];
                best_pos = i;
            }
        }
        if (best_pos < 0) break;
        syms[best_pos] = pair_merged[best_pos];
        for (int i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
        for (int i = best_pos; i < n - 2; i++) {
            pair_rank[i] = pair_rank[i + 1];
            pair_merged[i] = pair_merged[i + 1];
        }
        n--;
        if (best_pos > 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[best_pos - 1], syms[best_pos], &r, &nid)) {
                pair_rank[best_pos - 1] = r;
                pair_merged[best_pos - 1] = nid;
            } else {
                pair_rank[best_pos - 1] = UINT32_MAX;
            }
        }
        if (best_pos < n - 1) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[best_pos], syms[best_pos + 1], &r, &nid)) {
                pair_rank[best_pos] = r;
                pair_merged[best_pos] = nid;
            } else {
                pair_rank[best_pos] = UINT32_MAX;
            }
        }
    }
    return n;
}
