/*
 * Stack-allocated short-word BPE pair merger, L2-resident 128x128 ASCII initial-pair fast path,
 * and SentencePiece initial-symbol mapping (shared .o between builder and runtime .so).
 */
#include "bpe_types.h"

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
static inline int sp_cp_lookup(const BpeModel *m, uint32_t cp, int32_t *out_id) {
    uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & m->sp_cp_mask;
    for (;;) {
        const SpCpSlot *sl = &m->sp_cp_map[pos];
        if (sl->cp == 0u) return 0;
        if (sl->cp == cp) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & m->sp_cp_mask;
    }
}

size_t bpe_sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms) {
    size_t n = 0, i = 0;
    while (i < wlen) {
        uint8_t c = word[i];
        if (__builtin_expect(c < 0x80u, 1)) {
            syms[n++] = m->sp_ascii_to_id[c];
            i++;
        } else {
            uint32_t cp = 0;
            size_t clen = decode_utf8_cp(word, i, wlen, &cp);
            if (clen == 0) {
                syms[n++] = m->sp_byte_to_id[c];
                i++;
            } else {
                int32_t cid = -1;
                if (sp_cp_lookup(m, cp, &cid)) syms[n++] = cid;
                else for (size_t k = 0; k < clen; k++) syms[n++] = m->sp_byte_to_id[word[i + k]];
                i += clen;
            }
        }
    }
    return n;
}
#endif

static inline int bpe_merge_stack_loop(
    const BpeModel *m, int32_t *syms, uint32_t *pair_rank, int32_t *pair_merged, int n
) {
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
        int has_left = (best_pos > 0);
        int has_right = (best_pos < n - 1);
        if (has_left && has_right) {
            uint64_t kl = ((uint64_t)(uint32_t)syms[best_pos - 1] << 32) | (uint32_t)syms[best_pos];
            uint64_t kr = ((uint64_t)(uint32_t)syms[best_pos] << 32) | (uint32_t)syms[best_pos + 1];
            uint64_t hl = hash_u64(kl);
            uint64_t hr = hash_u64(kr);
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(
                &m->merges[(((uint32_t)(hl >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)hl & m->merge_seg_mask)],
                0, 0
            );
            __builtin_prefetch(
                &m->merges[(((uint32_t)(hr >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)hr & m->merge_seg_mask)],
                0, 0
            );
#endif
            uint32_t r;
            int32_t nid;
            if (merge_lookup_h(m, kl, hl, &r, &nid)) {
                pair_rank[best_pos - 1] = r;
                pair_merged[best_pos - 1] = nid;
            } else {
                pair_rank[best_pos - 1] = UINT32_MAX;
            }
            if (merge_lookup_h(m, kr, hr, &r, &nid)) {
                pair_rank[best_pos] = r;
                pair_merged[best_pos] = nid;
            } else {
                pair_rank[best_pos] = UINT32_MAX;
            }
        } else if (has_left) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[best_pos - 1], syms[best_pos], &r, &nid)) {
                pair_rank[best_pos - 1] = r;
                pair_merged[best_pos - 1] = nid;
            } else {
                pair_rank[best_pos - 1] = UINT32_MAX;
            }
        } else if (has_right) {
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

int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n) {
    if (n <= 1) return n;
    uint32_t pair_rank[STACK_BPE_LIMIT];
    int32_t pair_merged[STACK_BPE_LIMIT];
    uint64_t ks[STACK_BPE_LIMIT];
    uint64_t hs[STACK_BPE_LIMIT];
    int np = n - 1;
    for (int i = 0; i < np; i++) {
        uint64_t k = ((uint64_t)(uint32_t)syms[i] << 32) | (uint32_t)syms[i + 1];
        uint64_t h = hash_u64(k);
        ks[i] = k;
        hs[i] = h;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(
            &m->merges[(((uint32_t)(h >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)h & m->merge_seg_mask)],
            0, 0
        );
#endif
    }
    for (int i = 0; i < np; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup_h(m, ks[i], hs[i], &r, &nid)) {
            pair_rank[i] = r;
            pair_merged[i] = nid;
        } else {
            pair_rank[i] = UINT32_MAX;
            pair_merged[i] = 0;
        }
    }
    return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, n);
}

int bpe_merge_stack_ascii(const BpeModel *m, const uint8_t *word, int n, int32_t *syms) {
    const int32_t *a2id = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE) ? m->sp_ascii_to_id : m->byte_to_id;
    const AsciiPairMerge *tbl = m->ascii_pair;
    if (n == 2) {
        AsciiPairMerge ap = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        if (ap.rank != UINT32_MAX) {
            syms[0] = ap.merged;
            return 1;
        }
        syms[0] = a2id[word[0]];
        syms[1] = a2id[word[1]];
        return 2;
    }
    if (n == 3) {
        AsciiPairMerge ap0 = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        AsciiPairMerge ap1 = tbl[((uint32_t)word[1] << 7) | (uint32_t)word[2]];
        if (ap0.rank == UINT32_MAX && ap1.rank == UINT32_MAX) {
            syms[0] = a2id[word[0]];
            syms[1] = a2id[word[1]];
            syms[2] = a2id[word[2]];
            return 3;
        }
        uint32_t r;
        int32_t nid;
        if (ap0.rank <= ap1.rank) {
            int32_t s2 = a2id[word[2]];
            if (merge_lookup(m, ap0.merged, s2, &r, &nid)) {
                syms[0] = nid;
                return 1;
            }
            syms[0] = ap0.merged;
            syms[1] = s2;
            return 2;
        }
        int32_t s0 = a2id[word[0]];
        if (merge_lookup(m, s0, ap1.merged, &r, &nid)) {
            syms[0] = nid;
            return 1;
        }
        syms[0] = s0;
        syms[1] = ap1.merged;
        return 2;
    }
    if (n == 4) {
        AsciiPairMerge ap0 = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        AsciiPairMerge ap1 = tbl[((uint32_t)word[1] << 7) | (uint32_t)word[2]];
        AsciiPairMerge ap2 = tbl[((uint32_t)word[2] << 7) | (uint32_t)word[3]];
        syms[0] = a2id[word[0]];
        syms[1] = a2id[word[1]];
        syms[2] = a2id[word[2]];
        syms[3] = a2id[word[3]];
        if (ap0.rank == UINT32_MAX && ap1.rank == UINT32_MAX && ap2.rank == UINT32_MAX) return 4;
        uint32_t pair_rank[4] = {ap0.rank, ap1.rank, ap2.rank, UINT32_MAX};
        int32_t pair_merged[4] = {ap0.merged, ap1.merged, ap2.merged, 0};
        return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, 4);
    }
    uint32_t pair_rank[STACK_BPE_LIMIT];
    int32_t pair_merged[STACK_BPE_LIMIT];
    for (int i = 0; i < n; i++) syms[i] = a2id[word[i]];
    for (int i = 0; i < n - 1; i++) {
        AsciiPairMerge ap = tbl[((uint32_t)word[i] << 7) | (uint32_t)word[i + 1]];
        pair_rank[i] = ap.rank;
        pair_merged[i] = ap.merged;
    }
    return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, n);
}
