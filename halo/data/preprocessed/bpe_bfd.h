/*
 * Shared Best-Fit Decreasing (BFD) bin-planning core used by both bpe_pack.c
 * (raw-text fused packer) and bpe_pack_chat.c (lazy multi-column/chat library).
 */
#ifndef HALO_BPE_BFD_H
#define HALO_BPE_BFD_H

#include "bpe_types.h"
#ifdef __linux__
#include <sys/mman.h>
#endif

static inline void *alloc_pack_buf(size_t nbytes) {
    if (nbytes == 0) nbytes = 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 2u << 20, nbytes) != 0) return NULL;
        (void)madvise(ptr, nbytes, MADV_HUGEPAGE);
        return ptr;
    }
#endif
    return malloc(nbytes);
}

static inline void bfd_scratch_free_inline(BfdScratch *sc) {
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

#ifdef __GNUC__
__attribute__((always_inline))
#endif
static inline void seg_set(int32_t *tree, int32_t tree_size, int32_t val, int32_t set_val) {
    int32_t i = tree_size + val - 1;
    tree[i] = set_val;
    while (i > 1) {
        i >>= 1;
        int32_t l = tree[i << 1], r = tree[(i << 1) + 1];
        tree[i] = l >= r ? l : r;
    }
}

#ifdef __GNUC__
__attribute__((always_inline))
#endif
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
    int use_bitset = (seq_length <= 4096);
    int32_t tree_size = 1;
    if (!use_bitset) {
        while (tree_size < seq_length) tree_size <<= 1;
    }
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
    if (!use_bitset) memset(tree, 0, (size_t)tree_size * 2u * sizeof(int32_t));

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
    int32_t num_bins = 0;

    if (use_bitset) {
        /* 520-byte L1d-resident 2-level 64-bit bitset for seq_length <= 4096 (bit-exact with segment tree). */
        uint64_t bits[64];
        memset(bits, 0, sizeof(bits));
        uint32_t sl_idx = (uint32_t)(seq_length - 1);
        uint32_t sl_w = sl_idx >> 6;
        bits[sl_w] = 1ULL << (sl_idx & 63u);
        uint64_t summary = 1ULL << sl_w;

        for (int32_t k = 0; k < num_frags; k++) {
            int32_t f = sorted_idx[k];
            int32_t L = frag_len[f];
            uint32_t q_idx = (uint32_t)(L - 1);
            uint32_t qw = q_idx >> 6;
            uint64_t wm = bits[qw] & (~0ULL << (q_idx & 63u));
            int32_t space;
            if (wm) {
                space = (int32_t)((qw << 6) + (uint32_t)__builtin_ctzll(wm) + 1u);
            } else {
                uint64_t sm = summary & ((qw < 63u) ? (~0ULL << (qw + 1u)) : 0ULL);
                uint32_t nw = (uint32_t)__builtin_ctzll(sm);
                space = (int32_t)((nw << 6) + (uint32_t)__builtin_ctzll(bits[nw]) + 1u);
            }
            int32_t b;
            if (space < seq_length) {
                b = sp_head[space];
                sp_head[space] = bin_sp_next[b];
                if (sp_head[space] < 0) {
                    sp_tail[space] = -1;
                    uint32_t c_idx = (uint32_t)(space - 1);
                    uint32_t cw = c_idx >> 6;
                    bits[cw] &= ~(1ULL << (c_idx & 63u));
                    if (!bits[cw]) summary &= ~(1ULL << cw);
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
                    uint32_t s_idx = (uint32_t)(new_space - 1);
                    uint32_t sw = s_idx >> 6;
                    bits[sw] |= 1ULL << (s_idx & 63u);
                    summary |= 1ULL << sw;
                } else {
                    bin_sp_next[sp_tail[new_space]] = b;
                }
                sp_tail[new_space] = b;
            }
        }
    } else {
        seg_set(tree, tree_size, seq_length, seq_length);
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
    }

    plan->num_frags = num_frags;
    plan->num_bins = num_bins;
    plan->total_ids = total_ids;
    return 0;
}

#endif
