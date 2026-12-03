/*
 * Inline hot-path BPE merge and L2-resident word-cache helpers shared by bpe_encode.c and bpe_encode_sp.c.
 */
#ifndef HALO_BPE_CACHE_H
#define HALO_BPE_CACHE_H

#include "bpe_types.h"

static inline int merge_lookup(
    const BpeModel *m, int32_t left, int32_t right, uint32_t *out_rank, int32_t *out_merged
) {
    uint64_t k = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint64_t h = hash_u64(k);
    uint32_t base = ((uint32_t)(h >> 60) & m->merge_seg_and) << m->merge_seg_shift;
    uint32_t pos = (uint32_t)h & m->merge_seg_mask;
    for (;;) {
        const MergeSlot *ms = &m->merges[base + pos];
        uint64_t sk = ms->key;
        if (sk == MERGE_EMPTY_KEY) return 0;
        if (sk == k) {
            *out_rank = ms->rank;
            *out_merged = ms->merged;
            return 1;
        }
        pos = (pos + 1u) & m->merge_seg_mask;
    }
}

static inline int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n) {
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

static const uint64_t FAST_LEN_MASK[9] = {
    0ULL,
    0x00000000000000FFULL,
    0x000000000000FFFFULL,
    0x0000000000FFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL,
    0x00FFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
};

static inline uint32_t fast_cache_index(uint64_t w0, size_t wlen) {
    return (uint32_t)(((w0 + (uint64_t)wlen * 0xbf58476d1ce4e5b9ULL) * 0x9e3779b97f4a7c15ULL) >> (64u - FAST_CACHE_BITS));
}

static inline void fast_cache_put(BpeWorkerCache *cache, uint64_t w0, size_t wlen, int32_t val) {
    FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
    fsl->k0 = w0;
    fsl->key_len = (uint32_t)wlen;
    fsl->val = val;
}

static inline void load_short_key16(
    const uint8_t *p, size_t len, size_t avail, uint64_t *o0, uint64_t *o1
) {
    if (__builtin_expect(avail >= 16u, 1)) {
        uint64_t a, b;
        memcpy(&a, p, 8);
        memcpy(&b, p + 8, 8);
        if (len <= 8u) {
            *o0 = a & FAST_LEN_MASK[len];
            *o1 = 0ULL;
        } else {
            *o0 = a;
            *o1 = b & FAST_LEN_MASK[len - 8u];
        }
        return;
    }
    uint8_t buf[16] = {0};
    for (size_t i = 0; i < len; i++) buf[i] = p[i];
    memcpy(o0, buf, 8);
    memcpy(o1, buf + 8, 8);
}

#ifdef __GNUC__
static inline __attribute__((always_inline)) int emit_cache_slot(
#else
static inline int emit_cache_slot(
#endif
    const BpeWorkerCache *cache, const WordCacheSlot *sl, IdVec *out
) {
    uint16_t vn = sl->val_len;
    if (idvec_reserve(out, (int64_t)vn) != 0) return -1;
    if (__builtin_expect(vn == 1u, 1)) {
        out->data[out->len++] = sl->val0;
        return 0;
    }
    if (vn == 2u) {
        out->data[out->len] = sl->val0;
        out->data[out->len + 1] = sl->val1;
        out->len += 2;
        return 0;
    }
    memcpy(out->data + out->len, cache->val_arena + sl->val0, (size_t)vn * sizeof(int32_t));
    out->len += (int64_t)vn;
    return 0;
}

static inline void word_cache_put_short(
    BpeWorkerCache *cache, uint64_t w0, uint64_t w1, uint32_t h32, uint32_t slot_idx,
    size_t wlen, const int32_t *syms, int n
) {
    if (n > 2 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
        bpe_cache_reset(cache);
    }
    uint32_t target = (slot_idx + (h32 & 3u)) & WORD_CACHE_MASK;
    for (int probe = 0; probe < 4; probe++) {
        uint32_t cand = (slot_idx + (uint32_t)probe) & WORD_CACHE_MASK;
        if (cache->slots[cand].hash32 == 0u) { target = cand; break; }
    }
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = w0;
    sl->k1 = w1;
    sl->hash32 = h32;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

static inline void word_cache_put_long(
    BpeWorkerCache *cache, uint64_t h, uint32_t h32, uint32_t slot_idx,
    const uint8_t *word, size_t wlen, const int32_t *syms, int n
) {
    if (cache->key_used + wlen > WORD_CACHE_KEY_CAP ||
        (n > 2 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP)) {
        bpe_cache_reset(cache);
    }
    uint32_t target = (slot_idx + (h32 & 3u)) & WORD_CACHE_MASK;
    for (int probe = 0; probe < 4; probe++) {
        uint32_t cand = (slot_idx + (uint32_t)probe) & WORD_CACHE_MASK;
        if (cache->slots[cand].hash32 == 0u) { target = cand; break; }
    }
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = h;
    sl->k1 = (uint64_t)cache->key_used;
    sl->hash32 = h32;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    memcpy(cache->key_arena + cache->key_used, word, wlen);
    cache->key_used += wlen;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

#endif
