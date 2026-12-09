/*
 * Out-of-line BPE / SentencePiece-BPE word encoder (cache-miss merge, secondary 4-way word cache).
 */
#include "bpe_types.h"

/* ---------------------- Inline L2-resident word-cache helpers ------------ */

static inline void fast_cache_put(
    BpeWorkerCache *cache, uint64_t w0, size_t wlen, int32_t val0, int32_t val1, int n
) {
    if (wlen < 2u || wlen > 8u || (unsigned)(n - 1) > 1u) return;
    if (val0 < 0 || (uint32_t)val0 > FAST_META_VAL0_MASK) return;
    FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
    fsl->k0 = w0;
    fsl->meta = ((uint32_t)wlen << FAST_META_LEN_SHIFT) | (n == 2 ? FAST_META_PAIR_BIT : 0u) | (uint32_t)val0;
    fsl->val1 = (n == 2) ? val1 : 0;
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

static inline void word_cache_put_short(
    BpeWorkerCache *cache, uint64_t w0, uint64_t w1, uint32_t h32, uint32_t slot_idx,
    size_t wlen, const int32_t *syms, int n
) {
    if (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
        bpe_cache_reset(cache);
    }
    uint32_t target = slot_idx + 1u + ((h32 >> 1) % 3u);
    int is_way0_hot = (wlen > 8u && (unsigned)(n - 1) <= 2u);
    WordCacheSlot *w0_sl = &cache->slots[slot_idx];
    if (is_way0_hot && w0_sl->key_len != 0u &&
        (w0_sl->key_len <= 8u || w0_sl->key_len > 16u || (unsigned)(w0_sl->val_len - 1u) > 2u)) {
        /* Evict non-9..16B occupant out of way 0 into ways 1..3 so hot 9..16B words never starve. */
        uint32_t demote = target;
        for (uint32_t probe = 1u; probe < 4u; probe++) {
            uint32_t cand = slot_idx + probe;
            if (cache->slots[cand].key_len == 0u) { demote = cand; break; }
        }
        cache->slots[demote] = *w0_sl;
        target = slot_idx;
    } else {
        for (uint32_t probe = 0u; probe < 4u; probe++) {
            uint32_t cand = slot_idx + probe;
            if (cache->slots[cand].key_len == 0u) { target = cand; break; }
        }
    }
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = w0;
    sl->k1 = w1;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
        sl->val2 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = 0;
    } else if (n == 3) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = syms[2];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        sl->val2 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

/* ---------------------- Cold direct-vocab lookup & long-word encoder ----- */

#ifdef __GNUC__
__attribute__((noinline))
#endif
int bpe_direct_vocab_lookup(
    const DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    if (len == 0u || len > 255u) return 0;
    uint64_t h = hash_bytes(key, len);
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len <= 8u, 1)) {
        uint32_t want_len = (uint32_t)len;
        uint64_t k64 = bpe_load_u64_zpad(key, len);
        for (;;) {
            const DirectVocabSlot *sl = &slots[base + pos];
            if (sl->off_len == 0u) return 0;
            if (sl->off_len == want_len && sl->data == k64) {
                *out_id = sl->id;
                return 1;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t want_len = (uint32_t)len;
    for (;;) {
        const DirectVocabSlot *sl = &slots[base + pos];
        if (sl->off_len == 0u) return 0;
        if (sl->data == h && (sl->off_len & 0xFFu) == want_len &&
            memcmp(arena + (sl->off_len >> 8), key, len) == 0) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

static void word_cache_put_long(
    BpeWorkerCache *cache, uint64_t h, uint32_t h32, uint32_t slot_idx,
    const uint8_t *word, size_t wlen, const int32_t *syms, int n
) {
    if (cache->key_used + wlen > WORD_CACHE_KEY_CAP ||
        (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP)) {
        bpe_cache_reset(cache);
    }
    /* Protect ways 0..1 (inline 9..16B cache line) and place 17..64B entries in ways 2..3. */
    uint32_t target = slot_idx + 2u + ((h32 >> 1) & 1u);
    if (cache->slots[slot_idx + 2u].key_len == 0u) target = slot_idx + 2u;
    else if (cache->slots[slot_idx + 3u].key_len == 0u) target = slot_idx + 3u;
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = h;
    sl->k1 = (uint64_t)cache->key_used;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    memcpy(cache->key_arena + cache->key_used, word, wlen);
    cache->key_used += wlen;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
        sl->val2 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = 0;
    } else if (n == 3) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = syms[2];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        sl->val2 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

/* ---------------------- Long-word priority-queue BPE merge --------------- */

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} BpeNode;

typedef struct {
    uint32_t rank;
    int32_t  pos;
    int32_t  right_pos;
    int32_t  left_id;
    int32_t  right_id;
    int32_t  new_id;
} HeapItem;

static inline int heap_less(const HeapItem *a, const HeapItem *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->pos < b->pos);
}

static int heap_push(HeapItem **hp, size_t *hlen, size_t *hcap, HeapItem item) {
    if (*hlen == *hcap) {
        size_t ncap = *hcap ? (*hcap) * 2 : 256;
        HeapItem *nh = (HeapItem *)realloc(*hp, ncap * sizeof(HeapItem));
        if (!nh) return -1;
        *hp = nh;
        *hcap = ncap;
    }
    size_t i = (*hlen)++;
    HeapItem *h = *hp;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (!heap_less(&item, &h[parent])) break;
        h[i] = h[parent];
        i = parent;
    }
    h[i] = item;
    return 0;
}

static HeapItem heap_pop(HeapItem *h, size_t *hlen) {
    HeapItem top = h[0];
    size_t n = --(*hlen);
    if (n == 0) return top;
    HeapItem last = h[n];
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t best = (r < n && heap_less(&h[r], &h[l])) ? r : l;
        if (!heap_less(&h[best], &last)) break;
        h[i] = h[best];
        i = best;
    }
    h[i] = last;
    return top;
}

static int bpe_merge_long_ids(const BpeModel *m, const int32_t *init_ids, size_t n, IdVec *out) {
    if (n == 0) return 0;
    if (n == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = init_ids[0];
        return 0;
    }
    if (n > (size_t)INT32_MAX) return -1;
    BpeNode *nodes = (BpeNode *)malloc(n * sizeof(BpeNode));
    if (!nodes) return -1;
    for (size_t i = 0; i < n; i++) {
        nodes[i].id = init_ids[i];
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup(m, nodes[i].id, nodes[i + 1].id, &r, &nid)) {
            HeapItem it = {r, (int32_t)i, (int32_t)(i + 1), nodes[i].id, nodes[i + 1].id, nid};
            if (heap_push(&heap, &hlen, &hcap, it) != 0) { free(heap); free(nodes); return -1; }
        }
    }
    while (hlen > 0) {
        HeapItem it = heap_pop(heap, &hlen);
        int32_t p = it.pos;
        int32_t rp = nodes[p].next;
        if (rp != it.right_pos || rp < 0) continue;
        if (nodes[p].id != it.left_id || nodes[rp].id != it.right_id) continue;

        nodes[p].id = it.new_id;
        nodes[rp].id = -1;
        int32_t rn = nodes[rp].next;
        nodes[p].next = rn;
        if (rn >= 0) nodes[rn].prev = p;

        int32_t lp = nodes[p].prev;
        if (lp >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[lp].id, nodes[p].id, &r, &nid)) {
                HeapItem nit = {r, lp, p, nodes[lp].id, nodes[p].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
        if (rn >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[p].id, nodes[rn].id, &r, &nid)) {
                HeapItem nit = {r, p, rn, nodes[p].id, nodes[rn].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
    }
    free(heap);

    size_t count = 0;
    for (int32_t p = 0; p >= 0; p = nodes[p].next) count++;
    if (idvec_reserve(out, (int64_t)count) != 0) { free(nodes); return -1; }
    for (int32_t p = 0; p >= 0; p = nodes[p].next) out->data[out->len++] = nodes[p].id;
    free(nodes);
    return 0;
}

int bpe_encode_word_long(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out
) {
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#elif defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY == 5
    const int is_sp = 1;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    if (wlen > WORD_CACHE_MAX_WORD) {
        if (!is_sp && m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (bpe_direct_vocab_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                if (idvec_reserve(out, 1) != 0) return -1;
                out->data[out->len++] = direct_id;
                return 0;
            }
        }
        if (wlen > (size_t)INT32_MAX) return -1;
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t init_n;
        if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            init_n = bpe_sp_map_initial_symbols(m, word, wlen, init_ids);
#else
            free(init_ids);
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
            init_n = wlen;
        }
        int rc = bpe_merge_long_ids(m, init_ids, init_n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (cache != NULL) {
        /* Long words (>16B) are stored strictly in ways 2..3 so ways 0..1 stay dedicated to inline 9..16B words. */
        for (uint32_t probe = 2u; probe < 4u; probe++) {
            const WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) continue;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return bpe_emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    uint8_t hi = 0;
    for (size_t i = 0; i < wlen; i++) hi |= word[i];
    int is_ascii = ((hi & 0x80u) == 0u);
    if (m->direct_vocab != NULL && (m->ignore_merges || is_ascii)) {
        int32_t direct_id = -1;
        if (bpe_direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        if (is_ascii && m->ascii_pair != NULL) {
            n = bpe_merge_stack_ascii(m, word, (int)wlen, syms);
        } else if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
#else
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}

/* ---------------------- Out-of-line ByteLevel & SP-BPE word encoder ------ */

int bpe_encode_word_slow(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#elif defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY == 5
    const int is_sp = 1;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    if (wlen == 1u) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = is_sp
            ? (word[0] < 0x80u ? m->sp_ascii_to_id[word[0]] : m->sp_byte_to_id[word[0]])
            : m->byte_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen > 16u, 0)) {
        return bpe_encode_word_long(m, cache, word, wlen, out);
    }
    uint64_t w0, w1;
    load_short_key16(word, wlen, avail, &w0, &w1);
    uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (__builtin_expect(cache != NULL, 1)) {
        for (uint32_t probe = 0u; probe < 4u; probe++) {
            WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) break;
            if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                if (wlen <= 8u && (unsigned)(sl->val_len - 1u) <= 1u) {
                    fast_cache_put(cache, w0, wlen, sl->val0, sl->val1, (int)sl->val_len);
                } else if (wlen > 8u && probe > 0u && (unsigned)(sl->val_len - 1u) <= 2u) {
                    WordCacheSlot tmp = cache->slots[slot_idx];
                    cache->slots[slot_idx] = *sl;
                    *sl = tmp;
                    sl = &cache->slots[slot_idx];
                }
                return bpe_emit_cache_slot(cache, sl, out);
            }
        }
    }
    int32_t syms[16];
    int n = 0;
    int is_ascii = (((w0 | w1) & 0x8080808080808080ULL) == 0ULL);
    if (wlen == 2u && is_ascii && m->ascii_pair != NULL && !m->ignore_merges) {
        AsciiPairMerge ap = m->ascii_pair[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        if (ap.rank != UINT32_MAX) {
            syms[0] = ap.merged;
            n = 1;
        } else {
            syms[0] = is_sp ? m->sp_ascii_to_id[word[0]] : m->byte_to_id[word[0]];
            syms[1] = is_sp ? m->sp_ascii_to_id[word[1]] : m->byte_to_id[word[1]];
            n = 2;
        }
    } else if (m->direct_vocab != NULL && (m->ignore_merges || (wlen >= 4u && is_ascii))) {
        int32_t direct_id = -1;
        if (bpe_direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        if (is_ascii && m->ascii_pair != NULL) {
            n = bpe_merge_stack_ascii(m, word, (int)wlen, syms);
        } else if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
#else
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
    }
    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) {
        if (wlen <= 8u && (unsigned)(n - 1) <= 1u) {
            fast_cache_put(cache, w0, wlen, syms[0], n == 2 ? syms[1] : 0, n);
        }
        word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
    }
    return 0;
}
