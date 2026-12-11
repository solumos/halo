/*
 * Parallel pthread workers for parsing and populating BPE merge hash tables.
 */
#include "bpe_tables.h"

#ifdef __GNUC__
__attribute__((noinline))
#endif
static int merges_vocab_lookup(
    const MergeSliceTask *t, const uint8_t *p, size_t len, uint64_t h, int32_t *out_id
) {
    return vocab_seg_lookup_h(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p, len, h, out_id);
}

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
static inline int is_sp_byte_token(const uint8_t *p, size_t len) {
    if (len != 6u || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return 0;
    uint8_t h0 = p[3], h1 = p[4];
    int ok0 = (h0 >= '0' && h0 <= '9') || (h0 >= 'A' && h0 <= 'F');
    int ok1 = (h1 >= '0' && h1 <= '9') || (h1 >= 'A' && h1 <= 'F');
    return ok0 && ok1;
}
#endif

typedef struct {
    const uint8_t *p1;
    const uint8_t *p2;
    size_t l1;
    size_t l2;
    uint64_t h1;
    uint64_t h2;
    uint64_t h12;
    uint32_t rank;
    uint8_t comb[64];
} MergePrefetchSlot;

static int emit_merge_entry(
    MergeSliceTask *t,
    const uint8_t *p1, size_t l1, uint64_t h1,
    const uint8_t *p2, size_t l2, uint64_t h2,
    const uint8_t *cbuf, uint64_t h12,
    uint32_t rank
) {
    int32_t id1 = -1, id2 = -1, id12 = -1;
    if (merges_vocab_lookup(t, p1, l1, h1, &id1) &&
        merges_vocab_lookup(t, p2, l2, h2, &id2) &&
        merges_vocab_lookup(t, cbuf, l1 + l2, h12, &id12)) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
        if (t->is_sp_mode) {
            if (is_sp_byte_token(p1, l1) || is_sp_byte_token(p2, l2)) {
                t->err = -2;
                return -1;
            }
            int p2_is_u = (l2 >= 3u && p2[0] == 0xE2u && p2[1] == 0x96u && p2[2] == 0x81u);
            if (l1 >= 1u && p2_is_u) {
                t->sp_u_left[p1[l1 - 1u]] = 1u;
            }
            int a_idx = -1, b_idx = -1;
            if (l1 >= 1u && p1[l1 - 1u] < 0x80u && p1[l1 - 1u] != ' ') {
                a_idx = (int)p1[l1 - 1u];
            } else if (l1 >= 3u && p1[l1 - 3u] == 0xE2u && p1[l1 - 2u] == 0x96u && p1[l1 - 1u] == 0x81u) {
                a_idx = ' ';
            }
            if (l2 >= 1u && p2[0] < 0x80u && p2[0] != ' ') {
                b_idx = (int)p2[0];
            } else if (p2_is_u) {
                b_idx = ' ';
            }
            if (a_idx >= 0 && b_idx >= 0) {
                t->sp_cross[a_idx][b_idx >> 6] |= (1ULL << (b_idx & 63));
            }
        }
#endif
        if (t->count == t->cap) {
            size_t ncap = t->cap * 2;
            MergeRec *nm = (MergeRec *)realloc(t->recs, ncap * sizeof(MergeRec));
            if (!nm) { t->err = -1; return -1; }
            t->recs = nm;
            t->cap = ncap;
        }
        uint64_t k = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
        uint64_t h = hash_u64(k);
        t->recs[t->count].key = k;
        t->recs[t->count].hash = h;
        t->recs[t->count].rank = rank;
        t->recs[t->count].merged = id12;
        t->count++;
        t->seg_counts[(uint32_t)(h >> 60)]++;
    }
    return 0;
}

void *bpe_merge_parse_worker(void *arg) {
    MergeSliceTask *t = (MergeSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    t->cap = (end - pos) / 10 + 256;
    t->recs = (MergeRec *)malloc(t->cap * sizeof(MergeRec));
    if (!t->recs) { t->err = -1; return NULL; }
    ByteBuf sc1 = {0}, sc2 = {0}, combined = {0};
    uint32_t local_rank = 0;

    /* 8-ahead software-pipelined prefetch ring over v_map (24 concurrent L3/DRAM prefetches). */
    MergePrefetchSlot ring[8];
    uint32_t ring_head = 0, ring_count = 0;

    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end) break;
        if (s[pos] == ']') { t->err = -1; break; }
        const uint8_t *p1 = NULL, *p2 = NULL;
        size_t l1 = 0, l2 = 0;
        if (s[pos] == '[') {
            pos++;
            skip_ws(s, end, &pos);
            if (bpe_parse_json_string_view_fast(s, end, &pos, &p1, &l1, &sc1) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ',') { t->err = -1; break; }
            pos++;
            skip_ws(s, end, &pos);
            if (bpe_parse_json_string_view_fast(s, end, &pos, &p2, &l2, &sc2) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ']') { t->err = -1; break; }
            pos++;
        } else if (s[pos] == '"') {
            const uint8_t *p_all = NULL;
            size_t l_all = 0;
            if (bpe_parse_json_string_view_fast(s, end, &pos, &p_all, &l_all, &sc1) != 0) { t->err = -1; break; }
            const uint8_t *sp = (const uint8_t *)memchr(p_all, ' ', l_all);
            if (!sp) { t->err = -1; break; }
            p1 = p_all;
            l1 = (size_t)(sp - p_all);
            p2 = sp + 1;
            l2 = l_all - l1 - 1;
        } else {
            t->err = -1;
            break;
        }

        int uses_scratch = (sc1.buf != NULL && p1 == sc1.buf) || (sc2.buf != NULL && p2 == sc2.buf);
        if (!uses_scratch && l1 + l2 <= 64u) {
            if (ring_count == 8u) {
                MergePrefetchSlot *old = &ring[ring_head];
                ring_head = (ring_head + 1u) & 7u;
                ring_count--;
                if (emit_merge_entry(t, old->p1, old->l1, old->h1, old->p2, old->l2, old->h2, old->comb, old->h12, old->rank) != 0) {
                    break;
                }
            }
            uint32_t tail = (ring_head + ring_count) & 7u;
            MergePrefetchSlot *sl = &ring[tail];
            sl->p1 = p1;
            sl->l1 = l1;
            sl->p2 = p2;
            sl->l2 = l2;
            memcpy(sl->comb, p1, l1);
            memcpy(sl->comb + l1, p2, l2);
            sl->h1 = hash_bytes(p1, l1);
            sl->h2 = hash_bytes(p2, l2);
            sl->h12 = hash_bytes(sl->comb, l1 + l2);
            sl->rank = local_rank;
            ring_count++;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&t->v_map[(((uint32_t)(sl->h1 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)sl->h1 & t->v_seg_mask)], 0, 0);
            __builtin_prefetch(&t->v_map[(((uint32_t)(sl->h2 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)sl->h2 & t->v_seg_mask)], 0, 0);
            __builtin_prefetch(&t->v_map[(((uint32_t)(sl->h12 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)sl->h12 & t->v_seg_mask)], 0, 0);
#endif
        } else {
            /* Drain queued entries first so local_rank order stays strictly monotonic, then process escaped/long merge. */
            while (ring_count > 0u) {
                MergePrefetchSlot *old = &ring[ring_head];
                ring_head = (ring_head + 1u) & 7u;
                ring_count--;
                if (emit_merge_entry(t, old->p1, old->l1, old->h1, old->p2, old->l2, old->h2, old->comb, old->h12, old->rank) != 0) {
                    goto loop_done;
                }
            }
            uint8_t stack_comb[256];
            uint8_t *cbuf = stack_comb;
            if (l1 + l2 > sizeof(stack_comb)) {
                combined.len = 0;
                if (bpe_bytebuf_reserve(&combined, l1 + l2) != 0) { t->err = -1; break; }
                cbuf = combined.buf;
            }
            memcpy(cbuf, p1, l1);
            memcpy(cbuf + l1, p2, l2);
            uint64_t h1 = hash_bytes(p1, l1);
            uint64_t h2 = hash_bytes(p2, l2);
            uint64_t h12 = hash_bytes(cbuf, l1 + l2);
            if (emit_merge_entry(t, p1, l1, h1, p2, l2, h2, cbuf, h12, local_rank) != 0) break;
        }
        local_rank++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end) { t->err = -1; break; }
    }
loop_done:
    if (t->err == 0) {
        while (ring_count > 0u) {
            MergePrefetchSlot *old = &ring[ring_head];
            ring_head = (ring_head + 1u) & 7u;
            ring_count--;
            if (emit_merge_entry(t, old->p1, old->l1, old->h1, old->p2, old->l2, old->h2, old->comb, old->h12, old->rank) != 0) {
                break;
            }
        }
    }

    t->entries_total = local_rank;
    free(sc1.buf);
    free(sc2.buf);
    free(combined.buf);
    if (t->err == 0) {
        size_t cur[16];
        size_t acc = 0;
        for (int seg = 0; seg < 16; seg++) {
            t->seg_off[seg] = acc;
            cur[seg] = acc;
            acc += t->seg_counts[seg];
        }
        t->seg_off[16] = acc;
        if (t->count > 0) {
            MergeRec *sorted = (MergeRec *)malloc(t->count * sizeof(MergeRec));
            if (!sorted) { t->err = -1; return NULL; }
            for (size_t i = 0; i < t->count; i++) {
                uint32_t seg = (uint32_t)(t->recs[i].hash >> 60) & 15u;
                sorted[cur[seg]++] = t->recs[i];
            }
            free(t->recs);
            t->recs = sorted;
        }
    }
    return NULL;
}

void *bpe_merge_insert_worker(void *arg) {
    MergeInsertTask *t = (MergeInsertTask *)arg;
    uint32_t seg = t->seg_id;
    uint32_t seg_sz = t->seg_mask + 1u;
    uint32_t base = seg << t->seg_shift;
    /* MERGE_EMPTY_KEY == UINT64_MAX == all 0xFF bytes; memset vectorizes empty-table init. */
    memset(t->merges + base, 0xFF, (size_t)seg_sz * sizeof(MergeSlot));

    int segmented = (t->seg_and == 15u);
    for (int32_t s = 0; s < t->num_slices; s++) {
        MergeSliceTask *sl = &t->slices[s];
        uint32_t rbase = sl->rank_base;
        size_t i0 = segmented ? sl->seg_off[seg] : 0u;
        size_t i1 = segmented ? sl->seg_off[seg + 1] : sl->count;
        for (size_t i = i0; i < i1; i++) {
            if (i + 8u < i1) {
                uint32_t ppos = (uint32_t)sl->recs[i + 8u].hash & t->seg_mask;
                __builtin_prefetch(&t->merges[base + ppos], 1, 0);
            }
            uint64_t k = sl->recs[i].key;
            uint32_t pos = (uint32_t)sl->recs[i].hash & t->seg_mask;
            uint32_t rank = rbase + sl->recs[i].rank;
            int32_t merged = sl->recs[i].merged;
            if (t->merged_id_bits != NULL && (uint32_t)merged < BPE_MERGED_ID_BITS_MAX) {
                uint32_t w = (uint32_t)merged >> 6;
                uint64_t bit = 1ULL << ((uint32_t)merged & 63u);
                if (!(__atomic_load_n(&t->merged_id_bits[w], __ATOMIC_RELAXED) & bit)) {
                    __atomic_fetch_or(&t->merged_id_bits[w], bit, __ATOMIC_RELAXED);
                }
            }
            for (;;) {
                MergeSlot *ms = &t->merges[base + pos];
                if (ms->key == MERGE_EMPTY_KEY) {
                    ms->key = k;
                    ms->rank = rank;
                    ms->merged = merged;
                    break;
                }
                if (ms->key == k) {
                    if (rank < ms->rank) {
                        ms->rank = rank;
                        ms->merged = merged;
                    }
                    break;
                }
                pos = (pos + 1u) & t->seg_mask;
            }
        }
    }
    return NULL;
}
