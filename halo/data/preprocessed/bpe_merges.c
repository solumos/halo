/*
 * Parallel pthread workers for parsing and populating BPE merge hash tables.
 */
#include "bpe_tables.h"

static inline int is_sp_byte_token(const uint8_t *p, size_t len) {
    if (len != 6u || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return 0;
    uint8_t h0 = p[3], h1 = p[4];
    int ok0 = (h0 >= '0' && h0 <= '9') || (h0 >= 'A' && h0 <= 'F');
    int ok1 = (h1 >= '0' && h1 <= '9') || (h1 >= 'A' && h1 <= 'F');
    return ok0 && ok1;
}

void *bpe_merge_parse_worker(void *arg) {
    MergeSliceTask *t = (MergeSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    size_t init_cap = ((end - pos) / 10u + 256u) / 16u + 32u;
    ByteBuf sc1 = {0}, sc2 = {0}, combined = {0};
    uint32_t local_rank = 0;

    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end) break;
        if (s[pos] == ']') { t->err = -1; break; }
        const uint8_t *p1 = NULL, *p2 = NULL;
        size_t l1 = 0, l2 = 0;
        if (s[pos] == '[') {
            pos++;
            skip_ws(s, end, &pos);
            if (bpe_parse_json_string_view(s, end, &pos, &p1, &l1, &sc1) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ',') { t->err = -1; break; }
            pos++;
            skip_ws(s, end, &pos);
            if (bpe_parse_json_string_view(s, end, &pos, &p2, &l2, &sc2) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ']') { t->err = -1; break; }
            pos++;
        } else if (s[pos] == '"') {
            const uint8_t *p_all = NULL;
            size_t l_all = 0;
            if (bpe_parse_json_string_view(s, end, &pos, &p_all, &l_all, &sc1) != 0) { t->err = -1; break; }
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
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&t->v_map[(((uint32_t)(h1 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)h1 & t->v_seg_mask)], 0, 0);
        __builtin_prefetch(&t->v_map[(((uint32_t)(h2 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)h2 & t->v_seg_mask)], 0, 0);
        __builtin_prefetch(&t->v_map[(((uint32_t)(h12 >> 60) & t->v_seg_and) << t->v_seg_shift) + ((uint32_t)h12 & t->v_seg_mask)], 0, 0);
#endif
        int32_t id1 = -1, id2 = -1, id12 = -1;
        if (vocab_seg_lookup_h(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p1, l1, h1, &id1) &&
            vocab_seg_lookup_h(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p2, l2, h2, &id2) &&
            vocab_seg_lookup_h(
                t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, cbuf, l1 + l2, h12, &id12
            )) {
            if (t->is_sp_mode) {
                if (is_sp_byte_token(p1, l1) || is_sp_byte_token(p2, l2)) {
                    t->err = -2;
                    break;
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
            uint64_t k = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
            uint64_t h = hash_u64(k);
            if (bpe_push_merge_seg(
                    t->seg_recs, t->seg_counts, t->seg_caps, init_cap,
                    k, h, local_rank, id12
                ) != 0) {
                t->err = -1;
                break;
            }
            t->count++;
        }
        local_rank++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end) { t->err = -1; break; }
    }

    t->entries_total = local_rank;
    free(sc1.buf);
    free(sc2.buf);
    free(combined.buf);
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
    uint32_t b_lo = segmented ? seg : 0u;
    uint32_t b_hi = segmented ? (seg + 1u) : 16u;
    for (int32_t s = 0; s < t->num_slices; s++) {
        MergeSliceTask *sl = &t->slices[s];
        uint32_t rbase = sl->rank_base;
        for (uint32_t b = b_lo; b < b_hi; b++) {
            const MergeRec *recs = sl->seg_recs[b];
            size_t n = sl->seg_counts[b];
            for (size_t i = 0; i < n; i++) {
                uint64_t k = recs[i].key;
                uint32_t pos = (uint32_t)recs[i].hash & t->seg_mask;
                uint32_t rank = rbase + recs[i].rank;
                for (;;) {
                    MergeSlot *ms = &t->merges[base + pos];
                    if (ms->key == MERGE_EMPTY_KEY) {
                        ms->key = k;
                        ms->rank = rank;
                        ms->merged = recs[i].merged;
                        break;
                    }
                    if (ms->key == k) {
                        if (rank < ms->rank) {
                            ms->rank = rank;
                            ms->merged = recs[i].merged;
                        }
                        break;
                    }
                    pos = (pos + 1u) & t->seg_mask;
                }
            }
        }
    }
    return NULL;
}
