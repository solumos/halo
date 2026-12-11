/*
 * Parallel pthread workers for populating BPE vocab and ASCII-pair hash tables.
 */
#include "bpe_tables.h"

int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h, uint64_t k64
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len >= 1u && len <= 8u, 1)) {
        for (;;) {
            VocabSlot *sl = &slots[base + pos];
            if (sl->meta == 0u) {
                sl->data = k64;
                sl->meta = len;
                sl->id = id;
                return 1;
            }
            if (sl->meta == len && sl->data == k64) {
                sl->id = id;
                return 0;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t tag = vocab_long_tag(h);
    uint64_t off_len = ((uint64_t)off << 32) | (uint64_t)len;
    for (;;) {
        VocabSlot *sl = &slots[base + pos];
        if (sl->meta == 0u) {
            sl->data = off_len;
            sl->meta = tag;
            sl->id = id;
            return 1;
        }
        if (sl->meta == tag && (uint32_t)sl->data == len && memcmp(arena + (sl->data >> 32), arena + off, len) == 0) {
            sl->id = id;
            return 0;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

void bpe_build_ascii_pair_rows(BpeModel *m, int row_start, int row_end) {
    AsciiPairMerge *tbl = m->ascii_pair;
    if (!tbl) return;
    const int32_t *a2id = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE) ? m->sp_ascii_to_id : m->byte_to_id;
    for (int a = row_start; a < row_end; a++) {
        int32_t id_a = a2id[a];
        AsciiPairMerge *row = tbl + (a << 7);
        for (int b = 0; b < 128; b++) {
            uint32_t r = UINT32_MAX;
            int32_t mid = 0;
            if (!merge_lookup(m, id_a, a2id[b], &r, &mid)) {
                r = UINT32_MAX;
                mid = 0;
            }
            row[b].rank = r;
            row[b].merged = mid;
        }
    }
}

void *bpe_vocab_insert_worker(void *arg) {
    VocabInsertTask *t = (VocabInsertTask *)arg;
    uint32_t seg = t->seg_id;
    size_t seg_sz = (size_t)t->seg_mask + 1u;
    memset(t->v_map + ((size_t)seg << t->seg_shift), 0, seg_sz * sizeof(VocabSlot));
    size_t uniq = 0;
    for (int32_t s = 0; s < t->num_slices; s++) {
        VocabSliceTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        size_t i0 = sl->seg_off[seg];
        size_t i1 = sl->seg_off[seg + 1];
        size_t seg_base = (size_t)seg << t->seg_shift;
        for (size_t i = i0; i < i1; i++) {
            if (i + 8u < i1) {
                uint32_t ppos = (uint32_t)sl->recs[i + 8u].hash & t->seg_mask;
                __builtin_prefetch(&t->v_map[seg_base + ppos], 1, 0);
            }
            uniq += (size_t)bpe_vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id,
                sl->recs[i].hash, sl->recs[i].k64
            );
        }
    }
    t->unique_inserted = uniq;
    return NULL;
}
