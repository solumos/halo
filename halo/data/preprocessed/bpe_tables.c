/*
 * Parallel pthread workers for parsing and populating BPE vocab, SP codepoint, and ASCII-pair tables.
 */
#include "bpe_tables.h"

int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t tag = vocab_hash_tag(h);
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    for (;;) {
        VocabSlot *sl = &slots[base + pos];
        if (sl->hash_tag == 0u) {
            sl->hash_tag = tag;
            sl->off = off;
            sl->len = len;
            sl->id = id;
            return 1;
        }
        if (sl->hash_tag == tag && sl->len == len && memcmp(arena + sl->off, arena + off, len) == 0) {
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

void bpe_sp_cp_populate(SpCpSlot *slots, uint32_t mask, const VocabSliceTask *slices, int32_t num_slices) {
    for (int32_t t = 0; t < num_slices; t++) {
        const SpCpRec *recs = slices[t].sp_cps;
        size_t n = slices[t].sp_cp_count;
        for (size_t i = 0; i < n; i++) {
            uint32_t cp = recs[i].cp;
            uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & mask;
            for (;;) {
                SpCpSlot *sl = &slots[pos];
                if (sl->cp == 0u || sl->cp == cp) {
                    sl->cp = cp;
                    sl->id = recs[i].id;
                    break;
                }
                pos = (pos + 1u) & mask;
            }
        }
    }
}

void *bpe_vocab_parse_worker(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    int is_sp = t->is_sp_mode;
    /* Keep per-bucket allocations below glibc's 128 KiB mmap threshold while avoiding reallocs. */
    size_t init_cap = ((end - pos) / 12u + 256u) / 16u + 32u;
    if (bpe_bytebuf_reserve(&t->arena, (end - pos) / 2 + 256) != 0) {
        t->err = -1;
        return NULL;
    }
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end) break;
        if (s[pos] == '}') { t->err = -1; return NULL; }
        size_t koff = t->arena.len;
        if (bpe_parse_json_string(s, end, &pos, &t->arena) != 0) { t->err = -1; return NULL; }
        size_t klen = t->arena.len - koff;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') { t->err = -1; return NULL; }
        pos++;
        int32_t tid = 0;
        if (bpe_parse_json_int32(s, end, &pos, &tid) != 0 || tid < 0) { t->err = -1; return NULL; }
        const uint8_t *kptr = t->arena.buf + koff;
        uint64_t h = hash_bytes(kptr, klen);
        if (bpe_push_raw_vocab_seg(
                t->seg_recs, t->seg_counts, t->seg_caps, init_cap,
                (uint32_t)koff, (uint32_t)klen, tid, h
            ) != 0) {
            t->err = -1;
            return NULL;
        }
        t->count++;

        if (is_sp && klen >= 2u && klen <= 4u && kptr[0] >= 0x80u) {
            uint32_t cp = 0;
            if (decode_utf8_cp(kptr, 0, klen, &cp) == klen) {
                if (t->sp_cp_count == t->sp_cp_cap) {
                    size_t ncap = t->sp_cp_cap ? t->sp_cp_cap * 2 : 512;
                    SpCpRec *np = (SpCpRec *)realloc(t->sp_cps, ncap * sizeof(SpCpRec));
                    if (!np) { t->err = -1; return NULL; }
                    t->sp_cps = np;
                    t->sp_cp_cap = ncap;
                }
                t->sp_cps[t->sp_cp_count].cp = cp;
                t->sp_cps[t->sp_cp_count].id = tid;
                t->sp_cp_count++;
            }
        }

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end) { t->err = -1; return NULL; }
    }
    return NULL;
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
        const RawVocabRec *recs = sl->seg_recs[seg];
        size_t n = sl->seg_counts[seg];
        for (size_t i = 0; i < n; i++) {
            uniq += (size_t)bpe_vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + recs[i].off, recs[i].len, recs[i].id, recs[i].hash
            );
        }
    }
    t->unique_inserted = uniq;
    return NULL;
}
