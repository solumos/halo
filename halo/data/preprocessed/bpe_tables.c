/*
 * Parallel pthread workers for parsing and populating BPE vocab, SP codepoint, and ASCII-pair tables.
 */
#include "bpe_tables.h"

int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len >= 1u && len <= 8u, 1)) {
        uint64_t k64 = bpe_load_u64_zpad(arena + off, (size_t)len);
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

int bpe_radix_partition_vocab_recs(
    RawVocabRec **recs_p, size_t count, const size_t seg_counts[16], size_t seg_off[17]
) {
    size_t cur[16];
    size_t acc = 0;
    for (int s = 0; s < 16; s++) {
        seg_off[s] = acc;
        cur[s] = acc;
        acc += seg_counts[s];
    }
    seg_off[16] = acc;
    if (count == 0) return 0;
    RawVocabRec *sorted = (RawVocabRec *)malloc(count * sizeof(RawVocabRec));
    if (!sorted) return -1;
    const RawVocabRec *src = *recs_p;
    for (size_t i = 0; i < count; i++) {
        uint32_t seg = (uint32_t)(src[i].hash >> 60) & 15u;
        sorted[cur[seg]++] = src[i];
    }
    free(*recs_p);
    *recs_p = sorted;
    return 0;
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

int bpe_build_added_tokens(
    BpeModel *m,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    const int32_t *added_ids,
    int32_t num_added,
    int is_sp_mode
) {
    if (num_added <= 0) return 0;
    int32_t total_bytes = added_offsets[num_added];
    m->added_entries = (AddedEntry *)calloc((size_t)num_added, sizeof(AddedEntry));
    m->added_arena = (uint8_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1));
    if (!m->added_entries || !m->added_arena) return -1;
    if (total_bytes > 0) memcpy(m->added_arena, added_data, (size_t)total_bytes);
    m->num_added = num_added;
    int all_ge2 = 1;
    int common_b1 = -1;
    for (int32_t i = 0; i < num_added; i++) {
        int32_t s0 = added_offsets[i], s1 = added_offsets[i + 1];
        if (s1 <= s0) return -1;
        uint32_t alen = (uint32_t)(s1 - s0);
        if (alen > m->max_added_len) m->max_added_len = alen;
        uint8_t b0 = m->added_arena[s0];
        m->added_entries[i].off = (uint32_t)s0;
        m->added_entries[i].len = alen;
        m->added_entries[i].next = -1;
        m->added_entries[i].id = added_ids ? added_ids[i] : -1;
        if (!(m->scan_flags[b0] & 1u)) {
            m->scan_flags[b0] |= 1u;
            if (b0 < 0x80u) {
                m->added_ascii_lut[b0 & 0x0Fu] |= (uint8_t)(1u << (b0 >> 4));
            } else {
                m->added_has_non_ascii = 1;
            }
            if (is_sp_mode || b0 < 0x80u) {
                if (m->num_added_starts < 8) m->added_starts[m->num_added_starts] = b0;
                m->num_added_starts++;
            }
        }
        if (alen == 1) {
            all_ge2 = 0;
            m->trig1[b0] |= 1u;
            m->added_1b_id[b0] = m->added_entries[i].id;
        } else if (alen == 2) {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            m->added_entries[i].next = m->added_2b_head[bucket];
            m->added_2b_head[bucket] = i;
        } else if (alen < 8u) {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint8_t b2 = m->added_arena[s0 + 2];
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint32_t bucket = (((((uint32_t)b0 * 257u) ^ (uint32_t)b1) * 257u) ^ (uint32_t)b2) & 1023u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            m->added_entries[i].next = m->added_3b_head[bucket];
            m->added_3b_head[bucket] = i;
        } else {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint64_t w8;
            memcpy(&w8, m->added_arena + s0, 8);
            uint32_t bucket = (uint32_t)hash_u64(w8) & 4095u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            if (m->added_8p_head[bucket] < 0) {
                m->added_8p_lcp_off[bucket] = (uint32_t)s0;
                m->added_8p_lcp_len[bucket] = alen;
            } else {
                uint32_t max_l = m->added_8p_lcp_len[bucket];
                if (alen < max_l) max_l = alen;
                const uint8_t *ref = m->added_arena + m->added_8p_lcp_off[bucket];
                const uint8_t *cur = m->added_arena + s0;
                uint32_t lcp = 0u;
                while (lcp < max_l && ref[lcp] == cur[lcp]) lcp++;
                m->added_8p_lcp_len[bucket] = lcp;
            }
            m->added_entries[i].next = m->added_8p_head[bucket];
            m->added_8p_head[bucket] = i;
        }
    }
    if (all_ge2 && m->num_added_starts == 1 && (is_sp_mode || !m->added_has_non_ascii) && common_b1 >= 0) {
        m->has_single_2b_prefix = 1;
        m->added_common_b1 = (uint8_t)common_b1;
    }
    return 0;
}

void *bpe_vocab_parse_worker(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    int is_sp = t->is_sp_mode;
    t->cap = (end - pos) / 12 + 256;
    t->recs = (RawVocabRec *)malloc(t->cap * sizeof(RawVocabRec));
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, (end - pos) / 2 + 256) != 0) {
        t->err = -1;
        return NULL;
    }
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end) break;
        if (s[pos] == '}') { t->err = -1; return NULL; }
        size_t koff = t->arena.len;
        if (bpe_parse_json_string_fast(s, end, &pos, &t->arena) != 0) { t->err = -1; return NULL; }
        size_t klen = t->arena.len - koff;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') { t->err = -1; return NULL; }
        pos++;
        int32_t tid = 0;
        if (bpe_parse_json_int32_fast(s, end, &pos, &tid) != 0 || tid < 0) { t->err = -1; return NULL; }
        if (t->count == t->cap) {
            size_t ncap = t->cap * 2;
            RawVocabRec *nr = (RawVocabRec *)realloc(t->recs, ncap * sizeof(RawVocabRec));
            if (!nr) { t->err = -1; return NULL; }
            t->recs = nr;
            t->cap = ncap;
        }
        const uint8_t *kptr = t->arena.buf + koff;
        uint64_t h = hash_bytes(kptr, klen);
        t->recs[t->count].off = (uint32_t)koff;
        t->recs[t->count].len = (uint32_t)klen;
        t->recs[t->count].id = tid;
        t->recs[t->count].hash = h;
        t->count++;
        t->seg_counts[(uint32_t)(h >> 60)]++;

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
    if (bpe_radix_partition_vocab_recs(&t->recs, t->count, t->seg_counts, t->seg_off) != 0) t->err = -1;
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
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, sl->recs[i].hash
            );
        }
    }
    t->unique_inserted = uniq;
    return NULL;
}
