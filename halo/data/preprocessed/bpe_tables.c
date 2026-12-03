/*
 * Parallel pthread workers for parsing and populating BPE vocab, direct-lookup,
 * and merge hash tables.
 */
#include "bpe_tables.h"

static inline void skip_ws(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    *pos = i;
}

static inline int is_sp_byte_token(const uint8_t *p, size_t len) {
    if (len != 6u || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return 0;
    uint8_t h0 = p[3], h1 = p[4];
    int ok0 = (h0 >= '0' && h0 <= '9') || (h0 >= 'A' && h0 <= 'F');
    int ok1 = (h1 >= '0' && h1 <= '9') || (h1 >= 'A' && h1 <= 'F');
    return ok0 && ok1;
}

static int decode_bytelevel_bytes(
    const int16_t cp_to_byte[324], const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap
) {
    size_t i = 0, out = 0;
    while (i < src_len) {
        if (out >= dst_cap) return -1;
        uint32_t cp;
        uint8_t c = src[i];
        if (c < 0x80u) {
            cp = c;
            i++;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < src_len && (src[i + 1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(src[i + 1] & 0x3Fu);
            i += 2;
        } else {
            return -1;
        }
        if (cp >= 324u || cp_to_byte[cp] < 0) return -1;
        dst[out++] = (uint8_t)cp_to_byte[cp];
    }
    return (int)out;
}

int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    for (;;) {
        VocabSlot *sl = &slots[base + pos];
        if (sl->hash == 0) {
            sl->hash = h;
            sl->off = off;
            sl->len = len;
            sl->id = id;
            return 1;
        }
        if (sl->hash == h && sl->len == len && memcmp(arena + sl->off, arena + off, len) == 0) {
            sl->id = id;
            return 0;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

void *bpe_vocab_parse_worker(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    t->cap = (end - pos) / 12 + 256;
    t->recs = (RawVocabRec *)malloc(t->cap * sizeof(RawVocabRec));
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, (end - pos) / 2 + 256) != 0) {
        t->err = -1;
        return NULL;
    }
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] == '}') break;
        size_t koff = t->arena.len;
        if (bpe_parse_json_string(s, end, &pos, &t->arena) != 0) { t->err = -1; return NULL; }
        size_t klen = t->arena.len - koff;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') { t->err = -1; return NULL; }
        pos++;
        int32_t tid = 0;
        if (bpe_parse_json_int32(s, end, &pos, &tid) != 0 || tid < 0) { t->err = -1; return NULL; }
        if (t->count == t->cap) {
            size_t ncap = t->cap * 2;
            RawVocabRec *nr = (RawVocabRec *)realloc(t->recs, ncap * sizeof(RawVocabRec));
            if (!nr) { t->err = -1; return NULL; }
            t->recs = nr;
            t->cap = ncap;
        }
        uint64_t h = hash_bytes(t->arena.buf + koff, klen);
        t->recs[t->count].off = (uint32_t)koff;
        t->recs[t->count].len = (uint32_t)klen;
        t->recs[t->count].id = tid;
        t->recs[t->count].hash = h;
        t->count++;
        t->seg_counts[(uint32_t)(h >> 60)]++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end && s[pos] == '}') break;
        else if (pos < end) { t->err = -1; return NULL; }
    }
    return NULL;
}

void *bpe_vocab_insert_worker(void *arg) {
    VocabInsertTask *t = (VocabInsertTask *)arg;
    uint32_t seg = t->seg_id;
    size_t uniq = 0;
    for (int32_t s = 0; s < t->num_slices; s++) {
        VocabSliceTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t h = sl->recs[i].hash;
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            uniq += (size_t)bpe_vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, h
            );
        }
    }
    t->unique_inserted = uniq;
    return NULL;
}

void *bpe_direct_decode_worker(void *arg) {
    DirectDecodeTask *t = (DirectDecodeTask *)arg;
    const VocabSliceTask *vs = t->v_slice;
    uint32_t base_off = vs->arena_base;
    t->recs = (RawVocabRec *)malloc((vs->count ? vs->count : 1u) * sizeof(RawVocabRec));
    ByteBuf dec_buf = {0};
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, vs->count * 6u + 256u) != 0 || bpe_bytebuf_reserve(&dec_buf, 1024u) != 0) {
        free(dec_buf.buf);
        t->err = -1;
        return NULL;
    }
    size_t d_count = 0;
    for (size_t i = 0; i < vs->count; i++) {
        uint32_t rlen = vs->recs[i].len;
        if (rlen == 0) continue;
        if (rlen > dec_buf.cap && bpe_bytebuf_reserve(&dec_buf, rlen - dec_buf.len) != 0) {
            free(dec_buf.buf);
            t->err = -1;
            return NULL;
        }
        int dlen = decode_bytelevel_bytes(
            t->cp_to_byte, t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap
        );
        if (dlen > 0) {
            size_t doff = t->arena.len;
            if (bpe_bytebuf_reserve(&t->arena, (size_t)dlen) != 0) {
                free(dec_buf.buf);
                t->err = -1;
                return NULL;
            }
            memcpy(t->arena.buf + doff, dec_buf.buf, (size_t)dlen);
            t->arena.len += (size_t)dlen;
            uint64_t h = hash_bytes(dec_buf.buf, (size_t)dlen);
            t->recs[d_count].off = (uint32_t)doff;
            t->recs[d_count].len = (uint32_t)dlen;
            t->recs[d_count].id = vs->recs[i].id;
            t->recs[d_count].hash = h;
            d_count++;
            t->seg_counts[(uint32_t)(h >> 60)]++;
        }
    }
    free(dec_buf.buf);
    t->count = d_count;
    return NULL;
}

void *bpe_direct_insert_worker(void *arg) {
    DirectInsertTask *t = (DirectInsertTask *)arg;
    uint32_t seg = t->seg_id;
    for (int32_t s = 0; s < t->num_slices; s++) {
        DirectDecodeTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t h = sl->recs[i].hash;
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            bpe_vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, h
            );
        }
    }
    return NULL;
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

    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] == ']') break;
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

        int32_t id1 = -1, id2 = -1, id12 = -1;
        if (vocab_seg_lookup(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p1, l1, &id1) &&
            vocab_seg_lookup(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p2, l2, &id2)) {
            uint8_t stack_comb[256];
            uint8_t *cbuf = stack_comb;
            if (l1 + l2 > sizeof(stack_comb)) {
                combined.len = 0;
                if (bpe_bytebuf_reserve(&combined, l1 + l2) != 0) { t->err = -1; break; }
                cbuf = combined.buf;
            }
            memcpy(cbuf, p1, l1);
            memcpy(cbuf + l1, p2, l2);
            if (vocab_seg_lookup(
                    t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, cbuf, l1 + l2, &id12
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
                if (t->count == t->cap) {
                    size_t ncap = t->cap * 2;
                    MergeRec *nm = (MergeRec *)realloc(t->recs, ncap * sizeof(MergeRec));
                    if (!nm) { t->err = -1; break; }
                    t->recs = nm;
                    t->cap = ncap;
                }
                uint64_t k = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
                t->recs[t->count].key = k;
                t->recs[t->count].rank = local_rank;
                t->recs[t->count].merged = id12;
                t->count++;
                t->seg_counts[(uint32_t)(hash_u64(k) >> 60)]++;
            }
        }
        local_rank++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end && s[pos] == ']') break;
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
    for (uint32_t i = 0; i < seg_sz; i++) t->merges[base + i].key = MERGE_EMPTY_KEY;

    for (int32_t s = 0; s < t->num_slices; s++) {
        MergeSliceTask *sl = &t->slices[s];
        uint32_t rbase = sl->rank_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t k = sl->recs[i].key;
            uint64_t h = hash_u64(k);
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            uint32_t pos = (uint32_t)h & t->seg_mask;
            uint32_t rank = rbase + sl->recs[i].rank;
            for (;;) {
                MergeSlot *ms = &t->merges[base + pos];
                if (ms->key == MERGE_EMPTY_KEY) {
                    ms->key = k;
                    ms->rank = rank;
                    ms->merged = sl->recs[i].merged;
                    break;
                }
                if (ms->key == k) {
                    if (rank < ms->rank) {
                        ms->rank = rank;
                        ms->merged = sl->recs[i].merged;
                    }
                    break;
                }
                pos = (pos + 1u) & t->seg_mask;
            }
        }
    }
    return NULL;
}
