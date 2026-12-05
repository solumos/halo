/*
 * Parallel pthread workers for parsing and populating BPE vocab and direct-lookup hash tables.
 */
#include "bpe_tables.h"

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

static int decode_sp_bytes(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    /* Skip <0xXX> byte fallback tokens and any token holding a literal ASCII space. */
    if (src_len == 6u && src[0] == '<' && src[1] == '0' && src[2] == 'x' && src[5] == '>') return -1;
    size_t i = 0, out = 0;
    while (i < src_len) {
        if (out >= dst_cap) return -1;
        if (src[i] == ' ') return -1;
        if (i + 2 < src_len && src[i] == 0xE2u && src[i + 1] == 0x96u && src[i + 2] == 0x81u) {
            dst[out++] = ' ';
            i += 3;
        } else {
            dst[out++] = src[i++];
        }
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

void bpe_direct_seg_insert(
    DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    uint32_t off_len = (off << 8) | len;
    for (;;) {
        DirectVocabSlot *sl = &slots[base + pos];
        if (sl->hash == 0) {
            sl->hash = h;
            sl->off_len = off_len;
            sl->id = id;
            return;
        }
        if (sl->hash == h && (sl->off_len & 0xFFu) == len &&
            memcmp(arena + (sl->off_len >> 8), arena + off, len) == 0) {
            sl->id = id;
            return;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

static int radix_partition_vocab_recs(RawVocabRec **recs_p, size_t count, const size_t seg_counts[16], size_t seg_off[17]) {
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

void bpe_build_ascii_pair_table(BpeModel *m) {
    AsciiPairMerge *tbl = m->ascii_pair;
    if (!tbl) return;
    const int32_t *a2id = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE) ? m->sp_ascii_to_id : m->byte_to_id;
    for (int a = 0; a < 128; a++) {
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
        else if (pos < end && s[pos] == '}') break;
        else if (pos < end) { t->err = -1; return NULL; }
    }
    if (radix_partition_vocab_recs(&t->recs, t->count, t->seg_counts, t->seg_off) != 0) t->err = -1;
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
        for (size_t i = i0; i < i1; i++) {
            uniq += (size_t)bpe_vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, sl->recs[i].hash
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
        int dlen = t->is_sp_mode
            ? decode_sp_bytes(t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap)
            : decode_bytelevel_bytes(
                  t->cp_to_byte, t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap
              );
        if (dlen > 0) {
            if (t->verify_merges) {
                if (dlen <= 1 || dlen > STACK_BPE_LIMIT) continue;
                int32_t syms[STACK_BPE_LIMIT];
                const BpeModel *m = t->model;
                int init_n;
                if (t->is_sp_mode) {
                    init_n = (int)bpe_sp_map_initial_symbols(m, dec_buf.buf, (size_t)dlen, syms);
                } else {
                    for (int j = 0; j < dlen; j++) syms[j] = m->byte_to_id[dec_buf.buf[j]];
                    init_n = dlen;
                }
                if (bpe_merge_stack_ids(m, syms, init_n) != 1 || syms[0] != vs->recs[i].id) continue;
            } else if (dlen > 255) {
                t->too_long = 1;
                continue;
            }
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
    if (radix_partition_vocab_recs(&t->recs, d_count, t->seg_counts, t->seg_off) != 0) t->err = -1;
    return NULL;
}

void *bpe_direct_insert_worker(void *arg) {
    DirectInsertTask *t = (DirectInsertTask *)arg;
    uint32_t seg = t->seg_id;
    size_t seg_sz = (size_t)t->seg_mask + 1u;
    memset(t->v_map + ((size_t)seg << t->seg_shift), 0, seg_sz * sizeof(DirectVocabSlot));
    for (int32_t s = 0; s < t->num_slices; s++) {
        DirectDecodeTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        size_t i0 = sl->seg_off[seg];
        size_t i1 = sl->seg_off[seg + 1];
        for (size_t i = i0; i < i1; i++) {
            bpe_direct_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, sl->recs[i].hash
            );
        }
    }
    return NULL;
}
