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
            bpe_direct_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, h
            );
        }
    }
    return NULL;
}
