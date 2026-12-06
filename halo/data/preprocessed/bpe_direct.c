/*
 * Parallel pthread workers for direct-vocab hash tables plus Unicode 15.0.0 General Category tables.
 */
#include "bpe_tables.h"
#include "bpe_unicode_table.h"

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY != 5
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
#endif

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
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
#endif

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

void *bpe_direct_decode_worker(void *arg) {
    DirectDecodeTask *t = (DirectDecodeTask *)arg;
    const VocabSliceTask *vs = t->v_slice;
    uint32_t base_off = vs->arena_base;
    size_t init_cap = vs->count / 16u + 32u;
    ByteBuf dec_buf = {0};
    if (bpe_bytebuf_reserve(&t->arena, vs->count * 6u + 256u) != 0 || bpe_bytebuf_reserve(&dec_buf, 1024u) != 0) {
        free(dec_buf.buf);
        t->err = -1;
        return NULL;
    }
    size_t d_count = 0;
    for (int b = 0; b < 16; b++) {
        const RawVocabRec *vrecs = vs->seg_recs[b];
        size_t vcount = vs->seg_counts[b];
        for (size_t i = 0; i < vcount; i++) {
            uint32_t rlen = vrecs[i].len;
            if (rlen == 0) continue;
            if (rlen > dec_buf.cap && bpe_bytebuf_reserve(&dec_buf, rlen - dec_buf.len) != 0) {
                free(dec_buf.buf);
                t->err = -1;
                return NULL;
            }
            int dlen = -1;
#if !defined(BPE_ACTIVE_FAMILY)
            dlen = t->is_sp_mode
                ? decode_sp_bytes(t->v_arena + base_off + vrecs[i].off, rlen, dec_buf.buf, dec_buf.cap)
                : decode_bytelevel_bytes(
                      t->cp_to_byte, t->v_arena + base_off + vrecs[i].off, rlen, dec_buf.buf, dec_buf.cap
                  );
#elif BPE_ACTIVE_FAMILY == 5
            if (t->is_sp_mode) {
                dlen = decode_sp_bytes(t->v_arena + base_off + vrecs[i].off, rlen, dec_buf.buf, dec_buf.cap);
            }
#else
            if (!t->is_sp_mode) {
                dlen = decode_bytelevel_bytes(
                    t->cp_to_byte, t->v_arena + base_off + vrecs[i].off, rlen, dec_buf.buf, dec_buf.cap
                );
            }
#endif
            if (dlen > 0) {
                if (t->verify_merges) {
                    if (dlen <= 1 || dlen > STACK_BPE_LIMIT) continue;
                    int32_t syms[STACK_BPE_LIMIT];
                    const BpeModel *m = t->model;
                    int out_n;
                    uint8_t hi = 0;
                    for (int j = 0; j < dlen; j++) hi |= dec_buf.buf[j];
                    if ((hi & 0x80u) == 0u && m->ascii_pair != NULL) {
                        out_n = bpe_merge_stack_ascii(m, dec_buf.buf, dlen, syms);
                    } else if (t->is_sp_mode) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
                        out_n = bpe_merge_stack_ids(
                            m, syms, (int)bpe_sp_map_initial_symbols(m, dec_buf.buf, (size_t)dlen, syms)
                        );
#else
                        continue;
#endif
                    } else {
                        for (int j = 0; j < dlen; j++) syms[j] = m->byte_to_id[dec_buf.buf[j]];
                        out_n = bpe_merge_stack_ids(m, syms, dlen);
                    }
                    if (out_n != 1 || syms[0] != vrecs[i].id) continue;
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
                if (bpe_push_raw_vocab_seg(
                        t->seg_recs, t->seg_counts, t->seg_caps, init_cap,
                        (uint32_t)doff, (uint32_t)dlen, vrecs[i].id, h
                    ) != 0) {
                    free(dec_buf.buf);
                    t->err = -1;
                    return NULL;
                }
                d_count++;
            }
        }
    }
    free(dec_buf.buf);
    t->count = d_count;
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
        const RawVocabRec *recs = sl->seg_recs[seg];
        size_t n = sl->seg_counts[seg];
        for (size_t i = 0; i < n; i++) {
            bpe_direct_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + recs[i].off, recs[i].len, recs[i].id, recs[i].hash
            );
        }
    }
    return NULL;
}
