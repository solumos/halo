/*
 * Parallel pthread workers for direct-vocab hash tables.
 */
#include "bpe_tables.h"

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

static int decode_bytelevel_ascii_only(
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
        if (cp >= 324u) return -1;
        int16_t b = cp_to_byte[cp];
        if (b < 0 || b >= 0x80) return -1;
        dst[out++] = (uint8_t)b;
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

static int decode_sp_ascii_only(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    /* Optional ASCII-only SP vocab decode under verify_merges: maps U+2581 to ' ' and rejects non-ASCII tokens. */
    if (src_len == 6u && src[0] == '<' && src[1] == '0' && src[2] == 'x' && src[5] == '>') return -1;
    size_t i = 0, out = 0;
    while (i < src_len) {
        if (out >= dst_cap) return -1;
        uint8_t c = src[i];
        if (c == ' ') return -1;
        if (c < 0x80u) {
            dst[out++] = c;
            i++;
        } else if (i + 2 < src_len && c == 0xE2u && src[i + 1] == 0x96u && src[i + 2] == 0x81u) {
            dst[out++] = ' ';
            i += 3;
        } else {
            return -1;
        }
    }
    return (int)out;
}
#endif

void bpe_direct_seg_insert(
    DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h, uint64_t k64
) {
    if (len == 0u || len > 255u) return;
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len <= 8u, 1)) {
        for (;;) {
            DirectVocabSlot *sl = &slots[base + pos];
            if (sl->off_len == 0u) {
                sl->data = k64;
                sl->off_len = len;
                sl->id = id;
                return;
            }
            if (sl->off_len == len && sl->data == k64) {
                sl->id = id;
                return;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t off_len = (off << 8) | len;
    for (;;) {
        DirectVocabSlot *sl = &slots[base + pos];
        if (sl->off_len == 0u) {
            sl->data = h;
            sl->off_len = off_len;
            sl->id = id;
            return;
        }
        if (sl->data == h && (sl->off_len & 0xFFu) == len &&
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
    t->recs = (RawVocabRec *)malloc((vs->count ? vs->count : 1u) * sizeof(RawVocabRec));
    ByteBuf dec_buf = {0};
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, vs->count * 2u + 256u) != 0 || bpe_bytebuf_reserve(&dec_buf, 1024u) != 0) {
        free(dec_buf.buf);
        t->err = -1;
        return NULL;
    }
    size_t d_count = 0;
    int ascii_only_verify = (t->verify_merges && t->model->ascii_pair != NULL);
    const uint64_t *m_bits = t->verify_merges ? t->merged_id_bits : NULL;
    for (size_t i = 0; i < vs->count; i++) {
        uint32_t rlen = vs->recs[i].len;
        if (rlen == 0) continue;
        int32_t vid = vs->recs[i].id;
        if (m_bits != NULL && (uint32_t)vid < BPE_MERGED_ID_BITS_MAX) {
            if (!(m_bits[(uint32_t)vid >> 6] & (1ULL << ((uint32_t)vid & 63u)))) continue;
        }
        if (rlen > dec_buf.cap && bpe_bytebuf_reserve(&dec_buf, rlen - dec_buf.len) != 0) {
            free(dec_buf.buf);
            t->err = -1;
            return NULL;
        }
        uint8_t kbuf[8];
        const uint8_t *src_ptr;
        if (rlen <= 8u) {
            memcpy(kbuf, &vs->recs[i].k64, rlen);
            src_ptr = kbuf;
        } else {
            src_ptr = t->v_arena + base_off + vs->recs[i].off;
        }
        int dlen = -1;
#if !defined(BPE_ACTIVE_FAMILY)
        dlen = t->is_sp_mode
            ? (ascii_only_verify ? decode_sp_ascii_only : decode_sp_bytes)(
                  src_ptr, rlen, dec_buf.buf, dec_buf.cap
              )
            : (ascii_only_verify ? decode_bytelevel_ascii_only : decode_bytelevel_bytes)(
                  t->cp_to_byte, src_ptr, rlen, dec_buf.buf, dec_buf.cap
              );
#elif BPE_ACTIVE_FAMILY == 5
        if (t->is_sp_mode) {
            dlen = (ascii_only_verify ? decode_sp_ascii_only : decode_sp_bytes)(
                src_ptr, rlen, dec_buf.buf, dec_buf.cap
            );
        }
#else
        if (!t->is_sp_mode) {
            dlen = (ascii_only_verify ? decode_bytelevel_ascii_only : decode_bytelevel_bytes)(
                t->cp_to_byte, src_ptr, rlen, dec_buf.buf, dec_buf.cap
            );
        }
#endif
        if (dlen > 0) {
            if (t->verify_merges) {
                /* Direct vocab under verify_merges targets the 4..16-byte ASCII fast-miss window. */
                if (dlen < 4 || dlen > 16) continue;
                int32_t syms[16];
                const BpeModel *m = t->model;
                int out_n;
                uint8_t hi = 0;
                if (!ascii_only_verify) {
                    for (int j = 0; j < dlen; j++) hi |= dec_buf.buf[j];
                }
                if ((hi & 0x80u) == 0u && m->ascii_pair != NULL) {
                    out_n = bpe_merge_stack_ascii(m, dec_buf.buf, dlen, syms);
                } else {
                    continue;
                }
                if (out_n != 1 || syms[0] != vid) continue;
            } else if (dlen > 255) {
                t->too_long = 1;
                continue;
            }
            uint64_t dk64 = 0;
            uint32_t doff = 0;
            uint64_t h;
            if (__builtin_expect(dlen <= 8, 1)) {
                dk64 = bpe_load_u64_zpad(dec_buf.buf, (size_t)dlen);
                h = hash_u64(dk64 ^ ((uint64_t)dlen * 0xbf58476d1ce4e5b9ULL)) | 1ULL;
            } else {
                doff = (uint32_t)t->arena.len;
                if (bpe_bytebuf_reserve(&t->arena, (size_t)dlen) != 0) {
                    free(dec_buf.buf);
                    t->err = -1;
                    return NULL;
                }
                memcpy(t->arena.buf + doff, dec_buf.buf, (size_t)dlen);
                t->arena.len += (size_t)dlen;
                h = hash_bytes(dec_buf.buf, (size_t)dlen);
            }
            RawVocabRec *rec = &t->recs[d_count++];
            rec->hash = h;
            rec->k64 = dk64;
            rec->off = doff;
            rec->len = (uint32_t)dlen;
            rec->id = vid;
            rec->_pad = 0;
            t->seg_counts[(uint32_t)(h >> 60)]++;
        }
    }
    free(dec_buf.buf);
    t->count = d_count;
    if (bpe_radix_partition_vocab_recs(&t->recs, d_count, t->seg_counts, t->seg_off) != 0) t->err = -1;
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
        size_t seg_base = (size_t)seg << t->seg_shift;
        for (size_t i = i0; i < i1; i++) {
            if (i + 8u < i1) {
                uint32_t ppos = (uint32_t)sl->recs[i + 8u].hash & t->seg_mask;
                __builtin_prefetch(&t->v_map[seg_base + ppos], 1, 0);
            }
            bpe_direct_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id,
                sl->recs[i].hash, sl->recs[i].k64
            );
        }
    }
    return NULL;
}
