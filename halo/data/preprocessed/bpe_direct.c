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
#endif

void bpe_direct_seg_insert(
    DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    if (len == 0u || len > 255u) return;
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len <= 8u, 1)) {
        uint64_t k64 = bpe_load_u64_zpad(arena + off, (size_t)len);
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
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, vs->count * 6u + 256u) != 0 || bpe_bytebuf_reserve(&dec_buf, 1024u) != 0) {
        free(dec_buf.buf);
        t->err = -1;
        return NULL;
    }
    size_t d_count = 0;
    int ascii_only_verify = (t->verify_merges && !t->is_sp_mode && t->model->ascii_pair != NULL);
    for (size_t i = 0; i < vs->count; i++) {
        uint32_t rlen = vs->recs[i].len;
        if (rlen == 0) continue;
        if (rlen > dec_buf.cap && bpe_bytebuf_reserve(&dec_buf, rlen - dec_buf.len) != 0) {
            free(dec_buf.buf);
            t->err = -1;
            return NULL;
        }
        int dlen = -1;
#if !defined(BPE_ACTIVE_FAMILY)
        dlen = t->is_sp_mode
            ? decode_sp_bytes(t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap)
            : (ascii_only_verify ? decode_bytelevel_ascii_only : decode_bytelevel_bytes)(
                  t->cp_to_byte, t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap
              );
#elif BPE_ACTIVE_FAMILY == 5
        (void)ascii_only_verify;
        if (t->is_sp_mode) {
            dlen = decode_sp_bytes(t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap);
        }
#else
        if (!t->is_sp_mode) {
            dlen = (ascii_only_verify ? decode_bytelevel_ascii_only : decode_bytelevel_bytes)(
                t->cp_to_byte, t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap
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
                if (!ascii_only_verify) {
                    for (int j = 0; j < dlen; j++) hi |= dec_buf.buf[j];
                }
                if ((hi & 0x80u) == 0u && m->ascii_pair != NULL) {
                    if (dlen <= 3) continue;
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
                    /* Optional cache under verify_merges: skip non-ASCII tokens (halves load time & L3 footprint). */
                    continue;
                }
                if (out_n != 1 || syms[0] != vs->recs[i].id) continue;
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
        for (size_t i = i0; i < i1; i++) {
            bpe_direct_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, sl->recs[i].hash
            );
        }
    }
    return NULL;
}

/* ---------------------- Long-word priority-queue BPE merge --------------- */

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} BpeNode;

typedef struct {
    uint32_t rank;
    int32_t  pos;
    int32_t  right_pos;
    int32_t  left_id;
    int32_t  right_id;
    int32_t  new_id;
} HeapItem;

static inline int heap_less(const HeapItem *a, const HeapItem *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->pos < b->pos);
}

static int heap_push(HeapItem **hp, size_t *hlen, size_t *hcap, HeapItem item) {
    if (*hlen == *hcap) {
        size_t ncap = *hcap ? (*hcap) * 2 : 256;
        HeapItem *nh = (HeapItem *)realloc(*hp, ncap * sizeof(HeapItem));
        if (!nh) return -1;
        *hp = nh;
        *hcap = ncap;
    }
    size_t i = (*hlen)++;
    HeapItem *h = *hp;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (!heap_less(&item, &h[parent])) break;
        h[i] = h[parent];
        i = parent;
    }
    h[i] = item;
    return 0;
}

static HeapItem heap_pop(HeapItem *h, size_t *hlen) {
    HeapItem top = h[0];
    size_t n = --(*hlen);
    if (n == 0) return top;
    HeapItem last = h[n];
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t best = (r < n && heap_less(&h[r], &h[l])) ? r : l;
        if (!heap_less(&h[best], &last)) break;
        h[i] = h[best];
        i = best;
    }
    h[i] = last;
    return top;
}

int bpe_merge_long_ids(const BpeModel *m, const int32_t *init_ids, size_t n, IdVec *out) {
    if (n == 0) return 0;
    if (n == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = init_ids[0];
        return 0;
    }
    if (n > (size_t)INT32_MAX) return -1;
    BpeNode *nodes = (BpeNode *)malloc(n * sizeof(BpeNode));
    if (!nodes) return -1;
    for (size_t i = 0; i < n; i++) {
        nodes[i].id = init_ids[i];
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup(m, nodes[i].id, nodes[i + 1].id, &r, &nid)) {
            HeapItem it = {r, (int32_t)i, (int32_t)(i + 1), nodes[i].id, nodes[i + 1].id, nid};
            if (heap_push(&heap, &hlen, &hcap, it) != 0) { free(heap); free(nodes); return -1; }
        }
    }
    while (hlen > 0) {
        HeapItem it = heap_pop(heap, &hlen);
        int32_t p = it.pos;
        int32_t rp = nodes[p].next;
        if (rp != it.right_pos || rp < 0) continue;
        if (nodes[p].id != it.left_id || nodes[rp].id != it.right_id) continue;

        nodes[p].id = it.new_id;
        nodes[rp].id = -1;
        int32_t rn = nodes[rp].next;
        nodes[p].next = rn;
        if (rn >= 0) nodes[rn].prev = p;

        int32_t lp = nodes[p].prev;
        if (lp >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[lp].id, nodes[p].id, &r, &nid)) {
                HeapItem nit = {r, lp, p, nodes[lp].id, nodes[p].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
        if (rn >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[p].id, nodes[rn].id, &r, &nid)) {
                HeapItem nit = {r, p, rn, nodes[p].id, nodes[rn].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
    }
    free(heap);

    size_t count = 0;
    for (int32_t p = 0; p >= 0; p = nodes[p].next) count++;
    if (idvec_reserve(out, (int64_t)count) != 0) { free(nodes); return -1; }
    for (int32_t p = 0; p >= 0; p = nodes[p].next) out->data[out->len++] = nodes[p].id;
    free(nodes);
    return 0;
}

/* ---------------------- Cold direct-vocab lookup & long-word encoder ----- */

#ifdef __GNUC__
__attribute__((noinline))
#endif
int bpe_direct_vocab_lookup(
    const DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    if (len == 0u || len > 255u) return 0;
    uint64_t h = hash_bytes(key, len);
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len <= 8u, 1)) {
        uint32_t want_len = (uint32_t)len;
        uint64_t k64 = bpe_load_u64_zpad(key, len);
        for (;;) {
            const DirectVocabSlot *sl = &slots[base + pos];
            if (sl->off_len == 0u) return 0;
            if (sl->off_len == want_len && sl->data == k64) {
                *out_id = sl->id;
                return 1;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t want_len = (uint32_t)len;
    for (;;) {
        const DirectVocabSlot *sl = &slots[base + pos];
        if (sl->off_len == 0u) return 0;
        if (sl->data == h && (sl->off_len & 0xFFu) == want_len &&
            memcmp(arena + (sl->off_len >> 8), key, len) == 0) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

static void word_cache_put_long(
    BpeWorkerCache *cache, uint64_t h, uint32_t h32, uint32_t slot_idx,
    const uint8_t *word, size_t wlen, const int32_t *syms, int n
) {
    if (cache->key_used + wlen > WORD_CACHE_KEY_CAP ||
        (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP)) {
        bpe_cache_reset(cache);
    }
    /* Protect ways 0..1 (inline 9..16B cache line) and place 17..64B entries in ways 2..3. */
    uint32_t target = slot_idx + 2u + ((h32 >> 1) & 1u);
    if (cache->slots[slot_idx + 2u].key_len == 0u) target = slot_idx + 2u;
    else if (cache->slots[slot_idx + 3u].key_len == 0u) target = slot_idx + 3u;
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = h;
    sl->k1 = (uint64_t)cache->key_used;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    memcpy(cache->key_arena + cache->key_used, word, wlen);
    cache->key_used += wlen;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
        sl->val2 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = 0;
    } else if (n == 3) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = syms[2];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        sl->val2 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

int bpe_encode_word_long(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out
) {
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#elif defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY == 5
    const int is_sp = 1;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    if (wlen > WORD_CACHE_MAX_WORD) {
        if (!is_sp && m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (bpe_direct_vocab_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                if (idvec_reserve(out, 1) != 0) return -1;
                out->data[out->len++] = direct_id;
                return 0;
            }
        }
        if (wlen > (size_t)INT32_MAX) return -1;
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t init_n;
        if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            init_n = bpe_sp_map_initial_symbols(m, word, wlen, init_ids);
#else
            free(init_ids);
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
            init_n = wlen;
        }
        int rc = bpe_merge_long_ids(m, init_ids, init_n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (cache != NULL) {
        /* Long words (>16B) are stored strictly in ways 2..3 so ways 0..1 stay dedicated to inline 9..16B words. */
        for (uint32_t probe = 2u; probe < 4u; probe++) {
            const WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) continue;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return bpe_emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    uint8_t hi = 0;
    for (size_t i = 0; i < wlen; i++) hi |= word[i];
    int is_ascii = ((hi & 0x80u) == 0u);
    if (m->direct_vocab != NULL && (m->ignore_merges || is_sp || is_ascii)) {
        int32_t direct_id = -1;
        if (bpe_direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        if (is_ascii && m->ascii_pair != NULL) {
            n = bpe_merge_stack_ascii(m, word, (int)wlen, syms);
        } else if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
#else
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}
