/*
 * SentencePiece-BPE encoder (exact sp_cross pair-cut mode), heap-based long-word BPE merger,
 * and per-worker cache/vector allocation routines.
 */
#include "bpe_cache.h"

/* ---------------------- IdVec, FbVec & WordCache lifecycle --------------- */

int idvec_grow(IdVec *v, int64_t extra) {
    int64_t ncap = v->cap ? v->cap * 2 : 4096;
    while (ncap < v->len + extra) ncap *= 2;
    int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
    if (!nd) return -1;
    v->data = nd;
    v->cap = ncap;
    return 0;
}

void fbvec_free(FbVec *f) {
    free(f->doc_idx);
    free(f->insert_pos);
    free(f->byte_start);
    free(f->byte_end);
    free(f->chunk_idx);
}

int fbvec_push(FbVec *f, int32_t doc, int32_t ins, int64_t b0, int64_t b1, int32_t chunk_id) {
    if (f->len == f->cap) {
        int32_t ncap = f->cap ? f->cap * 2 : 128;
        int32_t *nd = (int32_t *)realloc(f->doc_idx, (size_t)ncap * sizeof(int32_t));
        int32_t *ni = (int32_t *)realloc(f->insert_pos, (size_t)ncap * sizeof(int32_t));
        int64_t *ns = (int64_t *)realloc(f->byte_start, (size_t)ncap * sizeof(int64_t));
        int64_t *ne = (int64_t *)realloc(f->byte_end, (size_t)ncap * sizeof(int64_t));
        int32_t *nc = f->track_chunk ? (int32_t *)realloc(f->chunk_idx, (size_t)ncap * sizeof(int32_t)) : NULL;
        if (!nd || !ni || !ns || !ne || (f->track_chunk && !nc)) {
            if (nd) f->doc_idx = nd;
            if (ni) f->insert_pos = ni;
            if (ns) f->byte_start = ns;
            if (ne) f->byte_end = ne;
            if (nc) f->chunk_idx = nc;
            return -1;
        }
        f->doc_idx = nd;
        f->insert_pos = ni;
        f->byte_start = ns;
        f->byte_end = ne;
        if (f->track_chunk) f->chunk_idx = nc;
        f->cap = ncap;
    }
    int32_t idx = f->len++;
    f->doc_idx[idx] = doc;
    f->insert_pos[idx] = ins;
    f->byte_start[idx] = b0;
    f->byte_end[idx] = b1;
    if (f->track_chunk) f->chunk_idx[idx] = chunk_id;
    return 0;
}

BpeWorkerCache *bpe_cache_create(void) {
    BpeWorkerCache *c = (BpeWorkerCache *)calloc(1, sizeof(BpeWorkerCache));
    if (!c) return NULL;
    c->fast = (FastWordSlot *)calloc(FAST_CACHE_SLOTS, sizeof(FastWordSlot));
    c->slots = (WordCacheSlot *)calloc(WORD_CACHE_SLOTS, sizeof(WordCacheSlot));
    c->key_arena = (uint8_t *)malloc(WORD_CACHE_KEY_CAP);
    c->val_arena = (int32_t *)malloc(WORD_CACHE_VAL_CAP * sizeof(int32_t));
    if (!c->fast || !c->slots || !c->key_arena || !c->val_arena) {
        free(c->fast); free(c->slots); free(c->key_arena); free(c->val_arena); free(c);
        return NULL;
    }
    return c;
}

void bpe_cache_free(BpeWorkerCache *c) {
    if (!c) return;
    free(c->fast);
    free(c->slots);
    free(c->key_arena);
    free(c->val_arena);
    free(c);
}

void bpe_cache_reset(BpeWorkerCache *c) {
    memset(c->fast, 0, FAST_CACHE_SLOTS * sizeof(FastWordSlot));
    memset(c->slots, 0, WORD_CACHE_SLOTS * sizeof(WordCacheSlot));
    c->key_used = 0;
    c->val_used = 0;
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

/* ---------------------- SentencePiece-BPE encoder ------------------------ */

static inline int sp_cp_lookup(const BpeModel *m, uint32_t cp, int32_t *out_id) {
    uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & m->sp_cp_mask;
    for (;;) {
        const SpCpSlot *sl = &m->sp_cp_map[pos];
        if (sl->cp == 0u) return 0;
        if (sl->cp == cp) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & m->sp_cp_mask;
    }
}

static size_t sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms) {
    size_t n = 0, i = 0;
    while (i < wlen) {
        uint8_t c = word[i];
        if (__builtin_expect(c < 0x80u, 1)) {
            syms[n++] = m->sp_ascii_to_id[c];
            i++;
        } else {
            uint32_t cp = 0;
            size_t clen = decode_utf8_cp(word, i, wlen, &cp);
            if (clen == 0) {
                syms[n++] = m->sp_byte_to_id[c];
                i++;
            } else {
                int32_t cid = -1;
                if (sp_cp_lookup(m, cp, &cid)) syms[n++] = cid;
                else for (size_t k = 0; k < clen; k++) syms[n++] = m->sp_byte_to_id[word[i + k]];
                i += clen;
            }
        }
    }
    return n;
}

static inline int encode_word_sp(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
    if (wlen == 1 && word[0] < 0x80u) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->sp_ascii_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen <= 16u, 1)) {
        uint64_t w0, w1;
        load_short_key16(word, wlen, avail, &w0, &w1);
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        uint32_t h32 = (uint32_t)(h >> 32) | 1u;
        uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
        if (__builtin_expect(cache != NULL, 1)) {
            if (wlen <= 8u) {
                const FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
                if (fsl->k0 == w0 && fsl->key_len == (uint32_t)wlen) {
                    if (idvec_reserve(out, 1) != 0) return -1;
                    out->data[out->len++] = fsl->val;
                    return 0;
                }
            }
            for (int probe = 0; probe < 4; probe++) {
                const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
                if (sl->hash32 == 0u) break;
                if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                    if (wlen <= 8u && sl->val_len == 1u) fast_cache_put(cache, w0, wlen, sl->val0);
                    return emit_cache_slot(cache, sl, out);
                }
            }
        }
        int32_t syms[16];
        int n = bpe_merge_stack_ids(m, syms, (int)sp_map_initial_symbols(m, word, wlen, syms));
        if (idvec_reserve(out, (int64_t)n) != 0) return -1;
        memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
        out->len += (int64_t)n;
        if (cache != NULL) {
            if (wlen <= 8u && n == 1) fast_cache_put(cache, w0, wlen, syms[0]);
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
        return 0;
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t n = sp_map_initial_symbols(m, word, wlen, init_ids);
        int rc = bpe_merge_long_ids(m, init_ids, n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
    if (cache != NULL) {
        for (int probe = 0; probe < 4; probe++) {
            const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
            if (sl->hash32 == 0u) break;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = bpe_merge_stack_ids(m, syms, (int)sp_map_initial_symbols(m, word, wlen, syms));
    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}

int bpe_encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
) {
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        /* SentencePiece-BPE with byte fallback emits at most 1 token per input byte. */
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        const FastWordSlot *fast = cache->fast;
        while (p < end) {
            size_t q = p + 1;
            uint8_t prev = s[p];
            while (q < end) {
                uint8_t cur = s[q];
                if (cur == ' ') {
                    if (!m->sp_u_left_ok[prev]) break;
                } else if (cur < 0x80u && prev < 0x80u) {
                    if ((!is_ascii_letter(prev) || !is_ascii_letter(cur) || q - p >= 16u) &&
                        !(m->sp_cross[prev][cur >> 6] & (1ULL << (cur & 63u)))) {
                        break;
                    }
                }
                prev = cur;
                q++;
            }
            size_t wlen = q - p;
            if (wlen == 1u && s[p] < 0x80u) {
                *wp++ = m->sp_ascii_to_id[s[p]];
                p = q;
                continue;
            }
            if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
                uint64_t a;
                memcpy(&a, s + p, 8);
                uint64_t w0 = a & FAST_LEN_MASK[wlen];
                const FastWordSlot *fsl = &fast[fast_cache_index(w0, wlen)];
                if (__builtin_expect(fsl->k0 == w0 && fsl->key_len == (uint32_t)wlen, 1)) {
                    *wp++ = fsl->val;
                    p = q;
                    continue;
                }
            }
            out->len = (int64_t)(wp - out->data);
            if (encode_word_sp(m, cache, s + p, wlen, end - p, out) != 0) return -1;
            wp = out->data + out->len;
            p = q;
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = p + 1;
        uint8_t prev = s[p];
        while (q < end) {
            uint8_t cur = s[q];
            if (cur == ' ') {
                if (!m->sp_u_left_ok[prev]) break;
            } else if (cur < 0x80u && prev < 0x80u) {
                if ((!is_ascii_letter(prev) || !is_ascii_letter(cur) || q - p >= 16u) &&
                    !(m->sp_cross[prev][cur >> 6] & (1ULL << (cur & 63u)))) {
                    break;
                }
            }
            prev = cur;
            q++;
        }
        if (encode_word_sp(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
