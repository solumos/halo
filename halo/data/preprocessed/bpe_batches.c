/*
 * Worker cache/vector lifecycle, long-word heap BPE merger, chunk encoder, fallback splicer,
 * and one-shot pthread batch runner over Arrow string arrays with reusable BfdScratch buffers.
 */
#include "bpe_types.h"
#include <pthread.h>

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

/* ---------------------- Single-chunk encode & splice --------------------- */

void bpe_chunk_result_free(BpeChunkResult *res) {
    if (!res) return;
    free(res->ids);
    free(res->doc_offsets);
    free(res->fb_doc_idx);
    free(res->fb_insert_pos);
    free(res->fb_byte_start);
    free(res->fb_byte_end);
    free(res);
}

BpeChunkResult *bpe_encode_chunk_flags(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *data, const void *offsets_ptr, int32_t is_large_offsets,
    int64_t arr_offset, int32_t num_docs, int32_t eos_id, int32_t cap, int32_t flags
) {
    BpeChunkResult *res = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
    if (!res) return NULL;
    res->num_docs = num_docs;
    res->doc_offsets = (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t));
    if (!res->doc_offsets) { free(res); return NULL; }
    res->doc_offsets[0] = 0;

    IdVec ids = {0};
    FbVec fb = {0};
    const int32_t *off32 = is_large_offsets ? NULL : (const int32_t *)offsets_ptr;
    const int64_t *off64 = is_large_offsets ? (const int64_t *)offsets_ptr : NULL;

    if (num_docs > 0) {
        int64_t b_first = is_large_offsets ? off64[arr_offset] : (int64_t)off32[arr_offset];
        int64_t b_last = is_large_offsets ? off64[arr_offset + num_docs] : (int64_t)off32[arr_offset + num_docs];
        int64_t est = (b_last - b_first) / 3 + (int64_t)num_docs * 2 + 1024;
        if (est > 0 && idvec_reserve(&ids, est) != 0) goto fail;
    }

    int has_empty_doc = 0;
    for (int32_t d = 0; d < num_docs; d++) {
        int64_t b0 = is_large_offsets ? off64[arr_offset + d] : (int64_t)off32[arr_offset + d];
        int64_t b1 = is_large_offsets ? off64[arr_offset + d + 1] : (int64_t)off32[arr_offset + d + 1];
        const uint8_t *s = (b1 > b0) ? (data + b0) : NULL;
        if (bpe_encode_one_doc_flags(
                m, cache, s, b0, b1, d, 0, eos_id, cap, flags, &ids, &fb, res->doc_offsets, &has_empty_doc
            ) != 0) {
            goto fail;
        }
    }

    res->ids = ids.data;
    res->num_ids = ids.len;
    res->fb_doc_idx = fb.doc_idx;
    res->fb_insert_pos = fb.insert_pos;
    res->fb_byte_start = fb.byte_start;
    res->fb_byte_end = fb.byte_end;
    res->num_fallbacks = fb.len;
    res->out_docs = num_docs;

    if (fb.len == 0 && has_empty_doc) {
        int32_t out_d = 0;
        for (int32_t d = 0; d < num_docs; d++) {
            int32_t s0 = res->doc_offsets[d], s1 = res->doc_offsets[d + 1];
            if (s1 > s0) res->doc_offsets[++out_d] = s1;
        }
        res->out_docs = out_d;
    }
    return res;

fail:
    free(ids.data);
    fbvec_free(&fb);
    free(res->doc_offsets);
    free(res);
    return NULL;
}

BpeChunkResult *bpe_encode_chunk(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *data, const void *offsets_ptr, int32_t is_large_offsets,
    int64_t arr_offset, int32_t num_docs, int32_t eos_id, int32_t cap
) {
    return bpe_encode_chunk_flags(m, cache, data, offsets_ptr, is_large_offsets, arr_offset, num_docs, eos_id, cap, 0);
}

void bpe_copy_result(const BpeChunkResult *res, int32_t *out_ids, int32_t *out_offsets) {
    if (res->num_ids > 0) memcpy(out_ids, res->ids, (size_t)res->num_ids * sizeof(int32_t));
    memcpy(out_offsets, res->doc_offsets, (size_t)(res->out_docs + 1) * sizeof(int32_t));
}

int32_t bpe_splice_fallbacks(
    const BpeChunkResult *res, const int32_t *fb_ids, const int32_t *fb_id_offsets,
    int32_t eos_id, int32_t cap, int32_t *out_ids, int32_t *out_offsets, int64_t *out_num_ids
) {
    int32_t fb_cur = 0, nfb = res->num_fallbacks, out_d = 0;
    int64_t w = 0;
    out_offsets[0] = 0;

    for (int32_t d = 0; d < res->num_docs; d++) {
        int32_t b0 = res->doc_offsets[d], b1 = res->doc_offsets[d + 1];
        int32_t blen = b1 - b0;

        if (fb_cur >= nfb || res->fb_doc_idx[fb_cur] != d) {
            if (blen > 0) {
                if (w + (int64_t)blen > INT32_MAX) return -1;
                memcpy(out_ids + w, res->ids + b0, (size_t)blen * sizeof(int32_t));
                w += blen;
                out_offsets[++out_d] = (int32_t)w;
            }
            continue;
        }

        int64_t doc_start = w;
        int32_t rel = 0;
        while (fb_cur < nfb && res->fb_doc_idx[fb_cur] == d) {
            int32_t ins = res->fb_insert_pos[fb_cur];
            if (ins > rel) {
                int32_t copy_n = ins - rel;
                if (cap >= 0) {
                    int64_t rem = (int64_t)cap - (w - doc_start);
                    if (rem <= 0) copy_n = 0;
                    else if ((int64_t)copy_n > rem) copy_n = (int32_t)rem;
                }
                if (copy_n > 0) {
                    memcpy(out_ids + w, res->ids + b0 + rel, (size_t)copy_n * sizeof(int32_t));
                    w += copy_n;
                }
                rel = ins;
            }
            int32_t f0 = fb_id_offsets[fb_cur], f1 = fb_id_offsets[fb_cur + 1];
            int32_t flen = f1 - f0;
            if (flen > 0) {
                if (cap >= 0) {
                    int64_t rem = (int64_t)cap - (w - doc_start);
                    if (rem <= 0) flen = 0;
                    else if ((int64_t)flen > rem) flen = (int32_t)rem;
                }
                if (flen > 0) {
                    memcpy(out_ids + w, fb_ids + f0, (size_t)flen * sizeof(int32_t));
                    w += flen;
                }
            }
            fb_cur++;
        }
        if (rel < blen) {
            int32_t tail = blen - rel;
            if (cap >= 0) {
                int64_t rem = (int64_t)cap - (w - doc_start);
                if (rem <= 0) tail = 0;
                else if ((int64_t)tail > rem) tail = (int32_t)rem;
            }
            if (tail > 0) {
                memcpy(out_ids + w, res->ids + b0 + rel, (size_t)tail * sizeof(int32_t));
                w += tail;
            }
        }
        if (eos_id >= 0) out_ids[w++] = eos_id;
        if (w > INT32_MAX) return -1;
        if (w > doc_start) out_offsets[++out_d] = (int32_t)w;
    }
    *out_num_ids = w;
    return out_d;
}

/* ---------------------- One-shot pthread batch runner -------------------- */

void bpe_batches_result_free(BpeBatchesResult *r) {
    if (!r) return;
    if (r->batches) {
        for (int32_t b = 0; b < r->num_batches; b++) {
            free(r->batches[b].ids);
            free(r->batches[b].offsets);
            free(r->batches[b].seq_lengths);
            free(r->batches[b].seq_offsets);
            bpe_chunk_result_free(r->batches[b].pending_res);
            free(r->batches[b].fb_chunk_idx);
        }
        free(r->batches);
    }
    free(r->fb_chunk_idx);
    free(r->fb_byte_start);
    free(r->fb_byte_end);
    free(r);
}

typedef struct {
    const BpeModel       *model;
    const ArrowChunkDesc *chunks;
    int32_t               num_chunks;
    int64_t               total_rows;
    int32_t               batch_size;
    int32_t               encode_flags;
    BpeBatchesResult     *res;
    int32_t               next_batch;
    int32_t               err;
} BatchEncodeCtx;

static int find_arrow_chunk(const ArrowChunkDesc *chunks, int32_t num_chunks, int64_t row) {
    int32_t lo = 0, hi = num_chunks - 1;
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (row < chunks[mid].row_start) hi = mid - 1;
        else if (row >= chunks[mid].row_start + chunks[mid].num_rows) lo = mid + 1;
        else return mid;
    }
    return 0;
}

static int pack_ids_into_slot(
    BatchSlot *slot, const int32_t *in_ids, const int32_t *in_offsets,
    int32_t num_docs, int32_t seq_length, int32_t split_overflow, BfdScratch *sc
) {
    BpePackedResult *pk = bpe_pack_bfd_with_scratch(
        in_ids, in_offsets, 0, num_docs, seq_length, split_overflow, sc
    );
    if (!pk) return -1;
    slot->ids = pk->ids;
    slot->offsets = pk->offsets;
    slot->seq_lengths = pk->seq_lengths;
    slot->seq_offsets = pk->seq_offsets;
    slot->num_ids = pk->num_ids;
    slot->num_rows = pk->num_bins;
    slot->num_frags = pk->num_frags;
    pk->ids = NULL;
    pk->offsets = NULL;
    pk->seq_lengths = NULL;
    pk->seq_offsets = NULL;
    bpe_packed_result_free(pk);
    return 0;
}

static void *batch_encode_worker(void *arg) {
    BatchEncodeCtx *ctx = (BatchEncodeCtx *)arg;
    const BpeModel *m = ctx->model;
    BpeBatchesResult *res = ctx->res;
    BpeWorkerCache *cache = bpe_cache_create();
    if (!cache) {
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    IdVec scratch_ids = {0};
    BfdScratch bfd_sc = {0};
    int32_t *scratch_offs = (int32_t *)malloc(((size_t)ctx->batch_size + 1u) * sizeof(int32_t));
    if (!scratch_offs) {
        bpe_cache_free(cache);
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t b = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= res->num_batches) break;

        int64_t g_start = (int64_t)b * (int64_t)ctx->batch_size;
        int32_t num_docs = (int32_t)((g_start + ctx->batch_size <= ctx->total_rows)
                                         ? ctx->batch_size
                                         : (ctx->total_rows - g_start));
        int32_t ac = find_arrow_chunk(ctx->chunks, ctx->num_chunks, g_start);

        /* Pre-estimate output tokens from the batch's raw byte span to avoid 10x realloc doubling per batch. */
        int64_t batch_bytes = 0;
        {
            int32_t cidx = ac;
            int64_t rem = (int64_t)num_docs;
            int64_t cur = g_start;
            while (rem > 0 && cidx < ctx->num_chunks) {
                const ArrowChunkDesc *cd = &ctx->chunks[cidx];
                int64_t l0 = cd->arr_offset + (cur - cd->row_start);
                int64_t take = (cd->row_start + cd->num_rows) - cur;
                if (take > rem) take = rem;
                if (cd->is_large) {
                    const int64_t *o64 = (const int64_t *)cd->offsets;
                    batch_bytes += o64[l0 + take] - o64[l0];
                } else {
                    const int32_t *o32 = (const int32_t *)cd->offsets;
                    batch_bytes += (int64_t)o32[l0 + take] - (int64_t)o32[l0];
                }
                cur += take;
                rem -= take;
                cidx++;
            }
        }

        IdVec local_ids = {0};
        IdVec *ids_p = (res->pack_mode != 0) ? &scratch_ids : &local_ids;
        ids_p->len = 0;
        if (batch_bytes > 0) {
            int64_t est = batch_bytes / 3 + (int64_t)num_docs * 2 + 4096;
            if (res->cap >= 0) {
                int64_t cap_bound = (int64_t)num_docs * ((int64_t)res->cap + 1) + 64;
                if (est > cap_bound) est = cap_bound;
            }
            if (est > ids_p->cap) {
                if (idvec_reserve(ids_p, est) != 0) {
                    free(local_ids.data);
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
            }
        }

        int32_t *doc_offs = (res->pack_mode != 0)
            ? scratch_offs
            : (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t));
        if (!doc_offs) {
            free(local_ids.data);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }
        doc_offs[0] = 0;

        FbVec fb = {0};
        fb.track_chunk = 1;
        int has_empty_doc = 0;
        int failed = 0;

        for (int32_t d = 0; d < num_docs; d++) {
            int64_t g = g_start + d;
            while (ac + 1 < ctx->num_chunks && g >= ctx->chunks[ac].row_start + ctx->chunks[ac].num_rows) ac++;
            const ArrowChunkDesc *cd = &ctx->chunks[ac];
            int64_t lidx = cd->arr_offset + (g - cd->row_start);
            int64_t b0, b1;
            if (cd->is_large) {
                const int64_t *o64 = (const int64_t *)cd->offsets;
                b0 = o64[lidx];
                b1 = o64[lidx + 1];
            } else {
                const int32_t *o32 = (const int32_t *)cd->offsets;
                b0 = (int64_t)o32[lidx];
                b1 = (int64_t)o32[lidx + 1];
            }
            const uint8_t *s = (b1 > b0) ? (cd->data + b0) : NULL;
            if (bpe_encode_one_doc_flags(
                    m, cache, s, b0, b1, d, ac, res->eos_id, res->cap, ctx->encode_flags,
                    ids_p, &fb, doc_offs, &has_empty_doc
                ) != 0) {
                failed = 1;
                break;
            }
        }

        if (failed) {
            fbvec_free(&fb);
            if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        BatchSlot *slot = &res->batches[b];
        if (fb.len == 0) {
            fbvec_free(&fb);
            int32_t out_docs = num_docs;
            if (has_empty_doc) {
                int32_t out_d = 0;
                for (int32_t d = 0; d < num_docs; d++) {
                    int32_t s0 = doc_offs[d], s1 = doc_offs[d + 1];
                    if (s1 > s0) doc_offs[++out_d] = s1;
                }
                out_docs = out_d;
            }
            slot->kept_rows = out_docs;
            if (res->pack_mode != 0) {
                if (pack_ids_into_slot(slot, ids_p->data, doc_offs, out_docs, res->seq_length, res->pack_mode == 2, &bfd_sc) != 0) {
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
            } else {
                slot->ids = local_ids.data;
                slot->offsets = doc_offs;
                slot->num_ids = ids_p->len;
                slot->num_rows = out_docs;
            }
        } else {
            BpeChunkResult *cr = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
            if (!cr) {
                fbvec_free(&fb);
                if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
            if (res->pack_mode != 0) {
                cr->ids = ids_p->len ? (int32_t *)malloc((size_t)ids_p->len * sizeof(int32_t)) : NULL;
                cr->doc_offsets = (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t));
                if ((ids_p->len && !cr->ids) || !cr->doc_offsets) {
                    free(cr->ids); free(cr->doc_offsets); free(cr);
                    fbvec_free(&fb);
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
                if (ids_p->len) memcpy(cr->ids, ids_p->data, (size_t)ids_p->len * sizeof(int32_t));
                memcpy(cr->doc_offsets, doc_offs, (size_t)(num_docs + 1) * sizeof(int32_t));
            } else {
                cr->ids = local_ids.data;
                cr->doc_offsets = doc_offs;
            }
            cr->num_ids = ids_p->len;
            cr->num_docs = num_docs;
            cr->out_docs = num_docs;
            cr->fb_doc_idx = fb.doc_idx;
            cr->fb_insert_pos = fb.insert_pos;
            cr->fb_byte_start = fb.byte_start;
            cr->fb_byte_end = fb.byte_end;
            cr->num_fallbacks = fb.len;
            slot->pending_res = cr;
            slot->fb_chunk_idx = fb.chunk_idx;
        }
    }

    bfd_scratch_free(&bfd_sc);
    free(scratch_ids.data);
    free(scratch_offs);
    bpe_cache_free(cache);
    return NULL;
}

BpeBatchesResult *bpe_encode_batches_mt(
    const BpeModel *m,
    const ArrowChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t batch_size,
    int32_t eos_id,
    int32_t cap,
    int32_t pack_mode,
    int32_t seq_length,
    int32_t encode_flags,
    int32_t num_threads
) {
    if (!m || num_chunks <= 0 || total_rows <= 0 || batch_size <= 0) return NULL;
    BpeBatchesResult *res = (BpeBatchesResult *)calloc(1, sizeof(BpeBatchesResult));
    if (!res) return NULL;
    int64_t nb64 = (total_rows - 1) / batch_size + 1;
    if (nb64 > INT32_MAX) { free(res); return NULL; }
    res->num_batches = (int32_t)nb64;
    res->pack_mode = pack_mode;
    res->eos_id = eos_id;
    res->cap = cap;
    res->seq_length = seq_length;
    res->num_threads = num_threads > 1 ? num_threads : 1;
    res->batches = (BatchSlot *)calloc((size_t)res->num_batches, sizeof(BatchSlot));
    if (!res->batches) { free(res); return NULL; }

    int32_t workers = res->num_threads;
    if (workers > res->num_batches) workers = res->num_batches;
    if (workers > 64) workers = 64;

    BatchEncodeCtx ctx = {m, chunks, num_chunks, total_rows, batch_size, encode_flags, res, 0, 0};
    if (workers == 1) {
        batch_encode_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, batch_encode_worker, &ctx) == 0) spawned++;
        }
        batch_encode_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    if (ctx.err != 0) {
        bpe_batches_result_free(res);
        return NULL;
    }

    int32_t total_fb = 0;
    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) {
        BatchSlot *slot = &res->batches[b];
        if (slot->pending_res != NULL) {
            slot->fb_global_start = total_fb;
            total_fb += slot->pending_res->num_fallbacks;
        } else {
            kept += slot->kept_rows;
        }
    }
    res->kept_rows = kept;
    res->total_fallbacks = total_fb;

    if (total_fb > 0) {
        res->fb_chunk_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        res->fb_byte_start = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        res->fb_byte_end = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        if (!res->fb_chunk_idx || !res->fb_byte_start || !res->fb_byte_end) {
            bpe_batches_result_free(res);
            return NULL;
        }
        for (int32_t b = 0; b < res->num_batches; b++) {
            BatchSlot *slot = &res->batches[b];
            if (slot->pending_res == NULL) continue;
            int32_t nf = slot->pending_res->num_fallbacks;
            int32_t base = slot->fb_global_start;
            memcpy(res->fb_chunk_idx + base, slot->fb_chunk_idx, (size_t)nf * sizeof(int32_t));
            memcpy(res->fb_byte_start + base, slot->pending_res->fb_byte_start, (size_t)nf * sizeof(int64_t));
            memcpy(res->fb_byte_end + base, slot->pending_res->fb_byte_end, (size_t)nf * sizeof(int64_t));
        }
    }
    return res;
}

typedef struct {
    BpeBatchesResult *res;
    const int32_t    *fb_ids;
    const int32_t    *fb_offsets;
    int32_t           next_batch;
    int32_t           err;
} BatchFinalizeCtx;

static void *batch_finalize_worker(void *arg) {
    BatchFinalizeCtx *ctx = (BatchFinalizeCtx *)arg;
    BpeBatchesResult *res = ctx->res;
    BfdScratch bfd_sc = {0};
    IdVec splice_ids_sc = {0};
    int32_t *splice_offs_sc = NULL;
    int32_t splice_offs_cap = 0;
    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t b = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= res->num_batches) break;
        BatchSlot *slot = &res->batches[b];
        if (slot->pending_res == NULL) continue;

        BpeChunkResult *cr = slot->pending_res;
        int32_t nf = cr->num_fallbacks;
        int32_t gbase = slot->fb_global_start;
        int32_t base_id_off = ctx->fb_offsets[gbase];
        int32_t total_fb_ids = ctx->fb_offsets[gbase + nf] - base_id_off;

        int32_t *local_fb_offs = (int32_t *)malloc(((size_t)nf + 1u) * sizeof(int32_t));
        if (!local_fb_offs) { __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE); break; }
        for (int32_t k = 0; k <= nf; k++) local_fb_offs[k] = ctx->fb_offsets[gbase + k] - base_id_off;

        int64_t max_out = cr->num_ids + (int64_t)total_fb_ids + (int64_t)cr->num_docs + 16;
        int32_t *spliced_ids = NULL;
        int32_t *spliced_offs = NULL;
        if (res->pack_mode != 0) {
            splice_ids_sc.len = 0;
            if (max_out > 0 && idvec_reserve(&splice_ids_sc, max_out) != 0) {
                free(local_fb_offs);
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
            if (cr->num_docs + 1 > splice_offs_cap) {
                int32_t *no = (int32_t *)realloc(splice_offs_sc, ((size_t)cr->num_docs + 1u) * sizeof(int32_t));
                if (!no) {
                    free(local_fb_offs);
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
                splice_offs_sc = no;
                splice_offs_cap = cr->num_docs + 1;
            }
            spliced_ids = splice_ids_sc.data;
            spliced_offs = splice_offs_sc;
        } else {
            spliced_ids = (int32_t *)malloc((size_t)(max_out > 0 ? max_out : 1) * sizeof(int32_t));
            spliced_offs = (int32_t *)malloc(((size_t)cr->num_docs + 1u) * sizeof(int32_t));
            if (!spliced_ids || !spliced_offs) {
                free(local_fb_offs); free(spliced_ids); free(spliced_offs);
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
        }
        int64_t out_nids = 0;
        int32_t out_docs = bpe_splice_fallbacks(
            cr, ctx->fb_ids + base_id_off, local_fb_offs,
            res->eos_id, res->cap, spliced_ids, spliced_offs, &out_nids
        );
        free(local_fb_offs);
        bpe_chunk_result_free(cr);
        slot->pending_res = NULL;
        free(slot->fb_chunk_idx);
        slot->fb_chunk_idx = NULL;

        if (out_docs < 0) {
            if (res->pack_mode == 0) { free(spliced_ids); free(spliced_offs); }
            __atomic_store_n(&ctx->err, -2, __ATOMIC_RELEASE);
            break;
        }

        slot->kept_rows = out_docs;
        if (res->pack_mode != 0) {
            int rc = pack_ids_into_slot(slot, spliced_ids, spliced_offs, out_docs, res->seq_length, res->pack_mode == 2, &bfd_sc);
            if (rc != 0) { __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE); break; }
        } else {
            slot->ids = spliced_ids;
            slot->offsets = spliced_offs;
            slot->num_ids = out_nids;
            slot->num_rows = out_docs;
        }
    }
    free(splice_ids_sc.data);
    free(splice_offs_sc);
    bfd_scratch_free(&bfd_sc);
    return NULL;
}

int32_t bpe_finalize_batches_mt(BpeBatchesResult *res, const int32_t *fb_ids, const int32_t *fb_offsets) {
    if (!res) return -1;
    if (res->total_fallbacks == 0) return 0;
    if (!fb_offsets) return -1;

    int32_t workers = res->num_threads;
    if (workers > res->num_batches) workers = res->num_batches;
    if (workers > 64) workers = 64;

    BatchFinalizeCtx ctx = {res, fb_ids, fb_offsets, 0, 0};
    if (workers == 1) {
        batch_finalize_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, batch_finalize_worker, &ctx) == 0) spawned++;
        }
        batch_finalize_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    if (ctx.err != 0) return ctx.err;

    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) kept += res->batches[b].kept_rows;
    res->kept_rows = kept;
    return 0;
}
