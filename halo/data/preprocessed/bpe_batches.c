/*
 * Slab allocator and one-shot pthread batch runner over Arrow string arrays with reusable BfdScratch buffers.
 */
#define _DEFAULT_SOURCE
#include "bpe_types.h"
#include <limits.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

static void *alloc_batch_ids(size_t nbytes) {
    if (nbytes == 0) nbytes = 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 2u << 20, nbytes) != 0) return NULL;
        (void)madvise(ptr, nbytes, MADV_HUGEPAGE);
        return ptr;
    }
#endif
    return malloc(nbytes);
}

static int bpe_init_worker_attr(pthread_attr_t *attr) {
    if (pthread_attr_init(attr) != 0) return 0;
    size_t stack_sz = 512u * 1024u;
#ifdef PTHREAD_STACK_MIN
    if (stack_sz < (size_t)PTHREAD_STACK_MIN) stack_sz = (size_t)PTHREAD_STACK_MIN;
#endif
    (void)pthread_attr_setstacksize(attr, stack_sz);
    return 1;
}

#define BPE_SLAB_INTS ((int64_t)(4u << 20))

int32_t *bpe_slab_alloc_ids(BpeWorkerSlab *slab, int64_t count, int *out_from_slab) {
    if (out_from_slab) *out_from_slab = 0;
    if (slab != NULL && count > 0 && count <= BPE_SLAB_INTS) {
        if (slab->cap - slab->used < count) {
            BpeSlabNode *node = (BpeSlabNode *)malloc(sizeof(BpeSlabNode));
            int32_t *mem = node ? (int32_t *)alloc_batch_ids((size_t)BPE_SLAB_INTS * sizeof(int32_t)) : NULL;
            if (!node || !mem) {
                free(mem);
                free(node);
                return NULL;
            }
            node->data = mem;
            node->next = slab->head;
            slab->head = node;
            if (!slab->tail) slab->tail = node;
            slab->buf = mem;
            slab->cap = BPE_SLAB_INTS;
            slab->used = 0;
        }
        int32_t *ptr = slab->buf + slab->used;
        slab->used += count;
        if (out_from_slab) *out_from_slab = 1;
        return ptr;
    }
    return (int32_t *)alloc_batch_ids((size_t)(count > 0 ? count : 1) * sizeof(int32_t));
}

/* ---------------------- One-shot pthread batch runner -------------------- */

void bpe_batches_result_free(BpeBatchesResult *r) {
    if (!r) return;
    if (r->batches) {
        for (int32_t b = 0; b < r->num_batches; b++) {
            if (!r->batches[b].ids_from_slab) free(r->batches[b].ids);
            free(r->batches[b].offsets);
            free(r->batches[b].seq_lengths);
            free(r->batches[b].seq_offsets);
            bpe_chunk_result_free(r->batches[b].pending_res);
            free(r->batches[b].fb_chunk_idx);
        }
        free(r->batches);
    }
    BpeSlabNode *slab = r->id_slabs;
    while (slab) {
        BpeSlabNode *next = slab->next;
        free(slab->data);
        free(slab);
        slab = next;
    }
    free(r->fb_chunk_idx);
    free(r->fb_byte_start);
    free(r->fb_byte_end);
    free(r);
}

#define TAIL_SUB_PARTS 4

typedef struct {
    int32_t *ids;
    int32_t *doc_offs;
    int64_t  num_ids;
    int32_t  num_docs;
    int      has_empty_doc;
    FbVec    fb;
} TailSubResult;

typedef struct {
    int32_t       batch_idx;
    int32_t       num_docs;
    int32_t       remaining;
    TailSubResult parts[TAIL_SUB_PARTS];
} TailBatchState;

typedef struct {
    int64_t bytes;
    int32_t idx;
} BatchSizeOrder;

typedef struct {
    const BpeModel       *model;
    const ArrowChunkDesc *chunks;
    int32_t               num_chunks;
    int64_t               total_rows;
    int32_t               batch_size;
    int32_t               encode_flags;
    BpeBatchesResult     *res;
    const int32_t        *whole_order;
    int32_t               num_whole;
    TailBatchState       *tail_batches;
    int32_t               total_subs;
    int32_t               next_whole;
    int32_t               next_sub;
    int32_t               err;
} BatchEncodeCtx;

static int cmp_batch_order_desc(const void *a, const void *b) {
    const BatchSizeOrder *ba = (const BatchSizeOrder *)a;
    const BatchSizeOrder *bb = (const BatchSizeOrder *)b;
    if (ba->bytes > bb->bytes) return -1;
    if (ba->bytes < bb->bytes) return 1;
    return (ba->idx < bb->idx) ? -1 : (ba->idx > bb->idx ? 1 : 0);
}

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

static int64_t compute_span_bytes(
    const ArrowChunkDesc *chunks, int32_t num_chunks, int64_t g_start, int32_t num_docs, int32_t ac
) {
    int64_t total = 0;
    int32_t cidx = ac;
    int64_t rem = (int64_t)num_docs;
    int64_t cur = g_start;
    while (rem > 0 && cidx < num_chunks) {
        const ArrowChunkDesc *cd = &chunks[cidx];
        int64_t l0 = cd->arr_offset + (cur - cd->row_start);
        int64_t take = (cd->row_start + cd->num_rows) - cur;
        if (take > rem) take = rem;
        if (cd->is_large) {
            const int64_t *o64 = (const int64_t *)cd->offsets;
            total += o64[l0 + take] - o64[l0];
        } else {
            const int32_t *o32 = (const int32_t *)cd->offsets;
            total += (int64_t)o32[l0 + take] - (int64_t)o32[l0];
        }
        cur += take;
        rem -= take;
        cidx++;
    }
    return total;
}

static int64_t estimate_ids_capacity(int64_t span_bytes, int32_t num_docs, int32_t cap) {
    if (span_bytes <= 0) return 0;
    int64_t est = span_bytes / 3 + (int64_t)num_docs * 2 + 4096;
    if (cap >= 0) {
        int64_t cap_bound = (int64_t)num_docs * ((int64_t)cap + 1) + 64;
        if (est > cap_bound) est = cap_bound;
    }
    return est;
}

static int pack_ids_into_slot(
    BatchSlot *slot, const int32_t *in_ids, const int32_t *in_offsets,
    int32_t num_docs, int32_t seq_length, int32_t split_overflow, BfdScratch *sc,
    BpeWorkerSlab *slab
) {
    int ids_from_slab = 0;
    BpePackedResult *pk = bpe_pack_bfd_with_slab(
        in_ids, in_offsets, 0, num_docs, seq_length, split_overflow, sc, slab, &ids_from_slab
    );
    if (!pk) return -1;
    slot->ids = pk->ids;
    slot->ids_from_slab = ids_from_slab;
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

static int encode_row_range(
    const BatchEncodeCtx *ctx, BpeWorkerCache *cache, int64_t g_start, int32_t num_docs,
    int32_t ac, IdVec *ids_p, int32_t *doc_offs, FbVec *fb, int *has_empty_doc
) {
    const BpeModel *m = ctx->model;
    const BpeBatchesResult *res = ctx->res;
    doc_offs[0] = 0;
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
                ids_p, fb, doc_offs, has_empty_doc
            ) != 0) {
            return -1;
        }
    }
    return 0;
}

static int finish_encoded_batch(
    BpeBatchesResult *res, BatchSlot *slot, IdVec *ids_p, int32_t *doc_offs,
    int32_t num_docs, FbVec *fb, int has_empty_doc, BfdScratch *bfd_sc, BpeWorkerSlab *slab
) {
    if (fb->len == 0) {
        fbvec_free(fb);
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
            return pack_ids_into_slot(
                slot, ids_p->data, doc_offs, out_docs, res->seq_length, res->pack_mode == 2, bfd_sc, slab
            );
        }
        slot->ids = ids_p->data;
        slot->ids_from_slab = ids_p->is_slab;
        slot->offsets = doc_offs;
        slot->num_ids = ids_p->len;
        slot->num_rows = out_docs;
        return 0;
    }

    BpeChunkResult *cr = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
    if (!cr) {
        fbvec_free(fb);
        return -1;
    }
    if (res->pack_mode != 0 || ids_p->is_slab) {
        cr->ids = ids_p->len ? (int32_t *)malloc((size_t)ids_p->len * sizeof(int32_t)) : NULL;
        cr->doc_offsets = (res->pack_mode != 0)
            ? (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t))
            : doc_offs;
        if ((ids_p->len && !cr->ids) || !cr->doc_offsets) {
            free(cr->ids);
            if (res->pack_mode != 0) free(cr->doc_offsets);
            free(cr);
            fbvec_free(fb);
            return -1;
        }
        if (ids_p->len) memcpy(cr->ids, ids_p->data, (size_t)ids_p->len * sizeof(int32_t));
        if (res->pack_mode != 0) memcpy(cr->doc_offsets, doc_offs, (size_t)(num_docs + 1) * sizeof(int32_t));
    } else {
        cr->ids = ids_p->data;
        cr->doc_offsets = doc_offs;
    }
    cr->num_ids = ids_p->len;
    cr->num_docs = num_docs;
    cr->out_docs = num_docs;
    cr->fb_doc_idx = fb->doc_idx;
    cr->fb_insert_pos = fb->insert_pos;
    cr->fb_byte_start = fb->byte_start;
    cr->fb_byte_end = fb->byte_end;
    cr->num_fallbacks = fb->len;
    slot->pending_res = cr;
    slot->fb_chunk_idx = fb->chunk_idx;
    return 0;
}

static void free_tail_sub_result(TailSubResult *sr) {
    free(sr->ids);
    free(sr->doc_offs);
    fbvec_free(&sr->fb);
    memset(sr, 0, sizeof(*sr));
}

static int merge_and_finish_tail_batch(
    BpeBatchesResult *res, TailBatchState *tb, IdVec *scratch_ids, int32_t *scratch_offs,
    BfdScratch *bfd_sc, BpeWorkerSlab *slab
) {
    if (res->pack_mode == 0) return -1;
    int64_t total_ids = 0;
    int32_t total_fb = 0;
    int has_empty = 0;
    for (int k = 0; k < TAIL_SUB_PARTS; k++) {
        total_ids += tb->parts[k].num_ids;
        total_fb += tb->parts[k].fb.len;
        has_empty |= tb->parts[k].has_empty_doc;
    }
    if (total_ids > INT32_MAX - 16) return -1;

    scratch_ids->len = 0;
    if (total_ids > scratch_ids->cap && idvec_reserve(scratch_ids, total_ids) != 0) return -1;

    FbVec merged_fb = {0};
    merged_fb.track_chunk = 1;
    if (total_fb > 0) {
        merged_fb.doc_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        merged_fb.insert_pos = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        merged_fb.byte_start = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        merged_fb.byte_end = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        merged_fb.chunk_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        if (!merged_fb.doc_idx || !merged_fb.insert_pos || !merged_fb.byte_start ||
            !merged_fb.byte_end || !merged_fb.chunk_idx) {
            fbvec_free(&merged_fb);
            return -1;
        }
        merged_fb.cap = total_fb;
    }

    int32_t id_base = 0;
    int32_t doc_base = 0;
    int32_t fb_base = 0;
    scratch_offs[0] = 0;
    for (int k = 0; k < TAIL_SUB_PARTS; k++) {
        TailSubResult *sr = &tb->parts[k];
        if (sr->num_ids > 0) {
            memcpy(scratch_ids->data + id_base, sr->ids, (size_t)sr->num_ids * sizeof(int32_t));
        }
        for (int32_t d = 1; d <= sr->num_docs; d++) {
            scratch_offs[doc_base + d] = id_base + sr->doc_offs[d];
        }
        for (int32_t f = 0; f < sr->fb.len; f++) {
            merged_fb.doc_idx[fb_base + f] = doc_base + sr->fb.doc_idx[f];
            merged_fb.insert_pos[fb_base + f] = sr->fb.insert_pos[f];
            merged_fb.byte_start[fb_base + f] = sr->fb.byte_start[f];
            merged_fb.byte_end[fb_base + f] = sr->fb.byte_end[f];
            merged_fb.chunk_idx[fb_base + f] = sr->fb.chunk_idx[f];
        }
        fb_base += sr->fb.len;
        id_base += (int32_t)sr->num_ids;
        doc_base += sr->num_docs;
        free_tail_sub_result(sr);
    }
    scratch_ids->len = total_ids;
    merged_fb.len = fb_base;
    return finish_encoded_batch(
        res, &res->batches[tb->batch_idx], scratch_ids, scratch_offs, tb->num_docs, &merged_fb, has_empty, bfd_sc, slab
    );
}

static void *batch_encode_worker(void *arg) {
    BatchEncodeCtx *ctx = (BatchEncodeCtx *)arg;
    BpeBatchesResult *res = ctx->res;
    BpeWorkerCache *cache = bpe_cache_create();
    if (!cache) {
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    IdVec scratch_ids = {0};
    BfdScratch bfd_sc = {0};
    BpeWorkerSlab slab = {0};
    int32_t *scratch_offs = (int32_t *)malloc(((size_t)ctx->batch_size + 1u) * sizeof(int32_t));
    if (!scratch_offs) {
        bpe_cache_free(cache);
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    int use_unpacked_slabs = (res->pack_mode == 0 && res->num_batches > res->num_threads);
    BpeWorkerSlab *pack_slab = (res->pack_mode != 0 && res->num_batches > res->num_threads) ? &slab : NULL;
    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t w_idx = __atomic_fetch_add(&ctx->next_whole, 1, __ATOMIC_RELAXED);
        if (w_idx >= ctx->num_whole) break;
        int32_t b = ctx->whole_order[w_idx];

        int64_t g_start = (int64_t)b * (int64_t)ctx->batch_size;
        int32_t num_docs = (int32_t)((g_start + ctx->batch_size <= ctx->total_rows)
                                         ? ctx->batch_size
                                         : (ctx->total_rows - g_start));
        int32_t ac = find_arrow_chunk(ctx->chunks, ctx->num_chunks, g_start);
        int64_t batch_bytes = compute_span_bytes(ctx->chunks, ctx->num_chunks, g_start, num_docs, ac);
        int64_t est = estimate_ids_capacity(batch_bytes, num_docs, res->cap);

        IdVec local_ids = {0};
        IdVec *ids_p = (res->pack_mode != 0) ? &scratch_ids : &local_ids;
        ids_p->len = 0;
        if (use_unpacked_slabs && est > 0 && est <= BPE_SLAB_INTS) {
            if (slab.cap - slab.used < est) {
                BpeSlabNode *node = (BpeSlabNode *)malloc(sizeof(BpeSlabNode));
                int32_t *mem = node ? (int32_t *)alloc_batch_ids((size_t)BPE_SLAB_INTS * sizeof(int32_t)) : NULL;
                if (!node || !mem) {
                    free(mem);
                    free(node);
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
                node->data = mem;
                node->next = slab.head;
                slab.head = node;
                if (!slab.tail) slab.tail = node;
                slab.buf = mem;
                slab.cap = BPE_SLAB_INTS;
                slab.used = 0;
            }
            local_ids.data = slab.buf + slab.used;
            local_ids.cap = slab.cap - slab.used;
            local_ids.is_slab = 1;
        } else if (est > ids_p->cap) {
            if (res->pack_mode == 0 && local_ids.data == NULL) {
                local_ids.data = (int32_t *)alloc_batch_ids((size_t)est * sizeof(int32_t));
                if (!local_ids.data) {
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
                local_ids.cap = est;
            } else if (idvec_reserve(ids_p, est) != 0) {
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
        }

        int32_t *doc_offs = (res->pack_mode != 0)
            ? scratch_offs
            : (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t));
        if (!doc_offs) {
            if (!local_ids.is_slab) free(local_ids.data);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        FbVec fb = {0};
        fb.track_chunk = 1;
        int has_empty_doc = 0;
        if (encode_row_range(ctx, cache, g_start, num_docs, ac, ids_p, doc_offs, &fb, &has_empty_doc) != 0) {
            fbvec_free(&fb);
            if (res->pack_mode == 0) {
                if (!local_ids.is_slab) free(local_ids.data);
                free(doc_offs);
            }
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }
        int had_fb = (fb.len > 0);
        if (finish_encoded_batch(
                res, &res->batches[b], ids_p, doc_offs, num_docs, &fb, has_empty_doc, &bfd_sc, pack_slab
            ) != 0) {
            if (res->pack_mode == 0) {
                if (!local_ids.is_slab) free(local_ids.data);
                free(doc_offs);
            }
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }
        if (res->pack_mode == 0 && local_ids.is_slab && !had_fb) {
            slab.used += local_ids.len;
        }
    }

    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t s_idx = __atomic_fetch_add(&ctx->next_sub, 1, __ATOMIC_RELAXED);
        if (s_idx >= ctx->total_subs) break;

        int32_t t = s_idx / TAIL_SUB_PARTS;
        int32_t part = s_idx % TAIL_SUB_PARTS;
        TailBatchState *tb = &ctx->tail_batches[t];
        int32_t b = tb->batch_idx;
        int64_t b_start = (int64_t)b * (int64_t)ctx->batch_size;
        int32_t d0 = (int32_t)(((int64_t)tb->num_docs * part) / TAIL_SUB_PARTS);
        int32_t d1 = (int32_t)(((int64_t)tb->num_docs * (part + 1)) / TAIL_SUB_PARTS);
        int32_t sub_docs = d1 - d0;
        int64_t g_start = b_start + d0;
        int32_t ac = find_arrow_chunk(ctx->chunks, ctx->num_chunks, g_start);
        int64_t span_bytes = compute_span_bytes(ctx->chunks, ctx->num_chunks, g_start, sub_docs, ac);
        int64_t est = estimate_ids_capacity(span_bytes, sub_docs, res->cap);

        IdVec sub_ids = {0};
        if (est > 0) {
            sub_ids.data = (int32_t *)malloc((size_t)est * sizeof(int32_t));
            if (!sub_ids.data) {
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
            sub_ids.cap = est;
        }
        int32_t *sub_offs = (int32_t *)malloc(((size_t)sub_docs + 1u) * sizeof(int32_t));
        if (!sub_offs) {
            free(sub_ids.data);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        FbVec sub_fb = {0};
        sub_fb.track_chunk = 1;
        int has_empty_doc = 0;
        if (encode_row_range(ctx, cache, g_start, sub_docs, ac, &sub_ids, sub_offs, &sub_fb, &has_empty_doc) != 0) {
            free(sub_ids.data);
            free(sub_offs);
            fbvec_free(&sub_fb);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        TailSubResult *sr = &tb->parts[part];
        sr->ids = sub_ids.data;
        sr->doc_offs = sub_offs;
        sr->num_ids = sub_ids.len;
        sr->num_docs = sub_docs;
        sr->has_empty_doc = has_empty_doc;
        sr->fb = sub_fb;

        if (__atomic_sub_fetch(&tb->remaining, 1, __ATOMIC_ACQ_REL) == 0) {
            if (merge_and_finish_tail_batch(res, tb, &scratch_ids, scratch_offs, &bfd_sc, pack_slab) != 0) {
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
        }
    }

    if (slab.head != NULL) {
        BpeSlabNode *old_head = __atomic_load_n(&res->id_slabs, __ATOMIC_ACQUIRE);
        for (;;) {
            slab.tail->next = old_head;
            if (__atomic_compare_exchange_n(
                    &res->id_slabs, &old_head, slab.head, 1, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE
                )) {
                break;
            }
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

    /* Dispatch heaviest batches first (LPT) and sub-batch the final wave on packed runs to cut tail stragglers. */
    BatchSizeOrder *ordered = (BatchSizeOrder *)malloc((size_t)res->num_batches * sizeof(BatchSizeOrder));
    int32_t *whole_order = (int32_t *)malloc((size_t)res->num_batches * sizeof(int32_t));
    if (!ordered || !whole_order) {
        free(ordered); free(whole_order);
        bpe_batches_result_free(res);
        return NULL;
    }
    for (int32_t b = 0; b < res->num_batches; b++) {
        int64_t g_start = (int64_t)b * (int64_t)batch_size;
        int32_t nd = (int32_t)((g_start + batch_size <= total_rows) ? batch_size : (total_rows - g_start));
        int32_t ac = find_arrow_chunk(chunks, num_chunks, g_start);
        ordered[b].bytes = compute_span_bytes(chunks, num_chunks, g_start, nd, ac);
        ordered[b].idx = b;
    }
    if (workers > 1 && res->num_batches > 1) {
        qsort(ordered, (size_t)res->num_batches, sizeof(BatchSizeOrder), cmp_batch_order_desc);
    }

    int32_t tail_cap = (workers + 1) / 2;
    if (tail_cap < 2) tail_cap = 2;
    int32_t tail_want = (pack_mode != 0 && workers > 1 && res->num_batches > workers)
        ? ((res->num_batches < tail_cap) ? res->num_batches : tail_cap)
        : 0;
    TailBatchState *tail_batches = tail_want > 0
        ? (TailBatchState *)calloc((size_t)tail_want, sizeof(TailBatchState))
        : NULL;
    if (tail_want > 0 && !tail_batches) {
        free(ordered); free(whole_order);
        bpe_batches_result_free(res);
        return NULL;
    }

    int32_t num_whole = 0;
    int32_t num_tail = 0;
    int32_t split_from = res->num_batches - tail_want;
    for (int32_t i = 0; i < res->num_batches; i++) {
        int32_t b = ordered[i].idx;
        int64_t g_start = (int64_t)b * (int64_t)batch_size;
        int32_t nd = (int32_t)((g_start + batch_size <= total_rows) ? batch_size : (total_rows - g_start));
        if (i >= split_from && tail_batches != NULL && nd >= TAIL_SUB_PARTS * 16) {
            tail_batches[num_tail].batch_idx = b;
            tail_batches[num_tail].num_docs = nd;
            tail_batches[num_tail].remaining = TAIL_SUB_PARTS;
            num_tail++;
        } else {
            whole_order[num_whole++] = b;
        }
    }
    free(ordered);

    BatchEncodeCtx ctx = {
        m, chunks, num_chunks, total_rows, batch_size, encode_flags, res,
        whole_order, num_whole, tail_batches, num_tail * TAIL_SUB_PARTS, 0, 0, 0
    };
    if (workers == 1) {
        batch_encode_worker(&ctx);
    } else {
        pthread_t tids[64];
        pthread_attr_t attr;
        int has_attr = bpe_init_worker_attr(&attr);
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], has_attr ? &attr : NULL, batch_encode_worker, &ctx) == 0) spawned++;
        }
        if (has_attr) pthread_attr_destroy(&attr);
        batch_encode_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    for (int32_t t = 0; t < num_tail; t++) {
        for (int k = 0; k < TAIL_SUB_PARTS; k++) free_tail_sub_result(&tail_batches[t].parts[k]);
    }
    free(tail_batches);
    free(whole_order);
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
            int rc = pack_ids_into_slot(
                slot, spliced_ids, spliced_offs, out_docs, res->seq_length, res->pack_mode == 2, &bfd_sc, NULL
            );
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
        pthread_attr_t attr;
        int has_attr = bpe_init_worker_attr(&attr);
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], has_attr ? &attr : NULL, batch_finalize_worker, &ctx) == 0) spawned++;
        }
        if (has_attr) pthread_attr_destroy(&attr);
        batch_finalize_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    if (ctx.err != 0) return ctx.err;

    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) kept += res->batches[b].kept_rows;
    res->kept_rows = kept;
    return 0;
}
