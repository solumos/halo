/*
 * Zero-materialization fused Parquet -> L2 Snappy/dict page -> C99 BPE -> BFD / Arrow IPC streamer.
 * Eliminates the intermediate 450 MB Arrow string array by decoding one Parquet page at a time into
 * a reusable per-worker L2-hot buffer and encoding rows directly into BpeBatchesResult / writev() IPC.
 */
#define _DEFAULT_SOURCE
#include "bpe_types.h"
#include "../sources/parquet_pages.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define STREAM_TAIL_SUB_PARTS 4

static int pread_full(int fd, uint8_t *dst, size_t n, size_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, dst + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

typedef struct {
    PageDesc desc;
    int64_t  row_start;
    int64_t  row_end;
} StreamPage;

typedef struct {
    int32_t dict_idx;
    int32_t codec;
    int32_t num_values;
    int32_t has_crc;
    int32_t crc;
    size_t  file_off;
    size_t  compressed_size;
    size_t  uncompressed_size;
} StreamDictJob;

typedef struct {
    int                  fd;
    const StreamDictJob *jobs;
    DictTable           *dicts;
    int32_t              num_dicts;
    int32_t              next_dict;
    int32_t              err;
} StreamDictCtx;

typedef struct {
    const uint8_t *ptr;
    uint32_t       len;
    uint8_t        is_null;
} StreamRowRef;

typedef struct {
    int32_t       cached_page_idx;
    uint8_t      *raw_buf;
    size_t        raw_buf_cap;
    uint8_t      *page_buf;
    size_t        page_buf_cap;
    uint8_t      *page_val;
    int32_t       page_nulls;
    uint32_t     *dict_idx_buf;
    int32_t       dict_idx_cap;
    StreamRowRef *rows;
    int32_t       rows_cap;
    int32_t       num_rows;
} WorkerPageCache;

typedef struct {
    uint8_t *data;
    int64_t  len;
    int64_t  cap;
} FbByteBuf;

typedef struct {
    int32_t page_begin;
    int32_t page_end;
    int64_t num_rows;
    int64_t est_bytes;
} UnpackedJob;

typedef struct {
    int64_t bytes;
    int32_t idx;
} JobOrder;

static int cmp_job_order_desc(const void *a, const void *b) {
    int64_t ba = ((const JobOrder *)a)->bytes;
    int64_t bb = ((const JobOrder *)b)->bytes;
    if (ba > bb) return -1;
    if (ba < bb) return 1;
    return (((const JobOrder *)a)->idx < ((const JobOrder *)b)->idx) ? -1 : 1;
}

static int init_stream_worker_attr(pthread_attr_t *attr) {
    if (pthread_attr_init(attr) != 0) return 0;
    size_t stack_sz = 512u * 1024u;
#ifdef PTHREAD_STACK_MIN
    if (stack_sz < (size_t)PTHREAD_STACK_MIN) stack_sz = (size_t)PTHREAD_STACK_MIN;
#endif
    (void)pthread_attr_setstacksize(attr, stack_sz);
    return 1;
}

static int32_t decode_one_stream_dict(int fd, const StreamDictJob *dj, DictTable *dt) {
    dt->num_values = dj->num_values;
    dt->buf = (uint8_t *)malloc(dj->uncompressed_size ? dj->uncompressed_size : 1u);
    dt->str_offs = (uint32_t *)malloc((size_t)(dj->num_values ? dj->num_values : 1) * sizeof(uint32_t));
    dt->str_lens = (uint32_t *)malloc((size_t)(dj->num_values ? dj->num_values : 1) * sizeof(uint32_t));
    if (!dt->buf || !dt->str_offs || !dt->str_lens) return PQ_ERR_OOM;

    if (dj->codec == PQ_CODEC_SNAPPY) {
        uint8_t *raw = (uint8_t *)malloc(dj->compressed_size ? dj->compressed_size : 1u);
        if (!raw) return PQ_ERR_OOM;
        if (dj->compressed_size > 0 && pread_full(fd, raw, dj->compressed_size, dj->file_off) != 0) {
            free(raw);
            return PQ_ERR_CORRUPT;
        }
        if (dj->has_crc) {
            uint32_t actual = pq_crc32_ieee(raw, dj->compressed_size);
            if ((int32_t)actual != dj->crc) {
                free(raw);
                return PQ_ERR_CORRUPT;
            }
        }
        int drc = pq_snappy_decompress(raw, dj->compressed_size, dt->buf, dj->uncompressed_size);
        free(raw);
        if (drc != 0) return PQ_ERR_CORRUPT;
    } else {
        if (dj->compressed_size != dj->uncompressed_size) return PQ_ERR_CORRUPT;
        if (dj->uncompressed_size > 0 && pread_full(fd, dt->buf, dj->uncompressed_size, dj->file_off) != 0) {
            return PQ_ERR_CORRUPT;
        }
        if (dj->has_crc) {
            uint32_t actual = pq_crc32_ieee(dt->buf, dj->uncompressed_size);
            if ((int32_t)actual != dj->crc) return PQ_ERR_CORRUPT;
        }
    }

    size_t p = 0;
    size_t ulen = dj->uncompressed_size;
    for (int32_t di = 0; di < dj->num_values; di++) {
        if (ulen - p < 4u) return PQ_ERR_CORRUPT;
        uint32_t slen = pq_read_le32(dt->buf + p);
        p += 4u;
        if (slen > ulen - p) return PQ_ERR_CORRUPT;
        dt->str_offs[di] = (uint32_t)p;
        dt->str_lens[di] = slen;
        p += slen;
    }
    return PQ_OK;
}

static void *stream_dict_worker(void *arg) {
    StreamDictCtx *ctx = (StreamDictCtx *)arg;
    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != PQ_OK) break;
        int32_t idx = __atomic_fetch_add(&ctx->next_dict, 1, __ATOMIC_ACQ_REL);
        if (idx >= ctx->num_dicts) break;
        int32_t rc = decode_one_stream_dict(ctx->fd, &ctx->jobs[idx], &ctx->dicts[ctx->jobs[idx].dict_idx]);
        if (rc != PQ_OK) {
            int32_t expected = PQ_OK;
            __atomic_compare_exchange_n(&ctx->err, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            break;
        }
    }
    return NULL;
}

static void worker_page_cache_free(WorkerPageCache *wp) {
    free(wp->raw_buf);
    free(wp->page_buf);
    free(wp->page_val);
    free(wp->dict_idx_buf);
    free(wp->rows);
    memset(wp, 0, sizeof(*wp));
    wp->cached_page_idx = -1;
}

static int load_stream_page(
    int fd,
    const StreamPage *pages,
    const DictTable *dicts,
    int32_t page_idx,
    WorkerPageCache *wp
) {
    if (wp->cached_page_idx == page_idx) return 0;

    free(wp->page_val);
    wp->page_val = NULL;
    wp->page_nulls = 0;
    wp->cached_page_idx = -1;

    const PageDesc *pt = &pages[page_idx].desc;
    size_t raw_need = pt->compressed_size > 0 ? pt->compressed_size : 1u;
    if (raw_need > wp->raw_buf_cap) {
        size_t ncap = raw_need + 64u;
        uint8_t *nb = (uint8_t *)realloc(wp->raw_buf, ncap);
        if (!nb) return -1;
        wp->raw_buf = nb;
        wp->raw_buf_cap = ncap;
    }
    if (pt->compressed_size > 0 && pread_full(fd, wp->raw_buf, pt->compressed_size, pt->file_off) != 0) {
        return BPE_PQ_ERR_PARQUET;
    }
    const uint8_t *raw = wp->raw_buf;
    if (pt->has_crc) {
        uint32_t actual = pq_crc32_ieee(raw, pt->compressed_size);
        if ((int32_t)actual != pt->crc) return BPE_PQ_ERR_PARQUET;
    }

    if (pt->uncompressed_size > wp->page_buf_cap) {
        size_t ncap = pt->uncompressed_size + 64u;
        uint8_t *nb = (uint8_t *)realloc(wp->page_buf, ncap);
        if (!nb) return -1;
        wp->page_buf = nb;
        wp->page_buf_cap = ncap;
    }

    const uint8_t *vsrc = NULL;
    size_t vlen = 0;
    if (pt->page_type == PQ_PAGE_DATA) {
        const uint8_t *payload = raw;
        if (pt->codec == PQ_CODEC_SNAPPY) {
            if (pq_snappy_decompress(raw, pt->compressed_size, wp->page_buf, pt->uncompressed_size) != 0) {
                return BPE_PQ_ERR_PARQUET;
            }
            payload = wp->page_buf;
        } else if (pt->compressed_size != pt->uncompressed_size) {
            return BPE_PQ_ERR_PARQUET;
        }
        size_t off = 0;
        if (pt->max_def_level == 1) {
            if (pt->def_encoding != PQ_ENC_RLE) return BPE_PQ_ERR_PARQUET;
            if (pt->uncompressed_size < 4u) return BPE_PQ_ERR_PARQUET;
            uint32_t rle_len = pq_read_le32(payload);
            off = 4u;
            if ((size_t)rle_len > pt->uncompressed_size - off) return BPE_PQ_ERR_PARQUET;
            int rc = pq_decode_def_levels_bit1(payload + off, rle_len, pt->num_values, &wp->page_val, &wp->page_nulls);
            if (rc != PQ_OK) return (rc == PQ_ERR_OOM) ? -1 : BPE_PQ_ERR_PARQUET;
            off += rle_len;
        }
        vsrc = payload + off;
        vlen = pt->uncompressed_size - off;
    } else {
        if (pt->rep_len_v2 != 0) return BPE_PQ_ERR_PARQUET;
        size_t levels_len = (size_t)pt->def_len_v2;
        if (levels_len > pt->compressed_size || levels_len > pt->uncompressed_size) return BPE_PQ_ERR_PARQUET;
        if (pt->max_def_level == 1 && levels_len > 0) {
            int rc = pq_decode_def_levels_bit1(raw, levels_len, pt->num_values, &wp->page_val, &wp->page_nulls);
            if (rc != PQ_OK) return (rc == PQ_ERR_OOM) ? -1 : BPE_PQ_ERR_PARQUET;
        }
        if (pt->max_def_level == 1 && wp->page_nulls != pt->num_nulls_v2) return BPE_PQ_ERR_PARQUET;
        const uint8_t *comp_vals = raw + levels_len;
        size_t comp_vlen = pt->compressed_size - levels_len;
        size_t uncomp_vlen = pt->uncompressed_size - levels_len;
        if (uncomp_vlen == 0) {
            vsrc = comp_vals;
            vlen = 0;
        } else if (pt->codec == PQ_CODEC_SNAPPY && pt->is_compressed) {
            if (pq_snappy_decompress(comp_vals, comp_vlen, wp->page_buf, uncomp_vlen) != 0) {
                return BPE_PQ_ERR_PARQUET;
            }
            vsrc = wp->page_buf;
            vlen = uncomp_vlen;
        } else {
            if (comp_vlen != uncomp_vlen) return BPE_PQ_ERR_PARQUET;
            vsrc = comp_vals;
            vlen = uncomp_vlen;
        }
    }

    int32_t nv = pt->num_values;
    if (nv > wp->rows_cap) {
        StreamRowRef *nr = (StreamRowRef *)realloc(wp->rows, (size_t)(nv ? nv : 1) * sizeof(StreamRowRef));
        if (!nr) return -1;
        wp->rows = nr;
        wp->rows_cap = nv;
    }

    if (pt->encoding == PQ_ENC_PLAIN) {
        size_t pos = 0;
        if (wp->page_val == NULL) {
            for (int32_t i = 0; i < nv; i++) {
                if (vlen - pos < 4u) return BPE_PQ_ERR_PARQUET;
                uint32_t slen = pq_read_le32(vsrc + pos);
                pos += 4u;
                if (slen > vlen - pos) return BPE_PQ_ERR_PARQUET;
                wp->rows[i].ptr = vsrc + pos;
                wp->rows[i].len = slen;
                wp->rows[i].is_null = 0;
                pos += slen;
            }
        } else {
            for (int32_t i = 0; i < nv; i++) {
                if (((wp->page_val[i >> 3] >> (i & 7)) & 1u) == 0u) {
                    wp->rows[i].ptr = NULL;
                    wp->rows[i].len = 0;
                    wp->rows[i].is_null = 1;
                    continue;
                }
                if (vlen - pos < 4u) return BPE_PQ_ERR_PARQUET;
                uint32_t slen = pq_read_le32(vsrc + pos);
                pos += 4u;
                if (slen > vlen - pos) return BPE_PQ_ERR_PARQUET;
                wp->rows[i].ptr = vsrc + pos;
                wp->rows[i].len = slen;
                wp->rows[i].is_null = 0;
                pos += slen;
            }
        }
    } else if (pt->encoding == PQ_ENC_RLE_DICTIONARY || pt->encoding == PQ_ENC_PLAIN_DICTIONARY) {
        if (pt->dict_idx < 0) return BPE_PQ_ERR_PARQUET;
        const DictTable *dt = &dicts[pt->dict_idx];
        int32_t num_present = nv - wp->page_nulls;
        if (num_present > wp->dict_idx_cap) {
            uint32_t *nb = (uint32_t *)realloc(wp->dict_idx_buf, (size_t)num_present * sizeof(uint32_t));
            if (!nb) return -1;
            wp->dict_idx_buf = nb;
            wp->dict_idx_cap = num_present;
        }
        int rc = pq_decode_rle_indices(vsrc, vlen, num_present, dt->num_values, wp->dict_idx_buf);
        if (rc != PQ_OK) return (rc == PQ_ERR_OOM) ? -1 : BPE_PQ_ERR_PARQUET;
        int32_t pidx = 0;
        for (int32_t i = 0; i < nv; i++) {
            if (wp->page_val != NULL && ((wp->page_val[i >> 3] >> (i & 7)) & 1u) == 0u) {
                wp->rows[i].ptr = NULL;
                wp->rows[i].len = 0;
                wp->rows[i].is_null = 1;
                continue;
            }
            uint32_t di = wp->dict_idx_buf[pidx++];
            wp->rows[i].ptr = dt->buf + dt->str_offs[di];
            wp->rows[i].len = dt->str_lens[di];
            wp->rows[i].is_null = 0;
        }
    } else {
        return BPE_PQ_ERR_PARQUET;
    }

    wp->num_rows = nv;
    wp->cached_page_idx = page_idx;
    return 0;
}

static int copy_new_fallbacks(FbVec *fb, int32_t prev_len, const uint8_t *row_ptr, FbByteBuf *buf) {
    for (int32_t k = prev_len; k < fb->len; k++) {
        int64_t b0 = fb->byte_start[k];
        int64_t b1 = fb->byte_end[k];
        int64_t slen = (b1 > b0) ? (b1 - b0) : 0;
        if (buf->len + slen > buf->cap) {
            int64_t ncap = buf->cap ? buf->cap * 2 : 4096;
            while (ncap < buf->len + slen) ncap *= 2;
            uint8_t *nd = (uint8_t *)realloc(buf->data, (size_t)ncap);
            if (!nd) return -1;
            buf->data = nd;
            buf->cap = ncap;
        }
        int64_t dst_off = buf->len;
        if (slen > 0) memcpy(buf->data + dst_off, row_ptr + b0, (size_t)slen);
        buf->len += slen;
        fb->byte_start[k] = dst_off;
        fb->byte_end[k] = dst_off + slen;
    }
    return 0;
}

static int32_t find_first_page_for_row(const StreamPage *pages, int32_t num_pages, int64_t row) {
    int32_t lo = 0, hi = num_pages - 1;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (pages[mid].row_end <= row) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

typedef struct {
    int32_t  *ids;
    int32_t  *doc_offs;
    int64_t   num_ids;
    int32_t   num_docs;
    int       has_empty_doc;
    FbVec     fb;
    FbByteBuf fb_buf;
} StreamTailSubResult;

typedef struct {
    int32_t             batch_idx;
    int32_t             num_docs;
    int32_t             remaining;
    StreamTailSubResult parts[STREAM_TAIL_SUB_PARTS];
} StreamTailBatchState;

typedef struct {
    const BpeModel       *model;
    int                   fd;
    const StreamPage     *pages;
    int32_t               num_pages;
    const DictTable      *dicts;
    int64_t               total_rows;
    int32_t               batch_size;
    int32_t               encode_flags;
    BpeBatchesResult     *res;
    void                 *ipc;

    /* Unpacked page-range jobs (pack_mode == 0). */
    const UnpackedJob    *jobs;
    const int32_t        *job_order;
    int32_t               num_jobs;
    int32_t               next_job;

    /* Split tail batches for packed IPC mode (eliminates straggler core idle tail). */
    StreamTailBatchState *tail_batches;
    int32_t               num_tail_batches;
    int32_t               total_subs;
    int32_t               next_sub;

    /* Per-batch fallback UTF-8 byte buffers (non-NULL only when a batch hits fallbacks). */
    FbByteBuf            *batch_fb_bufs;

    uint8_t              *slot_pool;
    size_t                slot_stride;
    int32_t               slot_pool_workers;
    int32_t               next_worker_id;
    int32_t               err;
} StreamEncodeCtx;

static void free_stream_tail_sub_result(StreamTailSubResult *sr) {
    free(sr->ids);
    free(sr->doc_offs);
    fbvec_free(&sr->fb);
    free(sr->fb_buf.data);
    memset(sr, 0, sizeof(*sr));
}

static int encode_stream_row_range(
    StreamEncodeCtx *ctx,
    BpeWorkerCache *cache,
    WorkerPageCache *wp,
    int64_t row_lo,
    int64_t row_hi,
    IdVec *ids_p,
    int32_t *doc_offs,
    FbVec *fb,
    FbByteBuf *fb_buf,
    int *has_empty_doc,
    int32_t *out_docs
) {
    BpeBatchesResult *res = ctx->res;
    ids_p->len = 0;
    doc_offs[0] = 0;
    int32_t doc_idx = 0;

    if (row_hi <= row_lo) {
        *out_docs = 0;
        return 0;
    }

    int32_t p = find_first_page_for_row(ctx->pages, ctx->num_pages, row_lo);
    while (p < ctx->num_pages && ctx->pages[p].row_start < row_hi) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) {
            *out_docs = doc_idx;
            return 0;
        }
        int rc = load_stream_page(ctx->fd, ctx->pages, ctx->dicts, p, wp);
        if (rc != 0) return rc;
        int64_t p_start = ctx->pages[p].row_start;
        int32_t local_lo = (row_lo > p_start) ? (int32_t)(row_lo - p_start) : 0;
        int32_t local_hi = (row_hi < ctx->pages[p].row_end) ? (int32_t)(row_hi - p_start) : wp->num_rows;
        for (int32_t r = local_lo; r < local_hi; r++) {
            const StreamRowRef *rr = &wp->rows[r];
            if (rr->is_null || rr->len == 0) return BPE_PQ_ERR_HAS_EMPTY;
            int32_t prev_fb = fb->len;
            if (bpe_encode_one_doc_flags(
                    ctx->model, cache, rr->ptr, 0, (int64_t)rr->len, doc_idx, 0,
                    res->eos_id, res->cap, ctx->encode_flags,
                    ids_p, fb, doc_offs, has_empty_doc
                ) != 0) {
                return -1;
            }
            if (__builtin_expect(fb->len > prev_fb, 0)) {
                if (copy_new_fallbacks(fb, prev_fb, rr->ptr, fb_buf) != 0) return -1;
            }
            doc_idx++;
        }
        p++;
    }
    *out_docs = doc_idx;
    return 0;
}

static int encode_stream_packed_batch(
    StreamEncodeCtx *ctx,
    BpeWorkerCache *cache,
    WorkerPageCache *wp,
    int32_t b,
    IdVec *scratch_ids,
    int32_t *scratch_offs,
    BfdScratch *bfd_sc,
    BpeWorkerSlab *pack_slab
) {
    BpeBatchesResult *res = ctx->res;
    int64_t row_lo = (int64_t)b * (int64_t)ctx->batch_size;
    int64_t row_hi = row_lo + (int64_t)ctx->batch_size;
    if (row_hi > ctx->total_rows) row_hi = ctx->total_rows;
    if (row_hi <= row_lo) return 0;

    FbVec fb = {0};
    fb.track_chunk = 1;
    FbByteBuf fb_buf = {0};
    int has_empty_doc = 0;
    int32_t doc_idx = 0;

    int rc = encode_stream_row_range(
        ctx, cache, wp, row_lo, row_hi, scratch_ids, scratch_offs, &fb, &fb_buf, &has_empty_doc, &doc_idx
    );
    if (rc != 0 || __atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) {
        fbvec_free(&fb);
        free(fb_buf.data);
        return rc;
    }

    int had_fb = (fb.len > 0);
    if (bpe_finish_encoded_batch(
            res, &res->batches[b], scratch_ids, scratch_offs, doc_idx, &fb, has_empty_doc, bfd_sc, pack_slab
        ) != 0) {
        free(fb_buf.data);
        return -1;
    }
    if (had_fb) {
        ctx->batch_fb_bufs[b] = fb_buf;
    } else {
        free(fb_buf.data);
        if (ctx->ipc != NULL) {
            if (bpe_try_drain_ipc_shard(ctx->ipc, res, b, pack_slab) != 0) return -3;
        }
    }
    return 0;
}

static int merge_and_finish_stream_tail_batch(
    StreamEncodeCtx *ctx,
    StreamTailBatchState *tb,
    IdVec *scratch_ids,
    int32_t *scratch_offs,
    BfdScratch *bfd_sc,
    BpeWorkerSlab *pack_slab
) {
    BpeBatchesResult *res = ctx->res;
    int64_t total_ids = 0;
    int32_t total_fb = 0;
    int64_t total_fb_bytes = 0;
    int has_empty = 0;
    for (int k = 0; k < STREAM_TAIL_SUB_PARTS; k++) {
        total_ids += tb->parts[k].num_ids;
        total_fb += tb->parts[k].fb.len;
        total_fb_bytes += tb->parts[k].fb_buf.len;
        has_empty |= tb->parts[k].has_empty_doc;
    }
    if (total_ids > INT32_MAX - 16) return -1;

    scratch_ids->len = 0;
    if (total_ids > scratch_ids->cap && idvec_reserve(scratch_ids, total_ids) != 0) return -1;

    FbVec merged_fb = {0};
    merged_fb.track_chunk = 1;
    FbByteBuf merged_fb_buf = {0};
    if (total_fb > 0) {
        merged_fb.doc_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        merged_fb.insert_pos = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        merged_fb.byte_start = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        merged_fb.byte_end = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        merged_fb.chunk_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        merged_fb_buf.data = (uint8_t *)malloc((size_t)(total_fb_bytes > 0 ? total_fb_bytes : 1));
        if (!merged_fb.doc_idx || !merged_fb.insert_pos || !merged_fb.byte_start ||
            !merged_fb.byte_end || !merged_fb.chunk_idx || !merged_fb_buf.data) {
            fbvec_free(&merged_fb);
            free(merged_fb_buf.data);
            return -1;
        }
        merged_fb.cap = total_fb;
        merged_fb_buf.cap = total_fb_bytes > 0 ? total_fb_bytes : 1;
    }

    int32_t id_base = 0;
    int32_t doc_base = 0;
    int32_t fb_base = 0;
    scratch_offs[0] = 0;
    for (int k = 0; k < STREAM_TAIL_SUB_PARTS; k++) {
        StreamTailSubResult *sr = &tb->parts[k];
        if (sr->num_ids > 0) {
            memcpy(scratch_ids->data + id_base, sr->ids, (size_t)sr->num_ids * sizeof(int32_t));
        }
        for (int32_t d = 1; d <= sr->num_docs; d++) {
            scratch_offs[doc_base + d] = id_base + sr->doc_offs[d];
        }
        int64_t fb_byte_base = merged_fb_buf.len;
        if (sr->fb_buf.len > 0) {
            memcpy(merged_fb_buf.data + fb_byte_base, sr->fb_buf.data, (size_t)sr->fb_buf.len);
            merged_fb_buf.len += sr->fb_buf.len;
        }
        for (int32_t f = 0; f < sr->fb.len; f++) {
            merged_fb.doc_idx[fb_base + f] = doc_base + sr->fb.doc_idx[f];
            merged_fb.insert_pos[fb_base + f] = sr->fb.insert_pos[f];
            merged_fb.byte_start[fb_base + f] = fb_byte_base + sr->fb.byte_start[f];
            merged_fb.byte_end[fb_base + f] = fb_byte_base + sr->fb.byte_end[f];
            merged_fb.chunk_idx[fb_base + f] = sr->fb.chunk_idx[f];
        }
        fb_base += sr->fb.len;
        id_base += (int32_t)sr->num_ids;
        doc_base += sr->num_docs;
        free_stream_tail_sub_result(sr);
    }
    scratch_ids->len = total_ids;
    merged_fb.len = fb_base;
    int had_fb = (fb_base > 0);
    if (bpe_finish_encoded_batch(
            res, &res->batches[tb->batch_idx], scratch_ids, scratch_offs, tb->num_docs,
            &merged_fb, has_empty, bfd_sc, pack_slab
        ) != 0) {
        free(merged_fb_buf.data);
        return -1;
    }
    if (had_fb) {
        ctx->batch_fb_bufs[tb->batch_idx] = merged_fb_buf;
    } else {
        free(merged_fb_buf.data);
        if (ctx->ipc != NULL) {
            if (bpe_try_drain_ipc_shard(ctx->ipc, res, tb->batch_idx, pack_slab) != 0) return -3;
        }
    }
    return 0;
}

static int encode_stream_unpacked_job(
    StreamEncodeCtx *ctx,
    BpeWorkerCache *cache,
    WorkerPageCache *wp,
    int32_t j,
    BpeWorkerSlab *slab
) {
    BpeBatchesResult *res = ctx->res;
    const UnpackedJob *job = &ctx->jobs[j];
    int32_t max_docs = (int32_t)job->num_rows;
    int32_t *doc_offs = (int32_t *)malloc(((size_t)max_docs + 1u) * sizeof(int32_t));
    if (!doc_offs) return -1;
    doc_offs[0] = 0;

    int64_t est = job->est_bytes / 3 + (int64_t)max_docs * 2 + 256;
    if (res->cap >= 0) {
        int64_t cap_bound = (int64_t)max_docs * ((int64_t)res->cap + 1) + 64;
        if (est > cap_bound) est = cap_bound;
    }
    IdVec local_ids = {0};
    if (slab != NULL && est > 0 && est <= BPE_SLAB_INTS) {
        if (slab->cap - slab->used < est) {
            BpeSlabNode *node = (BpeSlabNode *)malloc(sizeof(BpeSlabNode));
            int32_t *mem = node ? (int32_t *)bpe_alloc_batch_ids((size_t)BPE_SLAB_INTS * sizeof(int32_t)) : NULL;
            if (node && mem) {
                node->data = mem;
                node->next = slab->head;
                slab->head = node;
                if (!slab->tail) slab->tail = node;
                slab->buf = mem;
                slab->cap = BPE_SLAB_INTS;
                slab->used = 0;
            } else {
                free(mem);
                free(node);
            }
        }
        if (slab->buf != NULL && slab->cap - slab->used >= est) {
            local_ids.data = slab->buf + slab->used;
            local_ids.cap = slab->cap - slab->used;
            local_ids.is_slab = 1;
        }
    }
    if (local_ids.data == NULL) {
        local_ids.data = (int32_t *)bpe_alloc_batch_ids((size_t)(est > 0 ? est : 64) * sizeof(int32_t));
        if (!local_ids.data) {
            free(doc_offs);
            return -1;
        }
        local_ids.cap = est > 0 ? est : 64;
    }

    FbVec fb = {0};
    fb.track_chunk = 1;
    FbByteBuf fb_buf = {0};
    int has_empty_doc = 0;
    int32_t doc_idx = 0;

    for (int32_t p = job->page_begin; p < job->page_end; p++) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) {
            fbvec_free(&fb);
            free(fb_buf.data);
            if (!local_ids.is_slab) free(local_ids.data);
            free(doc_offs);
            return 0;
        }
        int rc = load_stream_page(ctx->fd, ctx->pages, ctx->dicts, p, wp);
        if (rc != 0) {
            fbvec_free(&fb);
            free(fb_buf.data);
            if (!local_ids.is_slab) free(local_ids.data);
            free(doc_offs);
            return rc;
        }
        for (int32_t r = 0; r < wp->num_rows; r++) {
            const StreamRowRef *rr = &wp->rows[r];
            if (rr->is_null || rr->len == 0) continue;
            int32_t prev_fb = fb.len;
            if (bpe_encode_one_doc_flags(
                    ctx->model, cache, rr->ptr, 0, (int64_t)rr->len, doc_idx, 0,
                    res->eos_id, res->cap, ctx->encode_flags,
                    &local_ids, &fb, doc_offs, &has_empty_doc
                ) != 0) {
                fbvec_free(&fb);
                free(fb_buf.data);
                if (!local_ids.is_slab) free(local_ids.data);
                free(doc_offs);
                return -1;
            }
            if (__builtin_expect(fb.len > prev_fb, 0)) {
                if (copy_new_fallbacks(&fb, prev_fb, rr->ptr, &fb_buf) != 0) {
                    fbvec_free(&fb);
                    free(fb_buf.data);
                    if (!local_ids.is_slab) free(local_ids.data);
                    free(doc_offs);
                    return -1;
                }
            }
            doc_idx++;
        }
    }

    int had_fb = (fb.len > 0);
    if (bpe_finish_encoded_batch(
            res, &res->batches[j], &local_ids, doc_offs, doc_idx, &fb, has_empty_doc, NULL, NULL
        ) != 0) {
        free(fb_buf.data);
        if (!local_ids.is_slab) free(local_ids.data);
        free(doc_offs);
        return -1;
    }
    if (had_fb) {
        ctx->batch_fb_bufs[j] = fb_buf;
    } else {
        free(fb_buf.data);
        if (local_ids.is_slab) slab->used += local_ids.len;
    }
    return 0;
}

static void *stream_encode_worker(void *arg) {
    StreamEncodeCtx *ctx = (StreamEncodeCtx *)arg;
    BpeBatchesResult *res = ctx->res;
    int32_t wid = __atomic_fetch_add(&ctx->next_worker_id, 1, __ATOMIC_RELAXED);
    uint8_t *ext_slot = (ctx->slot_pool != NULL && wid < ctx->slot_pool_workers)
        ? (ctx->slot_pool + (size_t)wid * ctx->slot_stride)
        : NULL;
    BpeWorkerCache *cache = bpe_cache_create_with_slot_mem(ext_slot);
    if (!cache) {
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    WorkerPageCache wp;
    memset(&wp, 0, sizeof(wp));
    wp.cached_page_idx = -1;

    BpeWorkerSlab slab = {0};
    if (ctx->ipc != NULL) slab.chunk_ints = BPE_IPC_SLAB_INTS;

    if (res->pack_mode != 0) {
        IdVec scratch_ids = {0};
        BfdScratch bfd_sc = {0};
        int32_t *scratch_offs = (int32_t *)malloc(((size_t)ctx->batch_size + 1u) * sizeof(int32_t));
        if (!scratch_offs) {
            bpe_cache_free(cache);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            return NULL;
        }
        BpeWorkerSlab *pack_slab = &slab;
        if (ctx->ipc != NULL) {
            int32_t nf = bpe_ipc_num_files(ctx->ipc);
            int32_t home_si = (wid < nf) ? wid : (wid % nf);
            for (int32_t step = 0; step < nf; step++) {
                if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
                int32_t f = bpe_ipc_shard_for_rank(ctx->ipc, (home_si + step) % nf);
                for (;;) {
                    if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
                    int32_t b = bpe_ipc_claim_from_shard(ctx->ipc, f);
                    if (b < 0) break;
                    int rc = encode_stream_packed_batch(
                        ctx, cache, &wp, b, &scratch_ids, scratch_offs, &bfd_sc, pack_slab
                    );
                    if (rc != 0) {
                        int32_t expected = 0;
                        __atomic_compare_exchange_n(&ctx->err, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
                        break;
                    }
                }
            }
            for (;;) {
                if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
                int32_t s_idx = __atomic_fetch_add(&ctx->next_sub, 1, __ATOMIC_RELAXED);
                if (s_idx >= ctx->total_subs) break;

                int32_t t = s_idx / STREAM_TAIL_SUB_PARTS;
                int32_t part = s_idx % STREAM_TAIL_SUB_PARTS;
                StreamTailBatchState *tb = &ctx->tail_batches[t];
                int32_t b = tb->batch_idx;
                int64_t b_start = (int64_t)b * (int64_t)ctx->batch_size;
                int32_t d0 = (int32_t)(((int64_t)tb->num_docs * part) / STREAM_TAIL_SUB_PARTS);
                int32_t d1 = (int32_t)(((int64_t)tb->num_docs * (part + 1)) / STREAM_TAIL_SUB_PARTS);
                int32_t sub_docs = d1 - d0;

                int32_t *sub_offs = (int32_t *)malloc(((size_t)sub_docs + 1u) * sizeof(int32_t));
                if (!sub_offs) {
                    int32_t expected = 0;
                    __atomic_compare_exchange_n(&ctx->err, &expected, -1, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
                    break;
                }
                IdVec sub_ids = {0};
                FbVec sub_fb = {0};
                sub_fb.track_chunk = 1;
                FbByteBuf sub_fb_buf = {0};
                int has_empty_doc = 0;
                int32_t got_docs = 0;
                int rc = encode_stream_row_range(
                    ctx, cache, &wp, b_start + d0, b_start + d1, &sub_ids, sub_offs,
                    &sub_fb, &sub_fb_buf, &has_empty_doc, &got_docs
                );
                if (rc != 0 || __atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) {
                    free(sub_ids.data);
                    free(sub_offs);
                    fbvec_free(&sub_fb);
                    free(sub_fb_buf.data);
                    if (rc != 0) {
                        int32_t expected = 0;
                        __atomic_compare_exchange_n(&ctx->err, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
                    }
                    break;
                }
                StreamTailSubResult *sr = &tb->parts[part];
                sr->ids = sub_ids.data;
                sr->doc_offs = sub_offs;
                sr->num_ids = sub_ids.len;
                sr->num_docs = got_docs;
                sr->has_empty_doc = has_empty_doc;
                sr->fb = sub_fb;
                sr->fb_buf = sub_fb_buf;

                if (__atomic_sub_fetch(&tb->remaining, 1, __ATOMIC_ACQ_REL) == 0) {
                    int mrc = merge_and_finish_stream_tail_batch(
                        ctx, tb, &scratch_ids, scratch_offs, &bfd_sc, pack_slab
                    );
                    if (mrc != 0) {
                        int32_t expected = 0;
                        __atomic_compare_exchange_n(&ctx->err, &expected, mrc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
                        break;
                    }
                }
            }
        } else {
            for (;;) {
                if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
                int32_t b = __atomic_fetch_add(&ctx->next_job, 1, __ATOMIC_RELAXED);
                if (b >= res->num_batches) break;
                int rc = encode_stream_packed_batch(
                    ctx, cache, &wp, b, &scratch_ids, scratch_offs, &bfd_sc, pack_slab
                );
                if (rc != 0) {
                    int32_t expected = 0;
                    __atomic_compare_exchange_n(&ctx->err, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
                    break;
                }
            }
        }
        free(scratch_ids.data);
        free(scratch_offs);
        bfd_scratch_free(&bfd_sc);
    } else {
        BpeWorkerSlab *use_slab = (ctx->num_jobs > res->num_threads) ? &slab : NULL;
        for (;;) {
            if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
            int32_t oidx = __atomic_fetch_add(&ctx->next_job, 1, __ATOMIC_RELAXED);
            if (oidx >= ctx->num_jobs) break;
            int32_t j = ctx->job_order[oidx];
            int rc = encode_stream_unpacked_job(ctx, cache, &wp, j, use_slab);
            if (rc != 0) {
                int32_t expected = 0;
                __atomic_compare_exchange_n(&ctx->err, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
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
    worker_page_cache_free(&wp);
    bpe_cache_free(cache);
    return NULL;
}

static int parse_page_header_fd(
    int fd, size_t cend, size_t *pos_io, ParsedPageHeader *out, uint8_t **hdr_buf, size_t *hdr_cap
) {
    size_t pos = *pos_io;
    if (pos >= cend) return -1;
    size_t avail = cend - pos;
    size_t try_len = 512u;
    const size_t max_hdr = 16u << 20;
    for (;;) {
        size_t want = avail < try_len ? avail : try_len;
        if (want > *hdr_cap) {
            uint8_t *nb = (uint8_t *)realloc(*hdr_buf, want);
            if (!nb) return -1;
            *hdr_buf = nb;
            *hdr_cap = want;
        }
        if (pread_full(fd, *hdr_buf, want, pos) != 0) return -1;
        size_t rel = 0;
        if (pq_parse_page_header(*hdr_buf, want, &rel, out) == 0) {
            *pos_io = pos + rel;
            return 0;
        }
        if (want == avail || try_len >= max_hdr) return -1;
        try_len *= 8u;
        if (try_len > max_hdr) try_len = max_hdr;
    }
}

static BpeBatchesResult *bpe_encode_parquet_impl(
    const BpeModel *m,
    const char *path,
    const ParquetChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t batch_size,
    int32_t eos_id,
    int32_t cap,
    int32_t pack_mode,
    int32_t seq_length,
    int32_t encode_flags,
    int32_t num_threads,
    const BpeIpcStreamConfig *ipc_cfg
) {
    BpeBatchesResult *res = (BpeBatchesResult *)calloc(1, sizeof(BpeBatchesResult));
    if (!res) return NULL;
    res->pack_mode = pack_mode;
    res->eos_id = eos_id;
    res->cap = cap;
    res->seq_length = seq_length;
    res->error_code = 0;

    if (!m || !path || !chunks || num_chunks <= 0 || total_rows <= 0) {
        res->error_code = BPE_PQ_ERR_PARQUET;
        return res;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { res->error_code = BPE_PQ_ERR_PARQUET; return res; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        res->error_code = BPE_PQ_ERR_PARQUET;
        return res;
    }
    size_t file_size = (size_t)st.st_size;

    /* Phase 1: Scan Thrift PageHeaders for the single projected text column via pread (zero mmap faults). */
    StreamPage *pages = NULL;
    int32_t num_pages = 0, pages_cap = 0;
    DictTable *dicts = NULL;
    StreamDictJob *dict_jobs = NULL;
    int32_t num_dicts = 0, dicts_cap = 0;
    int64_t total_uncomp_bytes = 0;
    int64_t row_cur = 0;
    int32_t scan_err = 0;
    uint8_t *hdr_buf = NULL;
    size_t hdr_cap = 0;

    for (int32_t ci = 0; ci < num_chunks && scan_err == 0; ci++) {
        const ParquetChunkDesc *c = &chunks[ci];
        if (c->chunk_end < 0 || (size_t)c->chunk_end > file_size || c->data_offset < 0 ||
            c->data_offset > c->chunk_end || c->row_start != row_cur) {
            scan_err = BPE_PQ_ERR_PARQUET;
            break;
        }
        int32_t dict_idx = -1;
        if (c->has_dict && c->dict_offset >= 0 && c->dict_offset < c->chunk_end) {
            size_t pos = (size_t)c->dict_offset;
            ParsedPageHeader dh;
            if (parse_page_header_fd(fd, (size_t)c->chunk_end, &pos, &dh, &hdr_buf, &hdr_cap) != 0 ||
                dh.page_type != PQ_PAGE_DICTIONARY || dh.uncompressed_size < 0 || dh.compressed_size < 0 ||
                dh.num_values < 0 || pos + (size_t)dh.compressed_size > (size_t)c->chunk_end ||
                (dh.encoding != PQ_ENC_PLAIN && dh.encoding != PQ_ENC_PLAIN_DICTIONARY)) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (num_dicts == dicts_cap) {
                int32_t nc = dicts_cap ? dicts_cap * 2 : 16;
                DictTable *nd = (DictTable *)realloc(dicts, (size_t)nc * sizeof(DictTable));
                StreamDictJob *nj = (StreamDictJob *)realloc(dict_jobs, (size_t)nc * sizeof(StreamDictJob));
                if (!nd || !nj) {
                    if (nd) dicts = nd;
                    if (nj) dict_jobs = nj;
                    scan_err = -1;
                    break;
                }
                dicts = nd;
                dict_jobs = nj;
                dicts_cap = nc;
            }
            dict_idx = num_dicts++;
            memset(&dicts[dict_idx], 0, sizeof(DictTable));
            dict_jobs[dict_idx].dict_idx = dict_idx;
            dict_jobs[dict_idx].codec = c->codec;
            dict_jobs[dict_idx].num_values = dh.num_values;
            dict_jobs[dict_idx].has_crc = dh.has_crc;
            dict_jobs[dict_idx].crc = dh.crc;
            dict_jobs[dict_idx].file_off = pos;
            dict_jobs[dict_idx].compressed_size = (size_t)dh.compressed_size;
            dict_jobs[dict_idx].uncompressed_size = (size_t)dh.uncompressed_size;
        }

        size_t pos = (size_t)c->data_offset;
        size_t cend = (size_t)c->chunk_end;
        int64_t chunk_vals = 0;
        while (pos < cend && chunk_vals < c->num_values) {
            ParsedPageHeader ph;
            if (parse_page_header_fd(fd, cend, &pos, &ph, &hdr_buf, &hdr_cap) != 0) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (ph.compressed_size < 0 || ph.uncompressed_size < 0 || pos + (size_t)ph.compressed_size > cend) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (ph.page_type == PQ_PAGE_DICTIONARY || ph.page_type == PQ_PAGE_INDEX) {
                pos += (size_t)ph.compressed_size;
                continue;
            }
            if ((ph.page_type != PQ_PAGE_DATA && ph.page_type != PQ_PAGE_DATA_V2) || ph.num_values < 0) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (ph.encoding != PQ_ENC_PLAIN && ph.encoding != PQ_ENC_RLE_DICTIONARY &&
                ph.encoding != PQ_ENC_PLAIN_DICTIONARY) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (ph.page_type == PQ_PAGE_DATA_V2 && ph.rep_len_v2 != 0) {
                scan_err = BPE_PQ_ERR_PARQUET;
                break;
            }
            if (num_pages == pages_cap) {
                int32_t nc = pages_cap ? pages_cap * 2 : 128;
                StreamPage *np = (StreamPage *)realloc(pages, (size_t)nc * sizeof(StreamPage));
                if (!np) { scan_err = -1; break; }
                pages = np;
                pages_cap = nc;
            }
            StreamPage *sp = &pages[num_pages++];
            memset(sp, 0, sizeof(*sp));
            sp->desc.col_idx = 0;
            sp->desc.dict_idx = dict_idx;
            sp->desc.max_def_level = c->max_def_level;
            sp->desc.codec = c->codec;
            sp->desc.page_type = ph.page_type;
            sp->desc.encoding = ph.encoding;
            sp->desc.def_encoding = ph.def_encoding;
            sp->desc.num_values = ph.num_values;
            sp->desc.num_nulls_v2 = ph.num_nulls_v2;
            sp->desc.def_len_v2 = ph.def_len_v2;
            sp->desc.rep_len_v2 = ph.rep_len_v2;
            sp->desc.is_compressed = ph.is_compressed;
            sp->desc.has_crc = ph.has_crc;
            sp->desc.crc = ph.crc;
            sp->desc.file_off = pos;
            sp->desc.compressed_size = (size_t)ph.compressed_size;
            sp->desc.uncompressed_size = (size_t)ph.uncompressed_size;
            sp->row_start = row_cur;
            sp->row_end = row_cur + (int64_t)ph.num_values;
            row_cur = sp->row_end;
            chunk_vals += (int64_t)ph.num_values;
            total_uncomp_bytes += (int64_t)ph.uncompressed_size;
            pos += (size_t)ph.compressed_size;
        }
        if (scan_err == 0 && chunk_vals != c->num_values) scan_err = BPE_PQ_ERR_PARQUET;
    }

    free(hdr_buf);
    hdr_buf = NULL;
    if (scan_err == 0 && (row_cur != total_rows || num_pages == 0)) scan_err = BPE_PQ_ERR_PARQUET;

    int32_t workers = num_threads > 0 ? num_threads : 1;
    if (workers > 64) workers = 64;

    if (scan_err == 0 && num_dicts > 0) {
        StreamDictCtx dctx = {fd, dict_jobs, dicts, num_dicts, 0, PQ_OK};
        int32_t dw = (workers < num_dicts) ? workers : num_dicts;
        if (dw <= 1) {
            stream_dict_worker(&dctx);
        } else {
            pthread_t dtids[64];
            pthread_attr_t dattr;
            int has_dattr = init_stream_worker_attr(&dattr);
            int32_t dspawn = 0;
            for (int32_t w = 0; w < dw - 1; w++) {
                if (pthread_create(&dtids[dspawn], has_dattr ? &dattr : NULL, stream_dict_worker, &dctx) == 0) dspawn++;
            }
            if (has_dattr) pthread_attr_destroy(&dattr);
            stream_dict_worker(&dctx);
            for (int32_t w = 0; w < dspawn; w++) pthread_join(dtids[w], NULL);
        }
        if (dctx.err != PQ_OK) scan_err = (dctx.err == PQ_ERR_OOM) ? -1 : BPE_PQ_ERR_PARQUET;
    }
    free(dict_jobs);
    dict_jobs = NULL;

    if (scan_err != 0) {
        for (int32_t i = 0; i < num_dicts; i++) {
            free(dicts[i].buf);
            free(dicts[i].str_offs);
            free(dicts[i].str_lens);
        }
        free(dicts);
        free(pages);
        close(fd);
        res->error_code = scan_err;
        return res;
    }

    /* Phase 2: Build batch/job schedule & optional Arrow IPC shard context. */
    UnpackedJob *jobs = NULL;
    int32_t *job_order = NULL;
    int32_t num_slots = 0;
    void *ipc = NULL;

    if (pack_mode != 0) {
        if (batch_size <= 0) batch_size = 1000;
        int64_t nb64 = (total_rows + (int64_t)batch_size - 1) / (int64_t)batch_size;
        if (nb64 > INT32_MAX) {
            scan_err = -1;
            goto cleanup_phase1;
        }
        num_slots = (int32_t)nb64;
        if (ipc_cfg != NULL) {
            int64_t *batch_bytes = (int64_t *)calloc((size_t)num_slots, sizeof(int64_t));
            if (!batch_bytes) { scan_err = -1; goto cleanup_phase1; }
            int32_t p = 0;
            for (int32_t b = 0; b < num_slots; b++) {
                int64_t r0 = (int64_t)b * (int64_t)batch_size;
                int64_t r1 = r0 + (int64_t)batch_size;
                if (r1 > total_rows) r1 = total_rows;
                while (p < num_pages && pages[p].row_end <= r0) p++;
                int64_t acc = 0;
                int32_t q = p;
                while (q < num_pages && pages[q].row_start < r1) {
                    int64_t ov_lo = (pages[q].row_start > r0) ? pages[q].row_start : r0;
                    int64_t ov_hi = (pages[q].row_end < r1) ? pages[q].row_end : r1;
                    int64_t p_rows = pages[q].row_end - pages[q].row_start;
                    if (p_rows > 0 && ov_hi > ov_lo) {
                        acc += ((int64_t)pages[q].desc.uncompressed_size * (ov_hi - ov_lo) + p_rows - 1) / p_rows;
                    }
                    q++;
                }
                batch_bytes[b] = acc > 0 ? acc : 1;
            }
            ipc = bpe_ipc_ctx_create_from_bytes(ipc_cfg, batch_bytes, num_slots);
            free(batch_bytes);
            if (!ipc) { scan_err = -1; goto cleanup_phase1; }
            res->ipc_ctx = ipc;
        }
    } else {
        /* Partition pages into <= workers*4 contiguous page-ranges so every page decompresses strictly once. */
        int32_t target_jobs = workers * 4;
        if (target_jobs < 1) target_jobs = 1;
        if (target_jobs > num_pages) target_jobs = num_pages;
        jobs = (UnpackedJob *)calloc((size_t)target_jobs, sizeof(UnpackedJob));
        JobOrder *order_tmp = (JobOrder *)malloc((size_t)target_jobs * sizeof(JobOrder));
        job_order = (int32_t *)malloc((size_t)target_jobs * sizeof(int32_t));
        if (!jobs || !order_tmp || !job_order) {
            free(order_tmp);
            scan_err = -1;
            goto cleanup_phase1;
        }
        int64_t rem_bytes = total_uncomp_bytes > 0 ? total_uncomp_bytes : num_pages;
        int32_t p_cur = 0;
        for (int32_t j = 0; j < target_jobs && p_cur < num_pages; j++) {
            int32_t rem_jobs = target_jobs - j;
            int32_t p_begin = p_cur;
            int64_t acc_b = 0;
            int64_t acc_r = 0;
            if (rem_jobs == 1) {
                while (p_cur < num_pages) {
                    acc_b += (int64_t)pages[p_cur].desc.uncompressed_size;
                    acc_r += pages[p_cur].row_end - pages[p_cur].row_start;
                    p_cur++;
                }
            } else {
                int64_t target = (rem_bytes + rem_jobs - 1) / rem_jobs;
                while (p_cur < num_pages - (rem_jobs - 1)) {
                    acc_b += (int64_t)pages[p_cur].desc.uncompressed_size;
                    acc_r += pages[p_cur].row_end - pages[p_cur].row_start;
                    p_cur++;
                    if (acc_b >= target) break;
                }
            }
            jobs[num_slots].page_begin = p_begin;
            jobs[num_slots].page_end = p_cur;
            jobs[num_slots].num_rows = acc_r;
            jobs[num_slots].est_bytes = acc_b;
            order_tmp[num_slots].bytes = acc_b;
            order_tmp[num_slots].idx = num_slots;
            rem_bytes = rem_bytes > acc_b ? (rem_bytes - acc_b) : 0;
            num_slots++;
        }
        if (num_slots > 1) {
            qsort(order_tmp, (size_t)num_slots, sizeof(JobOrder), cmp_job_order_desc);
        }
        for (int32_t i = 0; i < num_slots; i++) job_order[i] = order_tmp[i].idx;
        free(order_tmp);
    }

    if (workers > num_slots) workers = num_slots;
    if (workers < 1) workers = 1;
    res->num_batches = num_slots;
    res->num_threads = workers;
    res->batches = (BatchSlot *)calloc((size_t)num_slots, sizeof(BatchSlot));
    FbByteBuf *batch_fb_bufs = (FbByteBuf *)calloc((size_t)num_slots, sizeof(FbByteBuf));
    if (!res->batches || !batch_fb_bufs) {
        free(batch_fb_bufs);
        scan_err = -1;
        goto cleanup_phase1;
    }

    StreamTailBatchState *tail_batches = NULL;
    int32_t num_tail_batches = 0;
    if (pack_mode != 0 && ipc != NULL && workers > 1 && num_slots > workers) {
        int32_t nf = bpe_ipc_num_files(ipc);
        if (nf > 0) {
            tail_batches = (StreamTailBatchState *)calloc((size_t)nf, sizeof(StreamTailBatchState));
            if (!tail_batches) {
                free(batch_fb_bufs);
                scan_err = -1;
                goto cleanup_phase1;
            }
            for (int32_t si = 0; si < nf; si++) {
                int32_t tb_idx = bpe_ipc_reserve_tail_batch(ipc, si);
                if (tb_idx < 0) continue;
                int64_t r0 = (int64_t)tb_idx * (int64_t)batch_size;
                int64_t r1 = r0 + (int64_t)batch_size;
                if (r1 > total_rows) r1 = total_rows;
                tail_batches[num_tail_batches].batch_idx = tb_idx;
                tail_batches[num_tail_batches].num_docs = (int32_t)(r1 - r0);
                tail_batches[num_tail_batches].remaining = STREAM_TAIL_SUB_PARTS;
                num_tail_batches++;
            }
        }
    }

    size_t slot_stride = (FAST_CACHE_SLOTS * sizeof(FastWordSlot) + WORD_CACHE_SLOTS * sizeof(WordCacheSlot) + 63u) & ~(size_t)63u;
    uint8_t *slot_pool = NULL;
    if (workers > 1) {
        void *pool_mem = NULL;
        size_t pool_bytes = (size_t)workers * slot_stride;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (posix_memalign(&pool_mem, 2u << 20, pool_bytes) == 0) {
            (void)madvise(pool_mem, pool_bytes, MADV_HUGEPAGE);
            slot_pool = (uint8_t *)pool_mem;
        }
#else
        if (posix_memalign(&pool_mem, 64u, pool_bytes) == 0) slot_pool = (uint8_t *)pool_mem;
#endif
    }

    StreamEncodeCtx ectx;
    memset(&ectx, 0, sizeof(ectx));
    ectx.model = m;
    ectx.fd = fd;
    ectx.pages = pages;
    ectx.num_pages = num_pages;
    ectx.dicts = dicts;
    ectx.total_rows = total_rows;
    ectx.batch_size = batch_size;
    ectx.encode_flags = encode_flags;
    ectx.res = res;
    ectx.ipc = ipc;
    ectx.jobs = jobs;
    ectx.job_order = job_order;
    ectx.num_jobs = num_slots;
    ectx.tail_batches = tail_batches;
    ectx.num_tail_batches = num_tail_batches;
    ectx.total_subs = num_tail_batches * STREAM_TAIL_SUB_PARTS;
    ectx.batch_fb_bufs = batch_fb_bufs;
    ectx.slot_pool = slot_pool;
    ectx.slot_stride = slot_stride;
    ectx.slot_pool_workers = slot_pool ? workers : 0;

    if (workers == 1) {
        stream_encode_worker(&ectx);
    } else {
        pthread_t tids[64];
        pthread_attr_t attr;
        int has_attr = init_stream_worker_attr(&attr);
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], has_attr ? &attr : NULL, stream_encode_worker, &ectx) == 0) spawned++;
        }
        if (has_attr) pthread_attr_destroy(&attr);
        stream_encode_worker(&ectx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }

    if (tail_batches != NULL) {
        for (int32_t t = 0; t < num_tail_batches; t++) {
            for (int k = 0; k < STREAM_TAIL_SUB_PARTS; k++) {
                free_stream_tail_sub_result(&tail_batches[t].parts[k]);
            }
        }
        free(tail_batches);
    }
    free(slot_pool);
    free(jobs);
    free(job_order);
    for (int32_t i = 0; i < num_dicts; i++) {
        free(dicts[i].buf);
        free(dicts[i].str_offs);
        free(dicts[i].str_lens);
    }
    free(dicts);
    free(pages);
    close(fd);

    if (ectx.err != 0) {
        for (int32_t b = 0; b < num_slots; b++) free(batch_fb_bufs[b].data);
        free(batch_fb_bufs);
        res->error_code = ectx.err;
        return res;
    }

    /* Phase 3: Gather fallback UTF-8 byte spans into a contiguous res->fb_text_buf. */
    int32_t total_fb = 0;
    int64_t total_fb_bytes = 0;
    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) {
        BatchSlot *slot = &res->batches[b];
        if (slot->pending_res != NULL) {
            slot->fb_global_start = total_fb;
            total_fb += slot->pending_res->num_fallbacks;
            total_fb_bytes += batch_fb_bufs[b].len;
        } else {
            kept += slot->kept_rows;
        }
    }
    res->kept_rows = kept;
    res->total_fallbacks = total_fb;

    if (total_fb > 0) {
        res->fb_chunk_idx = (int32_t *)calloc((size_t)total_fb, sizeof(int32_t));
        res->fb_byte_start = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        res->fb_byte_end = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        res->fb_text_buf = (uint8_t *)malloc((size_t)(total_fb_bytes > 0 ? total_fb_bytes : 1));
        res->fb_text_bytes = total_fb_bytes;
        if (!res->fb_chunk_idx || !res->fb_byte_start || !res->fb_byte_end || !res->fb_text_buf) {
            for (int32_t b = 0; b < num_slots; b++) free(batch_fb_bufs[b].data);
            free(batch_fb_bufs);
            res->error_code = -1;
            return res;
        }
        int64_t text_off = 0;
        for (int32_t b = 0; b < res->num_batches; b++) {
            BatchSlot *slot = &res->batches[b];
            if (slot->pending_res == NULL) continue;
            int32_t nf = slot->pending_res->num_fallbacks;
            int32_t base = slot->fb_global_start;
            for (int32_t k = 0; k < nf; k++) {
                res->fb_byte_start[base + k] = text_off + slot->pending_res->fb_byte_start[k];
                res->fb_byte_end[base + k] = text_off + slot->pending_res->fb_byte_end[k];
            }
            if (batch_fb_bufs[b].len > 0) {
                memcpy(res->fb_text_buf + text_off, batch_fb_bufs[b].data, (size_t)batch_fb_bufs[b].len);
                text_off += batch_fb_bufs[b].len;
            }
        }
    }
    for (int32_t b = 0; b < num_slots; b++) free(batch_fb_bufs[b].data);
    free(batch_fb_bufs);
    return res;

cleanup_phase1:
    free(jobs);
    free(job_order);
    for (int32_t i = 0; i < num_dicts; i++) {
        free(dicts[i].buf);
        free(dicts[i].str_offs);
        free(dicts[i].str_lens);
    }
    free(dicts);
    free(pages);
    close(fd);
    res->error_code = scan_err;
    return res;
}

BpeBatchesResult *bpe_encode_parquet_mt(
    const BpeModel *m,
    const char *path,
    const ParquetChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t eos_id,
    int32_t cap,
    int32_t encode_flags,
    int32_t num_threads
) {
    return bpe_encode_parquet_impl(
        m, path, chunks, num_chunks, total_rows, 0, eos_id, cap, 0, 0, encode_flags, num_threads, NULL
    );
}

BpeBatchesResult *bpe_encode_parquet_to_ipc_mt(
    const BpeModel *m,
    const char *path,
    const ParquetChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t batch_size,
    int32_t eos_id,
    int32_t cap,
    int32_t pack_mode,
    int32_t seq_length,
    int32_t encode_flags,
    int32_t num_threads,
    const BpeIpcStreamConfig *ipc_cfg
) {
    if (!ipc_cfg || pack_mode == 0) return NULL;
    return bpe_encode_parquet_impl(
        m, path, chunks, num_chunks, total_rows, batch_size, eos_id, cap,
        pack_mode, seq_length, encode_flags, num_threads, ipc_cfg
    );
}
