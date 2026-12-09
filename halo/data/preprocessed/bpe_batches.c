/*
 * Worker cache/vector lifecycle, long-word heap BPE merger, chunk encoder, fallback splicer,
 * and one-shot pthread batch runner over Arrow string arrays with reusable BfdScratch buffers.
 */
#define _DEFAULT_SOURCE
#include "bpe_types.h"
#include "bpe_unicode_table.h"
#include <limits.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#ifndef _WIN32
#include <errno.h>
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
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

/* ---------------------- IdVec, FbVec & WordCache lifecycle --------------- */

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

static BpeWorkerCache *bpe_cache_create_with_slot_mem(uint8_t *ext_slot_mem) {
    BpeWorkerCache *c = (BpeWorkerCache *)calloc(1, sizeof(BpeWorkerCache));
    if (!c) return NULL;
    size_t fast_bytes = FAST_CACHE_SLOTS * sizeof(FastWordSlot);
    size_t slots_bytes = WORD_CACHE_SLOTS * sizeof(WordCacheSlot);
    uint8_t *slot_mem;
    int owns_slot_mem;
    if (ext_slot_mem != NULL) {
        slot_mem = ext_slot_mem;
        memset(slot_mem, 0, fast_bytes + slots_bytes);
        owns_slot_mem = 0;
    } else {
        slot_mem = (uint8_t *)calloc(1, fast_bytes + slots_bytes);
        owns_slot_mem = 1;
    }
    uint8_t *arena_mem = (uint8_t *)malloc(WORD_CACHE_KEY_CAP + WORD_CACHE_VAL_CAP * sizeof(int32_t));
    if (!slot_mem || !arena_mem) {
        if (owns_slot_mem) free(slot_mem);
        free(arena_mem);
        free(c);
        return NULL;
    }
    c->fast = (FastWordSlot *)slot_mem;
    c->slots = (WordCacheSlot *)(slot_mem + fast_bytes);
    c->key_arena = arena_mem;
    c->val_arena = (int32_t *)(arena_mem + WORD_CACHE_KEY_CAP);
    c->owns_slot_mem = owns_slot_mem;
    return c;
}

BpeWorkerCache *bpe_cache_create(void) {
    return bpe_cache_create_with_slot_mem(NULL);
}

void bpe_cache_free(BpeWorkerCache *c) {
    if (!c) return;
    if (c->owns_slot_mem) free(c->fast);
    free(c->key_arena);
    free(c);
}

#define BPE_SLAB_INTS ((int64_t)(4u << 20))
#define BPE_IPC_SLAB_INTS ((int64_t)((1u << 20) + (256u << 10)))

int32_t *bpe_slab_alloc_ids(BpeWorkerSlab *slab, int64_t count, int *out_from_slab) {
    if (out_from_slab) *out_from_slab = 0;
    int64_t slab_sz = (slab != NULL && slab->chunk_ints > 0) ? slab->chunk_ints : BPE_SLAB_INTS;
    if (slab != NULL && count > 0 && count <= slab_sz) {
        if (slab->cap - slab->used < count) {
            BpeSlabNode *node = (BpeSlabNode *)malloc(sizeof(BpeSlabNode));
            int32_t *mem = node ? (int32_t *)alloc_batch_ids((size_t)slab_sz * sizeof(int32_t)) : NULL;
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
            slab->cap = slab_sz;
            slab->used = 0;
        }
        int32_t *ptr = slab->buf + slab->used;
        slab->used += count;
        if (out_from_slab) *out_from_slab = 1;
        return ptr;
    }
    return (int32_t *)alloc_batch_ids((size_t)(count > 0 ? count : 1) * sizeof(int32_t));
}

void bpe_cache_reset(BpeWorkerCache *c) {
    /* FastWordSlot stores keys and values inline with no arena pointers, so arena resets leave c->fast intact. */
    memset(c->slots, 0, WORD_CACHE_SLOTS * sizeof(WordCacheSlot));
    c->key_used = 0;
    c->val_used = 0;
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

/* ---------------------- Direct Arrow IPC streaming ----------------------- */

#ifndef _WIN32

typedef struct {
    int64_t length;
    int64_t null_count;
} ArrowFieldNode;

typedef struct {
    int64_t offset;
    int64_t length;
} ArrowBufferDesc;

/* 8B encapsulated IPC prefix + 288B FlatBuffer Message(V5, RecordBatch) for 2 null-free list<int32> columns. */
typedef struct {
    uint32_t        continuation;
    int32_t         metadata_size;

    uint32_t        root_uoff;
    uint16_t        msg_vtable[6];
    int32_t         msg_vtable_soff;
    int16_t         msg_version;
    uint8_t         msg_header_type;
    uint8_t         _pad0;
    uint32_t        msg_header_uoff;
    uint32_t        _pad1;
    int64_t         msg_body_length;

    uint32_t        _pad2;
    uint16_t        rb_vtable[5];
    uint16_t        _pad3;

    int32_t         rb_vtable_soff;
    uint32_t        _pad4;
    int64_t         rb_length;
    uint32_t        rb_nodes_uoff;
    uint32_t        rb_buffers_uoff;

    uint32_t        _pad5;
    uint32_t        nodes_count;
    ArrowFieldNode  nodes[4];

    uint32_t        _pad6;
    uint32_t        buffers_count;
    ArrowBufferDesc buffers[8];
} ArrowPackedRbHeader;

typedef char arrow_packed_rb_header_size_ok[(sizeof(ArrowPackedRbHeader) == 296) ? 1 : -1];

typedef struct {
    pthread_mutex_t mu;
    int             mu_init;
    char           *path;
    int             fd;
    int32_t         b_start;
    int32_t         b_end;
    int32_t         claim_end;
    int32_t         next_claim;
    int32_t         next_b;
    int64_t         bytes_written;
    int64_t         rows_written;
} ArrowIpcShard;

typedef struct {
    uint8_t       *schema_bytes;
    int64_t        schema_len;
    int32_t        num_files;
    ArrowIpcShard *shards;
    int32_t       *batch_to_shard;
    int32_t       *shard_rank_to_id;
    int32_t        io_err;
    int32_t        finished;
} ArrowIpcCtx;

static const uint8_t ARROW_ZERO_PAD[64] = {0};
static const uint8_t ARROW_IPC_EOS[8] = {0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u};

static inline int64_t align64_i64(int64_t n) {
    return (n + 63LL) & ~63LL;
}

static inline size_t pad64_len(int64_t n) {
    return (size_t)((-n) & 63LL);
}

static int writev_all(int fd, struct iovec *iov, int iovcnt) {
    int idx = 0;
    while (idx < iovcnt) {
        if (iov[idx].iov_len == 0) {
            idx++;
            continue;
        }
        ssize_t n = writev(fd, iov + idx, iovcnt - idx);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (idx < iovcnt && rem > 0) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return 0;
}

static void fill_packed_rb_header(
    ArrowPackedRbHeader *hdr, int32_t nbins, int64_t nids, int32_t nfrags
) {
    memset(hdr, 0, sizeof(*hdr));
    int64_t off_b = ((int64_t)nbins + 1LL) * 4LL;
    int64_t ids_b = nids * 4LL;
    int64_t sq_off_b = ((int64_t)nbins + 1LL) * 4LL;
    int64_t sq_b = (int64_t)nfrags * 4LL;

    int64_t cur = 0;
    hdr->buffers[0].offset = cur; hdr->buffers[0].length = 0;
    hdr->buffers[1].offset = cur; hdr->buffers[1].length = off_b; cur += align64_i64(off_b);
    hdr->buffers[2].offset = cur; hdr->buffers[2].length = 0;
    hdr->buffers[3].offset = cur; hdr->buffers[3].length = ids_b; cur += align64_i64(ids_b);
    hdr->buffers[4].offset = cur; hdr->buffers[4].length = 0;
    hdr->buffers[5].offset = cur; hdr->buffers[5].length = sq_off_b; cur += align64_i64(sq_off_b);
    hdr->buffers[6].offset = cur; hdr->buffers[6].length = 0;
    hdr->buffers[7].offset = cur; hdr->buffers[7].length = sq_b; cur += align64_i64(sq_b);

    hdr->continuation = 0xFFFFFFFFu;
    hdr->metadata_size = 288;

    hdr->root_uoff = 16u;
    hdr->msg_vtable[0] = 12u;
    hdr->msg_vtable[1] = 24u;
    hdr->msg_vtable[2] = 4u;
    hdr->msg_vtable[3] = 6u;
    hdr->msg_vtable[4] = 8u;
    hdr->msg_vtable[5] = 16u;
    hdr->msg_vtable_soff = 12;
    hdr->msg_version = 4;      /* MetadataVersion.V5 */
    hdr->msg_header_type = 3u; /* MessageHeader.RecordBatch */
    hdr->msg_header_uoff = 32u;
    hdr->msg_body_length = cur;

    hdr->rb_vtable[0] = 10u;
    hdr->rb_vtable[1] = 24u;
    hdr->rb_vtable[2] = 8u;
    hdr->rb_vtable[3] = 16u;
    hdr->rb_vtable[4] = 20u;
    hdr->rb_vtable_soff = 12;
    hdr->rb_length = (int64_t)nbins;
    hdr->rb_nodes_uoff = 12u;
    hdr->rb_buffers_uoff = 80u;

    hdr->nodes_count = 4u;
    hdr->nodes[0].length = (int64_t)nbins;
    hdr->nodes[1].length = nids;
    hdr->nodes[2].length = (int64_t)nbins;
    hdr->nodes[3].length = (int64_t)nfrags;
    hdr->buffers_count = 8u;
}

static void ipc_ctx_free(ArrowIpcCtx *ipc) {
    if (!ipc) return;
    if (ipc->shards) {
        for (int32_t f = 0; f < ipc->num_files; f++) {
            ArrowIpcShard *sh = &ipc->shards[f];
            if (sh->fd >= 0) {
                close(sh->fd);
                sh->fd = -1;
            }
            if (!ipc->finished && sh->path != NULL) {
                (void)unlink(sh->path);
            }
            if (sh->mu_init) {
                pthread_mutex_destroy(&sh->mu);
                sh->mu_init = 0;
            }
            free(sh->path);
        }
        free(ipc->shards);
    }
    free(ipc->batch_to_shard);
    free(ipc->shard_rank_to_id);
    free(ipc->schema_bytes);
    free(ipc);
}

static int write_slot_to_shard(ArrowIpcCtx *ipc, ArrowIpcShard *shard, BatchSlot *slot) {
    if (__atomic_load_n(&ipc->io_err, __ATOMIC_ACQUIRE) != 0) return -3;
    int32_t nbins = slot->num_rows;
    if (nbins > 0) {
        if (shard->fd < 0) {
            int fd = open(shard->path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) {
                __atomic_store_n(&ipc->io_err, -3, __ATOMIC_RELEASE);
                return -3;
            }
            shard->fd = fd;
            struct iovec siov = {(void *)ipc->schema_bytes, (size_t)ipc->schema_len};
            if (writev_all(fd, &siov, 1) != 0) {
                __atomic_store_n(&ipc->io_err, -3, __ATOMIC_RELEASE);
                return -3;
            }
            shard->bytes_written += ipc->schema_len;
        }

        ArrowPackedRbHeader hdr;
        fill_packed_rb_header(&hdr, nbins, slot->num_ids, slot->num_frags);

        int64_t off_b = ((int64_t)nbins + 1LL) * 4LL;
        int64_t ids_b = slot->num_ids * 4LL;
        int64_t sq_off_b = ((int64_t)nbins + 1LL) * 4LL;
        int64_t sq_b = (int64_t)slot->num_frags * 4LL;

        struct iovec iov[9];
        int ni = 0;
        iov[ni].iov_base = &hdr;
        iov[ni++].iov_len = sizeof(hdr);

        iov[ni].iov_base = slot->offsets;
        iov[ni++].iov_len = (size_t)off_b;
        size_t p = pad64_len(off_b);
        if (p) { iov[ni].iov_base = (void *)ARROW_ZERO_PAD; iov[ni++].iov_len = p; }

        if (ids_b > 0) {
            iov[ni].iov_base = slot->ids;
            iov[ni++].iov_len = (size_t)ids_b;
            p = pad64_len(ids_b);
            if (p) { iov[ni].iov_base = (void *)ARROW_ZERO_PAD; iov[ni++].iov_len = p; }
        }

        iov[ni].iov_base = slot->seq_offsets;
        iov[ni++].iov_len = (size_t)sq_off_b;
        p = pad64_len(sq_off_b);
        if (p) { iov[ni].iov_base = (void *)ARROW_ZERO_PAD; iov[ni++].iov_len = p; }

        if (sq_b > 0) {
            iov[ni].iov_base = slot->seq_lengths;
            iov[ni++].iov_len = (size_t)sq_b;
            p = pad64_len(sq_b);
            if (p) { iov[ni].iov_base = (void *)ARROW_ZERO_PAD; iov[ni++].iov_len = p; }
        }

        if (writev_all(shard->fd, iov, ni) != 0) {
            __atomic_store_n(&ipc->io_err, -3, __ATOMIC_RELEASE);
            return -3;
        }
        shard->bytes_written += (int64_t)sizeof(hdr) + hdr.msg_body_length;
        shard->rows_written += (int64_t)nbins;
    }

    if (!slot->ids_from_slab) {
        free(slot->ids);
        slot->ids = NULL;
    }
    free(slot->offsets);
    slot->offsets = NULL;
    free(slot->seq_lengths);
    slot->seq_lengths = NULL;
    free(slot->seq_offsets);
    slot->seq_offsets = NULL;
    return 0;
}

static int try_drain_ipc_shard(
    ArrowIpcCtx *ipc, BpeBatchesResult *res, int32_t just_finished_b, BpeWorkerSlab *own_slab
) {
    int32_t f = ipc->batch_to_shard[just_finished_b];
    ArrowIpcShard *shard = &ipc->shards[f];
    if (__atomic_load_n(&shard->next_b, __ATOMIC_ACQUIRE) != just_finished_b) return 0;
    if (pthread_mutex_trylock(&shard->mu) != 0) return 0;

    int rc = 0;
    while (shard->next_b < shard->b_end) {
        int32_t nb = shard->next_b;
        BatchSlot *s = &res->batches[nb];
        if (__atomic_load_n(&s->ipc_state, __ATOMIC_ACQUIRE) != 1) break;
        int can_rewind = (
            own_slab != NULL && nb == just_finished_b && s->ids_from_slab &&
            s->ids != NULL && s->ids + s->num_ids == own_slab->buf + own_slab->used
        );
        int64_t rewind_n = can_rewind ? s->num_ids : 0;
        rc = write_slot_to_shard(ipc, shard, s);
        if (rc != 0) break;
        if (can_rewind) {
            own_slab->used -= rewind_n;
            s->ids = NULL;
            s->ids_from_slab = 0;
        }
        __atomic_store_n(&s->ipc_state, 2, __ATOMIC_RELEASE);
        __atomic_store_n(&shard->next_b, nb + 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&shard->mu);
    return rc;
}

typedef struct {
    BpeBatchesResult *res;
    ArrowIpcCtx      *ipc;
    const int32_t    *fb_ids;
    const int32_t    *fb_offsets;
    int32_t           next_shard;
    int32_t           err;
} IpcDrainCtx;

static int finalize_one_fallback_slot(
    BpeBatchesResult *res,
    BatchSlot *slot,
    const int32_t *fb_ids,
    const int32_t *fb_offsets,
    BfdScratch *bfd_sc,
    IdVec *splice_ids_sc,
    int32_t **splice_offs_sc,
    int32_t *splice_offs_cap,
    BpeWorkerSlab *pack_slab
);

static void *ipc_drain_worker(void *arg) {
    IpcDrainCtx *dctx = (IpcDrainCtx *)arg;
    BpeBatchesResult *res = dctx->res;
    ArrowIpcCtx *ipc = dctx->ipc;
    BfdScratch bfd_sc = {0};
    IdVec splice_ids_sc = {0};
    int32_t *splice_offs_sc = NULL;
    int32_t splice_offs_cap = 0;
    BpeWorkerSlab drain_slab = {0};
    drain_slab.chunk_ints = BPE_IPC_SLAB_INTS;
    for (;;) {
        if (__atomic_load_n(&dctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t f = __atomic_fetch_add(&dctx->next_shard, 1, __ATOMIC_RELAXED);
        if (f >= ipc->num_files) break;
        ArrowIpcShard *shard = &ipc->shards[f];
        int rc = 0;
        while (shard->next_b < shard->b_end) {
            int32_t nb = shard->next_b;
            BatchSlot *s = &res->batches[nb];
            int from_drain = (s->pending_res != NULL);
            if (from_drain) {
                rc = finalize_one_fallback_slot(
                    res, s, dctx->fb_ids, dctx->fb_offsets,
                    &bfd_sc, &splice_ids_sc, &splice_offs_sc, &splice_offs_cap, &drain_slab
                );
                if (rc != 0) break;
                s->ipc_state = 1;
            }
            if (s->ipc_state != 2) {
                int can_rewind = (
                    from_drain && s->ids_from_slab && s->ids != NULL && drain_slab.buf != NULL &&
                    drain_slab.used >= s->num_ids &&
                    s->ids + s->num_ids == drain_slab.buf + drain_slab.used
                );
                int64_t rewind_n = can_rewind ? s->num_ids : 0;
                rc = write_slot_to_shard(ipc, shard, s);
                if (rc != 0) break;
                if (can_rewind) {
                    drain_slab.used -= rewind_n;
                    s->ids = NULL;
                    s->ids_from_slab = 0;
                }
                s->ipc_state = 2;
            }
            shard->next_b = nb + 1;
        }
        if (rc == 0 && shard->fd >= 0) {
            struct iovec eiov = {(void *)ARROW_IPC_EOS, sizeof(ARROW_IPC_EOS)};
            if (writev_all(shard->fd, &eiov, 1) != 0) {
                __atomic_store_n(&ipc->io_err, -3, __ATOMIC_RELEASE);
                rc = -3;
            } else {
                shard->bytes_written += (int64_t)sizeof(ARROW_IPC_EOS);
            }
        }
        if (shard->fd >= 0) {
            if (close(shard->fd) != 0 && rc == 0) {
                __atomic_store_n(&ipc->io_err, -3, __ATOMIC_RELEASE);
                rc = -3;
            }
            shard->fd = -1;
        }
        if (rc != 0) {
            __atomic_store_n(&dctx->err, rc, __ATOMIC_RELEASE);
            break;
        }
    }
    if (drain_slab.head != NULL) {
        BpeSlabNode *old_head = __atomic_load_n(&res->id_slabs, __ATOMIC_ACQUIRE);
        for (;;) {
            drain_slab.tail->next = old_head;
            if (__atomic_compare_exchange_n(
                    &res->id_slabs, &old_head, drain_slab.head, 1, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE
                )) {
                break;
            }
        }
    }
    free(splice_ids_sc.data);
    free(splice_offs_sc);
    bfd_scratch_free(&bfd_sc);
    return NULL;
}

#else
typedef struct ArrowIpcCtx ArrowIpcCtx;
static void ipc_ctx_free(ArrowIpcCtx *ipc) { (void)ipc; }
#endif /* !_WIN32 */

/* ---------------------- One-shot pthread batch runner -------------------- */

void bpe_batches_result_free(BpeBatchesResult *r) {
    if (!r) return;
    ipc_ctx_free((ArrowIpcCtx *)r->ipc_ctx);
    r->ipc_ctx = NULL;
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
    int32_t               next_worker_id;
    int32_t               err;
    ArrowIpcCtx          *ipc;
    uint8_t              *slot_pool;
    size_t                slot_stride;
    int32_t               slot_pool_workers;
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
            int rc = pack_ids_into_slot(
                slot, ids_p->data, doc_offs, out_docs, res->seq_length, res->pack_mode == 2, bfd_sc, slab
            );
            if (rc == 0) __atomic_store_n(&slot->ipc_state, 1, __ATOMIC_RELEASE);
            return rc;
        }
        slot->ids = ids_p->data;
        slot->ids_from_slab = ids_p->is_slab;
        slot->offsets = doc_offs;
        slot->num_ids = ids_p->len;
        slot->num_rows = out_docs;
        __atomic_store_n(&slot->ipc_state, 1, __ATOMIC_RELEASE);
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
    __atomic_store_n(&slot->ipc_state, -1, __ATOMIC_RELEASE);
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

static int encode_and_finish_whole_batch(
    BatchEncodeCtx *ctx,
    BpeWorkerCache *cache,
    int32_t b,
    int use_unpacked_slabs,
    IdVec *scratch_ids,
    int32_t *scratch_offs,
    BfdScratch *bfd_sc,
    BpeWorkerSlab *slab,
    BpeWorkerSlab *pack_slab
) {
    BpeBatchesResult *res = ctx->res;
    int64_t g_start = (int64_t)b * (int64_t)ctx->batch_size;
    int32_t num_docs = (int32_t)((g_start + ctx->batch_size <= ctx->total_rows)
                                     ? ctx->batch_size
                                     : (ctx->total_rows - g_start));
    int32_t ac = find_arrow_chunk(ctx->chunks, ctx->num_chunks, g_start);
    int64_t batch_bytes = compute_span_bytes(ctx->chunks, ctx->num_chunks, g_start, num_docs, ac);
    int64_t est = estimate_ids_capacity(batch_bytes, num_docs, res->cap);

    IdVec local_ids = {0};
    IdVec *ids_p = (res->pack_mode != 0) ? scratch_ids : &local_ids;
    ids_p->len = 0;
    int64_t slab_need = est + ((res->cap < 0) ? 65536 : 0);
    if (use_unpacked_slabs && est > 0 && slab_need <= BPE_SLAB_INTS) {
        if (slab->cap - slab->used < slab_need) {
            BpeSlabNode *node = (BpeSlabNode *)malloc(sizeof(BpeSlabNode));
            int32_t *mem = node ? (int32_t *)alloc_batch_ids((size_t)BPE_SLAB_INTS * sizeof(int32_t)) : NULL;
            if (!node || !mem) {
                free(mem);
                free(node);
                return -1;
            }
            node->data = mem;
            node->next = slab->head;
            slab->head = node;
            if (!slab->tail) slab->tail = node;
            slab->buf = mem;
            slab->cap = BPE_SLAB_INTS;
            slab->used = 0;
        }
        local_ids.data = slab->buf + slab->used;
        local_ids.cap = slab->cap - slab->used;
        local_ids.is_slab = 1;
    } else if (est > ids_p->cap) {
        if (res->pack_mode == 0 && local_ids.data == NULL) {
            local_ids.data = (int32_t *)alloc_batch_ids((size_t)est * sizeof(int32_t));
            if (!local_ids.data) return -1;
            local_ids.cap = est;
        } else if (idvec_reserve(ids_p, est) != 0) {
            return -1;
        }
    }

    int32_t *doc_offs = (res->pack_mode != 0)
        ? scratch_offs
        : (int32_t *)malloc(((size_t)num_docs + 1u) * sizeof(int32_t));
    if (!doc_offs) {
        if (!local_ids.is_slab) free(local_ids.data);
        return -1;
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
        return -1;
    }
    int had_fb = (fb.len > 0);
    if (finish_encoded_batch(
            res, &res->batches[b], ids_p, doc_offs, num_docs, &fb, has_empty_doc, bfd_sc, pack_slab
        ) != 0) {
        if (res->pack_mode == 0) {
            if (!local_ids.is_slab) free(local_ids.data);
            free(doc_offs);
        }
        return -1;
    }
    if (res->pack_mode == 0 && local_ids.is_slab && !had_fb) {
        slab->used += local_ids.len;
    }
#ifndef _WIN32
    if (ctx->ipc != NULL && !had_fb) {
        if (try_drain_ipc_shard(ctx->ipc, res, b, pack_slab) != 0) return -3;
    }
#endif
    return 0;
}

static void *batch_encode_worker(void *arg) {
    BatchEncodeCtx *ctx = (BatchEncodeCtx *)arg;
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

    IdVec scratch_ids = {0};
    BfdScratch bfd_sc = {0};
    BpeWorkerSlab slab = {0};
    if (ctx->ipc != NULL) slab.chunk_ints = BPE_IPC_SLAB_INTS;
    int32_t *scratch_offs = (int32_t *)malloc(((size_t)ctx->batch_size + 1u) * sizeof(int32_t));
    if (!scratch_offs) {
        bpe_cache_free(cache);
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    int use_unpacked_slabs = (res->pack_mode == 0 && res->num_batches > res->num_threads);
    BpeWorkerSlab *pack_slab = (
        res->pack_mode != 0 && (res->num_batches > res->num_threads || ctx->ipc != NULL)
    ) ? &slab : NULL;
#ifndef _WIN32
    if (ctx->ipc != NULL) {
        int32_t nf = ctx->ipc->num_files;
        int32_t home_si = (wid < nf) ? wid : (wid % nf);
        for (int32_t step = 0; step < nf; step++) {
            if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
            int32_t f = ctx->ipc->shard_rank_to_id[(home_si + step) % nf];
            ArrowIpcShard *sh = &ctx->ipc->shards[f];
            for (;;) {
                if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
                int32_t b = __atomic_fetch_add(&sh->next_claim, 1, __ATOMIC_RELAXED);
                if (b >= sh->claim_end) break;
                int rc = encode_and_finish_whole_batch(
                    ctx, cache, b, use_unpacked_slabs, &scratch_ids, scratch_offs, &bfd_sc, &slab, pack_slab
                );
                if (rc != 0) {
                    __atomic_store_n(&ctx->err, rc, __ATOMIC_RELEASE);
                    break;
                }
            }
        }
    } else
#endif
    {
        for (;;) {
            if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
            int32_t w_idx = __atomic_fetch_add(&ctx->next_whole, 1, __ATOMIC_RELAXED);
            if (w_idx >= ctx->num_whole) break;
            int32_t b = ctx->whole_order[w_idx];
            int rc = encode_and_finish_whole_batch(
                ctx, cache, b, use_unpacked_slabs, &scratch_ids, scratch_offs, &bfd_sc, &slab, pack_slab
            );
            if (rc != 0) {
                __atomic_store_n(&ctx->err, rc, __ATOMIC_RELEASE);
                break;
            }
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
#ifndef _WIN32
            if (ctx->ipc != NULL && res->batches[tb->batch_idx].pending_res == NULL) {
                if (try_drain_ipc_shard(ctx->ipc, res, tb->batch_idx, pack_slab) != 0) {
                    __atomic_store_n(&ctx->err, -3, __ATOMIC_RELEASE);
                    break;
                }
            }
#endif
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

static BpeBatchesResult *bpe_encode_batches_mt_impl(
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
    int32_t num_threads,
    const BpeIpcStreamConfig *ipc_cfg
) {
    if (!m || num_chunks <= 0 || total_rows <= 0 || batch_size <= 0) return NULL;
#ifdef _WIN32
    if (ipc_cfg != NULL) return NULL;
#endif
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    if (ipc_cfg != NULL) return NULL;
#endif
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

    /* Compute per-batch input byte spans once; used for both LPT ordering and byte-balanced IPC sharding. */
    BatchSizeOrder *ordered = (BatchSizeOrder *)malloc((size_t)res->num_batches * sizeof(BatchSizeOrder));
    int32_t *whole_order = (int32_t *)malloc((size_t)res->num_batches * sizeof(int32_t));
    if (!ordered || !whole_order) {
        free(ordered); free(whole_order);
        bpe_batches_result_free(res);
        return NULL;
    }
    int64_t total_input_bytes = 0;
    for (int32_t b = 0; b < res->num_batches; b++) {
        int64_t g_start = (int64_t)b * (int64_t)batch_size;
        int32_t nd = (int32_t)((g_start + batch_size <= total_rows) ? batch_size : (total_rows - g_start));
        int32_t ac = find_arrow_chunk(chunks, num_chunks, g_start);
        int64_t sb = compute_span_bytes(chunks, num_chunks, g_start, nd, ac);
        ordered[b].bytes = sb;
        ordered[b].idx = b;
        total_input_bytes += sb;
    }

    ArrowIpcCtx *ipc = NULL;
    int32_t *sched_idx = (int32_t *)malloc((size_t)res->num_batches * sizeof(int32_t));
    if (!sched_idx) {
        free(ordered); free(whole_order);
        bpe_batches_result_free(res);
        return NULL;
    }

#ifndef _WIN32
    if (ipc_cfg != NULL) {
        if (pack_mode == 0 || ipc_cfg->num_files <= 0 || ipc_cfg->num_files > res->num_batches ||
            !ipc_cfg->schema_bytes || ipc_cfg->schema_len <= 0 || (ipc_cfg->schema_len & 7LL) != 0 ||
            !ipc_cfg->file_paths) {
            free(sched_idx); free(ordered); free(whole_order);
            bpe_batches_result_free(res);
            return NULL;
        }
        ipc = (ArrowIpcCtx *)calloc(1, sizeof(ArrowIpcCtx));
        if (!ipc) {
            free(sched_idx); free(ordered); free(whole_order);
            bpe_batches_result_free(res);
            return NULL;
        }
        res->ipc_ctx = ipc;
        ipc->num_files = ipc_cfg->num_files;
        ipc->schema_len = ipc_cfg->schema_len;
        ipc->schema_bytes = (uint8_t *)malloc((size_t)ipc->schema_len);
        ipc->shards = (ArrowIpcShard *)calloc((size_t)ipc->num_files, sizeof(ArrowIpcShard));
        ipc->batch_to_shard = (int32_t *)malloc((size_t)res->num_batches * sizeof(int32_t));
        ipc->shard_rank_to_id = (int32_t *)malloc((size_t)ipc->num_files * sizeof(int32_t));
        if (!ipc->schema_bytes || !ipc->shards || !ipc->batch_to_shard || !ipc->shard_rank_to_id) {
            free(sched_idx); free(ordered); free(whole_order);
            bpe_batches_result_free(res);
            return NULL;
        }
        memcpy(ipc->schema_bytes, ipc_cfg->schema_bytes, (size_t)ipc->schema_len);
        for (int32_t f = 0; f < ipc->num_files; f++) ipc->shards[f].fd = -1;

        /* Partition batches into num_files contiguous byte-balanced shard ranges. */
        BatchSizeOrder *shard_order = (BatchSizeOrder *)malloc((size_t)ipc->num_files * sizeof(BatchSizeOrder));
        if (!shard_order) {
            free(sched_idx); free(ordered); free(whole_order);
            bpe_batches_result_free(res);
            return NULL;
        }
        int64_t rem_bytes = total_input_bytes;
        int32_t cursor = 0;
        for (int32_t f = 0; f < ipc->num_files; f++) {
            ArrowIpcShard *sh = &ipc->shards[f];
            if (!ipc_cfg->file_paths[f] || pthread_mutex_init(&sh->mu, NULL) != 0) {
                free(shard_order);
                free(sched_idx); free(ordered); free(whole_order);
                bpe_batches_result_free(res);
                return NULL;
            }
            sh->mu_init = 1;
            size_t plen = strlen(ipc_cfg->file_paths[f]) + 1u;
            sh->path = (char *)malloc(plen);
            if (!sh->path) {
                free(shard_order);
                free(sched_idx); free(ordered); free(whole_order);
                bpe_batches_result_free(res);
                return NULL;
            }
            memcpy(sh->path, ipc_cfg->file_paths[f], plen);

            int32_t rem_files = ipc->num_files - f;
            int32_t start = cursor;
            int64_t acc = 0;
            if (rem_files == 1) {
                while (cursor < res->num_batches) acc += ordered[cursor++].bytes;
            } else {
                int64_t target = (rem_bytes + rem_files - 1) / rem_files;
                while (cursor < res->num_batches - (rem_files - 1)) {
                    acc += ordered[cursor++].bytes;
                    if (acc >= target) break;
                }
            }
            sh->b_start = start;
            sh->b_end = cursor;
            sh->claim_end = cursor;
            sh->next_claim = start;
            sh->next_b = start;
            for (int32_t b = start; b < cursor; b++) ipc->batch_to_shard[b] = f;
            rem_bytes = rem_bytes > acc ? (rem_bytes - acc) : 0;
            shard_order[f].bytes = acc;
            shard_order[f].idx = f;
        }
        if (ipc->num_files > 1) {
            qsort(shard_order, (size_t)ipc->num_files, sizeof(BatchSizeOrder), cmp_batch_order_desc);
        }
        for (int32_t si = 0; si < ipc->num_files; si++) {
            ipc->shard_rank_to_id[si] = shard_order[si].idx;
        }
        free(shard_order);
    } else
#endif /* !_WIN32 */
    {
        if (workers > 1 && res->num_batches > 1) {
            qsort(ordered, (size_t)res->num_batches, sizeof(BatchSizeOrder), cmp_batch_order_desc);
        }
        for (int32_t i = 0; i < res->num_batches; i++) sched_idx[i] = ordered[i].idx;
    }
    free(ordered);

    int32_t tail_want = 0;
    if (pack_mode != 0 && workers > 1 && res->num_batches > workers) {
#ifndef _WIN32
        if (ipc != NULL) {
            tail_want = ipc->num_files;
        } else
#endif
        {
            tail_want = (res->num_batches < 2 * workers) ? res->num_batches : 2 * workers;
        }
    }
    TailBatchState *tail_batches = tail_want > 0
        ? (TailBatchState *)calloc((size_t)tail_want, sizeof(TailBatchState))
        : NULL;
    if (tail_want > 0 && !tail_batches) {
        free(sched_idx); free(whole_order);
        bpe_batches_result_free(res);
        return NULL;
    }

    int32_t num_whole = 0;
    int32_t num_tail = 0;
#ifndef _WIN32
    if (ipc != NULL) {
        if (tail_batches != NULL) {
            for (int32_t si = 0; si < ipc->num_files; si++) {
                ArrowIpcShard *sh = &ipc->shards[ipc->shard_rank_to_id[si]];
                if (sh->b_end - sh->b_start < 2) continue;
                int32_t b = sh->b_end - 1;
                int64_t g_start = (int64_t)b * (int64_t)batch_size;
                int32_t nd = (int32_t)((g_start + batch_size <= total_rows) ? batch_size : (total_rows - g_start));
                if (nd >= TAIL_SUB_PARTS * 16) {
                    sh->claim_end = b;
                    tail_batches[num_tail].batch_idx = b;
                    tail_batches[num_tail].num_docs = nd;
                    tail_batches[num_tail].remaining = TAIL_SUB_PARTS;
                    num_tail++;
                }
            }
        }
    } else
#endif
    {
        int32_t split_from = res->num_batches - tail_want;
        for (int32_t i = 0; i < res->num_batches; i++) {
            int32_t b = sched_idx[i];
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
    }
    free(sched_idx);

    size_t slot_stride = (FAST_CACHE_SLOTS * sizeof(FastWordSlot) + WORD_CACHE_SLOTS * sizeof(WordCacheSlot) + 63u) & ~(size_t)63u;
    uint8_t *slot_pool = (workers >= 3) ? (uint8_t *)alloc_batch_ids((size_t)workers * slot_stride) : NULL;
    BatchEncodeCtx ctx = {
        m, chunks, num_chunks, total_rows, batch_size, encode_flags, res,
        whole_order, num_whole, tail_batches, num_tail * TAIL_SUB_PARTS, 0, 0, 0, 0, ipc,
        slot_pool, slot_stride, slot_pool ? workers : 0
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
    free(slot_pool);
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
    return bpe_encode_batches_mt_impl(
        m, chunks, num_chunks, total_rows, batch_size, eos_id, cap,
        pack_mode, seq_length, encode_flags, num_threads, NULL
    );
}

BpeBatchesResult *bpe_encode_batches_to_ipc_mt(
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
    int32_t num_threads,
    const BpeIpcStreamConfig *ipc_cfg
) {
    if (!ipc_cfg) return NULL;
    return bpe_encode_batches_mt_impl(
        m, chunks, num_chunks, total_rows, batch_size, eos_id, cap,
        pack_mode, seq_length, encode_flags, num_threads, ipc_cfg
    );
}

typedef struct {
    BpeBatchesResult *res;
    const int32_t    *fb_ids;
    const int32_t    *fb_offsets;
    int32_t           next_batch;
    int32_t           err;
} BatchFinalizeCtx;

static int finalize_one_fallback_slot(
    BpeBatchesResult *res,
    BatchSlot *slot,
    const int32_t *fb_ids,
    const int32_t *fb_offsets,
    BfdScratch *bfd_sc,
    IdVec *splice_ids_sc,
    int32_t **splice_offs_sc,
    int32_t *splice_offs_cap,
    BpeWorkerSlab *pack_slab
) {
    BpeChunkResult *cr = slot->pending_res;
    int32_t nf = cr->num_fallbacks;
    int32_t gbase = slot->fb_global_start;
    int32_t base_id_off = fb_offsets[gbase];
    int32_t total_fb_ids = fb_offsets[gbase + nf] - base_id_off;

    int32_t *local_fb_offs = (int32_t *)malloc(((size_t)nf + 1u) * sizeof(int32_t));
    if (!local_fb_offs) return -1;
    for (int32_t k = 0; k <= nf; k++) local_fb_offs[k] = fb_offsets[gbase + k] - base_id_off;

    int64_t max_out = cr->num_ids + (int64_t)total_fb_ids + (int64_t)cr->num_docs + 16;
    int32_t *spliced_ids = NULL;
    int32_t *spliced_offs = NULL;
    if (res->pack_mode != 0) {
        splice_ids_sc->len = 0;
        if (max_out > 0 && idvec_reserve(splice_ids_sc, max_out) != 0) {
            free(local_fb_offs);
            return -1;
        }
        if (cr->num_docs + 1 > *splice_offs_cap) {
            int32_t *no = (int32_t *)realloc(*splice_offs_sc, ((size_t)cr->num_docs + 1u) * sizeof(int32_t));
            if (!no) {
                free(local_fb_offs);
                return -1;
            }
            *splice_offs_sc = no;
            *splice_offs_cap = cr->num_docs + 1;
        }
        spliced_ids = splice_ids_sc->data;
        spliced_offs = *splice_offs_sc;
    } else {
        spliced_ids = (int32_t *)malloc((size_t)(max_out > 0 ? max_out : 1) * sizeof(int32_t));
        spliced_offs = (int32_t *)malloc(((size_t)cr->num_docs + 1u) * sizeof(int32_t));
        if (!spliced_ids || !spliced_offs) {
            free(local_fb_offs); free(spliced_ids); free(spliced_offs);
            return -1;
        }
    }
    int64_t out_nids = 0;
    int32_t out_docs = bpe_splice_fallbacks(
        cr, fb_ids + base_id_off, local_fb_offs,
        res->eos_id, res->cap, spliced_ids, spliced_offs, &out_nids
    );
    free(local_fb_offs);
    bpe_chunk_result_free(cr);
    slot->pending_res = NULL;
    free(slot->fb_chunk_idx);
    slot->fb_chunk_idx = NULL;

    if (out_docs < 0) {
        if (res->pack_mode == 0) { free(spliced_ids); free(spliced_offs); }
        return -2;
    }

    slot->kept_rows = out_docs;
    if (res->pack_mode != 0) {
        return pack_ids_into_slot(
            slot, spliced_ids, spliced_offs, out_docs, res->seq_length, res->pack_mode == 2, bfd_sc, pack_slab
        );
    }
    slot->ids = spliced_ids;
    slot->offsets = spliced_offs;
    slot->num_ids = out_nids;
    slot->num_rows = out_docs;
    return 0;
}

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
        int rc = finalize_one_fallback_slot(
            res, slot, ctx->fb_ids, ctx->fb_offsets,
            &bfd_sc, &splice_ids_sc, &splice_offs_sc, &splice_offs_cap, NULL
        );
        if (rc != 0) {
            __atomic_store_n(&ctx->err, rc, __ATOMIC_RELEASE);
            break;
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

int32_t bpe_finish_ipc_batches_mt(
    BpeBatchesResult *res,
    const int32_t *fb_ids,
    const int32_t *fb_offsets,
    int64_t *out_file_bytes,
    int64_t *out_file_rows
) {
#ifdef _WIN32
    (void)res; (void)fb_ids; (void)fb_offsets; (void)out_file_bytes; (void)out_file_rows;
    return -1;
#else
    if (!res || !res->ipc_ctx) return -1;
    ArrowIpcCtx *ipc = (ArrowIpcCtx *)res->ipc_ctx;
    if (ipc->io_err != 0) {
        res->error_code = -3;
        return -3;
    }
    if (res->total_fallbacks > 0 && !fb_offsets) {
        res->error_code = -1;
        return -1;
    }

    int32_t workers = res->num_threads;
    if (workers > ipc->num_files) workers = ipc->num_files;
    if (workers > 64) workers = 64;
    if (workers < 1) workers = 1;

    IpcDrainCtx dctx = {res, ipc, fb_ids, fb_offsets, 0, 0};
    if (workers == 1) {
        ipc_drain_worker(&dctx);
    } else {
        pthread_t tids[64];
        pthread_attr_t attr;
        int has_attr = bpe_init_worker_attr(&attr);
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], has_attr ? &attr : NULL, ipc_drain_worker, &dctx) == 0) spawned++;
        }
        if (has_attr) pthread_attr_destroy(&attr);
        ipc_drain_worker(&dctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    if (dctx.err != 0 || ipc->io_err != 0) {
        int32_t err_rc = (dctx.err != 0) ? dctx.err : -3;
        res->error_code = err_rc;
        return err_rc;
    }
    if (res->total_fallbacks > 0) {
        int64_t kept = 0;
        for (int32_t b = 0; b < res->num_batches; b++) kept += res->batches[b].kept_rows;
        res->kept_rows = kept;
    }
    ipc->finished = 1;
    for (int32_t f = 0; f < ipc->num_files; f++) {
        if (out_file_bytes) out_file_bytes[f] = ipc->shards[f].bytes_written;
        if (out_file_rows) out_file_rows[f] = ipc->shards[f].rows_written;
    }
    return 0;
#endif
}

static const BpeChatEncodeOps BPE_CHAT_ENCODE_OPS = {
    bpe_cache_create,
    bpe_cache_free,
    bpe_encode_span_for_chat,
};

const BpeChatEncodeOps *bpe_get_chat_encode_ops(void) {
    return &BPE_CHAT_ENCODE_OPS;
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
