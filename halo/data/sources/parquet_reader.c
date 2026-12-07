/*
 * 1-pass parallel C99 Parquet BYTE_ARRAY (UTF-8 string) column reader using POSIX pthreads.
 * Decodes SNAPPY and UNCOMPRESSED DataPage v1/v2 pages (PLAIN and DICTIONARY) directly
 * into 64-byte-aligned Arrow string/large_string chunk buffers with zero second-pass copy;
 * returns an error code on any unsupported encoding or layout so Python falls back to PyArrow.
 */

#define _DEFAULT_SOURCE
#include "parquet_pages.h"

#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------------------- Thrift PageHeader parser & IEEE CRC-32 ----------- */

/* Thrift Compact Protocol wire types. */
#define CT_STOP          0
#define CT_BOOLEAN_TRUE  1
#define CT_BOOLEAN_FALSE 2
#define CT_BYTE          3
#define CT_I16           4
#define CT_I32           5
#define CT_I64           6
#define CT_DOUBLE        7
#define CT_BINARY        8
#define CT_LIST          9
#define CT_SET           10
#define CT_MAP           11
#define CT_STRUCT        12

#define THRIFT_MAX_DEPTH 32

typedef struct {
    int32_t dict_idx;
    int32_t codec;
    int32_t num_values;
    int32_t has_crc;
    int32_t crc;
    size_t  file_off;
    size_t  compressed_size;
    size_t  uncompressed_size;
} DictJob;

typedef struct {
    int            fd;
    const DictJob *jobs;
    DictTable     *dicts;
    int32_t        num_dicts;
    int32_t        next_dict;
    int32_t        error_code;
} DictWorkerCtx;

static int32_t pq_decode_one_dict(
    int fd, const DictJob *dj, DictTable *dt, uint8_t **comp_buf, size_t *comp_cap
) {
    dt->num_values = dj->num_values;
    dt->buf = (uint8_t *)malloc(dj->uncompressed_size ? dj->uncompressed_size : 1u);
    dt->str_offs = (uint32_t *)malloc((size_t)(dj->num_values ? dj->num_values : 1) * sizeof(uint32_t));
    dt->str_lens = (uint32_t *)malloc((size_t)(dj->num_values ? dj->num_values : 1) * sizeof(uint32_t));
    if (!dt->buf || !dt->str_offs || !dt->str_lens) return PQ_ERR_OOM;

    if (dj->codec == PQ_CODEC_SNAPPY) {
        if (dj->compressed_size > *comp_cap) {
            uint8_t *nb = (uint8_t *)realloc(*comp_buf, dj->compressed_size);
            if (!nb) return PQ_ERR_OOM;
            *comp_buf = nb;
            *comp_cap = dj->compressed_size;
        }
        if (dj->compressed_size > 0 && pq_pread_full(fd, *comp_buf, dj->compressed_size, dj->file_off) != 0) {
            return PQ_ERR_IO;
        }
        if (dj->has_crc) {
            uint32_t actual = pq_crc32_ieee(*comp_buf, dj->compressed_size);
            if ((int32_t)actual != dj->crc) return PQ_ERR_CORRUPT;
        }
        if (pq_snappy_decompress(*comp_buf, dj->compressed_size, dt->buf, dj->uncompressed_size) != 0) {
            return PQ_ERR_CORRUPT;
        }
    } else {
        if (dj->compressed_size != dj->uncompressed_size) return PQ_ERR_CORRUPT;
        if (dj->uncompressed_size > 0 && pq_pread_full(fd, dt->buf, dj->uncompressed_size, dj->file_off) != 0) {
            return PQ_ERR_IO;
        }
        if (dj->has_crc) {
            uint32_t actual = pq_crc32_ieee(dt->buf, dj->compressed_size);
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

static void *pq_dict_worker(void *arg) {
    DictWorkerCtx *ctx = (DictWorkerCtx *)arg;
    uint8_t *comp_buf = NULL;
    size_t comp_cap = 0;
    for (;;) {
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_ACQUIRE) != PQ_OK) break;
        int32_t idx = __atomic_fetch_add(&ctx->next_dict, 1, __ATOMIC_ACQ_REL);
        if (idx >= ctx->num_dicts) break;
        const DictJob *dj = &ctx->jobs[idx];
        int32_t rc = pq_decode_one_dict(ctx->fd, dj, &ctx->dicts[dj->dict_idx], &comp_buf, &comp_cap);
        if (rc != PQ_OK) {
            int32_t expected = PQ_OK;
            __atomic_compare_exchange_n(&ctx->error_code, &expected, rc, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            break;
        }
    }
    free(comp_buf);
    return NULL;
}

static inline int32_t zigzag_i32(uint64_t n) {
    return (int32_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static inline int16_t zigzag_i16(uint64_t n) {
    return (int16_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static int thrift_skip_type(const uint8_t *buf, size_t len, size_t *pos, uint8_t wtype, int in_container, int depth);

static int thrift_skip_struct(const uint8_t *buf, size_t len, size_t *pos, int depth) {
    if (depth >= THRIFT_MAX_DEPTH) return -1;
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        (void)last_id;
        if (thrift_skip_type(buf, len, pos, ftype, 0, depth + 1) != 0) return -1;
    }
}

static int thrift_skip_type(const uint8_t *buf, size_t len, size_t *pos, uint8_t wtype, int in_container, int depth) {
    if (depth >= THRIFT_MAX_DEPTH) return -1;
    switch (wtype) {
        case CT_BOOLEAN_TRUE:
        case CT_BOOLEAN_FALSE:
            if (in_container) {
                if (*pos >= len) return -1;
                (*pos)++;
            }
            return 0;
        case CT_BYTE:
            if (*pos >= len) return -1;
            (*pos)++;
            return 0;
        case CT_I16:
        case CT_I32:
        case CT_I64: {
            uint64_t dummy = 0;
            return read_varint_u64(buf, len, pos, &dummy);
        }
        case CT_DOUBLE:
            if (len - *pos < 8) return -1;
            *pos += 8;
            return 0;
        case CT_BINARY: {
            uint32_t blen = 0;
            if (read_varint_u32(buf, len, pos, &blen) != 0) return -1;
            if (len - *pos < blen) return -1;
            *pos += blen;
            return 0;
        }
        case CT_LIST:
        case CT_SET: {
            if (*pos >= len) return -1;
            uint8_t hdr = buf[(*pos)++];
            uint32_t sz = (uint32_t)(hdr >> 4);
            uint8_t etype = (uint8_t)(hdr & 0x0Fu);
            if (sz == 15u) {
                if (read_varint_u32(buf, len, pos, &sz) != 0) return -1;
            }
            for (uint32_t i = 0; i < sz; i++) {
                if (thrift_skip_type(buf, len, pos, etype, 1, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case CT_MAP: {
            uint32_t sz = 0;
            if (read_varint_u32(buf, len, pos, &sz) != 0) return -1;
            if (sz == 0) return 0;
            if (*pos >= len) return -1;
            uint8_t kv = buf[(*pos)++];
            uint8_t kt = (uint8_t)(kv >> 4);
            uint8_t vt = (uint8_t)(kv & 0x0Fu);
            for (uint32_t i = 0; i < sz; i++) {
                if (thrift_skip_type(buf, len, pos, kt, 1, depth + 1) != 0) return -1;
                if (thrift_skip_type(buf, len, pos, vt, 1, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case CT_STRUCT:
            return thrift_skip_struct(buf, len, pos, depth + 1);
        default:
            return -1;
    }
}

static int parse_data_page_v1(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else if (last_id == 3 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->def_encoding = zigzag_i32(zz);
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int parse_data_page_v2(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    h->is_compressed = 1;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_nulls_v2 = zigzag_i32(zz);
        } else if (last_id == 4 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else if (last_id == 5 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->def_len_v2 = zigzag_i32(zz);
        } else if (last_id == 6 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->rep_len_v2 = zigzag_i32(zz);
        } else if (last_id == 7 && (ftype == CT_BOOLEAN_TRUE || ftype == CT_BOOLEAN_FALSE)) {
            h->is_compressed = (ftype == CT_BOOLEAN_TRUE) ? 1 : 0;
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int parse_dict_page(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

int pq_parse_page_header(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    memset(h, 0, sizeof(*h));
    h->page_type = -1;
    h->encoding = -1;
    h->def_encoding = -1;
    h->is_compressed = 1;
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->page_type = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->uncompressed_size = zigzag_i32(zz);
        } else if (last_id == 3 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->compressed_size = zigzag_i32(zz);
        } else if (last_id == 4 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->has_crc = 1;
            h->crc = zigzag_i32(zz);
        } else if (last_id == 5 && ftype == CT_STRUCT) {
            if (parse_data_page_v1(buf, len, pos, h) != 0) return -1;
        } else if (last_id == 7 && ftype == CT_STRUCT) {
            if (parse_dict_page(buf, len, pos, h) != 0) return -1;
        } else if (last_id == 8 && ftype == CT_STRUCT) {
            if (parse_data_page_v2(buf, len, pos, h) != 0) return -1;
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int pq_parse_page_header_fd(int fd, size_t limit, size_t *file_pos, ParsedPageHeader *h) {
    if (*file_pos >= limit) return -1;
    size_t remain = limit - *file_pos;
    uint8_t stack_buf[4096];
    size_t want = remain < sizeof(stack_buf) ? remain : sizeof(stack_buf);
    if (pq_pread_full(fd, stack_buf, want, *file_pos) != 0) return -1;
    size_t local_pos = 0;
    if (pq_parse_page_header(stack_buf, want, &local_pos, h) == 0) {
        *file_pos += local_pos;
        return 0;
    }
    if (want == remain) return -1;
    const size_t max_hdr_cap = 16u * 1024u * 1024u;
    size_t max_want = remain < max_hdr_cap ? remain : max_hdr_cap;
    size_t cap = 8192u;
    while (want < max_want) {
        size_t next_want = max_want < cap ? max_want : cap;
        uint8_t *heap_buf = (uint8_t *)malloc(next_want);
        if (!heap_buf) return -1;
        if (pq_pread_full(fd, heap_buf, next_want, *file_pos) != 0) {
            free(heap_buf);
            return -1;
        }
        local_pos = 0;
        int ok = pq_parse_page_header(heap_buf, next_want, &local_pos, h);
        free(heap_buf);
        if (ok == 0) {
            *file_pos += local_pos;
            return 0;
        }
        want = next_want;
        if (cap > (SIZE_MAX >> 1)) break;
        cap *= 2u;
    }
    return -1;
}

/* ---------------------- Public C API ------------------------------------- */

void pq_result_free(ParquetReadResult *res) {
    if (!res) return;
    if (res->out_chunks) {
        for (int32_t i = 0; i < res->num_out_chunks; i++) {
            free(res->out_chunks[i].data);
            free(res->out_chunks[i].offsets);
            free(res->out_chunks[i].validity);
        }
        free(res->out_chunks);
    }
    free(res);
}

ParquetReadResult *pq_read_string_columns(
    const char *path,
    const ParquetChunkDesc *chunks,
    int32_t num_chunks,
    int32_t num_cols,
    int64_t num_rows,
    const int32_t *col_wants_large,
    int32_t num_threads
) {
    ParquetReadResult *res = (ParquetReadResult *)calloc(1, sizeof(ParquetReadResult));
    if (!res) return NULL;
    res->num_cols = num_cols;
    res->num_rows = num_rows;
    res->error_code = PQ_OK;

    if (num_cols <= 0 || num_chunks <= 0 || num_rows < 0) {
        res->error_code = PQ_ERR_UNSUPPORTED;
        return res;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { res->error_code = PQ_ERR_IO; return res; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        res->error_code = PQ_ERR_IO;
        return res;
    }
    size_t file_size = (size_t)st.st_size;

    DictTable *dicts = NULL;
    DictJob *dict_jobs = NULL;
    int32_t num_dicts = 0;
    PageDesc *pages = NULL;
    int32_t num_pages = 0, pages_cap = 0;
    int32_t *col_page_counts = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *col_page_starts = (int32_t *)calloc((size_t)(num_cols + 1), sizeof(int32_t));
    int32_t *col_page_cur = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *sorted_page_ids = NULL;
    ChunkJob *jobs = NULL;
    int32_t *job_order = NULL;
    int32_t num_jobs = 0;
    size_t max_comp_size = 0;
    size_t max_uncomp_size = 0;
    int32_t rc = PQ_OK;

    if (!col_page_counts || !col_page_starts || !col_page_cur) { rc = PQ_ERR_OOM; goto cleanup; }

    int32_t max_dicts = 0;
    for (int32_t i = 0; i < num_chunks; i++) if (chunks[i].has_dict) max_dicts++;
    if (max_dicts > 0) {
        dicts = (DictTable *)calloc((size_t)max_dicts, sizeof(DictTable));
        dict_jobs = (DictJob *)calloc((size_t)max_dicts, sizeof(DictJob));
        if (!dicts || !dict_jobs) { rc = PQ_ERR_OOM; goto cleanup; }
    }

    /* Phase 1: Serial Thrift PageHeader scan (records DictionaryPage jobs for parallel decode). */
    for (int32_t ci = 0; ci < num_chunks; ci++) {
        const ParquetChunkDesc *cd = &chunks[ci];
        if (cd->col_idx < 0 || cd->col_idx >= num_cols ||
            (cd->max_def_level != 0 && cd->max_def_level != 1) ||
            (cd->codec != PQ_CODEC_UNCOMPRESSED && cd->codec != PQ_CODEC_SNAPPY) ||
            cd->data_offset < 0 || cd->chunk_end < 0 || (size_t)cd->chunk_end > file_size ||
            cd->row_start < 0 || cd->num_values < 0 || cd->row_start + cd->num_values > num_rows) {
            rc = PQ_ERR_UNSUPPORTED;
            goto cleanup;
        }

        int32_t dict_idx = -1;
        if (cd->has_dict) {
            if (cd->dict_offset < 0 || cd->dict_offset >= cd->data_offset ||
                (size_t)cd->dict_offset >= file_size) {
                rc = PQ_ERR_CORRUPT;
                goto cleanup;
            }
            size_t dpos = (size_t)cd->dict_offset;
            ParsedPageHeader dh;
            if (pq_parse_page_header_fd(fd, file_size, &dpos, &dh) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            if (dh.page_type != PQ_PAGE_DICTIONARY ||
                (dh.encoding != PQ_ENC_PLAIN && dh.encoding != PQ_ENC_PLAIN_DICTIONARY) ||
                dh.compressed_size < 0 || dh.uncompressed_size < 0 || dh.num_values < 0 ||
                dpos + (size_t)dh.compressed_size > file_size) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            dict_idx = num_dicts++;
            DictJob *dj = &dict_jobs[dict_idx];
            dj->dict_idx = dict_idx;
            dj->codec = cd->codec;
            dj->num_values = dh.num_values;
            dj->has_crc = dh.has_crc;
            dj->crc = dh.crc;
            dj->file_off = dpos;
            dj->compressed_size = (size_t)dh.compressed_size;
            dj->uncompressed_size = (size_t)dh.uncompressed_size;
        }

        size_t cursor = (size_t)cd->data_offset;
        size_t chunk_end = (size_t)cd->chunk_end;
        int64_t values_seen = 0;
        while (values_seen < cd->num_values && cursor < chunk_end) {
            ParsedPageHeader ph;
            if (pq_parse_page_header_fd(fd, chunk_end, &cursor, &ph) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            if ((ph.page_type != PQ_PAGE_DATA && ph.page_type != PQ_PAGE_DATA_V2) ||
                (ph.encoding != PQ_ENC_PLAIN && ph.encoding != PQ_ENC_RLE_DICTIONARY &&
                 ph.encoding != PQ_ENC_PLAIN_DICTIONARY) ||
                ph.compressed_size < 0 || ph.uncompressed_size < 0 || ph.num_values < 0 ||
                cursor + (size_t)ph.compressed_size > chunk_end) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (ph.page_type == PQ_PAGE_DATA && cd->max_def_level == 1 && ph.def_encoding != PQ_ENC_RLE) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (ph.page_type == PQ_PAGE_DATA_V2 &&
                (ph.rep_len_v2 != 0 || ph.def_len_v2 < 0 || ph.num_nulls_v2 < 0)) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (num_pages == pages_cap) {
                int32_t ncap = pages_cap ? pages_cap * 2 : 512;
                PageDesc *np = (PageDesc *)realloc(pages, (size_t)ncap * sizeof(PageDesc));
                if (!np) { rc = PQ_ERR_OOM; goto cleanup; }
                pages = np;
                pages_cap = ncap;
            }
            PageDesc *pt = &pages[num_pages++];
            pt->col_idx = cd->col_idx;
            pt->dict_idx = dict_idx;
            pt->max_def_level = cd->max_def_level;
            pt->codec = cd->codec;
            pt->page_type = ph.page_type;
            pt->encoding = ph.encoding;
            pt->def_encoding = ph.def_encoding;
            pt->num_values = ph.num_values;
            pt->num_nulls_v2 = ph.num_nulls_v2;
            pt->def_len_v2 = ph.def_len_v2;
            pt->rep_len_v2 = ph.rep_len_v2;
            pt->is_compressed = ph.is_compressed;
            pt->has_crc = ph.has_crc;
            pt->crc = ph.crc;
            pt->file_off = cursor;
            pt->compressed_size = (size_t)ph.compressed_size;
            pt->uncompressed_size = (size_t)ph.uncompressed_size;
            if ((size_t)ph.compressed_size > max_comp_size) max_comp_size = (size_t)ph.compressed_size;
            if ((size_t)ph.uncompressed_size > max_uncomp_size) max_uncomp_size = (size_t)ph.uncompressed_size;
            col_page_counts[cd->col_idx]++;

            cursor += (size_t)ph.compressed_size;
            values_seen += ph.num_values;
        }
        if (values_seen != cd->num_values) { rc = PQ_ERR_CORRUPT; goto cleanup; }
    }

    if (num_pages == 0) { rc = PQ_ERR_UNSUPPORTED; goto cleanup; }

    int32_t workers = num_threads > 0 ? num_threads : 1;
    if (workers > 64) workers = 64;

    /* Phase 1b: Parallel DictionaryPage decode (CRC32 + Snappy + string offsets). */
    if (num_dicts > 0) {
        int32_t d_workers = (num_dicts < workers) ? num_dicts : workers;
        if (d_workers <= 1) {
            uint8_t *d_comp = NULL;
            size_t d_cap = 0;
            for (int32_t d = 0; d < num_dicts; d++) {
                rc = pq_decode_one_dict(fd, &dict_jobs[d], &dicts[dict_jobs[d].dict_idx], &d_comp, &d_cap);
                if (rc != PQ_OK) { free(d_comp); goto cleanup; }
            }
            free(d_comp);
        } else {
            DictWorkerCtx dctx;
            dctx.fd = fd;
            dctx.jobs = dict_jobs;
            dctx.dicts = dicts;
            dctx.num_dicts = num_dicts;
            dctx.next_dict = 0;
            dctx.error_code = PQ_OK;
            pthread_t dtids[64];
            int32_t d_spawned = 0;
            for (int32_t w = 0; w < d_workers - 1; w++) {
                if (pthread_create(&dtids[d_spawned], NULL, pq_dict_worker, &dctx) == 0) d_spawned++;
            }
            pq_dict_worker(&dctx);
            for (int32_t w = 0; w < d_spawned; w++) pthread_join(dtids[w], NULL);
            if (dctx.error_code != PQ_OK) { rc = dctx.error_code; goto cleanup; }
        }
    }

    /* Group page indices per column preserving ascending row order. */
    col_page_starts[0] = 0;
    for (int32_t c = 0; c < num_cols; c++) {
        col_page_starts[c + 1] = col_page_starts[c] + col_page_counts[c];
        col_page_cur[c] = col_page_starts[c];
    }
    sorted_page_ids = (int32_t *)malloc((size_t)num_pages * sizeof(int32_t));
    if (!sorted_page_ids) { rc = PQ_ERR_OOM; goto cleanup; }
    for (int32_t p = 0; p < num_pages; p++) {
        int32_t c = pages[p].col_idx;
        sorted_page_ids[col_page_cur[c]++] = p;
    }

    /* Partition each column's pages into balanced contiguous ChunkJobs (2*workers on >=32 MiB cols for LPT). */
    int32_t max_jobs = 0;
    for (int32_t c = 0; c < num_cols; c++) {
        int32_t p_start = col_page_starts[c];
        int32_t p_end = col_page_starts[c + 1];
        size_t col_bytes = 0;
        for (int32_t i = p_start; i < p_end; i++) col_bytes += pages[sorted_page_ids[i]].uncompressed_size;
        int32_t target_k = (col_bytes >= 32u * 1024u * 1024u && workers > 1) ? (workers * 2) : workers;
        if (target_k > 128) target_k = 128;
        int32_t k = col_page_counts[c] < target_k ? col_page_counts[c] : target_k;
        if (k > 0) max_jobs += k;
    }
    jobs = (ChunkJob *)calloc((size_t)(max_jobs ? max_jobs : 1), sizeof(ChunkJob));
    if (!jobs) { rc = PQ_ERR_OOM; goto cleanup; }

    for (int32_t c = 0; c < num_cols; c++) {
        int32_t p_start = col_page_starts[c];
        int32_t p_end = col_page_starts[c + 1];
        int32_t p_cnt = p_end - p_start;
        if (p_cnt == 0) continue;
        size_t col_bytes = 0;
        for (int32_t i = p_start; i < p_end; i++) col_bytes += pages[sorted_page_ids[i]].uncompressed_size;
        int32_t target_k = (col_bytes >= 32u * 1024u * 1024u && workers > 1) ? (workers * 2) : workers;
        if (target_k > 128) target_k = 128;
        int32_t k = p_cnt < target_k ? p_cnt : target_k;
        size_t rem_bytes = col_bytes;
        int32_t cur = p_start;
        for (int32_t s = 0; s < k && cur < p_end; s++) {
            int32_t begin = cur;
            int64_t rows = 0;
            size_t bytes = 0;
            int32_t rem_slices = k - s - 1;
            size_t target = (rem_bytes + (size_t)(k - s) - 1u) / (size_t)(k - s);
            while (cur < p_end) {
                const PageDesc *pt = &pages[sorted_page_ids[cur]];
                rows += pt->num_values;
                bytes += pt->uncompressed_size;
                cur++;
                if (rem_slices > 0 && bytes >= target && (p_end - cur) >= rem_slices) break;
            }
            if (s == k - 1) {
                while (cur < p_end) {
                    const PageDesc *pt = &pages[sorted_page_ids[cur]];
                    rows += pt->num_values;
                    bytes += pt->uncompressed_size;
                    cur++;
                }
            }
            rem_bytes = (bytes < rem_bytes) ? (rem_bytes - bytes) : 0u;
            ChunkJob *jb = &jobs[num_jobs++];
            jb->col_idx = c;
            jb->is_large = col_wants_large[c] ? 1 : 0;
            jb->page_begin = begin;
            jb->page_end = cur;
            jb->num_rows = rows;
            jb->est_bytes = bytes;
        }
    }

    res->num_out_chunks = num_jobs;
    res->out_chunks = (ParquetOutChunk *)calloc((size_t)num_jobs, sizeof(ParquetOutChunk));
    if (!res->out_chunks) { rc = PQ_ERR_OOM; goto cleanup; }

    /* LPT dispatch order (Shell sort): start largest est_bytes chunks first while preserving out_chunks[jid] order. */
    if (num_jobs > 1 && workers > 1) {
        job_order = (int32_t *)malloc((size_t)num_jobs * sizeof(int32_t));
        if (job_order) {
            for (int32_t i = 0; i < num_jobs; i++) job_order[i] = i;
            static const int32_t gaps[] = {701, 301, 132, 57, 23, 10, 4, 1};
            for (size_t gi = 0; gi < sizeof(gaps) / sizeof(gaps[0]); gi++) {
                int32_t gap = gaps[gi];
                for (int32_t i = gap; i < num_jobs; i++) {
                    int32_t key_id = job_order[i];
                    size_t key_bytes = jobs[key_id].est_bytes;
                    int32_t k = i;
                    while (k >= gap && jobs[job_order[k - gap]].est_bytes < key_bytes) {
                        job_order[k] = job_order[k - gap];
                        k -= gap;
                    }
                    job_order[k] = key_id;
                }
            }
        }
    }

    /* Phase 2: Single-pass parallel pthread decode directly into Arrow chunk buffers. */
    if (workers > num_jobs) workers = num_jobs;
    WorkerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fd = fd;
    ctx.pages = pages;
    ctx.sorted_page_ids = sorted_page_ids;
    ctx.dicts = dicts;
    ctx.jobs = jobs;
    ctx.job_order = job_order;
    ctx.num_jobs = num_jobs;
    ctx.max_comp_size = max_comp_size;
    ctx.max_uncomp_size = max_uncomp_size;
    ctx.out_chunks = res->out_chunks;
    ctx.next_job = 0;
    ctx.error_code = PQ_OK;

    if (workers == 1) {
        pq_chunk_worker(&ctx);
    } else {
        pthread_t tids[64];
        pthread_attr_t attr;
        int has_attr = (pthread_attr_init(&attr) == 0);
        if (has_attr) {
            size_t stack_sz = 512u * 1024u;
#ifdef PTHREAD_STACK_MIN
            if (stack_sz < (size_t)PTHREAD_STACK_MIN) stack_sz = (size_t)PTHREAD_STACK_MIN;
#endif
            (void)pthread_attr_setstacksize(&attr, stack_sz);
        }
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], has_attr ? &attr : NULL, pq_chunk_worker, &ctx) == 0) spawned++;
        }
        if (has_attr) pthread_attr_destroy(&attr);
        pq_chunk_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }

    if (ctx.error_code != PQ_OK) {
        rc = ctx.error_code;
        goto cleanup;
    }

cleanup:
    free(dict_jobs);
    free(job_order);
    free(jobs);
    free(sorted_page_ids);
    free(col_page_counts);
    free(col_page_starts);
    free(col_page_cur);
    free(pages);
    if (dicts) {
        for (int32_t d = 0; d < num_dicts; d++) {
            free(dicts[d].buf);
            free(dicts[d].str_offs);
            free(dicts[d].str_lens);
        }
        free(dicts);
    }
    close(fd);

    if (rc != PQ_OK) {
        if (res->out_chunks) {
            for (int32_t i = 0; i < res->num_out_chunks; i++) {
                free(res->out_chunks[i].data);
                free(res->out_chunks[i].offsets);
                free(res->out_chunks[i].validity);
            }
            free(res->out_chunks);
            res->out_chunks = NULL;
        }
        res->num_out_chunks = 0;
        res->error_code = rc;
    }
    return res;
}
