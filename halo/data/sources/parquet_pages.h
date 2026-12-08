/*
 * Shared internal data structures and page-decode worker prototype for parquet_reader.c
 * and parquet_pages.c.
 */
#ifndef HALO_PARQUET_PAGES_H
#define HALO_PARQUET_PAGES_H

#include "parquet_thrift.h"

#include <errno.h>
#include <limits.h>
#include <unistd.h>

/* Parquet Thrift enums. */
#define PQ_CODEC_UNCOMPRESSED 0
#define PQ_CODEC_SNAPPY       1

#define PQ_PAGE_DATA          0
#define PQ_PAGE_INDEX         1
#define PQ_PAGE_DICTIONARY    2
#define PQ_PAGE_DATA_V2       3

#define PQ_ENC_PLAIN            0
#define PQ_ENC_PLAIN_DICTIONARY 2
#define PQ_ENC_RLE              3
#define PQ_ENC_RLE_DICTIONARY   8

typedef struct {
    int32_t col_idx;
    int32_t max_def_level;
    int32_t codec;
    int32_t has_dict;
    int64_t dict_offset;
    int64_t data_offset;
    int64_t chunk_end;
    int64_t num_values;
    int64_t row_start;
} ParquetChunkDesc;

typedef struct {
    int32_t  col_idx;
    int32_t  is_large;
    int64_t  num_rows;
    int64_t  total_bytes;
    int64_t  null_count;
    uint8_t *data;
    void    *offsets;
    uint8_t *validity;
} ParquetOutChunk;

typedef struct {
    int32_t          num_cols;
    int64_t          num_rows;
    int32_t          num_out_chunks;
    ParquetOutChunk *out_chunks;
    int32_t          error_code;
} ParquetReadResult;

typedef struct {
    uint8_t  *buf;
    uint32_t *str_offs;
    uint32_t *str_lens;
    int32_t   num_values;
} DictTable;

typedef struct {
    int32_t col_idx;
    int32_t dict_idx;
    int32_t max_def_level;
    int32_t codec;
    int32_t page_type;
    int32_t encoding;
    int32_t def_encoding;
    int32_t num_values;
    int32_t num_nulls_v2;
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int32_t is_compressed;
    int32_t has_crc;
    int32_t crc;
    size_t  file_off;
    size_t  compressed_size;
    size_t  uncompressed_size;
} PageDesc;

typedef struct {
    int32_t col_idx;
    int32_t is_large;
    int32_t page_begin; /* slice into sorted_page_ids */
    int32_t page_end;
    int64_t num_rows;
    size_t  est_bytes;
} ChunkJob;

typedef struct {
    int               fd;
    const PageDesc   *pages;
    const int32_t    *sorted_page_ids;
    const DictTable  *dicts;
    const ChunkJob   *jobs;
    const int32_t    *job_order;
    int32_t           num_jobs;
    size_t            max_comp_size;
    size_t            max_uncomp_size;
    ParquetOutChunk  *out_chunks;
    int32_t           next_job;
    int32_t           error_code;
} WorkerCtx;

static inline int pq_pread_full(int fd, uint8_t *dst, size_t len, size_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(off + done));
        if (n > 0) {
            done += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return -1;
        }
    }
    return 0;
}

static inline uint32_t pq_read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

void *pq_chunk_worker(void *arg);

#endif
