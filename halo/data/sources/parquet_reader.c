/*
 * 1-pass parallel C99 Parquet BYTE_ARRAY (UTF-8 string) column reader using POSIX pthreads.
 * Decodes SNAPPY and UNCOMPRESSED DataPage v1/v2 pages (PLAIN and DICTIONARY) directly
 * into 64-byte-aligned Arrow string/large_string chunk buffers with zero second-pass copy;
 * returns an error code on any unsupported encoding or layout so Python falls back to PyArrow.
 */

#include "parquet_pages.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) { res->error_code = PQ_ERR_IO; return res; }
    (void)posix_madvise(mapped, file_size, POSIX_MADV_WILLNEED);
    const uint8_t *file_base = (const uint8_t *)mapped;

    DictTable *dicts = NULL;
    int32_t num_dicts = 0;
    PageDesc *pages = NULL;
    int32_t num_pages = 0, pages_cap = 0;
    int32_t *col_page_counts = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *col_page_starts = (int32_t *)calloc((size_t)(num_cols + 1), sizeof(int32_t));
    int32_t *col_page_cur = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *sorted_page_ids = NULL;
    ChunkJob *jobs = NULL;
    int32_t num_jobs = 0;
    size_t max_uncomp_size = 0;
    int32_t rc = PQ_OK;

    if (!col_page_counts || !col_page_starts || !col_page_cur) { rc = PQ_ERR_OOM; goto cleanup; }

    int32_t max_dicts = 0;
    for (int32_t i = 0; i < num_chunks; i++) if (chunks[i].has_dict) max_dicts++;
    if (max_dicts > 0) {
        dicts = (DictTable *)calloc((size_t)max_dicts, sizeof(DictTable));
        if (!dicts) { rc = PQ_ERR_OOM; goto cleanup; }
    }

    /* Phase 1: Serial Thrift PageHeader scan + DictionaryPage decode. */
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
            if (pq_parse_page_header(file_base, file_size, &dpos, &dh) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            if (dh.page_type != PQ_PAGE_DICTIONARY ||
                (dh.encoding != PQ_ENC_PLAIN && dh.encoding != PQ_ENC_PLAIN_DICTIONARY) ||
                dh.compressed_size < 0 || dh.uncompressed_size < 0 || dh.num_values < 0 ||
                dpos + (size_t)dh.compressed_size > file_size) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (dh.has_crc) {
                uint32_t actual = pq_crc32_ieee(file_base + dpos, (size_t)dh.compressed_size);
                if ((int32_t)actual != dh.crc) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            }
            dict_idx = num_dicts++;
            DictTable *dt = &dicts[dict_idx];
            dt->num_values = dh.num_values;
            dt->buf = (uint8_t *)malloc(dh.uncompressed_size ? (size_t)dh.uncompressed_size : 1u);
            dt->str_offs = (uint32_t *)malloc((size_t)(dh.num_values ? dh.num_values : 1) * sizeof(uint32_t));
            dt->str_lens = (uint32_t *)malloc((size_t)(dh.num_values ? dh.num_values : 1) * sizeof(uint32_t));
            if (!dt->buf || !dt->str_offs || !dt->str_lens) { rc = PQ_ERR_OOM; goto cleanup; }

            if (cd->codec == PQ_CODEC_SNAPPY) {
                if (pq_snappy_decompress(
                        file_base + dpos, (size_t)dh.compressed_size, dt->buf, (size_t)dh.uncompressed_size
                    ) != 0) {
                    rc = PQ_ERR_CORRUPT;
                    goto cleanup;
                }
            } else {
                if (dh.compressed_size != dh.uncompressed_size) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                if (dh.uncompressed_size > 0) memcpy(dt->buf, file_base + dpos, (size_t)dh.uncompressed_size);
            }

            size_t p = 0;
            size_t ulen = (size_t)dh.uncompressed_size;
            for (int32_t di = 0; di < dh.num_values; di++) {
                if (ulen - p < 4u) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                uint32_t slen = pq_read_le32(dt->buf + p);
                p += 4u;
                if (slen > ulen - p) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                dt->str_offs[di] = (uint32_t)p;
                dt->str_lens[di] = slen;
                p += slen;
            }
        }

        size_t cursor = (size_t)cd->data_offset;
        size_t chunk_end = (size_t)cd->chunk_end;
        int64_t values_seen = 0;
        while (values_seen < cd->num_values && cursor < chunk_end) {
            ParsedPageHeader ph;
            if (pq_parse_page_header(file_base, chunk_end, &cursor, &ph) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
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
            if ((size_t)ph.uncompressed_size > max_uncomp_size) max_uncomp_size = (size_t)ph.uncompressed_size;
            col_page_counts[cd->col_idx]++;

            cursor += (size_t)ph.compressed_size;
            values_seen += ph.num_values;
        }
        if (values_seen != cd->num_values) { rc = PQ_ERR_CORRUPT; goto cleanup; }
    }

    if (num_pages == 0) { rc = PQ_ERR_UNSUPPORTED; goto cleanup; }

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

    /* Partition each column's pages into balanced contiguous ChunkJobs (<= workers chunks per column). */
    int32_t workers = num_threads > 0 ? num_threads : 1;
    if (workers > 64) workers = 64;
    int32_t max_jobs = 0;
    for (int32_t c = 0; c < num_cols; c++) {
        int32_t k = col_page_counts[c] < workers ? col_page_counts[c] : workers;
        if (k > 0) max_jobs += k;
    }
    jobs = (ChunkJob *)calloc((size_t)(max_jobs ? max_jobs : 1), sizeof(ChunkJob));
    if (!jobs) { rc = PQ_ERR_OOM; goto cleanup; }

    for (int32_t c = 0; c < num_cols; c++) {
        int32_t p_start = col_page_starts[c];
        int32_t p_end = col_page_starts[c + 1];
        int32_t p_cnt = p_end - p_start;
        if (p_cnt == 0) continue;
        int32_t k = p_cnt < workers ? p_cnt : workers;
        size_t col_bytes = 0;
        for (int32_t i = p_start; i < p_end; i++) col_bytes += pages[sorted_page_ids[i]].uncompressed_size;
        size_t target = (col_bytes + (size_t)k - 1u) / (size_t)k;

        int32_t cur = p_start;
        for (int32_t s = 0; s < k && cur < p_end; s++) {
            int32_t begin = cur;
            int64_t rows = 0;
            size_t bytes = 0;
            int32_t rem_slices = k - s - 1;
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

    /* Phase 2: Single-pass parallel pthread decode directly into Arrow chunk buffers. */
    if (workers > num_jobs) workers = num_jobs;
    WorkerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.file_base = file_base;
    ctx.pages = pages;
    ctx.sorted_page_ids = sorted_page_ids;
    ctx.dicts = dicts;
    ctx.jobs = jobs;
    ctx.num_jobs = num_jobs;
    ctx.max_uncomp_size = max_uncomp_size;
    ctx.out_chunks = res->out_chunks;
    ctx.next_job = 0;
    ctx.error_code = PQ_OK;

    if (workers == 1) {
        pq_chunk_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, pq_chunk_worker, &ctx) == 0) spawned++;
        }
        pq_chunk_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }

    if (ctx.error_code != PQ_OK) {
        rc = ctx.error_code;
        goto cleanup;
    }

cleanup:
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
    munmap(mapped, file_size);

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
