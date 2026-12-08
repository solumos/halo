/*
 * Parquet page decoder and pthread chunk worker (Snappy & CRC32 live in parquet_decode.c; RLE in parquet_rle.c).
 */
#define _DEFAULT_SOURCE
#include "parquet_pages.h"
#include <sys/mman.h>

static void *aligned_alloc_arrow(size_t nbytes) {
    void *ptr = NULL;
    size_t alloc_sz = nbytes ? nbytes : 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    size_t align = (alloc_sz >= (2u << 20)) ? (2u << 20) : 64u;
    if (posix_memalign(&ptr, align, alloc_sz) != 0) return NULL;
    if (alloc_sz >= (2u << 20)) (void)madvise(ptr, alloc_sz, MADV_HUGEPAGE);
#else
    if (posix_memalign(&ptr, 64u, alloc_sz) != 0) return NULL;
#endif
    return ptr;
}

static int ensure_chunk_data_cap(uint8_t **buf, size_t *cap, size_t used, size_t extra) {
    if (used + extra <= *cap) return PQ_OK;
    size_t ncap = (*cap) ? (*cap) * 2u : 4096u;
    while (ncap < used + extra) {
        if (ncap > (SIZE_MAX >> 1)) { ncap = used + extra; break; }
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)aligned_alloc_arrow(ncap);
    if (!nb) return PQ_ERR_OOM;
    if (used > 0) memcpy(nb, *buf, used);
    free(*buf);
    *buf = nb;
    *cap = ncap;
    return PQ_OK;
}

static void write_validity_bits_local(uint8_t *dst_bm, int64_t r0, int64_t num_values, const uint8_t *src_bm) {
    if (num_values <= 0) return;
    if (src_bm == NULL) {
        int64_t bp = r0;
        int64_t rem = num_values;
        while (rem > 0 && (bp & 7) != 0) {
            dst_bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
            bp++;
            rem--;
        }
        if (rem >= 8) {
            int64_t full = rem >> 3;
            memset(dst_bm + (bp >> 3), 0xFF, (size_t)full);
            bp += full << 3;
            rem -= full << 3;
        }
        while (rem > 0) {
            dst_bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
            bp++;
            rem--;
        }
        return;
    }
    if ((r0 & 7) == 0) {
        int64_t full = num_values >> 3;
        if (full > 0) memcpy(dst_bm + (r0 >> 3), src_bm, (size_t)full);
        int64_t tail = num_values & 7;
        if (tail > 0) {
            dst_bm[(r0 >> 3) + full] |= (uint8_t)(src_bm[full] & ((1u << tail) - 1u));
        }
        return;
    }
    for (int64_t i = 0; i < num_values; i++) {
        if ((src_bm[i >> 3] >> (i & 7)) & 1u) {
            int64_t db = r0 + i;
            dst_bm[db >> 3] |= (uint8_t)(1u << (db & 7));
        }
    }
}

static int decode_chunk_job(const WorkerCtx *ctx, int32_t jid, uint8_t *comp_buf, uint8_t *scratch) {
    const ChunkJob *job = &ctx->jobs[jid];
    ParquetOutChunk *out = &ctx->out_chunks[jid];
    out->col_idx = job->col_idx;
    out->is_large = job->is_large;
    out->num_rows = job->num_rows;
    out->total_bytes = 0;
    out->null_count = 0;

    size_t data_cap = job->est_bytes ? job->est_bytes : 64u;
    uint8_t *data = (uint8_t *)aligned_alloc_arrow(data_cap);
    size_t off_elem = job->is_large ? sizeof(int64_t) : sizeof(int32_t);
    void *offsets = aligned_alloc_arrow((size_t)(job->num_rows + 1) * off_elem);
    if (!data || !offsets) {
        free(data);
        free(offsets);
        return PQ_ERR_OOM;
    }
    uint8_t *validity = NULL;
    size_t bm_bytes = ((size_t)job->num_rows + 7u) / 8u;

    int32_t *offs32 = job->is_large ? NULL : (int32_t *)offsets;
    int64_t *offs64 = job->is_large ? (int64_t *)offsets : NULL;
    size_t write_off = 0;
    int64_t row_cur = 0;
    int64_t total_nulls = 0;
    uint32_t *dict_idx_buf = NULL;
    int32_t dict_idx_cap = 0;
    int rc = PQ_OK;

    for (int32_t pi = job->page_begin; pi < job->page_end; pi++) {
        const PageDesc *pt = &ctx->pages[ctx->sorted_page_ids[pi]];
        uint8_t *read_dst = comp_buf;
        if (pt->page_type == PQ_PAGE_DATA && pt->codec == PQ_CODEC_UNCOMPRESSED) {
            if (pt->compressed_size != pt->uncompressed_size) { rc = PQ_ERR_CORRUPT; goto fail; }
            read_dst = scratch;
        }
        if (pt->compressed_size > 0 && pq_pread_full(ctx->fd, read_dst, pt->compressed_size, pt->file_off) != 0) {
            rc = PQ_ERR_IO;
            goto fail;
        }
        const uint8_t *raw = read_dst;
        if (pt->has_crc) {
            uint32_t actual = pq_crc32_ieee(raw, pt->compressed_size);
            if ((int32_t)actual != pt->crc) { rc = PQ_ERR_CORRUPT; goto fail; }
        }

        const uint8_t *vsrc = NULL;
        size_t vlen = 0;
        uint8_t *page_val = NULL;
        int32_t page_nulls = 0;

        if (pt->page_type == PQ_PAGE_DATA) {
            const uint8_t *payload = raw;
            if (pt->codec == PQ_CODEC_SNAPPY) {
                if (pq_snappy_decompress(raw, pt->compressed_size, scratch, pt->uncompressed_size) != 0) {
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                payload = scratch;
            } else if (pt->compressed_size != pt->uncompressed_size) {
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            size_t off = 0;
            if (pt->max_def_level == 1) {
                if (pt->def_encoding != PQ_ENC_RLE) { rc = PQ_ERR_UNSUPPORTED; goto fail; }
                if (pt->uncompressed_size < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                uint32_t rle_len = pq_read_le32(payload);
                off = 4u;
                if ((size_t)rle_len > pt->uncompressed_size - off) { rc = PQ_ERR_CORRUPT; goto fail; }
                rc = pq_decode_def_levels_bit1(payload + off, rle_len, pt->num_values, &page_val, &page_nulls);
                if (rc != PQ_OK) goto fail;
                off += rle_len;
            }
            vsrc = payload + off;
            vlen = pt->uncompressed_size - off;
        } else {
            if (pt->rep_len_v2 != 0) { rc = PQ_ERR_UNSUPPORTED; goto fail; }
            size_t levels_len = (size_t)pt->def_len_v2;
            if (levels_len > pt->compressed_size || levels_len > pt->uncompressed_size) {
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            if (pt->max_def_level == 1 && levels_len > 0) {
                rc = pq_decode_def_levels_bit1(raw, levels_len, pt->num_values, &page_val, &page_nulls);
                if (rc != PQ_OK) goto fail;
            }
            if (pt->max_def_level == 1 && page_nulls != pt->num_nulls_v2) {
                free(page_val);
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            const uint8_t *comp_vals = raw + levels_len;
            size_t comp_vlen = pt->compressed_size - levels_len;
            size_t uncomp_vlen = pt->uncompressed_size - levels_len;
            if (uncomp_vlen == 0) {
                vsrc = comp_vals;
                vlen = 0;
            } else if (pt->codec == PQ_CODEC_SNAPPY && pt->is_compressed) {
                if (pq_snappy_decompress(comp_vals, comp_vlen, scratch, uncomp_vlen) != 0) {
                    free(page_val);
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                vsrc = scratch;
                vlen = uncomp_vlen;
            } else {
                if (comp_vlen != uncomp_vlen) {
                    free(page_val);
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                vsrc = comp_vals;
                vlen = uncomp_vlen;
            }
        }

        if (page_nulls > 0 && validity == NULL) {
            validity = (uint8_t *)aligned_alloc_arrow(bm_bytes);
            if (!validity) { free(page_val); rc = PQ_ERR_OOM; goto fail; }
            memset(validity, 0, bm_bytes);
            if (row_cur > 0) write_validity_bits_local(validity, 0, row_cur, NULL);
        }
        if (validity != NULL) {
            write_validity_bits_local(validity, row_cur, pt->num_values, page_val);
        }
        total_nulls += (int64_t)page_nulls;

        int32_t nv = pt->num_values;
        if (pt->encoding == PQ_ENC_PLAIN) {
            if (ensure_chunk_data_cap(&data, &data_cap, write_off, vlen) != PQ_OK) {
                free(page_val);
                rc = PQ_ERR_OOM;
                goto fail;
            }
            size_t pos = 0;
            if (page_val == NULL) {
                if (job->is_large) {
                    for (int32_t i = 0; i < nv; i++) {
                        if (vlen - pos < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                        uint32_t slen = pq_read_le32(vsrc + pos);
                        pos += 4u;
                        if (slen > vlen - pos) { rc = PQ_ERR_CORRUPT; goto fail; }
                        offs64[row_cur + i] = (int64_t)write_off;
                        if (slen > 0) {
                            memcpy(data + write_off, vsrc + pos, slen);
                            write_off += slen;
                            pos += slen;
                        }
                    }
                } else if (write_off <= (size_t)INT32_MAX && vlen <= (size_t)INT32_MAX - write_off) {
                    for (int32_t i = 0; i < nv; i++) {
                        if (vlen - pos < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                        uint32_t slen = pq_read_le32(vsrc + pos);
                        pos += 4u;
                        if (slen > vlen - pos) { rc = PQ_ERR_CORRUPT; goto fail; }
                        offs32[row_cur + i] = (int32_t)write_off;
                        if (slen > 0) {
                            memcpy(data + write_off, vsrc + pos, slen);
                            write_off += slen;
                            pos += slen;
                        }
                    }
                } else {
                    for (int32_t i = 0; i < nv; i++) {
                        if (vlen - pos < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                        uint32_t slen = pq_read_le32(vsrc + pos);
                        pos += 4u;
                        if (slen > vlen - pos) { rc = PQ_ERR_CORRUPT; goto fail; }
                        if (write_off + slen > (size_t)INT32_MAX) { rc = PQ_ERR_OVERFLOW; goto fail; }
                        offs32[row_cur + i] = (int32_t)write_off;
                        if (slen > 0) {
                            memcpy(data + write_off, vsrc + pos, slen);
                            write_off += slen;
                            pos += slen;
                        }
                    }
                }
            } else {
                for (int32_t i = 0; i < nv; i++) {
                    if (job->is_large) offs64[row_cur + i] = (int64_t)write_off;
                    else offs32[row_cur + i] = (int32_t)write_off;
                    if (((page_val[i >> 3] >> (i & 7)) & 1u) == 0u) continue;
                    if (vlen - pos < 4u) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
                    uint32_t slen = pq_read_le32(vsrc + pos);
                    pos += 4u;
                    if (slen > vlen - pos) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
                    if (!job->is_large && write_off + slen > (size_t)INT32_MAX) {
                        free(page_val);
                        rc = PQ_ERR_OVERFLOW;
                        goto fail;
                    }
                    if (slen > 0) {
                        memcpy(data + write_off, vsrc + pos, slen);
                        write_off += slen;
                        pos += slen;
                    }
                }
            }
        } else if (pt->encoding == PQ_ENC_RLE_DICTIONARY || pt->encoding == PQ_ENC_PLAIN_DICTIONARY) {
            if (pt->dict_idx < 0) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
            const DictTable *dt = &ctx->dicts[pt->dict_idx];
            int32_t num_present = nv - page_nulls;
            if (num_present > dict_idx_cap) {
                uint32_t *nb = (uint32_t *)realloc(dict_idx_buf, (size_t)num_present * sizeof(uint32_t));
                if (!nb) { free(page_val); rc = PQ_ERR_OOM; goto fail; }
                dict_idx_buf = nb;
                dict_idx_cap = num_present;
            }
            rc = pq_decode_rle_indices(vsrc, vlen, num_present, dt->num_values, dict_idx_buf);
            if (rc != PQ_OK) { free(page_val); goto fail; }

            size_t page_utf8 = 0;
            for (int32_t i = 0; i < num_present; i++) page_utf8 += dt->str_lens[dict_idx_buf[i]];
            if (!job->is_large && write_off + page_utf8 > (size_t)INT32_MAX) {
                free(page_val);
                rc = PQ_ERR_OVERFLOW;
                goto fail;
            }
            if (ensure_chunk_data_cap(&data, &data_cap, write_off, page_utf8) != PQ_OK) {
                free(page_val);
                rc = PQ_ERR_OOM;
                goto fail;
            }

            int32_t pidx = 0;
            for (int32_t i = 0; i < nv; i++) {
                if (job->is_large) offs64[row_cur + i] = (int64_t)write_off;
                else offs32[row_cur + i] = (int32_t)write_off;
                if (page_val != NULL && ((page_val[i >> 3] >> (i & 7)) & 1u) == 0u) continue;
                uint32_t di = dict_idx_buf[pidx++];
                uint32_t slen = dt->str_lens[di];
                if (slen > 0) {
                    memcpy(data + write_off, dt->buf + dt->str_offs[di], slen);
                    write_off += slen;
                }
            }
        } else {
            free(page_val);
            rc = PQ_ERR_UNSUPPORTED;
            goto fail;
        }

        free(page_val);
        row_cur += nv;
    }

    if (job->is_large) offs64[job->num_rows] = (int64_t)write_off;
    else offs32[job->num_rows] = (int32_t)write_off;

    free(dict_idx_buf);
    out->total_bytes = (int64_t)write_off;
    out->null_count = total_nulls;
    out->data = data;
    out->offsets = offsets;
    out->validity = validity;
    return PQ_OK;

fail:
    free(dict_idx_buf);
    free(data);
    free(offsets);
    free(validity);
    return rc;
}

void *pq_chunk_worker(void *arg) {
    WorkerCtx *ctx = (WorkerCtx *)arg;
    size_t ucap = ctx->max_uncomp_size ? ctx->max_uncomp_size : 1u;
    size_t ccap = ctx->max_comp_size ? ctx->max_comp_size : 1u;
    uint8_t *scratch = (uint8_t *)malloc(ucap);
    uint8_t *comp_buf = (uint8_t *)malloc(ccap);
    if (!scratch || !comp_buf) {
        free(scratch);
        free(comp_buf);
        int32_t expected = PQ_OK;
        __atomic_compare_exchange_n(&ctx->error_code, &expected, PQ_ERR_OOM, 0,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_ACQUIRE) != PQ_OK) break;
        int32_t slot = __atomic_fetch_add(&ctx->next_job, 1, __ATOMIC_RELAXED);
        if (slot >= ctx->num_jobs) break;
        int32_t j = ctx->job_order ? ctx->job_order[slot] : slot;
        int rc = decode_chunk_job(ctx, j, comp_buf, scratch);
        if (rc != PQ_OK) {
            int32_t expected = PQ_OK;
            __atomic_compare_exchange_n(&ctx->error_code, &expected, rc, 0,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            break;
        }
    }

    free(comp_buf);
    free(scratch);
    return NULL;
}
