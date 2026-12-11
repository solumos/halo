/*
 * Multi-threaded C99 chat token ID finalizer.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_types.h"

/* ---------------------- Chat finalize & completion-only labels ------------ */

int32_t bpe_finalize_chat_ids(
    const int32_t *in_ids, const int32_t *in_offs, int32_t num_rows,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t *out_ids, int32_t *out_offs
) {
    int64_t w = 0;
    int32_t kept = 0;
    out_offs[0] = 0;
    int32_t add_bos = (bos_id >= 0) ? 1 : 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offs[i];
        int32_t s1 = in_offs[i + 1];
        int32_t rlen = s1 - s0;
        int32_t closer = (row_closer_id != NULL) ? row_closer_id[i] : -1;
        int32_t add_close = (closer >= 0) ? 1 : 0;
        int64_t flen = (int64_t)rlen + (int64_t)add_bos + (int64_t)add_close;
        if (flen <= 0 || flen > (int64_t)max_length) continue;
        if (w + flen > INT32_MAX - 16) return -1;
        if (add_bos) out_ids[w++] = bos_id;
        if (rlen > 0) {
            memcpy(out_ids + w, in_ids + s0, (size_t)rlen * sizeof(int32_t));
            w += rlen;
        }
        if (add_close) out_ids[w++] = closer;
        kept++;
        out_offs[kept] = (int32_t)w;
    }
    return kept;
}

int32_t bpe_plan_chat_ids_chunks(
    const int32_t * const *chunk_offs, const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t *out_kept_rows, int64_t *out_kept_toks
) {
    int64_t total_rows_64 = 0;
    for (int32_t c = 0; c < num_chunks; c++) total_rows_64 += chunk_rows[c];
    if (total_rows_64 > INT32_MAX) return -1;
    int32_t kept = 0;
    int64_t toks = 0;
    int32_t add_bos = (bos_id >= 0) ? 1 : 0;
    int32_t g_row = 0;
    for (int32_t c = 0; c < num_chunks; c++) {
        const int32_t *offs = chunk_offs[c];
        int32_t nr = chunk_rows[c];
        for (int32_t i = 0; i < nr; i++, g_row++) {
            int32_t rlen = offs[i + 1] - offs[i];
            int32_t closer = (row_closer_id != NULL) ? row_closer_id[g_row] : -1;
            int64_t flen = (int64_t)rlen + (int64_t)add_bos + (closer >= 0 ? 1 : 0);
            if (flen <= 0 || flen > (int64_t)max_length) continue;
            if (toks + flen > INT32_MAX - 16) return -1;
            toks += flen;
            kept++;
        }
    }
    *out_kept_rows = kept;
    *out_kept_toks = toks;
    return 0;
}

typedef struct {
    const int32_t * const *chunk_ids;
    const int32_t * const *chunk_offs;
    const int32_t *chunk_rows;
    int32_t num_chunks;
    int32_t bos_id;
    const int32_t *row_closer_id;
    int32_t max_length;
    int32_t *out_ids;
    int32_t *out_offs;
    int32_t start_chunk;
    int32_t start_local;
    int32_t g_row_start;
    int32_t num_rows;
    int32_t out_row_base;
    int64_t out_tok_base;
} ChatFinalizeTask;

static void *chat_finalize_chunks_worker(void *arg) {
    ChatFinalizeTask *t = (ChatFinalizeTask *)arg;
    int32_t add_bos = (t->bos_id >= 0) ? 1 : 0;
    int32_t c = t->start_chunk;
    int32_t local = t->start_local;
    int32_t g_row = t->g_row_start;
    int32_t rem = t->num_rows;
    int32_t kept = t->out_row_base;
    int64_t w = t->out_tok_base;
    int32_t *out_ids = t->out_ids;
    int32_t *out_offs = t->out_offs;
    const int32_t *row_closer_id = t->row_closer_id;
    int32_t max_length = t->max_length;
    int32_t bos_id = t->bos_id;

    while (rem > 0 && c < t->num_chunks) {
        int32_t avail = t->chunk_rows[c] - local;
        if (avail <= 0) {
            c++;
            local = 0;
            continue;
        }
        int32_t take = (rem < avail) ? rem : avail;
        const int32_t *ids = t->chunk_ids[c];
        const int32_t *offs = t->chunk_offs[c];
        for (int32_t k = 0; k < take; k++, local++, g_row++) {
            int32_t s0 = offs[local];
            int32_t s1 = offs[local + 1];
            int32_t rlen = s1 - s0;
            int32_t closer = (row_closer_id != NULL) ? row_closer_id[g_row] : -1;
            int32_t add_close = (closer >= 0) ? 1 : 0;
            int64_t flen = (int64_t)rlen + (int64_t)add_bos + (int64_t)add_close;
            if (flen <= 0 || flen > (int64_t)max_length) continue;
            if (add_bos) out_ids[w++] = bos_id;
            if (rlen > 0) {
                memcpy(out_ids + w, ids + s0, (size_t)rlen * sizeof(int32_t));
                w += rlen;
            }
            if (add_close) out_ids[w++] = closer;
            kept++;
            out_offs[kept] = (int32_t)w;
        }
        rem -= take;
        if (local >= t->chunk_rows[c]) {
            c++;
            local = 0;
        }
    }
    return NULL;
}

int32_t bpe_fill_chat_ids_chunks_mt(
    const int32_t * const *chunk_ids, const int32_t * const *chunk_offs,
    const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t num_threads, int32_t *out_ids, int32_t *out_offs
) {
    out_offs[0] = 0;
    if (num_chunks <= 0) return 0;
    int64_t total_rows_64 = 0;
    for (int32_t c = 0; c < num_chunks; c++) total_rows_64 += chunk_rows[c];
    if (total_rows_64 <= 0 || total_rows_64 > INT32_MAX) return (total_rows_64 <= 0) ? 0 : -1;
    int32_t total_rows = (int32_t)total_rows_64;

    int32_t threads = (num_threads > 1) ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (total_rows < 2048) threads = 1;
    if (threads > total_rows) threads = total_rows;

    ChatFinalizeTask tasks[16];
    pthread_t tids[16];
    int32_t add_bos = (bos_id >= 0) ? 1 : 0;
    int32_t cur_c = 0;
    int32_t cur_local = 0;
    int32_t cur_g = 0;
    int32_t cur_kept = 0;
    int64_t cur_toks = 0;

    for (int32_t t = 0; t < threads; t++) {
        int32_t r0 = (int32_t)(((int64_t)total_rows * t) / threads);
        int32_t r1 = (int32_t)(((int64_t)total_rows * (t + 1)) / threads);
        while (cur_c < num_chunks && cur_local >= chunk_rows[cur_c]) {
            cur_c++;
            cur_local = 0;
        }
        tasks[t].chunk_ids = chunk_ids;
        tasks[t].chunk_offs = chunk_offs;
        tasks[t].chunk_rows = chunk_rows;
        tasks[t].num_chunks = num_chunks;
        tasks[t].bos_id = bos_id;
        tasks[t].row_closer_id = row_closer_id;
        tasks[t].max_length = max_length;
        tasks[t].out_ids = out_ids;
        tasks[t].out_offs = out_offs;
        tasks[t].start_chunk = cur_c;
        tasks[t].start_local = cur_local;
        tasks[t].g_row_start = r0;
        tasks[t].num_rows = r1 - r0;
        tasks[t].out_row_base = cur_kept;
        tasks[t].out_tok_base = cur_toks;

        int32_t rem = r1 - r0;
        while (rem > 0 && cur_c < num_chunks) {
            int32_t avail = chunk_rows[cur_c] - cur_local;
            if (avail <= 0) {
                cur_c++;
                cur_local = 0;
                continue;
            }
            int32_t take = (rem < avail) ? rem : avail;
            const int32_t *offs = chunk_offs[cur_c];
            for (int32_t k = 0; k < take; k++, cur_local++, cur_g++) {
                int32_t rlen = offs[cur_local + 1] - offs[cur_local];
                int32_t closer = (row_closer_id != NULL) ? row_closer_id[cur_g] : -1;
                int64_t flen = (int64_t)rlen + (int64_t)add_bos + (closer >= 0 ? 1 : 0);
                if (flen <= 0 || flen > (int64_t)max_length) continue;
                if (cur_toks + flen > INT32_MAX - 16) return -1;
                cur_toks += flen;
                cur_kept++;
            }
            rem -= take;
            if (cur_local >= chunk_rows[cur_c]) {
                cur_c++;
                cur_local = 0;
            }
        }
    }

    if (threads == 1) {
        chat_finalize_chunks_worker(&tasks[0]);
        return cur_kept;
    }

    int32_t spawned = 0;
    for (int32_t t = 1; t < threads; t++) {
        if (pthread_create(&tids[spawned], NULL, chat_finalize_chunks_worker, &tasks[t]) == 0) spawned++;
        else chat_finalize_chunks_worker(&tasks[t]);
    }
    chat_finalize_chunks_worker(&tasks[0]);
    for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    return cur_kept;
}

