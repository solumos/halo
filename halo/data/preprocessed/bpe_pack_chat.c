/*
 * Lazy-compiled C99 multi-column BFD packer and chat completion-label builders.
 * Isolated from bpe_pack.c so raw-text tokenization never pays compile latency for chat helpers.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_bfd.h"

void bpe_multi_packed_result_free(BpeMultiPackedResult *res) {
    if (!res) return;
    if (res->col_data) {
        for (int32_t c = 0; c < res->num_cols; c++) free(res->col_data[c]);
        free(res->col_data);
    }
    free(res->offsets);
    free(res->seq_lengths);
    free(res->seq_offsets);
    free(res);
}

BpeMultiPackedResult *bpe_pack_bfd_columns(
    const uint8_t * const *col_vals,
    const int32_t *col_elem_bytes,
    int32_t num_cols,
    const int32_t *in_offsets,
    int64_t arr_offset,
    int32_t num_rows,
    int32_t seq_length,
    int32_t split_overflow
) {
    if (num_cols <= 0 || seq_length <= 0 || num_rows < 0) return NULL;
    for (int32_t c = 0; c < num_cols; c++) {
        int32_t eb = col_elem_bytes[c];
        if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return NULL;
    }

    BpeMultiPackedResult *res = (BpeMultiPackedResult *)calloc(1, sizeof(BpeMultiPackedResult));
    if (!res) return NULL;
    res->num_cols = num_cols;

    BfdScratch sc = {0};
    BfdPlan plan;
    if (bfd_plan_bins(in_offsets, arr_offset, num_rows, seq_length, split_overflow, &sc, &plan) != 0) {
        bfd_scratch_free_inline(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    if (plan.num_frags == 0) {
        bfd_scratch_free_inline(&sc);
        res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->col_data || !res->offsets || !res->seq_offsets) {
            bpe_multi_packed_result_free(res);
            return NULL;
        }
        return res;
    }

    res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
    res->offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)plan.num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(plan.num_bins + 1) * sizeof(int32_t));
    if (!res->col_data || !res->offsets || !res->seq_lengths || !res->seq_offsets) {
        bfd_scratch_free_inline(&sc);
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    for (int32_t c = 0; c < num_cols; c++) {
        size_t nbytes = (size_t)plan.total_ids * (size_t)col_elem_bytes[c];
        res->col_data[c] = (uint8_t *)malloc(nbytes ? nbytes : 1u);
        if (!res->col_data[c]) {
            bfd_scratch_free_inline(&sc);
            bpe_multi_packed_result_free(res);
            return NULL;
        }
    }

    int32_t id_w = 0, sq_w = 0;
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;
    for (int32_t b = 0; b < plan.num_bins; b++) {
        for (int32_t f = sc.bin_doc_head[b]; f >= 0; f = sc.frag_next[f]) {
            int32_t flen = sc.frag_len[f];
            int32_t fstart = sc.frag_start[f];
            for (int32_t c = 0; c < num_cols; c++) {
                size_t eb = (size_t)col_elem_bytes[c];
                memcpy(res->col_data[c] + (size_t)id_w * eb, col_vals[c] + (size_t)fstart * eb, (size_t)flen * eb);
            }
            id_w += flen;
            res->seq_lengths[sq_w++] = flen;
        }
        res->offsets[b + 1] = id_w;
        res->seq_offsets[b + 1] = sq_w;
    }
    res->num_ids = (int64_t)id_w;
    res->num_frags = sq_w;
    res->num_bins = plan.num_bins;
    bfd_scratch_free_inline(&sc);
    return res;
}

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

/* --------------- Direct Multi-Chunk C99 BFD Pack for Chat --------------- */

typedef struct {
    int32_t chunk;
    int32_t tok_start;
    int32_t tok_len;
    int32_t closer;
} KeptChatRow;

typedef struct {
    int32_t row_base;
    int32_t num_rows;
    int32_t num_bins;
    int32_t total_ids;
    int32_t out_bin_base;
    int32_t out_frag_base;
    int32_t out_id_base;
} ChatPackBatchMeta;

typedef struct {
    const int32_t * const *chunk_ids;
    const KeptChatRow *kept;
    ChatPackBatchMeta *batches;
    int32_t *frag_order;
    int32_t *bin_frag_ends;
    int32_t num_batches;
    int32_t bos_id;
    int32_t seq_length;
    int32_t split_overflow;
    int32_t next_batch;
    int32_t abort_err;
    int32_t *out_ids;
    int32_t *out_offs;
    int32_t *out_seq_lens;
    int32_t *out_seq_offs;
} ChatPackShared;

static void *chat_pack_plan_worker(void *arg) {
    ChatPackShared *S = (ChatPackShared *)arg;
    BfdScratch sc = {0};
    int32_t add_bos = (S->bos_id >= 0) ? 1 : 0;
    int32_t *batch_offs = NULL;
    int32_t batch_offs_cap = 0;

    for (;;) {
        if (__atomic_load_n(&S->abort_err, __ATOMIC_RELAXED) != 0) break;
        int32_t bi = __atomic_fetch_add(&S->next_batch, 1, __ATOMIC_RELAXED);
        if (bi >= S->num_batches) break;

        ChatPackBatchMeta *bm = &S->batches[bi];
        int32_t n = bm->num_rows;
        if (n + 1 > batch_offs_cap) {
            int32_t *nb = (int32_t *)realloc(batch_offs, (size_t)(n + 1) * sizeof(int32_t));
            if (!nb) {
                __atomic_store_n(&S->abort_err, 1, __ATOMIC_RELAXED);
                break;
            }
            batch_offs = nb;
            batch_offs_cap = n + 1;
        }

        int64_t acc = 0;
        batch_offs[0] = 0;
        for (int32_t i = 0; i < n; i++) {
            const KeptChatRow *kr = &S->kept[bm->row_base + i];
            acc += (int64_t)kr->tok_len + (int64_t)add_bos + (kr->closer >= 0 ? 1 : 0);
            if (acc > INT32_MAX - 16) {
                __atomic_store_n(&S->abort_err, 1, __ATOMIC_RELAXED);
                break;
            }
            batch_offs[i + 1] = (int32_t)acc;
        }
        if (__atomic_load_n(&S->abort_err, __ATOMIC_RELAXED) != 0) break;

        BfdPlan plan;
        if (bfd_plan_bins(batch_offs, 0, n, S->seq_length, S->split_overflow, &sc, &plan) != 0 ||
            plan.num_frags != n) {
            __atomic_store_n(&S->abort_err, 1, __ATOMIC_RELAXED);
            break;
        }

        bm->num_bins = plan.num_bins;
        bm->total_ids = (int32_t)plan.total_ids;
        int32_t *f_dst = S->frag_order + bm->row_base;
        int32_t *b_dst = S->bin_frag_ends + bm->row_base;
        int32_t fw = 0;
        for (int32_t b = 0; b < plan.num_bins; b++) {
            for (int32_t f = sc.bin_doc_head[b]; f >= 0; f = sc.frag_next[f]) {
                f_dst[fw++] = f;
            }
            b_dst[b] = fw;
        }
    }

    free(batch_offs);
    bfd_scratch_free_inline(&sc);
    return NULL;
}

static void *chat_pack_copy_worker(void *arg) {
    ChatPackShared *S = (ChatPackShared *)arg;
    int32_t bos_id = S->bos_id;
    int32_t add_bos = (bos_id >= 0) ? 1 : 0;

    for (;;) {
        int32_t bi = __atomic_fetch_add(&S->next_batch, 1, __ATOMIC_RELAXED);
        if (bi >= S->num_batches) break;

        const ChatPackBatchMeta *bm = &S->batches[bi];
        const int32_t *f_order = S->frag_order + bm->row_base;
        const int32_t *b_ends = S->bin_frag_ends + bm->row_base;
        int32_t *out_ids = S->out_ids;
        int32_t *out_offs = S->out_offs;
        int32_t *out_seq_lens = S->out_seq_lens;
        int32_t *out_seq_offs = S->out_seq_offs;

        int32_t w = bm->out_id_base;
        int32_t sq_w = bm->out_frag_base;
        int32_t bin_base = bm->out_bin_base;
        int32_t f_cur = 0;
        for (int32_t b = 0; b < bm->num_bins; b++) {
            int32_t f_end = b_ends[b];
            for (; f_cur < f_end; f_cur++) {
                const KeptChatRow *kr = &S->kept[bm->row_base + f_order[f_cur]];
                int32_t rlen = kr->tok_len;
                int32_t flen = rlen + add_bos + (kr->closer >= 0 ? 1 : 0);
                if (add_bos) out_ids[w++] = bos_id;
                if (rlen > 0) {
                    memcpy(out_ids + w, S->chunk_ids[kr->chunk] + kr->tok_start, (size_t)rlen * sizeof(int32_t));
                    w += rlen;
                }
                if (kr->closer >= 0) out_ids[w++] = kr->closer;
                out_seq_lens[sq_w++] = flen;
            }
            out_offs[bin_base + b + 1] = w;
            out_seq_offs[bin_base + b + 1] = sq_w;
        }
    }
    return NULL;
}

void bpe_chat_packed_result_free(BpeChatPackedResult *res) {
    if (!res) return;
    free(res->ids);
    free(res->offsets);
    free(res->seq_lengths);
    free(res->seq_offsets);
    free(res);
}

BpeChatPackedResult *bpe_pack_bfd_chat_chunks_mt(
    const int32_t * const *chunk_ids, const int32_t * const *chunk_offs,
    const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t seq_length, int32_t split_overflow, int32_t pack_batch_rows,
    int32_t num_threads
) {
    if (num_chunks < 0 || max_length <= 0 || seq_length < max_length || pack_batch_rows <= 0) return NULL;
    int64_t total_in_rows = 0;
    for (int32_t c = 0; c < num_chunks; c++) total_in_rows += chunk_rows[c];
    if (total_in_rows > INT32_MAX) return NULL;

    BpeChatPackedResult *res = (BpeChatPackedResult *)calloc(1, sizeof(BpeChatPackedResult));
    if (!res) return NULL;
    if (total_in_rows == 0) {
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->offsets || !res->seq_offsets) {
            bpe_chat_packed_result_free(res);
            return NULL;
        }
        return res;
    }

    int32_t add_bos = (bos_id >= 0) ? 1 : 0;
    KeptChatRow *kept = (KeptChatRow *)malloc((size_t)total_in_rows * sizeof(KeptChatRow));
    if (!kept) {
        bpe_chat_packed_result_free(res);
        return NULL;
    }
    int32_t kept_n = 0;
    int64_t total_toks = 0;
    int32_t g_row = 0;
    for (int32_t c = 0; c < num_chunks; c++) {
        const int32_t *offs = chunk_offs[c];
        int32_t nr = chunk_rows[c];
        for (int32_t i = 0; i < nr; i++, g_row++) {
            int32_t s0 = offs[i];
            int32_t s1 = offs[i + 1];
            int32_t rlen = s1 - s0;
            int32_t closer = (row_closer_id != NULL) ? row_closer_id[g_row] : -1;
            int64_t flen = (int64_t)rlen + (int64_t)add_bos + (closer >= 0 ? 1 : 0);
            if (flen <= 0 || flen > (int64_t)max_length) continue;
            total_toks += flen;
            if (total_toks > INT32_MAX - 16) {
                free(kept);
                bpe_chat_packed_result_free(res);
                return NULL;
            }
            kept[kept_n].chunk = c;
            kept[kept_n].tok_start = s0;
            kept[kept_n].tok_len = rlen;
            kept[kept_n].closer = closer;
            kept_n++;
        }
    }

    res->kept_rows = kept_n;
    if (kept_n == 0) {
        free(kept);
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->offsets || !res->seq_offsets) {
            bpe_chat_packed_result_free(res);
            return NULL;
        }
        return res;
    }

    int32_t num_batches = (int32_t)(((int64_t)kept_n + (int64_t)pack_batch_rows - 1) / (int64_t)pack_batch_rows);
    ChatPackBatchMeta *batches = (ChatPackBatchMeta *)calloc((size_t)num_batches, sizeof(ChatPackBatchMeta));
    int32_t *frag_order = (int32_t *)malloc((size_t)kept_n * sizeof(int32_t));
    int32_t *bin_frag_ends = (int32_t *)malloc((size_t)kept_n * sizeof(int32_t));
    if (!batches || !frag_order || !bin_frag_ends) {
        free(kept);
        free(batches);
        free(frag_order);
        free(bin_frag_ends);
        bpe_chat_packed_result_free(res);
        return NULL;
    }

    for (int32_t b = 0; b < num_batches; b++) {
        int32_t r0 = b * pack_batch_rows;
        int32_t nr = kept_n - r0;
        if (nr > pack_batch_rows) nr = pack_batch_rows;
        batches[b].row_base = r0;
        batches[b].num_rows = nr;
    }

    int32_t threads = (num_threads > 1) ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (num_batches < threads) threads = num_batches;

    ChatPackShared shared;
    memset(&shared, 0, sizeof(shared));
    shared.chunk_ids = chunk_ids;
    shared.kept = kept;
    shared.batches = batches;
    shared.frag_order = frag_order;
    shared.bin_frag_ends = bin_frag_ends;
    shared.num_batches = num_batches;
    shared.bos_id = bos_id;
    shared.seq_length = seq_length;
    shared.split_overflow = split_overflow;

    if (threads <= 1) {
        chat_pack_plan_worker(&shared);
    } else {
        pthread_t tids[16];
        int32_t spawned = 0;
        for (int32_t t = 1; t < threads; t++) {
            if (pthread_create(&tids[spawned], NULL, chat_pack_plan_worker, &shared) == 0) spawned++;
        }
        chat_pack_plan_worker(&shared);
        for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    }

    if (shared.abort_err != 0) {
        free(kept);
        free(batches);
        free(frag_order);
        free(bin_frag_ends);
        bpe_chat_packed_result_free(res);
        return NULL;
    }

    int32_t total_bins = 0;
    int32_t total_frags = 0;
    int64_t total_ids = 0;
    for (int32_t b = 0; b < num_batches; b++) {
        batches[b].out_bin_base = total_bins;
        batches[b].out_frag_base = total_frags;
        batches[b].out_id_base = (int32_t)total_ids;
        total_bins += batches[b].num_bins;
        total_frags += batches[b].num_rows;
        total_ids += (int64_t)batches[b].total_ids;
        if (total_ids > INT32_MAX - 16) {
            free(kept);
            free(batches);
            free(frag_order);
            free(bin_frag_ends);
            bpe_chat_packed_result_free(res);
            return NULL;
        }
    }

    res->ids = (int32_t *)alloc_pack_buf((size_t)total_ids * sizeof(int32_t));
    res->offsets = (int32_t *)malloc((size_t)(total_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)total_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(total_bins + 1) * sizeof(int32_t));
    if (!res->ids || !res->offsets || !res->seq_lengths || !res->seq_offsets) {
        free(kept);
        free(batches);
        free(frag_order);
        free(bin_frag_ends);
        bpe_chat_packed_result_free(res);
        return NULL;
    }
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;

    shared.out_ids = res->ids;
    shared.out_offs = res->offsets;
    shared.out_seq_lens = res->seq_lengths;
    shared.out_seq_offs = res->seq_offsets;
    shared.next_batch = 0;

    if (threads <= 1) {
        chat_pack_copy_worker(&shared);
    } else {
        pthread_t tids[16];
        int32_t spawned = 0;
        for (int32_t t = 1; t < threads; t++) {
            if (pthread_create(&tids[spawned], NULL, chat_pack_copy_worker, &shared) == 0) spawned++;
        }
        chat_pack_copy_worker(&shared);
        for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    }

    free(kept);
    free(batches);
    free(frag_order);
    free(bin_frag_ends);

    res->num_ids = total_ids;
    res->num_frags = total_frags;
    res->num_bins = total_bins;
    return res;
}

static inline int is_eos_tok(int32_t tok, const int32_t *eos, int32_t n_eos) {
    for (int32_t k = 0; k < n_eos; k++) {
        if (eos[k] == tok) return 1;
    }
    return 0;
}

typedef struct {
    const int32_t *ids;
    const int32_t *offs;
    const int32_t *resp;
    int32_t resp_len;
    const int32_t *eos;
    int32_t n_eos;
    int32_t include_marker;
    int32_t bound_by_next_start;
    int32_t eos_fallback_to_end;
    int32_t last_assistant_only;
    int32_t turn_opener;
    int32_t inj_opener;
    int32_t inj_head;
    int32_t inj_closer;
    int32_t segment_closer;
    int32_t ignore_index;
    int32_t *out_labels;
    uint8_t *out_miss;
    int32_t row_start;
    int32_t row_end;
    int err;
} ChatLabelsTask;

static inline int32_t find_next_turn_upper(
    const int32_t *seq, int32_t start, int32_t stop, int32_t n,
    int32_t turn_opener, const int32_t *resp, int32_t m
) {
    if (turn_opener < 0) return stop;
    for (int32_t k = start; k < stop; k++) {
        if (seq[k] == turn_opener) {
            int is_resp = (k + m <= n && memcmp(seq + k, resp, (size_t)m * sizeof(int32_t)) == 0);
            if (!is_resp) return k;
        }
    }
    return stop;
}

static inline void emit_chat_span(
    const int32_t *seq, int32_t *lbl, int32_t sp_s, int32_t sp_e,
    int32_t last_only, int *any_valid_end, int32_t *last_sp_s, int32_t *last_sp_e
) {
    if (!last_only) {
        if (sp_e >= 0) {
            *any_valid_end = 1;
            if (sp_s <= sp_e) {
                memcpy(lbl + sp_s, seq + sp_s, (size_t)(sp_e - sp_s + 1) * sizeof(int32_t));
            }
        }
    } else {
        *last_sp_s = sp_s;
        *last_sp_e = sp_e;
    }
}

static void *chat_labels_worker(void *arg) {
    ChatLabelsTask *t = (ChatLabelsTask *)arg;
    const int32_t *ids = t->ids;
    const int32_t *offs = t->offs;
    const int32_t *resp = t->resp;
    int32_t m = t->resp_len;
    int32_t resp0 = (m > 0) ? resp[0] : -1;
    const int32_t *eos = t->eos;
    int32_t n_eos = t->n_eos;
    int32_t offset = t->include_marker ? 0 : m;
    int32_t bound_next = t->bound_by_next_start;
    int32_t eos_fb = t->eos_fallback_to_end;
    int32_t last_only = t->last_assistant_only;
    int32_t turn_opener = t->turn_opener;
    int32_t inj_opener = t->inj_opener;
    int32_t inj_head = t->inj_head;
    int32_t inj_closer = t->inj_closer;
    int32_t seg_closer = t->segment_closer;
    int32_t ignore_index = t->ignore_index;
    int32_t *out_labels = t->out_labels;
    uint8_t *out_miss = t->out_miss;

    int32_t m_stack[64];
    int32_t *markers = m_stack;
    int32_t m_cap = 64;

    for (int32_t r = t->row_start; r < t->row_end; r++) {
        int32_t s0 = offs[r];
        int32_t s1 = offs[r + 1];
        int32_t n = s1 - s0;
        const int32_t *seq = ids + s0;
        int32_t *lbl = out_labels + s0;
        for (int32_t k = 0; k < n; k++) lbl[k] = ignore_index;
        if (n <= 0 || m <= 0) {
            out_miss[r] = 0u;
            continue;
        }
        int any_valid_end = 0;
        int32_t last_sp_s = -1;
        int32_t last_sp_e = -1;

        if (!bound_next) {
            int any_marker = 0;
            int32_t i = 0;
            while (i <= n - m) {
                if (seq[i] != resp0 || (m > 1 && memcmp(seq + i, resp, (size_t)m * sizeof(int32_t)) != 0)) {
                    i++;
                    continue;
                }
                any_marker = 1;
                int32_t upper = find_next_turn_upper(seq, i + m, n, n, turn_opener, resp, m);
                int32_t missing = (eos_fb && upper == n) ? (n - 1) : -1;
                int32_t end = missing;
                for (int32_t k = i + m; k < upper; k++) {
                    if (is_eos_tok(seq[k], eos, n_eos)) { end = k; break; }
                }
                int32_t cur_last_s = i + offset;
                int32_t cur_last_e = end;
                emit_chat_span(seq, lbl, cur_last_s, cur_last_e, last_only, &any_valid_end, &last_sp_s, &last_sp_e);

                int32_t stop = end;
                while (inj_opener >= 0 && stop != -1 && seq[stop] == inj_opener) {
                    int32_t pos = stop;
                    int ok = 1;
                    while (pos < upper && (seq[pos] == inj_opener || (inj_head >= 0 && seq[pos] == inj_head))) {
                        int32_t lim = upper;
                        for (int32_t k = pos + 1; k < upper; k++) {
                            if (is_eos_tok(seq[k], eos, n_eos)) { lim = k; break; }
                        }
                        int32_t closer = -1;
                        for (int32_t k = pos + 1; k < lim; k++) {
                            if (seq[k] == inj_closer) { closer = k; break; }
                        }
                        if (closer < 0) { ok = 0; break; }
                        pos = closer + 1;
                    }
                    if (!ok || pos >= upper) break;
                    int32_t resume = pos;
                    stop = missing;
                    for (int32_t k = resume; k < upper; k++) {
                        if (is_eos_tok(seq[k], eos, n_eos)) { stop = k; break; }
                    }
                    cur_last_s = resume;
                    cur_last_e = stop;
                    emit_chat_span(seq, lbl, resume, stop, last_only, &any_valid_end, &last_sp_s, &last_sp_e);
                }
                i = (cur_last_e != -1) ? (cur_last_e + 1) : (cur_last_s > i + m ? cur_last_s : i + m);
            }
            if (!any_marker) {
                out_miss[r] = 1u;
                continue;
            }
        } else {
            int32_t n_markers = 0;
            for (int32_t i = 0; i <= n - m; i++) {
                if (seq[i] == resp0 && (m == 1 || memcmp(seq + i, resp, (size_t)m * sizeof(int32_t)) == 0)) {
                    if (n_markers == m_cap) {
                        int32_t ncap = m_cap * 2;
                        int32_t *nb = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
                        if (!nb) { t->err = 1; break; }
                        memcpy(nb, markers, (size_t)n_markers * sizeof(int32_t));
                        if (markers != m_stack) free(markers);
                        markers = nb;
                        m_cap = ncap;
                    }
                    markers[n_markers++] = i;
                }
            }
            if (t->err) break;
            if (n_markers == 0) {
                out_miss[r] = 1u;
                continue;
            }
            int has_any_eos = 1;
            if (eos_fb) {
                has_any_eos = 0;
                for (int32_t k = n - 1; k >= 0; k--) {
                    if (is_eos_tok(seq[k], eos, n_eos)) { has_any_eos = 1; break; }
                }
            }
            int32_t j_start = (last_only && seg_closer < 0) ? (n_markers - 1) : 0;
            int continues = 0;
            int32_t cur_sp_s = 0;
            for (int32_t j = j_start; j < n_markers; j++) {
                int32_t start = markers[j];
                int32_t next_start = (j + 1 < n_markers) ? markers[j + 1] : n;
                int32_t upper = find_next_turn_upper(seq, start + m, next_start, n, turn_opener, resp, m);
                int32_t end = -1;
                if (eos_fb && !has_any_eos) {
                    if (n - 1 > start && n - 1 < upper) end = n - 1;
                } else {
                    for (int32_t k = start + 1; k < upper; k++) {
                        if (is_eos_tok(seq[k], eos, n_eos)) { end = k; break; }
                    }
                }
                int32_t span_s = continues ? cur_sp_s : (start + offset);
                cur_sp_s = span_s;
                emit_chat_span(seq, lbl, span_s, end, last_only, &any_valid_end, &last_sp_s, &last_sp_e);

                int32_t stop = end;
                while (inj_opener >= 0 && stop != -1 && seq[stop] == inj_opener) {
                    int32_t pos = stop;
                    int ok = 1;
                    while (pos < upper && (seq[pos] == inj_opener || (inj_head >= 0 && seq[pos] == inj_head))) {
                        int32_t lim = upper;
                        for (int32_t k = pos + 1; k < upper; k++) {
                            if (is_eos_tok(seq[k], eos, n_eos)) { lim = k; break; }
                        }
                        int32_t closer = -1;
                        for (int32_t k = pos + 1; k < lim; k++) {
                            if (seq[k] == inj_closer) { closer = k; break; }
                        }
                        if (closer < 0) { ok = 0; break; }
                        pos = closer + 1;
                    }
                    if (!ok || pos >= upper) break;
                    int32_t resume = pos;
                    stop = -1;
                    for (int32_t k = resume; k < upper; k++) {
                        if (is_eos_tok(seq[k], eos, n_eos)) { stop = k; break; }
                    }
                    emit_chat_span(seq, lbl, resume, stop, last_only, &any_valid_end, &last_sp_s, &last_sp_e);
                }

                continues = 0;
                if (end == -1 && seg_closer >= 0 && upper == next_start && next_start < n) {
                    int32_t content_start = start + m;
                    if (upper - 1 >= content_start && seq[upper - 1] == seg_closer) {
                        int opens = (start == 0 || is_eos_tok(seq[start - 1], eos, n_eos) || seq[start - 1] == seg_closer);
                        if (opens) {
                            int has_earlier = 0;
                            for (int32_t k = content_start; k < upper - 1; k++) {
                                if (seq[k] == seg_closer) { has_earlier = 1; break; }
                            }
                            if (!has_earlier) continues = 1;
                        }
                    }
                }
            }
        }
        if (last_only) {
            if (last_sp_e >= 0) {
                any_valid_end = 1;
                if (last_sp_s <= last_sp_e) {
                    memcpy(lbl + last_sp_s, seq + last_sp_s, (size_t)(last_sp_e - last_sp_s + 1) * sizeof(int32_t));
                }
            }
        }
        out_miss[r] = any_valid_end ? 0u : 2u;
    }
    if (markers != m_stack) free(markers);
    return NULL;
}

int bpe_build_chat_labels(
    const int32_t *ids, const int32_t *offs, int32_t num_rows,
    const int32_t *resp, int32_t resp_len, const int32_t *eos, int32_t n_eos,
    int32_t include_marker, int32_t bound_by_next_start, int32_t eos_fallback_to_end,
    int32_t last_assistant_only, int32_t turn_opener,
    int32_t inj_opener, int32_t inj_head, int32_t inj_closer, int32_t segment_closer,
    int32_t ignore_index, int32_t num_threads, int32_t *out_labels, uint8_t *out_miss
) {
    if (num_rows <= 0) return 0;
    int32_t threads = num_threads > 1 ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (num_rows < 256) threads = 1;
    if (threads > num_rows) threads = num_rows;

    ChatLabelsTask tasks[16];
    pthread_t tids[16];
    int32_t spawned = 0;
    for (int32_t t = 0; t < threads; t++) {
        int32_t r0 = (int32_t)(((int64_t)num_rows * t) / threads);
        int32_t r1 = (int32_t)(((int64_t)num_rows * (t + 1)) / threads);
        tasks[t].ids = ids;
        tasks[t].offs = offs;
        tasks[t].resp = resp;
        tasks[t].resp_len = resp_len;
        tasks[t].eos = eos;
        tasks[t].n_eos = n_eos;
        tasks[t].include_marker = include_marker;
        tasks[t].bound_by_next_start = bound_by_next_start;
        tasks[t].eos_fallback_to_end = eos_fallback_to_end;
        tasks[t].last_assistant_only = last_assistant_only;
        tasks[t].turn_opener = turn_opener;
        tasks[t].inj_opener = inj_opener;
        tasks[t].inj_head = inj_head;
        tasks[t].inj_closer = inj_closer;
        tasks[t].segment_closer = segment_closer;
        tasks[t].ignore_index = ignore_index;
        tasks[t].out_labels = out_labels;
        tasks[t].out_miss = out_miss;
        tasks[t].row_start = r0;
        tasks[t].row_end = r1;
        tasks[t].err = 0;
    }
    for (int32_t t = 1; t < threads; t++) {
        if (pthread_create(&tids[spawned], NULL, chat_labels_worker, &tasks[t]) == 0) spawned++;
        else chat_labels_worker(&tasks[t]);
    }
    chat_labels_worker(&tasks[0]);
    for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    for (int32_t t = 0; t < threads; t++) {
        if (tasks[t].err) return -1;
    }
    return 0;
}
