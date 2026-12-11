/*
 * Multi-threaded C99 direct multi-chunk BFD packer for chat.
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_bfd.h"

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

