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

/* ---------------------- Multi-Threaded Arrow Meta Muse Chat Renderer ------ */

static inline int arrow_bit_is_valid(const uint8_t *bitmap, int64_t idx) {
    if (!bitmap) return 1;
    return (bitmap[idx >> 3] >> (idx & 7)) & 1;
}

static inline int64_t arrow_read_offset(const void *offs, int32_t is_large, int64_t idx) {
    return is_large ? ((const int64_t *)offs)[idx] : (int64_t)((const int32_t *)offs)[idx];
}

static inline int chat_buf_reserve(uint8_t **buf, size_t *cap, size_t len, size_t extra) {
    if (extra <= *cap - len) return 0;
    size_t need = len + extra;
    if (need < len) return -1;
    size_t new_cap = *cap ? *cap : 4096u;
    while (new_cap < need) {
        if (new_cap > (SIZE_MAX >> 1)) {
            new_cap = need;
            break;
        }
        new_cap <<= 1;
    }
    uint8_t *p = (uint8_t *)realloc(*buf, new_cap);
    if (!p) return -1;
    *buf = p;
    *cap = new_cap;
    return 0;
}

static inline int chat_buf_append(uint8_t **buf, size_t *cap, size_t *len, const void *src, size_t n) {
    if (n == 0) return 0;
    if (chat_buf_reserve(buf, cap, *len, n) != 0) return -1;
    memcpy(*buf + *len, src, n);
    *len += n;
    return 0;
}

static int chat_buf_append_spark_esc(uint8_t **buf, size_t *cap, size_t *len, const uint8_t *src, size_t n) {
    if (n == 0) return 0;
    const uint8_t *lt = (const uint8_t *)memchr(src, '<', n);
    if (!lt) return chat_buf_append(buf, cap, len, src, n);
    /* Worst-case expansion is 1.5x ("<|" -> "< |"), pre-reserve cleanly. */
    size_t max_out = n + (n >> 1) + 16u;
    if (max_out < n || chat_buf_reserve(buf, cap, *len, max_out) != 0) return -1;
    uint8_t *dst = *buf;
    size_t w = *len;
    const uint8_t *cur = src;
    const uint8_t *end = src + n;
    while (lt) {
        size_t pre = (size_t)(lt - cur);
        if (pre > 0) {
            memcpy(dst + w, cur, pre);
            w += pre;
        }
        size_t rem = (size_t)(end - lt);
        if (rem >= 2u && lt[1] == '|') {
            dst[w++] = '<';
            dst[w++] = ' ';
            dst[w++] = '|';
            cur = lt + 2u;
        } else if (rem >= 7u && memcmp(lt + 1u, "image>", 6u) == 0) {
            memcpy(dst + w, "< image>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else if (rem >= 7u && memcmp(lt + 1u, "video>", 6u) == 0) {
            memcpy(dst + w, "< video>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else if (rem >= 7u && memcmp(lt + 1u, "audio>", 6u) == 0) {
            memcpy(dst + w, "< audio>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else {
            dst[w++] = '<';
            cur = lt + 1u;
        }
        lt = (cur < end) ? (const uint8_t *)memchr(cur, '<', (size_t)(end - cur)) : NULL;
    }
    if (cur < end) {
        size_t tail = (size_t)(end - cur);
        memcpy(dst + w, cur, tail);
        w += tail;
    }
    *len = w;
    return 0;
}

static int chat_has_non_ascii(const uint8_t *s, size_t n) {
    uint8_t hi = 0;
    for (size_t i = 0; i < n; i++) hi |= s[i];
    return (hi & 0x80u) != 0u;
}

static int chat_contains_ci_ascii(const uint8_t *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return 1;
    if (hlen < nlen) return 0;
    size_t last = hlen - nlen;
    for (size_t i = 0; i <= last; i++) {
        size_t j = 0;
        while (j < nlen) {
            uint8_t c = hay[i + j];
            if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + ('a' - 'A'));
            if (c != (uint8_t)needle[j]) break;
            j++;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static int chat_normalize_effort_words(uint8_t **buf, size_t *cap, size_t *len, const uint8_t *src, size_t n) {
    if (n < 16u) return chat_buf_append(buf, cap, len, src, n);
    size_t i = 0;
    while (i < n) {
        if (i + 16u <= n) {
            if (memcmp(src + i, "Reasoning effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "Reasoning strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "Reasoning Effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "Reasoning Strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "reasoning effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "reasoning strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "REASONING EFFORT", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "REASONING STRENGTH", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
        }
        if (chat_buf_reserve(buf, cap, *len, 1u) != 0) return -1;
        (*buf)[(*len)++] = src[i++];
    }
    return 0;
}

static inline int role_code(const uint8_t *p, size_t n) {
    if (!p) return 0;
    if (n == 4u && memcmp(p, "user", 4u) == 0) return 1;
    if (n == 9u && memcmp(p, "assistant", 9u) == 0) return 2;
    if (n == 6u && memcmp(p, "system", 6u) == 0) return 3;
    if (n == 9u && memcmp(p, "developer", 9u) == 0) return 4;
    return 0;
}

typedef struct {
    const ChatArrowChunkDesc *in_chunks;
    int32_t num_in_chunks;
    const ChatRenderTemplateParams *params;
    int32_t start_chunk;
    int64_t start_local;
    int64_t num_rows;
    ChatRenderOutChunk out;
    int32_t status;
} ChatRenderTask;

static void *chat_render_worker(void *arg) {
    ChatRenderTask *t = (ChatRenderTask *)arg;
    const ChatRenderTemplateParams *P = t->params;
    int64_t n_rows = t->num_rows;
    if (n_rows <= 0) {
        t->status = 0;
        return NULL;
    }

    int64_t *offs = (int64_t *)malloc((size_t)(n_rows + 1) * sizeof(int64_t));
    uint8_t *flags = (uint8_t *)calloc((size_t)n_rows, 1u);
    size_t cap = (size_t)n_rows * 512u + 4096u;
    if (cap < 4096u) cap = 4096u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    uint8_t *tmp_buf = NULL;
    size_t tmp_cap = 0;
    uint8_t *tmp_buf2 = NULL;
    size_t tmp_cap2 = 0;
    if (!offs || !flags || !buf) {
        free(offs);
        free(flags);
        free(buf);
        t->status = -1;
        return NULL;
    }

    size_t w = 0;
    offs[0] = 0;
    int32_t c = t->start_chunk;
    int64_t local = t->start_local;
    int64_t out_r = 0;
    int32_t status = 0;

    static const char K_START_SYS[] = "<|start|>system<|message|>";
    static const char K_START_DEV[] = "<|start|>developer<|message|>";
    static const char K_START_USR[] = "<|start|>user<|message|>";
    static const char K_START_AST[] = "<|start|>assistant to=user<|message|>";
    static const char K_EOT[] = "<|eot|>";
    static const char K_ADD_GEN[] = "<|start|>assistant";
    static const char K_DBL_NL[] = "\n\n";

    while (out_r < n_rows && c < t->num_in_chunks) {
        const ChatArrowChunkDesc *ch = &t->in_chunks[c];
        int64_t avail = ch->num_rows - local;
        if (avail <= 0) {
            c++;
            local = 0;
            continue;
        }
        int64_t take = n_rows - out_r;
        if (avail < take) take = avail;

        for (int64_t k = 0; k < take; k++, local++, out_r++) {
            int64_t list_idx = ch->list_arr_offset + local;
            int64_t m0 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx);
            int64_t m1 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx + 1);
            int64_t n_msgs = m1 - m0;
            size_t row_start = w;

            /* Compute turn flag before system_prompt folding (matches _render_chat_worker_slice). */
            if (n_msgs > 0) {
                int64_t last_i = m1 - 1;
                int64_t r_idx = ch->role_arr_offset + last_i;
                if (arrow_bit_is_valid(ch->role_validity, r_idx)) {
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    if (rs1 - rs0 == 9 && ch->role_data && memcmp(ch->role_data + rs0, "assistant", 9u) == 0) {
                        flags[out_r] = 1u;
                    }
                }
            }

            /* Virtual prepend of system_prompt if set and first message is not role=="system". */
            int prepend_sys = 0;
            if (P->system_prompt_len > 0) {
                if (n_msgs == 0) {
                    prepend_sys = 1;
                } else {
                    int64_t r_idx0 = ch->role_arr_offset + m0;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0 + 1);
                    if (!(rs1 - rs0 == 6 && ch->role_data && memcmp(ch->role_data + rs0, "system", 6u) == 0)) {
                        prepend_sys = 1;
                    }
                }
            }

            if (P->mode == 1) {
                /* Muse Spark */
                int64_t rest_start = m0;
                int first_is_sys_dev = 0;
                const uint8_t *first_c = NULL;
                size_t first_c_len = 0;
                if (prepend_sys) {
                    first_is_sys_dev = 1;
                    first_c = P->system_prompt;
                    first_c_len = P->system_prompt_len;
                } else if (n_msgs > 0) {
                    int64_t r_idx0 = ch->role_arr_offset + m0;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0 + 1);
                    int rc0 = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
                    if (rc0 == 3 || rc0 == 4) {
                        first_is_sys_dev = 1;
                        int64_t c_idx0 = ch->content_arr_offset + m0;
                        if (arrow_bit_is_valid(ch->content_validity, c_idx0)) {
                            int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx0);
                            int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx0 + 1);
                            if (cs1 > cs0 && ch->content_data) {
                                first_c = ch->content_data + cs0;
                                first_c_len = (size_t)(cs1 - cs0);
                            }
                        }
                        rest_start = m0 + 1;
                    }
                }

                if (first_is_sys_dev) {
                    if (first_c_len > 0 && chat_has_non_ascii(first_c, first_c_len)) {
                        status = -2;
                        goto done;
                    }
                    size_t tmp_len = 0;
                    size_t norm_len = 0;
                    if (first_c_len > 0) {
                        if (chat_buf_append_spark_esc(&tmp_buf, &tmp_cap, &tmp_len, first_c, first_c_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (chat_normalize_effort_words(&tmp_buf2, &tmp_cap2, &norm_len, tmp_buf, tmp_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        const uint8_t *inst = tmp_buf2;
                        size_t inst_len = norm_len;
                        if (chat_buf_append(&buf, &cap, &w, P->bos, P->bos_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->prefix_joined, P->prefix_joined_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (inst_len > 0) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, inst, inst_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (!chat_contains_ci_ascii(inst, inst_len, "reasoning strength:", 19u)) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
                    } else {
                        if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                } else {
                    if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                        status = -1;
                        goto done;
                    }
                }

                for (int64_t m = rest_start; m < m1; m++) {
                    int64_t r_idx = ch->role_arr_offset + m;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
                    if (rc == 0) {
                        status = -2;
                        goto done;
                    }
                    const char *hdr;
                    size_t hdr_len;
                    if (rc == 1) {
                        hdr = K_START_USR;
                        hdr_len = sizeof(K_START_USR) - 1u;
                    } else if (rc == 2) {
                        hdr = K_START_AST;
                        hdr_len = sizeof(K_START_AST) - 1u;
                    } else if (rc == 3) {
                        hdr = K_START_SYS;
                        hdr_len = sizeof(K_START_SYS) - 1u;
                    } else {
                        hdr = K_START_DEV;
                        hdr_len = sizeof(K_START_DEV) - 1u;
                    }
                    if (chat_buf_append(&buf, &cap, &w, hdr, hdr_len) != 0) {
                        status = -1;
                        goto done;
                    }
                    int64_t c_idx = ch->content_arr_offset + m;
                    if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                        int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                        int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                        if (cs1 > cs0 && ch->content_data &&
                            chat_buf_append_spark_esc(&buf, &cap, &w, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                        status = -1;
                        goto done;
                    }
                }
            } else {
                /* Muse Glimmer (mode == 2) */
                int has_system = prepend_sys;
                if (!has_system) {
                    for (int64_t m = m0; m < m1; m++) {
                        int64_t r_idx = ch->role_arr_offset + m;
                        if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                            status = -2;
                            goto done;
                        }
                        int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                        int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                        if (rs1 - rs0 == 6 && ch->role_data && memcmp(ch->role_data + rs0, "system", 6u) == 0) {
                            has_system = 1;
                            break;
                        }
                    }
                }
                if (has_system) {
                    if (chat_buf_append(&buf, &cap, &w, P->bos, P->bos_len) != 0) {
                        status = -1;
                        goto done;
                    }
                } else {
                    if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                        status = -1;
                        goto done;
                    }
                }
                if (prepend_sys) {
                    if (chat_has_non_ascii(P->system_prompt, P->system_prompt_len)) {
                        status = -2;
                        goto done;
                    }
                    size_t tmp_len = 0;
                    if (chat_normalize_effort_words(
                            &tmp_buf, &tmp_cap, &tmp_len, P->system_prompt, P->system_prompt_len
                        ) != 0) {
                        status = -1;
                        goto done;
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                        chat_buf_append(&buf, &cap, &w, tmp_buf, tmp_len) != 0) {
                        status = -1;
                        goto done;
                    }
                    if (!chat_contains_ci_ascii(tmp_buf, tmp_len, "reasoning strength", 18u)) {
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                        chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                        chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                        status = -1;
                        goto done;
                    }
                }

                for (int64_t m = m0; m < m1; m++) {
                    int64_t r_idx = ch->role_arr_offset + m;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
                    if (rc == 1 || rc == 2) {
                        const char *hdr = (rc == 1) ? K_START_USR : K_START_AST;
                        size_t hdr_len = (rc == 1) ? (sizeof(K_START_USR) - 1u) : (sizeof(K_START_AST) - 1u);
                        if (chat_buf_append(&buf, &cap, &w, hdr, hdr_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        int64_t c_idx = ch->content_arr_offset + m;
                        if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                            int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                            int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                            if (cs1 > cs0 && ch->content_data &&
                                chat_buf_append(&buf, &cap, &w, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
                    } else if (rc == 3) {
                        int64_t c_idx = ch->content_arr_offset + m;
                        const uint8_t *cp = NULL;
                        size_t clen = 0;
                        if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                            int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                            int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                            if (cs1 > cs0 && ch->content_data) {
                                cp = ch->content_data + cs0;
                                clen = (size_t)(cs1 - cs0);
                            }
                        }
                        if (clen > 0 && chat_has_non_ascii(cp, clen)) {
                            status = -2;
                            goto done;
                        }
                        size_t tmp_len = 0;
                        if (clen > 0 && chat_normalize_effort_words(&tmp_buf, &tmp_cap, &tmp_len, cp, clen) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, tmp_buf, tmp_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (!chat_contains_ci_ascii(tmp_buf, tmp_len, "reasoning strength", 18u)) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
                    } else {
                        status = -2;
                        goto done;
                    }
                }
            }

            if (P->add_generation_prompt) {
                if (chat_buf_append(&buf, &cap, &w, K_ADD_GEN, sizeof(K_ADD_GEN) - 1u) != 0) {
                    status = -1;
                    goto done;
                }
            }

            if (P->strip_bos_len > 0 && (w - row_start) >= P->strip_bos_len &&
                memcmp(buf + row_start, P->strip_bos, P->strip_bos_len) == 0) {
                size_t rem_row = (w - row_start) - P->strip_bos_len;
                if (rem_row > 0) memmove(buf + row_start, buf + row_start + P->strip_bos_len, rem_row);
                w -= P->strip_bos_len;
            }

            offs[out_r + 1] = (int64_t)w;
        }
        if (local >= ch->num_rows) {
            c++;
            local = 0;
        }
    }

done:
    free(tmp_buf);
    free(tmp_buf2);
    if (status != 0) {
        free(offs);
        free(flags);
        free(buf);
        t->status = status;
        return NULL;
    }
    t->out.data = buf;
    t->out.offsets = offs;
    t->out.flags = flags;
    t->out.num_rows = out_r;
    t->out.total_bytes = (int64_t)w;
    t->status = 0;
    return NULL;
}

void bpe_chat_render_result_free(ChatRenderResult *res) {
    if (!res) return;
    if (res->chunks) {
        for (int32_t i = 0; i < res->num_out_chunks; i++) {
            free(res->chunks[i].data);
            free(res->chunks[i].offsets);
            free(res->chunks[i].flags);
        }
        free(res->chunks);
    }
    free(res);
}

ChatRenderResult *bpe_render_muse_chat_arrow(
    const ChatArrowChunkDesc *in_chunks,
    int32_t num_in_chunks,
    const ChatRenderTemplateParams *params,
    int32_t num_threads
) {
    if (!params || (params->mode != 1 && params->mode != 2) || num_in_chunks < 0) return NULL;
    ChatRenderResult *res = (ChatRenderResult *)calloc(1, sizeof(ChatRenderResult));
    if (!res) return NULL;

    int64_t total_rows = 0;
    for (int32_t c = 0; c < num_in_chunks; c++) total_rows += in_chunks[c].num_rows;
    if (total_rows <= 0) {
        res->status = 0;
        return res;
    }

    int32_t threads = (num_threads > 1) ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (total_rows < 256) threads = 1;
    if ((int64_t)threads > total_rows) threads = (int32_t)total_rows;

    ChatRenderTask tasks[16];
    pthread_t tids[16];
    memset(tasks, 0, sizeof(tasks));

    int32_t cur_c = 0;
    int64_t cur_local = 0;
    for (int32_t t = 0; t < threads; t++) {
        int64_t r0 = (total_rows * (int64_t)t) / (int64_t)threads;
        int64_t r1 = (total_rows * (int64_t)(t + 1)) / (int64_t)threads;
        while (cur_c < num_in_chunks && cur_local >= in_chunks[cur_c].num_rows) {
            cur_c++;
            cur_local = 0;
        }
        tasks[t].in_chunks = in_chunks;
        tasks[t].num_in_chunks = num_in_chunks;
        tasks[t].params = params;
        tasks[t].start_chunk = cur_c;
        tasks[t].start_local = cur_local;
        tasks[t].num_rows = r1 - r0;

        int64_t rem = r1 - r0;
        while (rem > 0 && cur_c < num_in_chunks) {
            int64_t avail = in_chunks[cur_c].num_rows - cur_local;
            if (avail <= 0) {
                cur_c++;
                cur_local = 0;
                continue;
            }
            int64_t take = (rem < avail) ? rem : avail;
            cur_local += take;
            rem -= take;
            if (cur_local >= in_chunks[cur_c].num_rows) {
                cur_c++;
                cur_local = 0;
            }
        }
    }

    if (threads == 1) {
        chat_render_worker(&tasks[0]);
    } else {
        int32_t spawned = 0;
        for (int32_t t = 1; t < threads; t++) {
            if (pthread_create(&tids[spawned], NULL, chat_render_worker, &tasks[t]) == 0) spawned++;
            else chat_render_worker(&tasks[t]);
        }
        chat_render_worker(&tasks[0]);
        for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    }

    int32_t fail_status = 0;
    for (int32_t t = 0; t < threads; t++) {
        if (tasks[t].status != 0 && fail_status == 0) fail_status = tasks[t].status;
    }
    if (fail_status != 0) {
        for (int32_t t = 0; t < threads; t++) {
            free(tasks[t].out.data);
            free(tasks[t].out.offsets);
            free(tasks[t].out.flags);
        }
        res->status = fail_status;
        return res;
    }

    res->chunks = (ChatRenderOutChunk *)calloc((size_t)threads, sizeof(ChatRenderOutChunk));
    if (!res->chunks) {
        for (int32_t t = 0; t < threads; t++) {
            free(tasks[t].out.data);
            free(tasks[t].out.offsets);
            free(tasks[t].out.flags);
        }
        res->status = -1;
        return res;
    }
    res->num_out_chunks = threads;
    for (int32_t t = 0; t < threads; t++) res->chunks[t] = tasks[t].out;
    res->status = 0;
    return res;
}
