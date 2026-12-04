/*
 * Parallel BPE model table builder (ByteLevel & SentencePiece-BPE) constructing
 * COW-shared vocab, merge, direct-lookup, and added-token tables across pthreads.
 */
#define _DEFAULT_SOURCE
#include "bpe_tables.h"
#include "bpe_unicode_table.h"
#include "bpe_nfc_table.h"
#include <pthread.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

static void *alloc_hash_table(size_t nbytes, int zero_init) {
    if (nbytes == 0) nbytes = 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 65536u, nbytes) != 0) return NULL;
        (void)madvise(ptr, nbytes, MADV_HUGEPAGE);
        if (zero_init) memset(ptr, 0, nbytes);
        return ptr;
    }
#endif
    return zero_init ? calloc(1, nbytes) : malloc(nbytes);
}

static uint32_t next_pow2_u32(size_t n) {
    uint32_t p = 64u;
    while ((size_t)p < n && p < (1u << 30)) p <<= 1;
    return p;
}

static uint32_t log2_pow2_u32(uint32_t p) {
    uint32_t s = 0;
    while (p > 1u) { p >>= 1; s++; }
    return s;
}

static void init_bytelevel_tables(uint16_t byte_to_cp[256], int16_t cp_to_byte[324]) {
    for (int i = 0; i < 324; i++) cp_to_byte[i] = -1;
    uint16_t extra = 256;
    for (int b = 0; b < 256; b++) {
        uint16_t cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) cp = (uint16_t)b;
        else cp = extra++;
        byte_to_cp[b] = cp;
        cp_to_byte[cp] = (int16_t)b;
    }
}

static void sp_cp_insert(SpCpSlot *slots, uint32_t mask, uint32_t cp, int32_t id) {
    uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & mask;
    for (;;) {
        SpCpSlot *sl = &slots[pos];
        if (sl->cp == 0u || sl->cp == cp) {
            sl->cp = cp;
            sl->id = id;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

/* ---------------------- Model creation & teardown ------------------------ */

void bpe_model_free(BpeModel *m) {
    if (!m) return;
    free(m->sp_cp_map);
    free(m->merges);
    free(m->direct_vocab);
    free(m->direct_arena);
    free(m->added_entries);
    free(m->added_arena);
    free(m);
}

int32_t bpe_model_vocab_size(const BpeModel *m) {
    return m ? m->vocab_size : 0;
}

typedef struct {
    const uint8_t *buf;
    size_t         start;
    size_t         end;
    size_t         quotes;
} QuoteCountTask;

static void *quote_count_worker(void *arg) {
    QuoteCountTask *t = (QuoteCountTask *)arg;
    t->quotes = bpe_count_unescaped_quotes(t->buf, t->start, t->end);
    return NULL;
}

static int bpe_split_json_entries(
    const uint8_t *s, size_t inner_start, size_t inner_end, uint8_t entry_marker,
    int32_t max_t, size_t *out_cuts
) {
    int32_t T = max_t;
    if (T < 1) T = 1;
    if (T > 16) T = 16;
    size_t span = inner_end - inner_start;
    if (T == 1 || span < 65536u) {
        out_cuts[0] = inner_start;
        out_cuts[1] = inner_end;
        return 1;
    }

    QuoteCountTask qtasks[16];
    pthread_t qtids[16];
    for (int32_t t = 0; t < T; t++) {
        qtasks[t].buf = s;
        qtasks[t].start = inner_start + (span * (size_t)t) / (size_t)T;
        qtasks[t].end = inner_start + (span * (size_t)(t + 1)) / (size_t)T;
        qtasks[t].quotes = 0;
    }
    int32_t spawned = 0;
    for (int32_t t = 1; t < T; t++) {
        if (pthread_create(&qtids[spawned], NULL, quote_count_worker, &qtasks[t]) == 0) spawned++;
        else quote_count_worker(&qtasks[t]);
    }
    quote_count_worker(&qtasks[0]);
    for (int32_t i = 0; i < spawned; i++) pthread_join(qtids[i], NULL);

    int in_str[16];
    in_str[0] = 0;
    for (int32_t t = 1; t < T; t++) in_str[t] = in_str[t - 1] ^ (int)(qtasks[t - 1].quotes & 1u);

    size_t synced[17];
    synced[0] = inner_start;
    int32_t n_slices = 1;
    for (int32_t t = 1; t < T; t++) {
        size_t p = bpe_find_entry_sync(s, qtasks[t].start, inner_end, entry_marker, in_str[t]);
        if (p < inner_end && p > synced[n_slices - 1]) synced[n_slices++] = p;
    }
    synced[n_slices] = inner_end;
    for (int32_t i = 0; i <= n_slices; i++) out_cuts[i] = synced[i];
    return n_slices;
}

BpeModel *bpe_model_create(
    const uint8_t *vocab_json, size_t vocab_len,
    const uint8_t *merges_json, size_t merges_len,
    int32_t regex_mode, int32_t ignore_merges, int32_t has_nfc,
    const uint8_t *added_data, const int32_t *added_offsets, const int32_t *added_ids,
    int32_t num_added, int32_t num_vocab_added, int32_t inline_simple_added, int32_t num_threads
) {
    if (regex_mode < BPE_REGEX_QWEN3 || regex_mode > BPE_REGEX_SP_REPLACE_SPACE) return NULL;
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->regex_mode = regex_mode;
    m->ignore_merges = ignore_merges ? 1 : 0;
    m->has_nfc = has_nfc ? 1 : 0;
    m->inline_simple_added = (inline_simple_added > 0 && added_ids != NULL && num_added > 0) ? inline_simple_added : 0;
    int is_sp_mode = (regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
    for (int i = 0; i < 256; i++) {
        m->byte_to_id[i] = -1;
        m->sp_byte_to_id[i] = -1;
        m->added_1b_id[i] = -1;
        m->scan_flags[i] = (!is_sp_mode && i >= 0x80) ? 2u : 0u;
    }
    for (int i = 0; i < 128; i++) m->sp_ascii_to_id[i] = -1;
    for (int i = 0; i < 1024; i++) m->added_pair_head[i] = -1;

    int32_t threads = num_threads > 1 ? num_threads : 1;
    if (threads > 16) threads = 16;

    /* 1. Build added-token matcher. */
    if (num_added > 0) {
        int32_t total_bytes = added_offsets[num_added];
        m->added_entries = (AddedEntry *)calloc((size_t)num_added, sizeof(AddedEntry));
        m->added_arena = (uint8_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1));
        if (!m->added_entries || !m->added_arena) { bpe_model_free(m); return NULL; }
        if (total_bytes > 0) memcpy(m->added_arena, added_data, (size_t)total_bytes);
        m->num_added = num_added;
        for (int32_t i = 0; i < num_added; i++) {
            int32_t s0 = added_offsets[i], s1 = added_offsets[i + 1];
            if (s1 <= s0) { bpe_model_free(m); return NULL; }
            uint32_t alen = (uint32_t)(s1 - s0);
            uint8_t b0 = m->added_arena[s0];
            m->added_entries[i].off = (uint32_t)s0;
            m->added_entries[i].len = alen;
            m->added_entries[i].next = -1;
            m->added_entries[i].id = added_ids ? added_ids[i] : -1;
            if (!(m->scan_flags[b0] & 1u)) {
                m->scan_flags[b0] |= 1u;
                if (is_sp_mode || b0 < 0x80u) {
                    if (m->num_added_starts < 8) m->added_starts[m->num_added_starts] = b0;
                    m->num_added_starts++;
                }
            }
            if (alen == 1) {
                m->trig1[b0] |= 1u;
                m->added_1b_id[b0] = m->added_entries[i].id;
            } else {
                uint8_t b1 = m->added_arena[s0 + 1];
                uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
                uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
                m->trig1[b0] |= 2u;
                m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                m->added_entries[i].next = m->added_pair_head[bucket];
                m->added_pair_head[bucket] = i;
            }
        }
    }

    /* 2. Locate vocab inner bounds and parse in parallel across pthreads. */
    size_t v_inner_start = 0, v_inner_end = vocab_len;
    skip_ws(vocab_json, vocab_len, &v_inner_start);
    if (v_inner_start >= vocab_len || vocab_json[v_inner_start] != '{') { bpe_model_free(m); return NULL; }
    v_inner_start++;
    while (v_inner_end > v_inner_start) {
        uint8_t c = vocab_json[v_inner_end - 1];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') v_inner_end--;
        else break;
    }
    if (v_inner_end <= v_inner_start || vocab_json[v_inner_end - 1] != '}') { bpe_model_free(m); return NULL; }
    v_inner_end--;

    size_t v_cuts[17];
    int32_t v_nslices = bpe_split_json_entries(vocab_json, v_inner_start, v_inner_end, '"', threads, v_cuts);
    VocabSliceTask vtasks[16];
    memset(vtasks, 0, sizeof(vtasks));
    pthread_t vtids[16];
    int32_t v_spawned = 0;
    for (int32_t t = 0; t < v_nslices; t++) {
        vtasks[t].json = vocab_json;
        vtasks[t].start = v_cuts[t];
        vtasks[t].end = v_cuts[t + 1];
    }
    for (int32_t t = 1; t < v_nslices; t++) {
        if (pthread_create(&vtids[v_spawned], NULL, bpe_vocab_parse_worker, &vtasks[t]) == 0) v_spawned++;
        else bpe_vocab_parse_worker(&vtasks[t]);
    }
    bpe_vocab_parse_worker(&vtasks[0]);
    for (int32_t i = 0; i < v_spawned; i++) pthread_join(vtids[i], NULL);

    size_t v_total_arena = 0, v_count = 0;
    size_t v_seg_totals[16] = {0};
    int v_err = 0;
    for (int32_t t = 0; t < v_nslices; t++) {
        if (vtasks[t].err) v_err = 1;
        vtasks[t].arena_base = (uint32_t)v_total_arena;
        v_total_arena += vtasks[t].arena.len;
        v_count += vtasks[t].count;
        for (int s = 0; s < 16; s++) v_seg_totals[s] += vtasks[t].seg_counts[s];
    }
    uint8_t *v_arena_buf = NULL;
    VocabSlot *v_map = NULL;
    MergeSliceTask mtasks[16];
    memset(mtasks, 0, sizeof(mtasks));
    int32_t m_nslices = 0;

    if (v_err || v_total_arena > UINT32_MAX - 16) goto fail_all;
    v_arena_buf = (uint8_t *)malloc(v_total_arena ? v_total_arena : 1u);
    if (!v_arena_buf) goto fail_all;
    for (int32_t t = 0; t < v_nslices; t++) {
        if (vtasks[t].arena.len > 0) {
            memcpy(v_arena_buf + vtasks[t].arena_base, vtasks[t].arena.buf, vtasks[t].arena.len);
        }
        free(vtasks[t].arena.buf);
        vtasks[t].arena.buf = NULL;
    }

    int v_segmented = (v_count >= 4096u && threads > 1);
    uint32_t v_seg_sz, v_seg_mask, v_seg_shift, v_seg_and;
    if (v_segmented) {
        size_t max_seg = 0;
        for (int s = 0; s < 16; s++) if (v_seg_totals[s] > max_seg) max_seg = v_seg_totals[s];
        v_seg_sz = next_pow2_u32((max_seg * 3u) / 2u + 64u);
        v_seg_mask = v_seg_sz - 1u;
        v_seg_shift = log2_pow2_u32(v_seg_sz);
        v_seg_and = 15u;
        v_map = (VocabSlot *)alloc_hash_table((size_t)v_seg_sz * 16u * sizeof(VocabSlot), 1);
    } else {
        v_seg_sz = next_pow2_u32(v_count * 2u + 64u);
        v_seg_mask = v_seg_sz - 1u;
        v_seg_shift = 0u;
        v_seg_and = 0u;
        v_map = (VocabSlot *)calloc((size_t)v_seg_sz, sizeof(VocabSlot));
    }
    if (!v_map) goto fail_all;

    size_t v_unique_count = 0;
    if (v_segmented) {
        VocabInsertTask itasks[16];
        pthread_t itids[16];
        int32_t isp = 0;
        for (uint32_t s = 0; s < 16u; s++) {
            itasks[s].v_map = v_map;
            itasks[s].seg_mask = v_seg_mask;
            itasks[s].seg_shift = v_seg_shift;
            itasks[s].seg_and = v_seg_and;
            itasks[s].arena = v_arena_buf;
            itasks[s].slices = vtasks;
            itasks[s].num_slices = v_nslices;
            itasks[s].seg_id = s;
            itasks[s].unique_inserted = 0;
        }
        for (uint32_t s = 1; s < 16u; s++) {
            if (pthread_create(&itids[isp], NULL, bpe_vocab_insert_worker, &itasks[s]) == 0) isp++;
            else bpe_vocab_insert_worker(&itasks[s]);
        }
        bpe_vocab_insert_worker(&itasks[0]);
        for (int32_t i = 0; i < isp; i++) pthread_join(itids[i], NULL);
        for (uint32_t s = 0; s < 16u; s++) v_unique_count += itasks[s].unique_inserted;
    } else {
        for (int32_t t = 0; t < v_nslices; t++) {
            for (size_t i = 0; i < vtasks[t].count; i++) {
                v_unique_count += (size_t)bpe_vocab_seg_insert(
                    v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf,
                    vtasks[t].arena_base + vtasks[t].recs[i].off, vtasks[t].recs[i].len,
                    vtasks[t].recs[i].id, vtasks[t].recs[i].hash
                );
            }
        }
    }

    int32_t vocab_added_n = num_vocab_added < m->num_added ? num_vocab_added : m->num_added;
    if (vocab_added_n < 0) vocab_added_n = 0;
    size_t added_extra = 0;
    for (int32_t i = 0; i < vocab_added_n; i++) {
        int32_t dummy = -1;
        if (!vocab_seg_lookup(
                v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf,
                m->added_arena + m->added_entries[i].off, m->added_entries[i].len, &dummy
            )) {
            added_extra++;
        }
    }
    m->vocab_size = (int32_t)(v_unique_count + added_extra);

    int16_t cp_to_byte[324];
    if (is_sp_mode) {
        static const char HEX_UP[16] = "0123456789ABCDEF";
        for (int b = 0; b < 256; b++) {
            uint8_t btok[6] = {'<', '0', 'x', (uint8_t)HEX_UP[(b >> 4) & 0xF], (uint8_t)HEX_UP[b & 0xF], '>'};
            int32_t tid = -1;
            if (!vocab_seg_lookup(v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf, btok, 6u, &tid)) {
                goto fail_all;
            }
            m->sp_byte_to_id[b] = tid;
        }
        static const uint8_t SP_UNDER[3] = {0xE2u, 0x96u, 0x81u};
        int32_t sp_u_id = -1;
        if (!vocab_seg_lookup(v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf, SP_UNDER, 3u, &sp_u_id)) {
            goto fail_all;
        }
        m->sp_ascii_to_id[' '] = sp_u_id;
        for (int c = 0; c < 128; c++) {
            if (c == ' ') continue;
            uint8_t ch = (uint8_t)c;
            int32_t tid = -1;
            if (vocab_seg_lookup(v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf, &ch, 1u, &tid)) {
                m->sp_ascii_to_id[c] = tid;
            } else {
                m->sp_ascii_to_id[c] = m->sp_byte_to_id[c];
            }
        }
        size_t cp_count = 0;
        for (int32_t t = 0; t < v_nslices; t++) {
            uint32_t base_off = vtasks[t].arena_base;
            for (size_t i = 0; i < vtasks[t].count; i++) {
                uint32_t rlen = vtasks[t].recs[i].len;
                if (rlen < 2u || rlen > 4u) continue;
                const uint8_t *p = v_arena_buf + base_off + vtasks[t].recs[i].off;
                if (p[0] < 0x80u) continue;
                uint32_t cp = 0;
                if (decode_utf8_cp(p, 0, rlen, &cp) == rlen) cp_count++;
            }
        }
        uint32_t cp_slots = next_pow2_u32(cp_count * 2u + 64u);
        m->sp_cp_map = (SpCpSlot *)calloc(cp_slots, sizeof(SpCpSlot));
        if (!m->sp_cp_map) goto fail_all;
        m->sp_cp_mask = cp_slots - 1u;
        for (int32_t t = 0; t < v_nslices; t++) {
            uint32_t base_off = vtasks[t].arena_base;
            for (size_t i = 0; i < vtasks[t].count; i++) {
                uint32_t rlen = vtasks[t].recs[i].len;
                if (rlen < 2u || rlen > 4u) continue;
                const uint8_t *p = v_arena_buf + base_off + vtasks[t].recs[i].off;
                if (p[0] < 0x80u) continue;
                uint32_t cp = 0;
                if (decode_utf8_cp(p, 0, rlen, &cp) == rlen) {
                    sp_cp_insert(m->sp_cp_map, m->sp_cp_mask, cp, vtasks[t].recs[i].id);
                }
            }
        }
    } else {
        uint16_t byte_to_cp[256];
        init_bytelevel_tables(byte_to_cp, cp_to_byte);
        for (int b = 0; b < 256; b++) {
            uint8_t enc[4];
            size_t elen = bpe_encode_utf8(byte_to_cp[b], enc);
            int32_t tid = -1;
            if (!vocab_seg_lookup(v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf, enc, elen, &tid)) {
                goto fail_all;
            }
            m->byte_to_id[b] = tid;
        }
    }

    /* 3. Locate merges inner bounds and parse + lookup in parallel across pthreads. */
    size_t m_inner_start = 0, m_inner_end = merges_len;
    skip_ws(merges_json, merges_len, &m_inner_start);
    if (m_inner_start >= merges_len || merges_json[m_inner_start] != '[') goto fail_all;
    m_inner_start++;
    while (m_inner_end > m_inner_start) {
        uint8_t c = merges_json[m_inner_end - 1];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') m_inner_end--;
        else break;
    }
    if (m_inner_end <= m_inner_start || merges_json[m_inner_end - 1] != ']') goto fail_all;
    m_inner_end--;

    size_t m_first = m_inner_start;
    skip_ws(merges_json, m_inner_end, &m_first);
    uint8_t m_marker = (m_first < m_inner_end && merges_json[m_first] == '[') ? '[' : '"';

    size_t m_cuts[17];
    m_nslices = bpe_split_json_entries(merges_json, m_inner_start, m_inner_end, m_marker, threads, m_cuts);
    pthread_t mtids[16];
    int32_t m_spawned = 0;
    for (int32_t t = 0; t < m_nslices; t++) {
        mtasks[t].json = merges_json;
        mtasks[t].start = m_cuts[t];
        mtasks[t].end = m_cuts[t + 1];
        mtasks[t].v_map = v_map;
        mtasks[t].v_seg_mask = v_seg_mask;
        mtasks[t].v_seg_shift = v_seg_shift;
        mtasks[t].v_seg_and = v_seg_and;
        mtasks[t].v_arena = v_arena_buf;
        mtasks[t].is_sp_mode = is_sp_mode;
    }
    for (int32_t t = 1; t < m_nslices; t++) {
        if (pthread_create(&mtids[m_spawned], NULL, bpe_merge_parse_worker, &mtasks[t]) == 0) m_spawned++;
        else bpe_merge_parse_worker(&mtasks[t]);
    }
    bpe_merge_parse_worker(&mtasks[0]);
    for (int32_t i = 0; i < m_spawned; i++) pthread_join(mtids[i], NULL);

    size_t m_count = 0;
    size_t m_seg_totals[16] = {0};
    uint32_t rank_acc = 0;
    int m_err = 0;
    for (int32_t t = 0; t < m_nslices; t++) {
        if (mtasks[t].err) m_err = 1;
        mtasks[t].rank_base = rank_acc;
        rank_acc += mtasks[t].entries_total;
        m_count += mtasks[t].count;
        for (int s = 0; s < 16; s++) m_seg_totals[s] += mtasks[t].seg_counts[s];
        if (is_sp_mode) {
            for (int b = 0; b < 256; b++) m->sp_u_left_ok[b] |= mtasks[t].sp_u_left[b];
            for (int a = 0; a < 128; a++) {
                m->sp_cross[a][0] |= mtasks[t].sp_cross[a][0];
                m->sp_cross[a][1] |= mtasks[t].sp_cross[a][1];
            }
        }
    }
    if (is_sp_mode) m->sp_u_left_ok[' '] = 1u;
    if (m_err) goto fail_all;

    int m_segmented = (m_count >= 4096u && threads > 1);
    if (m_segmented) {
        size_t max_seg = 0;
        for (int s = 0; s < 16; s++) if (m_seg_totals[s] > max_seg) max_seg = m_seg_totals[s];
        uint32_t seg_sz = next_pow2_u32((max_seg * 3u) / 2u + 64u);
        m->merges = (MergeSlot *)alloc_hash_table((size_t)seg_sz * 16u * sizeof(MergeSlot), 0);
        if (!m->merges) goto fail_all;
        m->merge_seg_mask = seg_sz - 1u;
        m->merge_seg_shift = log2_pow2_u32(seg_sz);
        m->merge_seg_and = 15u;

        MergeInsertTask mitasks[16];
        pthread_t mitids[16];
        int32_t misp = 0;
        for (uint32_t s = 0; s < 16u; s++) {
            mitasks[s].merges = m->merges;
            mitasks[s].seg_mask = m->merge_seg_mask;
            mitasks[s].seg_shift = m->merge_seg_shift;
            mitasks[s].seg_and = m->merge_seg_and;
            mitasks[s].slices = mtasks;
            mitasks[s].num_slices = m_nslices;
            mitasks[s].seg_id = s;
        }
        for (uint32_t s = 1; s < 16u; s++) {
            if (pthread_create(&mitids[misp], NULL, bpe_merge_insert_worker, &mitasks[s]) == 0) misp++;
            else bpe_merge_insert_worker(&mitasks[s]);
        }
        bpe_merge_insert_worker(&mitasks[0]);
        for (int32_t i = 0; i < misp; i++) pthread_join(mitids[i], NULL);
    } else {
        uint32_t m_slots_n = next_pow2_u32(m_count * 2u + 64u);
        m->merges = (MergeSlot *)malloc((size_t)m_slots_n * sizeof(MergeSlot));
        if (!m->merges) goto fail_all;
        m->merge_seg_mask = m_slots_n - 1u;
        m->merge_seg_shift = 0u;
        m->merge_seg_and = 0u;
        MergeInsertTask mitask = {m->merges, m->merge_seg_mask, 0u, 0u, mtasks, m_nslices, 0u};
        bpe_merge_insert_worker(&mitask);
    }

    for (int32_t t = 0; t < m_nslices; t++) {
        free(mtasks[t].recs);
        mtasks[t].recs = NULL;
    }

    /* 4. Build direct raw-byte vocab table (merge-verified for SP-BPE and ignore_merges == 0). */
    {
        DirectDecodeTask dtasks[16];
        memset(dtasks, 0, sizeof(dtasks));
        pthread_t dtids[16];
        int32_t dsp = 0;
        for (int32_t t = 0; t < v_nslices; t++) {
            dtasks[t].v_arena = v_arena_buf;
            dtasks[t].v_slice = &vtasks[t];
            dtasks[t].cp_to_byte = is_sp_mode ? NULL : cp_to_byte;
            dtasks[t].model = m;
            dtasks[t].is_sp_mode = is_sp_mode;
            dtasks[t].verify_merges = (is_sp_mode || !m->ignore_merges) ? 1 : 0;
        }
        for (int32_t t = 1; t < v_nslices; t++) {
            if (pthread_create(&dtids[dsp], NULL, bpe_direct_decode_worker, &dtasks[t]) == 0) dsp++;
            else bpe_direct_decode_worker(&dtasks[t]);
        }
        bpe_direct_decode_worker(&dtasks[0]);
        for (int32_t i = 0; i < dsp; i++) pthread_join(dtids[i], NULL);

        size_t d_total_arena = 0, d_count = 0;
        size_t d_seg_totals[16] = {0};
        int d_err = 0, d_too_long = 0;
        for (int32_t t = 0; t < v_nslices; t++) {
            if (dtasks[t].err) d_err = 1;
            if (dtasks[t].too_long) d_too_long = 1;
            dtasks[t].arena_base = (uint32_t)d_total_arena;
            d_total_arena += dtasks[t].arena.len;
            d_count += dtasks[t].count;
            for (int s = 0; s < 16; s++) d_seg_totals[s] += dtasks[t].seg_counts[s];
        }
        /* DirectVocabSlot packs off in 24 bits (< 16 MiB) and len in 8 bits (<= 255). */
        int d_overflow = (d_total_arena >= (1u << 24)) || d_too_long;
        if (d_err || (m->ignore_merges && d_overflow)) {
            for (int32_t t = 0; t < v_nslices; t++) {
                free(dtasks[t].arena.buf);
                free(dtasks[t].recs);
            }
            goto fail_all;
        }
        if (d_count == 0 || d_overflow) {
            for (int32_t t = 0; t < v_nslices; t++) {
                free(dtasks[t].arena.buf);
                free(dtasks[t].recs);
                free(vtasks[t].recs);
                vtasks[t].recs = NULL;
            }
        } else {
            m->direct_arena = (uint8_t *)malloc(d_total_arena ? d_total_arena : 1u);
            if (!m->direct_arena) {
                for (int32_t t = 0; t < v_nslices; t++) {
                    free(dtasks[t].arena.buf);
                    free(dtasks[t].recs);
                }
                goto fail_all;
            }
            m->direct_arena_len = d_total_arena;
            for (int32_t t = 0; t < v_nslices; t++) {
                if (dtasks[t].arena.len > 0) {
                    memcpy(m->direct_arena + dtasks[t].arena_base, dtasks[t].arena.buf, dtasks[t].arena.len);
                }
                free(dtasks[t].arena.buf);
                dtasks[t].arena.buf = NULL;
            }

            int d_segmented = (d_count >= 4096u && threads > 1);
            if (d_segmented) {
                size_t max_seg = 0;
                for (int s = 0; s < 16; s++) if (d_seg_totals[s] > max_seg) max_seg = d_seg_totals[s];
                uint32_t d_seg_sz = next_pow2_u32((max_seg * 3u) / 2u + 64u);
                m->direct_vocab = (DirectVocabSlot *)alloc_hash_table(
                    (size_t)d_seg_sz * 16u * sizeof(DirectVocabSlot), 1
                );
                if (!m->direct_vocab) {
                    for (int32_t t = 0; t < v_nslices; t++) free(dtasks[t].recs);
                    goto fail_all;
                }
                m->direct_seg_mask = d_seg_sz - 1u;
                m->direct_seg_shift = log2_pow2_u32(d_seg_sz);
                m->direct_seg_and = 15u;

                DirectInsertTask ditasks[16];
                pthread_t ditids[16];
                int32_t disp = 0;
                for (uint32_t s = 0; s < 16u; s++) {
                    ditasks[s].v_map = m->direct_vocab;
                    ditasks[s].seg_mask = m->direct_seg_mask;
                    ditasks[s].seg_shift = m->direct_seg_shift;
                    ditasks[s].seg_and = m->direct_seg_and;
                    ditasks[s].arena = m->direct_arena;
                    ditasks[s].slices = dtasks;
                    ditasks[s].num_slices = v_nslices;
                    ditasks[s].seg_id = s;
                }
                for (uint32_t s = 1; s < 16u; s++) {
                    if (pthread_create(&ditids[disp], NULL, bpe_direct_insert_worker, &ditasks[s]) == 0) disp++;
                    else bpe_direct_insert_worker(&ditasks[s]);
                }
                bpe_direct_insert_worker(&ditasks[0]);
                for (int32_t i = 0; i < disp; i++) pthread_join(ditids[i], NULL);
            } else {
                uint32_t d_slots_n = next_pow2_u32(d_count * 2u + 64u);
                m->direct_vocab = (DirectVocabSlot *)calloc(d_slots_n, sizeof(DirectVocabSlot));
                if (!m->direct_vocab) {
                    for (int32_t t = 0; t < v_nslices; t++) free(dtasks[t].recs);
                    goto fail_all;
                }
                m->direct_seg_mask = d_slots_n - 1u;
                m->direct_seg_shift = 0u;
                m->direct_seg_and = 0u;
                for (int32_t t = 0; t < v_nslices; t++) {
                    for (size_t i = 0; i < dtasks[t].count; i++) {
                        bpe_direct_seg_insert(
                            m->direct_vocab, m->direct_seg_mask, 0u, 0u, m->direct_arena,
                            dtasks[t].arena_base + dtasks[t].recs[i].off, dtasks[t].recs[i].len,
                            dtasks[t].recs[i].id, dtasks[t].recs[i].hash
                        );
                    }
                }
            }
            for (int32_t t = 0; t < v_nslices; t++) {
                free(dtasks[t].recs);
                free(vtasks[t].recs);
                vtasks[t].recs = NULL;
            }
        }
    }

    free(v_map);
    free(v_arena_buf);
    return m;

fail_all:
    for (int32_t t = 0; t < v_nslices; t++) {
        free(vtasks[t].arena.buf);
        free(vtasks[t].recs);
    }
    for (int32_t t = 0; t < m_nslices; t++) free(mtasks[t].recs);
    free(v_map);
    free(v_arena_buf);
    bpe_model_free(m);
    return NULL;
}

/* ---------------------- Unicode 15.0.0 NFC Normalizer -------------------- */

#define HANGUL_SBASE  0xAC00u
#define HANGUL_LBASE  0x1100u
#define HANGUL_VBASE  0x1161u
#define HANGUL_TBASE  0x11A7u
#define HANGUL_LCOUNT 19u
#define HANGUL_VCOUNT 21u
#define HANGUL_TCOUNT 28u
#define HANGUL_NCOUNT (HANGUL_VCOUNT * HANGUL_TCOUNT)
#define HANGUL_SCOUNT (HANGUL_LCOUNT * HANGUL_NCOUNT)

static uint8_t nfc_ccc(uint32_t cp) {
    if (cp < 0x0300u) return 0u;
    uint32_t lo = 0u, hi = NFC_CCC_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t k = NFC_CCC[mid] >> 8;
        if (k < cp) lo = mid + 1u;
        else if (k > cp) hi = mid;
        else return (uint8_t)(NFC_CCC[mid] & 0xFFu);
    }
    return 0u;
}

static const NfcDecompEntry *nfc_find_decomp(uint32_t cp) {
    if (cp < 0x00C0u) return NULL;
    uint32_t lo = 0u, hi = NFC_DECOMP_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t k = NFC_DECOMP[mid].cp;
        if (k < cp) lo = mid + 1u;
        else if (k > cp) hi = mid;
        else return &NFC_DECOMP[mid];
    }
    return NULL;
}

static uint32_t nfc_find_compose(uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 21) | (uint64_t)b;
    uint32_t lo = 0u, hi = NFC_COMPOSE_COUNT;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t k = NFC_COMPOSE[mid].pair;
        if (k < key) lo = mid + 1u;
        else if (k > key) hi = mid;
        else return NFC_COMPOSE[mid].cp;
    }
    return 0u;
}

static void nfc_decompose_cp(uint32_t cp, uint32_t *out, size_t *out_n) {
    if (cp >= HANGUL_SBASE && cp < HANGUL_SBASE + HANGUL_SCOUNT) {
        uint32_t sidx = cp - HANGUL_SBASE;
        out[(*out_n)++] = HANGUL_LBASE + sidx / HANGUL_NCOUNT;
        out[(*out_n)++] = HANGUL_VBASE + (sidx % HANGUL_NCOUNT) / HANGUL_TCOUNT;
        uint32_t t = sidx % HANGUL_TCOUNT;
        if (t != 0u) out[(*out_n)++] = HANGUL_TBASE + t;
        return;
    }
    const NfcDecompEntry *e = nfc_find_decomp(cp);
    if (!e) {
        out[(*out_n)++] = cp;
        return;
    }
    nfc_decompose_cp(e->d0, out, out_n);
    if (e->d1 != 0u) nfc_decompose_cp(e->d1, out, out_n);
}

int bpe_nfc_normalize_utf8(
    const uint8_t *src, size_t len, uint8_t *stack_buf, size_t stack_cap,
    uint8_t **out_buf, size_t *out_len
) {
    *out_buf = stack_buf;
    *out_len = 0;
    if (len == 0) return 0;
    if (len > (SIZE_MAX / 4u) / sizeof(uint32_t)) return -1;

    uint32_t stack_cps[1024];
    size_t max_cps = len * 4u;
    uint32_t *cps = (max_cps <= 1024u) ? stack_cps : (uint32_t *)malloc(max_cps * sizeof(uint32_t));
    if (!cps) return -1;

    /* 1. UTF-8 decode + canonical decomposition (NFD). */
    size_t n = 0, p = 0;
    while (p < len) {
        uint8_t b0 = src[p];
        if (b0 < 0x80u) {
            cps[n++] = (uint32_t)b0;
            p++;
            continue;
        }
        uint32_t cp = 0;
        size_t clen = decode_utf8_cp(src, p, len, &cp);
        if (clen == 0) {
            if (cps != stack_cps) free(cps);
            return -1;
        }
        nfc_decompose_cp(cp, cps, &n);
        p += clen;
    }

    /* 2. Canonical ordering (stable insertion sort over non-starter runs). */
    size_t i = 0;
    while (i < n) {
        if (nfc_ccc(cps[i]) == 0u) { i++; continue; }
        size_t j = i + 1u;
        while (j < n && nfc_ccc(cps[j]) != 0u) {
            uint32_t c = cps[j];
            uint8_t cc = nfc_ccc(c);
            size_t k = j;
            while (k > i && nfc_ccc(cps[k - 1u]) > cc) {
                cps[k] = cps[k - 1u];
                k--;
            }
            cps[k] = c;
            j++;
        }
        i = j;
    }

    /* 3. Canonical composition in place (Hangul L/V/T + NFC_COMPOSE). */
    size_t out_n = 0;
    if (n > 0) {
        out_n = 1u;
        uint8_t last_cc = nfc_ccc(cps[0]);
        size_t starter_idx = (last_cc == 0u) ? 0u : SIZE_MAX;
        for (size_t idx = 1u; idx < n; idx++) {
            uint32_t ch = cps[idx];
            uint8_t ch_cc = nfc_ccc(ch);
            if (starter_idx != SIZE_MAX && (last_cc == 0u || last_cc < ch_cc)) {
                uint32_t st = cps[starter_idx];
                if (st >= HANGUL_LBASE && st < HANGUL_LBASE + HANGUL_LCOUNT &&
                    ch >= HANGUL_VBASE && ch < HANGUL_VBASE + HANGUL_VCOUNT) {
                    cps[starter_idx] =
                        HANGUL_SBASE + ((st - HANGUL_LBASE) * HANGUL_VCOUNT + (ch - HANGUL_VBASE)) * HANGUL_TCOUNT;
                    continue;
                }
                if (st >= HANGUL_SBASE && st < HANGUL_SBASE + HANGUL_SCOUNT &&
                    ((st - HANGUL_SBASE) % HANGUL_TCOUNT) == 0u &&
                    ch > HANGUL_TBASE && ch < HANGUL_TBASE + HANGUL_TCOUNT) {
                    cps[starter_idx] = st + (ch - HANGUL_TBASE);
                    continue;
                }
                uint32_t comp = nfc_find_compose(st, ch);
                if (comp != 0u) {
                    cps[starter_idx] = comp;
                    continue;
                }
            }
            if (ch_cc == 0u) starter_idx = out_n;
            cps[out_n++] = ch;
            last_cc = ch_cc;
        }
    }

    /* 4. Encode NFC codepoints back to UTF-8. */
    size_t max_bytes = out_n * 4u;
    uint8_t *dst = (max_bytes <= stack_cap) ? stack_buf : (uint8_t *)malloc(max_bytes ? max_bytes : 1u);
    if (!dst) {
        if (cps != stack_cps) free(cps);
        return -1;
    }
    size_t w = 0;
    for (size_t idx = 0; idx < out_n; idx++) {
        w += bpe_encode_utf8(cps[idx], dst + w);
    }
    if (cps != stack_cps) free(cps);
    *out_buf = dst;
    *out_len = w;
    return 0;
}
