/*
 * Parallel BPE model table builder and inline NFC normalizer (-O0).
 */
#define _DEFAULT_SOURCE
#include "bpe_tables.h"
#include <limits.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

/* ---------------------- Inline Unicode 15.0.0 NFC normalizer ------------- */

#if !defined(BPE_NO_NFC)
#include "bpe_nfc_table.h"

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
#endif

static void *alloc_hash_table(size_t nbytes, int zero_init) {
    if (nbytes == 0) nbytes = 64u;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2u << 20)) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, 2u << 20, nbytes) != 0) return NULL;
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

/* ---------------------- Model creation & teardown ------------------------ */

void bpe_model_free(BpeModel *m) {
    if (!m) return;
    free(m->sp_cp_map);
    free(m->ascii_pair);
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

typedef void (*BpeTeamFn)(int32_t tid, int32_t nthreads, void *ctx);

typedef struct BpeModelTeam BpeModelTeam;

typedef struct {
    BpeModelTeam *team;
    int32_t       tid;
} BpeTeamArg;

struct BpeModelTeam {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    BpeTeamFn       fn;
    void           *ctx;
    int32_t         nthreads;
    int32_t         nworkers;
    int32_t         gen;
    int32_t         remaining;
    int             stop;
    int             inited;
    pthread_t       tids[15];
    BpeTeamArg      args[15];
};

static void *bpe_team_worker(void *arg) {
    BpeTeamArg *a = (BpeTeamArg *)arg;
    BpeModelTeam *tm = a->team;
    int32_t tid = a->tid;
    int32_t my_gen = 0;
    for (;;) {
        int32_t g = __atomic_load_n(&tm->gen, __ATOMIC_ACQUIRE);
        if (g == my_gen) {
            for (int spin = 0; spin < 2048; spin++) {
                g = __atomic_load_n(&tm->gen, __ATOMIC_ACQUIRE);
                if (g != my_gen) break;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
        if (g == my_gen) {
            pthread_mutex_lock(&tm->mu);
            while ((g = __atomic_load_n(&tm->gen, __ATOMIC_ACQUIRE)) == my_gen) {
                pthread_cond_wait(&tm->cv_work, &tm->mu);
            }
            pthread_mutex_unlock(&tm->mu);
        }
        if (__atomic_load_n(&tm->stop, __ATOMIC_ACQUIRE)) break;
        my_gen = g;
        tm->fn(tid, tm->nthreads, tm->ctx);
        if (__atomic_sub_fetch(&tm->remaining, 1, __ATOMIC_ACQ_REL) == 0) {
            pthread_mutex_lock(&tm->mu);
            pthread_cond_signal(&tm->cv_done);
            pthread_mutex_unlock(&tm->mu);
        }
    }
    return NULL;
}

static void bpe_team_init(BpeModelTeam *tm, int32_t threads) {
    memset(tm, 0, sizeof(*tm));
    tm->nthreads = 1;
    if (threads <= 1) return;
    if (threads > 16) threads = 16;
    if (pthread_mutex_init(&tm->mu, NULL) != 0) return;
    if (pthread_cond_init(&tm->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&tm->mu);
        return;
    }
    if (pthread_cond_init(&tm->cv_done, NULL) != 0) {
        pthread_cond_destroy(&tm->cv_work);
        pthread_mutex_destroy(&tm->mu);
        return;
    }
    tm->inited = 1;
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
    for (int32_t t = 1; t < threads; t++) {
        tm->args[spawned].team = tm;
        tm->args[spawned].tid = spawned + 1;
        if (pthread_create(&tm->tids[spawned], has_attr ? &attr : NULL, bpe_team_worker, &tm->args[spawned]) == 0) {
            spawned++;
        }
    }
    if (has_attr) pthread_attr_destroy(&attr);
    tm->nworkers = spawned;
    tm->nthreads = spawned + 1;
}

static void bpe_team_run(BpeModelTeam *tm, BpeTeamFn fn, void *ctx) {
    if (tm->nworkers == 0) {
        fn(0, 1, ctx);
        return;
    }
    pthread_mutex_lock(&tm->mu);
    tm->fn = fn;
    tm->ctx = ctx;
    __atomic_store_n(&tm->remaining, tm->nworkers, __ATOMIC_RELEASE);
    __atomic_store_n(&tm->gen, tm->gen + 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&tm->cv_work);
    pthread_mutex_unlock(&tm->mu);

    fn(0, tm->nthreads, ctx);

    if (__atomic_load_n(&tm->remaining, __ATOMIC_ACQUIRE) > 0) {
        for (int spin = 0; spin < 2048; spin++) {
            if (__atomic_load_n(&tm->remaining, __ATOMIC_ACQUIRE) == 0) break;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
    if (__atomic_load_n(&tm->remaining, __ATOMIC_ACQUIRE) > 0) {
        pthread_mutex_lock(&tm->mu);
        while (__atomic_load_n(&tm->remaining, __ATOMIC_ACQUIRE) > 0) {
            pthread_cond_wait(&tm->cv_done, &tm->mu);
        }
        pthread_mutex_unlock(&tm->mu);
    }
}

static void bpe_team_destroy(BpeModelTeam *tm) {
    if (!tm->inited) return;
    if (tm->nworkers > 0) {
        pthread_mutex_lock(&tm->mu);
        __atomic_store_n(&tm->stop, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&tm->gen, tm->gen + 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&tm->cv_work);
        pthread_mutex_unlock(&tm->mu);
        for (int32_t i = 0; i < tm->nworkers; i++) pthread_join(tm->tids[i], NULL);
    }
    pthread_cond_destroy(&tm->cv_done);
    pthread_cond_destroy(&tm->cv_work);
    pthread_mutex_destroy(&tm->mu);
    tm->inited = 0;
}

typedef struct {
    const uint8_t *buf;
    size_t         start;
    size_t         end;
    size_t         quotes;
} QuoteCountTask;

typedef struct {
    QuoteCountTask *v_tasks;
    int32_t         v_n;
    QuoteCountTask *m_tasks;
    int32_t         m_n;
} DualQuoteCtx;

static void team_dual_quote_fn(int32_t tid, int32_t nt, void *ctx) {
    DualQuoteCtx *c = (DualQuoteCtx *)ctx;
    (void)nt;
    if (tid < c->v_n) c->v_tasks[tid].quotes = bpe_count_unescaped_quotes(c->v_tasks[tid].buf, c->v_tasks[tid].start, c->v_tasks[tid].end);
    if (tid < c->m_n) c->m_tasks[tid].quotes = bpe_count_unescaped_quotes(c->m_tasks[tid].buf, c->m_tasks[tid].start, c->m_tasks[tid].end);
}

static int bpe_finalize_json_cuts(
    const uint8_t *s, size_t inner_start, size_t inner_end, uint8_t entry_marker,
    const QuoteCountTask *qtasks, int32_t T, size_t *out_cuts
) {
    if (T <= 1) {
        out_cuts[0] = inner_start;
        out_cuts[1] = inner_end;
        return 1;
    }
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

typedef struct {
    VocabSliceTask *tasks;
    int32_t         n;
    uint8_t        *arena_dst;
} VocabPhaseCtx;

static void team_vocab_parse_fn(int32_t tid, int32_t nt, void *ctx) {
    VocabPhaseCtx *c = (VocabPhaseCtx *)ctx;
    for (int32_t t = tid; t < c->n; t += nt) bpe_vocab_parse_worker(&c->tasks[t]);
}

static void team_vocab_copy_fn(int32_t tid, int32_t nt, void *ctx) {
    VocabPhaseCtx *c = (VocabPhaseCtx *)ctx;
    for (int32_t t = tid; t < c->n; t += nt) {
        if (c->tasks[t].arena.len > 0) {
            memcpy(c->arena_dst + c->tasks[t].arena_base, c->tasks[t].arena.buf, c->tasks[t].arena.len);
        }
        free(c->tasks[t].arena.buf);
        c->tasks[t].arena.buf = NULL;
    }
}

static void team_vocab_insert_fn(int32_t tid, int32_t nt, void *ctx) {
    VocabInsertTask *tasks = (VocabInsertTask *)ctx;
    for (uint32_t s = (uint32_t)tid; s < 16u; s += (uint32_t)nt) bpe_vocab_insert_worker(&tasks[s]);
}

typedef struct {
    MergeSliceTask *tasks;
    int32_t         n;
} MergePhaseCtx;

static void team_merge_parse_fn(int32_t tid, int32_t nt, void *ctx) {
    MergePhaseCtx *c = (MergePhaseCtx *)ctx;
    for (int32_t t = tid; t < c->n; t += nt) bpe_merge_parse_worker(&c->tasks[t]);
}

static void team_merge_insert_fn(int32_t tid, int32_t nt, void *ctx) {
    MergeInsertTask *tasks = (MergeInsertTask *)ctx;
    for (uint32_t s = (uint32_t)tid; s < 16u; s += (uint32_t)nt) bpe_merge_insert_worker(&tasks[s]);
}

typedef struct {
    BpeModel       *model;
    MergeSliceTask *mtasks;
    int32_t         m_nslices;
} AsciiPairPhaseCtx;

static void team_ascii_pair_fn(int32_t tid, int32_t nt, void *ctx) {
    AsciiPairPhaseCtx *c = (AsciiPairPhaseCtx *)ctx;
    for (int32_t t = tid; t < c->m_nslices; t += nt) {
        free(c->mtasks[t].recs);
        c->mtasks[t].recs = NULL;
    }
    if (c->model->ascii_pair) {
        int r0 = (tid * 128) / nt;
        int r1 = ((tid + 1) * 128) / nt;
        if (r1 > r0) bpe_build_ascii_pair_rows(c->model, r0, r1);
    }
}

typedef struct {
    DirectDecodeTask *tasks;
    int32_t           n;
    uint8_t          *arena_dst;
} DirectPhaseCtx;

static void team_direct_decode_fn(int32_t tid, int32_t nt, void *ctx) {
    DirectPhaseCtx *c = (DirectPhaseCtx *)ctx;
    for (int32_t t = tid; t < c->n; t += nt) bpe_direct_decode_worker(&c->tasks[t]);
}

static void team_direct_copy_fn(int32_t tid, int32_t nt, void *ctx) {
    DirectPhaseCtx *c = (DirectPhaseCtx *)ctx;
    for (int32_t t = tid; t < c->n; t += nt) {
        if (c->tasks[t].arena.len > 0) {
            memcpy(c->arena_dst + c->tasks[t].arena_base, c->tasks[t].arena.buf, c->tasks[t].arena.len);
        }
        free(c->tasks[t].arena.buf);
        c->tasks[t].arena.buf = NULL;
    }
}

static void team_direct_insert_fn(int32_t tid, int32_t nt, void *ctx) {
    DirectInsertTask *tasks = (DirectInsertTask *)ctx;
    for (uint32_t s = (uint32_t)tid; s < 16u; s += (uint32_t)nt) bpe_direct_insert_worker(&tasks[s]);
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
    for (int i = 0; i < 1024; i++) {
        m->added_2b_head[i] = -1;
        m->added_3b_head[i] = -1;
    }
    for (int i = 0; i < 4096; i++) m->added_8p_head[i] = -1;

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
        int all_ge2 = 1;
        int common_b1 = -1;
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
                if (b0 < 0x80u) {
                    m->added_ascii_lut[b0 & 0x0Fu] |= (uint8_t)(1u << (b0 >> 4));
                } else {
                    m->added_has_non_ascii = 1;
                }
                if (is_sp_mode || b0 < 0x80u) {
                    if (m->num_added_starts < 8) m->added_starts[m->num_added_starts] = b0;
                    m->num_added_starts++;
                }
            }
            if (alen == 1) {
                all_ge2 = 0;
                m->trig1[b0] |= 1u;
                m->added_1b_id[b0] = m->added_entries[i].id;
            } else if (alen == 2) {
                uint8_t b1 = m->added_arena[s0 + 1];
                if (common_b1 < 0) common_b1 = (int)b1;
                else if (common_b1 != (int)b1) all_ge2 = 0;
                uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
                uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
                m->trig1[b0] |= 2u;
                m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                m->added_entries[i].next = m->added_2b_head[bucket];
                m->added_2b_head[bucket] = i;
            } else if (alen < 8u) {
                uint8_t b1 = m->added_arena[s0 + 1];
                if (common_b1 < 0) common_b1 = (int)b1;
                else if (common_b1 != (int)b1) all_ge2 = 0;
                uint8_t b2 = m->added_arena[s0 + 2];
                uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
                uint32_t bucket = (((((uint32_t)b0 * 257u) ^ (uint32_t)b1) * 257u) ^ (uint32_t)b2) & 1023u;
                m->trig1[b0] |= 2u;
                m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                m->added_entries[i].next = m->added_3b_head[bucket];
                m->added_3b_head[bucket] = i;
            } else {
                uint8_t b1 = m->added_arena[s0 + 1];
                if (common_b1 < 0) common_b1 = (int)b1;
                else if (common_b1 != (int)b1) all_ge2 = 0;
                uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
                uint64_t w8;
                memcpy(&w8, m->added_arena + s0, 8);
                uint32_t bucket = (uint32_t)hash_u64(w8) & 4095u;
                m->trig1[b0] |= 2u;
                m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                if (m->added_8p_head[bucket] < 0) {
                    m->added_8p_lcp_off[bucket] = (uint32_t)s0;
                    m->added_8p_lcp_len[bucket] = alen;
                } else {
                    uint32_t max_l = m->added_8p_lcp_len[bucket];
                    if (alen < max_l) max_l = alen;
                    const uint8_t *ref = m->added_arena + m->added_8p_lcp_off[bucket];
                    const uint8_t *cur = m->added_arena + s0;
                    uint32_t lcp = 0u;
                    while (lcp < max_l && ref[lcp] == cur[lcp]) lcp++;
                    m->added_8p_lcp_len[bucket] = lcp;
                }
                m->added_entries[i].next = m->added_8p_head[bucket];
                m->added_8p_head[bucket] = i;
            }
        }
        if (all_ge2 && m->num_added_starts == 1 && (is_sp_mode || !m->added_has_non_ascii) && common_b1 >= 0) {
            m->has_single_2b_prefix = 1;
            m->added_common_b1 = (uint8_t)common_b1;
        }
    }

    /* 2. Locate vocab & merges inner bounds, then spin up one persistent pthread team for all build phases. */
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

    size_t m_inner_start = 0, m_inner_end = merges_len;
    skip_ws(merges_json, merges_len, &m_inner_start);
    if (m_inner_start >= merges_len || merges_json[m_inner_start] != '[') { bpe_model_free(m); return NULL; }
    m_inner_start++;
    while (m_inner_end > m_inner_start) {
        uint8_t c = merges_json[m_inner_end - 1];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') m_inner_end--;
        else break;
    }
    if (m_inner_end <= m_inner_start || merges_json[m_inner_end - 1] != ']') { bpe_model_free(m); return NULL; }
    m_inner_end--;

    size_t m_first = m_inner_start;
    skip_ws(merges_json, m_inner_end, &m_first);
    uint8_t m_marker = (m_first < m_inner_end && merges_json[m_first] == '[') ? '[' : '"';

    BpeModelTeam team;
    bpe_team_init(&team, threads);
    int32_t team_t = team.nthreads;

    /* Fused quote-count phase for both vocab and merges in one parallel barrier. */
    QuoteCountTask v_qtasks[16], m_qtasks[16];
    int32_t v_qt = (team_t > 1 && (v_inner_end - v_inner_start) >= 65536u) ? team_t : 1;
    int32_t m_qt = (team_t > 1 && (m_inner_end - m_inner_start) >= 65536u) ? team_t : 1;
    if (v_qt > 1) {
        size_t span = v_inner_end - v_inner_start;
        for (int32_t t = 0; t < v_qt; t++) {
            v_qtasks[t].buf = vocab_json;
            v_qtasks[t].start = v_inner_start + (span * (size_t)t) / (size_t)v_qt;
            v_qtasks[t].end = v_inner_start + (span * (size_t)(t + 1)) / (size_t)v_qt;
            v_qtasks[t].quotes = 0;
        }
    }
    if (m_qt > 1) {
        size_t span = m_inner_end - m_inner_start;
        for (int32_t t = 0; t < m_qt; t++) {
            m_qtasks[t].buf = merges_json;
            m_qtasks[t].start = m_inner_start + (span * (size_t)t) / (size_t)m_qt;
            m_qtasks[t].end = m_inner_start + (span * (size_t)(t + 1)) / (size_t)m_qt;
            m_qtasks[t].quotes = 0;
        }
    }
    if (v_qt > 1 || m_qt > 1) {
        DualQuoteCtx dq_ctx = {v_qtasks, v_qt > 1 ? v_qt : 0, m_qtasks, m_qt > 1 ? m_qt : 0};
        bpe_team_run(&team, team_dual_quote_fn, &dq_ctx);
    }

    size_t v_cuts[17], m_cuts[17];
    int32_t v_nslices = bpe_finalize_json_cuts(vocab_json, v_inner_start, v_inner_end, '"', v_qtasks, v_qt, v_cuts);
    int32_t m_nslices = bpe_finalize_json_cuts(merges_json, m_inner_start, m_inner_end, m_marker, m_qtasks, m_qt, m_cuts);

    VocabSliceTask vtasks[16];
    memset(vtasks, 0, sizeof(vtasks));
    for (int32_t t = 0; t < v_nslices; t++) {
        vtasks[t].json = vocab_json;
        vtasks[t].start = v_cuts[t];
        vtasks[t].end = v_cuts[t + 1];
        vtasks[t].is_sp_mode = is_sp_mode;
    }
    VocabPhaseCtx vp_ctx = {vtasks, v_nslices, NULL};
    bpe_team_run(&team, team_vocab_parse_fn, &vp_ctx);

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

    if (v_err || v_total_arena > UINT32_MAX - 16) goto fail_all;
    v_arena_buf = (uint8_t *)malloc(v_total_arena ? v_total_arena : 1u);
    if (!v_arena_buf) goto fail_all;
    vp_ctx.arena_dst = v_arena_buf;
    bpe_team_run(&team, team_vocab_copy_fn, &vp_ctx);

    int v_segmented = (v_count >= 4096u && team_t > 1);
    uint32_t v_seg_sz, v_seg_mask, v_seg_shift, v_seg_and;
    if (v_segmented) {
        size_t max_seg = 0;
        for (int s = 0; s < 16; s++) if (v_seg_totals[s] > max_seg) max_seg = v_seg_totals[s];
        v_seg_sz = next_pow2_u32((max_seg * 4u) / 3u + 64u);
        v_seg_mask = v_seg_sz - 1u;
        v_seg_shift = log2_pow2_u32(v_seg_sz);
        v_seg_and = 15u;
        v_map = (VocabSlot *)alloc_hash_table((size_t)v_seg_sz * 16u * sizeof(VocabSlot), 0);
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
        bpe_team_run(&team, team_vocab_insert_fn, itasks);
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
        for (int32_t t = 0; t < v_nslices; t++) cp_count += vtasks[t].sp_cp_count;
        uint32_t cp_slots = next_pow2_u32(cp_count * 2u + 64u);
        m->sp_cp_map = (SpCpSlot *)calloc(cp_slots, sizeof(SpCpSlot));
        if (!m->sp_cp_map) goto fail_all;
        m->sp_cp_mask = cp_slots - 1u;
        bpe_sp_cp_populate(m->sp_cp_map, m->sp_cp_mask, vtasks, v_nslices);
        for (int32_t t = 0; t < v_nslices; t++) {
            free(vtasks[t].sp_cps);
            vtasks[t].sp_cps = NULL;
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

    /* 3. Parse merges and populate merge hash table on the persistent pthread team. */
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
    MergePhaseCtx mp_ctx = {mtasks, m_nslices};
    bpe_team_run(&team, team_merge_parse_fn, &mp_ctx);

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

    int m_segmented = (m_count >= 4096u && team_t > 1);
    if (m_segmented) {
        size_t max_seg = 0;
        for (int s = 0; s < 16; s++) if (m_seg_totals[s] > max_seg) max_seg = m_seg_totals[s];
        uint32_t seg_sz = next_pow2_u32((max_seg * 4u) / 3u + 64u);
        m->merges = (MergeSlot *)alloc_hash_table((size_t)seg_sz * 16u * sizeof(MergeSlot), 0);
        if (!m->merges) goto fail_all;
        m->merge_seg_mask = seg_sz - 1u;
        m->merge_seg_shift = log2_pow2_u32(seg_sz);
        m->merge_seg_and = 15u;

        MergeInsertTask mitasks[16];
        for (uint32_t s = 0; s < 16u; s++) {
            mitasks[s].merges = m->merges;
            mitasks[s].seg_mask = m->merge_seg_mask;
            mitasks[s].seg_shift = m->merge_seg_shift;
            mitasks[s].seg_and = m->merge_seg_and;
            mitasks[s].slices = mtasks;
            mitasks[s].num_slices = m_nslices;
            mitasks[s].seg_id = s;
        }
        bpe_team_run(&team, team_merge_insert_fn, mitasks);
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

    m->ascii_pair = (AsciiPairMerge *)malloc(128u * 128u * sizeof(AsciiPairMerge));
    {
        AsciiPairPhaseCtx ap_ctx = {m, mtasks, m_nslices};
        bpe_team_run(&team, team_ascii_pair_fn, &ap_ctx);
    }

    /* 4. Build direct raw-byte vocab table only when ignore_merges != 0 (required for correctness; when
     *    ignore_merges == 0, worker caches + fast stack merge already match Rust bit-for-bit and skipping
     *    saves ~35-55 ms of merge-verification work on 262k-vocab SP-BPE models like Gemma 4). */
    if (!m->ignore_merges) {
        for (int32_t t = 0; t < v_nslices; t++) {
            free(vtasks[t].recs);
            vtasks[t].recs = NULL;
        }
    } else {
        DirectDecodeTask dtasks[16];
        memset(dtasks, 0, sizeof(dtasks));
        for (int32_t t = 0; t < v_nslices; t++) {
            dtasks[t].v_arena = v_arena_buf;
            dtasks[t].v_slice = &vtasks[t];
            dtasks[t].cp_to_byte = is_sp_mode ? NULL : cp_to_byte;
            dtasks[t].model = m;
            dtasks[t].is_sp_mode = is_sp_mode;
            dtasks[t].verify_merges = (is_sp_mode || !m->ignore_merges) ? 1 : 0;
        }
        DirectPhaseCtx dp_ctx = {dtasks, v_nslices, NULL};
        bpe_team_run(&team, team_direct_decode_fn, &dp_ctx);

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
            dp_ctx.arena_dst = m->direct_arena;
            bpe_team_run(&team, team_direct_copy_fn, &dp_ctx);

            int d_segmented = (d_count >= 4096u && team_t > 1);
            if (d_segmented) {
                size_t max_seg = 0;
                for (int s = 0; s < 16; s++) if (d_seg_totals[s] > max_seg) max_seg = d_seg_totals[s];
                uint32_t d_seg_sz = next_pow2_u32((max_seg * 4u) / 3u + 64u);
                m->direct_vocab = (DirectVocabSlot *)alloc_hash_table(
                    (size_t)d_seg_sz * 16u * sizeof(DirectVocabSlot), 0
                );
                if (!m->direct_vocab) {
                    for (int32_t t = 0; t < v_nslices; t++) free(dtasks[t].recs);
                    goto fail_all;
                }
                m->direct_seg_mask = d_seg_sz - 1u;
                m->direct_seg_shift = log2_pow2_u32(d_seg_sz);
                m->direct_seg_and = 15u;

                DirectInsertTask ditasks[16];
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
                bpe_team_run(&team, team_direct_insert_fn, ditasks);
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

    bpe_team_destroy(&team);
    free(v_map);
    free(v_arena_buf);
    return m;

fail_all:
    bpe_team_destroy(&team);
    for (int32_t t = 0; t < v_nslices; t++) {
        free(vtasks[t].arena.buf);
        free(vtasks[t].recs);
        free(vtasks[t].sp_cps);
    }
    for (int32_t t = 0; t < m_nslices; t++) free(mtasks[t].recs);
    free(v_map);
    free(v_arena_buf);
    bpe_model_free(m);
    return NULL;
}

/* ---------------------- Once-per-run tokenizer.json field locator -------- */

static int skip_json_string(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        uint8_t c = s[i++];
        if (c == '"') { *pos = i; return 0; }
        if (c == '\\') { if (i >= len) return -1; i++; }
    }
    return -1;
}

static int skip_json_value(const uint8_t *s, size_t len, size_t *pos) {
    skip_ws(s, len, pos);
    size_t i = *pos;
    if (i >= len) return -1;
    uint8_t c = s[i];
    if (c == '"') return skip_json_string(s, len, pos);
    if (c == '{' || c == '[') {
        int depth = 1;
        i++;
        while (i < len && depth > 0) {
            uint8_t ch = s[i];
            if (ch == '"') {
                *pos = i;
                if (skip_json_string(s, len, pos) != 0) return -1;
                i = *pos;
                continue;
            }
            if (ch == '{' || ch == '[') depth++;
            else if (ch == '}' || ch == ']') depth--;
            i++;
        }
        if (depth != 0) return -1;
        *pos = i;
        return 0;
    }
    while (i < len) {
        uint8_t ch = s[i];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        i++;
    }
    if (i == *pos) return -1;
    *pos = i;
    return 0;
}

static int enter_object_field(const uint8_t *s, size_t start, size_t end, const char *target, size_t *val_start) {
    size_t pos = start;
    skip_ws(s, end, &pos);
    if (pos >= end || s[pos] != '{') return -1;
    pos++;
    size_t tlen = strlen(target);
    ByteBuf key = {0};
    int rc = -1;
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == '}') break;
        key.len = 0;
        if (bpe_parse_json_string(s, end, &pos, &key) != 0) break;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') break;
        pos++;
        skip_ws(s, end, &pos);
        if (key.len == tlen && memcmp(key.buf, target, tlen) == 0) {
            *val_start = pos;
            rc = 0;
            break;
        }
        if (skip_json_value(s, end, &pos) != 0) break;
        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else break;
    }
    free(key.buf);
    return rc;
}

static int locate_eof_merges_end(const uint8_t *s, size_t len, size_t vs, size_t *out_end) {
    size_t p = len;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != '}') return -1;
    p--;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != '}') return -1;
    p--;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != ']') return -1;
    *out_end = p;
    return 0;
}

static int locate_fast_vocab_merges(
    const uint8_t *json, size_t json_len, size_t v_start,
    size_t *vocab_end, size_t *merges_start, size_t *merges_end
) {
    size_t p = v_start + 1;
    while (p < json_len) {
        const uint8_t *rb = (const uint8_t *)memchr(json + p, '}', json_len - p);
        if (!rb) return -1;
        size_t rb_pos = (size_t)(rb - json);
        size_t q = rb_pos + 1;
        skip_ws(json, json_len, &q);
        if (q < json_len && json[q] == ',') {
            q++;
            skip_ws(json, json_len, &q);
            if (q + 8u <= json_len && memcmp(json + q, "\"merges\"", 8u) == 0) {
                q += 8u;
                skip_ws(json, json_len, &q);
                if (q < json_len && json[q] == ':') {
                    q++;
                    skip_ws(json, json_len, &q);
                    if (q < json_len && json[q] == '[') {
                        size_t tail_end = 0;
                        if (locate_eof_merges_end(json, json_len, q, &tail_end) == 0) {
                            *vocab_end = rb_pos + 1;
                            *merges_start = q;
                            *merges_end = tail_end;
                            return 0;
                        }
                    }
                }
            }
        }
        p = rb_pos + 1;
    }
    return -1;
}

int bpe_locate_model_fields(
    const uint8_t *json, size_t json_len,
    size_t *vocab_start, size_t *vocab_end, size_t *merges_start, size_t *merges_end,
    int allow_tail_fast
) {
    size_t pos = 0;
    if (enter_object_field(json, 0, json_len, "model", &pos) != 0) return -1;
    if (pos >= json_len || json[pos] != '{') return -1;
    pos++;
    ByteBuf key = {0};
    int found_vocab = 0, found_merges = 0;
    while (pos < json_len) {
        skip_ws(json, json_len, &pos);
        if (pos < json_len && json[pos] == '}') break;
        key.len = 0;
        if (bpe_parse_json_string(json, json_len, &pos, &key) != 0) break;
        skip_ws(json, json_len, &pos);
        if (pos >= json_len || json[pos] != ':') break;
        pos++;
        skip_ws(json, json_len, &pos);
        size_t vs = pos;
        if (allow_tail_fast && !found_vocab && !found_merges && key.len == 5u &&
            memcmp(key.buf, "vocab", 5u) == 0 && vs < json_len && json[vs] == '{') {
            size_t ve = 0, ms = 0, me = 0;
            if (locate_fast_vocab_merges(json, json_len, vs, &ve, &ms, &me) == 0) {
                *vocab_start = vs;
                *vocab_end = ve;
                *merges_start = ms;
                *merges_end = me;
                found_vocab = 1;
                found_merges = 1;
                break;
            }
        }
        if (allow_tail_fast && found_vocab && !found_merges && key.len == 6u &&
            memcmp(key.buf, "merges", 6u) == 0 && vs < json_len && json[vs] == '[') {
            size_t tail_end = 0;
            if (locate_eof_merges_end(json, json_len, vs, &tail_end) == 0) {
                *merges_start = vs;
                *merges_end = tail_end;
                found_merges = 1;
                break;
            }
        }
        if (skip_json_value(json, json_len, &pos) != 0) break;
        size_t ve = pos;
        if (!found_vocab && key.len == 5u && memcmp(key.buf, "vocab", 5u) == 0) {
            *vocab_start = vs;
            *vocab_end = ve;
            found_vocab = 1;
        } else if (!found_merges && key.len == 6u && memcmp(key.buf, "merges", 6u) == 0) {
            *merges_start = vs;
            *merges_end = ve;
            found_merges = 1;
        }
        if (found_vocab && found_merges) break;
        skip_ws(json, json_len, &pos);
        if (pos < json_len && json[pos] == ',') pos++;
        else break;
    }
    free(key.buf);
    if (!found_vocab) return -2;
    if (!found_merges) return -3;
    return 0;
}
