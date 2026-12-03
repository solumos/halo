/*
 * Parallel RFC-8259 JSON parser and BPE model table builder (ByteLevel & SentencePiece-BPE)
 * constructing COW-shared vocab, merge, direct-lookup, and added-token tables across pthreads.
 */
#include "bpe_types.h"
#ifdef __SSE2__
#include <emmintrin.h>
#endif

/* ---------------------- Minimal RFC-8259 JSON parser --------------------- */

static inline void skip_ws(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    *pos = i;
}

static int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static int parse_hex4(const uint8_t *s, size_t len, size_t pos, uint32_t *out) {
    if (pos + 4 > len) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int d = hex_val(s[pos + (size_t)i]);
        if (d < 0) return -1;
        v = (v << 4) | (uint32_t)d;
    }
    *out = v;
    return 0;
}

static size_t encode_utf8(uint32_t cp, uint8_t *dst) {
    if (cp <= 0x7Fu) {
        dst[0] = (uint8_t)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    dst[0] = (uint8_t)(0xF0u | (cp >> 18));
    dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

static int bytebuf_reserve(ByteBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 1024;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
    if (!nb) return -1;
    b->buf = nb;
    b->cap = ncap;
    return 0;
}

static int parse_json_string(const uint8_t *s, size_t len, size_t *pos, ByteBuf *out) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        uint8_t c = s[i];
        if (c == '"') { *pos = i + 1; return 0; }
        if (c != '\\') {
            size_t run = i;
            while (run < len && s[run] != '"' && s[run] != '\\') run++;
            size_t n = run - i;
            if (bytebuf_reserve(out, n) != 0) return -1;
            memcpy(out->buf + out->len, s + i, n);
            out->len += n;
            i = run;
            continue;
        }
        i++;
        if (i >= len) return -1;
        uint8_t esc = s[i++];
        if (bytebuf_reserve(out, 4) != 0) return -1;
        switch (esc) {
            case '"':  out->buf[out->len++] = '"';  break;
            case '\\': out->buf[out->len++] = '\\'; break;
            case '/':  out->buf[out->len++] = '/';  break;
            case 'b':  out->buf[out->len++] = '\b'; break;
            case 'f':  out->buf[out->len++] = '\f'; break;
            case 'n':  out->buf[out->len++] = '\n'; break;
            case 'r':  out->buf[out->len++] = '\r'; break;
            case 't':  out->buf[out->len++] = '\t'; break;
            case 'u': {
                uint32_t cp = 0;
                if (parse_hex4(s, len, i, &cp) != 0) return -1;
                i += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= len && s[i] == '\\' && s[i + 1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(s, len, i + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        i += 6;
                    }
                }
                out->len += encode_utf8(cp, out->buf + out->len);
                break;
            }
            default: return -1;
        }
    }
    return -1;
}

static int parse_json_string_view(
    const uint8_t *s, size_t len, size_t *pos, const uint8_t **out_ptr, size_t *out_len, ByteBuf *scratch
) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    size_t start = i + 1;
    size_t p = start;
    while (p < len) {
        uint8_t c = s[p];
        if (c == '"') {
            *out_ptr = s + start;
            *out_len = p - start;
            *pos = p + 1;
            return 0;
        }
        if (c == '\\') {
            scratch->len = 0;
            if (parse_json_string(s, len, pos, scratch) != 0) return -1;
            *out_ptr = scratch->buf;
            *out_len = scratch->len;
            return 0;
        }
        p++;
    }
    return -1;
}

static int skip_json_string(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
#ifdef __SSE2__
    const __m128i v_quote = _mm_set1_epi8('"');
    const __m128i v_slash = _mm_set1_epi8('\\');
#endif
    while (i < len) {
#ifdef __SSE2__
        while (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
            int mask = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_slash)));
            if (mask != 0) {
                i += (size_t)__builtin_ctz((unsigned)mask);
                break;
            }
            i += 16;
        }
        if (i >= len) break;
#endif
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

static int parse_json_int32(const uint8_t *s, size_t len, size_t *pos, int32_t *out) {
    skip_ws(s, len, pos);
    size_t i = *pos;
    if (i >= len) return -1;
    int neg = 0;
    if (s[i] == '-') { neg = 1; i++; }
    if (i >= len || s[i] < '0' || s[i] > '9') return -1;
    int64_t v = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (int64_t)(s[i] - '0');
        if (v > INT32_MAX) return -1;
        i++;
    }
    *pos = i;
    *out = neg ? (int32_t)(-v) : (int32_t)v;
    return 0;
}

static int find_object_field(
    const uint8_t *s, size_t start, size_t end, const char *target, size_t *val_start, size_t *val_end
) {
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
        if (parse_json_string(s, end, &pos, &key) != 0) break;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') break;
        pos++;
        skip_ws(s, end, &pos);
        size_t vs = pos;
        if (skip_json_value(s, end, &pos) != 0) break;
        size_t ve = pos;
        if (key.len == tlen && memcmp(key.buf, target, tlen) == 0) {
            *val_start = vs;
            *val_end = ve;
            rc = 0;
            break;
        }
        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else break;
    }
    free(key.buf);
    return rc;
}

int bpe_locate_model_fields(
    const uint8_t *json, size_t json_len,
    size_t *vocab_start, size_t *vocab_end, size_t *merges_start, size_t *merges_end
) {
    size_t ms = 0, me = 0;
    if (find_object_field(json, 0, json_len, "model", &ms, &me) != 0) return -1;
    if (find_object_field(json, ms, me, "vocab", vocab_start, vocab_end) != 0) return -2;
    if (find_object_field(json, ms, me, "merges", merges_start, merges_end) != 0) return -3;
    return 0;
}

/* ---------------------- Vocab maps & ByteLevel bijection ----------------- */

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

static int vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    for (;;) {
        VocabSlot *sl = &slots[base + pos];
        if (sl->hash == 0) {
            sl->hash = h;
            sl->off = off;
            sl->len = len;
            sl->id = id;
            return 1;
        }
        if (sl->hash == h && sl->len == len && memcmp(arena + sl->off, arena + off, len) == 0) {
            sl->id = id;
            return 0;
        }
        pos = (pos + 1u) & seg_mask;
    }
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

static int decode_bytelevel_bytes(
    const int16_t cp_to_byte[324], const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap
) {
    size_t i = 0, out = 0;
    while (i < src_len) {
        if (out >= dst_cap) return -1;
        uint32_t cp;
        uint8_t c = src[i];
        if (c < 0x80u) {
            cp = c;
            i++;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < src_len && (src[i + 1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(src[i + 1] & 0x3Fu);
            i += 2;
        } else {
            return -1;
        }
        if (cp >= 324u || cp_to_byte[cp] < 0) return -1;
        dst[out++] = (uint8_t)cp_to_byte[cp];
    }
    return (int)out;
}

static inline int is_sp_byte_token(const uint8_t *p, size_t len) {
    if (len != 6u || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return 0;
    uint8_t h0 = p[3], h1 = p[4];
    int ok0 = (h0 >= '0' && h0 <= '9') || (h0 >= 'A' && h0 <= 'F');
    int ok1 = (h1 >= '0' && h1 <= '9') || (h1 >= 'A' && h1 <= 'F');
    return ok0 && ok1;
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
    uint32_t off;
    uint32_t len;
    int32_t  id;
    uint64_t hash;
} RawVocabRec;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t  merged;
} MergeRec;

static inline int is_unescaped_quote(const uint8_t *s, size_t p) {
    if (s[p] != '"') return 0;
    size_t bs = 0;
    while (p > bs && s[p - 1 - bs] == '\\') bs++;
    return (bs & 1u) == 0u;
}

typedef struct {
    const uint8_t *buf;
    size_t         start;
    size_t         end;
    size_t         quotes;
} QuoteCountTask;

static void *quote_count_worker(void *arg) {
    QuoteCountTask *t = (QuoteCountTask *)arg;
    const uint8_t *s = t->buf;
    size_t q = 0;
    for (size_t i = t->start; i < t->end; i++) {
        if (s[i] == '"' && is_unescaped_quote(s, i)) q++;
    }
    t->quotes = q;
    return NULL;
}

static int split_json_entries(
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
        size_t p = qtasks[t].start;
        int ins = in_str[t];
        while (p < inner_end) {
            if (!ins && s[p] == entry_marker) break;
            if (s[p] == '"' && is_unescaped_quote(s, p)) ins ^= 1;
            p++;
        }
        if (p < inner_end && p > synced[n_slices - 1]) synced[n_slices++] = p;
    }
    synced[n_slices] = inner_end;
    for (int32_t i = 0; i <= n_slices; i++) out_cuts[i] = synced[i];
    return n_slices;
}

typedef struct {
    const uint8_t *json;
    size_t         start;
    size_t         end;
    ByteBuf        arena;
    RawVocabRec   *recs;
    size_t         count;
    size_t         cap;
    size_t         seg_counts[16];
    uint32_t       arena_base;
    int            err;
} VocabSliceTask;

static void *vocab_parse_worker(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    t->cap = (end - pos) / 12 + 256;
    t->recs = (RawVocabRec *)malloc(t->cap * sizeof(RawVocabRec));
    if (!t->recs || bytebuf_reserve(&t->arena, (end - pos) / 2 + 256) != 0) {
        t->err = -1;
        return NULL;
    }
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] == '}') break;
        size_t koff = t->arena.len;
        if (parse_json_string(s, end, &pos, &t->arena) != 0) { t->err = -1; return NULL; }
        size_t klen = t->arena.len - koff;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') { t->err = -1; return NULL; }
        pos++;
        int32_t tid = 0;
        if (parse_json_int32(s, end, &pos, &tid) != 0 || tid < 0) { t->err = -1; return NULL; }
        if (t->count == t->cap) {
            size_t ncap = t->cap * 2;
            RawVocabRec *nr = (RawVocabRec *)realloc(t->recs, ncap * sizeof(RawVocabRec));
            if (!nr) { t->err = -1; return NULL; }
            t->recs = nr;
            t->cap = ncap;
        }
        uint64_t h = hash_bytes(t->arena.buf + koff, klen);
        t->recs[t->count].off = (uint32_t)koff;
        t->recs[t->count].len = (uint32_t)klen;
        t->recs[t->count].id = tid;
        t->recs[t->count].hash = h;
        t->count++;
        t->seg_counts[(uint32_t)(h >> 60)]++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end && s[pos] == '}') break;
        else if (pos < end) { t->err = -1; return NULL; }
    }
    return NULL;
}

typedef struct {
    VocabSlot      *v_map;
    uint32_t        seg_mask;
    uint32_t        seg_shift;
    uint32_t        seg_and;
    const uint8_t  *arena;
    VocabSliceTask *slices;
    int32_t         num_slices;
    uint32_t        seg_id;
    size_t          unique_inserted;
} VocabInsertTask;

static void *vocab_insert_worker(void *arg) {
    VocabInsertTask *t = (VocabInsertTask *)arg;
    uint32_t seg = t->seg_id;
    size_t uniq = 0;
    for (int32_t s = 0; s < t->num_slices; s++) {
        VocabSliceTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t h = sl->recs[i].hash;
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            uniq += (size_t)vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, h
            );
        }
    }
    t->unique_inserted = uniq;
    return NULL;
}

typedef struct {
    const uint8_t     *v_arena;
    const VocabSliceTask *v_slice;
    const int16_t     *cp_to_byte;
    ByteBuf            arena;
    RawVocabRec       *recs;
    size_t             count;
    size_t             seg_counts[16];
    uint32_t           arena_base;
    int                err;
} DirectDecodeTask;

static void *direct_decode_worker(void *arg) {
    DirectDecodeTask *t = (DirectDecodeTask *)arg;
    const VocabSliceTask *vs = t->v_slice;
    uint32_t base_off = vs->arena_base;
    t->recs = (RawVocabRec *)malloc((vs->count ? vs->count : 1u) * sizeof(RawVocabRec));
    ByteBuf dec_buf = {0};
    if (!t->recs || bytebuf_reserve(&t->arena, vs->count * 6u + 256u) != 0 || bytebuf_reserve(&dec_buf, 1024u) != 0) {
        free(dec_buf.buf);
        t->err = -1;
        return NULL;
    }
    size_t d_count = 0;
    for (size_t i = 0; i < vs->count; i++) {
        uint32_t rlen = vs->recs[i].len;
        if (rlen == 0) continue;
        if (rlen > dec_buf.cap && bytebuf_reserve(&dec_buf, rlen - dec_buf.len) != 0) {
            free(dec_buf.buf);
            t->err = -1;
            return NULL;
        }
        int dlen = decode_bytelevel_bytes(
            t->cp_to_byte, t->v_arena + base_off + vs->recs[i].off, rlen, dec_buf.buf, dec_buf.cap
        );
        if (dlen > 0) {
            size_t doff = t->arena.len;
            if (bytebuf_reserve(&t->arena, (size_t)dlen) != 0) {
                free(dec_buf.buf);
                t->err = -1;
                return NULL;
            }
            memcpy(t->arena.buf + doff, dec_buf.buf, (size_t)dlen);
            t->arena.len += (size_t)dlen;
            uint64_t h = hash_bytes(dec_buf.buf, (size_t)dlen);
            t->recs[d_count].off = (uint32_t)doff;
            t->recs[d_count].len = (uint32_t)dlen;
            t->recs[d_count].id = vs->recs[i].id;
            t->recs[d_count].hash = h;
            d_count++;
            t->seg_counts[(uint32_t)(h >> 60)]++;
        }
    }
    free(dec_buf.buf);
    t->count = d_count;
    return NULL;
}

typedef struct {
    VocabSlot        *v_map;
    uint32_t          seg_mask;
    uint32_t          seg_shift;
    uint32_t          seg_and;
    const uint8_t    *arena;
    DirectDecodeTask *slices;
    int32_t           num_slices;
    uint32_t          seg_id;
} DirectInsertTask;

static void *direct_insert_worker(void *arg) {
    DirectInsertTask *t = (DirectInsertTask *)arg;
    uint32_t seg = t->seg_id;
    for (int32_t s = 0; s < t->num_slices; s++) {
        DirectDecodeTask *sl = &t->slices[s];
        uint32_t base_off = sl->arena_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t h = sl->recs[i].hash;
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            vocab_seg_insert(
                t->v_map, t->seg_mask, t->seg_shift, t->seg_and,
                t->arena, base_off + sl->recs[i].off, sl->recs[i].len, sl->recs[i].id, h
            );
        }
    }
    return NULL;
}

typedef struct {
    const uint8_t   *json;
    size_t           start;
    size_t           end;
    const VocabSlot *v_map;
    uint32_t         v_seg_mask;
    uint32_t         v_seg_shift;
    uint32_t         v_seg_and;
    const uint8_t   *v_arena;
    int32_t          is_sp_mode;
    uint8_t          sp_u_left[256];
    uint64_t         sp_cross[128][2];
    MergeRec        *recs;
    size_t           count;
    size_t           cap;
    uint32_t         entries_total;
    size_t           seg_counts[16];
    uint32_t         rank_base;
    int              err;
} MergeSliceTask;

static void *merge_parse_worker(void *arg) {
    MergeSliceTask *t = (MergeSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    t->cap = (end - pos) / 10 + 256;
    t->recs = (MergeRec *)malloc(t->cap * sizeof(MergeRec));
    if (!t->recs) { t->err = -1; return NULL; }
    ByteBuf sc1 = {0}, sc2 = {0}, combined = {0};
    uint32_t local_rank = 0;

    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] == ']') break;
        const uint8_t *p1 = NULL, *p2 = NULL;
        size_t l1 = 0, l2 = 0;
        if (s[pos] == '[') {
            pos++;
            skip_ws(s, end, &pos);
            if (parse_json_string_view(s, end, &pos, &p1, &l1, &sc1) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ',') { t->err = -1; break; }
            pos++;
            skip_ws(s, end, &pos);
            if (parse_json_string_view(s, end, &pos, &p2, &l2, &sc2) != 0) { t->err = -1; break; }
            skip_ws(s, end, &pos);
            if (pos >= end || s[pos] != ']') { t->err = -1; break; }
            pos++;
        } else if (s[pos] == '"') {
            const uint8_t *p_all = NULL;
            size_t l_all = 0;
            if (parse_json_string_view(s, end, &pos, &p_all, &l_all, &sc1) != 0) { t->err = -1; break; }
            const uint8_t *sp = (const uint8_t *)memchr(p_all, ' ', l_all);
            if (!sp) { t->err = -1; break; }
            p1 = p_all;
            l1 = (size_t)(sp - p_all);
            p2 = sp + 1;
            l2 = l_all - l1 - 1;
        } else {
            t->err = -1;
            break;
        }

        int32_t id1 = -1, id2 = -1, id12 = -1;
        if (vocab_seg_lookup(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p1, l1, &id1) &&
            vocab_seg_lookup(t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, p2, l2, &id2)) {
            uint8_t stack_comb[256];
            uint8_t *cbuf = stack_comb;
            if (l1 + l2 > sizeof(stack_comb)) {
                combined.len = 0;
                if (bytebuf_reserve(&combined, l1 + l2) != 0) { t->err = -1; break; }
                cbuf = combined.buf;
            }
            memcpy(cbuf, p1, l1);
            memcpy(cbuf + l1, p2, l2);
            if (vocab_seg_lookup(
                    t->v_map, t->v_seg_mask, t->v_seg_shift, t->v_seg_and, t->v_arena, cbuf, l1 + l2, &id12
                )) {
                if (t->is_sp_mode) {
                    if (is_sp_byte_token(p1, l1) || is_sp_byte_token(p2, l2)) {
                        t->err = -2;
                        break;
                    }
                    int p2_is_u = (l2 >= 3u && p2[0] == 0xE2u && p2[1] == 0x96u && p2[2] == 0x81u);
                    if (l1 >= 1u && p2_is_u) {
                        t->sp_u_left[p1[l1 - 1u]] = 1u;
                    }
                    int a_idx = -1, b_idx = -1;
                    if (l1 >= 1u && p1[l1 - 1u] < 0x80u && p1[l1 - 1u] != ' ') {
                        a_idx = (int)p1[l1 - 1u];
                    } else if (l1 >= 3u && p1[l1 - 3u] == 0xE2u && p1[l1 - 2u] == 0x96u && p1[l1 - 1u] == 0x81u) {
                        a_idx = ' ';
                    }
                    if (l2 >= 1u && p2[0] < 0x80u && p2[0] != ' ') {
                        b_idx = (int)p2[0];
                    } else if (p2_is_u) {
                        b_idx = ' ';
                    }
                    if (a_idx >= 0 && b_idx >= 0) {
                        t->sp_cross[a_idx][b_idx >> 6] |= (1ULL << (b_idx & 63));
                    }
                }
                if (t->count == t->cap) {
                    size_t ncap = t->cap * 2;
                    MergeRec *nm = (MergeRec *)realloc(t->recs, ncap * sizeof(MergeRec));
                    if (!nm) { t->err = -1; break; }
                    t->recs = nm;
                    t->cap = ncap;
                }
                uint64_t k = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
                t->recs[t->count].key = k;
                t->recs[t->count].rank = local_rank;
                t->recs[t->count].merged = id12;
                t->count++;
                t->seg_counts[(uint32_t)(hash_u64(k) >> 60)]++;
            }
        }
        local_rank++;

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end && s[pos] == ']') break;
        else if (pos < end) { t->err = -1; break; }
    }

    t->entries_total = local_rank;
    free(sc1.buf);
    free(sc2.buf);
    free(combined.buf);
    return NULL;
}

typedef struct {
    MergeSlot      *merges;
    uint32_t        seg_mask;
    uint32_t        seg_shift;
    uint32_t        seg_and;
    MergeSliceTask *slices;
    int32_t         num_slices;
    uint32_t        seg_id;
} MergeInsertTask;

static void *merge_insert_worker(void *arg) {
    MergeInsertTask *t = (MergeInsertTask *)arg;
    uint32_t seg = t->seg_id;
    uint32_t seg_sz = t->seg_mask + 1u;
    uint32_t base = seg << t->seg_shift;
    for (uint32_t i = 0; i < seg_sz; i++) t->merges[base + i].key = MERGE_EMPTY_KEY;

    for (int32_t s = 0; s < t->num_slices; s++) {
        MergeSliceTask *sl = &t->slices[s];
        uint32_t rbase = sl->rank_base;
        for (size_t i = 0; i < sl->count; i++) {
            uint64_t k = sl->recs[i].key;
            uint64_t h = hash_u64(k);
            if (((uint32_t)(h >> 60) & t->seg_and) != seg) continue;
            uint32_t pos = (uint32_t)h & t->seg_mask;
            uint32_t rank = rbase + sl->recs[i].rank;
            for (;;) {
                MergeSlot *ms = &t->merges[base + pos];
                if (ms->key == MERGE_EMPTY_KEY) {
                    ms->key = k;
                    ms->rank = rank;
                    ms->merged = sl->recs[i].merged;
                    break;
                }
                if (ms->key == k) {
                    if (rank < ms->rank) {
                        ms->rank = rank;
                        ms->merged = sl->recs[i].merged;
                    }
                    break;
                }
                pos = (pos + 1u) & t->seg_mask;
            }
        }
    }
    return NULL;
}

BpeModel *bpe_model_create(
    const uint8_t *vocab_json, size_t vocab_len,
    const uint8_t *merges_json, size_t merges_len,
    int32_t regex_mode, int32_t ignore_merges, int32_t has_nfc,
    const uint8_t *added_data, const int32_t *added_offsets, int32_t num_added, int32_t num_vocab_added,
    int32_t num_threads
) {
    if (regex_mode < BPE_REGEX_QWEN3 || regex_mode > BPE_REGEX_SP_REPLACE_SPACE) return NULL;
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->regex_mode = regex_mode;
    m->ignore_merges = ignore_merges ? 1 : 0;
    m->has_nfc = has_nfc ? 1 : 0;
    int is_sp_mode = (regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
    for (int i = 0; i < 256; i++) {
        m->byte_to_id[i] = -1;
        m->sp_byte_to_id[i] = -1;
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
            if (!(m->scan_flags[b0] & 1u)) {
                m->scan_flags[b0] |= 1u;
                if (m->num_added_starts < 4) m->added_starts[m->num_added_starts] = b0;
                m->num_added_starts++;
            }
            if (alen == 1) {
                m->trig1[b0] |= 1u;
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
    int32_t v_nslices = split_json_entries(vocab_json, v_inner_start, v_inner_end, '"', threads, v_cuts);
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
        if (pthread_create(&vtids[v_spawned], NULL, vocab_parse_worker, &vtasks[t]) == 0) v_spawned++;
        else vocab_parse_worker(&vtasks[t]);
    }
    vocab_parse_worker(&vtasks[0]);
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
        v_seg_sz = next_pow2_u32(max_seg * 2u + 16u);
        v_seg_mask = v_seg_sz - 1u;
        v_seg_shift = log2_pow2_u32(v_seg_sz);
        v_seg_and = 15u;
        v_map = (VocabSlot *)calloc((size_t)v_seg_sz * 16u, sizeof(VocabSlot));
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
            if (pthread_create(&itids[isp], NULL, vocab_insert_worker, &itasks[s]) == 0) isp++;
            else vocab_insert_worker(&itasks[s]);
        }
        vocab_insert_worker(&itasks[0]);
        for (int32_t i = 0; i < isp; i++) pthread_join(itids[i], NULL);
        for (uint32_t s = 0; s < 16u; s++) v_unique_count += itasks[s].unique_inserted;
    } else {
        for (int32_t t = 0; t < v_nslices; t++) {
            for (size_t i = 0; i < vtasks[t].count; i++) {
                v_unique_count += (size_t)vocab_seg_insert(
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
        int16_t cp_to_byte[324];
        init_bytelevel_tables(byte_to_cp, cp_to_byte);
        for (int b = 0; b < 256; b++) {
            uint8_t enc[4];
            size_t elen = encode_utf8(byte_to_cp[b], enc);
            int32_t tid = -1;
            if (!vocab_seg_lookup(v_map, v_seg_mask, v_seg_shift, v_seg_and, v_arena_buf, enc, elen, &tid)) {
                goto fail_all;
            }
            m->byte_to_id[b] = tid;
        }
        if (m->ignore_merges) {
            DirectDecodeTask dtasks[16];
            memset(dtasks, 0, sizeof(dtasks));
            pthread_t dtids[16];
            int32_t dsp = 0;
            for (int32_t t = 0; t < v_nslices; t++) {
                dtasks[t].v_arena = v_arena_buf;
                dtasks[t].v_slice = &vtasks[t];
                dtasks[t].cp_to_byte = cp_to_byte;
            }
            for (int32_t t = 1; t < v_nslices; t++) {
                if (pthread_create(&dtids[dsp], NULL, direct_decode_worker, &dtasks[t]) == 0) dsp++;
                else direct_decode_worker(&dtasks[t]);
            }
            direct_decode_worker(&dtasks[0]);
            for (int32_t i = 0; i < dsp; i++) pthread_join(dtids[i], NULL);

            size_t d_total_arena = 0, d_count = 0;
            size_t d_seg_totals[16] = {0};
            int d_err = 0;
            for (int32_t t = 0; t < v_nslices; t++) {
                if (dtasks[t].err) d_err = 1;
                dtasks[t].arena_base = (uint32_t)d_total_arena;
                d_total_arena += dtasks[t].arena.len;
                d_count += dtasks[t].count;
                for (int s = 0; s < 16; s++) d_seg_totals[s] += dtasks[t].seg_counts[s];
            }
            if (d_err || d_total_arena > UINT32_MAX - 16) {
                for (int32_t t = 0; t < v_nslices; t++) {
                    free(dtasks[t].arena.buf);
                    free(dtasks[t].recs);
                }
                goto fail_all;
            }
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
                uint32_t d_seg_sz = next_pow2_u32(max_seg * 2u + 16u);
                m->direct_vocab = (VocabSlot *)calloc((size_t)d_seg_sz * 16u, sizeof(VocabSlot));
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
                    if (pthread_create(&ditids[disp], NULL, direct_insert_worker, &ditasks[s]) == 0) disp++;
                    else direct_insert_worker(&ditasks[s]);
                }
                direct_insert_worker(&ditasks[0]);
                for (int32_t i = 0; i < disp; i++) pthread_join(ditids[i], NULL);
            } else {
                uint32_t d_slots_n = next_pow2_u32(d_count * 2u + 64u);
                m->direct_vocab = (VocabSlot *)calloc(d_slots_n, sizeof(VocabSlot));
                if (!m->direct_vocab) {
                    for (int32_t t = 0; t < v_nslices; t++) free(dtasks[t].recs);
                    goto fail_all;
                }
                m->direct_seg_mask = d_slots_n - 1u;
                m->direct_seg_shift = 0u;
                m->direct_seg_and = 0u;
                for (int32_t t = 0; t < v_nslices; t++) {
                    for (size_t i = 0; i < dtasks[t].count; i++) {
                        vocab_seg_insert(
                            m->direct_vocab, m->direct_seg_mask, 0u, 0u, m->direct_arena,
                            dtasks[t].arena_base + dtasks[t].recs[i].off, dtasks[t].recs[i].len,
                            dtasks[t].recs[i].id, dtasks[t].recs[i].hash
                        );
                    }
                }
            }
            for (int32_t t = 0; t < v_nslices; t++) free(dtasks[t].recs);
        }
    }

    for (int32_t t = 0; t < v_nslices; t++) {
        free(vtasks[t].recs);
        vtasks[t].recs = NULL;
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
    m_nslices = split_json_entries(merges_json, m_inner_start, m_inner_end, m_marker, threads, m_cuts);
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
        if (pthread_create(&mtids[m_spawned], NULL, merge_parse_worker, &mtasks[t]) == 0) m_spawned++;
        else merge_parse_worker(&mtasks[t]);
    }
    merge_parse_worker(&mtasks[0]);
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
        uint32_t seg_sz = next_pow2_u32(max_seg * 2u + 16u);
        m->merges = (MergeSlot *)malloc((size_t)seg_sz * 16u * sizeof(MergeSlot));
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
            if (pthread_create(&mitids[misp], NULL, merge_insert_worker, &mitasks[s]) == 0) misp++;
            else merge_insert_worker(&mitasks[s]);
        }
        merge_insert_worker(&mitasks[0]);
        for (int32_t i = 0; i < misp; i++) pthread_join(mitids[i], NULL);
    } else {
        uint32_t m_slots_n = next_pow2_u32(m_count * 2u + 64u);
        m->merges = (MergeSlot *)malloc((size_t)m_slots_n * sizeof(MergeSlot));
        if (!m->merges) goto fail_all;
        m->merge_seg_mask = m_slots_n - 1u;
        m->merge_seg_shift = 0u;
        m->merge_seg_and = 0u;
        MergeInsertTask mitask = {m->merges, m->merge_seg_mask, 0u, 0u, mtasks, m_nslices, 0u};
        merge_insert_worker(&mitask);
    }

    for (int32_t t = 0; t < m_nslices; t++) free(mtasks[t].recs);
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
