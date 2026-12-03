/*
 * Minimal RFC-8259 JSON parser, field locator, and parallel quote-parity slicer for tokenizer.json.
 */
#include "bpe_types.h"
#ifdef __SSE2__
#include <emmintrin.h>
#endif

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

size_t bpe_encode_utf8(uint32_t cp, uint8_t *dst) {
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

int bpe_bytebuf_reserve(ByteBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 1024;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
    if (!nb) return -1;
    b->buf = nb;
    b->cap = ncap;
    return 0;
}

int bpe_parse_json_string(const uint8_t *s, size_t len, size_t *pos, ByteBuf *out) {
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
            if (bpe_bytebuf_reserve(out, n) != 0) return -1;
            memcpy(out->buf + out->len, s + i, n);
            out->len += n;
            i = run;
            continue;
        }
        i++;
        if (i >= len) return -1;
        uint8_t esc = s[i++];
        if (bpe_bytebuf_reserve(out, 4) != 0) return -1;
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
                out->len += bpe_encode_utf8(cp, out->buf + out->len);
                break;
            }
            default: return -1;
        }
    }
    return -1;
}

int bpe_parse_json_string_view(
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
            if (bpe_parse_json_string(s, len, pos, scratch) != 0) return -1;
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

int bpe_parse_json_int32(const uint8_t *s, size_t len, size_t *pos, int32_t *out) {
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
        if (bpe_parse_json_string(s, end, &pos, &key) != 0) break;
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

int bpe_split_json_entries(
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
