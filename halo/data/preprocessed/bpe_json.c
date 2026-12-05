/*
 * Minimal RFC-8259 JSON parser, field locator, and parallel quote-parity slicer for tokenizer.json.
 */
#include "bpe_types.h"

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
#if defined(HALO_BPE_AVX2)
    const bpe_v32c va_q = bpe_v32_splat('"');
    const bpe_v32c va_s = bpe_v32_splat('\\');
#elif defined(HALO_BPE_SSE2)
    const bpe_v16c vs_q = bpe_v16_splat('"');
    const bpe_v16c vs_s = bpe_v16_splat('\\');
#endif
    while (i < len) {
#if defined(HALO_BPE_AVX2)
        while (i + 32 <= len) {
            bpe_v32c v = bpe_v32_loadu(s + i);
            unsigned mask = bpe_v32_movemask((v == va_q) | (v == va_s));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 32;
        }
#elif defined(HALO_BPE_SSE2)
        while (i + 16 <= len) {
            bpe_v16c v = bpe_v16_loadu(s + i);
            unsigned mask = bpe_v16_movemask((v == vs_q) | (v == vs_s));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 16;
        }
#endif
        if (i >= len) break;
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
#if defined(HALO_BPE_AVX2)
        const bpe_v32c va_q = bpe_v32_splat('"');
        const bpe_v32c va_lb = bpe_v32_splat('{');
        const bpe_v32c va_rb = bpe_v32_splat('}');
        const bpe_v32c va_ls = bpe_v32_splat('[');
        const bpe_v32c va_rs = bpe_v32_splat(']');
#elif defined(HALO_BPE_SSE2)
        const bpe_v16c vs_q = bpe_v16_splat('"');
        const bpe_v16c vs_lb = bpe_v16_splat('{');
        const bpe_v16c vs_rb = bpe_v16_splat('}');
        const bpe_v16c vs_ls = bpe_v16_splat('[');
        const bpe_v16c vs_rs = bpe_v16_splat(']');
#endif
        while (i < len && depth > 0) {
#if defined(HALO_BPE_AVX2)
            while (i + 32 <= len) {
                bpe_v32c v = bpe_v32_loadu(s + i);
                unsigned mask = bpe_v32_movemask(
                    (v == va_q) | (v == va_lb) | (v == va_rb) | (v == va_ls) | (v == va_rs)
                );
                if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                i += 32;
            }
#elif defined(HALO_BPE_SSE2)
            while (i + 16 <= len) {
                bpe_v16c v = bpe_v16_loadu(s + i);
                unsigned mask = bpe_v16_movemask(
                    (v == vs_q) | (v == vs_lb) | (v == vs_rb) | (v == vs_ls) | (v == vs_rs)
                );
                if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                i += 16;
            }
#endif
            if (i >= len) break;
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

static inline int is_unescaped_quote(const uint8_t *s, size_t p) {
    if (s[p] != '"') return 0;
    size_t bs = 0;
    while (p > bs && s[p - 1 - bs] == '\\') bs++;
    return (bs & 1u) == 0u;
}

size_t bpe_count_unescaped_quotes(const uint8_t *s, size_t start, size_t end) {
    size_t i = start;
    size_t q = 0;
#if defined(HALO_BPE_AVX2)
    const bpe_v32c va_q = bpe_v32_splat('"');
    const bpe_v32c va_s = bpe_v32_splat('\\');
    while (i + 32 <= end) {
        bpe_v32c v = bpe_v32_loadu(s + i);
        unsigned qm = bpe_v32_movemask(v == va_q);
        if (qm != 0u) {
            unsigned sm = bpe_v32_movemask(v == va_s);
            if (__builtin_expect(sm == 0u, 1)) {
                if ((qm & 1u) && i > 0 && s[i - 1] == '\\') {
                    if (is_unescaped_quote(s, i)) q++;
                    qm &= ~1u;
                }
                q += (size_t)__builtin_popcount(qm);
            } else {
                while (qm != 0u) {
                    unsigned bit = (unsigned)__builtin_ctz(qm);
                    if (is_unescaped_quote(s, i + bit)) q++;
                    qm &= qm - 1u;
                }
            }
        }
        i += 32;
    }
#elif defined(HALO_BPE_SSE2)
    const bpe_v16c vs_q = bpe_v16_splat('"');
    const bpe_v16c vs_s = bpe_v16_splat('\\');
    while (i + 16 <= end) {
        bpe_v16c v = bpe_v16_loadu(s + i);
        unsigned qm = bpe_v16_movemask(v == vs_q);
        if (qm != 0u) {
            unsigned sm = bpe_v16_movemask(v == vs_s);
            if (__builtin_expect(sm == 0u, 1)) {
                if ((qm & 1u) && i > 0 && s[i - 1] == '\\') {
                    if (is_unescaped_quote(s, i)) q++;
                    qm &= ~1u;
                }
                q += (size_t)__builtin_popcount(qm);
            } else {
                while (qm != 0u) {
                    unsigned bit = (unsigned)__builtin_ctz(qm);
                    if (is_unescaped_quote(s, i + bit)) q++;
                    qm &= qm - 1u;
                }
            }
        }
        i += 16;
    }
#endif
    for (; i < end; i++) {
        if (s[i] == '"' && is_unescaped_quote(s, i)) q++;
    }
    return q;
}

size_t bpe_find_entry_sync(const uint8_t *s, size_t start, size_t end, uint8_t entry_marker, int ins) {
    size_t p = start;
    while (p < end) {
        if (!ins && s[p] == entry_marker) break;
        if (s[p] == '"' && is_unescaped_quote(s, p)) ins ^= 1;
        p++;
    }
    return p;
}
