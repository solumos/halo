/*
 * Minimal RFC-8259 JSON string/int parsers, tokenizer.json field locator, and parallel quote-parity slicer.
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
