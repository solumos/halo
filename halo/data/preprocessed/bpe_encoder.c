/*
 * Zero-copy C99 ByteLevel-BPE accelerator over PyArrow UTF-8 string buffers.
 * Handles ASCII and common NFC-invariant UTF-8 blocks directly in C99; any
 * unhandled Unicode codepoint or added token falls back to the Rust tokenizer
 * at guaranteed pre-token boundaries.
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

#include "bpe_unicode_table.h"

/* Regex family identifiers (must match bpe_encoder.py). */
#define BPE_REGEX_QWEN3            1
#define BPE_REGEX_LLAMA3           2
#define BPE_REGEX_O200K            3
#define BPE_REGEX_TEKKEN           4
#define BPE_REGEX_SP_REPLACE_SPACE 5

#define MERGE_EMPTY_KEY UINT64_MAX

/* Per-worker word cache: large enough to avoid resets over 6k-doc worker slices. */
#define WORD_CACHE_SLOTS    262144u
#define WORD_CACHE_MASK     (WORD_CACHE_SLOTS - 1u)
#define WORD_CACHE_KEY_CAP  (6u * 1024u * 1024u)
#define WORD_CACHE_VAL_CAP  (1024u * 1024u)
#define WORD_CACHE_MAX_WORD 64u

#define STACK_BPE_LIMIT 64

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t  merged;
} MergeSlot;

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t  id;
} VocabSlot;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  next;
} AddedEntry;

typedef struct {
    uint32_t cp;
    int32_t  id;
} SpCpSlot;

typedef struct {
    int32_t    regex_mode;
    int32_t    ignore_merges;
    int32_t    has_nfc;
    int32_t    vocab_size;
    int32_t    byte_to_id[256];

    /* SentencePiece-BPE tables (populated only when regex_mode == BPE_REGEX_SP_REPLACE_SPACE). */
    int32_t    sp_ascii_to_id[128];
    int32_t    sp_byte_to_id[256];
    uint8_t    sp_u_left_ok[256];
    SpCpSlot  *sp_cp_map;
    uint32_t   sp_cp_mask;

    MergeSlot *merges;
    uint32_t   merge_seg_mask;
    uint32_t   merge_seg_shift;
    uint32_t   merge_seg_and;

    /* Direct raw-byte vocab map (populated only when ignore_merges != 0). */
    VocabSlot *direct_vocab;
    uint32_t   direct_seg_mask;
    uint32_t   direct_seg_shift;
    uint32_t   direct_seg_and;
    uint8_t   *direct_arena;
    size_t     direct_arena_len;

    /* Fused per-byte fast scan flags: bit 0 = added-token start, bit 1 = byte >= 0x80. */
    uint8_t    scan_flags[256];
    uint8_t    trig1[256];       /* bit 0: len==1 exact match; bit 1: len>=2 first byte */
    uint8_t    trig2_bits[8192]; /* 65536-bit bitmap indexed by (b0 << 8) | b1 */
    uint8_t    added_starts[2];
    int32_t    num_added_starts;
    int32_t    added_pair_head[1024];
    AddedEntry *added_entries;
    uint8_t   *added_arena;
    int32_t    num_added;
} BpeModel;

typedef struct {
    uint64_t hash;
    uint32_t key_off;
    uint16_t key_len;
    uint16_t val_len;
    uint32_t val_off;
} WordCacheSlot;

typedef struct {
    WordCacheSlot *slots;
    uint8_t       *key_arena;
    size_t         key_used;
    int32_t       *val_arena;
    size_t         val_used;
} BpeWorkerCache;

typedef struct {
    int32_t *ids;
    int32_t *doc_offsets;
    int64_t  num_ids;
    int32_t  num_docs;
    int32_t  out_docs;

    int32_t *fb_doc_idx;
    int32_t *fb_insert_pos;
    int64_t *fb_byte_start;
    int64_t *fb_byte_end;
    int32_t  num_fallbacks;
    int32_t  error_code;
} BpeChunkResult;

/* ---------------------- Hashing & character classes ---------------------- */

static inline uint64_t hash_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint64_t hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)len * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i + 4 <= len) {
        uint32_t w32;
        memcpy(&w32, p + i, 4);
        h ^= (uint64_t)w32;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 4;
    }
    while (i < len) {
        h ^= (uint64_t)p[i++];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h | 1ULL; /* reserve 0 for empty slot */
}

/* Character class flags (0 = unhandled Unicode codepoint). */
#define CC_UPPER        1u
#define CC_LOWER        2u
#define CC_DIGIT        4u
#define CC_SPACE        8u
#define CC_NL           16u
#define CC_OTHER_LETTER 32u
#define CC_MARK         64u
#define CC_PUNCT        128u
#define CC_LETTER       (CC_UPPER | CC_LOWER | CC_OTHER_LETTER)
#define CC_ALNUM        (CC_LETTER | CC_DIGIT)
#define CC_NON_WS_ALNUM (CC_MARK | CC_PUNCT)

static const uint8_t ASCII_CLASS[128] = {
    /* 0x00..0x07 */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x08..0x0F */ CC_PUNCT, CC_SPACE, CC_SPACE | CC_NL, CC_SPACE, CC_SPACE, CC_SPACE | CC_NL, CC_PUNCT, CC_PUNCT,
    /* 0x10..0x17 */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x18..0x1F */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x20..0x27 */ CC_SPACE, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x28..0x2F */ CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x30..0x37 */ CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT,
    /* 0x38..0x3F */ CC_DIGIT, CC_DIGIT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x40..0x47 */ CC_PUNCT, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x48..0x4F */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x50..0x57 */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x58..0x5F */ CC_UPPER, CC_UPPER, CC_UPPER, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* 0x60..0x67 */ CC_PUNCT, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x68..0x6F */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x70..0x77 */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x78..0x7F */ CC_LOWER, CC_LOWER, CC_LOWER, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT
};

static const uint8_t NIBBLE_TO_CC[8] = {
    0u, CC_UPPER, CC_LOWER, CC_OTHER_LETTER, CC_MARK, CC_DIGIT, CC_SPACE, CC_PUNCT
};

/* Decode one valid non-ASCII UTF-8 codepoint at s[p..end). Returns byte length (2..4), or 0 if invalid. */
static inline size_t decode_utf8_cp(const uint8_t *s, size_t p, size_t end, uint32_t *out_cp) {
    uint8_t b0 = s[p];
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (p + 1 >= end) return 0;
        uint8_t b1 = s[p + 1];
        if ((b1 & 0xC0u) != 0x80u) return 0;
        *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        return 2;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (p + 2 >= end) return 0;
        uint8_t b1 = s[p + 1], b2 = s[p + 2];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
        if (b0 == 0xE0u && b1 < 0xA0u) return 0; /* overlong */
        if (b0 == 0xEDu && b1 >= 0xA0u) return 0; /* surrogate */
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (p + 3 >= end) return 0;
        uint8_t b1 = s[p + 1], b2 = s[p + 2], b3 = s[p + 3];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
        if (b0 == 0xF0u && b1 < 0x90u) return 0; /* overlong */
        if (b0 == 0xF4u && b1 > 0x8Fu) return 0; /* > U+10FFFF */
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                  ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        return 4;
    }
    return 0;
}

/* Classify a UTF-8 codepoint starting at s[p..end) with s[p] >= 0x80 using the 2-level Unicode table.
 * Returns class (> 0) and sets *out_len (2..4) if handled, else 0 (forces Rust fallback). */
static inline uint8_t classify_utf8_non_ascii(
    const uint8_t *s, size_t p, size_t end, int has_nfc, size_t *out_len
) {
    uint32_t cp = 0;
    size_t clen = decode_utf8_cp(s, p, end, &cp);
    if (clen == 0) return 0;
    uint8_t page = UNI_STAGE1[cp >> 8];
    uint8_t packed = UNI_STAGE2[((size_t)page << 7) + ((cp & 0xFFu) >> 1)];
    uint8_t nib = (cp & 1u) ? (packed >> 4) : (packed & 0x0Fu);
    uint8_t cls_idx = nib & 7u;
    if (cls_idx == 0u) return 0;
    if (has_nfc && (nib & 8u) != 0u) return 0;
    *out_len = clen;
    return NIBBLE_TO_CC[cls_idx];
}

/* Decode one verified handled UTF-8 codepoint at s[p..end). */
static inline size_t decode_cls(const uint8_t *s, size_t p, size_t end, int has_nfc, uint8_t *out_cls) {
    uint8_t b0 = s[p];
    if (b0 < 0x80u) {
        *out_cls = ASCII_CLASS[b0];
        return 1;
    }
    size_t clen = 1;
    *out_cls = classify_utf8_non_ascii(s, p, end, has_nfc, &clen);
    return clen;
}

static inline uint8_t tolower_ascii(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }

static inline size_t match_contraction(const uint8_t *s, size_t p, size_t end) {
    if (p + 1 >= end || s[p] != '\'') return 0;
    uint8_t c1 = tolower_ascii(s[p + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 2 < end) {
        uint8_t c2 = tolower_ascii(s[p + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

static inline int is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1];
    uint8_t curr = s[b];
    uint8_t next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
}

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

/* Zero-copy view for unescaped JSON strings; falls back to scratch ByteBuf on escapes. */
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

static inline int vocab_seg_lookup(
    const VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    uint64_t h = hash_bytes(key, len);
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    for (;;) {
        const VocabSlot *sl = &slots[base + pos];
        if (sl->hash == 0) return 0;
        if (sl->hash == h && sl->len == (uint32_t)len && memcmp(arena + sl->off, key, len) == 0) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

/* Exact GPT-2 ByteLevel bijection: raw byte (0..255) <-> Unicode codepoint (<= 0x143). */
static void init_bytelevel_tables(uint16_t byte_to_cp[256], int16_t cp_to_byte[324]) {
    for (int i = 0; i < 324; i++) cp_to_byte[i] = -1;
    uint16_t extra = 256;
    for (int b = 0; b < 256; b++) {
        uint16_t cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint16_t)b;
        } else {
            cp = extra++;
        }
        byte_to_cp[b] = cp;
        cp_to_byte[cp] = (int16_t)b;
    }
}

/* Decode a ByteLevel UTF-8 vocab token into raw bytes (0..255). Returns length, or -1 if non-ByteLevel. */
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

int32_t bpe_model_vocab_size(const BpeModel *m) {
    return m ? m->vocab_size : 0;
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

/* Split [inner_start, inner_end) into <= max_t slices synchronized to entry_marker outside JSON strings. */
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
    for (int32_t t = 1; t < T; t++) {
        in_str[t] = in_str[t - 1] ^ (int)(qtasks[t - 1].quotes & 1u);
    }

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
        if (p < inner_end && p > synced[n_slices - 1]) {
            synced[n_slices++] = p;
        }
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

static inline int sp_cp_lookup(const BpeModel *m, uint32_t cp, int32_t *out_id) {
    uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & m->sp_cp_mask;
    for (;;) {
        const SpCpSlot *sl = &m->sp_cp_map[pos];
        if (sl->cp == 0u) return 0;
        if (sl->cp == cp) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & m->sp_cp_mask;
    }
}

typedef struct {
    const uint8_t  *json;
    size_t          start;
    size_t          end;
    const VocabSlot *v_map;
    uint32_t        v_seg_mask;
    uint32_t        v_seg_shift;
    uint32_t        v_seg_and;
    const uint8_t  *v_arena;
    int32_t         is_sp_mode;
    uint8_t         sp_u_left[256];
    MergeRec       *recs;
    size_t          count;
    size_t          cap;
    uint32_t        entries_total;
    size_t          seg_counts[16];
    uint32_t        rank_base;
    int             err;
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
                    if (l1 >= 1u && l2 >= 3u && p2[0] == 0xE2u && p2[1] == 0x96u && p2[2] == 0x81u) {
                        t->sp_u_left[p1[l1 - 1u]] = 1u;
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
    const uint8_t *added_data, const int32_t *added_offsets, int32_t num_added,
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

    /* 1. Build added-token matcher (with 2-byte pair hash table and <=2 fast-start bytes). */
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
                if (m->num_added_starts < 2) m->added_starts[m->num_added_starts] = b0;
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

    /* Compute exact total vocab size matching PreTrainedTokenizerFast.__len__(). */
    size_t added_extra = 0;
    for (int32_t i = 0; i < m->num_added; i++) {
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
        /* Populate byte_to_id[0..255] via exact GPT-2 ByteLevel bijection. */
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

        /* If ignore_merges, build COW-shared direct raw-byte vocab map for ALL ByteLevel tokens. */
        if (m->ignore_merges) {
            ByteBuf d_arena = {0};
            RawVocabRec *d_recs = (RawVocabRec *)malloc((v_count ? v_count : 1) * sizeof(RawVocabRec));
            size_t d_count = 0;
            uint8_t dec_tmp[1024];
            if (!d_recs || bytebuf_reserve(&d_arena, v_total_arena + 1024) != 0) {
                free(d_recs);
                free(d_arena.buf);
                goto fail_all;
            }
            for (int32_t t = 0; t < v_nslices; t++) {
                uint32_t base_off = vtasks[t].arena_base;
                for (size_t i = 0; i < vtasks[t].count; i++) {
                    uint32_t rlen = vtasks[t].recs[i].len;
                    if (rlen == 0 || rlen > 2048u) continue;
                    int dlen = decode_bytelevel_bytes(
                        cp_to_byte, v_arena_buf + base_off + vtasks[t].recs[i].off, rlen, dec_tmp, sizeof(dec_tmp)
                    );
                    if (dlen > 0) {
                        size_t doff = d_arena.len;
                        if (bytebuf_reserve(&d_arena, (size_t)dlen) != 0) {
                            free(d_recs);
                            free(d_arena.buf);
                            goto fail_all;
                        }
                        memcpy(d_arena.buf + doff, dec_tmp, (size_t)dlen);
                        d_arena.len += (size_t)dlen;
                        d_recs[d_count].off = (uint32_t)doff;
                        d_recs[d_count].len = (uint32_t)dlen;
                        d_recs[d_count].id = vtasks[t].recs[i].id;
                        d_recs[d_count].hash = hash_bytes(dec_tmp, (size_t)dlen);
                        d_count++;
                    }
                }
            }
            uint32_t d_slots_n = next_pow2_u32(d_count * 2u + 64u);
            m->direct_vocab = (VocabSlot *)calloc(d_slots_n, sizeof(VocabSlot));
            if (!m->direct_vocab) {
                free(d_recs);
                free(d_arena.buf);
                goto fail_all;
            }
            m->direct_seg_mask = d_slots_n - 1u;
            m->direct_seg_shift = 0u;
            m->direct_seg_and = 0u;
            m->direct_arena = d_arena.buf;
            m->direct_arena_len = d_arena.len;
            for (size_t i = 0; i < d_count; i++) {
                vocab_seg_insert(
                    m->direct_vocab, m->direct_seg_mask, 0u, 0u,
                    m->direct_arena, d_recs[i].off, d_recs[i].len, d_recs[i].id, d_recs[i].hash
                );
            }
            free(d_recs);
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

/* ---------------------- Per-worker word cache ---------------------------- */

BpeWorkerCache *bpe_cache_create(void) {
    BpeWorkerCache *c = (BpeWorkerCache *)calloc(1, sizeof(BpeWorkerCache));
    if (!c) return NULL;
    c->slots = (WordCacheSlot *)calloc(WORD_CACHE_SLOTS, sizeof(WordCacheSlot));
    c->key_arena = (uint8_t *)malloc(WORD_CACHE_KEY_CAP);
    c->val_arena = (int32_t *)malloc(WORD_CACHE_VAL_CAP * sizeof(int32_t));
    if (!c->slots || !c->key_arena || !c->val_arena) {
        free(c->slots);
        free(c->key_arena);
        free(c->val_arena);
        free(c);
        return NULL;
    }
    return c;
}

void bpe_cache_free(BpeWorkerCache *c) {
    if (!c) return;
    free(c->slots);
    free(c->key_arena);
    free(c->val_arena);
    free(c);
}

static void bpe_cache_reset(BpeWorkerCache *c) {
    memset(c->slots, 0, WORD_CACHE_SLOTS * sizeof(WordCacheSlot));
    c->key_used = 0;
    c->val_used = 0;
}

/* ---------------------- BPE merge engine --------------------------------- */

static inline int merge_lookup(
    const BpeModel *m, int32_t left, int32_t right, uint32_t *out_rank, int32_t *out_merged
) {
    uint64_t k = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint64_t h = hash_u64(k);
    uint32_t base = ((uint32_t)(h >> 60) & m->merge_seg_and) << m->merge_seg_shift;
    uint32_t pos = (uint32_t)h & m->merge_seg_mask;
    for (;;) {
        const MergeSlot *ms = &m->merges[base + pos];
        uint64_t sk = ms->key;
        if (sk == MERGE_EMPTY_KEY) return 0;
        if (sk == k) {
            *out_rank = ms->rank;
            *out_merged = ms->merged;
            return 1;
        }
        pos = (pos + 1u) & m->merge_seg_mask;
    }
}

typedef struct {
    int32_t *data;
    int64_t  len;
    int64_t  cap;
} IdVec;

static int idvec_reserve(IdVec *v, int64_t extra) {
    if (v->len + extra <= v->cap) return 0;
    int64_t ncap = v->cap ? v->cap * 2 : 4096;
    while (ncap < v->len + extra) ncap *= 2;
    int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
    if (!nd) return -1;
    v->data = nd;
    v->cap = ncap;
    return 0;
}

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} BpeNode;

typedef struct {
    uint32_t rank;
    int32_t  pos;
    int32_t  right_pos;
    int32_t  left_id;
    int32_t  right_id;
    int32_t  new_id;
} HeapItem;

static inline int heap_less(const HeapItem *a, const HeapItem *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->pos < b->pos);
}

static int heap_push(HeapItem **hp, size_t *hlen, size_t *hcap, HeapItem item) {
    if (*hlen == *hcap) {
        size_t ncap = *hcap ? (*hcap) * 2 : 256;
        HeapItem *nh = (HeapItem *)realloc(*hp, ncap * sizeof(HeapItem));
        if (!nh) return -1;
        *hp = nh;
        *hcap = ncap;
    }
    size_t i = (*hlen)++;
    HeapItem *h = *hp;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (!heap_less(&item, &h[parent])) break;
        h[i] = h[parent];
        i = parent;
    }
    h[i] = item;
    return 0;
}

static HeapItem heap_pop(HeapItem *h, size_t *hlen) {
    HeapItem top = h[0];
    size_t n = --(*hlen);
    if (n == 0) return top;
    HeapItem last = h[n];
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t best = (r < n && heap_less(&h[r], &h[l])) ? r : l;
        if (!heap_less(&h[best], &last)) break;
        h[i] = h[best];
        i = best;
    }
    h[i] = last;
    return top;
}

static int bpe_merge_long_ids(const BpeModel *m, const int32_t *init_ids, size_t n, IdVec *out) {
    if (n == 0) return 0;
    if (n == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = init_ids[0];
        return 0;
    }
    BpeNode *nodes = (BpeNode *)malloc(n * sizeof(BpeNode));
    if (!nodes) return -1;
    for (size_t i = 0; i < n; i++) {
        nodes[i].id = init_ids[i];
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup(m, nodes[i].id, nodes[i + 1].id, &r, &nid)) {
            HeapItem it = {r, (int32_t)i, (int32_t)(i + 1), nodes[i].id, nodes[i + 1].id, nid};
            if (heap_push(&heap, &hlen, &hcap, it) != 0) { free(heap); free(nodes); return -1; }
        }
    }
    while (hlen > 0) {
        HeapItem it = heap_pop(heap, &hlen);
        int32_t p = it.pos;
        int32_t rp = nodes[p].next;
        if (rp != it.right_pos || rp < 0) continue;
        if (nodes[p].id != it.left_id || nodes[rp].id != it.right_id) continue;

        nodes[p].id = it.new_id;
        nodes[rp].id = -1;
        int32_t rn = nodes[rp].next;
        nodes[p].next = rn;
        if (rn >= 0) nodes[rn].prev = p;

        int32_t lp = nodes[p].prev;
        if (lp >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[lp].id, nodes[p].id, &r, &nid)) {
                HeapItem nit = {r, lp, p, nodes[lp].id, nodes[p].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
        if (rn >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[p].id, nodes[rn].id, &r, &nid)) {
                HeapItem nit = {r, p, rn, nodes[p].id, nodes[rn].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) { free(heap); free(nodes); return -1; }
            }
        }
    }
    free(heap);

    size_t count = 0;
    for (int32_t p = 0; p >= 0; p = nodes[p].next) count++;
    if (idvec_reserve(out, (int64_t)count) != 0) { free(nodes); return -1; }
    for (int32_t p = 0; p >= 0; p = nodes[p].next) out->data[out->len++] = nodes[p].id;
    free(nodes);
    return 0;
}

static int bpe_merge_long(const BpeModel *m, const uint8_t *word, size_t wlen, IdVec *out) {
    int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
    if (!init_ids) return -1;
    for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
    int rc = bpe_merge_long_ids(m, init_ids, wlen, out);
    free(init_ids);
    return rc;
}

static int encode_word(const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out) {
    if (wlen == 0) return 0;
    if (wlen == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->byte_to_id[word[0]];
        return 0;
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        if (m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (vocab_seg_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                if (idvec_reserve(out, 1) != 0) return -1;
                out->data[out->len++] = direct_id;
                return 0;
            }
        }
        return bpe_merge_long(m, word, wlen, out);
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
    if (cache != NULL) {
        for (int probe = 0; probe < 8; probe++) {
            WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
            if (sl->hash == 0) break;
            if (sl->hash == h && sl->key_len == (uint16_t)wlen &&
                memcmp(cache->key_arena + sl->key_off, word, wlen) == 0) {
                if (idvec_reserve(out, (int64_t)sl->val_len) != 0) return -1;
                memcpy(out->data + out->len, cache->val_arena + sl->val_off, (size_t)sl->val_len * sizeof(int32_t));
                out->len += (int64_t)sl->val_len;
                return 0;
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    if (m->ignore_merges && m->direct_vocab != NULL) {
        int32_t direct_id = -1;
        if (vocab_seg_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }

    if (n == 0) {
        uint32_t pair_rank[STACK_BPE_LIMIT];
        int32_t pair_merged[STACK_BPE_LIMIT];
        n = (int)wlen;
        for (int i = 0; i < n; i++) syms[i] = m->byte_to_id[word[i]];
        for (int i = 0; i < n - 1; i++) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[i], syms[i + 1], &r, &nid)) {
                pair_rank[i] = r;
                pair_merged[i] = nid;
            } else {
                pair_rank[i] = UINT32_MAX;
            }
        }
        while (n > 1) {
            uint32_t best_rank = UINT32_MAX;
            int best_pos = -1;
            for (int i = 0; i < n - 1; i++) {
                if (pair_rank[i] < best_rank) {
                    best_rank = pair_rank[i];
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            syms[best_pos] = pair_merged[best_pos];
            for (int i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
            for (int i = best_pos; i < n - 2; i++) {
                pair_rank[i] = pair_rank[i + 1];
                pair_merged[i] = pair_merged[i + 1];
            }
            n--;
            if (best_pos > 0) {
                uint32_t r;
                int32_t nid;
                if (merge_lookup(m, syms[best_pos - 1], syms[best_pos], &r, &nid)) {
                    pair_rank[best_pos - 1] = r;
                    pair_merged[best_pos - 1] = nid;
                } else {
                    pair_rank[best_pos - 1] = UINT32_MAX;
                }
            }
            if (best_pos < n - 1) {
                uint32_t r;
                int32_t nid;
                if (merge_lookup(m, syms[best_pos], syms[best_pos + 1], &r, &nid)) {
                    pair_rank[best_pos] = r;
                    pair_merged[best_pos] = nid;
                } else {
                    pair_rank[best_pos] = UINT32_MAX;
                }
            }
        }
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;

    if (cache != NULL) {
        if (cache->key_used + wlen > WORD_CACHE_KEY_CAP || cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
            bpe_cache_reset(cache);
        }
        uint32_t target = slot_idx;
        for (int probe = 0; probe < 8; probe++) {
            uint32_t cand = (slot_idx + (uint32_t)probe) & WORD_CACHE_MASK;
            if (cache->slots[cand].hash == 0) { target = cand; break; }
        }
        WordCacheSlot *sl = &cache->slots[target];
        sl->hash = h;
        sl->key_off = (uint32_t)cache->key_used;
        sl->key_len = (uint16_t)wlen;
        sl->val_off = (uint32_t)cache->val_used;
        sl->val_len = (uint16_t)n;
        memcpy(cache->key_arena + cache->key_used, word, wlen);
        cache->key_used += wlen;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
    return 0;
}

/* Map raw UTF-8 bytes into initial SentencePiece-BPE symbol IDs (with ' ' -> '▁' and <0xXX> fallback). */
static size_t sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms) {
    size_t n = 0;
    size_t i = 0;
    while (i < wlen) {
        uint8_t c = word[i];
        if (c < 0x80u) {
            syms[n++] = m->sp_ascii_to_id[c];
            i++;
        } else {
            uint32_t cp = 0;
            size_t clen = decode_utf8_cp(word, i, wlen, &cp);
            if (clen == 0) {
                syms[n++] = m->sp_byte_to_id[c];
                i++;
            } else {
                int32_t cid = -1;
                if (sp_cp_lookup(m, cp, &cid)) {
                    syms[n++] = cid;
                } else {
                    for (size_t k = 0; k < clen; k++) syms[n++] = m->sp_byte_to_id[word[i + k]];
                }
                i += clen;
            }
        }
    }
    return n;
}

static int encode_word_sp(const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out) {
    if (wlen == 0) return 0;
    if (wlen == 1 && word[0] < 0x80u) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->sp_ascii_to_id[word[0]];
        return 0;
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t n = sp_map_initial_symbols(m, word, wlen, init_ids);
        int rc = bpe_merge_long_ids(m, init_ids, n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
    if (cache != NULL) {
        for (int probe = 0; probe < 8; probe++) {
            WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
            if (sl->hash == 0) break;
            if (sl->hash == h && sl->key_len == (uint16_t)wlen &&
                memcmp(cache->key_arena + sl->key_off, word, wlen) == 0) {
                if (idvec_reserve(out, (int64_t)sl->val_len) != 0) return -1;
                memcpy(out->data + out->len, cache->val_arena + sl->val_off, (size_t)sl->val_len * sizeof(int32_t));
                out->len += (int64_t)sl->val_len;
                return 0;
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = (int)sp_map_initial_symbols(m, word, wlen, syms);
    if (n > 1) {
        uint32_t pair_rank[STACK_BPE_LIMIT];
        int32_t pair_merged[STACK_BPE_LIMIT];
        for (int i = 0; i < n - 1; i++) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[i], syms[i + 1], &r, &nid)) {
                pair_rank[i] = r;
                pair_merged[i] = nid;
            } else {
                pair_rank[i] = UINT32_MAX;
            }
        }
        while (n > 1) {
            uint32_t best_rank = UINT32_MAX;
            int best_pos = -1;
            for (int i = 0; i < n - 1; i++) {
                if (pair_rank[i] < best_rank) {
                    best_rank = pair_rank[i];
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            syms[best_pos] = pair_merged[best_pos];
            for (int i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
            for (int i = best_pos; i < n - 2; i++) {
                pair_rank[i] = pair_rank[i + 1];
                pair_merged[i] = pair_merged[i + 1];
            }
            n--;
            if (best_pos > 0) {
                uint32_t r;
                int32_t nid;
                if (merge_lookup(m, syms[best_pos - 1], syms[best_pos], &r, &nid)) {
                    pair_rank[best_pos - 1] = r;
                    pair_merged[best_pos - 1] = nid;
                } else {
                    pair_rank[best_pos - 1] = UINT32_MAX;
                }
            }
            if (best_pos < n - 1) {
                uint32_t r;
                int32_t nid;
                if (merge_lookup(m, syms[best_pos], syms[best_pos + 1], &r, &nid)) {
                    pair_rank[best_pos] = r;
                    pair_merged[best_pos] = nid;
                } else {
                    pair_rank[best_pos] = UINT32_MAX;
                }
            }
        }
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;

    if (cache != NULL) {
        if (cache->key_used + wlen > WORD_CACHE_KEY_CAP || cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
            bpe_cache_reset(cache);
        }
        uint32_t target = slot_idx;
        for (int probe = 0; probe < 8; probe++) {
            uint32_t cand = (slot_idx + (uint32_t)probe) & WORD_CACHE_MASK;
            if (cache->slots[cand].hash == 0) { target = cand; break; }
        }
        WordCacheSlot *sl = &cache->slots[target];
        sl->hash = h;
        sl->key_off = (uint32_t)cache->key_used;
        sl->key_len = (uint16_t)wlen;
        sl->val_off = (uint32_t)cache->val_used;
        sl->val_len = (uint16_t)n;
        memcpy(cache->key_arena + cache->key_used, word, wlen);
        cache->key_used += wlen;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
    return 0;
}

static int encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
) {
    size_t p = start;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t scan = p + 1;
        size_t q = end;
        while (scan < end) {
            const uint8_t *sp = (const uint8_t *)memchr(s + scan, ' ', end - scan);
            if (!sp) { q = end; break; }
            size_t pos = (size_t)(sp - s);
            if (!m->sp_u_left_ok[s[pos - 1]]) {
                q = pos;
                break;
            }
            scan = pos + 1;
        }
        if (encode_word_sp(m, cache, s + p, q - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}

/* ---------------------- UTF-8 Pre-Tokenizer DFAs ------------------------- */

static size_t next_pretoken_qwen3_llama3(const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc) {
    /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[p] == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

    /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (cls0 & CC_LETTER) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_LETTER)) break;
            q += lq;
        }
        return q;
    }
    if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + len0, end, has_nfc, &cls1);
        if (cls1 & CC_LETTER) {
            size_t q = p + len0 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_LETTER)) break;
                q += lq;
            }
            return q;
        }
    }
    /* Branch 3: \p{N} or \p{N}{1,3} */
    if (cls0 & CC_DIGIT) {
        size_t q = p + len0;
        int taken = 1;
        while (taken < max_digits && q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* (leading space is literal ASCII 0x20) */
    if (cls0 & CC_NON_WS_ALNUM) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_NON_WS_ALNUM)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
        return q;
    }
    if (s[p] == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, has_nfc, &cls1);
        if (cls1 & CC_NON_WS_ALNUM) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_NON_WS_ALNUM)) break;
                q += lq;
            }
            while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
            return q;
        }
    }
    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    size_t q = p;
    size_t prev_q = p;
    size_t count = 0;
    size_t last_nl_end = 0;
    while (q < end) {
        uint8_t cq;
        size_t lq = decode_cls(s, q, end, has_nfc, &cq);
        if (!(cq & CC_SPACE)) break;
        if (cq & CC_NL) last_nl_end = q + lq;
        prev_q = q;
        q += lq;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    if (count > 1) return prev_q;
    return q;
}

static size_t next_pretoken_o200k_tekken(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
) {
    const uint8_t ula = CC_LETTER | CC_MARK;
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

    /* Branches 1 & 2: P?[U|A]*[L|A]+C? | P?[U|A]+[L|A]*C? (exact leftmost-first NFA). */
    size_t letter_start = end;
    if (cls0 & ula) {
        letter_start = p;
    } else if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        (void)decode_cls(s, p + len0, end, has_nfc, &cls1);
        if (cls1 & ula) letter_start = p + len0;
    }
    if (letter_start < end) {
        size_t q = letter_start;
        int seen_lower = 0;
        size_t last_a_end = 0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (cq & CC_UPPER) {
                if (seen_lower) break;
                q += lq;
            } else if (cq & CC_LOWER) {
                seen_lower = 1;
                q += lq;
            } else if (cq & (CC_OTHER_LETTER | CC_MARK)) {
                if (!seen_lower) last_a_end = q + lq;
                q += lq;
            } else {
                break;
            }
        }
        size_t match_end = (seen_lower || last_a_end == 0) ? q : last_a_end;
        if (allow_contraction && match_end == q) match_end += match_contraction(s, match_end, end);
        return match_end;
    }
    /* Branch 3: \p{N}{1,3} or \p{N} */
    if (cls0 & CC_DIGIT) {
        size_t q = p + len0;
        int taken = 1;
        while (taken < max_digits && q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (cls0 & CC_NON_WS_ALNUM) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_NON_WS_ALNUM)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
        return q;
    }
    if (s[p] == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, has_nfc, &cls1);
        if (cls1 & CC_NON_WS_ALNUM) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_NON_WS_ALNUM)) break;
                q += lq;
            }
            while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
            return q;
        }
    }
    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    size_t q = p;
    size_t prev_q = p;
    size_t count = 0;
    size_t last_nl_end = 0;
    while (q < end) {
        uint8_t cq;
        size_t lq = decode_cls(s, q, end, has_nfc, &cq);
        if (!(cq & CC_SPACE)) break;
        if (cq & CC_NL) last_nl_end = q + lq;
        prev_q = q;
        q += lq;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    if (count > 1) return prev_q;
    return q;
}

static int encode_segment(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
) {
    int mode = m->regex_mode;
    if (mode == BPE_REGEX_SP_REPLACE_SPACE) {
        return encode_segment_sp(m, cache, s, start, end, out, stop_at_len);
    }
    size_t p = start;
    int has_nfc = m->has_nfc;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q;
        if (mode == BPE_REGEX_QWEN3) q = next_pretoken_qwen3_llama3(s, p, end, 1, has_nfc);
        else if (mode == BPE_REGEX_LLAMA3) q = next_pretoken_qwen3_llama3(s, p, end, 3, has_nfc);
        else if (mode == BPE_REGEX_O200K) q = next_pretoken_o200k_tekken(s, p, end, 1, 3, has_nfc);
        else q = next_pretoken_o200k_tekken(s, p, end, 0, 1, has_nfc);
        if (encode_word(m, cache, s + p, q - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}

/* ---------------------- Fused added-token & UTF-8 scan ------------------- */

static inline int match_added_at(const BpeModel *m, const uint8_t *s, size_t i, size_t len) {
    uint8_t b0 = s[i];
    uint8_t t = m->trig1[b0];
    if (t & 1u) return 1;
    if ((t & 2u) && i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
        if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
            uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
            for (int32_t e = m->added_pair_head[bucket]; e >= 0; e = m->added_entries[e].next) {
                uint32_t alen = m->added_entries[e].len;
                if (i + alen <= len && memcmp(s + i, m->added_arena + m->added_entries[e].off, alen) == 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* Scan s[0..len) once: returns 1 if an added token matched (whole doc falls back),
 * else 0 with *first_unhandled set to the first unhandled UTF-8 byte (or len if none). */
static int scan_document(const BpeModel *m, const uint8_t *s, size_t len, size_t *first_unhandled) {
    size_t unhandled = len;
    const uint8_t *flags = m->scan_flags;
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
    int has_nfc = m->has_nfc;
    if (is_sp && m->num_added == 0) {
        *first_unhandled = len;
        return 0;
    }
    size_t i = 0;
#ifdef __SSE2__
    int use_sse = (m->num_added_starts <= 2);
    __m128i va0 = _mm_set1_epi8((char)(m->num_added_starts >= 1 ? m->added_starts[0] : 0));
    __m128i va1 = _mm_set1_epi8((char)(m->num_added_starts >= 2 ? m->added_starts[1] : 0));
#endif
    while (i < len) {
#ifdef __SSE2__
        if (use_sse) {
            while (i + 16 <= len) {
                __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
                __m128i hit = is_sp ? _mm_setzero_si128() : v;
                if (m->num_added_starts >= 1) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va0));
                if (m->num_added_starts == 2) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va1));
                int mask = _mm_movemask_epi8(hit);
                if (mask != 0) {
                    i += (size_t)__builtin_ctz((unsigned)mask);
                    break;
                }
                i += 16;
            }
            if (i >= len) break;
        }
#endif
        uint8_t f = flags[s[i]];
        if (!f) { i++; continue; }
        if ((f & 1u) && match_added_at(m, s, i, len)) return 1;
        if (f & 2u) {
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, i, len, has_nfc, &clen) != 0) {
                i += clen;
                continue;
            }
            if (unhandled == len) {
                unhandled = i;
                if (m->num_added == 0) break;
            }
        }
        i++;
    }
    *first_unhandled = unhandled;
    return 0;
}

static size_t find_next_unhandled(const uint8_t *s, size_t start, size_t end, int has_nfc) {
    size_t i = start;
    while (i < end) {
        while (i + 8 <= end) {
            uint64_t w;
            memcpy(&w, s + i, 8);
            if (w & 0x8080808080808080ULL) break;
            i += 8;
        }
        while (i < end && s[i] < 0x80u) i++;
        if (i >= end) break;
        size_t clen = 0;
        if (classify_utf8_non_ascii(s, i, end, has_nfc, &clen) != 0) {
            i += clen;
            continue;
        }
        return i;
    }
    return end;
}

/* ---------------------- Fallback vector & chunk encode ------------------- */

typedef struct {
    int32_t *doc_idx;
    int32_t *insert_pos;
    int64_t *byte_start;
    int64_t *byte_end;
    int32_t  len;
    int32_t  cap;
} FbVec;

static int fbvec_push(FbVec *f, int32_t doc, int32_t ins, int64_t b0, int64_t b1) {
    if (f->len == f->cap) {
        int32_t ncap = f->cap ? f->cap * 2 : 128;
        int32_t *nd = (int32_t *)realloc(f->doc_idx, (size_t)ncap * sizeof(int32_t));
        int32_t *ni = (int32_t *)realloc(f->insert_pos, (size_t)ncap * sizeof(int32_t));
        int64_t *ns = (int64_t *)realloc(f->byte_start, (size_t)ncap * sizeof(int64_t));
        int64_t *ne = (int64_t *)realloc(f->byte_end, (size_t)ncap * sizeof(int64_t));
        if (!nd || !ni || !ns || !ne) {
            if (nd) f->doc_idx = nd;
            if (ni) f->insert_pos = ni;
            if (ns) f->byte_start = ns;
            if (ne) f->byte_end = ne;
            return -1;
        }
        f->doc_idx = nd;
        f->insert_pos = ni;
        f->byte_start = ns;
        f->byte_end = ne;
        f->cap = ncap;
    }
    int32_t idx = f->len++;
    f->doc_idx[idx] = doc;
    f->insert_pos[idx] = ins;
    f->byte_start[idx] = b0;
    f->byte_end[idx] = b1;
    return 0;
}

void bpe_chunk_result_free(BpeChunkResult *res) {
    if (!res) return;
    free(res->ids);
    free(res->doc_offsets);
    free(res->fb_doc_idx);
    free(res->fb_insert_pos);
    free(res->fb_byte_start);
    free(res->fb_byte_end);
    free(res);
}

BpeChunkResult *bpe_encode_chunk(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *data, const void *offsets_ptr, int32_t is_large_offsets,
    int64_t arr_offset, int32_t num_docs, int32_t eos_id, int32_t cap
) {
    BpeChunkResult *res = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
    if (!res) return NULL;
    res->num_docs = num_docs;
    res->doc_offsets = (int32_t *)malloc((size_t)(num_docs + 1) * sizeof(int32_t));
    if (!res->doc_offsets) { free(res); return NULL; }
    res->doc_offsets[0] = 0;

    IdVec ids = {0};
    FbVec fb = {0};
    const int32_t *off32 = is_large_offsets ? NULL : (const int32_t *)offsets_ptr;
    const int64_t *off64 = is_large_offsets ? (const int64_t *)offsets_ptr : NULL;

    if (num_docs > 0) {
        int64_t b_first = is_large_offsets ? off64[arr_offset] : (int64_t)off32[arr_offset];
        int64_t b_last = is_large_offsets ? off64[arr_offset + num_docs] : (int64_t)off32[arr_offset + num_docs];
        int64_t est = (b_last - b_first) / 3 + (int64_t)num_docs * 2 + 1024;
        if (est > 0 && idvec_reserve(&ids, est) != 0) goto fail;
    }

    int has_empty_doc = 0;
    for (int32_t d = 0; d < num_docs; d++) {
        int64_t b0 = is_large_offsets ? off64[arr_offset + d] : (int64_t)off32[arr_offset + d];
        int64_t b1 = is_large_offsets ? off64[arr_offset + d + 1] : (int64_t)off32[arr_offset + d + 1];
        size_t dlen = (size_t)(b1 - b0);
        const uint8_t *s = (dlen > 0) ? (data + b0) : NULL;
        int64_t doc_id_start = ids.len;

        if (dlen == 0) {
            if (eos_id >= 0) {
                if (idvec_reserve(&ids, 1) != 0) goto fail;
                ids.data[ids.len++] = eos_id;
            } else {
                has_empty_doc = 1;
            }
            if (ids.len > INT32_MAX - 16) goto fail;
            res->doc_offsets[d + 1] = (int32_t)ids.len;
            continue;
        }

        size_t first_uh = dlen;
        if (scan_document(m, s, dlen, &first_uh)) {
            if (fbvec_push(&fb, d, 0, b0, b1) != 0) goto fail;
            res->doc_offsets[d + 1] = (int32_t)ids.len;
            continue;
        }

        if (first_uh == dlen) {
            int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
            if (encode_segment(m, cache, s, 0, dlen, &ids, stop_at) != 0) goto fail;
            if (cap >= 0 && ids.len > doc_id_start + (int64_t)cap) {
                ids.len = doc_id_start + (int64_t)cap;
            }
            if (eos_id >= 0) {
                if (idvec_reserve(&ids, 1) != 0) goto fail;
                ids.data[ids.len++] = eos_id;
            }
            if (ids.len == doc_id_start) has_empty_doc = 1;
            if (ids.len > INT32_MAX - 16) goto fail;
            res->doc_offsets[d + 1] = (int32_t)ids.len;
            continue;
        }

        /* Document contains an unhandled Unicode codepoint: splice at safe ASCII boundaries. */
        size_t seg_start = 0;
        size_t k = first_uh;
        while (seg_start < dlen) {
            if (k >= dlen) {
                if (encode_segment(m, cache, s, seg_start, dlen, &ids, -1) != 0) goto fail;
                break;
            }
            size_t b_lo = seg_start;
            for (size_t b = k; b > seg_start; b--) {
                if (is_safe_boundary(s, b, dlen)) { b_lo = b; break; }
            }
            if (b_lo > seg_start) {
                if (encode_segment(m, cache, s, seg_start, b_lo, &ids, -1) != 0) goto fail;
            }
            size_t b_hi = dlen;
            size_t scan = k + 1;
            while (scan < dlen) {
                if (s[scan] >= 0x80u) { scan++; continue; }
                if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
                scan++;
            }
            int32_t ins_pos = (int32_t)(ids.len - doc_id_start);
            if (fbvec_push(&fb, d, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi) != 0) goto fail;
            seg_start = b_hi;
            if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, m->has_nfc);
        }
        if (ids.len > INT32_MAX - 16) goto fail;
        res->doc_offsets[d + 1] = (int32_t)ids.len;
    }

    res->ids = ids.data;
    res->num_ids = ids.len;
    res->fb_doc_idx = fb.doc_idx;
    res->fb_insert_pos = fb.insert_pos;
    res->fb_byte_start = fb.byte_start;
    res->fb_byte_end = fb.byte_end;
    res->num_fallbacks = fb.len;
    res->out_docs = num_docs;

    if (fb.len == 0 && has_empty_doc) {
        int32_t out_d = 0;
        for (int32_t d = 0; d < num_docs; d++) {
            int32_t s0 = res->doc_offsets[d], s1 = res->doc_offsets[d + 1];
            if (s1 > s0) {
                res->doc_offsets[out_d + 1] = s1;
                out_d++;
            }
        }
        res->out_docs = out_d;
    }
    return res;

fail:
    free(ids.data);
    free(fb.doc_idx);
    free(fb.insert_pos);
    free(fb.byte_start);
    free(fb.byte_end);
    free(res->doc_offsets);
    free(res);
    return NULL;
}

void bpe_copy_result(const BpeChunkResult *res, int32_t *out_ids, int32_t *out_offsets) {
    if (res->num_ids > 0) memcpy(out_ids, res->ids, (size_t)res->num_ids * sizeof(int32_t));
    memcpy(out_offsets, res->doc_offsets, (size_t)(res->out_docs + 1) * sizeof(int32_t));
}

int32_t bpe_splice_fallbacks(
    const BpeChunkResult *res, const int32_t *fb_ids, const int32_t *fb_id_offsets,
    int32_t eos_id, int32_t cap, int32_t *out_ids, int32_t *out_offsets, int64_t *out_num_ids
) {
    int32_t fb_cur = 0, nfb = res->num_fallbacks, out_d = 0;
    int64_t w = 0;
    out_offsets[0] = 0;

    for (int32_t d = 0; d < res->num_docs; d++) {
        int32_t b0 = res->doc_offsets[d], b1 = res->doc_offsets[d + 1];
        int32_t blen = b1 - b0;

        if (fb_cur >= nfb || res->fb_doc_idx[fb_cur] != d) {
            if (blen > 0) {
                memcpy(out_ids + w, res->ids + b0, (size_t)blen * sizeof(int32_t));
                w += blen;
                out_offsets[++out_d] = (int32_t)w;
            }
            continue;
        }

        int64_t doc_start = w;
        int32_t rel = 0;
        while (fb_cur < nfb && res->fb_doc_idx[fb_cur] == d) {
            int32_t ins = res->fb_insert_pos[fb_cur];
            if (ins > rel) {
                int32_t copy_n = ins - rel;
                if (cap >= 0) {
                    int64_t rem = (int64_t)cap - (w - doc_start);
                    if (rem <= 0) copy_n = 0;
                    else if ((int64_t)copy_n > rem) copy_n = (int32_t)rem;
                }
                if (copy_n > 0) {
                    memcpy(out_ids + w, res->ids + b0 + rel, (size_t)copy_n * sizeof(int32_t));
                    w += copy_n;
                }
                rel = ins;
            }
            int32_t f0 = fb_id_offsets[fb_cur], f1 = fb_id_offsets[fb_cur + 1];
            int32_t flen = f1 - f0;
            if (flen > 0) {
                if (cap >= 0) {
                    int64_t rem = (int64_t)cap - (w - doc_start);
                    if (rem <= 0) flen = 0;
                    else if ((int64_t)flen > rem) flen = (int32_t)rem;
                }
                if (flen > 0) {
                    memcpy(out_ids + w, fb_ids + f0, (size_t)flen * sizeof(int32_t));
                    w += flen;
                }
            }
            fb_cur++;
        }
        if (rel < blen) {
            int32_t tail = blen - rel;
            if (cap >= 0) {
                int64_t rem = (int64_t)cap - (w - doc_start);
                if (rem <= 0) tail = 0;
                else if ((int64_t)tail > rem) tail = (int32_t)rem;
            }
            if (tail > 0) {
                memcpy(out_ids + w, res->ids + b0 + rel, (size_t)tail * sizeof(int32_t));
                w += tail;
            }
        }
        if (eos_id >= 0) out_ids[w++] = eos_id;
        if (w > doc_start) out_offsets[++out_d] = (int32_t)w;
    }
    *out_num_ids = w;
    return out_d;
}

/* ---------------------- Best-Fit Decreasing (BFD) packer ----------------- */

typedef struct {
    int32_t *ids;
    int32_t *offsets;
    int32_t *seq_lengths;
    int32_t *seq_offsets;
    int64_t  num_ids;
    int32_t  num_frags;
    int32_t  num_bins;
} BpePackedResult;

void bpe_packed_result_free(BpePackedResult *res) {
    if (!res) return;
    free(res->ids);
    free(res->offsets);
    free(res->seq_lengths);
    free(res->seq_offsets);
    free(res);
}

void bpe_copy_packed_result(
    const BpePackedResult *res, int32_t *out_ids, int32_t *out_offsets,
    int32_t *out_seq_lengths, int32_t *out_seq_offsets
) {
    if (res->num_ids > 0) memcpy(out_ids, res->ids, (size_t)res->num_ids * sizeof(int32_t));
    memcpy(out_offsets, res->offsets, (size_t)(res->num_bins + 1) * sizeof(int32_t));
    if (res->num_frags > 0) memcpy(out_seq_lengths, res->seq_lengths, (size_t)res->num_frags * sizeof(int32_t));
    memcpy(out_seq_offsets, res->seq_offsets, (size_t)(res->num_bins + 1) * sizeof(int32_t));
}

static inline void seg_set(int32_t *tree, int32_t tree_size, int32_t val, int32_t set_val) {
    int32_t i = tree_size + val - 1;
    tree[i] = set_val;
    while (i > 1) {
        i >>= 1;
        int32_t l = tree[i << 1], r = tree[(i << 1) + 1];
        tree[i] = l >= r ? l : r;
    }
}

static inline int32_t seg_search(const int32_t *tree, int32_t tree_size, int32_t val) {
    int32_t i = 1;
    while (i < tree_size) {
        if (tree[i << 1] >= val) i = i << 1;
        else i = (i << 1) + 1;
    }
    return tree[i];
}

/* Bit-exact C99 port of trl.data_utils._pack_bfd (truncate & split overflow). */
BpePackedResult *bpe_pack_bfd(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow
) {
    if (seq_length <= 0 || num_rows < 0) return NULL;
    BpePackedResult *res = (BpePackedResult *)calloc(1, sizeof(BpePackedResult));
    if (!res) return NULL;

    /* 1. Count fragments and total packed tokens. */
    int64_t num_frags_64 = 0;
    int64_t total_ids = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            num_frags_64 += (int64_t)(rlen + seq_length - 1) / (int64_t)seq_length;
            total_ids += (int64_t)rlen;
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            num_frags_64 += 1;
            total_ids += (int64_t)flen;
        }
    }
    if (num_frags_64 == 0) {
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->offsets || !res->seq_offsets) { bpe_packed_result_free(res); return NULL; }
        return res;
    }
    if (num_frags_64 > INT32_MAX - 1 || total_ids > INT32_MAX - 1) {
        bpe_packed_result_free(res);
        return NULL;
    }
    int32_t num_frags = (int32_t)num_frags_64;

    int32_t *frag_start = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *frag_len = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *sorted_idx = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *count = (int32_t *)calloc((size_t)(seq_length + 1), sizeof(int32_t));
    int32_t *sp_head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *sp_tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *bin_sp_next = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *bin_doc_head = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *bin_doc_tail = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));

    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    int32_t *tree = (int32_t *)calloc((size_t)(2 * tree_size), sizeof(int32_t));

    if (!frag_start || !frag_len || !sorted_idx || !count || !sp_head || !sp_tail ||
        !bin_sp_next || !bin_doc_head || !bin_doc_tail || !frag_next || !tree) {
        goto fail;
    }

    /* 2. Materialize fragments and build length histogram. */
    int32_t fcur = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            int32_t pos = s0;
            while (pos < s1) {
                int32_t rem = s1 - pos;
                int32_t flen = rem < seq_length ? rem : seq_length;
                frag_start[fcur] = pos;
                frag_len[fcur] = flen;
                count[flen]++;
                fcur++;
                pos += flen;
            }
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            frag_start[fcur] = s0;
            frag_len[fcur] = flen;
            count[flen]++;
            fcur++;
        }
    }

    /* 3. Stable descending counting sort (ties preserve ascending fragment index). */
    int32_t acc = 0;
    for (int32_t L = seq_length; L >= 1; L--) {
        int32_t c = count[L];
        count[L] = acc;
        acc += c;
    }
    for (int32_t f = 0; f < num_frags; f++) {
        sorted_idx[count[frag_len[f]]++] = f;
    }

    /* 4. Greedy BFD binning via segment tree + per-space FIFO queues. */
    for (int32_t s = 0; s <= seq_length; s++) { sp_head[s] = -1; sp_tail[s] = -1; }
    seg_set(tree, tree_size, seq_length, seq_length);
    int32_t num_bins = 0;

    for (int32_t k = 0; k < num_frags; k++) {
        int32_t f = sorted_idx[k];
        int32_t L = frag_len[f];
        int32_t space = seg_search(tree, tree_size, L);
        int32_t b;
        if (space < seq_length) {
            b = sp_head[space];
            sp_head[space] = bin_sp_next[b];
            if (sp_head[space] < 0) {
                sp_tail[space] = -1;
                seg_set(tree, tree_size, space, 0);
            }
            bin_sp_next[b] = -1;
        } else {
            b = num_bins++;
            bin_doc_head[b] = -1;
            bin_doc_tail[b] = -1;
            bin_sp_next[b] = -1;
        }

        frag_next[f] = -1;
        if (bin_doc_tail[b] < 0) bin_doc_head[b] = f;
        else frag_next[bin_doc_tail[b]] = f;
        bin_doc_tail[b] = f;

        int32_t new_space = space - L;
        if (new_space > 0) {
            if (sp_tail[new_space] < 0) {
                sp_head[new_space] = b;
                seg_set(tree, tree_size, new_space, new_space);
            } else {
                bin_sp_next[sp_tail[new_space]] = b;
            }
            sp_tail[new_space] = b;
        }
    }

    /* 5. Materialize packed ids, offsets, seq_lengths, and seq_offsets. */
    res->ids = (int32_t *)malloc((size_t)total_ids * sizeof(int32_t));
    res->offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    if (!res->ids || !res->offsets || !res->seq_lengths || !res->seq_offsets) goto fail;

    int32_t id_w = 0, sq_w = 0;
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;
    for (int32_t b = 0; b < num_bins; b++) {
        for (int32_t f = bin_doc_head[b]; f >= 0; f = frag_next[f]) {
            int32_t flen = frag_len[f];
            memcpy(res->ids + id_w, in_ids + frag_start[f], (size_t)flen * sizeof(int32_t));
            id_w += flen;
            res->seq_lengths[sq_w++] = flen;
        }
        res->offsets[b + 1] = id_w;
        res->seq_offsets[b + 1] = sq_w;
    }
    res->num_ids = (int64_t)id_w;
    res->num_frags = sq_w;
    res->num_bins = num_bins;

    free(frag_start); free(frag_len); free(sorted_idx); free(count);
    free(sp_head); free(sp_tail); free(bin_sp_next);
    free(bin_doc_head); free(bin_doc_tail);
    free(frag_next); free(tree);
    return res;

fail:
    free(frag_start); free(frag_len); free(sorted_idx); free(count);
    free(sp_head); free(sp_tail); free(bin_sp_next);
    free(bin_doc_head); free(bin_doc_tail);
    free(frag_next); free(tree);
    bpe_packed_result_free(res);
    return NULL;
}

/* ---------------------- Multi-column BFD packer -------------------------- */

typedef struct {
    int32_t  num_cols;
    int32_t  num_bins;
    int32_t  num_frags;
    int64_t  num_ids;
    uint8_t **col_data;
    int32_t *offsets;
    int32_t *seq_lengths;
    int32_t *seq_offsets;
} BpeMultiPackedResult;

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

/* Bit-exact multi-column BFD packer supporting 1/2/4/8-byte primitive list columns (e.g. int64 input_ids + labels). */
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

    int64_t num_frags_64 = 0;
    int64_t total_ids = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            num_frags_64 += (int64_t)(rlen + seq_length - 1) / (int64_t)seq_length;
            total_ids += (int64_t)rlen;
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            num_frags_64 += 1;
            total_ids += (int64_t)flen;
        }
    }
    if (num_frags_64 == 0) {
        res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
        res->offsets = (int32_t *)calloc(1, sizeof(int32_t));
        res->seq_offsets = (int32_t *)calloc(1, sizeof(int32_t));
        if (!res->col_data || !res->offsets || !res->seq_offsets) {
            bpe_multi_packed_result_free(res);
            return NULL;
        }
        return res;
    }
    if (num_frags_64 > INT32_MAX - 1 || total_ids > INT32_MAX - 1) {
        bpe_multi_packed_result_free(res);
        return NULL;
    }
    int32_t num_frags = (int32_t)num_frags_64;

    int32_t *frag_start = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *frag_len = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *sorted_idx = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *count = (int32_t *)calloc((size_t)(seq_length + 1), sizeof(int32_t));
    int32_t *sp_head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *sp_tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *bin_sp_next = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *bin_doc_head = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *bin_doc_tail = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));

    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    int32_t *tree = (int32_t *)calloc((size_t)(2 * tree_size), sizeof(int32_t));

    if (!frag_start || !frag_len || !sorted_idx || !count || !sp_head || !sp_tail ||
        !bin_sp_next || !bin_doc_head || !bin_doc_tail || !frag_next || !tree) {
        goto fail_multi;
    }

    int32_t fcur = 0;
    for (int32_t i = 0; i < num_rows; i++) {
        int32_t s0 = in_offsets[arr_offset + i];
        int32_t s1 = in_offsets[arr_offset + i + 1];
        int32_t rlen = s1 - s0;
        if (rlen <= 0) continue;
        if (split_overflow) {
            int32_t pos = s0;
            while (pos < s1) {
                int32_t rem = s1 - pos;
                int32_t flen = rem < seq_length ? rem : seq_length;
                frag_start[fcur] = pos;
                frag_len[fcur] = flen;
                count[flen]++;
                fcur++;
                pos += flen;
            }
        } else {
            int32_t flen = rlen < seq_length ? rlen : seq_length;
            frag_start[fcur] = s0;
            frag_len[fcur] = flen;
            count[flen]++;
            fcur++;
        }
    }

    int32_t acc = 0;
    for (int32_t L = seq_length; L >= 1; L--) {
        int32_t c = count[L];
        count[L] = acc;
        acc += c;
    }
    for (int32_t f = 0; f < num_frags; f++) sorted_idx[count[frag_len[f]]++] = f;

    for (int32_t s = 0; s <= seq_length; s++) { sp_head[s] = -1; sp_tail[s] = -1; }
    seg_set(tree, tree_size, seq_length, seq_length);
    int32_t num_bins = 0;

    for (int32_t k = 0; k < num_frags; k++) {
        int32_t f = sorted_idx[k];
        int32_t L = frag_len[f];
        int32_t space = seg_search(tree, tree_size, L);
        int32_t b;
        if (space < seq_length) {
            b = sp_head[space];
            sp_head[space] = bin_sp_next[b];
            if (sp_head[space] < 0) {
                sp_tail[space] = -1;
                seg_set(tree, tree_size, space, 0);
            }
            bin_sp_next[b] = -1;
        } else {
            b = num_bins++;
            bin_doc_head[b] = -1;
            bin_doc_tail[b] = -1;
            bin_sp_next[b] = -1;
        }

        frag_next[f] = -1;
        if (bin_doc_tail[b] < 0) bin_doc_head[b] = f;
        else frag_next[bin_doc_tail[b]] = f;
        bin_doc_tail[b] = f;

        int32_t new_space = space - L;
        if (new_space > 0) {
            if (sp_tail[new_space] < 0) {
                sp_head[new_space] = b;
                seg_set(tree, tree_size, new_space, new_space);
            } else {
                bin_sp_next[sp_tail[new_space]] = b;
            }
            sp_tail[new_space] = b;
        }
    }

    res->col_data = (uint8_t **)calloc((size_t)num_cols, sizeof(uint8_t *));
    res->offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    res->seq_lengths = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    res->seq_offsets = (int32_t *)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    if (!res->col_data || !res->offsets || !res->seq_lengths || !res->seq_offsets) goto fail_multi;
    for (int32_t c = 0; c < num_cols; c++) {
        size_t nbytes = (size_t)total_ids * (size_t)col_elem_bytes[c];
        res->col_data[c] = (uint8_t *)malloc(nbytes ? nbytes : 1u);
        if (!res->col_data[c]) goto fail_multi;
    }

    int32_t id_w = 0, sq_w = 0;
    res->offsets[0] = 0;
    res->seq_offsets[0] = 0;
    for (int32_t b = 0; b < num_bins; b++) {
        for (int32_t f = bin_doc_head[b]; f >= 0; f = frag_next[f]) {
            int32_t flen = frag_len[f];
            int32_t fstart = frag_start[f];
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
    res->num_bins = num_bins;

    free(frag_start); free(frag_len); free(sorted_idx); free(count);
    free(sp_head); free(sp_tail); free(bin_sp_next);
    free(bin_doc_head); free(bin_doc_tail);
    free(frag_next); free(tree);
    return res;

fail_multi:
    free(frag_start); free(frag_len); free(sorted_idx); free(count);
    free(sp_head); free(sp_tail); free(bin_sp_next);
    free(bin_doc_head); free(bin_doc_tail);
    free(frag_next); free(tree);
    bpe_multi_packed_result_free(res);
    return NULL;
}

/* ---------------------- One-shot pthread batch runner -------------------- */

typedef struct {
    const uint8_t *data;
    const void    *offsets;
    int32_t        is_large;
    int64_t        arr_offset;
    int64_t        num_rows;
    int64_t        row_start;
} ArrowChunkDesc;

typedef struct {
    int32_t *ids;
    int32_t *offsets;
    int32_t *seq_lengths;
    int32_t *seq_offsets;
    int64_t  num_ids;
    int32_t  num_rows;   /* out_docs if unpacked, num_bins if packed */
    int32_t  num_frags;  /* packed only */
    int32_t  kept_rows;

    /* Temporary state held only for batches with fallbacks until finalize(). */
    BpeChunkResult *pending_res;
    int32_t        *fb_chunk_idx;
    int32_t         fb_global_start;
} BatchSlot;

typedef struct {
    int32_t    num_batches;
    int32_t    pack_mode;   /* 0=unpacked, 1=bfd, 2=bfd_split */
    int32_t    eos_id;
    int32_t    cap;
    int32_t    seq_length;
    int32_t    num_threads;
    int64_t    kept_rows;
    int32_t    total_fallbacks;
    int32_t    error_code;

    BatchSlot *batches;
    int32_t   *fb_chunk_idx;
    int64_t   *fb_byte_start;
    int64_t   *fb_byte_end;
} BpeBatchesResult;

void bpe_batches_result_free(BpeBatchesResult *r) {
    if (!r) return;
    if (r->batches) {
        for (int32_t b = 0; b < r->num_batches; b++) {
            free(r->batches[b].ids);
            free(r->batches[b].offsets);
            free(r->batches[b].seq_lengths);
            free(r->batches[b].seq_offsets);
            bpe_chunk_result_free(r->batches[b].pending_res);
            free(r->batches[b].fb_chunk_idx);
        }
        free(r->batches);
    }
    free(r->fb_chunk_idx);
    free(r->fb_byte_start);
    free(r->fb_byte_end);
    free(r);
}

typedef struct {
    const BpeModel       *model;
    const ArrowChunkDesc *chunks;
    int32_t               num_chunks;
    int64_t               total_rows;
    int32_t               batch_size;
    BpeBatchesResult     *res;
    int32_t               next_batch;
    int32_t               err;
} BatchEncodeCtx;

static int find_arrow_chunk(const ArrowChunkDesc *chunks, int32_t num_chunks, int64_t row) {
    int32_t lo = 0, hi = num_chunks - 1;
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (row < chunks[mid].row_start) hi = mid - 1;
        else if (row >= chunks[mid].row_start + chunks[mid].num_rows) lo = mid + 1;
        else return mid;
    }
    return 0;
}

static int pack_ids_into_slot(
    BatchSlot *slot, const int32_t *in_ids, const int32_t *in_offsets,
    int32_t num_docs, int32_t seq_length, int32_t split_overflow
) {
    BpePackedResult *pk = bpe_pack_bfd(in_ids, in_offsets, 0, num_docs, seq_length, split_overflow);
    if (!pk) return -1;
    slot->ids = pk->ids;
    slot->offsets = pk->offsets;
    slot->seq_lengths = pk->seq_lengths;
    slot->seq_offsets = pk->seq_offsets;
    slot->num_ids = pk->num_ids;
    slot->num_rows = pk->num_bins;
    slot->num_frags = pk->num_frags;
    /* Transfer buffer ownership to slot and free only the shell struct. */
    pk->ids = NULL;
    pk->offsets = NULL;
    pk->seq_lengths = NULL;
    pk->seq_offsets = NULL;
    bpe_packed_result_free(pk);
    return 0;
}

static void *batch_encode_worker(void *arg) {
    BatchEncodeCtx *ctx = (BatchEncodeCtx *)arg;
    const BpeModel *m = ctx->model;
    BpeBatchesResult *res = ctx->res;
    BpeWorkerCache *cache = bpe_cache_create();
    if (!cache) {
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    IdVec scratch_ids = {0};
    int32_t *scratch_offs = (int32_t *)malloc((size_t)(ctx->batch_size + 1) * sizeof(int32_t));
    if (!scratch_offs) {
        bpe_cache_free(cache);
        __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t b = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= res->num_batches) break;

        int64_t g_start = (int64_t)b * (int64_t)ctx->batch_size;
        int32_t num_docs = (int32_t)((g_start + ctx->batch_size <= ctx->total_rows)
                                         ? ctx->batch_size
                                         : (ctx->total_rows - g_start));
        int32_t ac = find_arrow_chunk(ctx->chunks, ctx->num_chunks, g_start);

        /* In packed mode reuse worker-local scratch_ids; in unpacked mode allocate directly for zero-copy transfer. */
        IdVec local_ids = {0};
        IdVec *ids_p = (res->pack_mode != 0) ? &scratch_ids : &local_ids;
        ids_p->len = 0;

        int32_t *doc_offs = (res->pack_mode != 0)
            ? scratch_offs
            : (int32_t *)malloc((size_t)(num_docs + 1) * sizeof(int32_t));
        if (!doc_offs) {
            free(local_ids.data);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }
        doc_offs[0] = 0;

        FbVec fb = {0};
        int32_t *fb_ac = NULL;
        int32_t fb_ac_cap = 0;
        int has_empty_doc = 0;
        int failed = 0;

        for (int32_t d = 0; d < num_docs; d++) {
            int64_t g = g_start + d;
            while (ac + 1 < ctx->num_chunks && g >= ctx->chunks[ac].row_start + ctx->chunks[ac].num_rows) ac++;
            const ArrowChunkDesc *cd = &ctx->chunks[ac];
            int64_t lidx = cd->arr_offset + (g - cd->row_start);
            int64_t b0, b1;
            if (cd->is_large) {
                const int64_t *o64 = (const int64_t *)cd->offsets;
                b0 = o64[lidx];
                b1 = o64[lidx + 1];
            } else {
                const int32_t *o32 = (const int32_t *)cd->offsets;
                b0 = (int64_t)o32[lidx];
                b1 = (int64_t)o32[lidx + 1];
            }
            size_t dlen = (size_t)(b1 - b0);
            const uint8_t *s = (dlen > 0) ? (cd->data + b0) : NULL;
            int64_t doc_id_start = ids_p->len;

            if (dlen == 0) {
                if (res->eos_id >= 0) {
                    if (idvec_reserve(ids_p, 1) != 0) { failed = 1; break; }
                    ids_p->data[ids_p->len++] = res->eos_id;
                } else {
                    has_empty_doc = 1;
                }
                if (ids_p->len > INT32_MAX - 16) { failed = 1; break; }
                doc_offs[d + 1] = (int32_t)ids_p->len;
                continue;
            }

            size_t first_uh = dlen;
            if (scan_document(m, s, dlen, &first_uh)) {
                if (fbvec_push(&fb, d, 0, b0, b1) != 0) { failed = 1; break; }
                if (fb.len > fb_ac_cap) {
                    int32_t ncap = fb_ac_cap ? fb_ac_cap * 2 : 128;
                    int32_t *na = (int32_t *)realloc(fb_ac, (size_t)ncap * sizeof(int32_t));
                    if (!na) { failed = 1; break; }
                    fb_ac = na;
                    fb_ac_cap = ncap;
                }
                fb_ac[fb.len - 1] = ac;
                doc_offs[d + 1] = (int32_t)ids_p->len;
                continue;
            }

            if (first_uh == dlen) {
                int64_t stop_at = (res->cap >= 0) ? (doc_id_start + (int64_t)res->cap) : -1;
                if (encode_segment(m, cache, s, 0, dlen, ids_p, stop_at) != 0) { failed = 1; break; }
                if (res->cap >= 0 && ids_p->len > doc_id_start + (int64_t)res->cap) {
                    ids_p->len = doc_id_start + (int64_t)res->cap;
                }
                if (res->eos_id >= 0) {
                    if (idvec_reserve(ids_p, 1) != 0) { failed = 1; break; }
                    ids_p->data[ids_p->len++] = res->eos_id;
                }
                if (ids_p->len == doc_id_start) has_empty_doc = 1;
                if (ids_p->len > INT32_MAX - 16) { failed = 1; break; }
                doc_offs[d + 1] = (int32_t)ids_p->len;
                continue;
            }

            size_t seg_start = 0;
            size_t k = first_uh;
            while (seg_start < dlen) {
                if (k >= dlen) {
                    if (encode_segment(m, cache, s, seg_start, dlen, ids_p, -1) != 0) { failed = 1; break; }
                    break;
                }
                size_t b_lo = seg_start;
                for (size_t bp = k; bp > seg_start; bp--) {
                    if (is_safe_boundary(s, bp, dlen)) { b_lo = bp; break; }
                }
                if (b_lo > seg_start) {
                    if (encode_segment(m, cache, s, seg_start, b_lo, ids_p, -1) != 0) { failed = 1; break; }
                }
                size_t b_hi = dlen;
                size_t scan = k + 1;
                while (scan < dlen) {
                    if (s[scan] >= 0x80u) { scan++; continue; }
                    if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
                    scan++;
                }
                int32_t ins_pos = (int32_t)(ids_p->len - doc_id_start);
                if (fbvec_push(&fb, d, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi) != 0) { failed = 1; break; }
                if (fb.len > fb_ac_cap) {
                    int32_t ncap = fb_ac_cap ? fb_ac_cap * 2 : 128;
                    int32_t *na = (int32_t *)realloc(fb_ac, (size_t)ncap * sizeof(int32_t));
                    if (!na) { failed = 1; break; }
                    fb_ac = na;
                    fb_ac_cap = ncap;
                }
                fb_ac[fb.len - 1] = ac;
                seg_start = b_hi;
                if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, m->has_nfc);
            }
            if (failed) break;
            if (ids_p->len > INT32_MAX - 16) { failed = 1; break; }
            doc_offs[d + 1] = (int32_t)ids_p->len;
        }

        if (failed) {
            free(fb.doc_idx); free(fb.insert_pos); free(fb.byte_start); free(fb.byte_end);
            free(fb_ac);
            if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        BatchSlot *slot = &res->batches[b];
        if (fb.len == 0) {
            free(fb.doc_idx); free(fb.insert_pos); free(fb.byte_start); free(fb.byte_end);
            free(fb_ac);
            int32_t out_docs = num_docs;
            if (has_empty_doc) {
                int32_t out_d = 0;
                for (int32_t d = 0; d < num_docs; d++) {
                    int32_t s0 = doc_offs[d], s1 = doc_offs[d + 1];
                    if (s1 > s0) {
                        doc_offs[out_d + 1] = s1;
                        out_d++;
                    }
                }
                out_docs = out_d;
            }
            slot->kept_rows = out_docs;
            if (res->pack_mode != 0) {
                if (pack_ids_into_slot(slot, ids_p->data, doc_offs, out_docs, res->seq_length, res->pack_mode == 2) != 0) {
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
            } else {
                slot->ids = local_ids.data;
                slot->offsets = doc_offs;
                slot->num_ids = ids_p->len;
                slot->num_rows = out_docs;
            }
        } else {
            BpeChunkResult *cr = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
            if (!cr) {
                free(fb.doc_idx); free(fb.insert_pos); free(fb.byte_start); free(fb.byte_end);
                free(fb_ac);
                if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
            if (res->pack_mode != 0) {
                cr->ids = ids_p->len ? (int32_t *)malloc((size_t)ids_p->len * sizeof(int32_t)) : NULL;
                cr->doc_offsets = (int32_t *)malloc((size_t)(num_docs + 1) * sizeof(int32_t));
                if ((ids_p->len && !cr->ids) || !cr->doc_offsets) {
                    free(cr->ids); free(cr->doc_offsets); free(cr);
                    free(fb.doc_idx); free(fb.insert_pos); free(fb.byte_start); free(fb.byte_end);
                    free(fb_ac);
                    __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                    break;
                }
                if (ids_p->len) memcpy(cr->ids, ids_p->data, (size_t)ids_p->len * sizeof(int32_t));
                memcpy(cr->doc_offsets, doc_offs, (size_t)(num_docs + 1) * sizeof(int32_t));
            } else {
                cr->ids = local_ids.data;
                cr->doc_offsets = doc_offs;
            }
            cr->num_ids = ids_p->len;
            cr->num_docs = num_docs;
            cr->out_docs = num_docs;
            cr->fb_doc_idx = fb.doc_idx;
            cr->fb_insert_pos = fb.insert_pos;
            cr->fb_byte_start = fb.byte_start;
            cr->fb_byte_end = fb.byte_end;
            cr->num_fallbacks = fb.len;
            slot->pending_res = cr;
            slot->fb_chunk_idx = fb_ac;
        }
    }

    free(scratch_ids.data);
    free(scratch_offs);
    bpe_cache_free(cache);
    return NULL;
}

BpeBatchesResult *bpe_encode_batches_mt(
    const BpeModel *m,
    const ArrowChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t batch_size,
    int32_t eos_id,
    int32_t cap,
    int32_t pack_mode,
    int32_t seq_length,
    int32_t num_threads
) {
    if (!m || num_chunks <= 0 || total_rows <= 0 || batch_size <= 0) return NULL;
    BpeBatchesResult *res = (BpeBatchesResult *)calloc(1, sizeof(BpeBatchesResult));
    if (!res) return NULL;
    int64_t nb64 = (total_rows + batch_size - 1) / batch_size;
    if (nb64 > INT32_MAX) { free(res); return NULL; }
    res->num_batches = (int32_t)nb64;
    res->pack_mode = pack_mode;
    res->eos_id = eos_id;
    res->cap = cap;
    res->seq_length = seq_length;
    res->num_threads = num_threads > 1 ? num_threads : 1;
    res->batches = (BatchSlot *)calloc((size_t)res->num_batches, sizeof(BatchSlot));
    if (!res->batches) { free(res); return NULL; }

    int32_t workers = res->num_threads;
    if (workers > res->num_batches) workers = res->num_batches;
    if (workers > 64) workers = 64;

    BatchEncodeCtx ctx = {m, chunks, num_chunks, total_rows, batch_size, res, 0, 0};
    if (workers == 1) {
        batch_encode_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, batch_encode_worker, &ctx) == 0) spawned++;
        }
        batch_encode_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }

    if (ctx.err != 0) {
        bpe_batches_result_free(res);
        return NULL;
    }

    int32_t total_fb = 0;
    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) {
        BatchSlot *slot = &res->batches[b];
        if (slot->pending_res != NULL) {
            slot->fb_global_start = total_fb;
            total_fb += slot->pending_res->num_fallbacks;
        } else {
            kept += slot->kept_rows;
        }
    }
    res->kept_rows = kept;
    res->total_fallbacks = total_fb;

    if (total_fb > 0) {
        res->fb_chunk_idx = (int32_t *)malloc((size_t)total_fb * sizeof(int32_t));
        res->fb_byte_start = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        res->fb_byte_end = (int64_t *)malloc((size_t)total_fb * sizeof(int64_t));
        if (!res->fb_chunk_idx || !res->fb_byte_start || !res->fb_byte_end) {
            bpe_batches_result_free(res);
            return NULL;
        }
        for (int32_t b = 0; b < res->num_batches; b++) {
            BatchSlot *slot = &res->batches[b];
            if (slot->pending_res == NULL) continue;
            int32_t nf = slot->pending_res->num_fallbacks;
            int32_t base = slot->fb_global_start;
            memcpy(res->fb_chunk_idx + base, slot->fb_chunk_idx, (size_t)nf * sizeof(int32_t));
            memcpy(res->fb_byte_start + base, slot->pending_res->fb_byte_start, (size_t)nf * sizeof(int64_t));
            memcpy(res->fb_byte_end + base, slot->pending_res->fb_byte_end, (size_t)nf * sizeof(int64_t));
        }
    }
    return res;
}

typedef struct {
    BpeBatchesResult *res;
    const int32_t    *fb_ids;
    const int32_t    *fb_offsets;
    int32_t           next_batch;
    int32_t           err;
} BatchFinalizeCtx;

static void *batch_finalize_worker(void *arg) {
    BatchFinalizeCtx *ctx = (BatchFinalizeCtx *)arg;
    BpeBatchesResult *res = ctx->res;
    for (;;) {
        if (__atomic_load_n(&ctx->err, __ATOMIC_ACQUIRE) != 0) break;
        int32_t b = __atomic_fetch_add(&ctx->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= res->num_batches) break;
        BatchSlot *slot = &res->batches[b];
        if (slot->pending_res == NULL) continue;

        BpeChunkResult *cr = slot->pending_res;
        int32_t nf = cr->num_fallbacks;
        int32_t gbase = slot->fb_global_start;
        int32_t base_id_off = ctx->fb_offsets[gbase];
        int32_t total_fb_ids = ctx->fb_offsets[gbase + nf] - base_id_off;

        /* Build local 0-based fb_offsets for this batch's fallbacks. */
        int32_t *local_fb_offs = (int32_t *)malloc((size_t)(nf + 1) * sizeof(int32_t));
        if (!local_fb_offs) { __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE); break; }
        for (int32_t k = 0; k <= nf; k++) local_fb_offs[k] = ctx->fb_offsets[gbase + k] - base_id_off;

        int64_t max_out = cr->num_ids + (int64_t)total_fb_ids + (int64_t)cr->num_docs + 16;
        int32_t *spliced_ids = (int32_t *)malloc((size_t)(max_out > 0 ? max_out : 1) * sizeof(int32_t));
        int32_t *spliced_offs = (int32_t *)malloc((size_t)(cr->num_docs + 1) * sizeof(int32_t));
        if (!spliced_ids || !spliced_offs) {
            free(local_fb_offs); free(spliced_ids); free(spliced_offs);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }
        int64_t out_nids = 0;
        int32_t out_docs = bpe_splice_fallbacks(
            cr,
            ctx->fb_ids + base_id_off,
            local_fb_offs,
            res->eos_id,
            res->cap,
            spliced_ids,
            spliced_offs,
            &out_nids
        );
        free(local_fb_offs);
        bpe_chunk_result_free(cr);
        slot->pending_res = NULL;
        free(slot->fb_chunk_idx);
        slot->fb_chunk_idx = NULL;

        if (out_docs < 0) {
            free(spliced_ids); free(spliced_offs);
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        slot->kept_rows = out_docs;
        if (res->pack_mode != 0) {
            int rc = pack_ids_into_slot(slot, spliced_ids, spliced_offs, out_docs, res->seq_length, res->pack_mode == 2);
            free(spliced_ids);
            free(spliced_offs);
            if (rc != 0) {
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
        } else {
            slot->ids = spliced_ids;
            slot->offsets = spliced_offs;
            slot->num_ids = out_nids;
            slot->num_rows = out_docs;
        }
    }
    return NULL;
}

int32_t bpe_finalize_batches_mt(BpeBatchesResult *res, const int32_t *fb_ids, const int32_t *fb_offsets) {
    if (!res) return -1;
    if (res->total_fallbacks == 0) return 0;
    if (!fb_offsets) return -1;

    int32_t workers = res->num_threads;
    if (workers > res->num_batches) workers = res->num_batches;
    if (workers > 64) workers = 64;

    BatchFinalizeCtx ctx = {res, fb_ids, fb_offsets, 0, 0};
    if (workers == 1) {
        batch_finalize_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, batch_finalize_worker, &ctx) == 0) spawned++;
        }
        batch_finalize_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }
    if (ctx.err != 0) return -1;

    int64_t kept = 0;
    for (int32_t b = 0; b < res->num_batches; b++) kept += res->batches[b].kept_rows;
    res->kept_rows = kept;
    return 0;
}
