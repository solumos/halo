/*
 * Zero-copy C99 ByteLevel-BPE accelerator over PyArrow UTF-8 string buffers.
 * Handles ASCII and common NFC-invariant UTF-8 blocks directly in C99; any
 * unhandled Unicode codepoint or added token falls back to the Rust tokenizer
 * at guaranteed pre-token boundaries.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Regex family identifiers (must match bpe_encoder.py). */
#define BPE_REGEX_QWEN3  1
#define BPE_REGEX_LLAMA3 2
#define BPE_REGEX_O200K  3
#define BPE_REGEX_TEKKEN 4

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
    int32_t    regex_mode;
    int32_t    ignore_merges;
    int32_t    byte_to_id[256];

    MergeSlot *merges;
    uint32_t   merge_mask;

    /* Direct raw-byte vocab map (populated only when ignore_merges != 0). */
    VocabSlot *direct_vocab;
    uint32_t   direct_vocab_mask;
    uint8_t   *direct_arena;
    size_t     direct_arena_len;

    /* Fused per-byte fast scan flags: bit 0 = added-token start, bit 1 = byte >= 0x80. */
    uint8_t    scan_flags[256];
    uint8_t    trig1[256];       /* bit 0: len==1 exact match; bit 1: len>=2 first byte */
    uint8_t    trig2_bits[8192]; /* 65536-bit bitmap indexed by (b0 << 8) | b1 */
    int32_t    added_head[256];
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
#define CC_UPPER  1u
#define CC_LOWER  2u
#define CC_LETTER 3u
#define CC_DIGIT  4u
#define CC_ALNUM  7u
#define CC_SPACE  8u
#define CC_NL     16u
#define CC_PUNCT  32u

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

/* Exact NFC-invariant classes for U+00A0..U+00FF (0 = fallback to Rust). */
static const uint8_t LATIN1_CLASS[96] = {
    /* A0..A7 */ CC_SPACE, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT, CC_PUNCT,
    /* A8..AF */ CC_PUNCT, CC_PUNCT, 0,        CC_PUNCT, CC_PUNCT, 0,        CC_PUNCT, CC_PUNCT,
    /* B0..B7 */ CC_PUNCT, CC_PUNCT, CC_DIGIT, CC_DIGIT, CC_PUNCT, 0,        CC_PUNCT, CC_PUNCT,
    /* B8..BF */ CC_PUNCT, CC_DIGIT, 0,        CC_PUNCT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_PUNCT,
    /* C0..C7 */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* C8..CF */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* D0..D7 */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_PUNCT,
    /* D8..DF */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_LOWER,
    /* E0..E7 */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* E8..EF */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* F0..F7 */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_PUNCT,
    /* F8..FF */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER
};

/* Exact NFC-invariant classes for Latin Extended-A U+0100..U+017F. */
static const uint8_t LATIN_EXT_A_CLASS[128] = {
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER,
    CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER,
    CC_LOWER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER,
    CC_UPPER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_UPPER, CC_LOWER, CC_LOWER
};

/* Classify a UTF-8 codepoint starting at s[p..end) with s[p] >= 0x80.
 * Returns class (> 0) and sets *out_len (2 or 3) if NFC-invariant and handled, else 0. */
static uint8_t classify_utf8_non_ascii(
    const uint8_t *s, size_t p, size_t end, int allow_lo, size_t *out_len
) {
    uint8_t b0 = s[p];
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        if (p + 1 >= end) return 0;
        uint8_t b1 = s[p + 1];
        if ((b1 & 0xC0u) != 0x80u) return 0;
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        *out_len = 2;
        if (cp >= 0x00A0u && cp <= 0x00FFu) return LATIN1_CLASS[cp - 0x00A0u];
        if (cp >= 0x0100u && cp <= 0x017Fu) return LATIN_EXT_A_CLASS[cp - 0x0100u];
        if ((cp >= 0x0391u && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03A9u)) return CC_UPPER;
        if (cp >= 0x03B1u && cp <= 0x03C9u) return CC_LOWER;
        if (cp >= 0x0410u && cp <= 0x042Fu) return CC_UPPER;
        if (cp >= 0x0430u && cp <= 0x044Fu) return CC_LOWER;
        return 0;
    }
    if (b0 == 0xE2) {
        if (p + 2 >= end) return 0;
        uint8_t b1 = s[p + 1];
        uint8_t b2 = s[p + 2];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        *out_len = 3;
        if (cp >= 0x2002u && cp <= 0x200Au) return CC_SPACE;
        if ((cp >= 0x2010u && cp <= 0x2027u) ||
            (cp >= 0x2030u && cp <= 0x2046u) ||
            cp == 0x20ACu ||
            cp == 0x2122u ||
            (cp >= 0x2190u && cp <= 0x21FFu) ||
            (cp >= 0x2200u && cp <= 0x22FFu) ||
            (cp >= 0x2500u && cp <= 0x25FFu)) {
            return CC_PUNCT;
        }
        return 0;
    }
    if (allow_lo && b0 >= 0xE4 && b0 <= 0xE9) {
        if (p + 2 >= end) return 0;
        uint8_t b1 = s[p + 1];
        uint8_t b2 = s[p + 2];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        if (cp >= 0x4E00u && cp <= 0x9FFFu) {
            *out_len = 3;
            return CC_LETTER;
        }
    }
    return 0;
}

/* Decode one verified handled UTF-8 codepoint at s[p..end). */
static inline size_t decode_cls(const uint8_t *s, size_t p, size_t end, int allow_lo, uint8_t *out_cls) {
    uint8_t b0 = s[p];
    if (b0 < 0x80u) {
        *out_cls = ASCII_CLASS[b0];
        return 1;
    }
    size_t clen = 1;
    *out_cls = classify_utf8_non_ascii(s, p, end, allow_lo, &clen);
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

static void vocab_map_insert(
    VocabSlot *slots, uint32_t mask, const uint8_t *arena, uint32_t off, uint32_t len, int32_t id
) {
    uint64_t h = hash_bytes(arena + off, len);
    uint32_t idx = (uint32_t)h & mask;
    for (;;) {
        if (slots[idx].hash == 0) {
            slots[idx].hash = h;
            slots[idx].off = off;
            slots[idx].len = len;
            slots[idx].id = id;
            return;
        }
        if (slots[idx].hash == h && slots[idx].len == len &&
            memcmp(arena + slots[idx].off, arena + off, len) == 0) {
            slots[idx].id = id;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static inline int vocab_map_lookup(
    const VocabSlot *slots, uint32_t mask, const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    uint64_t h = hash_bytes(key, len);
    uint32_t idx = (uint32_t)h & mask;
    for (;;) {
        uint64_t sh = slots[idx].hash;
        if (sh == 0) return 0;
        if (sh == h && slots[idx].len == (uint32_t)len &&
            memcmp(arena + slots[idx].off, key, len) == 0) {
            *out_id = slots[idx].id;
            return 1;
        }
        idx = (idx + 1u) & mask;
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
} RawVocabRec;

BpeModel *bpe_model_create(
    const uint8_t *vocab_json, size_t vocab_len,
    const uint8_t *merges_json, size_t merges_len,
    int32_t regex_mode, int32_t ignore_merges,
    const uint8_t *added_data, const int32_t *added_offsets, int32_t num_added
) {
    if (regex_mode < BPE_REGEX_QWEN3 || regex_mode > BPE_REGEX_TEKKEN) return NULL;
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->regex_mode = regex_mode;
    m->ignore_merges = ignore_merges ? 1 : 0;
    for (int i = 0; i < 256; i++) {
        m->byte_to_id[i] = -1;
        m->added_head[i] = -1;
        m->scan_flags[i] = (i >= 0x80) ? 2u : 0u;
    }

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
            m->scan_flags[b0] |= 1u;
            if (alen == 1) {
                m->trig1[b0] |= 1u;
            } else {
                uint8_t b1 = m->added_arena[s0 + 1];
                uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
                m->trig1[b0] |= 2u;
                m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
                m->added_entries[i].next = m->added_head[b0];
                m->added_head[b0] = i;
            }
        }
    }

    /* 2. Parse vocab JSON into temporary arena + record list. */
    ByteBuf v_arena = {0};
    size_t v_cap = vocab_len / 14 + 1024;
    RawVocabRec *v_recs = (RawVocabRec *)malloc(v_cap * sizeof(RawVocabRec));
    size_t v_count = 0;
    if (!v_recs) { bpe_model_free(m); return NULL; }
    if (bytebuf_reserve(&v_arena, vocab_len / 2 + 1024) != 0) goto fail_vocab;

    size_t pos = 0;
    skip_ws(vocab_json, vocab_len, &pos);
    if (pos >= vocab_len || vocab_json[pos] != '{') goto fail_vocab;
    pos++;
    while (pos < vocab_len) {
        skip_ws(vocab_json, vocab_len, &pos);
        if (pos < vocab_len && vocab_json[pos] == '}') { pos++; break; }
        size_t key_off = v_arena.len;
        if (parse_json_string(vocab_json, vocab_len, &pos, &v_arena) != 0) goto fail_vocab;
        size_t key_len = v_arena.len - key_off;
        skip_ws(vocab_json, vocab_len, &pos);
        if (pos >= vocab_len || vocab_json[pos] != ':') goto fail_vocab;
        pos++;
        int32_t tid = 0;
        if (parse_json_int32(vocab_json, vocab_len, &pos, &tid) != 0 || tid < 0) goto fail_vocab;

        if (v_count == v_cap) {
            size_t ncap = v_cap * 2;
            RawVocabRec *nr = (RawVocabRec *)realloc(v_recs, ncap * sizeof(RawVocabRec));
            if (!nr) goto fail_vocab;
            v_recs = nr;
            v_cap = ncap;
        }
        v_recs[v_count].off = (uint32_t)key_off;
        v_recs[v_count].len = (uint32_t)key_len;
        v_recs[v_count].id = tid;
        v_count++;

        skip_ws(vocab_json, vocab_len, &pos);
        if (pos < vocab_len && vocab_json[pos] == ',') pos++;
        else if (pos < vocab_len && vocab_json[pos] == '}') { pos++; break; }
        else goto fail_vocab;
    }

    uint32_t v_slots_n = next_pow2_u32(v_count * 2 + 64);
    uint32_t v_mask = v_slots_n - 1u;
    VocabSlot *v_map = (VocabSlot *)calloc(v_slots_n, sizeof(VocabSlot));
    if (!v_map) goto fail_vocab;
    for (size_t i = 0; i < v_count; i++) {
        vocab_map_insert(v_map, v_mask, v_arena.buf, v_recs[i].off, v_recs[i].len, v_recs[i].id);
    }

    /* Populate byte_to_id[0..255] via exact GPT-2 ByteLevel bijection. */
    uint16_t byte_to_cp[256];
    int16_t cp_to_byte[324];
    init_bytelevel_tables(byte_to_cp, cp_to_byte);
    for (int b = 0; b < 256; b++) {
        uint8_t enc[4];
        size_t elen = encode_utf8(byte_to_cp[b], enc);
        int32_t tid = -1;
        if (!vocab_map_lookup(v_map, v_mask, v_arena.buf, enc, elen, &tid)) {
            free(v_map);
            goto fail_vocab;
        }
        m->byte_to_id[b] = tid;
    }

    /* If ignore_merges, build COW-shared direct raw-byte vocab map for ALL ByteLevel tokens. */
    if (m->ignore_merges) {
        ByteBuf d_arena = {0};
        RawVocabRec *d_recs = (RawVocabRec *)malloc((v_count ? v_count : 1) * sizeof(RawVocabRec));
        size_t d_count = 0;
        uint8_t dec_tmp[1024];
        if (!d_recs) { free(v_map); goto fail_vocab; }
        if (bytebuf_reserve(&d_arena, v_arena.len + 1024) != 0) {
            free(d_recs);
            free(v_map);
            goto fail_vocab;
        }
        for (size_t i = 0; i < v_count; i++) {
            if (v_recs[i].len == 0 || v_recs[i].len > 2048) continue;
            int dlen = decode_bytelevel_bytes(cp_to_byte, v_arena.buf + v_recs[i].off, v_recs[i].len, dec_tmp, sizeof(dec_tmp));
            if (dlen > 0) {
                size_t doff = d_arena.len;
                if (bytebuf_reserve(&d_arena, (size_t)dlen) != 0) {
                    free(d_recs);
                    free(d_arena.buf);
                    free(v_map);
                    goto fail_vocab;
                }
                memcpy(d_arena.buf + doff, dec_tmp, (size_t)dlen);
                d_arena.len += (size_t)dlen;
                d_recs[d_count].off = (uint32_t)doff;
                d_recs[d_count].len = (uint32_t)dlen;
                d_recs[d_count].id = v_recs[i].id;
                d_count++;
            }
        }
        uint32_t d_slots_n = next_pow2_u32(d_count * 2 + 64);
        m->direct_vocab = (VocabSlot *)calloc(d_slots_n, sizeof(VocabSlot));
        if (!m->direct_vocab) {
            free(d_recs);
            free(d_arena.buf);
            free(v_map);
            goto fail_vocab;
        }
        m->direct_vocab_mask = d_slots_n - 1u;
        m->direct_arena = d_arena.buf;
        m->direct_arena_len = d_arena.len;
        for (size_t i = 0; i < d_count; i++) {
            vocab_map_insert(
                m->direct_vocab, m->direct_vocab_mask, m->direct_arena, d_recs[i].off, d_recs[i].len, d_recs[i].id
            );
        }
        free(d_recs);
    }

    free(v_recs);
    v_recs = NULL;

    /* 3. Parse merges JSON with zero-copy unescaped string views. */
    typedef struct {
        uint64_t key;
        uint32_t rank;
        int32_t  merged;
    } MergeRec;
    size_t m_cap = merges_len / 10 + 1024;
    MergeRec *m_recs = (MergeRec *)malloc(m_cap * sizeof(MergeRec));
    size_t m_count = 0;
    ByteBuf sc1 = {0}, sc2 = {0}, combined = {0};
    if (!m_recs) goto fail_merges;

    pos = 0;
    skip_ws(merges_json, merges_len, &pos);
    if (pos >= merges_len || merges_json[pos] != '[') goto fail_merges;
    pos++;
    uint32_t rank = 0;
    while (pos < merges_len) {
        skip_ws(merges_json, merges_len, &pos);
        if (pos < merges_len && merges_json[pos] == ']') { pos++; break; }
        const uint8_t *p1 = NULL, *p2 = NULL;
        size_t l1 = 0, l2 = 0;
        if (merges_json[pos] == '[') {
            pos++;
            skip_ws(merges_json, merges_len, &pos);
            if (parse_json_string_view(merges_json, merges_len, &pos, &p1, &l1, &sc1) != 0) goto fail_merges;
            skip_ws(merges_json, merges_len, &pos);
            if (pos >= merges_len || merges_json[pos] != ',') goto fail_merges;
            pos++;
            skip_ws(merges_json, merges_len, &pos);
            if (parse_json_string_view(merges_json, merges_len, &pos, &p2, &l2, &sc2) != 0) goto fail_merges;
            skip_ws(merges_json, merges_len, &pos);
            if (pos >= merges_len || merges_json[pos] != ']') goto fail_merges;
            pos++;
        } else if (merges_json[pos] == '"') {
            const uint8_t *p_all = NULL;
            size_t l_all = 0;
            if (parse_json_string_view(merges_json, merges_len, &pos, &p_all, &l_all, &sc1) != 0) goto fail_merges;
            const uint8_t *sp = (const uint8_t *)memchr(p_all, ' ', l_all);
            if (!sp) goto fail_merges;
            p1 = p_all;
            l1 = (size_t)(sp - p_all);
            p2 = sp + 1;
            l2 = l_all - l1 - 1;
        } else {
            goto fail_merges;
        }

        int32_t id1 = -1, id2 = -1, id12 = -1;
        if (vocab_map_lookup(v_map, v_mask, v_arena.buf, p1, l1, &id1) &&
            vocab_map_lookup(v_map, v_mask, v_arena.buf, p2, l2, &id2)) {
            uint8_t stack_comb[256];
            uint8_t *cbuf = stack_comb;
            if (l1 + l2 > sizeof(stack_comb)) {
                combined.len = 0;
                if (bytebuf_reserve(&combined, l1 + l2) != 0) goto fail_merges;
                cbuf = combined.buf;
            }
            memcpy(cbuf, p1, l1);
            memcpy(cbuf + l1, p2, l2);
            if (vocab_map_lookup(v_map, v_mask, v_arena.buf, cbuf, l1 + l2, &id12)) {
                if (m_count == m_cap) {
                    size_t ncap = m_cap * 2;
                    MergeRec *nm = (MergeRec *)realloc(m_recs, ncap * sizeof(MergeRec));
                    if (!nm) goto fail_merges;
                    m_recs = nm;
                    m_cap = ncap;
                }
                m_recs[m_count].key = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
                m_recs[m_count].rank = rank;
                m_recs[m_count].merged = id12;
                m_count++;
            }
        }
        rank++;

        skip_ws(merges_json, merges_len, &pos);
        if (pos < merges_len && merges_json[pos] == ',') pos++;
        else if (pos < merges_len && merges_json[pos] == ']') { pos++; break; }
        else goto fail_merges;
    }

    uint32_t m_slots_n = next_pow2_u32(m_count * 2 + 64);
    m->merges = (MergeSlot *)malloc(m_slots_n * sizeof(MergeSlot));
    if (!m->merges) goto fail_merges;
    m->merge_mask = m_slots_n - 1u;
    for (uint32_t i = 0; i < m_slots_n; i++) m->merges[i].key = MERGE_EMPTY_KEY;
    for (size_t i = 0; i < m_count; i++) {
        uint64_t k = m_recs[i].key;
        uint32_t idx = (uint32_t)hash_u64(k) & m->merge_mask;
        for (;;) {
            if (m->merges[idx].key == MERGE_EMPTY_KEY) {
                m->merges[idx].key = k;
                m->merges[idx].rank = m_recs[i].rank;
                m->merges[idx].merged = m_recs[i].merged;
                break;
            }
            if (m->merges[idx].key == k) {
                if (m_recs[i].rank < m->merges[idx].rank) {
                    m->merges[idx].rank = m_recs[i].rank;
                    m->merges[idx].merged = m_recs[i].merged;
                }
                break;
            }
            idx = (idx + 1u) & m->merge_mask;
        }
    }

    free(m_recs);
    free(sc1.buf);
    free(sc2.buf);
    free(combined.buf);
    free(v_map);
    free(v_arena.buf);
    return m;

fail_merges:
    free(m_recs);
    free(sc1.buf);
    free(sc2.buf);
    free(combined.buf);
    free(v_map);
fail_vocab:
    free(v_recs);
    free(v_arena.buf);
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
    uint32_t idx = (uint32_t)hash_u64(k) & m->merge_mask;
    for (;;) {
        uint64_t sk = m->merges[idx].key;
        if (sk == MERGE_EMPTY_KEY) return 0;
        if (sk == k) {
            *out_rank = m->merges[idx].rank;
            *out_merged = m->merges[idx].merged;
            return 1;
        }
        idx = (idx + 1u) & m->merge_mask;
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

static int bpe_merge_long(const BpeModel *m, const uint8_t *word, size_t wlen, IdVec *out) {
    BpeNode *nodes = (BpeNode *)malloc(wlen * sizeof(BpeNode));
    if (!nodes) return -1;
    for (size_t i = 0; i < wlen; i++) {
        nodes[i].id = m->byte_to_id[word[i]];
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1 < wlen) ? (int32_t)(i + 1) : -1;
    }
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < wlen; i++) {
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

static int encode_word(const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out) {
    if (wlen == 0) return 0;
    if (wlen == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->byte_to_id[word[0]];
        return 0;
    }

    if (m->ignore_merges && m->direct_vocab != NULL) {
        int32_t direct_id = -1;
        if (vocab_map_lookup(m->direct_vocab, m->direct_vocab_mask, m->direct_arena, word, wlen, &direct_id)) {
            if (idvec_reserve(out, 1) != 0) return -1;
            out->data[out->len++] = direct_id;
            return 0;
        }
    }

    if (wlen > WORD_CACHE_MAX_WORD) return bpe_merge_long(m, word, wlen, out);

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
    int n = (int)wlen;
    for (int i = 0; i < n; i++) syms[i] = m->byte_to_id[word[i]];
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        int best_pos = -1;
        int32_t best_id = -1;
        for (int i = 0; i < n - 1; i++) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[i], syms[i + 1], &r, &nid) && r < best_rank) {
                best_rank = r;
                best_pos = i;
                best_id = nid;
            }
        }
        if (best_pos < 0) break;
        syms[best_pos] = best_id;
        for (int i = best_pos + 1; i < n - 1; i++) syms[i] = syms[i + 1];
        n--;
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

/* ---------------------- UTF-8 Pre-Tokenizer DFAs ------------------------- */

static size_t next_pretoken_qwen3_llama3(const uint8_t *s, size_t p, size_t end, int max_digits) {
    /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[p] == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, 1, &cls0);

    /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (cls0 & CC_LETTER) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 1, &cq);
            if (!(cq & CC_LETTER)) break;
            q += lq;
        }
        return q;
    }
    if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + len0, end, 1, &cls1);
        if (cls1 & CC_LETTER) {
            size_t q = p + len0 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, 1, &cq);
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
            size_t lq = decode_cls(s, q, end, 1, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* (leading space is literal ASCII 0x20) */
    if (cls0 & CC_PUNCT) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 1, &cq);
            if (!(cq & CC_PUNCT)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
        return q;
    }
    if (s[p] == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, 1, &cls1);
        if (cls1 & CC_PUNCT) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, 1, &cq);
                if (!(cq & CC_PUNCT)) break;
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
        size_t lq = decode_cls(s, q, end, 1, &cq);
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
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits
) {
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, 0, &cls0);

    /* Branches 1 & 2: optional prefix + [Lu]*[Ll]* (>=1 letter) + optional contraction. */
    size_t letter_start = end;
    if (cls0 & CC_LETTER) {
        letter_start = p;
    } else if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        (void)decode_cls(s, p + len0, end, 0, &cls1);
        if (cls1 & CC_LETTER) letter_start = p + len0;
    }
    if (letter_start < end) {
        size_t q = letter_start;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 0, &cq);
            if (!(cq & CC_UPPER)) break;
            q += lq;
        }
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 0, &cq);
            if (!(cq & CC_LOWER)) break;
            q += lq;
        }
        if (allow_contraction) q += match_contraction(s, q, end);
        return q;
    }
    /* Branch 3: \p{N}{1,3} or \p{N} */
    if (cls0 & CC_DIGIT) {
        size_t q = p + len0;
        int taken = 1;
        while (taken < max_digits && q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 0, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (cls0 & CC_PUNCT) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, 0, &cq);
            if (!(cq & CC_PUNCT)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
        return q;
    }
    if (s[p] == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, 0, &cls1);
        if (cls1 & CC_PUNCT) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, 0, &cq);
                if (!(cq & CC_PUNCT)) break;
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
        size_t lq = decode_cls(s, q, end, 0, &cq);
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
    size_t p = start;
    int mode = m->regex_mode;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q;
        if (mode == BPE_REGEX_QWEN3) q = next_pretoken_qwen3_llama3(s, p, end, 1);
        else if (mode == BPE_REGEX_LLAMA3) q = next_pretoken_qwen3_llama3(s, p, end, 3);
        else if (mode == BPE_REGEX_O200K) q = next_pretoken_o200k_tekken(s, p, end, 1, 3);
        else q = next_pretoken_o200k_tekken(s, p, end, 0, 1);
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
        uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[i + 1];
        if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
            for (int32_t e = m->added_head[b0]; e >= 0; e = m->added_entries[e].next) {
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
    int allow_lo = (m->regex_mode <= BPE_REGEX_LLAMA3);
    size_t i = 0;
    while (i < len) {
        uint8_t f = flags[s[i]];
        if (!f) { i++; continue; }
        if ((f & 1u) && match_added_at(m, s, i, len)) return 1;
        if (f & 2u) {
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, i, len, allow_lo, &clen) != 0) {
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

static size_t find_next_unhandled(const uint8_t *s, size_t start, size_t end, int allow_lo) {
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
        if (classify_utf8_non_ascii(s, i, end, allow_lo, &clen) != 0) {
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
            if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, m->regex_mode <= BPE_REGEX_LLAMA3);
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
    int32_t *bin_len = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *bin_cnt = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)num_frags * sizeof(int32_t));

    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    int32_t *tree = (int32_t *)calloc((size_t)(2 * tree_size), sizeof(int32_t));

    if (!frag_start || !frag_len || !sorted_idx || !count || !sp_head || !sp_tail ||
        !bin_sp_next || !bin_doc_head || !bin_doc_tail || !bin_len || !bin_cnt || !frag_next || !tree) {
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
            bin_len[b] = 0;
            bin_cnt[b] = 0;
            bin_sp_next[b] = -1;
        }

        frag_next[f] = -1;
        if (bin_doc_tail[b] < 0) bin_doc_head[b] = f;
        else frag_next[bin_doc_tail[b]] = f;
        bin_doc_tail[b] = f;
        bin_len[b] += L;
        bin_cnt[b]++;

        int32_t new_space = space - L;
        if (new_space > 0) {
            if (sp_tail[new_space] < 0) sp_head[new_space] = b;
            else bin_sp_next[sp_tail[new_space]] = b;
            sp_tail[new_space] = b;
            seg_set(tree, tree_size, new_space, new_space);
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
    free(bin_doc_head); free(bin_doc_tail); free(bin_len); free(bin_cnt);
    free(frag_next); free(tree);
    return res;

fail:
    free(frag_start); free(frag_len); free(sorted_idx); free(count);
    free(sp_head); free(sp_tail); free(bin_sp_next);
    free(bin_doc_head); free(bin_doc_tail); free(bin_len); free(bin_cnt);
    free(frag_next); free(tree);
    bpe_packed_result_free(res);
    return NULL;
}
