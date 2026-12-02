/*
 * Zero-copy C99 ASCII ByteLevel-BPE accelerator operating directly over PyArrow
 * UTF-8 string buffers. Non-ASCII spans and added tokens fall back cleanly to
 * the caller's HuggingFace Rust tokenizer at guaranteed pre-token boundaries.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Regex family identifiers (must match bpe_encoder.py). */
#define BPE_REGEX_QWEN3  1
#define BPE_REGEX_LLAMA3 2
#define BPE_REGEX_O200K  3
#define BPE_REGEX_TEKKEN 4

/* Sentinel for empty open-addressed merge hash slot (token IDs are non-negative). */
#define MERGE_EMPTY_KEY UINT64_MAX

/* Per-worker word cache parameters (power-of-two slots; bounded RSS per worker). */
#define WORD_CACHE_SLOTS     65536u
#define WORD_CACHE_MASK      (WORD_CACHE_SLOTS - 1u)
#define WORD_CACHE_KEY_CAP   (2u * 1024u * 1024u)
#define WORD_CACHE_VAL_CAP   (256u * 1024u)
#define WORD_CACHE_MAX_WORD  64u

/* Stack fast-path limit for BPE merging before switching to O(n log n) min-heap. */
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
    int32_t    byte_to_id[128];

    /* Pair merge table: ((uint64_t)left << 32) | right -> (rank, merged). */
    MergeSlot *merges;
    uint32_t   merge_mask;

    /* Direct raw-ASCII vocab map (populated only when ignore_merges != 0). */
    VocabSlot *ascii_vocab;
    uint32_t   ascii_vocab_mask;
    uint8_t   *ascii_arena;
    size_t     ascii_arena_len;

    /* Added-token exact-match detector. */
    uint8_t    trig1[256];       /* bit 0: len==1 exact match; bit 1: len>=2 first byte */
    uint8_t    trig2_bits[8192]; /* 65536-bit bitmap indexed by (b0 << 8) | b1 */
    int32_t    added_head[256];  /* bucket head by first byte for len>=2 added tokens */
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
    uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)len;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h | 1ULL; /* reserve 0 for empty slot */
}

/* ASCII byte classification flags. */
#define CC_UPPER  1u
#define CC_LOWER  2u
#define CC_LETTER 3u /* CC_UPPER | CC_LOWER */
#define CC_DIGIT  4u
#define CC_ALNUM  7u /* CC_LETTER | CC_DIGIT */
#define CC_SPACE  8u /* Unicode White_Space in ASCII: 0x09..0x0D, 0x20 */
#define CC_NL     16u /* '\r' or '\n' */

static const uint8_t ASCII_CLASS[128] = {
    /* 0x00..0x07 */ 0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x08..0x0F */ 0, CC_SPACE, CC_SPACE | CC_NL, CC_SPACE, CC_SPACE, CC_SPACE | CC_NL, 0, 0,
    /* 0x10..0x17 */ 0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x18..0x1F */ 0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x20..0x27 */ CC_SPACE, 0, 0, 0, 0, 0, 0, 0,
    /* 0x28..0x2F */ 0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x30..0x37 */ CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT, CC_DIGIT,
    /* 0x38..0x3F */ CC_DIGIT, CC_DIGIT, 0, 0, 0, 0, 0, 0,
    /* 0x40..0x47 */ 0, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x48..0x4F */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x50..0x57 */ CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER, CC_UPPER,
    /* 0x58..0x5F */ CC_UPPER, CC_UPPER, CC_UPPER, 0, 0, 0, 0, 0,
    /* 0x60..0x67 */ 0, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x68..0x6F */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x70..0x77 */ CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER, CC_LOWER,
    /* 0x78..0x7F */ CC_LOWER, CC_LOWER, CC_LOWER, 0, 0, 0, 0, 0
};

static inline int is_ascii_letter(uint8_t c) { return (ASCII_CLASS[c] & CC_LETTER) != 0; }
static inline int is_ascii_upper(uint8_t c)  { return (ASCII_CLASS[c] & CC_UPPER) != 0; }
static inline int is_ascii_lower(uint8_t c)  { return (ASCII_CLASS[c] & CC_LOWER) != 0; }
static inline int is_ascii_digit(uint8_t c)  { return (ASCII_CLASS[c] & CC_DIGIT) != 0; }
static inline int is_ascii_alnum(uint8_t c)  { return (ASCII_CLASS[c] & CC_ALNUM) != 0; }
static inline int is_ascii_space(uint8_t c)  { return (ASCII_CLASS[c] & CC_SPACE) != 0; }
static inline int is_ascii_nl(uint8_t c)     { return (ASCII_CLASS[c] & CC_NL) != 0; }
static inline int is_ascii_punct(uint8_t c)  { return (ASCII_CLASS[c] & (CC_ALNUM | CC_SPACE)) == 0; }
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
    return curr == ' ' && prev < 0x80 && next < 0x80 && is_ascii_alnum(prev) && is_ascii_letter(next);
}

/* ---------------------- Minimal RFC-8259 JSON parser --------------------- */

static inline void skip_ws(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    while (i < len) {
        uint8_t c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            i++;
        } else {
            break;
        }
    }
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
    } else if (cp <= 0x7FFu) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        dst[0] = (uint8_t)(0xF0u | (cp >> 18));
        dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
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

/* Parse a JSON string at *pos (starting with '"') and append UTF-8 bytes to out. */
static int parse_json_string(const uint8_t *s, size_t len, size_t *pos, ByteBuf *out) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        uint8_t c = s[i];
        if (c == '"') {
            *pos = i + 1;
            return 0;
        }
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
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 6 <= len && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, len, i + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            i += 6;
                        }
                    }
                }
                out->len += encode_utf8(cp, out->buf + out->len);
                break;
            }
            default:
                return -1;
        }
    }
    return -1;
}

static int skip_json_string(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        uint8_t c = s[i++];
        if (c == '"') {
            *pos = i;
            return 0;
        }
        if (c == '\\') {
            if (i >= len) return -1;
            i++;
        }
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
        if (pos < end && s[pos] == ',') {
            pos++;
        } else {
            break;
        }
    }
    free(key.buf);
    return rc;
}

int bpe_locate_model_fields(
    const uint8_t *json,
    size_t json_len,
    size_t *vocab_start,
    size_t *vocab_end,
    size_t *merges_start,
    size_t *merges_end
) {
    size_t ms = 0, me = 0;
    if (find_object_field(json, 0, json_len, "model", &ms, &me) != 0) return -1;
    if (find_object_field(json, ms, me, "vocab", vocab_start, vocab_end) != 0) return -2;
    if (find_object_field(json, ms, me, "merges", merges_start, merges_end) != 0) return -3;
    return 0;
}

/* ---------------------- Temporary string -> id map ----------------------- */

static uint32_t next_pow2_u32(size_t n) {
    uint32_t p = 64u;
    while ((size_t)p < n && p < (1u << 30)) p <<= 1;
    return p;
}

static int vocab_map_insert(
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
            return 0;
        }
        if (slots[idx].hash == h && slots[idx].len == len &&
            memcmp(arena + slots[idx].off, arena + off, len) == 0) {
            slots[idx].id = id;
            return 0;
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

/* Decode a ByteLevel UTF-8 token back to raw ASCII bytes (0..127).
 * Returns decoded length (>= 0) if every decoded byte is ASCII (< 0x80), else -1. */
static int decode_bytelevel_ascii(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    size_t i = 0, out = 0;
    while (i < src_len) {
        if (out >= dst_cap) return -1;
        uint8_t c = src[i];
        if (c >= 33 && c <= 126) {
            dst[out++] = c;
            i++;
        } else if (c == 0xC4 && i + 1 < src_len) {
            uint8_t c2 = src[i + 1];
            if (c2 >= 0x80 && c2 <= 0xA0) {
                dst[out++] = (uint8_t)(c2 - 0x80);
                i += 2;
            } else if (c2 == 0xA1) {
                dst[out++] = 127;
                i += 2;
            } else {
                return -1;
            }
        } else {
            return -1;
        }
    }
    return (int)out;
}

static size_t encode_bytelevel_ascii_byte(uint8_t b, uint8_t out[2]) {
    if (b >= 33 && b <= 126) {
        out[0] = b;
        return 1;
    }
    out[0] = 0xC4;
    out[1] = (b <= 32) ? (uint8_t)(0x80 + b) : 0xA1;
    return 2;
}

/* ---------------------- Model creation & teardown ------------------------ */

void bpe_model_free(BpeModel *m) {
    if (!m) return;
    free(m->merges);
    free(m->ascii_vocab);
    free(m->ascii_arena);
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
    const uint8_t *vocab_json,
    size_t vocab_len,
    const uint8_t *merges_json,
    size_t merges_len,
    int32_t regex_mode,
    int32_t ignore_merges,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    int32_t num_added
) {
    if (regex_mode < BPE_REGEX_QWEN3 || regex_mode > BPE_REGEX_TEKKEN) return NULL;
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->regex_mode = regex_mode;
    m->ignore_merges = ignore_merges ? 1 : 0;
    for (int i = 0; i < 128; i++) m->byte_to_id[i] = -1;
    for (int i = 0; i < 256; i++) m->added_head[i] = -1;

    /* 1. Build added-token matcher. */
    if (num_added > 0) {
        int32_t total_bytes = added_offsets[num_added];
        m->added_entries = (AddedEntry *)calloc((size_t)num_added, sizeof(AddedEntry));
        m->added_arena = (uint8_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1));
        if (!m->added_entries || !m->added_arena) {
            bpe_model_free(m);
            return NULL;
        }
        if (total_bytes > 0) memcpy(m->added_arena, added_data, (size_t)total_bytes);
        m->num_added = num_added;
        for (int32_t i = 0; i < num_added; i++) {
            int32_t s0 = added_offsets[i];
            int32_t s1 = added_offsets[i + 1];
            if (s1 <= s0) {
                /* Empty added token cannot be safely skipped; reject fast path. */
                bpe_model_free(m);
                return NULL;
            }
            uint32_t alen = (uint32_t)(s1 - s0);
            uint8_t b0 = m->added_arena[s0];
            m->added_entries[i].off = (uint32_t)s0;
            m->added_entries[i].len = alen;
            m->added_entries[i].next = -1;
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
    RawVocabRec *v_recs = NULL;
    size_t v_count = 0, v_cap = 0;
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
            size_t ncap = v_cap ? v_cap * 2 : 65536;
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
        if (pos < vocab_len && vocab_json[pos] == ',') {
            pos++;
        } else if (pos < vocab_len && vocab_json[pos] == '}') {
            pos++;
            break;
        } else {
            goto fail_vocab;
        }
    }

    /* Build temporary full vocab string -> id hash table. */
    uint32_t v_slots_n = next_pow2_u32(v_count * 2 + 64);
    uint32_t v_mask = v_slots_n - 1u;
    VocabSlot *v_map = (VocabSlot *)calloc(v_slots_n, sizeof(VocabSlot));
    if (!v_map) goto fail_vocab;
    for (size_t i = 0; i < v_count; i++) {
        vocab_map_insert(v_map, v_mask, v_arena.buf, v_recs[i].off, v_recs[i].len, v_recs[i].id);
    }

    /* Populate byte_to_id[0..127] and verify all ASCII bytes exist in vocab. */
    for (int b = 0; b < 128; b++) {
        uint8_t enc[2];
        size_t elen = encode_bytelevel_ascii_byte((uint8_t)b, enc);
        int32_t tid = -1;
        if (!vocab_map_lookup(v_map, v_mask, v_arena.buf, enc, elen, &tid)) {
            free(v_map);
            goto fail_vocab;
        }
        m->byte_to_id[b] = tid;
    }

    /* If ignore_merges, build compact read-only raw-ASCII vocab hash table. */
    if (m->ignore_merges) {
        ByteBuf a_arena = {0};
        RawVocabRec *a_recs = (RawVocabRec *)malloc((v_count ? v_count : 1) * sizeof(RawVocabRec));
        size_t a_count = 0;
        uint8_t dec_tmp[1024];
        if (!a_recs) {
            free(v_map);
            goto fail_vocab;
        }
        for (size_t i = 0; i < v_count; i++) {
            if (v_recs[i].len == 0 || v_recs[i].len > 2048) continue;
            int dlen = decode_bytelevel_ascii(v_arena.buf + v_recs[i].off, v_recs[i].len, dec_tmp, sizeof(dec_tmp));
            if (dlen > 0) {
                size_t aoff = a_arena.len;
                if (bytebuf_reserve(&a_arena, (size_t)dlen) != 0) {
                    free(a_recs);
                    free(a_arena.buf);
                    free(v_map);
                    goto fail_vocab;
                }
                memcpy(a_arena.buf + aoff, dec_tmp, (size_t)dlen);
                a_arena.len += (size_t)dlen;
                a_recs[a_count].off = (uint32_t)aoff;
                a_recs[a_count].len = (uint32_t)dlen;
                a_recs[a_count].id = v_recs[i].id;
                a_count++;
            }
        }
        uint32_t a_slots_n = next_pow2_u32(a_count * 2 + 64);
        m->ascii_vocab = (VocabSlot *)calloc(a_slots_n, sizeof(VocabSlot));
        if (!m->ascii_vocab) {
            free(a_recs);
            free(a_arena.buf);
            free(v_map);
            goto fail_vocab;
        }
        m->ascii_vocab_mask = a_slots_n - 1u;
        m->ascii_arena = a_arena.buf;
        m->ascii_arena_len = a_arena.len;
        for (size_t i = 0; i < a_count; i++) {
            vocab_map_insert(m->ascii_vocab, m->ascii_vocab_mask, m->ascii_arena, a_recs[i].off, a_recs[i].len, a_recs[i].id);
        }
        free(a_recs);
    }

    free(v_recs);
    v_recs = NULL;

    /* 3. Parse merges JSON (supports both "a b" strings and ["a", "b"] arrays). */
    /* First estimate capacity from byte size (~12 bytes/merge) and dynamically grow if needed. */
    typedef struct {
        uint64_t key;
        uint32_t rank;
        int32_t  merged;
    } MergeRec;
    MergeRec *m_recs = NULL;
    size_t m_count = 0, m_cap = 0;
    ByteBuf s1 = {0}, s2 = {0}, combined = {0};

    pos = 0;
    skip_ws(merges_json, merges_len, &pos);
    if (pos >= merges_len || merges_json[pos] != '[') goto fail_merges;
    pos++;
    uint32_t rank = 0;
    while (pos < merges_len) {
        skip_ws(merges_json, merges_len, &pos);
        if (pos < merges_len && merges_json[pos] == ']') { pos++; break; }
        s1.len = 0;
        s2.len = 0;
        if (merges_json[pos] == '[') {
            pos++;
            skip_ws(merges_json, merges_len, &pos);
            if (parse_json_string(merges_json, merges_len, &pos, &s1) != 0) goto fail_merges;
            skip_ws(merges_json, merges_len, &pos);
            if (pos >= merges_len || merges_json[pos] != ',') goto fail_merges;
            pos++;
            skip_ws(merges_json, merges_len, &pos);
            if (parse_json_string(merges_json, merges_len, &pos, &s2) != 0) goto fail_merges;
            skip_ws(merges_json, merges_len, &pos);
            if (pos >= merges_len || merges_json[pos] != ']') goto fail_merges;
            pos++;
        } else if (merges_json[pos] == '"') {
            combined.len = 0;
            if (parse_json_string(merges_json, merges_len, &pos, &combined) != 0) goto fail_merges;
            /* Split on single ASCII space separating the two tokens. */
            const uint8_t *sp = (const uint8_t *)memchr(combined.buf, ' ', combined.len);
            if (!sp) goto fail_merges;
            size_t l1 = (size_t)(sp - combined.buf);
            size_t l2 = combined.len - l1 - 1;
            if (bytebuf_reserve(&s1, l1) != 0 || bytebuf_reserve(&s2, l2) != 0) goto fail_merges;
            memcpy(s1.buf, combined.buf, l1);
            s1.len = l1;
            memcpy(s2.buf, sp + 1, l2);
            s2.len = l2;
        } else {
            goto fail_merges;
        }

        int32_t id1 = -1, id2 = -1, id12 = -1;
        if (vocab_map_lookup(v_map, v_mask, v_arena.buf, s1.buf, s1.len, &id1) &&
            vocab_map_lookup(v_map, v_mask, v_arena.buf, s2.buf, s2.len, &id2)) {
            combined.len = 0;
            if (bytebuf_reserve(&combined, s1.len + s2.len) != 0) goto fail_merges;
            memcpy(combined.buf, s1.buf, s1.len);
            memcpy(combined.buf + s1.len, s2.buf, s2.len);
            combined.len = s1.len + s2.len;
            if (vocab_map_lookup(v_map, v_mask, v_arena.buf, combined.buf, combined.len, &id12)) {
                if (m_count == m_cap) {
                    size_t ncap = m_cap ? m_cap * 2 : 131072;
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
        if (pos < merges_len && merges_json[pos] == ',') {
            pos++;
        } else if (pos < merges_len && merges_json[pos] == ']') {
            pos++;
            break;
        } else {
            goto fail_merges;
        }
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
                /* Keep earliest (lowest) rank on duplicate pair. */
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
    free(s1.buf);
    free(s2.buf);
    free(combined.buf);
    free(v_map);
    free(v_arena.buf);
    return m;

fail_merges:
    free(m_recs);
    free(s1.buf);
    free(s2.buf);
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

/* Dynamic int32 output array helper. */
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

/* O(n log n) min-heap BPE for long pre-tokens (> STACK_BPE_LIMIT bytes). */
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
            if (heap_push(&heap, &hlen, &hcap, it) != 0) {
                free(heap);
                free(nodes);
                return -1;
            }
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
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) {
                    free(heap);
                    free(nodes);
                    return -1;
                }
            }
        }
        if (rn >= 0) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, nodes[p].id, nodes[rn].id, &r, &nid)) {
                HeapItem nit = {r, p, rn, nodes[p].id, nodes[rn].id, nid};
                if (heap_push(&heap, &hlen, &hcap, nit) != 0) {
                    free(heap);
                    free(nodes);
                    return -1;
                }
            }
        }
    }
    free(heap);

    size_t count = 0;
    for (int32_t p = 0; p >= 0; p = nodes[p].next) count++;
    if (idvec_reserve(out, (int64_t)count) != 0) {
        free(nodes);
        return -1;
    }
    for (int32_t p = 0; p >= 0; p = nodes[p].next) {
        out->data[out->len++] = nodes[p].id;
    }
    free(nodes);
    return 0;
}

/* Encode one pure-ASCII pre-token into `out`. */
static int encode_ascii_word(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out
) {
    if (wlen == 0) return 0;
    if (wlen == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->byte_to_id[word[0]];
        return 0;
    }

    /* Fast path for ignore_merges=True: direct lookup in COW-shared ASCII vocab map. */
    if (m->ignore_merges && m->ascii_vocab != NULL) {
        int32_t direct_id = -1;
        if (vocab_map_lookup(m->ascii_vocab, m->ascii_vocab_mask, m->ascii_arena, word, wlen, &direct_id)) {
            if (idvec_reserve(out, 1) != 0) return -1;
            out->data[out->len++] = direct_id;
            return 0;
        }
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        return bpe_merge_long(m, word, wlen, out);
    }

    /* Per-worker word cache lookup. */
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

    /* Stack BPE merge loop: strictly merge leftmost minimum-rank pair each iteration. */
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

    /* Insert into per-worker word cache (bounded arena, 8-way bounded probe). */
    if (cache != NULL) {
        if (cache->key_used + wlen > WORD_CACHE_KEY_CAP || cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
            bpe_cache_reset(cache);
        }
        uint32_t target = slot_idx;
        for (int probe = 0; probe < 8; probe++) {
            uint32_t cand = (slot_idx + (uint32_t)probe) & WORD_CACHE_MASK;
            if (cache->slots[cand].hash == 0) {
                target = cand;
                break;
            }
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

/* ---------------------- ASCII Pre-Tokenizer DFAs ------------------------- */

static inline size_t next_pretoken_qwen3_llama3(
    const uint8_t *s, size_t p, size_t end, int max_digits
) {
    uint8_t c = s[p];
    /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (is_ascii_letter(c)) {
        size_t q = p + 1;
        while (q < end && is_ascii_letter(s[q])) q++;
        return q;
    }
    if (!is_ascii_nl(c) && !is_ascii_digit(c) && p + 1 < end && is_ascii_letter(s[p + 1])) {
        size_t q = p + 2;
        while (q < end && is_ascii_letter(s[q])) q++;
        return q;
    }
    /* Branch 3: \p{N} or \p{N}{1,3} */
    if (is_ascii_digit(c)) {
        size_t q = p + 1;
        int taken = 1;
        while (taken < max_digits && q < end && is_ascii_digit(s[q])) {
            q++;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* */
    if (is_ascii_punct(c) || (c == ' ' && p + 1 < end && is_ascii_punct(s[p + 1]))) {
        size_t q = (c == ' ') ? p + 2 : p + 1;
        while (q < end && is_ascii_punct(s[q])) q++;
        while (q < end && is_ascii_nl(s[q])) q++;
        return q;
    }
    /* Remaining bytes are strictly \s. Scan full whitespace run. */
    size_t q = p;
    size_t last_nl_plus_1 = 0;
    while (q < end && is_ascii_space(s[q])) {
        if (is_ascii_nl(s[q])) last_nl_plus_1 = q + 1;
        q++;
    }
    /* Branch 5: \s*[\r\n]+ */
    if (last_nl_plus_1 > 0) return last_nl_plus_1;
    /* Branch 6: \s+(?!\S) */
    if (q == end) return q;
    if (q - p > 1) return q - 1;
    /* Branch 7: \s+ */
    return q;
}

static inline size_t next_pretoken_o200k_tekken(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits
) {
    uint8_t c = s[p];
    /* Branches 1 & 2 (exact ASCII equivalence):
     * optional prefix (not \r,\n,letter,digit) if followed by letter,
     * then [A-Z]* then [a-z]* (with >= 1 letter), then optional contraction (O200K). */
    size_t letter_start = p;
    if (!is_ascii_letter(c)) {
        if (!is_ascii_nl(c) && !is_ascii_digit(c) && p + 1 < end && is_ascii_letter(s[p + 1])) {
            letter_start = p + 1;
        } else {
            letter_start = end; /* no match */
        }
    }
    if (letter_start < end) {
        size_t q = letter_start;
        while (q < end && is_ascii_upper(s[q])) q++;
        while (q < end && is_ascii_lower(s[q])) q++;
        if (allow_contraction) {
            q += match_contraction(s, q, end);
        }
        return q;
    }
    /* Branch 3: \p{N}{1,3} (O200K) or \p{N} (Tekken) */
    if (is_ascii_digit(c)) {
        size_t q = p + 1;
        int taken = 1;
        while (taken < max_digits && q < end && is_ascii_digit(s[q])) {
            q++;
            taken++;
        }
        return q;
    }
    /* Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (is_ascii_punct(c) || (c == ' ' && p + 1 < end && is_ascii_punct(s[p + 1]))) {
        size_t q = (c == ' ') ? p + 2 : p + 1;
        while (q < end && is_ascii_punct(s[q])) q++;
        while (q < end && (is_ascii_nl(s[q]) || s[q] == '/')) q++;
        return q;
    }
    /* Remaining bytes are strictly \s. Scan full whitespace run. */
    size_t q = p;
    size_t last_nl_plus_1 = 0;
    while (q < end && is_ascii_space(s[q])) {
        if (is_ascii_nl(s[q])) last_nl_plus_1 = q + 1;
        q++;
    }
    /* Branch 5: \s*[\r\n]+ */
    if (last_nl_plus_1 > 0) return last_nl_plus_1;
    /* Branch 6: \s+(?!\S) */
    if (q == end) return q;
    if (q - p > 1) return q - 1;
    /* Branch 7: \s+ */
    return q;
}

static int encode_ascii_segment(
    const BpeModel *m,
    BpeWorkerCache *cache,
    const uint8_t *s,
    size_t start,
    size_t end,
    IdVec *out,
    int64_t stop_at_len
) {
    size_t p = start;
    int mode = m->regex_mode;
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q;
        if (mode == BPE_REGEX_QWEN3) {
            q = next_pretoken_qwen3_llama3(s, p, end, 1);
        } else if (mode == BPE_REGEX_LLAMA3) {
            q = next_pretoken_qwen3_llama3(s, p, end, 3);
        } else if (mode == BPE_REGEX_O200K) {
            q = next_pretoken_o200k_tekken(s, p, end, 1, 3);
        } else {
            q = next_pretoken_o200k_tekken(s, p, end, 0, 1);
        }
        if (encode_ascii_word(m, cache, s + p, q - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}

/* ---------------------- Added-token & non-ASCII scan --------------------- */

static int contains_added_token(const BpeModel *m, const uint8_t *s, size_t len) {
    if (m->num_added == 0) return 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b0 = s[i];
        uint8_t t = m->trig1[b0];
        if (!t) continue;
        if (t & 1u) return 1;
        if ((t & 2u) && i + 1 < len) {
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[i + 1];
            if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
                for (int32_t e = m->added_head[b0]; e >= 0; e = m->added_entries[e].next) {
                    uint32_t alen = m->added_entries[e].len;
                    if (i + alen <= len &&
                        memcmp(s + i, m->added_arena + m->added_entries[e].off, alen) == 0) {
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static size_t find_first_non_ascii(const uint8_t *s, size_t start, size_t end) {
    size_t i = start;
    while (i + 8 <= end) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        if (w & 0x8080808080808080ULL) break;
        i += 8;
    }
    while (i < end && s[i] < 0x80) i++;
    return i;
}

/* ---------------------- Fallback vector helper --------------------------- */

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
        int32_t ncap = f->cap ? f->cap * 2 : 256;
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

/* ---------------------- Chunk encoding & splicing ------------------------ */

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
    const BpeModel *m,
    BpeWorkerCache *cache,
    const uint8_t *data,
    const void *offsets_ptr,
    int32_t is_large_offsets,
    int64_t arr_offset,
    int32_t num_docs,
    int32_t eos_id,
    int32_t cap
) {
    BpeChunkResult *res = (BpeChunkResult *)calloc(1, sizeof(BpeChunkResult));
    if (!res) return NULL;
    res->num_docs = num_docs;
    res->doc_offsets = (int32_t *)malloc((size_t)(num_docs + 1) * sizeof(int32_t));
    if (!res->doc_offsets) {
        free(res);
        return NULL;
    }
    res->doc_offsets[0] = 0;

    IdVec ids = {0};
    FbVec fb = {0};
    const int32_t *off32 = is_large_offsets ? NULL : (const int32_t *)offsets_ptr;
    const int64_t *off64 = is_large_offsets ? (const int64_t *)offsets_ptr : NULL;

    /* Pre-size output buffer roughly at bytes / 3.5. */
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
            res->doc_offsets[d + 1] = (int32_t)ids.len;
            continue;
        }

        if (contains_added_token(m, s, dlen)) {
            if (fbvec_push(&fb, d, 0, b0, b1) != 0) goto fail;
            res->doc_offsets[d + 1] = (int32_t)ids.len;
            continue;
        }

        size_t first_na = find_first_non_ascii(s, 0, dlen);
        if (first_na == dlen) {
            /* Fast path: 100% pure-ASCII document, no added tokens. */
            int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
            if (encode_ascii_segment(m, cache, s, 0, dlen, &ids, stop_at) != 0) goto fail;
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

        /* Mixed ASCII + non-ASCII document: splice at guaranteed safe boundaries. */
        size_t seg_start = 0;
        size_t k = first_na;
        while (seg_start < dlen) {
            if (k >= dlen) {
                if (encode_ascii_segment(m, cache, s, seg_start, dlen, &ids, -1) != 0) goto fail;
                break;
            }
            /* Walk backward from k to nearest safe boundary > seg_start. */
            size_t b_lo = seg_start;
            for (size_t b = k; b > seg_start; b--) {
                if (is_safe_boundary(s, b, dlen)) {
                    b_lo = b;
                    break;
                }
            }
            if (b_lo > seg_start) {
                if (encode_ascii_segment(m, cache, s, seg_start, b_lo, &ids, -1) != 0) goto fail;
            }
            /* Walk forward past non-ASCII bytes until a safe boundary (or end of doc). */
            size_t b_hi = dlen;
            size_t scan = k + 1;
            while (scan < dlen) {
                if (s[scan] >= 0x80) {
                    scan++;
                    continue;
                }
                if (is_safe_boundary(s, scan, dlen)) {
                    b_hi = scan;
                    break;
                }
                scan++;
            }
            int32_t ins_pos = (int32_t)(ids.len - doc_id_start);
            if (fbvec_push(&fb, d, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi) != 0) goto fail;
            seg_start = b_hi;
            if (seg_start < dlen) {
                k = find_first_non_ascii(s, seg_start, dlen);
            }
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

    /* When there are no fallbacks, drop any empty rows right now so output is final. */
    if (fb.len == 0 && has_empty_doc) {
        int32_t out_d = 0;
        for (int32_t d = 0; d < num_docs; d++) {
            int32_t s0 = res->doc_offsets[d];
            int32_t s1 = res->doc_offsets[d + 1];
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
    if (res->num_ids > 0) {
        memcpy(out_ids, res->ids, (size_t)res->num_ids * sizeof(int32_t));
    }
    memcpy(out_offsets, res->doc_offsets, (size_t)(res->out_docs + 1) * sizeof(int32_t));
}

int32_t bpe_splice_fallbacks(
    const BpeChunkResult *res,
    const int32_t *fb_ids,
    const int32_t *fb_id_offsets,
    int32_t eos_id,
    int32_t cap,
    int32_t *out_ids,
    int32_t *out_offsets,
    int64_t *out_num_ids
) {
    int32_t fb_cur = 0;
    int32_t nfb = res->num_fallbacks;
    int32_t out_d = 0;
    int64_t w = 0;
    out_offsets[0] = 0;

    for (int32_t d = 0; d < res->num_docs; d++) {
        int32_t b0 = res->doc_offsets[d];
        int32_t b1 = res->doc_offsets[d + 1];
        int32_t blen = b1 - b0;

        if (fb_cur >= nfb || res->fb_doc_idx[fb_cur] != d) {
            /* Pure-ASCII doc: cap and EOS were already applied in Pass 1. */
            if (blen > 0) {
                memcpy(out_ids + w, res->ids + b0, (size_t)blen * sizeof(int32_t));
                w += blen;
                out_offsets[++out_d] = (int32_t)w;
            }
            continue;
        }

        /* Mixed or added-token doc: interleave C99 segments with Rust fallback IDs. */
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
            int32_t f0 = fb_id_offsets[fb_cur];
            int32_t f1 = fb_id_offsets[fb_cur + 1];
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
        if (eos_id >= 0) {
            out_ids[w++] = eos_id;
        }
        if (w > doc_start) {
            out_offsets[++out_d] = (int32_t)w;
        }
    }

    *out_num_ids = w;
    return out_d;
}
