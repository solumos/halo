/*
 * Shared C99 types, inline hashing/cache/merge helpers, and cross-unit prototypes for
 * the native ByteLevel-BPE / SentencePiece-BPE encoder and BFD packer.
 */
#ifndef HALO_BPE_TYPES_H
#define HALO_BPE_TYPES_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Zero-header GCC/Clang vector SIMD helpers (avoids ~3,500 lines of <emmintrin.h> / ~35,000 of <immintrin.h>). */
#if (defined(__GNUC__) || defined(__clang__)) && defined(__SSE2__)
#define HALO_BPE_SSE2 1
typedef char bpe_v16c __attribute__((vector_size(16)));
typedef signed char bpe_v16s __attribute__((vector_size(16)));
typedef unsigned char bpe_v16u __attribute__((vector_size(16)));

static inline bpe_v16c bpe_v16_loadu(const void *p) {
    bpe_v16c v;
    memcpy(&v, p, 16);
    return v;
}

static inline bpe_v16c bpe_v16_splat(char c) {
    return (bpe_v16c){c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c};
}

static inline bpe_v16s bpe_v16s_splat(signed char c) {
    return (bpe_v16s){c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c};
}

static inline bpe_v16u bpe_v16u_splat(unsigned char c) {
    return (bpe_v16u){c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c};
}

static inline unsigned bpe_v16_movemask(bpe_v16c v) {
    return (unsigned)__builtin_ia32_pmovmskb128(v);
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX2__)
#define HALO_BPE_AVX2 1
typedef char bpe_v32c __attribute__((vector_size(32)));
typedef signed char bpe_v32s __attribute__((vector_size(32)));
typedef unsigned char bpe_v32u __attribute__((vector_size(32)));
typedef long long bpe_v4ll __attribute__((vector_size(32)));
typedef double bpe_v4d __attribute__((vector_size(32)));

static inline bpe_v32c bpe_v32_loadu(const void *p) {
    bpe_v32c v;
    memcpy(&v, p, 32);
    return v;
}

static inline bpe_v32u bpe_v32u_loadu(const void *p) {
    bpe_v32u v;
    memcpy(&v, p, 32);
    return v;
}

static inline bpe_v32c bpe_v32_splat(char c) {
    return (bpe_v32c){
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c
    };
}

static inline bpe_v32s bpe_v32s_splat(signed char c) {
    return (bpe_v32s){
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c
    };
}

static inline bpe_v32u bpe_v32u_splat(unsigned char c) {
    return (bpe_v32u){
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,
        c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c
    };
}

static inline unsigned bpe_v32_movemask(bpe_v32c v) {
    return (unsigned)__builtin_ia32_pmovmskb256(v);
}

static inline uint64_t bpe_v32_movemask64(bpe_v32c lo, bpe_v32c hi) {
    return ((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256(lo)) |
           (((uint64_t)(uint32_t)__builtin_ia32_pmovmskb256(hi)) << 32);
}
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512BW__)
#define HALO_BPE_AVX512BW 1
typedef char bpe_v64c __attribute__((vector_size(64)));
typedef signed char bpe_v64s __attribute__((vector_size(64)));
typedef unsigned char bpe_v64u __attribute__((vector_size(64)));

static inline bpe_v64u bpe_v64u_loadu(const void *p) {
    bpe_v64u v;
    memcpy(&v, p, 64);
    return v;
}

static inline bpe_v64c bpe_v64c_splat(char c) {
    bpe_v64c v;
    memset(&v, (unsigned char)c, 64);
    return v;
}

static inline bpe_v64s bpe_v64s_splat(signed char c) {
    bpe_v64s v;
    memset(&v, (unsigned char)c, 64);
    return v;
}

static inline bpe_v64u bpe_v64u_splat(unsigned char c) {
    bpe_v64u v;
    memset(&v, c, 64);
    return v;
}
#endif

/* Regex family identifiers (must match bpe_encoder.py). */
#define BPE_REGEX_QWEN3            1
#define BPE_REGEX_LLAMA3           2
#define BPE_REGEX_O200K            3
#define BPE_REGEX_TEKKEN           4
#define BPE_REGEX_SP_REPLACE_SPACE 5

/* Encoding flags for bpe_encode_one_doc_flags / bpe_encode_chunk_flags / bpe_encode_batches_mt. */
#define BPE_FLAG_SKIP_NFC        1
#define BPE_FLAG_SKIP_ADDED      2
#define BPE_FLAG_NO_INLINE_ADDED 4
#define BPE_FLAG_CHAT_PREENCODE  8

#define MERGE_EMPTY_KEY UINT64_MAX

/* Per-worker L2-hot 4-way SoA short-word cache (512 KiB) + 4-way set-associative word cache (256 KiB). */
#define FAST_CACHE_SET_BITS 13u
#define FAST_CACHE_SETS     (1u << FAST_CACHE_SET_BITS)
#define WORD_CACHE_SLOTS    8192u
#define WORD_CACHE_MASK     (WORD_CACHE_SLOTS - 1u)
#define WORD_CACHE_SET_MASK (WORD_CACHE_MASK & ~3u)
#define WORD_CACHE_KEY_CAP  (1024u * 1024u)
#define WORD_CACHE_VAL_CAP  (256u * 1024u)
#define WORD_CACHE_MAX_WORD 64u

#define STACK_BPE_LIMIT 64

extern const uint8_t UNI_STAGE1[4352];
extern const uint8_t UNI_STAGE2[19328];

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t  merged;
} MergeSlot;

/* 16-byte vocab slot (4 slots per 64B cache line; meta == 0 marks an empty slot).
 * For 1..8B keys: meta = len (1..8), data = raw zero-padded key bytes (zero v_arena dereference).
 * For len == 0 or len > 8: meta = 0x80000000 | tag31, data = (off << 32) | len. */
typedef struct {
    uint64_t data;
    uint32_t meta;
    int32_t  id;
} VocabSlot;

/* 16-byte direct-vocab slot (4 slots per 64B cache line; off_len == 0 marks an empty slot).
 * For 1..8B keys: off_len = len (1..8), data = raw zero-padded key bytes (zero d_arena dereference).
 * For 9..255B keys: off_len = (off << 8) | len, data = 64-bit hash. */
typedef struct {
    uint64_t data;
    uint32_t off_len;
    int32_t  id;
} DirectVocabSlot;

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  next;
    int32_t  id;
} AddedEntry;

typedef struct {
    uint32_t cp;
    int32_t  id;
} SpCpSlot;

typedef struct {
    uint32_t rank;
    int32_t  merged;
} AsciiPairMerge;

/* 16-byte direct-mapped slot (4 slots per 64B cache line) for 2..8-byte 1- or 2-token words.
 * meta packs [31:28]=key_len (2..8; 0=empty; 0xFFFFFFFFu=write-once claim in shared_fast),
 * [27]=is_pair, [26:0]=val0 (< 2^27). */
#define FAST_META_LEN_SHIFT  28u
#define FAST_META_PAIR_SHIFT 27u
#define FAST_META_PAIR_BIT   (1u << FAST_META_PAIR_SHIFT)
#define FAST_META_VAL0_MASK  0x07FFFFFFu
#define SHARED_FAST_SLOTS    65536u
#define SHARED_FAST_MASK     (SHARED_FAST_SLOTS - 1u)
#define SHARED_LONG_SLOTS    32768u
#define SHARED_LONG_MASK     (SHARED_LONG_SLOTS - 1u)

typedef struct {
    uint64_t k0;
    uint32_t meta;
    int32_t  val1;
} FastWordSlot;

/* 64-byte cache-line-aligned 4-way SoA set for per-worker 2..8B 1- or 2-token words (1x AVX2 vpcmpeqq). */
typedef struct __attribute__((aligned(64))) {
    uint64_t k0[4];
    uint32_t meta[4];
    int32_t  val1[4];
} FastWordSet;

/* 32-byte slot (2 slots per 64B cache line). key_len == 0 marks an empty slot (0xFFFFu = write-once claim in shared_long).
 * For key_len <= 16, k0/k1 store the raw zero-padded key; for key_len > 16, k0 stores
 * the 64-bit hash and k1 stores key_off in key_arena.
 * For val_len <= 3, val0/val1/val2 store token ids directly; for val_len > 3, val0 stores offset in val_arena. */
typedef struct {
    uint64_t k0;
    uint64_t k1;
    int32_t  val0;
    int32_t  val1;
    int32_t  val2;
    uint16_t key_len;
    uint16_t val_len;
} WordCacheSlot;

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
    uint8_t    sp_space_all_alpha;
    uint8_t    sp_u_left_no_alpha;
    uint64_t   sp_cross[128][2]; /* bit (a, b) = 1 if any merge has p1 ending in a and p2 starting in b (' ' = U+2581) */
    SpCpSlot  *sp_cp_map;
    uint32_t   sp_cp_mask;

    MergeSlot *merges;
    uint32_t   merge_seg_mask;
    uint32_t   merge_seg_shift;
    uint32_t   merge_seg_and;
    AsciiPairMerge *ascii_pair; /* 128x128 L2-resident initial ASCII pair merge cache (128 KiB) */

    /* Direct raw-byte vocab map (built only when ignore_merges == 1). */
    DirectVocabSlot *direct_vocab;
    uint32_t   direct_seg_mask;
    uint32_t   direct_seg_shift;
    uint32_t   direct_seg_and;
    uint8_t   *direct_arena;
    size_t     direct_arena_len;
    /* 1 MiB lock-free write-once L3 shared caches for 2..8B and 9..16B words when ignore_merges == 0. */
    FastWordSlot  *shared_fast;
    WordCacheSlot *shared_long;

    /* Fused per-byte fast scan flags: bit 0 = added-token start, bit 1 = byte >= 0x80. */
    uint8_t    scan_flags[256];
    uint8_t    trig1[256];
    uint8_t    trig2_bits[8192];
    uint8_t    added_starts[8];
    uint8_t    added_ascii_lut[16];
    uint8_t    added_common_b1;
    int32_t    has_single_2b_prefix;
    int32_t    added_has_non_ascii;
    int32_t    num_added_starts;
    int32_t    inline_simple_added;
    int32_t    added_1b_id[256];
    int32_t    added_2b_head[1024];
    int32_t    added_3b_head[1024];
    int32_t    added_8p_head[4096];
    uint32_t   added_8p_lcp_off[4096];
    uint32_t   added_8p_lcp_len[4096];
    AddedEntry *added_entries;
    uint8_t   *added_arena;
    int32_t    num_added;
} BpeModel;

typedef struct {
    FastWordSet   *fast;
    WordCacheSlot *slots;
    uint8_t       *key_arena;
    size_t         key_used;
    int32_t       *val_arena;
    size_t         val_used;
    int            owns_slot_mem;
} BpeWorkerCache;

typedef struct BpeSlabNode {
    struct BpeSlabNode *next;
    int32_t            *data;
} BpeSlabNode;

typedef struct {
    BpeSlabNode *head;
    BpeSlabNode *tail;
    int32_t     *buf;
    int64_t      cap;
    int64_t      used;
    int64_t      chunk_ints;
} BpeWorkerSlab;

typedef struct {
    int32_t *data;
    int64_t  len;
    int64_t  cap;
    int32_t  is_slab;
} IdVec;

typedef struct {
    int32_t *doc_idx;
    int32_t *insert_pos;
    int64_t *byte_start;
    int64_t *byte_end;
    int32_t *chunk_idx;
    int32_t  len;
    int32_t  cap;
    int      track_chunk;
} FbVec;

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

typedef struct {
    int32_t *ids;
    int32_t *offsets;
    int32_t *seq_lengths;
    int32_t *seq_offsets;
    int64_t  num_ids;
    int32_t  num_frags;
    int32_t  num_bins;
} BpePackedResult;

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

typedef struct {
    int32_t  frag_cap;
    int32_t  seq_cap;
    int32_t  tree_cap;
    int32_t *frag_start;
    int32_t *frag_len;
    int32_t *bin_doc_head;
    int32_t *frag_next;
    int32_t *sorted_idx;
    int32_t *count;
    int32_t *sp_head;
    int32_t *sp_tail;
    int32_t *bin_sp_next;
    int32_t *bin_doc_tail;
    int32_t *tree;
} BfdScratch;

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
    int32_t  num_rows;
    int32_t  num_frags;
    int32_t  kept_rows;

    BpeChunkResult *pending_res;
    int32_t        *fb_chunk_idx;
    int32_t         fb_global_start;
    int32_t         ids_from_slab;
    int32_t         ipc_state;
} BatchSlot;

typedef struct {
    const uint8_t *schema_bytes;
    int64_t        schema_len;
    const char   **file_paths;
    int32_t        num_files;
} BpeIpcStreamConfig;

typedef struct {
    int32_t    num_batches;
    int32_t    pack_mode;
    int32_t    eos_id;
    int32_t    cap;
    int32_t    seq_length;
    int32_t    num_threads;
    int64_t    kept_rows;
    int32_t    total_fallbacks;
    int32_t    error_code;

    BatchSlot   *batches;
    int32_t     *fb_chunk_idx;
    int64_t     *fb_byte_start;
    int64_t     *fb_byte_end;
    BpeSlabNode *id_slabs;
    void        *ipc_ctx;
    uint8_t     *fb_text_buf;
    int64_t      fb_text_bytes;
} BpeBatchesResult;

#define BPE_SLAB_INTS ((int64_t)(4u << 20))
#define BPE_IPC_SLAB_INTS ((int64_t)((1u << 20) + (256u << 10)))
#define BPE_PQ_ERR_HAS_EMPTY (-10)
#define BPE_PQ_ERR_PARQUET   (-11)

/* ---------------------- Inline hashing, UTF-8, cache & merge helpers ----- */

static inline int is_ascii_letter(uint8_t c) {
    return (unsigned)((c | 0x20u) - 'a') <= 25u;
}

static inline void skip_ws(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    *pos = i;
}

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

static inline uint64_t bpe_load_u64_zpad(const uint8_t *p, size_t len) {
    if (len == 8u) {
        uint64_t v;
        memcpy(&v, p, 8);
        return v;
    }
    uint64_t v = 0;
    if (len >= 4u) {
        uint32_t lo;
        memcpy(&lo, p, 4);
        v = (uint64_t)lo;
        size_t rem = len - 4u;
        if (rem == 0u) return v;
        uint32_t hi = 0;
        if (rem >= 2u) {
            uint16_t h16;
            memcpy(&h16, p + 4, 2);
            hi = (uint32_t)h16;
            if (rem == 3u) hi |= ((uint32_t)p[6]) << 16;
        } else {
            hi = (uint32_t)p[4];
        }
        return v | ((uint64_t)hi << 32);
    }
    if (len >= 2u) {
        uint16_t lo16;
        memcpy(&lo16, p, 2);
        v = (uint64_t)lo16;
        if (len == 3u) v |= ((uint64_t)p[2]) << 16;
        return v;
    }
    return (len == 1u) ? (uint64_t)p[0] : 0ULL;
}

static inline uint32_t vocab_long_tag(uint64_t h) {
    return 0x80000000u | ((uint32_t)(h >> 16) & 0x7FFFFFFFu);
}

static inline int vocab_seg_lookup_h(
    const VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, uint64_t h, int32_t *out_id
) {
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len >= 1u && len <= 8u, 1)) {
        uint32_t want_meta = (uint32_t)len;
        uint64_t k64 = bpe_load_u64_zpad(key, len);
        for (;;) {
            const VocabSlot *sl = &slots[base + pos];
            if (sl->meta == 0u) return 0;
            if (sl->meta == want_meta && sl->data == k64) {
                *out_id = sl->id;
                return 1;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t tag = vocab_long_tag(h);
    uint32_t len32 = (uint32_t)len;
    for (;;) {
        const VocabSlot *sl = &slots[base + pos];
        if (sl->meta == 0u) return 0;
        if (sl->meta == tag && (uint32_t)sl->data == len32 && memcmp(arena + (sl->data >> 32), key, len) == 0) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

static inline int vocab_seg_lookup(
    const VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    return vocab_seg_lookup_h(slots, seg_mask, seg_shift, seg_and, arena, key, len, hash_bytes(key, len), out_id);
}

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
        if (b0 == 0xE0u && b1 < 0xA0u) return 0;
        if (b0 == 0xEDu && b1 >= 0xA0u) return 0;
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (p + 3 >= end) return 0;
        uint8_t b1 = s[p + 1], b2 = s[p + 2], b3 = s[p + 3];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
        if (b0 == 0xF0u && b1 < 0x90u) return 0;
        if (b0 == 0xF4u && b1 > 0x8Fu) return 0;
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                  ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        return 4;
    }
    return 0;
}

/* Inline so both the full BPE library and the standalone chat-pack library share it. */
static inline int idvec_grow(IdVec *v, int64_t extra) {
    int64_t ncap = v->cap ? v->cap * 2 : 4096;
    while (ncap < v->len + extra) ncap *= 2;
    int32_t *nd;
    if (v->is_slab) {
        nd = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
        if (!nd) return -1;
        if (v->len > 0) memcpy(nd, v->data, (size_t)v->len * sizeof(int32_t));
        v->is_slab = 0;
    } else {
        nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
        if (!nd) return -1;
    }
    v->data = nd;
    v->cap = ncap;
    return 0;
}

static inline int idvec_reserve(IdVec *v, int64_t extra) {
    if (__builtin_expect(v->len + extra <= v->cap, 1)) return 0;
    return idvec_grow(v, extra);
}

static const uint64_t FAST_LEN_MASK[9] = {
    0ULL,
    0x00000000000000FFULL,
    0x000000000000FFFFULL,
    0x0000000000FFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL,
    0x00FFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
};

static inline uint64_t bpe_mask_low_bytes(uint64_t v, size_t wlen) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__BMI2__)
    return __builtin_ia32_bzhi_di(v, (unsigned)(wlen << 3));
#else
    return v & FAST_LEN_MASK[wlen];
#endif
}

static inline uint32_t fast_cache_index(uint64_t w0, size_t wlen) {
    uint64_t mixed = (w0 + (uint64_t)wlen) * 0x9e3779b97f4a7c15ULL;
    return (uint32_t)(mixed >> (64u - FAST_CACHE_SET_BITS));
}

static inline int merge_lookup_h(
    const BpeModel *m, uint64_t k, uint64_t h, uint32_t *out_rank, int32_t *out_merged
) {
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

static inline int merge_lookup(
    const BpeModel *m, int32_t left, int32_t right, uint32_t *out_rank, int32_t *out_merged
) {
    uint64_t k = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    return merge_lookup_h(m, k, hash_u64(k), out_rank, out_merged);
}

void bpe_cache_reset(BpeWorkerCache *c);

static inline size_t bpe_encode_utf8(uint32_t cp, uint8_t *dst) {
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

/* bpe_json.c */
int bpe_bytebuf_reserve(ByteBuf *b, size_t extra);
int bpe_parse_json_string(const uint8_t *s, size_t len, size_t *pos, ByteBuf *out);
int bpe_parse_json_string_view(
    const uint8_t *s, size_t len, size_t *pos, const uint8_t **out_ptr, size_t *out_len, ByteBuf *scratch
);
int bpe_parse_json_int32(const uint8_t *s, size_t len, size_t *pos, int32_t *out);

static inline int bpe_parse_json_string_fast(const uint8_t *s, size_t len, size_t *pos, ByteBuf *out) {
    size_t i = *pos;
    if (__builtin_expect(i < len && s[i] == '"', 1)) {
        size_t start = ++i;
        while (i < len) {
            uint8_t c = s[i];
            if (c == '"') {
                size_t slen = i - start;
                if (slen > 0) {
                    if (bpe_bytebuf_reserve(out, slen) != 0) return -1;
                    memcpy(out->buf + out->len, s + start, slen);
                    out->len += slen;
                }
                *pos = i + 1;
                return 0;
            }
            if (__builtin_expect(c == '\\' || c < 0x20u, 0)) break;
            i++;
        }
    }
    return bpe_parse_json_string(s, len, pos, out);
}

static inline int bpe_parse_json_string_view_fast(
    const uint8_t *s, size_t len, size_t *pos, const uint8_t **out_ptr, size_t *out_len, ByteBuf *scratch
) {
    size_t i = *pos;
    if (__builtin_expect(i < len && s[i] == '"', 1)) {
        size_t start = ++i;
        while (i < len) {
            uint8_t c = s[i];
            if (c == '"') {
                *out_ptr = s + start;
                *out_len = i - start;
                *pos = i + 1;
                return 0;
            }
            if (__builtin_expect(c == '\\' || c < 0x20u, 0)) break;
            i++;
        }
    }
    return bpe_parse_json_string_view(s, len, pos, out_ptr, out_len, scratch);
}

static inline int bpe_parse_json_int32_fast(const uint8_t *s, size_t len, size_t *pos, int32_t *out) {
    size_t i = *pos;
    while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    if (__builtin_expect(i < len && (unsigned)(s[i] - '0') <= 9u, 1)) {
        uint32_t v = (uint32_t)(s[i++] - '0');
        int digits = 1;
        while (i < len && (unsigned)(s[i] - '0') <= 9u && digits < 9) {
            v = v * 10u + (uint32_t)(s[i++] - '0');
            digits++;
        }
        if (__builtin_expect(i >= len || (unsigned)(s[i] - '0') > 9u, 1)) {
            *pos = i;
            *out = (int32_t)v;
            return 0;
        }
    }
    return bpe_parse_json_int32(s, len, pos, out);
}
size_t bpe_count_unescaped_quotes(const uint8_t *s, size_t start, size_t end);
size_t bpe_find_entry_sync(const uint8_t *s, size_t start, size_t end, uint8_t entry_marker, int ins);
int bpe_locate_model_fields(
    const uint8_t *json, size_t json_len,
    size_t *vocab_start, size_t *vocab_end, size_t *merges_start, size_t *merges_end,
    int allow_tail_fast
);

/* bpe_stack_merge.c */
int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n);
int bpe_merge_stack_ascii(const BpeModel *m, const uint8_t *word, int n, int32_t *syms);
size_t bpe_sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms);

static inline int bpe_emit_cache_slot(
    const BpeWorkerCache *cache, const WordCacheSlot *sl, IdVec *out
) {
    uint16_t vn = sl->val_len;
    if (idvec_reserve(out, (int64_t)vn) != 0) return -1;
    if (__builtin_expect(vn == 1u, 1)) {
        out->data[out->len++] = sl->val0;
        return 0;
    }
    if (vn == 2u) {
        out->data[out->len] = sl->val0;
        out->data[out->len + 1] = sl->val1;
        out->len += 2;
        return 0;
    }
    if (vn == 3u) {
        out->data[out->len] = sl->val0;
        out->data[out->len + 1] = sl->val1;
        out->data[out->len + 2] = sl->val2;
        out->len += 3;
        return 0;
    }
    const int32_t *src = cache->val_arena + sl->val0;
    int32_t *dst = out->data + out->len;
    if (vn == 4u) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
    } else {
        memcpy(dst, src, (size_t)vn * sizeof(int32_t));
    }
    out->len += (int64_t)vn;
    return 0;
}

/* bpe_word.c */
int bpe_direct_vocab_lookup(
    const DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
);
int bpe_encode_word_long(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out
);
int bpe_encode_word_slow(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
);

/* bpe_dfa_slow.c */
size_t bpe_next_pretoken_qwen3_llama3(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
);
size_t bpe_next_pretoken_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc);
size_t bpe_next_pretoken_tekken(const uint8_t *s, size_t p, size_t end, int has_nfc);
size_t bpe_next_pretoken_qwen3_llama3_slow(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
);
size_t bpe_next_pretoken_o200k_tekken_slow(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
);

/* bpe_batches.c */
BpeWorkerCache *bpe_cache_create(void);
void bpe_cache_free(BpeWorkerCache *c);
int32_t *bpe_slab_alloc_ids(BpeWorkerSlab *slab, int64_t count, int *out_from_slab);
void fbvec_free(FbVec *f);
int fbvec_push(FbVec *f, int32_t doc, int32_t ins, int64_t b0, int64_t b1, int32_t chunk_id);

/* bpe_encode_sp.c */
int bpe_encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
);

/* bpe_encode_qwen.c */
int bpe_encode_segment_qwen3_llama3(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int max_digits
);

/* bpe_encode.c */
int bpe_encode_segment_o200k(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc
);

/* bpe_encode_tekken.c */
int bpe_encode_segment_tekken(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc
);

/* bpe_scan.c */
int bpe_scan_document(
    const BpeModel *m, const uint8_t *s, size_t len, int has_nfc, int skip_added,
    size_t *first_unhandled, size_t *added_pos, size_t *added_len, int32_t *added_id
);
size_t bpe_find_next_unhandled(const uint8_t *s, size_t start, size_t end, int has_nfc);

/* bpe_doc.c */
int bpe_encode_one_doc_flags(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, int64_t b0, int64_t b1,
    int32_t doc_idx, int32_t chunk_id, int32_t eos_id, int32_t cap, int32_t flags,
    IdVec *ids, FbVec *fb, int32_t *doc_offs, int *has_empty_doc
);
int bpe_encode_span_for_chat(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t dlen,
    int32_t cap, int32_t flags, IdVec *ids, int *out_fallback
);

typedef struct {
    BpeWorkerCache *(*cache_create)(void);
    void (*cache_free)(BpeWorkerCache *c);
    int (*encode_span)(
        const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t dlen,
        int32_t cap, int32_t flags, IdVec *ids, int *out_fallback
    );
} BpeChatEncodeOps;

const BpeChatEncodeOps *bpe_get_chat_encode_ops(void);

/* bpe_batches.c (direct Arrow IPC streaming for packed batches) */
BpeBatchesResult *bpe_encode_batches_to_ipc_mt(
    const BpeModel *m,
    const ArrowChunkDesc *chunks,
    int32_t num_chunks,
    int64_t total_rows,
    int32_t batch_size,
    int32_t eos_id,
    int32_t cap,
    int32_t pack_mode,
    int32_t seq_length,
    int32_t encode_flags,
    int32_t num_threads,
    const BpeIpcStreamConfig *ipc_cfg
);
int32_t bpe_finish_ipc_batches_mt(
    BpeBatchesResult *res,
    const int32_t *fb_ids,
    const int32_t *fb_offsets,
    int64_t *out_file_bytes,
    int64_t *out_file_rows
);

/* bpe_pack.c */
void bpe_chunk_result_free(BpeChunkResult *res);
BpeChunkResult *bpe_encode_chunk_flags(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *data, const void *offsets_ptr, int32_t is_large_offsets,
    int64_t arr_offset, int32_t num_docs, int32_t eos_id, int32_t cap, int32_t flags
);
BpeChunkResult *bpe_encode_chunk(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *data, const void *offsets_ptr, int32_t is_large_offsets,
    int64_t arr_offset, int32_t num_docs, int32_t eos_id, int32_t cap
);
void bpe_copy_result(const BpeChunkResult *res, int32_t *out_ids, int32_t *out_offsets);
int32_t bpe_splice_fallbacks(
    const BpeChunkResult *res, const int32_t *fb_ids, const int32_t *fb_id_offsets,
    int32_t eos_id, int32_t cap, int32_t *out_ids, int32_t *out_offsets, int64_t *out_num_ids
);
int bpe_merge_long_ids(const BpeModel *m, const int32_t *init_ids, size_t n, IdVec *out);
int bpe_nfc_normalize_utf8(
    const uint8_t *src, size_t len, uint8_t *stack_buf, size_t stack_cap,
    uint8_t **out_buf, size_t *out_len
);
void bfd_scratch_free(BfdScratch *sc);
BpePackedResult *bpe_pack_bfd_with_slab(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow, BfdScratch *sc,
    BpeWorkerSlab *slab, int *out_ids_from_slab
);
BpePackedResult *bpe_pack_bfd_with_scratch(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow, BfdScratch *sc
);
BpePackedResult *bpe_pack_bfd(
    const int32_t *in_ids, const int32_t *in_offsets, int64_t arr_offset,
    int32_t num_rows, int32_t seq_length, int32_t split_overflow
);
void bpe_packed_result_free(BpePackedResult *res);

/* bpe_pack_chat.c */
typedef struct {
    const void *list_offsets;
    int32_t list_is_large;
    int64_t list_arr_offset;
    int64_t num_rows;
    const void *role_offsets;
    const uint8_t *role_data;
    const uint8_t *role_validity;
    int32_t role_is_large;
    int64_t role_arr_offset;
    const void *content_offsets;
    const uint8_t *content_data;
    const uint8_t *content_validity;
    int32_t content_is_large;
    int64_t content_arr_offset;
} ChatArrowChunkDesc;

typedef struct {
    int32_t mode;
    int32_t add_generation_prompt;
    const uint8_t *bos;
    size_t bos_len;
    const uint8_t *strip_bos;
    size_t strip_bos_len;
    const uint8_t *default_sys_block;
    size_t default_sys_block_len;
    const uint8_t *prefix_joined;
    size_t prefix_joined_len;
    const uint8_t *rs_line;
    size_t rs_line_len;
    const uint8_t *sys_meta;
    size_t sys_meta_len;
    const uint8_t *system_prompt;
    size_t system_prompt_len;
} ChatRenderTemplateParams;

typedef struct {
    uint8_t *data;
    int64_t *offsets;
    uint8_t *flags;
    int64_t num_rows;
    int64_t total_bytes;
} ChatRenderOutChunk;

typedef struct {
    int32_t num_out_chunks;
    int32_t status;
    ChatRenderOutChunk *chunks;
} ChatRenderResult;

typedef struct {
    int32_t *ids;
    int32_t *offsets;
    uint8_t *flags;
    int64_t num_rows;
    int64_t total_ids;
    int32_t *fb_local_row;
    int64_t *fb_text_offs;
    uint8_t *fb_text_data;
    int32_t fb_count;
    int64_t fb_text_bytes;
} ChatEncodeOutChunk;

typedef struct {
    int32_t num_out_chunks;
    int32_t total_fallbacks;
    int32_t status;
    ChatEncodeOutChunk *chunks;
} ChatEncodeResult;

ChatRenderResult *bpe_render_muse_chat_arrow(
    const ChatArrowChunkDesc *in_chunks,
    int32_t num_in_chunks,
    const ChatRenderTemplateParams *params,
    int32_t num_threads
);
void bpe_chat_render_result_free(ChatRenderResult *res);

ChatEncodeResult *bpe_render_and_encode_muse_chat_arrow(
    const ChatArrowChunkDesc *in_chunks,
    int32_t num_in_chunks,
    const ChatRenderTemplateParams *params,
    const BpeChatEncodeOps *ops,
    const void *bpe_model,
    int32_t max_length,
    int32_t encode_flags,
    int32_t num_threads
);
void bpe_chat_encode_result_free(ChatEncodeResult *res);

int32_t bpe_finalize_chat_ids(
    const int32_t *in_ids, const int32_t *in_offs, int32_t num_rows,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t *out_ids, int32_t *out_offs
);
int32_t bpe_plan_chat_ids_chunks(
    const int32_t * const *chunk_offs, const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t *out_kept_rows, int64_t *out_kept_toks
);
int32_t bpe_fill_chat_ids_chunks_mt(
    const int32_t * const *chunk_ids, const int32_t * const *chunk_offs,
    const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t num_threads, int32_t *out_ids, int32_t *out_offs
);
typedef struct {
    int32_t *ids;
    int32_t *offsets;
    int32_t *seq_lengths;
    int32_t *seq_offsets;
    int64_t  num_ids;
    int32_t  num_frags;
    int32_t  num_bins;
    int32_t  kept_rows;
} BpeChatPackedResult;

BpeChatPackedResult *bpe_pack_bfd_chat_chunks_mt(
    const int32_t * const *chunk_ids, const int32_t * const *chunk_offs,
    const int32_t *chunk_rows, int32_t num_chunks,
    int32_t bos_id, const int32_t *row_closer_id, int32_t max_length,
    int32_t seq_length, int32_t split_overflow, int32_t pack_batch_rows,
    int32_t num_threads
);
void bpe_chat_packed_result_free(BpeChatPackedResult *res);

int bpe_build_chat_labels(
    const int32_t *ids, const int32_t *offs, int32_t num_rows,
    const int32_t *resp, int32_t resp_len, const int32_t *eos, int32_t n_eos,
    int32_t include_marker, int32_t bound_by_next_start, int32_t eos_fallback_to_end,
    int32_t last_assistant_only, int32_t turn_opener,
    int32_t inj_opener, int32_t inj_head, int32_t inj_closer, int32_t segment_closer,
    int32_t ignore_index, int32_t num_threads, int32_t *out_labels, uint8_t *out_miss
);

/* Internal batch / IPC helpers shared between bpe_batches.c and bpe_parquet_stream.c */
void *bpe_alloc_batch_ids(size_t nbytes);
BpeWorkerCache *bpe_cache_create_with_slot_mem(uint8_t *ext_slot_mem);
int bpe_finish_encoded_batch(
    BpeBatchesResult *res, BatchSlot *slot, IdVec *ids_p, int32_t *doc_offs,
    int32_t num_docs, FbVec *fb, int has_empty_doc, BfdScratch *bfd_sc, BpeWorkerSlab *slab
);
void *bpe_ipc_ctx_create_from_bytes(
    const BpeIpcStreamConfig *ipc_cfg, const int64_t *batch_bytes, int32_t num_batches
);
int32_t bpe_ipc_num_files(const void *ipc_ctx);
int32_t bpe_ipc_shard_for_rank(const void *ipc_ctx, int32_t rank_idx);
int32_t bpe_ipc_claim_from_shard(void *ipc_ctx, int32_t shard_id);
int bpe_try_drain_ipc_shard(
    void *ipc_ctx, BpeBatchesResult *res, int32_t just_finished_b, BpeWorkerSlab *own_slab
);

#endif
