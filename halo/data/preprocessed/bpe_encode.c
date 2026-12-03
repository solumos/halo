/*
 * Hot C99 ByteLevel-BPE & SentencePiece-BPE encoder: full Unicode 15.0 pre-tokenizer DFAs,
 * SSE2 added-token/UTF-8 scanner, per-worker word cache, fallback splicer, and pthread batch runner.
 */
#include "bpe_types.h"
#include "bpe_unicode_table.h"
#ifdef __SSE2__
#include <emmintrin.h>
#endif

/* ---------------------- Character classes & UTF-8 DFA -------------------- */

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
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline int is_safe_boundary(const uint8_t *s, size_t b, size_t end) {
    if (b == 0 || b + 1 >= end) return 0;
    uint8_t prev = s[b - 1], curr = s[b], next = s[b + 1];
    return curr == ' ' && prev < 0x80u && next < 0x80u &&
           (ASCII_CLASS[prev] & CC_ALNUM) != 0 && (ASCII_CLASS[next] & CC_LETTER) != 0;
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

/* ---------------------- Per-worker word cache ---------------------------- */

BpeWorkerCache *bpe_cache_create(void) {
    BpeWorkerCache *c = (BpeWorkerCache *)calloc(1, sizeof(BpeWorkerCache));
    if (!c) return NULL;
    c->slots = (WordCacheSlot *)calloc(WORD_CACHE_SLOTS, sizeof(WordCacheSlot));
    c->key_arena = (uint8_t *)malloc(WORD_CACHE_KEY_CAP);
    c->val_arena = (int32_t *)malloc(WORD_CACHE_VAL_CAP * sizeof(int32_t));
    if (!c->slots || !c->key_arena || !c->val_arena) {
        free(c->slots); free(c->key_arena); free(c->val_arena); free(c);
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

static inline void word_cache_put(
    BpeWorkerCache *cache, uint64_t h, uint32_t slot_idx,
    const uint8_t *word, size_t wlen, const int32_t *syms, int n
) {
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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif

static int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n) {
    if (n <= 1) return n;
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
    return n;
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
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
        int rc = bpe_merge_long_ids(m, init_ids, wlen, out);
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
        for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
        n = bpe_merge_stack_ids(m, syms, (int)wlen);
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put(cache, h, slot_idx, word, wlen, syms, n);
    return 0;
}

static size_t sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms) {
    size_t n = 0, i = 0;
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
                if (sp_cp_lookup(m, cp, &cid)) syms[n++] = cid;
                else for (size_t k = 0; k < clen; k++) syms[n++] = m->sp_byte_to_id[word[i + k]];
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
    int n = bpe_merge_stack_ids(m, syms, (int)sp_map_initial_symbols(m, word, wlen, syms));
    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put(cache, h, slot_idx, word, wlen, syms, n);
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
            if (!m->sp_u_left_ok[s[pos - 1]]) { q = pos; break; }
            scan = pos + 1;
        }
        if (encode_word_sp(m, cache, s + p, q - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}

/* ---------------------- UTF-8 Pre-Tokenizer DFAs ------------------------- */

static size_t next_pretoken_qwen3_llama3(const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc) {
    if (s[p] == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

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
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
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
    return (count > 1) ? prev_q : q;
}

static size_t next_pretoken_o200k_tekken(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
) {
    const uint8_t ula = CC_LETTER | CC_MARK;
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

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
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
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
    return (count > 1) ? prev_q : q;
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
    int use_sse = (m->num_added_starts <= 4);
    __m128i va0 = _mm_set1_epi8((char)(m->num_added_starts >= 1 ? m->added_starts[0] : 0));
    __m128i va1 = _mm_set1_epi8((char)(m->num_added_starts >= 2 ? m->added_starts[1] : 0));
    __m128i va2 = _mm_set1_epi8((char)(m->num_added_starts >= 3 ? m->added_starts[2] : 0));
    __m128i va3 = _mm_set1_epi8((char)(m->num_added_starts >= 4 ? m->added_starts[3] : 0));
#endif
    while (i < len) {
#ifdef __SSE2__
        if (use_sse) {
            while (i + 16 <= len) {
                __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
                __m128i hit = is_sp ? _mm_setzero_si128() : v;
                if (m->num_added_starts >= 1) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va0));
                if (m->num_added_starts >= 2) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va1));
                if (m->num_added_starts >= 3) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va2));
                if (m->num_added_starts >= 4) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, va3));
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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/* ---------------------- Fallback vector & shared doc encoder ------------- */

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

static int fbvec_push(FbVec *f, int32_t doc, int32_t ins, int64_t b0, int64_t b1, int32_t chunk_id) {
    if (f->len == f->cap) {
        int32_t ncap = f->cap ? f->cap * 2 : 128;
        int32_t *nd = (int32_t *)realloc(f->doc_idx, (size_t)ncap * sizeof(int32_t));
        int32_t *ni = (int32_t *)realloc(f->insert_pos, (size_t)ncap * sizeof(int32_t));
        int64_t *ns = (int64_t *)realloc(f->byte_start, (size_t)ncap * sizeof(int64_t));
        int64_t *ne = (int64_t *)realloc(f->byte_end, (size_t)ncap * sizeof(int64_t));
        int32_t *nc = f->track_chunk ? (int32_t *)realloc(f->chunk_idx, (size_t)ncap * sizeof(int32_t)) : NULL;
        if (!nd || !ni || !ns || !ne || (f->track_chunk && !nc)) {
            if (nd) f->doc_idx = nd;
            if (ni) f->insert_pos = ni;
            if (ns) f->byte_start = ns;
            if (ne) f->byte_end = ne;
            if (nc) f->chunk_idx = nc;
            return -1;
        }
        f->doc_idx = nd;
        f->insert_pos = ni;
        f->byte_start = ns;
        f->byte_end = ne;
        if (f->track_chunk) f->chunk_idx = nc;
        f->cap = ncap;
    }
    int32_t idx = f->len++;
    f->doc_idx[idx] = doc;
    f->insert_pos[idx] = ins;
    f->byte_start[idx] = b0;
    f->byte_end[idx] = b1;
    if (f->track_chunk) f->chunk_idx[idx] = chunk_id;
    return 0;
}

static void fbvec_free(FbVec *f) {
    free(f->doc_idx);
    free(f->insert_pos);
    free(f->byte_start);
    free(f->byte_end);
    free(f->chunk_idx);
}

/* Encode one document s[0..dlen) (at byte offset b0 in chunk_id) into ids/fb. Returns 0 on success, -1 on error. */
static int encode_one_doc(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, int64_t b0, int64_t b1,
    int32_t doc_idx, int32_t chunk_id, int32_t eos_id, int32_t cap,
    IdVec *ids, FbVec *fb, int32_t *doc_offs, int *has_empty_doc
) {
    size_t dlen = (size_t)(b1 - b0);
    int64_t doc_id_start = ids->len;

    if (dlen == 0) {
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        } else {
            *has_empty_doc = 1;
        }
        if (ids->len > INT32_MAX - 16) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    size_t first_uh = dlen;
    if (scan_document(m, s, dlen, &first_uh)) {
        if (fbvec_push(fb, doc_idx, 0, b0, b1, chunk_id) != 0) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    if (first_uh == dlen) {
        int64_t stop_at = (cap >= 0) ? (doc_id_start + (int64_t)cap) : -1;
        if (encode_segment(m, cache, s, 0, dlen, ids, stop_at) != 0) return -1;
        if (cap >= 0 && ids->len > doc_id_start + (int64_t)cap) {
            ids->len = doc_id_start + (int64_t)cap;
        }
        if (eos_id >= 0) {
            if (idvec_reserve(ids, 1) != 0) return -1;
            ids->data[ids->len++] = eos_id;
        }
        if (ids->len == doc_id_start) *has_empty_doc = 1;
        if (ids->len > INT32_MAX - 16) return -1;
        doc_offs[doc_idx + 1] = (int32_t)ids->len;
        return 0;
    }

    size_t seg_start = 0, k = first_uh;
    while (seg_start < dlen) {
        if (k >= dlen) {
            if (encode_segment(m, cache, s, seg_start, dlen, ids, -1) != 0) return -1;
            break;
        }
        size_t b_lo = seg_start;
        for (size_t bp = k; bp > seg_start; bp--) {
            if (is_safe_boundary(s, bp, dlen)) { b_lo = bp; break; }
        }
        if (b_lo > seg_start) {
            if (encode_segment(m, cache, s, seg_start, b_lo, ids, -1) != 0) return -1;
        }
        size_t b_hi = dlen;
        size_t scan = k + 1;
        while (scan < dlen) {
            if (s[scan] >= 0x80u) { scan++; continue; }
            if (is_safe_boundary(s, scan, dlen)) { b_hi = scan; break; }
            scan++;
        }
        int32_t ins_pos = (int32_t)(ids->len - doc_id_start);
        if (fbvec_push(fb, doc_idx, ins_pos, b0 + (int64_t)b_lo, b0 + (int64_t)b_hi, chunk_id) != 0) return -1;
        seg_start = b_hi;
        if (seg_start < dlen) k = find_next_unhandled(s, seg_start, dlen, m->has_nfc);
    }
    if (ids->len > INT32_MAX - 16) return -1;
    doc_offs[doc_idx + 1] = (int32_t)ids->len;
    return 0;
}

/* ---------------------- Single-chunk encode & splice --------------------- */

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
        const uint8_t *s = (b1 > b0) ? (data + b0) : NULL;
        if (encode_one_doc(m, cache, s, b0, b1, d, 0, eos_id, cap, &ids, &fb, res->doc_offsets, &has_empty_doc) != 0) {
            goto fail;
        }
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
            if (s1 > s0) res->doc_offsets[++out_d] = s1;
        }
        res->out_docs = out_d;
    }
    return res;

fail:
    free(ids.data);
    fbvec_free(&fb);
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

/* ---------------------- One-shot pthread batch runner -------------------- */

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
        fb.track_chunk = 1;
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
            const uint8_t *s = (b1 > b0) ? (cd->data + b0) : NULL;
            if (encode_one_doc(m, cache, s, b0, b1, d, ac, res->eos_id, res->cap, ids_p, &fb, doc_offs, &has_empty_doc) != 0) {
                failed = 1;
                break;
            }
        }

        if (failed) {
            fbvec_free(&fb);
            if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
            __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
            break;
        }

        BatchSlot *slot = &res->batches[b];
        if (fb.len == 0) {
            fbvec_free(&fb);
            int32_t out_docs = num_docs;
            if (has_empty_doc) {
                int32_t out_d = 0;
                for (int32_t d = 0; d < num_docs; d++) {
                    int32_t s0 = doc_offs[d], s1 = doc_offs[d + 1];
                    if (s1 > s0) doc_offs[++out_d] = s1;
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
                fbvec_free(&fb);
                if (res->pack_mode == 0) { free(local_ids.data); free(doc_offs); }
                __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE);
                break;
            }
            if (res->pack_mode != 0) {
                cr->ids = ids_p->len ? (int32_t *)malloc((size_t)ids_p->len * sizeof(int32_t)) : NULL;
                cr->doc_offsets = (int32_t *)malloc((size_t)(num_docs + 1) * sizeof(int32_t));
                if ((ids_p->len && !cr->ids) || !cr->doc_offsets) {
                    free(cr->ids); free(cr->doc_offsets); free(cr);
                    fbvec_free(&fb);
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
            slot->fb_chunk_idx = fb.chunk_idx;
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
            cr, ctx->fb_ids + base_id_off, local_fb_offs,
            res->eos_id, res->cap, spliced_ids, spliced_offs, &out_nids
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
            if (rc != 0) { __atomic_store_n(&ctx->err, -1, __ATOMIC_RELEASE); break; }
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
