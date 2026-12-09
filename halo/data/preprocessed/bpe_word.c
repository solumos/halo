/*
 * Out-of-line BPE / SentencePiece-BPE word encoder (cache-miss merge, secondary 4-way word cache).
 */
#include "bpe_types.h"

/* ---------------------- Inline L2-resident word-cache helpers ------------ */

static inline int is_slot_way01_hot(const WordCacheSlot *sl) {
    return sl->key_len > 8u && sl->key_len <= 16u && (unsigned)(sl->val_len - 1u) <= 2u;
}

static inline void load_short_key16(
    const uint8_t *p, size_t len, size_t avail, uint64_t *o0, uint64_t *o1
) {
    if (__builtin_expect(avail >= 16u, 1)) {
        uint64_t a, b;
        memcpy(&a, p, 8);
        memcpy(&b, p + 8, 8);
        if (len <= 8u) {
            *o0 = a & FAST_LEN_MASK[len];
            *o1 = 0ULL;
        } else {
            *o0 = a;
            *o1 = b & FAST_LEN_MASK[len - 8u];
        }
        return;
    }
    uint8_t buf[16] = {0};
    for (size_t i = 0; i < len; i++) buf[i] = p[i];
    memcpy(o0, buf, 8);
    memcpy(o1, buf + 8, 8);
}

static inline void word_cache_put_short(
    BpeWorkerCache *cache, uint64_t w0, uint64_t w1, uint32_t h32, uint32_t slot_idx,
    size_t wlen, const int32_t *syms, int n
) {
    if (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
        bpe_cache_reset(cache);
    }
    int is_hot = (wlen > 8u && (unsigned)(n - 1) <= 2u);
    /* Preserve prefix-packed invariant for short-word slots (no empty holes before filled short-word slots). */
    uint32_t first_empty = 4u;
    for (uint32_t probe = 0u; probe < 4u; probe++) {
        WordCacheSlot *cand = &cache->slots[slot_idx + probe];
        if (cand->key_len == 0u) {
            first_empty = probe;
            break;
        }
        if (cand->k0 == w0 && cand->k1 == w1 && cand->key_len == (uint16_t)wlen) {
            return;
        }
    }
    uint32_t target;
    if (is_hot) {
        if (first_empty < 2u) {
            /* Directly fills empty way 0 or way 1 on prefetched cache line 0. */
            target = slot_idx + first_empty;
        } else {
            uint32_t pick = 0u;
            if (!is_slot_way01_hot(&cache->slots[slot_idx])) {
                pick = 0u;
            } else if (!is_slot_way01_hot(&cache->slots[slot_idx + 1u])) {
                pick = 1u;
            } else {
                pick = h32 & 1u;
            }
            uint32_t demote = (first_empty < 4u)
                ? (slot_idx + first_empty)
                : (slot_idx + 2u + ((h32 >> 1) & 1u));
            cache->slots[demote] = cache->slots[slot_idx + pick];
            target = slot_idx + pick;
        }
    } else if (first_empty < 4u) {
        target = slot_idx + first_empty;
    } else {
        /* Cold / victim entries only evict ways 2..3, protecting 9..16B hot entries in ways 0..1. */
        target = slot_idx + 2u + ((h32 >> 1) & 1u);
    }
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = w0;
    sl->k1 = w1;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
        sl->val2 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = 0;
    } else if (n == 3) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = syms[2];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        sl->val2 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

static inline int fast_cache_put_with_victim(
    BpeWorkerCache *cache, uint64_t w0, size_t wlen, int32_t val0, int32_t val1, int n
) {
    if (wlen < 2u || wlen > 8u || (unsigned)(n - 1) > 1u) return 0;
    if (val0 < 0 || (uint32_t)val0 > FAST_META_VAL0_MASK) return 0;
    FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
    FastWordSlot prev = *fsl;
    uint32_t new_meta = ((uint32_t)wlen << FAST_META_LEN_SHIFT) | (n == 2 ? FAST_META_PAIR_BIT : 0u) | (uint32_t)val0;
    fsl->k0 = w0;
    fsl->meta = new_meta;
    fsl->val1 = (n == 2) ? val1 : 0;
    if (prev.meta != 0u) {
        size_t plen = (size_t)(prev.meta >> FAST_META_LEN_SHIFT);
        if (prev.k0 != w0 || plen != wlen) {
            int pn = (prev.meta & FAST_META_PAIR_BIT) ? 2 : 1;
            int32_t psyms[2] = {(int32_t)(prev.meta & FAST_META_VAL0_MASK), prev.val1};
            uint64_t ph = hash_u64(prev.k0 ^ ((uint64_t)plen << 56));
            uint32_t ph32 = (uint32_t)(ph >> 32) | 1u;
            uint32_t pslot = (uint32_t)ph & WORD_CACHE_SET_MASK;
            word_cache_put_short(cache, prev.k0, 0ULL, ph32, pslot, plen, psyms, pn);
        }
    }
    return 1;
}

/* ---------------------- Cold direct-vocab lookup & long-word encoder ----- */

#ifdef __GNUC__
__attribute__((noinline))
#endif
int bpe_direct_vocab_lookup(
    const DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, const uint8_t *key, size_t len, int32_t *out_id
) {
    if (len == 0u || len > 255u) return 0;
    uint64_t h = hash_bytes(key, len);
    uint32_t base = ((uint32_t)(h >> 60) & seg_and) << seg_shift;
    uint32_t pos = (uint32_t)h & seg_mask;
    if (__builtin_expect(len <= 8u, 1)) {
        uint32_t want_len = (uint32_t)len;
        uint64_t k64 = bpe_load_u64_zpad(key, len);
        for (;;) {
            const DirectVocabSlot *sl = &slots[base + pos];
            if (sl->off_len == 0u) return 0;
            if (sl->off_len == want_len && sl->data == k64) {
                *out_id = sl->id;
                return 1;
            }
            pos = (pos + 1u) & seg_mask;
        }
    }
    uint32_t want_len = (uint32_t)len;
    for (;;) {
        const DirectVocabSlot *sl = &slots[base + pos];
        if (sl->off_len == 0u) return 0;
        if (sl->data == h && (sl->off_len & 0xFFu) == want_len &&
            memcmp(arena + (sl->off_len >> 8), key, len) == 0) {
            *out_id = sl->id;
            return 1;
        }
        pos = (pos + 1u) & seg_mask;
    }
}

static void word_cache_put_long(
    BpeWorkerCache *cache, uint64_t h, uint32_t h32, uint32_t slot_idx,
    const uint8_t *word, size_t wlen, const int32_t *syms, int n
) {
    if (cache->key_used + wlen > WORD_CACHE_KEY_CAP ||
        (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP)) {
        bpe_cache_reset(cache);
    }
    /* Protect ways 0..1 (inline 9..16B cache line) and place 17..64B entries in ways 2..3. */
    uint32_t target = slot_idx + 2u + ((h32 >> 1) & 1u);
    if (cache->slots[slot_idx + 2u].key_len == 0u) target = slot_idx + 2u;
    else if (cache->slots[slot_idx + 3u].key_len == 0u) target = slot_idx + 3u;
    WordCacheSlot *sl = &cache->slots[target];
    sl->k0 = h;
    sl->k1 = (uint64_t)cache->key_used;
    sl->key_len = (uint16_t)wlen;
    sl->val_len = (uint16_t)n;
    memcpy(cache->key_arena + cache->key_used, word, wlen);
    cache->key_used += wlen;
    if (n == 1) {
        sl->val0 = syms[0];
        sl->val1 = 0;
        sl->val2 = 0;
    } else if (n == 2) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = 0;
    } else if (n == 3) {
        sl->val0 = syms[0];
        sl->val1 = syms[1];
        sl->val2 = syms[2];
    } else {
        sl->val0 = (int32_t)cache->val_used;
        sl->val1 = 0;
        sl->val2 = 0;
        memcpy(cache->val_arena + cache->val_used, syms, (size_t)n * sizeof(int32_t));
        cache->val_used += (size_t)n;
    }
}

int bpe_encode_word_long(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, IdVec *out
) {
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#elif defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY == 5
    const int is_sp = 1;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    if (wlen > WORD_CACHE_MAX_WORD) {
        if (!is_sp && m->ignore_merges && m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (bpe_direct_vocab_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                if (idvec_reserve(out, 1) != 0) return -1;
                out->data[out->len++] = direct_id;
                return 0;
            }
        }
        if (wlen > (size_t)INT32_MAX) return -1;
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t init_n;
        if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            init_n = bpe_sp_map_initial_symbols(m, word, wlen, init_ids);
#else
            free(init_ids);
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) init_ids[i] = m->byte_to_id[word[i]];
            init_n = wlen;
        }
        int rc = bpe_merge_long_ids(m, init_ids, init_n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (cache != NULL) {
        /* Long words (>16B) are stored strictly in ways 2..3 so ways 0..1 stay dedicated to inline 9..16B words. */
        for (uint32_t probe = 2u; probe < 4u; probe++) {
            const WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) continue;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return bpe_emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    uint8_t hi = 0;
    for (size_t i = 0; i < wlen; i++) hi |= word[i];
    int is_ascii = ((hi & 0x80u) == 0u);
    if (m->direct_vocab != NULL && (m->ignore_merges || is_ascii)) {
        int32_t direct_id = -1;
        if (bpe_direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        if (is_ascii && m->ascii_pair != NULL) {
            n = bpe_merge_stack_ascii(m, word, (int)wlen, syms);
        } else if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
#else
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
    }

    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}

/* ---------------------- Out-of-line ByteLevel & SP-BPE word encoder ------ */

int bpe_encode_word_slow(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#elif defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY == 5
    const int is_sp = 1;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    if (wlen == 1u) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = is_sp
            ? (word[0] < 0x80u ? m->sp_ascii_to_id[word[0]] : m->sp_byte_to_id[word[0]])
            : m->byte_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen > 16u, 0)) {
        return bpe_encode_word_long(m, cache, word, wlen, out);
    }
    uint64_t w0, w1;
    load_short_key16(word, wlen, avail, &w0, &w1);
    uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (__builtin_expect(cache != NULL, 1)) {
        for (uint32_t probe = 0u; probe < 4u; probe++) {
            WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) break;
            if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                if (wlen <= 8u && (unsigned)(sl->val_len - 1u) <= 1u) {
                    int32_t v0 = sl->val0;
                    int32_t v1 = sl->val1;
                    int vn = (int)sl->val_len;
                    int rc = bpe_emit_cache_slot(cache, sl, out);
                    fast_cache_put_with_victim(cache, w0, wlen, v0, v1, vn);
                    return rc;
                }
                if (wlen > 8u && probe >= 2u && (unsigned)(sl->val_len - 1u) <= 2u) {
                    WordCacheSlot tmp = cache->slots[slot_idx];
                    cache->slots[slot_idx] = *sl;
                    *sl = tmp;
                    sl = &cache->slots[slot_idx];
                }
                return bpe_emit_cache_slot(cache, sl, out);
            }
        }
    }
    int32_t syms[16];
    int n = 0;
    int is_ascii = (((w0 | w1) & 0x8080808080808080ULL) == 0ULL);
    if (wlen == 2u && is_ascii && m->ascii_pair != NULL && !m->ignore_merges) {
        AsciiPairMerge ap = m->ascii_pair[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        if (ap.rank != UINT32_MAX) {
            syms[0] = ap.merged;
            n = 1;
        } else {
            syms[0] = is_sp ? m->sp_ascii_to_id[word[0]] : m->byte_to_id[word[0]];
            syms[1] = is_sp ? m->sp_ascii_to_id[word[1]] : m->byte_to_id[word[1]];
            n = 2;
        }
    } else if (m->direct_vocab != NULL && (m->ignore_merges || (wlen >= 4u && is_ascii))) {
        int32_t direct_id = -1;
        if (bpe_direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        if (is_ascii && m->ascii_pair != NULL) {
            n = bpe_merge_stack_ascii(m, word, (int)wlen, syms);
        } else if (is_sp) {
#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
#else
            return -1;
#endif
        } else {
            for (size_t i = 0; i < wlen; i++) syms[i] = m->byte_to_id[word[i]];
            n = bpe_merge_stack_ids(m, syms, (int)wlen);
        }
    }
    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) {
        if (!fast_cache_put_with_victim(cache, w0, wlen, syms[0], n == 2 ? syms[1] : 0, n)) {
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
    }
    return 0;
}

typedef struct {
    uint64_t w0;
    uint64_t w1;
    uint32_t idx;
    uint8_t  kind; /* 0=other/slow, 1=1-byte, 2=fast(2..8B), 3=word(9..16B) */
    uint8_t  wlen;
} PreHashSlot;

static inline __attribute__((always_inline)) void bpe_prehash_prefetch_slot(
    const BpeWorkerCache *cache, const uint8_t *p, size_t wlen, size_t avail, PreHashSlot *slot
) {
    slot->wlen = (uint8_t)wlen;
    if (wlen == 1u) {
        slot->kind = 1u;
    } else if (__builtin_expect(wlen <= 8u && avail >= 8u, 1)) {
        uint64_t a;
        memcpy(&a, p, 8);
        uint64_t w0 = bpe_mask_low_bytes(a, wlen);
        uint32_t idx = fast_cache_index(w0, wlen);
        __builtin_prefetch(&cache->fast[idx], 0, 3);
        slot->w0 = w0;
        slot->idx = idx;
        slot->kind = 2u;
    } else if (__builtin_expect(wlen <= 16u && avail >= 16u, 1)) {
        uint64_t w0, w1;
        memcpy(&w0, p, 8);
        memcpy(&w1, p + 8, 8);
        w1 = bpe_mask_low_bytes(w1, wlen - 8u);
        uint32_t idx = (uint32_t)hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56))
                       & WORD_CACHE_SET_MASK;
        __builtin_prefetch(&cache->slots[idx], 0, 3);
        slot->w0 = w0;
        slot->w1 = w1;
        slot->idx = idx;
        slot->kind = 3u;
    } else {
        slot->kind = 0u;
    }
}

int bpe_emit_pretoken_block64(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t blk, size_t end,
    const uint8_t *offs, unsigned n_tok, IdVec *out, int32_t **wp_ptr, int is_sp
) {
    PreHashSlot ring[4];
    unsigned pf_init = n_tok < 4u ? n_tok : 4u;
    for (unsigned i = 0; i < pf_init; i++) {
        size_t p_pf = blk + (size_t)offs[i];
        bpe_prehash_prefetch_slot(cache, s + p_pf, (size_t)(offs[i + 1u] - offs[i]), end - p_pf, &ring[i]);
    }
    int32_t *wp = *wp_ptr;
    for (unsigned i = 0; i < n_tok; i++) {
        PreHashSlot cur = ring[i & 3u];
        if (i + 4u < n_tok) {
            size_t p_pf = blk + (size_t)offs[i + 4u];
            bpe_prehash_prefetch_slot(
                cache, s + p_pf, (size_t)(offs[i + 5u] - offs[i + 4u]), end - p_pf, &ring[i & 3u]
            );
        }
        size_t p = blk + (size_t)offs[i];
        if (__builtin_expect(cur.kind == 2u, 1)) {
            const FastWordSlot *fsl = &cache->fast[cur.idx];
            uint32_t meta = fsl->meta;
            if (__builtin_expect(fsl->k0 == cur.w0 && (meta >> FAST_META_LEN_SHIFT) == (uint32_t)cur.wlen, 1)) {
                wp[0] = (int32_t)(meta & FAST_META_VAL0_MASK);
                wp[1] = fsl->val1;
                wp += 1u + ((meta >> FAST_META_PAIR_SHIFT) & 1u);
                continue;
            }
        } else if (cur.kind == 1u) {
            uint8_t c = s[p];
            *wp++ = is_sp ? ((c < 0x80u) ? m->sp_ascii_to_id[c] : m->sp_byte_to_id[c]) : m->byte_to_id[c];
            continue;
        } else if (cur.kind == 3u) {
            const WordCacheSlot *sl = &cache->slots[cur.idx];
            if (__builtin_expect(
                    sl[0].k0 == cur.w0 && sl[0].k1 == cur.w1 && sl[0].key_len == (uint16_t)cur.wlen &&
                    (unsigned)(sl[0].val_len - 1u) <= 2u, 1
                )) {
                wp[0] = sl[0].val0;
                wp[1] = sl[0].val1;
                wp[2] = sl[0].val2;
                wp += sl[0].val_len;
                continue;
            }
            if (sl[1].k0 == cur.w0 && sl[1].k1 == cur.w1 && sl[1].key_len == (uint16_t)cur.wlen &&
                (unsigned)(sl[1].val_len - 1u) <= 2u) {
                wp[0] = sl[1].val0;
                wp[1] = sl[1].val1;
                wp[2] = sl[1].val2;
                wp += sl[1].val_len;
                continue;
            }
        }
        out->len = (int64_t)(wp - out->data);
        if (bpe_encode_word_slow(m, cache, s + p, (size_t)cur.wlen, end - p, out) != 0) return -1;
        wp = out->data + out->len;
    }
    *wp_ptr = wp;
    return 0;
}
