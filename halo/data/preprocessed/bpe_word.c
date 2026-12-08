/*
 * Out-of-line BPE / SentencePiece-BPE word encoder (cache-miss merge, secondary 4-way word cache)
 * plus Unicode 15.0.0 General Category tables.
 */
#include "bpe_types.h"
#include "bpe_unicode_table.h"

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

/* ---------------------- Inline L2-resident word-cache helpers ------------ */

static inline int fast_cache_put(
    BpeWorkerCache *cache, uint64_t w0, size_t wlen, int32_t val0, int32_t val1, int n
) {
    if (wlen < 2u || wlen > 8u || (unsigned)(n - 1) > 1u) return 0;
    if (val0 < 0 || (uint32_t)val0 > FAST_META_VAL0_MASK) return 0;
    FastWordSlot *set = &cache->fast[fast_cache_index(w0, wlen)];
    uint32_t want_len = (uint32_t)wlen;
    uint32_t target = (uint32_t)(w0 ^ (w0 >> 17)) & 3u;
    for (uint32_t w = 0u; w < 4u; w++) {
        uint32_t l = set[w].meta >> FAST_META_LEN_SHIFT;
        if (l == 0u || (l == want_len && set[w].k0 == w0)) {
            target = w;
            break;
        }
    }
    FastWordSlot *fsl = &set[target];
    fsl->k0 = w0;
    fsl->meta = (want_len << FAST_META_LEN_SHIFT) | (n == 2 ? FAST_META_PAIR_BIT : 0u) | (uint32_t)val0;
    fsl->val1 = (n == 2) ? val1 : 0;
    return 1;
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

static inline int is_inline_hot_slot(const WordCacheSlot *sl) {
    return sl->key_len > 8u && sl->key_len <= 16u && (unsigned)(sl->val_len - 1u) <= 2u;
}

static inline void word_cache_put_short(
    BpeWorkerCache *cache, uint64_t w0, uint64_t w1, uint32_t h32, uint32_t slot_idx,
    size_t wlen, const int32_t *syms, int n
) {
    if (n > 3 && cache->val_used + (size_t)n > WORD_CACHE_VAL_CAP) {
        bpe_cache_reset(cache);
    }
    /* Keep hot 9..16B (1..3-token) entries in ways 0..1 (same 64B cache line checked inline) and demote
     * non-inline entries to ways 2..3. */
    int is_hot = (wlen > 8u && (unsigned)(n - 1) <= 2u);
    uint32_t target;
    if (is_hot) {
        if (cache->slots[slot_idx].key_len == 0u) {
            target = slot_idx;
        } else if (cache->slots[slot_idx + 1u].key_len == 0u) {
            target = slot_idx + 1u;
        } else {
            uint32_t victim = slot_idx + ((h32 >> 1) & 1u);
            if (!is_inline_hot_slot(&cache->slots[slot_idx])) victim = slot_idx;
            else if (!is_inline_hot_slot(&cache->slots[slot_idx + 1u])) victim = slot_idx + 1u;
            uint32_t demote = slot_idx + 2u + ((h32 >> 2) & 1u);
            if (cache->slots[slot_idx + 2u].key_len == 0u) demote = slot_idx + 2u;
            else if (cache->slots[slot_idx + 3u].key_len == 0u) demote = slot_idx + 3u;
            cache->slots[demote] = cache->slots[victim];
            target = victim;
        }
    } else {
        target = slot_idx + 2u + ((h32 >> 1) & 1u);
        if (cache->slots[slot_idx + 2u].key_len == 0u) target = slot_idx + 2u;
        else if (cache->slots[slot_idx + 3u].key_len == 0u) target = slot_idx + 3u;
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
        uint32_t start_probe = (wlen > 8u) ? 0u : 2u;
        for (uint32_t probe = start_probe; probe < 4u; probe++) {
            WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->key_len == 0u) continue;
            if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                if (wlen <= 8u && (unsigned)(sl->val_len - 1u) <= 1u) {
                    fast_cache_put(cache, w0, wlen, sl->val0, sl->val1, (int)sl->val_len);
                } else if (wlen > 8u && probe >= 2u && (unsigned)(sl->val_len - 1u) <= 2u) {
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
    } else if (m->direct_vocab != NULL && (m->ignore_merges || is_sp || (wlen >= 3u && is_ascii))) {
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
        int stored_fast = 0;
        if (wlen <= 8u && (unsigned)(n - 1) <= 1u) {
            stored_fast = fast_cache_put(cache, w0, wlen, syms[0], n == 2 ? syms[1] : 0, n);
        }
        /* Keep ways 2..3 of cache->slots exclusive to 9..16B overflow, 3+-token short words, and 17..64B long words. */
        if (!stored_fast) {
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
    }
    return 0;
}
