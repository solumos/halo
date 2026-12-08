/*
 * Out-of-line BPE / SentencePiece-BPE word encoder (stack-allocated short-word merger,
 * cache-miss merge, initial symbol mapping, and secondary 4-way word cache).
 */
#include "bpe_types.h"

/* ---------------------- Stack-allocated BPE pair merger ------------------ */

static inline int bpe_merge_stack_loop(
    const BpeModel *m, int32_t *syms, uint32_t *pair_rank, int32_t *pair_merged, int n
) {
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
        int has_left = (best_pos > 0);
        int has_right = (best_pos < n - 1);
        if (has_left && has_right) {
            uint64_t kl = ((uint64_t)(uint32_t)syms[best_pos - 1] << 32) | (uint32_t)syms[best_pos];
            uint64_t kr = ((uint64_t)(uint32_t)syms[best_pos] << 32) | (uint32_t)syms[best_pos + 1];
            uint64_t hl = hash_u64(kl);
            uint64_t hr = hash_u64(kr);
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(
                &m->merges[(((uint32_t)(hl >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)hl & m->merge_seg_mask)],
                0, 0
            );
            __builtin_prefetch(
                &m->merges[(((uint32_t)(hr >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)hr & m->merge_seg_mask)],
                0, 0
            );
#endif
            uint32_t r;
            int32_t nid;
            if (merge_lookup_h(m, kl, hl, &r, &nid)) {
                pair_rank[best_pos - 1] = r;
                pair_merged[best_pos - 1] = nid;
            } else {
                pair_rank[best_pos - 1] = UINT32_MAX;
            }
            if (merge_lookup_h(m, kr, hr, &r, &nid)) {
                pair_rank[best_pos] = r;
                pair_merged[best_pos] = nid;
            } else {
                pair_rank[best_pos] = UINT32_MAX;
            }
        } else if (has_left) {
            uint32_t r;
            int32_t nid;
            if (merge_lookup(m, syms[best_pos - 1], syms[best_pos], &r, &nid)) {
                pair_rank[best_pos - 1] = r;
                pair_merged[best_pos - 1] = nid;
            } else {
                pair_rank[best_pos - 1] = UINT32_MAX;
            }
        } else if (has_right) {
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

int bpe_merge_stack_ids(const BpeModel *m, int32_t *syms, int n) {
    if (n <= 1) return n;
    uint32_t pair_rank[STACK_BPE_LIMIT];
    int32_t pair_merged[STACK_BPE_LIMIT];
    uint64_t ks[STACK_BPE_LIMIT];
    uint64_t hs[STACK_BPE_LIMIT];
    int np = n - 1;
    for (int i = 0; i < np; i++) {
        uint64_t k = ((uint64_t)(uint32_t)syms[i] << 32) | (uint32_t)syms[i + 1];
        uint64_t h = hash_u64(k);
        ks[i] = k;
        hs[i] = h;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(
            &m->merges[(((uint32_t)(h >> 60) & m->merge_seg_and) << m->merge_seg_shift) + ((uint32_t)h & m->merge_seg_mask)],
            0, 0
        );
#endif
    }
    for (int i = 0; i < np; i++) {
        uint32_t r;
        int32_t nid;
        if (merge_lookup_h(m, ks[i], hs[i], &r, &nid)) {
            pair_rank[i] = r;
            pair_merged[i] = nid;
        } else {
            pair_rank[i] = UINT32_MAX;
            pair_merged[i] = 0;
        }
    }
    return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, n);
}

int bpe_merge_stack_ascii(const BpeModel *m, const uint8_t *word, int n, int32_t *syms) {
    const int32_t *a2id = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE) ? m->sp_ascii_to_id : m->byte_to_id;
    const AsciiPairMerge *tbl = m->ascii_pair;
    if (n == 2) {
        AsciiPairMerge ap = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        if (ap.rank != UINT32_MAX) {
            syms[0] = ap.merged;
            return 1;
        }
        syms[0] = a2id[word[0]];
        syms[1] = a2id[word[1]];
        return 2;
    }
    if (n == 3) {
        AsciiPairMerge ap0 = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        AsciiPairMerge ap1 = tbl[((uint32_t)word[1] << 7) | (uint32_t)word[2]];
        if (ap0.rank == UINT32_MAX && ap1.rank == UINT32_MAX) {
            syms[0] = a2id[word[0]];
            syms[1] = a2id[word[1]];
            syms[2] = a2id[word[2]];
            return 3;
        }
        uint32_t r;
        int32_t nid;
        if (ap0.rank <= ap1.rank) {
            int32_t s2 = a2id[word[2]];
            if (merge_lookup(m, ap0.merged, s2, &r, &nid)) {
                syms[0] = nid;
                return 1;
            }
            syms[0] = ap0.merged;
            syms[1] = s2;
            return 2;
        }
        int32_t s0 = a2id[word[0]];
        if (merge_lookup(m, s0, ap1.merged, &r, &nid)) {
            syms[0] = nid;
            return 1;
        }
        syms[0] = s0;
        syms[1] = ap1.merged;
        return 2;
    }
    if (n == 4) {
        AsciiPairMerge ap0 = tbl[((uint32_t)word[0] << 7) | (uint32_t)word[1]];
        AsciiPairMerge ap1 = tbl[((uint32_t)word[1] << 7) | (uint32_t)word[2]];
        AsciiPairMerge ap2 = tbl[((uint32_t)word[2] << 7) | (uint32_t)word[3]];
        syms[0] = a2id[word[0]];
        syms[1] = a2id[word[1]];
        syms[2] = a2id[word[2]];
        syms[3] = a2id[word[3]];
        if (ap0.rank == UINT32_MAX && ap1.rank == UINT32_MAX && ap2.rank == UINT32_MAX) return 4;
        uint32_t pair_rank[4] = {ap0.rank, ap1.rank, ap2.rank, UINT32_MAX};
        int32_t pair_merged[4] = {ap0.merged, ap1.merged, ap2.merged, 0};
        return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, 4);
    }
    uint32_t pair_rank[STACK_BPE_LIMIT];
    int32_t pair_merged[STACK_BPE_LIMIT];
    for (int i = 0; i < n; i++) syms[i] = a2id[word[i]];
    for (int i = 0; i < n - 1; i++) {
        AsciiPairMerge ap = tbl[((uint32_t)word[i] << 7) | (uint32_t)word[i + 1]];
        pair_rank[i] = ap.rank;
        pair_merged[i] = ap.merged;
    }
    return bpe_merge_stack_loop(m, syms, pair_rank, pair_merged, n);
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

/* ---------------------- SentencePiece-BPE initial symbol mapping --------- */

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == 5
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

size_t bpe_sp_map_initial_symbols(const BpeModel *m, const uint8_t *word, size_t wlen, int32_t *syms) {
    size_t n = 0, i = 0;
    while (i < wlen) {
        uint8_t c = word[i];
        if (__builtin_expect(c < 0x80u, 1)) {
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
#endif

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
    } else if (m->direct_vocab != NULL && (m->ignore_merges || (is_sp && !is_ascii) || (wlen >= 4u && is_ascii))) {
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
