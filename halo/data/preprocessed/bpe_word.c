/*
 * Out-of-line BPE word encoder (cache-miss merge & secondary cache).
 */
#include "bpe_cache.h"

/* ---------------------- Out-of-line ByteLevel word encoder --------------- */

int bpe_encode_word_slow(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
    if (wlen == 1) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->byte_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen <= 16u, 1)) {
        uint64_t w0, w1;
        load_short_key16(word, wlen, avail, &w0, &w1);
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        uint32_t h32 = (uint32_t)(h >> 32) | 1u;
        uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
        if (__builtin_expect(cache != NULL, 1)) {
            if (wlen <= 8u) {
                const FastWordSlot *fsl = &cache->fast[fast_cache_index(w0, wlen)];
                uint32_t m0 = fsl->meta0;
                if (fsl->k0 == w0 && (m0 & 0xFu) == (uint32_t)wlen) {
                    int64_t vn = (m0 & 16u) ? 2 : 1;
                    if (idvec_reserve(out, vn) != 0) return -1;
                    out->data[out->len++] = (int32_t)(m0 >> 5);
                    if (vn == 2) out->data[out->len++] = fsl->val1;
                    return 0;
                }
            }
            for (int probe = 0; probe < 4; probe++) {
                const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
                if (sl->hash32 == 0u) break;
                if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                    if (wlen <= 8u && (sl->val_len == 1u || sl->val_len == 2u)) {
                        int32_t pair[2] = {sl->val0, sl->val1};
                        fast_cache_put(cache, w0, wlen, pair, (int)sl->val_len);
                    }
                    return emit_cache_slot(cache, sl, out);
                }
            }
        }
        int32_t syms[16];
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
        if (cache != NULL) {
            if (wlen <= 8u && (n == 1 || n == 2)) fast_cache_put(cache, w0, wlen, syms, n);
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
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
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_MASK;
    if (cache != NULL) {
        for (int probe = 0; probe < 4; probe++) {
            const WordCacheSlot *sl = &cache->slots[(slot_idx + (uint32_t)probe) & WORD_CACHE_MASK];
            if (sl->hash32 == 0u) break;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return emit_cache_slot(cache, sl, out);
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
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}
