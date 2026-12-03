/*
 * SentencePiece-BPE encoder (exact sp_cross pair-cut mode) compiled at -O1 -march=native.
 */
#include "bpe_cache.h"
#include "bpe_utf8.h"

/* ---------------------- SentencePiece-BPE encoder ------------------------ */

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

static int encode_word_sp(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *word, size_t wlen, size_t avail, IdVec *out
) {
    if (__builtin_expect(wlen == 0, 0)) return 0;
    if (wlen == 1 && word[0] < 0x80u) {
        if (idvec_reserve(out, 1) != 0) return -1;
        out->data[out->len++] = m->sp_ascii_to_id[word[0]];
        return 0;
    }
    if (__builtin_expect(wlen <= 16u, 1)) {
        uint64_t w0, w1;
        load_short_key16(word, wlen, avail, &w0, &w1);
        uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
        uint32_t h32 = (uint32_t)(h >> 32) | 1u;
        uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
        if (__builtin_expect(cache != NULL, 1)) {
            for (uint32_t probe = 0; probe < 4u; probe++) {
                WordCacheSlot *sl = &cache->slots[slot_idx + probe];
                if (sl->hash32 == 0u) break;
                if (sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen) {
                    if (wlen <= 8u && sl->val_len == 1u) {
                        fast_cache_put(cache, w0, wlen, sl->val0);
                    } else if (wlen > 8u && probe > 0u && sl->val_len == 1u) {
                        WordCacheSlot tmp = cache->slots[slot_idx];
                        cache->slots[slot_idx] = *sl;
                        *sl = tmp;
                        sl = &cache->slots[slot_idx];
                    }
                    return emit_cache_slot(cache, sl, out);
                }
            }
        }
        int32_t syms[16];
        int n = 0;
        if (m->direct_vocab != NULL) {
            int32_t direct_id = -1;
            if (direct_vocab_lookup(
                    m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                    m->direct_arena, word, wlen, &direct_id
                )) {
                syms[0] = direct_id;
                n = 1;
            }
        }
        if (n == 0) {
            n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
        }
        if (idvec_reserve(out, (int64_t)n) != 0) return -1;
        memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
        out->len += (int64_t)n;
        if (cache != NULL) {
            if (wlen <= 8u && n == 1) fast_cache_put(cache, w0, wlen, syms[0]);
            word_cache_put_short(cache, w0, w1, h32, slot_idx, wlen, syms, n);
        }
        return 0;
    }

    if (wlen > WORD_CACHE_MAX_WORD) {
        int32_t *init_ids = (int32_t *)malloc(wlen * sizeof(int32_t));
        if (!init_ids) return -1;
        size_t n = bpe_sp_map_initial_symbols(m, word, wlen, init_ids);
        int rc = bpe_merge_long_ids(m, init_ids, n, out);
        free(init_ids);
        return rc;
    }

    uint64_t h = hash_bytes(word, wlen);
    uint32_t h32 = (uint32_t)(h >> 32) | 1u;
    uint32_t slot_idx = (uint32_t)h & WORD_CACHE_SET_MASK;
    if (cache != NULL) {
        for (uint32_t probe = 0; probe < 4u; probe++) {
            const WordCacheSlot *sl = &cache->slots[slot_idx + probe];
            if (sl->hash32 == 0u) break;
            if (sl->key_len == (uint16_t)wlen && sl->k0 == h &&
                memcmp(cache->key_arena + sl->k1, word, wlen) == 0) {
                return emit_cache_slot(cache, sl, out);
            }
        }
    }

    int32_t syms[STACK_BPE_LIMIT];
    int n = 0;
    if (m->direct_vocab != NULL) {
        int32_t direct_id = -1;
        if (direct_vocab_lookup(
                m->direct_vocab, m->direct_seg_mask, m->direct_seg_shift, m->direct_seg_and,
                m->direct_arena, word, wlen, &direct_id
            )) {
            syms[0] = direct_id;
            n = 1;
        }
    }
    if (n == 0) {
        n = bpe_merge_stack_ids(m, syms, (int)bpe_sp_map_initial_symbols(m, word, wlen, syms));
    }
    if (idvec_reserve(out, (int64_t)n) != 0) return -1;
    memcpy(out->data + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (int64_t)n;
    if (cache != NULL) word_cache_put_long(cache, h, h32, slot_idx, word, wlen, syms, n);
    return 0;
}

static inline size_t next_pretoken_sp(const BpeModel *m, const uint8_t *s, size_t p, size_t end) {
    uint8_t c0 = s[p];
    size_t q = p + 1;
    if (c0 == ' ' && q < end) {
        uint8_t c1 = s[q];
        if (is_ascii_letter(c1) && (m->sp_cross[' '][c1 >> 6] & (1ULL << (c1 & 63u)))) {
            size_t q_alpha = scan_ascii_alpha(s, p + 2, end);
            q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
            if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q_alpha = scan_ascii_alpha(s, p + 1, end);
        q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
        if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
    }
    uint8_t prev = s[q - 1];
    while (q < end) {
        uint8_t cur = s[q];
        if (cur == ' ') {
            if (!m->sp_u_left_ok[prev]) break;
        } else if (cur < 0x80u && prev < 0x80u) {
            if ((!is_ascii_letter(prev) || !is_ascii_letter(cur) || q - p >= 16u) &&
                !(m->sp_cross[prev][cur >> 6] & (1ULL << (cur & 63u)))) {
                break;
            }
        }
        prev = cur;
        q++;
    }
    return q;
}

int bpe_encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
) {
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        /* SentencePiece-BPE with byte fallback emits at most 1 token per input byte. */
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        const FastWordSlot *fast = cache->fast;
        while (p < end) {
            size_t q = next_pretoken_sp(m, s, p, end);
            size_t wlen = q - p;
            if (wlen == 1u && s[p] < 0x80u) {
                *wp++ = m->sp_ascii_to_id[s[p]];
                p = q;
                continue;
            }
            if (__builtin_expect(wlen <= 8u && end - p >= 8u, 1)) {
                uint64_t a;
                memcpy(&a, s + p, 8);
                uint64_t w0 = a & FAST_LEN_MASK[wlen];
                const FastWordSlot *fsl = &fast[fast_cache_index(w0, wlen)];
                if (__builtin_expect(fsl->k0 == w0 && fsl->key_len == (uint32_t)wlen, 1)) {
                    *wp++ = fsl->val;
                    p = q;
                    continue;
                }
            } else if (__builtin_expect(wlen > 8u && wlen <= 16u && end - p >= 16u, 1)) {
                uint64_t w0, w1;
                memcpy(&w0, s + p, 8);
                memcpy(&w1, s + p + 8, 8);
                w1 &= FAST_LEN_MASK[wlen - 8u];
                uint64_t h = hash_u64(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)wlen << 56));
                const WordCacheSlot *sl = &cache->slots[(uint32_t)h & WORD_CACHE_SET_MASK];
                if (__builtin_expect(
                        sl->k0 == w0 && sl->k1 == w1 && sl->key_len == (uint16_t)wlen && sl->val_len == 1u, 1
                    )) {
                    *wp++ = sl->val0;
                    p = q;
                    continue;
                }
            }
            out->len = (int64_t)(wp - out->data);
            if (encode_word_sp(m, cache, s + p, wlen, end - p, out) != 0) return -1;
            wp = out->data + out->len;
            p = q;
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_sp(m, s, p, end);
        if (encode_word_sp(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
