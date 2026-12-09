/*
 * AVX2/SSE2 added-token & UTF-8 document scanner compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static __attribute__((noinline)) int match_added_at(
    const BpeModel *m, const uint8_t *s, size_t i, size_t len, size_t *out_len, int32_t *out_id
) {
    uint8_t b0 = s[i];
    uint8_t t = m->trig1[b0];
    size_t best_len = 0;
    int32_t best_id = -1;
    if ((t & 2u) && i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
        if (m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) {
            if (len - i >= 8u) {
                uint64_t w8;
                memcpy(&w8, s + i, 8);
                uint32_t bucket8 = (uint32_t)hash_u64(w8) & 4095u;
                int32_t head8 = m->added_8p_head[bucket8];
                if (head8 >= 0) {
                    uint32_t lcp_len = m->added_8p_lcp_len[bucket8];
                    if (len - i >= (size_t)lcp_len &&
                        (lcp_len == 0u ||
                         memcmp(s + i, m->added_arena + m->added_8p_lcp_off[bucket8], lcp_len) == 0)) {
                        for (int32_t e = head8; e >= 0; e = m->added_entries[e].next) {
                            uint32_t alen = m->added_entries[e].len;
                            if (alen > best_len && len - i >= (size_t)alen &&
                                (alen == lcp_len ||
                                 memcmp(s + i + lcp_len, m->added_arena + m->added_entries[e].off + lcp_len,
                                        alen - lcp_len) == 0)) {
                                best_len = (size_t)alen;
                                best_id = m->added_entries[e].id;
                                if (!out_len) return 1;
                            }
                        }
                    }
                }
            }
            if (best_len == 0 && len - i >= 3u) {
                uint8_t b2 = s[i + 2];
                uint32_t bucket3 = (((((uint32_t)b0 * 257u) ^ (uint32_t)b1) * 257u) ^ (uint32_t)b2) & 1023u;
                for (int32_t e = m->added_3b_head[bucket3]; e >= 0; e = m->added_entries[e].next) {
                    uint32_t alen = m->added_entries[e].len;
                    if (alen > best_len && len - i >= (size_t)alen &&
                        memcmp(s + i, m->added_arena + m->added_entries[e].off, alen) == 0) {
                        best_len = (size_t)alen;
                        best_id = m->added_entries[e].id;
                        if (!out_len) return 1;
                    }
                }
            }
            if (best_len == 0) {
                uint32_t bucket2 = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
                for (int32_t e = m->added_2b_head[bucket2]; e >= 0; e = m->added_entries[e].next) {
                    uint32_t off = m->added_entries[e].off;
                    if (m->added_arena[off] == b0 && m->added_arena[off + 1] == b1) {
                        best_len = 2u;
                        best_id = m->added_entries[e].id;
                        if (!out_len) return 1;
                        break;
                    }
                }
            }
        }
    }
    if (best_len == 0 && (t & 1u)) {
        best_len = 1u;
        best_id = m->added_1b_id[b0];
    }
    if (best_len > 0) {
        if (out_len) *out_len = best_len;
        if (out_id) *out_id = best_id;
        return 1;
    }
    return 0;
}

static inline uint64_t filter_added_candidates_u64(
    const BpeModel *m, const uint8_t *s, size_t base, uint64_t m_add
) {
    /* Filter 1-byte start hits against trig1/trig2_bits inline (caller guarantees base + 65 <= len). */
    uint64_t real = 0ULL;
    while (m_add != 0ULL) {
        unsigned bit = (unsigned)__builtin_ctzll(m_add);
        size_t pos = base + (size_t)bit;
        uint8_t b0 = s[pos];
        uint8_t t = m->trig1[b0];
        if ((t & 1u) != 0u) {
            real |= (1ULL << bit);
            break;
        }
        if ((t & 2u) != 0u) {
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[pos + 1];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) {
                real |= (1ULL << bit);
                break;
            }
        }
        m_add &= m_add - 1ULL;
    }
    return real;
}

static inline unsigned filter_added_candidates_u32(
    const BpeModel *m, const uint8_t *s, size_t base, unsigned m_add
) {
    /* Filter 1-byte start hits against trig1/trig2_bits inline (caller guarantees base + 33 <= len). */
    unsigned real = 0u;
    while (m_add != 0u) {
        unsigned bit = (unsigned)__builtin_ctz(m_add);
        size_t pos = base + (size_t)bit;
        uint8_t b0 = s[pos];
        uint8_t t = m->trig1[b0];
        if ((t & 1u) != 0u) {
            real |= (1u << bit);
            break;
        }
        if ((t & 2u) != 0u) {
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[pos + 1];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) {
                real |= (1u << bit);
                break;
            }
        }
        m_add &= m_add - 1u;
    }
    return real;
}

int bpe_scan_document(
    const BpeModel *m, const uint8_t *s, size_t len, int has_nfc, int skip_added,
    size_t *first_unhandled, size_t *added_pos, size_t *added_len, int32_t *added_id
) {
    size_t unhandled = len;
    const uint8_t *flags = m->scan_flags;
#if defined(BPE_ACTIVE_FAMILY) && BPE_ACTIVE_FAMILY != 5
    const int is_sp = 0;
#else
    int is_sp = (m->regex_mode == BPE_REGEX_SP_REPLACE_SPACE);
#endif
    int check_added = (!skip_added && m->num_added > 0);
    if (is_sp && !check_added) {
        *first_unhandled = len;
        return 0;
    }
    size_t i = 0;
#if defined(HALO_BPE_AVX512BW)
    int n_starts = check_added ? m->num_added_starts : 0;
    bpe_v64c vzero64 = bpe_v64c_splat(0);
    bpe_v64c va0_64 = bpe_v64c_splat(n_starts >= 1 ? (char)m->added_starts[0] : 0);
    bpe_v64c va1_64 = bpe_v64c_splat(n_starts >= 2 ? (char)m->added_starts[1] : 0);
    bpe_v64c vb1_64 = bpe_v64c_splat(m->has_single_2b_prefix ? (char)m->added_common_b1 : 0);
    int use_2b_prefix = (n_starts == 1 && m->has_single_2b_prefix);
#endif
#if defined(HALO_BPE_AVX2)
    #if !defined(HALO_BPE_AVX512BW)
    int n_starts = check_added ? m->num_added_starts : 0;
    int use_2b_prefix = (n_starts == 1 && m->has_single_2b_prefix);
    bpe_v32c va0 = bpe_v32_splat(n_starts >= 1 ? (char)m->added_starts[0] : 0);
    bpe_v32c va1 = bpe_v32_splat(n_starts >= 2 ? (char)m->added_starts[1] : 0);
    bpe_v32c vb1 = bpe_v32_splat(m->has_single_2b_prefix ? (char)m->added_common_b1 : 0);
    #endif
    bpe_v32c lut_lo = bpe_v32_splat(0);
    bpe_v32c lut_hi = bpe_v32_splat(0);
    if (n_starts >= 3) {
        uint8_t lo32[32];
        static const uint8_t hi16[16] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint8_t hi32[32];
        memcpy(lo32, m->added_ascii_lut, 16);
        memcpy(lo32 + 16, m->added_ascii_lut, 16);
        memcpy(hi32, hi16, 16);
        memcpy(hi32 + 16, hi16, 16);
        lut_lo = bpe_v32_loadu(lo32);
        lut_hi = bpe_v32_loadu(hi32);
    }
#elif defined(HALO_BPE_SSE2)
    int n_starts = check_added ? m->num_added_starts : 0;
    int use_simd = (n_starts <= 8);
    bpe_v16c vs[8];
    if (use_simd) {
        for (int k = 0; k < n_starts; k++) vs[k] = bpe_v16_splat((char)m->added_starts[k]);
    }
#endif
    while (i < len) {
#if defined(HALO_BPE_AVX512BW)
        if (!is_sp && n_starts == 1) {
            if (use_2b_prefix) {
                while (i + 65 <= len) {
                    bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                    uint64_t m_hi = (uint64_t)__builtin_ia32_pcmpgtb512_mask(vzero64, v0, (uint64_t)-1);
                    uint64_t m_a0 = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1);
                    uint64_t m_2b = 0ULL;
                    if (__builtin_expect(m_a0 != 0ULL, 0)) {
                        bpe_v64c v1 = (bpe_v64c)bpe_v64u_loadu(s + i + 1);
                        m_2b = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v1, vb1_64, m_a0);
                    }
                    uint64_t m_all = m_hi | m_2b;
                    if (__builtin_expect(m_all != 0ULL, 0)) {
                        i += (size_t)__builtin_ctzll(m_all);
                        break;
                    }
                    i += 64;
                }
            } else {
                while (i + 65 <= len) {
                    bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                    uint64_t m_hi = (uint64_t)__builtin_ia32_pcmpgtb512_mask(vzero64, v0, (uint64_t)-1);
                    uint64_t m_add = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1);
                    if (__builtin_expect((m_hi | m_add) != 0ULL, 0)) {
                        uint64_t m_real = m_hi | (m_add ? filter_added_candidates_u64(m, s, i, m_add) : 0ULL);
                        if (m_real != 0ULL) {
                            i += (size_t)__builtin_ctzll(m_real);
                            break;
                        }
                    }
                    i += 64;
                }
            }
        } else if (!is_sp && n_starts == 2) {
            while (i + 65 <= len) {
                bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                uint64_t m_hi = (uint64_t)__builtin_ia32_pcmpgtb512_mask(vzero64, v0, (uint64_t)-1);
                uint64_t m_add = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1) |
                                 (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va1_64, (uint64_t)-1);
                if (__builtin_expect((m_hi | m_add) != 0ULL, 0)) {
                    uint64_t m_real = m_hi | (m_add ? filter_added_candidates_u64(m, s, i, m_add) : 0ULL);
                    if (m_real != 0ULL) {
                        i += (size_t)__builtin_ctzll(m_real);
                        break;
                    }
                }
                i += 64;
            }
        } else if (!is_sp && n_starts == 0) {
            while (i + 64 <= len) {
                bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                uint64_t m_hi = (uint64_t)__builtin_ia32_pcmpgtb512_mask(vzero64, v0, (uint64_t)-1);
                if (__builtin_expect(m_hi != 0ULL, 0)) {
                    i += (size_t)__builtin_ctzll(m_hi);
                    break;
                }
                i += 64;
            }
        } else if (is_sp && n_starts == 1) {
            if (use_2b_prefix) {
                while (i + 65 <= len) {
                    bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                    uint64_t m_a0 = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1);
                    if (__builtin_expect(m_a0 != 0ULL, 0)) {
                        bpe_v64c v1 = (bpe_v64c)bpe_v64u_loadu(s + i + 1);
                        uint64_t m_2b = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v1, vb1_64, m_a0);
                        if (m_2b != 0ULL) {
                            i += (size_t)__builtin_ctzll(m_2b);
                            break;
                        }
                    }
                    i += 64;
                }
            } else {
                while (i + 65 <= len) {
                    bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                    uint64_t m_add = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1);
                    if (__builtin_expect(m_add != 0ULL, 0)) {
                        uint64_t m_real = filter_added_candidates_u64(m, s, i, m_add);
                        if (m_real != 0ULL) {
                            i += (size_t)__builtin_ctzll(m_real);
                            break;
                        }
                    }
                    i += 64;
                }
            }
        } else if (is_sp && n_starts == 2) {
            while (i + 65 <= len) {
                bpe_v64c v0 = (bpe_v64c)bpe_v64u_loadu(s + i);
                uint64_t m_add = (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va0_64, (uint64_t)-1) |
                                 (uint64_t)__builtin_ia32_pcmpeqb512_mask(v0, va1_64, (uint64_t)-1);
                if (__builtin_expect(m_add != 0ULL, 0)) {
                    uint64_t m_real = filter_added_candidates_u64(m, s, i, m_add);
                    if (m_real != 0ULL) {
                        i += (size_t)__builtin_ctzll(m_real);
                        break;
                    }
                }
                i += 64;
            }
        } else {
            /* Exact zero-false-positive ASCII bitset via AVX2 vpshufb for n_starts >= 3. */
            bpe_v32c mask0f = bpe_v32_splat(0x0F);
            bpe_v32c zero = bpe_v32_splat(0);
            int check_high = (!is_sp || m->added_has_non_ascii);
            while (i + 32 <= len) {
                bpe_v32c v = bpe_v32_loadu(s + i);
                bpe_v32c lo_bits = __builtin_ia32_pshufb256(lut_lo, v & mask0f);
                bpe_v32c hi_idx = (bpe_v32c)((bpe_v32u)v >> 4) & mask0f;
                bpe_v32c hi_bit = __builtin_ia32_pshufb256(lut_hi, hi_idx);
                bpe_v32c matched = ((lo_bits & hi_bit) != zero);
                unsigned mask = bpe_v32_movemask(check_high ? (v | matched) : matched);
                if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                i += 32;
            }
        }
        if (i >= len) break;
#elif defined(HALO_BPE_AVX2)
        if (!is_sp && n_starts == 1) {
            if (use_2b_prefix) {
                int hit_2b = 0;
                while (i + 65 <= len) {
                    bpe_v32c v0 = bpe_v32_loadu(s + i);
                    bpe_v32c v1 = bpe_v32_loadu(s + i + 1);
                    bpe_v32c w0 = bpe_v32_loadu(s + i + 32);
                    bpe_v32c w1 = bpe_v32_loadu(s + i + 33);
                    bpe_v32c m0 = v0 | ((v0 == va0) & (v1 == vb1));
                    bpe_v32c m1 = w0 | ((w0 == va0) & (w1 == vb1));
                    if (__builtin_expect(bpe_v32_movemask(m0 | m1) != 0u, 0)) {
                        unsigned mask0 = bpe_v32_movemask(m0);
                        if (mask0 != 0u) i += (size_t)__builtin_ctz(mask0);
                        else i += 32 + (size_t)__builtin_ctz(bpe_v32_movemask(m1));
                        hit_2b = 1;
                        break;
                    }
                    i += 64;
                }
                if (!hit_2b) {
                    while (i + 33 <= len) {
                        bpe_v32c v0 = bpe_v32_loadu(s + i);
                        bpe_v32c v1 = bpe_v32_loadu(s + i + 1);
                        unsigned mask = bpe_v32_movemask(v0 | ((v0 == va0) & (v1 == vb1)));
                        if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                        i += 32;
                    }
                }
            } else {
                while (i + 33 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    unsigned m_hi = bpe_v32_movemask(v);
                    unsigned m_add = bpe_v32_movemask(v == va0);
                    if (__builtin_expect((m_hi | m_add) != 0u, 0)) {
                        unsigned m_real = m_hi | (m_add ? filter_added_candidates_u32(m, s, i, m_add) : 0u);
                        if (m_real != 0u) { i += (size_t)__builtin_ctz(m_real); break; }
                    }
                    i += 32;
                }
            }
        } else if (!is_sp && n_starts == 2) {
            while (i + 33 <= len) {
                bpe_v32c v = bpe_v32_loadu(s + i);
                unsigned m_hi = bpe_v32_movemask(v);
                unsigned m_add = bpe_v32_movemask((v == va0) | (v == va1));
                if (__builtin_expect((m_hi | m_add) != 0u, 0)) {
                    unsigned m_real = m_hi | (m_add ? filter_added_candidates_u32(m, s, i, m_add) : 0u);
                    if (m_real != 0u) { i += (size_t)__builtin_ctz(m_real); break; }
                }
                i += 32;
            }
        } else if (!is_sp && n_starts == 0) {
            while (i + 32 <= len) {
                unsigned mask = bpe_v32_movemask(bpe_v32_loadu(s + i));
                if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                i += 32;
            }
        } else if (is_sp && n_starts == 1) {
            if (use_2b_prefix) {
                while (i + 33 <= len) {
                    bpe_v32c v0 = bpe_v32_loadu(s + i);
                    bpe_v32c v1 = bpe_v32_loadu(s + i + 1);
                    unsigned mask = bpe_v32_movemask((v0 == va0) & (v1 == vb1));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 32;
                }
            } else {
                while (i + 33 <= len) {
                    bpe_v32c v = bpe_v32_loadu(s + i);
                    unsigned m_add = bpe_v32_movemask(v == va0);
                    if (__builtin_expect(m_add != 0u, 0)) {
                        unsigned m_real = filter_added_candidates_u32(m, s, i, m_add);
                        if (m_real != 0u) { i += (size_t)__builtin_ctz(m_real); break; }
                    }
                    i += 32;
                }
            }
        } else if (is_sp && n_starts == 2) {
            while (i + 33 <= len) {
                bpe_v32c v = bpe_v32_loadu(s + i);
                unsigned m_add = bpe_v32_movemask((v == va0) | (v == va1));
                if (__builtin_expect(m_add != 0u, 0)) {
                    unsigned m_real = filter_added_candidates_u32(m, s, i, m_add);
                    if (m_real != 0u) { i += (size_t)__builtin_ctz(m_real); break; }
                }
                i += 32;
            }
        } else {
            /* Exact zero-false-positive ASCII bitset via vpshufb for any number of added-token start bytes. */
            bpe_v32c mask0f = bpe_v32_splat(0x0F);
            bpe_v32c zero = bpe_v32_splat(0);
            int check_high = (!is_sp || m->added_has_non_ascii);
            while (i + 32 <= len) {
                bpe_v32c v = bpe_v32_loadu(s + i);
                bpe_v32c lo_bits = __builtin_ia32_pshufb256(lut_lo, v & mask0f);
                bpe_v32c hi_idx = (bpe_v32c)((bpe_v32u)v >> 4) & mask0f;
                bpe_v32c hi_bit = __builtin_ia32_pshufb256(lut_hi, hi_idx);
                bpe_v32c matched = ((lo_bits & hi_bit) != zero);
                unsigned mask = bpe_v32_movemask(check_high ? (v | matched) : matched);
                if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                i += 32;
            }
        }
        if (i >= len) break;
#elif defined(HALO_BPE_SSE2)
        if (use_simd) {
            if (!is_sp && n_starts == 1) {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    unsigned mask = bpe_v16_movemask(v | (v == vs[0]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else if (!is_sp && n_starts == 2) {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    unsigned mask = bpe_v16_movemask(v | (v == vs[0]) | (v == vs[1]));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else if (!is_sp && n_starts == 0) {
                while (i + 16 <= len) {
                    unsigned mask = bpe_v16_movemask(bpe_v16_loadu(s + i));
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            } else {
                while (i + 16 <= len) {
                    bpe_v16c v = bpe_v16_loadu(s + i);
                    bpe_v16c hit = is_sp ? bpe_v16_splat(0) : v;
                    for (int k = 0; k < n_starts; k++) hit |= (v == vs[k]);
                    unsigned mask = bpe_v16_movemask(hit);
                    if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
                    i += 16;
                }
            }
            if (i >= len) break;
        }
#endif
        uint8_t f = flags[s[i]];
        if (!f) { i++; continue; }
        if (check_added && (f & 1u) && match_added_at(m, s, i, len, added_len, added_id)) {
            *first_unhandled = unhandled;
            if (added_pos) *added_pos = i;
            return 1;
        }
        if (f & 2u) {
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, i, len, has_nfc, &clen) != 0) {
                i += clen;
                continue;
            }
            if (unhandled == len) {
                unhandled = i;
                if (!check_added) break;
            }
        }
        i++;
    }
    *first_unhandled = unhandled;
    return 0;
}

size_t bpe_find_next_unhandled(const uint8_t *s, size_t start, size_t end, int has_nfc) {
    size_t i = start;
    while (i < end) {
#if defined(HALO_BPE_AVX512BW)
        bpe_v64c vzero64 = bpe_v64c_splat(0);
        while (i + 64 <= end) {
            bpe_v64c v = (bpe_v64c)bpe_v64u_loadu(s + i);
            uint64_t mask = (uint64_t)__builtin_ia32_pcmpgtb512_mask(vzero64, v, (uint64_t)-1);
            if (__builtin_expect(mask != 0ULL, 0)) { i += (size_t)__builtin_ctzll(mask); break; }
            i += 64;
        }
#elif defined(HALO_BPE_AVX2)
        while (i + 32 <= end) {
            unsigned mask = bpe_v32_movemask(bpe_v32_loadu(s + i));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 32;
        }
#elif defined(HALO_BPE_SSE2)
        while (i + 16 <= end) {
            unsigned mask = bpe_v16_movemask(bpe_v16_loadu(s + i));
            if (mask != 0u) { i += (size_t)__builtin_ctz(mask); break; }
            i += 16;
        }
#else
        while (i + 8 <= end) {
            uint64_t w;
            memcpy(&w, s + i, 8);
            if (w & 0x8080808080808080ULL) break;
            i += 8;
        }
#endif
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

int bpe_block64_check_non_ascii(
    const uint8_t *s, size_t blk, size_t end, uint64_t non_ascii_m, int has_nfc, size_t *out_checked_end
) {
    size_t checked = blk + 64u;
    while (non_ascii_m != 0ULL) {
        unsigned bit = (unsigned)__builtin_ctzll(non_ascii_m);
        size_t clen = 0;
        if (classify_utf8_non_ascii(s, blk + (size_t)bit, end, has_nfc, &clen) == 0u) return 0;
        unsigned next_bit = bit + (unsigned)clen;
        if (next_bit >= 64u) {
            checked = blk + (size_t)next_bit;
            break;
        }
        non_ascii_m &= (~0ULL << next_bit);
    }
    *out_checked_end = checked;
    return 1;
}

int bpe_check_added_triggers_u64(
    const BpeModel *m, const uint8_t *s, size_t base, size_t end, uint64_t m_add
) {
    while (m_add != 0ULL) {
        unsigned bit = (unsigned)__builtin_ctzll(m_add);
        size_t pos = base + (size_t)bit;
        uint8_t b0 = s[pos];
        uint8_t t = m->trig1[b0];
        if ((t & 1u) != 0u) return 1;
        if ((t & 2u) != 0u && pos + 1u < end) {
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)s[pos + 1u];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 1;
        }
        m_add &= m_add - 1ULL;
    }
    return 0;
}

static inline int bpe_byte_is_clean(
    const BpeModel *m, const uint8_t *s, size_t pos, size_t end, int check_added, int reject_non_ascii
) {
    uint8_t c = s[pos];
    if (reject_non_ascii && c >= 0x80u) return 0;
    if (check_added && (m->scan_flags[c] & 1u)) {
        uint8_t t = m->trig1[c];
        if ((t & 1u) != 0u) return 0;
        if ((t & 2u) != 0u && pos + 1u < end) {
            uint32_t pair = ((uint32_t)c << 8) | (uint32_t)s[pos + 1u];
            if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 0;
        }
    }
    return 1;
}

int bpe_span_is_clean(
    const BpeModel *m, const uint8_t *s, size_t lo, size_t hi, size_t end, int check_added, int reject_non_ascii
) {
    for (size_t k = lo; k < hi; k++) {
        if (!bpe_byte_is_clean(m, s, k, end, check_added, reject_non_ascii)) return 0;
    }
    return 1;
}

int bpe_span_is_clean_utf8(
    const BpeModel *m, const uint8_t *s, size_t lo, size_t hi, size_t end,
    int check_added, int reject_non_ascii, int has_nfc
) {
    size_t k = lo;
    while (k < hi) {
        uint8_t c = s[k];
        if (c >= 0x80u) {
            if (reject_non_ascii) return 0;
            size_t clen = 0;
            if (classify_utf8_non_ascii(s, k, end, has_nfc, &clen) == 0u) return 0;
            k += clen;
            continue;
        }
        if (check_added && (m->scan_flags[c] & 1u)) {
            uint8_t t = m->trig1[c];
            if ((t & 1u) != 0u) return 0;
            if ((t & 2u) != 0u && k + 1u < end) {
                uint32_t pair = ((uint32_t)c << 8) | (uint32_t)s[k + 1u];
                if ((m->trig2_bits[pair >> 3] & (uint8_t)(1u << (pair & 7u))) != 0u) return 0;
            }
        }
        k++;
    }
    return 1;
}

size_t bpe_o200k_stop_check_end(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    size_t q = p;
    while (q < end) {
        uint8_t c = s[q];
        if (c < 0x80u) {
            if (c >= 'A' && c <= 'Z') { q++; continue; }
            break;
        }
        size_t clen = 0;
        uint8_t cls = classify_utf8_non_ascii(s, q, end, has_nfc, &clen);
        if (cls == CC_UPPER) { q += clen; continue; }
        break;
    }
    return (q + 5u <= end) ? (q + 5u) : end;
}
