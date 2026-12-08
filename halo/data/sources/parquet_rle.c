/*
 * RLE / Bit-Packed hybrid definition-level and dictionary-index decoders for the parallel C99 Parquet reader.
 * Split from parquet_decode.c so cold RLE code compiles in parallel at -O1 without lengthening -O2 Snappy/CRC32.
 */
#include "parquet_thrift.h"

static inline int popcount8(uint8_t b) {
    static const uint8_t lut[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
    return lut[b & 0x0Fu] + lut[b >> 4];
}

int pq_decode_def_levels_bit1(
    const uint8_t *src, size_t src_len, int32_t num_values, uint8_t **out_bitmap, int32_t *out_null_count
) {
    *out_bitmap = NULL;
    *out_null_count = 0;
    if (num_values == 0) return 0;

    size_t probe = 0;
    uint32_t first_hdr = 0;
    if (read_varint_u32(src, src_len, &probe, &first_hdr) == 0 && (first_hdr & 1u) == 0u) {
        uint32_t run_len = first_hdr >> 1;
        if (probe < src_len && src[probe] == 1u && run_len >= (uint32_t)num_values) {
            return 0;
        }
    }

    size_t nbytes = ((size_t)num_values + 7u) / 8u;
    uint8_t *bm = (uint8_t *)calloc(nbytes, 1);
    if (!bm) return PQ_ERR_OOM;

    size_t sp = 0;
    int32_t bit_pos = 0;
    int32_t ones = 0;
    while (bit_pos < num_values) {
        uint32_t hdr = 0;
        if (read_varint_u32(src, src_len, &sp, &hdr) != 0) {
            free(bm);
            return PQ_ERR_CORRUPT;
        }
        if ((hdr & 1u) == 0u) {
            int32_t count = (int32_t)(hdr >> 1);
            if (sp >= src_len) { free(bm); return PQ_ERR_CORRUPT; }
            uint8_t val = src[sp++];
            if (val > 1u) { free(bm); return PQ_ERR_CORRUPT; }
            int32_t take = num_values - bit_pos;
            if (count < take) take = count;
            if (val == 1u) {
                ones += take;
                int32_t rem = take;
                int32_t bp = bit_pos;
                while (rem > 0 && (bp & 7) != 0) {
                    bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
                    bp++;
                    rem--;
                }
                if (rem >= 8) {
                    int32_t full = rem >> 3;
                    memset(bm + (bp >> 3), 0xFF, (size_t)full);
                    bp += full << 3;
                    rem -= full << 3;
                }
                while (rem > 0) {
                    bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
                    bp++;
                    rem--;
                }
            }
            bit_pos += take;
        } else {
            uint32_t groups = hdr >> 1;
            if (groups == 0 || (size_t)groups > src_len - sp) {
                free(bm);
                return PQ_ERR_CORRUPT;
            }
            size_t total_bits = (size_t)groups * 8u;
            int32_t take = num_values - bit_pos;
            if (total_bits < (size_t)take) take = (int32_t)total_bits;
            const uint8_t *bp_src = src + sp;
            sp += groups;
            if ((bit_pos & 7) == 0) {
                int32_t full = take >> 3;
                if (full > 0) {
                    memcpy(bm + (bit_pos >> 3), bp_src, (size_t)full);
                    for (int32_t i = 0; i < full; i++) ones += popcount8(bp_src[i]);
                }
                int32_t tail = take & 7;
                if (tail > 0) {
                    uint8_t masked = (uint8_t)(bp_src[full] & ((1u << tail) - 1u));
                    bm[(bit_pos >> 3) + full] |= masked;
                    ones += popcount8(masked);
                }
            } else {
                for (int32_t i = 0; i < take; i++) {
                    if ((bp_src[i >> 3] >> (i & 7)) & 1u) {
                        int32_t dst_b = bit_pos + i;
                        bm[dst_b >> 3] |= (uint8_t)(1u << (dst_b & 7));
                        ones++;
                    }
                }
            }
            bit_pos += take;
        }
    }

    int32_t nulls = num_values - ones;
    if (nulls == 0) {
        free(bm);
        return 0;
    }
    *out_bitmap = bm;
    *out_null_count = nulls;
    return 0;
}

int pq_decode_rle_indices(
    const uint8_t *src, size_t src_len, int32_t num_present, int32_t dict_size, uint32_t *out_idx
) {
    if (num_present == 0) return 0;
    if (src_len == 0) return PQ_ERR_CORRUPT;
    uint8_t bw = src[0];
    if (bw > 32u) return PQ_ERR_CORRUPT;
    if (bw == 0u) {
        if (dict_size <= 0) return PQ_ERR_CORRUPT;
        memset(out_idx, 0, (size_t)num_present * sizeof(uint32_t));
        return 0;
    }
    size_t sp = 1;
    int32_t out_n = 0;
    uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
    size_t byte_w = ((size_t)bw + 7u) / 8u;

    while (out_n < num_present) {
        uint32_t hdr = 0;
        if (read_varint_u32(src, src_len, &sp, &hdr) != 0) return PQ_ERR_CORRUPT;
        if ((hdr & 1u) == 0u) {
            int32_t count = (int32_t)(hdr >> 1);
            if (src_len - sp < byte_w) return PQ_ERR_CORRUPT;
            uint32_t val = 0;
            for (size_t k = 0; k < byte_w; k++) val |= (uint32_t)src[sp++] << (8u * k);
            if (val >= (uint32_t)dict_size) return PQ_ERR_CORRUPT;
            int32_t take = num_present - out_n;
            if (count < take) take = count;
            for (int32_t i = 0; i < take; i++) out_idx[out_n++] = val;
        } else {
            uint32_t groups = hdr >> 1;
            size_t run_bytes = (size_t)groups * (size_t)bw;
            if (groups == 0 || run_bytes > src_len - sp) return PQ_ERR_CORRUPT;
            size_t total_vals = (size_t)groups * 8u;
            int32_t take = num_present - out_n;
            if (total_vals < (size_t)take) take = (int32_t)total_vals;
            const uint8_t *p = src + sp;
            const uint8_t *p_end = p + run_bytes;
            sp += run_bytes;
            uint64_t acc = 0;
            unsigned bits = 0;
            for (int32_t i = 0; i < take; i++) {
                while (bits < (unsigned)bw && p < p_end) {
                    acc |= (uint64_t)(*p++) << bits;
                    bits += 8;
                }
                if (bits < (unsigned)bw) return PQ_ERR_CORRUPT;
                uint32_t val = (uint32_t)(acc & mask);
                acc >>= bw;
                bits -= (unsigned)bw;
                if (val >= (uint32_t)dict_size) return PQ_ERR_CORRUPT;
                out_idx[out_n++] = val;
            }
        }
    }
    return 0;
}
