/*
 * IEEE CRC-32 and RLE / Bit-Packed hybrid level and dictionary index decoders
 * for the parallel C99 Parquet reader (Snappy lives in parquet_snappy.c at -O2).
 */
#include "parquet_thrift.h"

#include <pthread.h>

static uint32_t crc32_sb8[8][256];
static pthread_once_t crc32_once = PTHREAD_ONCE_INIT;

static inline uint32_t read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static void crc32_init_table(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        crc32_sb8[0][i] = c;
    }
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = crc32_sb8[0][i];
        for (int s = 1; s < 8; s++) {
            c = crc32_sb8[0][c & 0xFFu] ^ (c >> 8);
            crc32_sb8[s][i] = c;
        }
    }
}

/* Slicing-by-8 IEEE CRC-32 compiled at -O2 in parquet_decode.c. */
uint32_t pq_crc32_ieee(const uint8_t *buf, size_t len) {
    pthread_once(&crc32_once, crc32_init_table);
    uint32_t c = 0xFFFFFFFFu;
    size_t i = 0;
    while (i + 8u <= len) {
        uint32_t lo = read_le32(buf + i) ^ c;
        uint32_t hi = read_le32(buf + i + 4u);
        c = crc32_sb8[7][lo & 0xFFu]
          ^ crc32_sb8[6][(lo >> 8) & 0xFFu]
          ^ crc32_sb8[5][(lo >> 16) & 0xFFu]
          ^ crc32_sb8[4][lo >> 24]
          ^ crc32_sb8[3][hi & 0xFFu]
          ^ crc32_sb8[2][(hi >> 8) & 0xFFu]
          ^ crc32_sb8[1][(hi >> 16) & 0xFFu]
          ^ crc32_sb8[0][hi >> 24];
        i += 8u;
    }
    while (i < len) {
        c = crc32_sb8[0][(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
        i++;
    }
    return c ^ 0xFFFFFFFFu;
}

/* ---------------------- RLE / Bit-Packed Hybrid Decoders ---------------- */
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
