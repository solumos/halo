/*
 * Shared Parquet Thrift Compact Protocol header parser and IEEE CRC-32 prototypes.
 */
#ifndef HALO_PARQUET_THRIFT_H
#define HALO_PARQUET_THRIFT_H

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t page_type;
    int32_t uncompressed_size;
    int32_t compressed_size;
    int32_t has_crc;
    int32_t crc;
    int32_t num_values;
    int32_t num_nulls_v2;
    int32_t encoding;
    int32_t def_encoding;
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int32_t is_compressed;
} ParsedPageHeader;

static inline int read_varint_u64(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t result = 0;
    unsigned shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        if (shift == 63u && b > 1u) return -1;
        result |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            *out = result;
            return 0;
        }
        shift += 7;
        if (shift >= 64) return -1;
    }
    return -1;
}

static inline int read_varint_u32(const uint8_t *buf, size_t len, size_t *pos, uint32_t *out) {
    uint64_t v = 0;
    if (read_varint_u64(buf, len, pos, &v) != 0 || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

#define PQ_OK                0
#define PQ_ERR_IO           -1
#define PQ_ERR_OOM          -2
#define PQ_ERR_UNSUPPORTED  -3
#define PQ_ERR_CORRUPT      -4
#define PQ_ERR_OVERFLOW     -5

uint32_t pq_crc32_ieee(const uint8_t *buf, size_t len);
int pq_parse_page_header(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h);
int pq_snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len);
int pq_decode_def_levels_bit1(
    const uint8_t *src, size_t src_len, int32_t num_values, uint8_t **out_bitmap, int32_t *out_null_count
);
int pq_decode_rle_indices(
    const uint8_t *src, size_t src_len, int32_t num_present, int32_t dict_size, uint32_t *out_idx
);

#endif
