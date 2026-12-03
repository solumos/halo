/*
 * 1-pass parallel C99 Parquet BYTE_ARRAY (UTF-8 string) column reader using POSIX pthreads.
 * Decodes SNAPPY and UNCOMPRESSED DataPage v1/v2 pages (PLAIN and DICTIONARY) directly
 * into 64-byte-aligned Arrow string/large_string chunk buffers with zero second-pass copy;
 * returns an error code on any unsupported encoding or layout so Python falls back to PyArrow.
 */

#define _POSIX_C_SOURCE 200809L

#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PQ_OK                0
#define PQ_ERR_IO           -1
#define PQ_ERR_OOM          -2
#define PQ_ERR_UNSUPPORTED  -3
#define PQ_ERR_CORRUPT      -4
#define PQ_ERR_OVERFLOW     -5

/* Parquet Thrift enums. */
#define PQ_CODEC_UNCOMPRESSED 0
#define PQ_CODEC_SNAPPY       1

#define PQ_PAGE_DATA          0
#define PQ_PAGE_INDEX         1
#define PQ_PAGE_DICTIONARY    2
#define PQ_PAGE_DATA_V2       3

#define PQ_ENC_PLAIN            0
#define PQ_ENC_PLAIN_DICTIONARY 2
#define PQ_ENC_RLE              3
#define PQ_ENC_RLE_DICTIONARY   8

/* Thrift Compact Protocol wire types. */
#define CT_STOP          0
#define CT_BOOLEAN_TRUE  1
#define CT_BOOLEAN_FALSE 2
#define CT_BYTE          3
#define CT_I16           4
#define CT_I32           5
#define CT_I64           6
#define CT_DOUBLE        7
#define CT_BINARY        8
#define CT_LIST          9
#define CT_SET           10
#define CT_MAP           11
#define CT_STRUCT        12

#define THRIFT_MAX_DEPTH 32

typedef struct {
    int32_t col_idx;
    int32_t max_def_level;
    int32_t codec;
    int32_t has_dict;
    int64_t dict_offset;
    int64_t data_offset;
    int64_t chunk_end;
    int64_t num_values;
    int64_t row_start;
} ParquetChunkDesc;

typedef struct {
    int32_t  col_idx;
    int32_t  is_large;
    int64_t  num_rows;
    int64_t  total_bytes;
    int64_t  null_count;
    uint8_t *data;
    void    *offsets;
    uint8_t *validity;
} ParquetOutChunk;

typedef struct {
    int32_t          num_cols;
    int64_t          num_rows;
    int32_t          num_out_chunks;
    ParquetOutChunk *out_chunks;
    int32_t          error_code;
} ParquetReadResult;

/* ---------------------- IEEE CRC-32 -------------------------------------- */

static uint32_t crc32_table[256];
static pthread_once_t crc32_once = PTHREAD_ONCE_INIT;

static void crc32_init_table(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        crc32_table[i] = c;
    }
}

static uint32_t crc32_ieee(const uint8_t *buf, size_t len) {
    pthread_once(&crc32_once, crc32_init_table);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = crc32_table[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

/* ---------------------- Little-endian & varint helpers ------------------- */

static inline uint16_t read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline int read_varint_u64(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t result = 0;
    unsigned shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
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

static inline int32_t zigzag_i32(uint64_t n) {
    return (int32_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static inline int16_t zigzag_i16(uint64_t n) {
    return (int16_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

/* ---------------------- Thrift Compact Protocol -------------------------- */

static int thrift_skip_type(const uint8_t *buf, size_t len, size_t *pos, uint8_t wtype, int in_container, int depth);

static int thrift_skip_struct(const uint8_t *buf, size_t len, size_t *pos, int depth) {
    if (depth >= THRIFT_MAX_DEPTH) return -1;
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        (void)last_id;
        if (thrift_skip_type(buf, len, pos, ftype, 0, depth + 1) != 0) return -1;
    }
}

static int thrift_skip_type(const uint8_t *buf, size_t len, size_t *pos, uint8_t wtype, int in_container, int depth) {
    if (depth >= THRIFT_MAX_DEPTH) return -1;
    switch (wtype) {
        case CT_BOOLEAN_TRUE:
        case CT_BOOLEAN_FALSE:
            if (in_container) {
                if (*pos >= len) return -1;
                (*pos)++;
            }
            return 0;
        case CT_BYTE:
            if (*pos >= len) return -1;
            (*pos)++;
            return 0;
        case CT_I16:
        case CT_I32:
        case CT_I64: {
            uint64_t dummy = 0;
            return read_varint_u64(buf, len, pos, &dummy);
        }
        case CT_DOUBLE:
            if (len - *pos < 8) return -1;
            *pos += 8;
            return 0;
        case CT_BINARY: {
            uint32_t blen = 0;
            if (read_varint_u32(buf, len, pos, &blen) != 0) return -1;
            if (len - *pos < blen) return -1;
            *pos += blen;
            return 0;
        }
        case CT_LIST:
        case CT_SET: {
            if (*pos >= len) return -1;
            uint8_t hdr = buf[(*pos)++];
            uint32_t sz = (uint32_t)(hdr >> 4);
            uint8_t etype = (uint8_t)(hdr & 0x0Fu);
            if (sz == 15u) {
                if (read_varint_u32(buf, len, pos, &sz) != 0) return -1;
            }
            for (uint32_t i = 0; i < sz; i++) {
                if (thrift_skip_type(buf, len, pos, etype, 1, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case CT_MAP: {
            uint32_t sz = 0;
            if (read_varint_u32(buf, len, pos, &sz) != 0) return -1;
            if (sz == 0) return 0;
            if (*pos >= len) return -1;
            uint8_t kv = buf[(*pos)++];
            uint8_t kt = (uint8_t)(kv >> 4);
            uint8_t vt = (uint8_t)(kv & 0x0Fu);
            for (uint32_t i = 0; i < sz; i++) {
                if (thrift_skip_type(buf, len, pos, kt, 1, depth + 1) != 0) return -1;
                if (thrift_skip_type(buf, len, pos, vt, 1, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case CT_STRUCT:
            return thrift_skip_struct(buf, len, pos, depth + 1);
        default:
            return -1;
    }
}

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

static int parse_data_page_v1(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else if (last_id == 3 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->def_encoding = zigzag_i32(zz);
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int parse_data_page_v2(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    h->is_compressed = 1;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_nulls_v2 = zigzag_i32(zz);
        } else if (last_id == 4 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else if (last_id == 5 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->def_len_v2 = zigzag_i32(zz);
        } else if (last_id == 6 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->rep_len_v2 = zigzag_i32(zz);
        } else if (last_id == 7 && (ftype == CT_BOOLEAN_TRUE || ftype == CT_BOOLEAN_FALSE)) {
            h->is_compressed = (ftype == CT_BOOLEAN_TRUE) ? 1 : 0;
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int parse_dict_page(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->num_values = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->encoding = zigzag_i32(zz);
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

static int parse_page_header(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
    memset(h, 0, sizeof(*h));
    h->page_type = -1;
    h->encoding = -1;
    h->def_encoding = -1;
    h->is_compressed = 1;
    int16_t last_id = 0;
    for (;;) {
        if (*pos >= len) return -1;
        uint8_t b = buf[(*pos)++];
        if (b == CT_STOP) return 0;
        uint8_t delta = (uint8_t)(b >> 4);
        uint8_t ftype = (uint8_t)(b & 0x0Fu);
        if (delta == 0) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            last_id = zigzag_i16(zz);
        } else {
            last_id = (int16_t)(last_id + delta);
        }
        if (last_id == 1 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->page_type = zigzag_i32(zz);
        } else if (last_id == 2 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->uncompressed_size = zigzag_i32(zz);
        } else if (last_id == 3 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->compressed_size = zigzag_i32(zz);
        } else if (last_id == 4 && ftype == CT_I32) {
            uint64_t zz = 0;
            if (read_varint_u64(buf, len, pos, &zz) != 0) return -1;
            h->has_crc = 1;
            h->crc = zigzag_i32(zz);
        } else if (last_id == 5 && ftype == CT_STRUCT) {
            if (parse_data_page_v1(buf, len, pos, h) != 0) return -1;
        } else if (last_id == 7 && ftype == CT_STRUCT) {
            if (parse_dict_page(buf, len, pos, h) != 0) return -1;
        } else if (last_id == 8 && ftype == CT_STRUCT) {
            if (parse_data_page_v2(buf, len, pos, h) != 0) return -1;
        } else {
            if (thrift_skip_type(buf, len, pos, ftype, 0, 1) != 0) return -1;
        }
    }
}

/* ---------------------- Fast Raw Snappy Decompressor --------------------- */

static int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len) {
    size_t sp = 0;
    uint32_t declared = 0;
    if (read_varint_u32(src, src_len, &sp, &declared) != 0) return -1;
    if ((size_t)declared != expected_len) return -1;

    uint8_t *out = dst;
    uint8_t *out_end = dst + expected_len;
    const uint8_t *in = src + sp;
    const uint8_t *in_end = src + src_len;

    while (in < in_end) {
        uint8_t tag = *in++;
        uint8_t t = tag & 3u;
        if (t == 0u) {
            size_t lit = (size_t)(tag >> 2);
            if (__builtin_expect(lit < 60u, 1)) {
                lit += 1u;
            } else {
                size_t extra = lit - 59u;
                if ((size_t)(in_end - in) < extra) return -1;
                size_t m1 = 0;
                for (size_t k = 0; k < extra; k++) {
                    m1 |= (size_t)in[k] << (8u * k);
                }
                in += extra;
                lit = m1 + 1u;
            }
            size_t in_rem = (size_t)(in_end - in);
            size_t out_rem = (size_t)(out_end - out);
            if (lit > in_rem || lit > out_rem) return -1;
            if (__builtin_expect(lit <= 16u && in_rem >= 16u && out_rem >= 16u, 1)) {
                memcpy(out, in, 16);
            } else {
                memcpy(out, in, lit);
            }
            in += lit;
            out += lit;
        } else {
            size_t clen = 0;
            size_t off = 0;
            if (t == 1u) {
                if (in >= in_end) return -1;
                clen = (size_t)((tag >> 2) & 7u) + 4u;
                off = ((size_t)(tag & 0xE0u) << 3) | (size_t)(*in++);
            } else if (t == 2u) {
                if ((size_t)(in_end - in) < 2u) return -1;
                clen = (size_t)(tag >> 2) + 1u;
                off = (size_t)read_le16(in);
                in += 2;
            } else {
                if ((size_t)(in_end - in) < 4u) return -1;
                clen = (size_t)(tag >> 2) + 1u;
                off = (size_t)read_le32(in);
                in += 4;
            }
            size_t out_rem = (size_t)(out_end - out);
            if (off == 0 || off > (size_t)(out - dst) || clen > out_rem) return -1;
            if (__builtin_expect(clen <= 16u && off >= 16u && out_rem >= 16u, 1)) {
                memcpy(out, out - off, 16);
            } else if (clen <= 8u && off >= 8u && out_rem >= 8u) {
                memcpy(out, out - off, 8);
            } else if (off >= clen) {
                memcpy(out, out - off, clen);
            } else if (off == 1u) {
                memset(out, out[-1], clen);
            } else {
                const uint8_t *src_p = out - off;
                for (size_t k = 0; k < clen; k++) {
                    out[k] = src_p[k];
                }
            }
            out += clen;
        }
    }
    return (out == out_end) ? 0 : -1;
}

/* ---------------------- RLE / Bit-Packed Hybrid Decoders ----------------- */

static inline int popcount8(uint8_t b) {
    static const uint8_t lut[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
    return lut[b & 0x0Fu] + lut[b >> 4];
}

static int decode_def_levels_bit1(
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

static int decode_rle_indices(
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

/* ---------------------- Dictionary, Page, and Chunk Types ---------------- */

typedef struct {
    uint8_t  *buf;
    uint32_t *str_offs;
    uint32_t *str_lens;
    int32_t   num_values;
} DictTable;

typedef struct {
    int32_t col_idx;
    int32_t dict_idx;
    int32_t max_def_level;
    int32_t codec;
    int32_t page_type;
    int32_t encoding;
    int32_t def_encoding;
    int32_t num_values;
    int32_t num_nulls_v2;
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int32_t is_compressed;
    int32_t has_crc;
    int32_t crc;
    size_t  file_off;
    size_t  compressed_size;
    size_t  uncompressed_size;
} PageDesc;

typedef struct {
    int32_t col_idx;
    int32_t is_large;
    int32_t page_begin; /* slice into sorted_page_ids */
    int32_t page_end;
    int64_t num_rows;
    size_t  est_bytes;
} ChunkJob;

typedef struct {
    const uint8_t    *file_base;
    const PageDesc   *pages;
    const int32_t    *sorted_page_ids;
    const DictTable  *dicts;
    const ChunkJob   *jobs;
    int32_t           num_jobs;
    size_t            max_uncomp_size;
    ParquetOutChunk  *out_chunks;
    int32_t           next_job;
    int32_t           error_code;
} WorkerCtx;

static void *aligned_alloc_arrow(size_t nbytes) {
    void *ptr = NULL;
    size_t alloc_sz = nbytes ? nbytes : 64u;
    if (posix_memalign(&ptr, 64u, alloc_sz) != 0) return NULL;
    return ptr;
}

static int ensure_chunk_data_cap(uint8_t **buf, size_t *cap, size_t used, size_t extra) {
    if (used + extra <= *cap) return PQ_OK;
    size_t ncap = (*cap) ? (*cap) * 2u : 4096u;
    while (ncap < used + extra) {
        if (ncap > (SIZE_MAX >> 1)) { ncap = used + extra; break; }
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)aligned_alloc_arrow(ncap);
    if (!nb) return PQ_ERR_OOM;
    if (used > 0) memcpy(nb, *buf, used);
    free(*buf);
    *buf = nb;
    *cap = ncap;
    return PQ_OK;
}

static void write_validity_bits_local(uint8_t *dst_bm, int64_t r0, int64_t num_values, const uint8_t *src_bm) {
    if (num_values <= 0) return;
    if (src_bm == NULL) {
        int64_t bp = r0;
        int64_t rem = num_values;
        while (rem > 0 && (bp & 7) != 0) {
            dst_bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
            bp++;
            rem--;
        }
        if (rem >= 8) {
            int64_t full = rem >> 3;
            memset(dst_bm + (bp >> 3), 0xFF, (size_t)full);
            bp += full << 3;
            rem -= full << 3;
        }
        while (rem > 0) {
            dst_bm[bp >> 3] |= (uint8_t)(1u << (bp & 7));
            bp++;
            rem--;
        }
        return;
    }
    if ((r0 & 7) == 0) {
        int64_t full = num_values >> 3;
        if (full > 0) memcpy(dst_bm + (r0 >> 3), src_bm, (size_t)full);
        int64_t tail = num_values & 7;
        if (tail > 0) {
            dst_bm[(r0 >> 3) + full] |= (uint8_t)(src_bm[full] & ((1u << tail) - 1u));
        }
        return;
    }
    for (int64_t i = 0; i < num_values; i++) {
        if ((src_bm[i >> 3] >> (i & 7)) & 1u) {
            int64_t db = r0 + i;
            dst_bm[db >> 3] |= (uint8_t)(1u << (db & 7));
        }
    }
}

static int decode_chunk_job(const WorkerCtx *ctx, int32_t jid, uint8_t *scratch) {
    const ChunkJob *job = &ctx->jobs[jid];
    ParquetOutChunk *out = &ctx->out_chunks[jid];
    out->col_idx = job->col_idx;
    out->is_large = job->is_large;
    out->num_rows = job->num_rows;
    out->total_bytes = 0;
    out->null_count = 0;

    size_t data_cap = job->est_bytes ? job->est_bytes : 64u;
    uint8_t *data = (uint8_t *)aligned_alloc_arrow(data_cap);
    size_t off_elem = job->is_large ? sizeof(int64_t) : sizeof(int32_t);
    void *offsets = aligned_alloc_arrow((size_t)(job->num_rows + 1) * off_elem);
    if (!data || !offsets) {
        free(data);
        free(offsets);
        return PQ_ERR_OOM;
    }
    uint8_t *validity = NULL;
    size_t bm_bytes = ((size_t)job->num_rows + 7u) / 8u;

    int32_t *offs32 = job->is_large ? NULL : (int32_t *)offsets;
    int64_t *offs64 = job->is_large ? (int64_t *)offsets : NULL;
    size_t write_off = 0;
    int64_t row_cur = 0;
    int64_t total_nulls = 0;
    uint32_t *dict_idx_buf = NULL;
    int32_t dict_idx_cap = 0;
    int rc = PQ_OK;

    for (int32_t pi = job->page_begin; pi < job->page_end; pi++) {
        const PageDesc *pt = &ctx->pages[ctx->sorted_page_ids[pi]];
        const uint8_t *raw = ctx->file_base + pt->file_off;
        if (pt->has_crc) {
            uint32_t actual = crc32_ieee(raw, pt->compressed_size);
            if ((int32_t)actual != pt->crc) { rc = PQ_ERR_CORRUPT; goto fail; }
        }

        const uint8_t *vsrc = NULL;
        size_t vlen = 0;
        uint8_t *page_val = NULL;
        int32_t page_nulls = 0;

        if (pt->page_type == PQ_PAGE_DATA) {
            const uint8_t *payload = raw;
            if (pt->codec == PQ_CODEC_SNAPPY) {
                if (snappy_decompress(raw, pt->compressed_size, scratch, pt->uncompressed_size) != 0) {
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                payload = scratch;
            } else if (pt->compressed_size != pt->uncompressed_size) {
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            size_t off = 0;
            if (pt->max_def_level == 1) {
                if (pt->def_encoding != PQ_ENC_RLE) { rc = PQ_ERR_UNSUPPORTED; goto fail; }
                if (pt->uncompressed_size < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                uint32_t rle_len = read_le32(payload);
                off = 4u;
                if ((size_t)rle_len > pt->uncompressed_size - off) { rc = PQ_ERR_CORRUPT; goto fail; }
                rc = decode_def_levels_bit1(payload + off, rle_len, pt->num_values, &page_val, &page_nulls);
                if (rc != PQ_OK) goto fail;
                off += rle_len;
            }
            vsrc = payload + off;
            vlen = pt->uncompressed_size - off;
        } else {
            if (pt->rep_len_v2 != 0) { rc = PQ_ERR_UNSUPPORTED; goto fail; }
            size_t levels_len = (size_t)pt->def_len_v2;
            if (levels_len > pt->compressed_size || levels_len > pt->uncompressed_size) {
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            if (pt->max_def_level == 1 && levels_len > 0) {
                rc = decode_def_levels_bit1(raw, levels_len, pt->num_values, &page_val, &page_nulls);
                if (rc != PQ_OK) goto fail;
            }
            if (pt->max_def_level == 1 && page_nulls != pt->num_nulls_v2) {
                free(page_val);
                rc = PQ_ERR_CORRUPT;
                goto fail;
            }
            const uint8_t *comp_vals = raw + levels_len;
            size_t comp_vlen = pt->compressed_size - levels_len;
            size_t uncomp_vlen = pt->uncompressed_size - levels_len;
            if (uncomp_vlen == 0) {
                vsrc = comp_vals;
                vlen = 0;
            } else if (pt->codec == PQ_CODEC_SNAPPY && pt->is_compressed) {
                if (snappy_decompress(comp_vals, comp_vlen, scratch, uncomp_vlen) != 0) {
                    free(page_val);
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                vsrc = scratch;
                vlen = uncomp_vlen;
            } else {
                if (comp_vlen != uncomp_vlen) {
                    free(page_val);
                    rc = PQ_ERR_CORRUPT;
                    goto fail;
                }
                vsrc = comp_vals;
                vlen = uncomp_vlen;
            }
        }

        if (page_nulls > 0 && validity == NULL) {
            validity = (uint8_t *)aligned_alloc_arrow(bm_bytes);
            if (!validity) { free(page_val); rc = PQ_ERR_OOM; goto fail; }
            memset(validity, 0, bm_bytes);
            if (row_cur > 0) write_validity_bits_local(validity, 0, row_cur, NULL);
        }
        if (validity != NULL) {
            write_validity_bits_local(validity, row_cur, pt->num_values, page_val);
        }
        total_nulls += (int64_t)page_nulls;

        int32_t nv = pt->num_values;
        if (pt->encoding == PQ_ENC_PLAIN) {
            if (ensure_chunk_data_cap(&data, &data_cap, write_off, vlen) != PQ_OK) {
                free(page_val);
                rc = PQ_ERR_OOM;
                goto fail;
            }
            size_t pos = 0;
            if (page_val == NULL) {
                if (job->is_large) {
                    for (int32_t i = 0; i < nv; i++) {
                        if (vlen - pos < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                        uint32_t slen = read_le32(vsrc + pos);
                        pos += 4u;
                        if (slen > vlen - pos) { rc = PQ_ERR_CORRUPT; goto fail; }
                        offs64[row_cur + i] = (int64_t)write_off;
                        if (slen > 0) {
                            memcpy(data + write_off, vsrc + pos, slen);
                            write_off += slen;
                            pos += slen;
                        }
                    }
                } else {
                    for (int32_t i = 0; i < nv; i++) {
                        if (vlen - pos < 4u) { rc = PQ_ERR_CORRUPT; goto fail; }
                        uint32_t slen = read_le32(vsrc + pos);
                        pos += 4u;
                        if (slen > vlen - pos) { rc = PQ_ERR_CORRUPT; goto fail; }
                        if (write_off + slen > (size_t)INT32_MAX) { rc = PQ_ERR_OVERFLOW; goto fail; }
                        offs32[row_cur + i] = (int32_t)write_off;
                        if (slen > 0) {
                            memcpy(data + write_off, vsrc + pos, slen);
                            write_off += slen;
                            pos += slen;
                        }
                    }
                }
            } else {
                for (int32_t i = 0; i < nv; i++) {
                    if (job->is_large) offs64[row_cur + i] = (int64_t)write_off;
                    else offs32[row_cur + i] = (int32_t)write_off;
                    if (((page_val[i >> 3] >> (i & 7)) & 1u) == 0u) continue;
                    if (vlen - pos < 4u) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
                    uint32_t slen = read_le32(vsrc + pos);
                    pos += 4u;
                    if (slen > vlen - pos) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
                    if (!job->is_large && write_off + slen > (size_t)INT32_MAX) {
                        free(page_val);
                        rc = PQ_ERR_OVERFLOW;
                        goto fail;
                    }
                    if (slen > 0) {
                        memcpy(data + write_off, vsrc + pos, slen);
                        write_off += slen;
                        pos += slen;
                    }
                }
            }
        } else if (pt->encoding == PQ_ENC_RLE_DICTIONARY || pt->encoding == PQ_ENC_PLAIN_DICTIONARY) {
            if (pt->dict_idx < 0) { free(page_val); rc = PQ_ERR_CORRUPT; goto fail; }
            const DictTable *dt = &ctx->dicts[pt->dict_idx];
            int32_t num_present = nv - page_nulls;
            if (num_present > dict_idx_cap) {
                uint32_t *nb = (uint32_t *)realloc(dict_idx_buf, (size_t)num_present * sizeof(uint32_t));
                if (!nb) { free(page_val); rc = PQ_ERR_OOM; goto fail; }
                dict_idx_buf = nb;
                dict_idx_cap = num_present;
            }
            rc = decode_rle_indices(vsrc, vlen, num_present, dt->num_values, dict_idx_buf);
            if (rc != PQ_OK) { free(page_val); goto fail; }

            size_t page_utf8 = 0;
            for (int32_t i = 0; i < num_present; i++) page_utf8 += dt->str_lens[dict_idx_buf[i]];
            if (!job->is_large && write_off + page_utf8 > (size_t)INT32_MAX) {
                free(page_val);
                rc = PQ_ERR_OVERFLOW;
                goto fail;
            }
            if (ensure_chunk_data_cap(&data, &data_cap, write_off, page_utf8) != PQ_OK) {
                free(page_val);
                rc = PQ_ERR_OOM;
                goto fail;
            }

            int32_t pidx = 0;
            for (int32_t i = 0; i < nv; i++) {
                if (job->is_large) offs64[row_cur + i] = (int64_t)write_off;
                else offs32[row_cur + i] = (int32_t)write_off;
                if (page_val != NULL && ((page_val[i >> 3] >> (i & 7)) & 1u) == 0u) continue;
                uint32_t di = dict_idx_buf[pidx++];
                uint32_t slen = dt->str_lens[di];
                if (slen > 0) {
                    memcpy(data + write_off, dt->buf + dt->str_offs[di], slen);
                    write_off += slen;
                }
            }
        } else {
            free(page_val);
            rc = PQ_ERR_UNSUPPORTED;
            goto fail;
        }

        free(page_val);
        row_cur += nv;
    }

    if (job->is_large) offs64[job->num_rows] = (int64_t)write_off;
    else offs32[job->num_rows] = (int32_t)write_off;

    free(dict_idx_buf);
    out->total_bytes = (int64_t)write_off;
    out->null_count = total_nulls;
    out->data = data;
    out->offsets = offsets;
    out->validity = validity;
    return PQ_OK;

fail:
    free(dict_idx_buf);
    free(data);
    free(offsets);
    free(validity);
    return rc;
}

static void *chunk_worker(void *arg) {
    WorkerCtx *ctx = (WorkerCtx *)arg;
    size_t cap = ctx->max_uncomp_size ? ctx->max_uncomp_size : 1u;
    uint8_t *scratch = (uint8_t *)malloc(cap);
    if (!scratch) {
        int32_t expected = PQ_OK;
        __atomic_compare_exchange_n(&ctx->error_code, &expected, PQ_ERR_OOM, 0,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_ACQUIRE) != PQ_OK) break;
        int32_t j = __atomic_fetch_add(&ctx->next_job, 1, __ATOMIC_RELAXED);
        if (j >= ctx->num_jobs) break;
        int rc = decode_chunk_job(ctx, j, scratch);
        if (rc != PQ_OK) {
            int32_t expected = PQ_OK;
            __atomic_compare_exchange_n(&ctx->error_code, &expected, rc, 0,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            break;
        }
    }

    free(scratch);
    return NULL;
}

/* ---------------------- Public C API ------------------------------------- */

void pq_result_free(ParquetReadResult *res) {
    if (!res) return;
    if (res->out_chunks) {
        for (int32_t i = 0; i < res->num_out_chunks; i++) {
            free(res->out_chunks[i].data);
            free(res->out_chunks[i].offsets);
            free(res->out_chunks[i].validity);
        }
        free(res->out_chunks);
    }
    free(res);
}

ParquetReadResult *pq_read_string_columns(
    const char *path,
    const ParquetChunkDesc *chunks,
    int32_t num_chunks,
    int32_t num_cols,
    int64_t num_rows,
    const int32_t *col_wants_large,
    int32_t num_threads
) {
    ParquetReadResult *res = (ParquetReadResult *)calloc(1, sizeof(ParquetReadResult));
    if (!res) return NULL;
    res->num_cols = num_cols;
    res->num_rows = num_rows;
    res->error_code = PQ_OK;

    if (num_cols <= 0 || num_chunks <= 0 || num_rows < 0) {
        res->error_code = PQ_ERR_UNSUPPORTED;
        return res;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { res->error_code = PQ_ERR_IO; return res; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        res->error_code = PQ_ERR_IO;
        return res;
    }
    size_t file_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) { res->error_code = PQ_ERR_IO; return res; }
    (void)posix_madvise(mapped, file_size, POSIX_MADV_WILLNEED);
    const uint8_t *file_base = (const uint8_t *)mapped;

    DictTable *dicts = NULL;
    int32_t num_dicts = 0;
    PageDesc *pages = NULL;
    int32_t num_pages = 0, pages_cap = 0;
    int32_t *col_page_counts = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *col_page_starts = (int32_t *)calloc((size_t)(num_cols + 1), sizeof(int32_t));
    int32_t *col_page_cur = (int32_t *)calloc((size_t)num_cols, sizeof(int32_t));
    int32_t *sorted_page_ids = NULL;
    ChunkJob *jobs = NULL;
    int32_t num_jobs = 0;
    size_t max_uncomp_size = 0;
    int32_t rc = PQ_OK;

    if (!col_page_counts || !col_page_starts || !col_page_cur) { rc = PQ_ERR_OOM; goto cleanup; }

    int32_t max_dicts = 0;
    for (int32_t i = 0; i < num_chunks; i++) if (chunks[i].has_dict) max_dicts++;
    if (max_dicts > 0) {
        dicts = (DictTable *)calloc((size_t)max_dicts, sizeof(DictTable));
        if (!dicts) { rc = PQ_ERR_OOM; goto cleanup; }
    }

    /* Phase 1: Serial Thrift PageHeader scan + DictionaryPage decode. */
    for (int32_t ci = 0; ci < num_chunks; ci++) {
        const ParquetChunkDesc *cd = &chunks[ci];
        if (cd->col_idx < 0 || cd->col_idx >= num_cols ||
            (cd->max_def_level != 0 && cd->max_def_level != 1) ||
            (cd->codec != PQ_CODEC_UNCOMPRESSED && cd->codec != PQ_CODEC_SNAPPY) ||
            cd->data_offset < 0 || cd->chunk_end < 0 || (size_t)cd->chunk_end > file_size ||
            cd->row_start < 0 || cd->num_values < 0 || cd->row_start + cd->num_values > num_rows) {
            rc = PQ_ERR_UNSUPPORTED;
            goto cleanup;
        }

        int32_t dict_idx = -1;
        if (cd->has_dict) {
            if (cd->dict_offset < 0 || cd->dict_offset >= cd->data_offset ||
                (size_t)cd->dict_offset >= file_size) {
                rc = PQ_ERR_CORRUPT;
                goto cleanup;
            }
            size_t dpos = (size_t)cd->dict_offset;
            ParsedPageHeader dh;
            if (parse_page_header(file_base, file_size, &dpos, &dh) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            if (dh.page_type != PQ_PAGE_DICTIONARY ||
                (dh.encoding != PQ_ENC_PLAIN && dh.encoding != PQ_ENC_PLAIN_DICTIONARY) ||
                dh.compressed_size < 0 || dh.uncompressed_size < 0 || dh.num_values < 0 ||
                dpos + (size_t)dh.compressed_size > file_size) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (dh.has_crc) {
                uint32_t actual = crc32_ieee(file_base + dpos, (size_t)dh.compressed_size);
                if ((int32_t)actual != dh.crc) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            }
            dict_idx = num_dicts++;
            DictTable *dt = &dicts[dict_idx];
            dt->num_values = dh.num_values;
            dt->buf = (uint8_t *)malloc(dh.uncompressed_size ? (size_t)dh.uncompressed_size : 1u);
            dt->str_offs = (uint32_t *)malloc((size_t)(dh.num_values ? dh.num_values : 1) * sizeof(uint32_t));
            dt->str_lens = (uint32_t *)malloc((size_t)(dh.num_values ? dh.num_values : 1) * sizeof(uint32_t));
            if (!dt->buf || !dt->str_offs || !dt->str_lens) { rc = PQ_ERR_OOM; goto cleanup; }

            if (cd->codec == PQ_CODEC_SNAPPY) {
                if (snappy_decompress(
                        file_base + dpos, (size_t)dh.compressed_size, dt->buf, (size_t)dh.uncompressed_size
                    ) != 0) {
                    rc = PQ_ERR_CORRUPT;
                    goto cleanup;
                }
            } else {
                if (dh.compressed_size != dh.uncompressed_size) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                if (dh.uncompressed_size > 0) memcpy(dt->buf, file_base + dpos, (size_t)dh.uncompressed_size);
            }

            size_t p = 0;
            size_t ulen = (size_t)dh.uncompressed_size;
            for (int32_t di = 0; di < dh.num_values; di++) {
                if (ulen - p < 4u) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                uint32_t slen = read_le32(dt->buf + p);
                p += 4u;
                if (slen > ulen - p) { rc = PQ_ERR_CORRUPT; goto cleanup; }
                dt->str_offs[di] = (uint32_t)p;
                dt->str_lens[di] = slen;
                p += slen;
            }
        }

        size_t cursor = (size_t)cd->data_offset;
        size_t chunk_end = (size_t)cd->chunk_end;
        int64_t values_seen = 0;
        while (values_seen < cd->num_values && cursor < chunk_end) {
            ParsedPageHeader ph;
            if (parse_page_header(file_base, chunk_end, &cursor, &ph) != 0) { rc = PQ_ERR_CORRUPT; goto cleanup; }
            if ((ph.page_type != PQ_PAGE_DATA && ph.page_type != PQ_PAGE_DATA_V2) ||
                (ph.encoding != PQ_ENC_PLAIN && ph.encoding != PQ_ENC_RLE_DICTIONARY &&
                 ph.encoding != PQ_ENC_PLAIN_DICTIONARY) ||
                ph.compressed_size < 0 || ph.uncompressed_size < 0 || ph.num_values < 0 ||
                cursor + (size_t)ph.compressed_size > chunk_end) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (ph.page_type == PQ_PAGE_DATA && cd->max_def_level == 1 && ph.def_encoding != PQ_ENC_RLE) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (ph.page_type == PQ_PAGE_DATA_V2 &&
                (ph.rep_len_v2 != 0 || ph.def_len_v2 < 0 || ph.num_nulls_v2 < 0)) {
                rc = PQ_ERR_UNSUPPORTED;
                goto cleanup;
            }
            if (num_pages == pages_cap) {
                int32_t ncap = pages_cap ? pages_cap * 2 : 512;
                PageDesc *np = (PageDesc *)realloc(pages, (size_t)ncap * sizeof(PageDesc));
                if (!np) { rc = PQ_ERR_OOM; goto cleanup; }
                pages = np;
                pages_cap = ncap;
            }
            PageDesc *pt = &pages[num_pages++];
            pt->col_idx = cd->col_idx;
            pt->dict_idx = dict_idx;
            pt->max_def_level = cd->max_def_level;
            pt->codec = cd->codec;
            pt->page_type = ph.page_type;
            pt->encoding = ph.encoding;
            pt->def_encoding = ph.def_encoding;
            pt->num_values = ph.num_values;
            pt->num_nulls_v2 = ph.num_nulls_v2;
            pt->def_len_v2 = ph.def_len_v2;
            pt->rep_len_v2 = ph.rep_len_v2;
            pt->is_compressed = ph.is_compressed;
            pt->has_crc = ph.has_crc;
            pt->crc = ph.crc;
            pt->file_off = cursor;
            pt->compressed_size = (size_t)ph.compressed_size;
            pt->uncompressed_size = (size_t)ph.uncompressed_size;
            if ((size_t)ph.uncompressed_size > max_uncomp_size) max_uncomp_size = (size_t)ph.uncompressed_size;
            col_page_counts[cd->col_idx]++;

            cursor += (size_t)ph.compressed_size;
            values_seen += ph.num_values;
        }
        if (values_seen != cd->num_values) { rc = PQ_ERR_CORRUPT; goto cleanup; }
    }

    if (num_pages == 0) { rc = PQ_ERR_UNSUPPORTED; goto cleanup; }

    /* Group page indices per column preserving ascending row order. */
    col_page_starts[0] = 0;
    for (int32_t c = 0; c < num_cols; c++) {
        col_page_starts[c + 1] = col_page_starts[c] + col_page_counts[c];
        col_page_cur[c] = col_page_starts[c];
    }
    sorted_page_ids = (int32_t *)malloc((size_t)num_pages * sizeof(int32_t));
    if (!sorted_page_ids) { rc = PQ_ERR_OOM; goto cleanup; }
    for (int32_t p = 0; p < num_pages; p++) {
        int32_t c = pages[p].col_idx;
        sorted_page_ids[col_page_cur[c]++] = p;
    }

    /* Partition each column's pages into balanced contiguous ChunkJobs (<= workers chunks per column). */
    int32_t workers = num_threads > 0 ? num_threads : 1;
    if (workers > 64) workers = 64;
    int32_t max_jobs = 0;
    for (int32_t c = 0; c < num_cols; c++) {
        int32_t k = col_page_counts[c] < workers ? col_page_counts[c] : workers;
        if (k > 0) max_jobs += k;
    }
    jobs = (ChunkJob *)calloc((size_t)(max_jobs ? max_jobs : 1), sizeof(ChunkJob));
    if (!jobs) { rc = PQ_ERR_OOM; goto cleanup; }

    for (int32_t c = 0; c < num_cols; c++) {
        int32_t p_start = col_page_starts[c];
        int32_t p_end = col_page_starts[c + 1];
        int32_t p_cnt = p_end - p_start;
        if (p_cnt == 0) continue;
        int32_t k = p_cnt < workers ? p_cnt : workers;
        size_t col_bytes = 0;
        for (int32_t i = p_start; i < p_end; i++) col_bytes += pages[sorted_page_ids[i]].uncompressed_size;
        size_t target = (col_bytes + (size_t)k - 1u) / (size_t)k;

        int32_t cur = p_start;
        for (int32_t s = 0; s < k && cur < p_end; s++) {
            int32_t begin = cur;
            int64_t rows = 0;
            size_t bytes = 0;
            int32_t rem_slices = k - s - 1;
            while (cur < p_end) {
                const PageDesc *pt = &pages[sorted_page_ids[cur]];
                rows += pt->num_values;
                bytes += pt->uncompressed_size;
                cur++;
                if (rem_slices > 0 && bytes >= target && (p_end - cur) >= rem_slices) break;
            }
            if (s == k - 1) {
                while (cur < p_end) {
                    const PageDesc *pt = &pages[sorted_page_ids[cur]];
                    rows += pt->num_values;
                    bytes += pt->uncompressed_size;
                    cur++;
                }
            }
            ChunkJob *jb = &jobs[num_jobs++];
            jb->col_idx = c;
            jb->is_large = col_wants_large[c] ? 1 : 0;
            jb->page_begin = begin;
            jb->page_end = cur;
            jb->num_rows = rows;
            jb->est_bytes = bytes;
        }
    }

    res->num_out_chunks = num_jobs;
    res->out_chunks = (ParquetOutChunk *)calloc((size_t)num_jobs, sizeof(ParquetOutChunk));
    if (!res->out_chunks) { rc = PQ_ERR_OOM; goto cleanup; }

    /* Phase 2: Single-pass parallel pthread decode directly into Arrow chunk buffers. */
    if (workers > num_jobs) workers = num_jobs;
    WorkerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.file_base = file_base;
    ctx.pages = pages;
    ctx.sorted_page_ids = sorted_page_ids;
    ctx.dicts = dicts;
    ctx.jobs = jobs;
    ctx.num_jobs = num_jobs;
    ctx.max_uncomp_size = max_uncomp_size;
    ctx.out_chunks = res->out_chunks;
    ctx.next_job = 0;
    ctx.error_code = PQ_OK;

    if (workers == 1) {
        chunk_worker(&ctx);
    } else {
        pthread_t tids[64];
        int32_t spawned = 0;
        for (int32_t w = 0; w < workers - 1; w++) {
            if (pthread_create(&tids[spawned], NULL, chunk_worker, &ctx) == 0) spawned++;
        }
        chunk_worker(&ctx);
        for (int32_t w = 0; w < spawned; w++) pthread_join(tids[w], NULL);
    }

    if (ctx.error_code != PQ_OK) {
        rc = ctx.error_code;
        goto cleanup;
    }

cleanup:
    free(jobs);
    free(sorted_page_ids);
    free(col_page_counts);
    free(col_page_starts);
    free(col_page_cur);
    free(pages);
    if (dicts) {
        for (int32_t d = 0; d < num_dicts; d++) {
            free(dicts[d].buf);
            free(dicts[d].str_offs);
            free(dicts[d].str_lens);
        }
        free(dicts);
    }
    munmap(mapped, file_size);

    if (rc != PQ_OK) {
        if (res->out_chunks) {
            for (int32_t i = 0; i < res->num_out_chunks; i++) {
                free(res->out_chunks[i].data);
                free(res->out_chunks[i].offsets);
                free(res->out_chunks[i].validity);
            }
            free(res->out_chunks);
            res->out_chunks = NULL;
        }
        res->num_out_chunks = 0;
        res->error_code = rc;
    }
    return res;
}
