/*
 * Parquet Thrift Compact Protocol PageHeader parser and IEEE CRC-32 checksum.
 * Compiled separately at -O0 in parallel with parquet_reader.c to cut cold compile latency.
 */
#include "parquet_thrift.h"
#include <pthread.h>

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

uint32_t pq_crc32_ieee(const uint8_t *buf, size_t len) {
    pthread_once(&crc32_once, crc32_init_table);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = crc32_table[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline int32_t zigzag_i32(uint64_t n) {
    return (int32_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static inline int16_t zigzag_i16(uint64_t n) {
    return (int16_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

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

int pq_parse_page_header(const uint8_t *buf, size_t len, size_t *pos, ParsedPageHeader *h) {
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
