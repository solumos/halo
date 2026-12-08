/*
 * Snappy raw block decompressor and RLE / Bit-Packed hybrid level and dictionary index decoders
 * for the parallel C99 Parquet reader.
 */
#include "parquet_thrift.h"

#include <pthread.h>

static uint32_t crc32_sb8[8][256];
static pthread_once_t crc32_once = PTHREAD_ONCE_INIT;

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

/* ---------------------- Fast Raw Snappy Decompressor --------------------- */

#ifdef __GNUC__
static __attribute__((noinline)) void pq_snappy_copy_slow(uint8_t *out, size_t off, size_t clen) {
#else
static void pq_snappy_copy_slow(uint8_t *out, size_t off, size_t clen) {
#endif
    if (off >= clen) {
        memcpy(out, out - off, clen);
    } else if (off == 1u) {
        memset(out, out[-1], clen);
    } else {
        const uint8_t *src_p = out - off;
        for (size_t k = 0; k < clen; k++) out[k] = src_p[k];
    }
}

int pq_snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len) {
    size_t sp = 0;
    uint32_t declared = 0;
    if (read_varint_u32(src, src_len, &sp, &declared) != 0) return -1;
    if ((size_t)declared != expected_len) return -1;

    uint8_t *out = dst;
    uint8_t *out_end = dst + expected_len;
    const uint8_t *in = src + sp;
    const uint8_t *in_end = src + src_len;

    /* Fast padded loop: avoids per-tag bounds checks while >= 65 input (1 tag + 64 payload) and >= 64 output remain. */
    while ((size_t)(in_end - in) >= 65u && (size_t)(out_end - out) >= 64u) {
        uint8_t tag = *in++;
        uint8_t t = tag & 3u;
        if (t == 0u) {
            size_t lit = (size_t)(tag >> 2);
            if (__builtin_expect(lit < 16u, 1)) {
                memcpy(out, in, 16);
                in += lit + 1u;
                out += lit + 1u;
                continue;
            }
            if (__builtin_expect(lit < 32u, 1)) {
                memcpy(out, in, 32);
                in += lit + 1u;
                out += lit + 1u;
                continue;
            }
            if (__builtin_expect(lit < 60u, 1)) {
                memcpy(out, in, 32);
                memcpy(out + 32, in + 32, 32);
                in += lit + 1u;
                out += lit + 1u;
                continue;
            }
            size_t extra = lit - 59u;
            size_t m1 = 0;
            for (size_t k = 0; k < extra; k++) m1 |= (size_t)in[k] << (8u * k);
            in += extra;
            if (m1 >= (size_t)(in_end - in) || m1 >= (size_t)(out_end - out)) return -1;
            lit = m1 + 1u;
            memcpy(out, in, lit);
            in += lit;
            out += lit;
        } else if (t == 1u) {
            size_t clen = (size_t)((tag >> 2) & 7u) + 4u;
            size_t off = ((size_t)(tag & 0xE0u) << 3) | (size_t)(*in++);
            if (__builtin_expect(off >= 16u && off <= (size_t)(out - dst), 1)) {
                memcpy(out, out - off, 16);
                out += clen;
                continue;
            }
            if (__builtin_expect(off >= 8u && off <= (size_t)(out - dst), 1)) {
                memcpy(out, out - off, 8);
                memcpy(out + 8, out + 8 - off, 8);
                out += clen;
                continue;
            }
            if (off == 0 || off > (size_t)(out - dst)) return -1;
            pq_snappy_copy_slow(out, off, clen);
            out += clen;
        } else {
            size_t clen = (size_t)(tag >> 2) + 1u;
            size_t off;
            if (__builtin_expect(t == 2u, 1)) {
                off = (size_t)read_le16(in);
                in += 2;
            } else {
                off = (size_t)read_le32(in);
                in += 4;
            }
            if (__builtin_expect(clen <= 16u && off >= 16u && off <= (size_t)(out - dst), 1)) {
                memcpy(out, out - off, 16);
                out += clen;
                continue;
            }
            if (__builtin_expect(clen <= 8u && off >= 8u && off <= (size_t)(out - dst), 1)) {
                memcpy(out, out - off, 8);
                out += clen;
                continue;
            }
            if (__builtin_expect(clen <= 32u && off >= 16u && off <= (size_t)(out - dst), 1)) {
                if (off >= 32u) {
                    memcpy(out, out - off, 32);
                } else {
                    memcpy(out, out - off, 16);
                    memcpy(out + 16, out + 16 - off, 16);
                }
                out += clen;
                continue;
            }
            if (__builtin_expect(clen <= 64u && off >= 32u && off <= (size_t)(out - dst), 1)) {
                memcpy(out, out - off, 32);
                memcpy(out + 32, out + 32 - off, 32);
                out += clen;
                continue;
            }
            if (off == 0 || off > (size_t)(out - dst) || clen > (size_t)(out_end - out)) return -1;
            pq_snappy_copy_slow(out, off, clen);
            out += clen;
        }
    }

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
                if (m1 >= (size_t)(in_end - in) || m1 >= (size_t)(out_end - out)) return -1;
                lit = m1 + 1u;
            }
            size_t in_rem = (size_t)(in_end - in);
            size_t out_rem = (size_t)(out_end - out);
            if (lit > in_rem || lit > out_rem) return -1;
            memcpy(out, in, lit);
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
            pq_snappy_copy_slow(out, off, clen);
            out += clen;
        }
    }
    return (out == out_end) ? 0 : -1;
}
