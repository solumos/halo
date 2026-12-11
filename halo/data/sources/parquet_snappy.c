/*
 * Raw Snappy block decompressor for the parallel C99 Parquet reader and streaming BPE encoder.
 * Isolated into its own TU so it compiles quickly at -O2 (~60 ms on Zen 5) for peak Snappy throughput.
 */
#include "parquet_thrift.h"

static inline uint16_t snappy_read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t snappy_read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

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
                off = (size_t)snappy_read_le16(in);
                in += 2;
            } else {
                off = (size_t)snappy_read_le32(in);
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
                off = (size_t)snappy_read_le16(in);
                in += 2;
            } else {
                if ((size_t)(in_end - in) < 4u) return -1;
                clen = (size_t)(tag >> 2) + 1u;
                off = (size_t)snappy_read_le32(in);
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
