/*
 * Internal shared helpers for bpe_chat_render.c and bpe_chat_encode.c.
 */
#ifndef HALO_BPE_CHAT_INTERNAL_H
#define HALO_BPE_CHAT_INTERNAL_H

#include "bpe_types.h"

static inline int arrow_bit_is_valid(const uint8_t *bitmap, int64_t idx) {
    if (!bitmap) return 1;
    return (bitmap[idx >> 3] >> (idx & 7)) & 1;
}

static inline int64_t arrow_read_offset(const void *offs, int32_t is_large, int64_t idx) {
    return is_large ? ((const int64_t *)offs)[idx] : (int64_t)((const int32_t *)offs)[idx];
}

static inline int chat_buf_reserve(uint8_t **buf, size_t *cap, size_t len, size_t extra) {
    if (extra <= *cap - len) return 0;
    size_t need = len + extra;
    if (need < len) return -1;
    size_t new_cap = *cap ? *cap : 4096u;
    while (new_cap < need) {
        if (new_cap > (SIZE_MAX >> 1)) {
            new_cap = need;
            break;
        }
        new_cap <<= 1;
    }
    uint8_t *p = (uint8_t *)realloc(*buf, new_cap);
    if (!p) return -1;
    *buf = p;
    *cap = new_cap;
    return 0;
}

static inline int chat_buf_append(uint8_t **buf, size_t *cap, size_t *len, const void *src, size_t n) {
    if (n == 0) return 0;
    if (chat_buf_reserve(buf, cap, *len, n) != 0) return -1;
    memcpy(*buf + *len, src, n);
    *len += n;
    return 0;
}


static inline int role_code(const uint8_t *p, size_t n) {
    if (!p) return 0;
    if (n == 4u && memcmp(p, "user", 4u) == 0) return 1;
    if (n == 9u && memcmp(p, "assistant", 9u) == 0) return 2;
    if (n == 6u && memcmp(p, "system", 6u) == 0) return 3;
    if (n == 9u && memcmp(p, "developer", 9u) == 0) return 4;
    return 0;
}


int bpe_chat_buf_append_spark_esc(uint8_t **buf, size_t *cap, size_t *len, const uint8_t *src, size_t n);

int32_t bpe_chat_render_one_row(
    const ChatArrowChunkDesc *ch,
    int64_t local,
    const ChatRenderTemplateParams *P,
    uint8_t **buf_p,
    size_t *cap_p,
    size_t *w_p,
    uint8_t **tmp_buf_p,
    size_t *tmp_cap_p,
    uint8_t **tmp_buf2_p,
    size_t *tmp_cap2_p,
    uint8_t *out_flag
);

#endif
