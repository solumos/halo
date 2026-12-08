/*
 * Multi-threaded C99 Arrow Meta Muse chat template renderer (compiled in parallel with bpe_pack_chat.c).
 */
#define _DEFAULT_SOURCE
#include <pthread.h>
#include "bpe_types.h"

/* ---------------------- Multi-Threaded Arrow Meta Muse Chat Renderer ------ */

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

static int chat_buf_append_spark_esc(uint8_t **buf, size_t *cap, size_t *len, const uint8_t *src, size_t n) {
    if (n == 0) return 0;
    const uint8_t *lt = (const uint8_t *)memchr(src, '<', n);
    if (!lt) return chat_buf_append(buf, cap, len, src, n);
    /* Worst-case expansion is 1.5x ("<|" -> "< |"), pre-reserve cleanly. */
    size_t max_out = n + (n >> 1) + 16u;
    if (max_out < n || chat_buf_reserve(buf, cap, *len, max_out) != 0) return -1;
    uint8_t *dst = *buf;
    size_t w = *len;
    const uint8_t *cur = src;
    const uint8_t *end = src + n;
    while (lt) {
        size_t pre = (size_t)(lt - cur);
        if (pre > 0) {
            memcpy(dst + w, cur, pre);
            w += pre;
        }
        size_t rem = (size_t)(end - lt);
        if (rem >= 2u && lt[1] == '|') {
            dst[w++] = '<';
            dst[w++] = ' ';
            dst[w++] = '|';
            cur = lt + 2u;
        } else if (rem >= 7u && memcmp(lt + 1u, "image>", 6u) == 0) {
            memcpy(dst + w, "< image>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else if (rem >= 7u && memcmp(lt + 1u, "video>", 6u) == 0) {
            memcpy(dst + w, "< video>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else if (rem >= 7u && memcmp(lt + 1u, "audio>", 6u) == 0) {
            memcpy(dst + w, "< audio>", 8u);
            w += 8u;
            cur = lt + 7u;
        } else {
            dst[w++] = '<';
            cur = lt + 1u;
        }
        lt = (cur < end) ? (const uint8_t *)memchr(cur, '<', (size_t)(end - cur)) : NULL;
    }
    if (cur < end) {
        size_t tail = (size_t)(end - cur);
        memcpy(dst + w, cur, tail);
        w += tail;
    }
    *len = w;
    return 0;
}

static int chat_has_non_ascii(const uint8_t *s, size_t n) {
    uint8_t hi = 0;
    for (size_t i = 0; i < n; i++) hi |= s[i];
    return (hi & 0x80u) != 0u;
}

static int chat_contains_ci_ascii(const uint8_t *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return 1;
    if (hlen < nlen) return 0;
    size_t last = hlen - nlen;
    for (size_t i = 0; i <= last; i++) {
        size_t j = 0;
        while (j < nlen) {
            uint8_t c = hay[i + j];
            if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + ('a' - 'A'));
            if (c != (uint8_t)needle[j]) break;
            j++;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static int chat_normalize_effort_words(uint8_t **buf, size_t *cap, size_t *len, const uint8_t *src, size_t n) {
    if (n < 16u) return chat_buf_append(buf, cap, len, src, n);
    size_t i = 0;
    while (i < n) {
        if (i + 16u <= n) {
            if (memcmp(src + i, "Reasoning effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "Reasoning strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "Reasoning Effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "Reasoning Strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "reasoning effort", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "reasoning strength", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
            if (memcmp(src + i, "REASONING EFFORT", 16u) == 0) {
                if (chat_buf_append(buf, cap, len, "REASONING STRENGTH", 18u) != 0) return -1;
                i += 16u;
                continue;
            }
        }
        if (chat_buf_reserve(buf, cap, *len, 1u) != 0) return -1;
        (*buf)[(*len)++] = src[i++];
    }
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

static int32_t chat_render_one_row(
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
) {
    static const char K_START_SYS[] = "<|start|>system<|message|>";
    static const char K_START_DEV[] = "<|start|>developer<|message|>";
    static const char K_START_USR[] = "<|start|>user<|message|>";
    static const char K_START_AST[] = "<|start|>assistant to=user<|message|>";
    static const char K_EOT[] = "<|eot|>";
    static const char K_ADD_GEN[] = "<|start|>assistant";
    static const char K_DBL_NL[] = "\n\n";

    int64_t list_idx = ch->list_arr_offset + local;
    int64_t m0 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx);
    int64_t m1 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx + 1);
    int64_t n_msgs = m1 - m0;
    size_t row_start = *w_p;
    *out_flag = 0u;

    /* Compute turn flag before system_prompt folding (matches _render_chat_worker_slice). */
    if (n_msgs > 0) {
        int64_t last_i = m1 - 1;
        int64_t r_idx = ch->role_arr_offset + last_i;
        if (arrow_bit_is_valid(ch->role_validity, r_idx)) {
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
            if (rs1 - rs0 == 9 && ch->role_data && memcmp(ch->role_data + rs0, "assistant", 9u) == 0) {
                *out_flag = 1u;
            }
        }
    }

    /* Virtual prepend of system_prompt if set and first message is not role=="system". */
    int prepend_sys = 0;
    if (P->system_prompt_len > 0) {
        if (n_msgs == 0) {
            prepend_sys = 1;
        } else {
            int64_t r_idx0 = ch->role_arr_offset + m0;
            if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) return -2;
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0 + 1);
            if (!(rs1 - rs0 == 6 && ch->role_data && memcmp(ch->role_data + rs0, "system", 6u) == 0)) {
                prepend_sys = 1;
            }
        }
    }

    if (P->mode == 1) {
        /* Muse Spark */
        int64_t rest_start = m0;
        int first_is_sys_dev = 0;
        const uint8_t *first_c = NULL;
        size_t first_c_len = 0;
        if (prepend_sys) {
            first_is_sys_dev = 1;
            first_c = P->system_prompt;
            first_c_len = P->system_prompt_len;
        } else if (n_msgs > 0) {
            int64_t r_idx0 = ch->role_arr_offset + m0;
            if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) return -2;
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx0 + 1);
            int rc0 = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
            if (rc0 == 3 || rc0 == 4) {
                first_is_sys_dev = 1;
                int64_t c_idx0 = ch->content_arr_offset + m0;
                if (arrow_bit_is_valid(ch->content_validity, c_idx0)) {
                    int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx0);
                    int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx0 + 1);
                    if (cs1 > cs0 && ch->content_data) {
                        first_c = ch->content_data + cs0;
                        first_c_len = (size_t)(cs1 - cs0);
                    }
                }
                rest_start = m0 + 1;
            }
        }

        if (first_is_sys_dev) {
            if (first_c_len > 0 && chat_has_non_ascii(first_c, first_c_len)) return -2;
            size_t tmp_len = 0;
            size_t norm_len = 0;
            if (first_c_len > 0) {
                if (chat_buf_append_spark_esc(tmp_buf_p, tmp_cap_p, &tmp_len, first_c, first_c_len) != 0) return -1;
                if (chat_normalize_effort_words(tmp_buf2_p, tmp_cap2_p, &norm_len, *tmp_buf_p, tmp_len) != 0) return -1;
                const uint8_t *inst = *tmp_buf2_p;
                size_t inst_len = norm_len;
                if (chat_buf_append(buf_p, cap_p, w_p, P->bos, P->bos_len) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, P->prefix_joined, P->prefix_joined_len) != 0) {
                    return -1;
                }
                if (inst_len > 0) {
                    if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                        chat_buf_append(buf_p, cap_p, w_p, inst, inst_len) != 0) {
                        return -1;
                    }
                }
                if (!chat_contains_ci_ascii(inst, inst_len, "reasoning strength:", 19u)) {
                    if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                        chat_buf_append(buf_p, cap_p, w_p, P->rs_line, P->rs_line_len) != 0) {
                        return -1;
                    }
                }
                if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, P->sys_meta, P->sys_meta_len) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                    return -1;
                }
            } else {
                if (chat_buf_append(buf_p, cap_p, w_p, P->default_sys_block, P->default_sys_block_len) != 0) return -1;
            }
        } else {
            if (chat_buf_append(buf_p, cap_p, w_p, P->default_sys_block, P->default_sys_block_len) != 0) return -1;
        }

        for (int64_t m = rest_start; m < m1; m++) {
            int64_t r_idx = ch->role_arr_offset + m;
            if (!arrow_bit_is_valid(ch->role_validity, r_idx)) return -2;
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
            int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
            if (rc == 0) return -2;
            const char *hdr;
            size_t hdr_len;
            if (rc == 1) {
                hdr = K_START_USR;
                hdr_len = sizeof(K_START_USR) - 1u;
            } else if (rc == 2) {
                hdr = K_START_AST;
                hdr_len = sizeof(K_START_AST) - 1u;
            } else if (rc == 3) {
                hdr = K_START_SYS;
                hdr_len = sizeof(K_START_SYS) - 1u;
            } else {
                hdr = K_START_DEV;
                hdr_len = sizeof(K_START_DEV) - 1u;
            }
            if (chat_buf_append(buf_p, cap_p, w_p, hdr, hdr_len) != 0) return -1;
            int64_t c_idx = ch->content_arr_offset + m;
            if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                if (cs1 > cs0 && ch->content_data &&
                    chat_buf_append_spark_esc(buf_p, cap_p, w_p, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                    return -1;
                }
            }
            if (chat_buf_append(buf_p, cap_p, w_p, K_EOT, sizeof(K_EOT) - 1u) != 0) return -1;
        }
    } else {
        /* Muse Glimmer (mode == 2) */
        int has_system = prepend_sys;
        if (!has_system) {
            for (int64_t m = m0; m < m1; m++) {
                int64_t r_idx = ch->role_arr_offset + m;
                if (!arrow_bit_is_valid(ch->role_validity, r_idx)) return -2;
                int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                if (rs1 - rs0 == 6 && ch->role_data && memcmp(ch->role_data + rs0, "system", 6u) == 0) {
                    has_system = 1;
                    break;
                }
            }
        }
        if (has_system) {
            if (chat_buf_append(buf_p, cap_p, w_p, P->bos, P->bos_len) != 0) return -1;
        } else {
            if (chat_buf_append(buf_p, cap_p, w_p, P->default_sys_block, P->default_sys_block_len) != 0) return -1;
        }
        if (prepend_sys) {
            if (chat_has_non_ascii(P->system_prompt, P->system_prompt_len)) return -2;
            size_t tmp_len = 0;
            if (chat_normalize_effort_words(tmp_buf_p, tmp_cap_p, &tmp_len, P->system_prompt, P->system_prompt_len) != 0) {
                return -1;
            }
            if (chat_buf_append(buf_p, cap_p, w_p, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                chat_buf_append(buf_p, cap_p, w_p, *tmp_buf_p, tmp_len) != 0) {
                return -1;
            }
            if (!chat_contains_ci_ascii(*tmp_buf_p, tmp_len, "reasoning strength", 18u)) {
                if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, P->rs_line, P->rs_line_len) != 0) {
                    return -1;
                }
            }
            if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                chat_buf_append(buf_p, cap_p, w_p, P->sys_meta, P->sys_meta_len) != 0 ||
                chat_buf_append(buf_p, cap_p, w_p, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                return -1;
            }
        }

        for (int64_t m = m0; m < m1; m++) {
            int64_t r_idx = ch->role_arr_offset + m;
            if (!arrow_bit_is_valid(ch->role_validity, r_idx)) return -2;
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
            int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
            if (rc == 1 || rc == 2) {
                const char *hdr = (rc == 1) ? K_START_USR : K_START_AST;
                size_t hdr_len = (rc == 1) ? (sizeof(K_START_USR) - 1u) : (sizeof(K_START_AST) - 1u);
                if (chat_buf_append(buf_p, cap_p, w_p, hdr, hdr_len) != 0) return -1;
                int64_t c_idx = ch->content_arr_offset + m;
                if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                    int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                    int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                    if (cs1 > cs0 && ch->content_data &&
                        chat_buf_append(buf_p, cap_p, w_p, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                        return -1;
                    }
                }
                if (chat_buf_append(buf_p, cap_p, w_p, K_EOT, sizeof(K_EOT) - 1u) != 0) return -1;
            } else if (rc == 3) {
                int64_t c_idx = ch->content_arr_offset + m;
                const uint8_t *cp = NULL;
                size_t clen = 0;
                if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                    int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                    int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                    if (cs1 > cs0 && ch->content_data) {
                        cp = ch->content_data + cs0;
                        clen = (size_t)(cs1 - cs0);
                    }
                }
                if (clen > 0 && chat_has_non_ascii(cp, clen)) return -2;
                size_t tmp_len = 0;
                if (clen > 0 && chat_normalize_effort_words(tmp_buf_p, tmp_cap_p, &tmp_len, cp, clen) != 0) return -1;
                if (chat_buf_append(buf_p, cap_p, w_p, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, *tmp_buf_p, tmp_len) != 0) {
                    return -1;
                }
                if (!chat_contains_ci_ascii(*tmp_buf_p, tmp_len, "reasoning strength", 18u)) {
                    if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                        chat_buf_append(buf_p, cap_p, w_p, P->rs_line, P->rs_line_len) != 0) {
                        return -1;
                    }
                }
                if (chat_buf_append(buf_p, cap_p, w_p, K_DBL_NL, 2u) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, P->sys_meta, P->sys_meta_len) != 0 ||
                    chat_buf_append(buf_p, cap_p, w_p, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                    return -1;
                }
            } else {
                return -2;
            }
        }
    }

    if (P->add_generation_prompt) {
        if (chat_buf_append(buf_p, cap_p, w_p, K_ADD_GEN, sizeof(K_ADD_GEN) - 1u) != 0) return -1;
    }

    if (P->strip_bos_len > 0 && (*w_p - row_start) >= P->strip_bos_len &&
        memcmp(*buf_p + row_start, P->strip_bos, P->strip_bos_len) == 0) {
        size_t rem_row = (*w_p - row_start) - P->strip_bos_len;
        if (rem_row > 0) memmove(*buf_p + row_start, *buf_p + row_start + P->strip_bos_len, rem_row);
        *w_p -= P->strip_bos_len;
    }
    return 0;
}

typedef struct {
    const ChatArrowChunkDesc *in_chunks;
    int32_t num_in_chunks;
    const ChatRenderTemplateParams *params;
    int32_t start_chunk;
    int64_t start_local;
    int64_t num_rows;
    ChatRenderOutChunk out;
    int32_t status;
} ChatRenderTask;

static void *chat_render_worker(void *arg) {
    ChatRenderTask *t = (ChatRenderTask *)arg;
    const ChatRenderTemplateParams *P = t->params;
    int64_t n_rows = t->num_rows;
    if (n_rows <= 0) {
        t->status = 0;
        return NULL;
    }

    int64_t *offs = (int64_t *)malloc((size_t)(n_rows + 1) * sizeof(int64_t));
    uint8_t *flags = (uint8_t *)calloc((size_t)n_rows, 1u);
    size_t cap = (size_t)n_rows * 512u + 4096u;
    if (cap < 4096u) cap = 4096u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    uint8_t *tmp_buf = NULL;
    size_t tmp_cap = 0;
    uint8_t *tmp_buf2 = NULL;
    size_t tmp_cap2 = 0;
    if (!offs || !flags || !buf) {
        free(offs);
        free(flags);
        free(buf);
        t->status = -1;
        return NULL;
    }

    size_t w = 0;
    offs[0] = 0;
    int32_t c = t->start_chunk;
    int64_t local = t->start_local;
    int64_t out_r = 0;
    int32_t status = 0;

    while (out_r < n_rows && c < t->num_in_chunks) {
        const ChatArrowChunkDesc *ch = &t->in_chunks[c];
        int64_t avail = ch->num_rows - local;
        if (avail <= 0) {
            c++;
            local = 0;
            continue;
        }
        int64_t take = n_rows - out_r;
        if (avail < take) take = avail;

        for (int64_t k = 0; k < take; k++, local++, out_r++) {
            uint8_t flag_val = 0u;
            status = chat_render_one_row(
                ch, local, P, &buf, &cap, &w, &tmp_buf, &tmp_cap, &tmp_buf2, &tmp_cap2, &flag_val
            );
            if (status != 0) goto done;
            flags[out_r] = flag_val;
            offs[out_r + 1] = (int64_t)w;
        }
        if (local >= ch->num_rows) {
            c++;
            local = 0;
        }
    }

done:
    free(tmp_buf);
    free(tmp_buf2);
    if (status != 0) {
        free(offs);
        free(flags);
        free(buf);
        t->status = status;
        return NULL;
    }
    t->out.data = buf;
    t->out.offsets = offs;
    t->out.flags = flags;
    t->out.num_rows = out_r;
    t->out.total_bytes = (int64_t)w;
    t->status = 0;
    return NULL;
}

void bpe_chat_render_result_free(ChatRenderResult *res) {
    if (!res) return;
    if (res->chunks) {
        for (int32_t i = 0; i < res->num_out_chunks; i++) {
            free(res->chunks[i].data);
            free(res->chunks[i].offsets);
            free(res->chunks[i].flags);
        }
        free(res->chunks);
    }
    free(res);
}

ChatRenderResult *bpe_render_muse_chat_arrow(
    const ChatArrowChunkDesc *in_chunks,
    int32_t num_in_chunks,
    const ChatRenderTemplateParams *params,
    int32_t num_threads
) {
    if (!params || (params->mode != 1 && params->mode != 2) || num_in_chunks < 0) return NULL;
    ChatRenderResult *res = (ChatRenderResult *)calloc(1, sizeof(ChatRenderResult));
    if (!res) return NULL;

    int64_t total_rows = 0;
    for (int32_t c = 0; c < num_in_chunks; c++) total_rows += in_chunks[c].num_rows;
    if (total_rows <= 0) {
        res->status = 0;
        return res;
    }

    int32_t threads = (num_threads > 1) ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (total_rows < 256) threads = 1;
    if ((int64_t)threads > total_rows) threads = (int32_t)total_rows;

    ChatRenderTask tasks[16];
    pthread_t tids[16];
    memset(tasks, 0, sizeof(tasks));

    int32_t cur_c = 0;
    int64_t cur_local = 0;
    for (int32_t t = 0; t < threads; t++) {
        int64_t r0 = (total_rows * (int64_t)t) / (int64_t)threads;
        int64_t r1 = (total_rows * (int64_t)(t + 1)) / (int64_t)threads;
        while (cur_c < num_in_chunks && cur_local >= in_chunks[cur_c].num_rows) {
            cur_c++;
            cur_local = 0;
        }
        tasks[t].in_chunks = in_chunks;
        tasks[t].num_in_chunks = num_in_chunks;
        tasks[t].params = params;
        tasks[t].start_chunk = cur_c;
        tasks[t].start_local = cur_local;
        tasks[t].num_rows = r1 - r0;

        int64_t rem = r1 - r0;
        while (rem > 0 && cur_c < num_in_chunks) {
            int64_t avail = in_chunks[cur_c].num_rows - cur_local;
            if (avail <= 0) {
                cur_c++;
                cur_local = 0;
                continue;
            }
            int64_t take = (rem < avail) ? rem : avail;
            cur_local += take;
            rem -= take;
            if (cur_local >= in_chunks[cur_c].num_rows) {
                cur_c++;
                cur_local = 0;
            }
        }
    }

    if (threads == 1) {
        chat_render_worker(&tasks[0]);
    } else {
        int32_t spawned = 0;
        for (int32_t t = 1; t < threads; t++) {
            if (pthread_create(&tids[spawned], NULL, chat_render_worker, &tasks[t]) == 0) spawned++;
            else chat_render_worker(&tasks[t]);
        }
        chat_render_worker(&tasks[0]);
        for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    }

    int32_t fail_status = 0;
    for (int32_t t = 0; t < threads; t++) {
        if (tasks[t].status != 0 && fail_status == 0) fail_status = tasks[t].status;
    }
    if (fail_status != 0) {
        for (int32_t t = 0; t < threads; t++) {
            free(tasks[t].out.data);
            free(tasks[t].out.offsets);
            free(tasks[t].out.flags);
        }
        res->status = fail_status;
        return res;
    }

    res->chunks = (ChatRenderOutChunk *)calloc((size_t)threads, sizeof(ChatRenderOutChunk));
    if (!res->chunks) {
        for (int32_t t = 0; t < threads; t++) {
            free(tasks[t].out.data);
            free(tasks[t].out.offsets);
            free(tasks[t].out.flags);
        }
        res->status = -1;
        return res;
    }
    res->num_out_chunks = threads;
    for (int32_t t = 0; t < threads; t++) res->chunks[t] = tasks[t].out;
    res->status = 0;
    return res;
}

/* ---------------- Fused Direct C99 Arrow-Chat -> Token-IDs --------------- */

#define CHAT_ENCODE_TILE_ROWS 1024

typedef struct {
    int32_t start_chunk;
    int64_t start_local;
    int64_t num_rows;
} ChatEncodeTileSpec;

typedef struct {
    IdVec def_sys;
    IdVec hdr_usr;
    IdVec hdr_ast;
    IdVec eot;
    IdVec add_gen;
    int   enabled;
} PreencodedMuseTokens;

static void preencoded_muse_free(PreencodedMuseTokens *pm) {
    free(pm->def_sys.data);
    free(pm->hdr_usr.data);
    free(pm->hdr_ast.data);
    free(pm->eot.data);
    free(pm->add_gen.data);
    memset(pm, 0, sizeof(*pm));
}

static int preencode_muse_slice(
    const BpeChatEncodeOps *ops, const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *src, size_t len, int32_t base_flags, IdVec *dst
) {
    int hit_fb = 0;
    if (len == 0u) return 0;
    if (ops->encode_span(m, cache, src, len, -1, base_flags, dst, &hit_fb) != 0) return -1;
    return hit_fb ? 1 : 0;
}

static int preencode_muse_init(
    const ChatRenderTemplateParams *P, const BpeChatEncodeOps *ops, const BpeModel *m,
    int32_t encode_flags, PreencodedMuseTokens *pm
) {
    memset(pm, 0, sizeof(*pm));
    if ((encode_flags & BPE_FLAG_CHAT_PREENCODE) == 0 || (encode_flags & BPE_FLAG_NO_INLINE_ADDED) != 0) return 0;
    if (P->system_prompt_len > 0 || P->default_sys_block_len < 7u) return 0;
    if (memcmp(P->default_sys_block + P->default_sys_block_len - 7u, "<|eot|>", 7u) != 0) return 0;
    if (P->strip_bos_len > 0 && P->default_sys_block_len < P->strip_bos_len) return 0;

    const uint8_t *def_ptr = P->default_sys_block;
    size_t def_len = P->default_sys_block_len;
    if (P->strip_bos_len > 0 && memcmp(def_ptr, P->strip_bos, P->strip_bos_len) == 0) {
        def_ptr += P->strip_bos_len;
        def_len -= P->strip_bos_len;
    }

    BpeWorkerCache *cache = ops->cache_create();
    if (!cache) return -1;
    int32_t base_flags = encode_flags & ~BPE_FLAG_CHAT_PREENCODE;

    static const uint8_t K_USR[] = "<|start|>user<|message|>";
    static const uint8_t K_AST[] = "<|start|>assistant to=user<|message|>";
    static const uint8_t K_EOT[] = "<|eot|>";
    static const uint8_t K_GEN[] = "<|start|>assistant";

    int rc = preencode_muse_slice(ops, m, cache, def_ptr, def_len, base_flags, &pm->def_sys);
    if (rc == 0) rc = preencode_muse_slice(ops, m, cache, K_USR, sizeof(K_USR) - 1u, base_flags, &pm->hdr_usr);
    if (rc == 0) rc = preencode_muse_slice(ops, m, cache, K_AST, sizeof(K_AST) - 1u, base_flags, &pm->hdr_ast);
    if (rc == 0) rc = preencode_muse_slice(ops, m, cache, K_EOT, sizeof(K_EOT) - 1u, base_flags, &pm->eot);
    if (rc == 0 && P->add_generation_prompt) {
        rc = preencode_muse_slice(ops, m, cache, K_GEN, sizeof(K_GEN) - 1u, base_flags, &pm->add_gen);
    }
    ops->cache_free(cache);
    if (rc < 0) {
        preencoded_muse_free(pm);
        return -1;
    }
    if (rc == 0) {
        pm->enabled = 1;
    } else {
        preencoded_muse_free(pm);
    }
    return 0;
}

static inline int idvec_append_slice(IdVec *dst, const IdVec *src) {
    if (src->len <= 0) return 0;
    if (idvec_reserve(dst, src->len) != 0) return -1;
    memcpy(dst->data + dst->len, src->data, (size_t)src->len * sizeof(int32_t));
    dst->len += src->len;
    return 0;
}

/*
 * Fast zero-copy turn-by-turn encoder for standard user/assistant Muse conversations.
 * Returns:
 *   0  -> encoded directly into ids (sets *out_flag)
 *   1  -> row needs full chat_render_one_row fallback (ids->len restored to id_start)
 *  -1  -> OOM
 *  -2  -> unsupported schema/role/non-ASCII system msg (Python Jinja fallback)
 */
static int chat_encode_one_row_fast(
    const ChatArrowChunkDesc *ch,
    int64_t local,
    const ChatRenderTemplateParams *P,
    const PreencodedMuseTokens *pm,
    const BpeChatEncodeOps *ops,
    const BpeModel *m,
    BpeWorkerCache *cache,
    int32_t cap_stop,
    int32_t base_flags,
    uint8_t **esc_buf_p,
    size_t *esc_cap_p,
    IdVec *ids,
    uint8_t *out_flag
) {
    int64_t list_idx = ch->list_arr_offset + local;
    int64_t m0 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx);
    int64_t m1 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx + 1);
    int64_t n_msgs = m1 - m0;
    *out_flag = 0u;
    if (n_msgs > 0) {
        int64_t last_i = m1 - 1;
        int64_t r_idx = ch->role_arr_offset + last_i;
        if (arrow_bit_is_valid(ch->role_validity, r_idx)) {
            int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
            int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
            if (rs1 - rs0 == 9 && ch->role_data && memcmp(ch->role_data + rs0, "assistant", 9u) == 0) {
                *out_flag = 1u;
            }
        }
    }

    int64_t id_start = ids->len;
    if (idvec_append_slice(ids, &pm->def_sys) != 0) return -1;

    int stopped = (cap_stop > 0 && (ids->len - id_start) >= (int64_t)cap_stop);
    for (int64_t msg = m0; msg < m1; msg++) {
        int64_t r_idx = ch->role_arr_offset + msg;
        if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
            ids->len = id_start;
            return -2;
        }
        int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
        int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
        int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
        if (rc == 0) {
            ids->len = id_start;
            return -2;
        }
        if (rc == 3 || rc == 4) {
            /* Custom system/developer message: fall back to full row renderer for exact semantics. */
            ids->len = id_start;
            return 1;
        }
        if (stopped) {
            /* Already past cap_stop; keep checking remaining turns for invalid roles or system/dev messages. */
            continue;
        }

        const IdVec *hdr = (rc == 1) ? &pm->hdr_usr : &pm->hdr_ast;
        if (idvec_append_slice(ids, hdr) != 0) return -1;

        int64_t c_idx = ch->content_arr_offset + msg;
        if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
            int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
            int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
            if (cs1 > cs0 && ch->content_data) {
                const uint8_t *cp = ch->content_data + cs0;
                size_t clen = (size_t)(cs1 - cs0);
                const uint8_t *enc_ptr = cp;
                size_t enc_len = clen;
                if (P->mode == 1 && memchr(cp, '<', clen) != NULL) {
                    size_t elen = 0;
                    if (chat_buf_append_spark_esc(esc_buf_p, esc_cap_p, &elen, cp, clen) != 0) return -1;
                    enc_ptr = *esc_buf_p;
                    enc_len = elen;
                }
                int32_t rem_cap = -1;
                if (cap_stop > 0) {
                    int64_t rem = (int64_t)cap_stop - (ids->len - id_start);
                    rem_cap = (rem > 0) ? (int32_t)rem : 1;
                }
                int hit_fb = 0;
                if (ops->encode_span(m, cache, enc_ptr, enc_len, rem_cap, base_flags, ids, &hit_fb) != 0) return -1;
                if (hit_fb) {
                    ids->len = id_start;
                    return 1;
                }
            }
        }
        if (idvec_append_slice(ids, &pm->eot) != 0) return -1;
        if (cap_stop > 0 && (ids->len - id_start) >= (int64_t)cap_stop) {
            stopped = 1;
        }
    }

    if (!stopped && P->add_generation_prompt) {
        if (idvec_append_slice(ids, &pm->add_gen) != 0) return -1;
    }
    return 0;
}

typedef struct {
    const ChatArrowChunkDesc *in_chunks;
    int32_t num_in_chunks;
    const ChatRenderTemplateParams *params;
    const PreencodedMuseTokens *preenc;
    const BpeChatEncodeOps *ops;
    const BpeModel *bpe_model;
    int32_t max_length;
    int32_t encode_flags;
    const ChatEncodeTileSpec *tiles;
    int32_t num_tiles;
    ChatEncodeOutChunk *out_chunks;
    int32_t next_tile;
    int32_t abort_status;
} ChatEncodeShared;

static int32_t chat_encode_one_tile(
    ChatEncodeShared *S,
    int32_t tile_idx,
    BpeWorkerCache *cache,
    uint8_t **row_buf_p,
    size_t *row_cap_p,
    uint8_t **tmp_buf_p,
    size_t *tmp_cap_p,
    uint8_t **tmp_buf2_p,
    size_t *tmp_cap2_p
) {
    const ChatEncodeTileSpec *tile = &S->tiles[tile_idx];
    const ChatRenderTemplateParams *P = S->params;
    const PreencodedMuseTokens *pm = S->preenc;
    const BpeChatEncodeOps *ops = S->ops;
    const BpeModel *m = S->bpe_model;
    int64_t n_rows = tile->num_rows;
    if (n_rows <= 0) return 0;
    if (n_rows > (int64_t)INT32_MAX - 2) return -1;

    int32_t *offs = (int32_t *)malloc((size_t)(n_rows + 1) * sizeof(int32_t));
    uint8_t *flags = (uint8_t *)calloc((size_t)n_rows, 1u);
    int64_t init_id_cap = n_rows * 128;
    if (init_id_cap < 4096) init_id_cap = 4096;
    if (init_id_cap > (4LL << 20)) init_id_cap = (4LL << 20);
    IdVec ids = {0};
    ids.data = (int32_t *)malloc((size_t)init_id_cap * sizeof(int32_t));
    ids.cap = ids.data ? init_id_cap : 0;

    int32_t *fb_rows = NULL;
    int64_t *fb_offs = NULL;
    uint8_t *fb_data = NULL;
    int32_t fb_count = 0, fb_cap = 0;
    size_t fb_bytes = 0, fb_data_cap = 0;

    if (!offs || !flags || !ids.data) {
        free(offs);
        free(flags);
        free(ids.data);
        return -1;
    }

    offs[0] = 0;
    int32_t cap_stop = (S->max_length > 0 && S->max_length < (1 << 30)) ? (S->max_length + 1) : -1;
    int32_t base_flags = S->encode_flags & ~BPE_FLAG_CHAT_PREENCODE;
    int32_t c = tile->start_chunk;
    int64_t local = tile->start_local;
    int64_t out_r = 0;
    int32_t status = 0;

    while (out_r < n_rows && c < S->num_in_chunks) {
        const ChatArrowChunkDesc *ch = &S->in_chunks[c];
        int64_t avail = ch->num_rows - local;
        if (avail <= 0) {
            c++;
            local = 0;
            continue;
        }
        int64_t take = n_rows - out_r;
        if (avail < take) take = avail;

        for (int64_t k = 0; k < take; k++, local++, out_r++) {
            int64_t id_start = ids.len;
            uint8_t flag_val = 0u;
            int fast_rc = 1;
            if (pm->enabled) {
                fast_rc = chat_encode_one_row_fast(
                    ch, local, P, pm, ops, m, cache, cap_stop, base_flags,
                    row_buf_p, row_cap_p, &ids, &flag_val
                );
                if (fast_rc < 0) {
                    status = fast_rc;
                    goto done;
                }
            }
            if (fast_rc == 0) {
                flags[out_r] = flag_val;
                if (S->max_length > 0 && (ids.len - id_start) > (int64_t)S->max_length) {
                    flags[out_r] = 0u;
                }
            } else {
                size_t row_len = 0;
                status = chat_render_one_row(
                    ch, local, P, row_buf_p, row_cap_p, &row_len, tmp_buf_p, tmp_cap_p, tmp_buf2_p, tmp_cap2_p,
                    &flag_val
                );
                if (status != 0) goto done;
                flags[out_r] = flag_val;

                int hit_fb = 0;
                if (ops->encode_span(m, cache, *row_buf_p, row_len, cap_stop, base_flags, &ids, &hit_fb) != 0) {
                    status = -1;
                    goto done;
                }
                if (hit_fb) {
                    if (fb_count == fb_cap) {
                        size_t ncap = fb_cap ? ((size_t)fb_cap * 2u) : 32u;
                        if (ncap > (size_t)INT32_MAX - 1u) {
                            status = -3;
                            goto done;
                        }
                        int32_t *nr = (int32_t *)realloc(fb_rows, ncap * sizeof(int32_t));
                        int64_t *no = (int64_t *)realloc(fb_offs, (ncap + 1u) * sizeof(int64_t));
                        if (!nr || !no) {
                            if (nr) fb_rows = nr;
                            if (no) fb_offs = no;
                            status = -1;
                            goto done;
                        }
                        fb_rows = nr;
                        fb_offs = no;
                        if (fb_cap == 0) fb_offs[0] = 0;
                        fb_cap = (int32_t)ncap;
                    }
                    if (chat_buf_append(&fb_data, &fb_data_cap, &fb_bytes, *row_buf_p, row_len) != 0) {
                        status = -1;
                        goto done;
                    }
                    fb_rows[fb_count] = (int32_t)out_r;
                    fb_count++;
                    fb_offs[fb_count] = (int64_t)fb_bytes;
                } else if (S->max_length > 0 && (ids.len - id_start) > (int64_t)S->max_length) {
                    flags[out_r] = 0u;
                }
            }
            if (ids.len > (int64_t)INT32_MAX - 16) {
                status = -3;
                goto done;
            }
            offs[out_r + 1] = (int32_t)ids.len;
        }
        if (local >= ch->num_rows) {
            c++;
            local = 0;
        }
    }

done:
    if (status != 0) {
        free(ids.data);
        free(offs);
        free(flags);
        free(fb_rows);
        free(fb_offs);
        free(fb_data);
        return status;
    }
    ChatEncodeOutChunk *oc = &S->out_chunks[tile_idx];
    oc->ids = ids.data;
    oc->offsets = offs;
    oc->flags = flags;
    oc->num_rows = out_r;
    oc->total_ids = ids.len;
    oc->fb_local_row = fb_rows;
    oc->fb_text_offs = fb_offs;
    oc->fb_text_data = fb_data;
    oc->fb_count = fb_count;
    oc->fb_text_bytes = (int64_t)fb_bytes;
    return 0;
}

static void *chat_encode_worker(void *arg) {
    ChatEncodeShared *S = (ChatEncodeShared *)arg;
    size_t row_cap = 8192u;
    uint8_t *row_buf = (uint8_t *)malloc(row_cap);
    BpeWorkerCache *cache = S->ops->cache_create();
    uint8_t *tmp_buf = NULL;
    size_t tmp_cap = 0;
    uint8_t *tmp_buf2 = NULL;
    size_t tmp_cap2 = 0;

    if (!row_buf || !cache) {
        free(row_buf);
        if (cache) S->ops->cache_free(cache);
        int32_t expected = 0;
        __atomic_compare_exchange_n(&S->abort_status, &expected, -1, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&S->abort_status, __ATOMIC_RELAXED) != 0) break;
        int32_t tile_idx = __atomic_fetch_add(&S->next_tile, 1, __ATOMIC_RELAXED);
        if (tile_idx >= S->num_tiles) break;
        int32_t rc = chat_encode_one_tile(
            S, tile_idx, cache, &row_buf, &row_cap, &tmp_buf, &tmp_cap, &tmp_buf2, &tmp_cap2
        );
        if (rc != 0) {
            int32_t expected = 0;
            __atomic_compare_exchange_n(&S->abort_status, &expected, rc, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
            break;
        }
    }

    free(row_buf);
    free(tmp_buf);
    free(tmp_buf2);
    S->ops->cache_free(cache);
    return NULL;
}

void bpe_chat_encode_result_free(ChatEncodeResult *res) {
    if (!res) return;
    if (res->chunks) {
        for (int32_t i = 0; i < res->num_out_chunks; i++) {
            free(res->chunks[i].ids);
            free(res->chunks[i].offsets);
            free(res->chunks[i].flags);
            free(res->chunks[i].fb_local_row);
            free(res->chunks[i].fb_text_offs);
            free(res->chunks[i].fb_text_data);
        }
        free(res->chunks);
    }
    free(res);
}

ChatEncodeResult *bpe_render_and_encode_muse_chat_arrow(
    const ChatArrowChunkDesc *in_chunks,
    int32_t num_in_chunks,
    const ChatRenderTemplateParams *params,
    const BpeChatEncodeOps *ops,
    const void *bpe_model,
    int32_t max_length,
    int32_t encode_flags,
    int32_t num_threads
) {
    if (!params || !ops || !bpe_model || (params->mode != 1 && params->mode != 2) || num_in_chunks < 0) return NULL;
    ChatEncodeResult *res = (ChatEncodeResult *)calloc(1, sizeof(ChatEncodeResult));
    if (!res) return NULL;

    int64_t total_rows = 0;
    for (int32_t c = 0; c < num_in_chunks; c++) total_rows += in_chunks[c].num_rows;
    if (total_rows <= 0) {
        res->status = 0;
        return res;
    }

    int32_t threads = (num_threads > 1) ? num_threads : 1;
    if (threads > 16) threads = 16;
    if (total_rows < 256) threads = 1;
    if ((int64_t)threads > total_rows) threads = (int32_t)total_rows;

    PreencodedMuseTokens preenc;
    if (preencode_muse_init(params, ops, (const BpeModel *)bpe_model, encode_flags, &preenc) != 0) {
        res->status = -1;
        return res;
    }

    int32_t num_tiles = 1;
    if (threads > 1) {
        int64_t tile_rows = CHAT_ENCODE_TILE_ROWS;
        int64_t want = (total_rows + tile_rows - 1) / tile_rows;
        if (want < (int64_t)threads) want = (int64_t)threads;
        if (want > (int64_t)INT32_MAX) {
            preencoded_muse_free(&preenc);
            res->status = -3;
            return res;
        }
        num_tiles = (int32_t)want;
    }

    ChatEncodeTileSpec *tiles = (ChatEncodeTileSpec *)malloc((size_t)num_tiles * sizeof(ChatEncodeTileSpec));
    ChatEncodeOutChunk *out_chunks = (ChatEncodeOutChunk *)calloc((size_t)num_tiles, sizeof(ChatEncodeOutChunk));
    if (!tiles || !out_chunks) {
        free(tiles);
        free(out_chunks);
        preencoded_muse_free(&preenc);
        res->status = -1;
        return res;
    }

    int32_t cur_c = 0;
    int64_t cur_local = 0;
    for (int32_t ti = 0; ti < num_tiles; ti++) {
        int64_t r0 = (total_rows * (int64_t)ti) / (int64_t)num_tiles;
        int64_t r1 = (total_rows * (int64_t)(ti + 1)) / (int64_t)num_tiles;
        while (cur_c < num_in_chunks && cur_local >= in_chunks[cur_c].num_rows) {
            cur_c++;
            cur_local = 0;
        }
        tiles[ti].start_chunk = cur_c;
        tiles[ti].start_local = cur_local;
        tiles[ti].num_rows = r1 - r0;

        int64_t rem = r1 - r0;
        while (rem > 0 && cur_c < num_in_chunks) {
            int64_t avail = in_chunks[cur_c].num_rows - cur_local;
            if (avail <= 0) {
                cur_c++;
                cur_local = 0;
                continue;
            }
            int64_t take = (rem < avail) ? rem : avail;
            cur_local += take;
            rem -= take;
            if (cur_local >= in_chunks[cur_c].num_rows) {
                cur_c++;
                cur_local = 0;
            }
        }
    }

    ChatEncodeShared shared;
    shared.in_chunks = in_chunks;
    shared.num_in_chunks = num_in_chunks;
    shared.params = params;
    shared.preenc = &preenc;
    shared.ops = ops;
    shared.bpe_model = (const BpeModel *)bpe_model;
    shared.max_length = max_length;
    shared.encode_flags = encode_flags;
    shared.tiles = tiles;
    shared.num_tiles = num_tiles;
    shared.out_chunks = out_chunks;
    shared.next_tile = 0;
    shared.abort_status = 0;

    if (threads == 1) {
        chat_encode_worker(&shared);
    } else {
        pthread_t tids[16];
        int32_t spawned = 0;
        for (int32_t t = 1; t < threads; t++) {
            if (pthread_create(&tids[spawned], NULL, chat_encode_worker, &shared) == 0) spawned++;
        }
        chat_encode_worker(&shared);
        for (int32_t i = 0; i < spawned; i++) pthread_join(tids[i], NULL);
    }

    free(tiles);
    preencoded_muse_free(&preenc);

    int32_t fail_status = shared.abort_status;
    if (fail_status != 0) {
        for (int32_t ti = 0; ti < num_tiles; ti++) {
            free(out_chunks[ti].ids);
            free(out_chunks[ti].offsets);
            free(out_chunks[ti].flags);
            free(out_chunks[ti].fb_local_row);
            free(out_chunks[ti].fb_text_offs);
            free(out_chunks[ti].fb_text_data);
        }
        free(out_chunks);
        res->status = fail_status;
        return res;
    }

    int32_t total_fb = 0;
    for (int32_t ti = 0; ti < num_tiles; ti++) total_fb += out_chunks[ti].fb_count;

    res->chunks = out_chunks;
    res->num_out_chunks = num_tiles;
    res->total_fallbacks = total_fb;
    res->status = 0;
    return res;
}
