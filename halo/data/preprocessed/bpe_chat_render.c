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

    static const char K_START_SYS[] = "<|start|>system<|message|>";
    static const char K_START_DEV[] = "<|start|>developer<|message|>";
    static const char K_START_USR[] = "<|start|>user<|message|>";
    static const char K_START_AST[] = "<|start|>assistant to=user<|message|>";
    static const char K_EOT[] = "<|eot|>";
    static const char K_ADD_GEN[] = "<|start|>assistant";
    static const char K_DBL_NL[] = "\n\n";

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
            int64_t list_idx = ch->list_arr_offset + local;
            int64_t m0 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx);
            int64_t m1 = arrow_read_offset(ch->list_offsets, ch->list_is_large, list_idx + 1);
            int64_t n_msgs = m1 - m0;
            size_t row_start = w;

            /* Compute turn flag before system_prompt folding (matches _render_chat_worker_slice). */
            if (n_msgs > 0) {
                int64_t last_i = m1 - 1;
                int64_t r_idx = ch->role_arr_offset + last_i;
                if (arrow_bit_is_valid(ch->role_validity, r_idx)) {
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    if (rs1 - rs0 == 9 && ch->role_data && memcmp(ch->role_data + rs0, "assistant", 9u) == 0) {
                        flags[out_r] = 1u;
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
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) {
                        status = -2;
                        goto done;
                    }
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
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx0)) {
                        status = -2;
                        goto done;
                    }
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
                    if (first_c_len > 0 && chat_has_non_ascii(first_c, first_c_len)) {
                        status = -2;
                        goto done;
                    }
                    size_t tmp_len = 0;
                    size_t norm_len = 0;
                    if (first_c_len > 0) {
                        if (chat_buf_append_spark_esc(&tmp_buf, &tmp_cap, &tmp_len, first_c, first_c_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (chat_normalize_effort_words(&tmp_buf2, &tmp_cap2, &norm_len, tmp_buf, tmp_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        const uint8_t *inst = tmp_buf2;
                        size_t inst_len = norm_len;
                        if (chat_buf_append(&buf, &cap, &w, P->bos, P->bos_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->prefix_joined, P->prefix_joined_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (inst_len > 0) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, inst, inst_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (!chat_contains_ci_ascii(inst, inst_len, "reasoning strength:", 19u)) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
                    } else {
                        if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                } else {
                    if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                        status = -1;
                        goto done;
                    }
                }

                for (int64_t m = rest_start; m < m1; m++) {
                    int64_t r_idx = ch->role_arr_offset + m;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
                    if (rc == 0) {
                        status = -2;
                        goto done;
                    }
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
                    if (chat_buf_append(&buf, &cap, &w, hdr, hdr_len) != 0) {
                        status = -1;
                        goto done;
                    }
                    int64_t c_idx = ch->content_arr_offset + m;
                    if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                        int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                        int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                        if (cs1 > cs0 && ch->content_data &&
                            chat_buf_append_spark_esc(&buf, &cap, &w, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                        status = -1;
                        goto done;
                    }
                }
            } else {
                /* Muse Glimmer (mode == 2) */
                int has_system = prepend_sys;
                if (!has_system) {
                    for (int64_t m = m0; m < m1; m++) {
                        int64_t r_idx = ch->role_arr_offset + m;
                        if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                            status = -2;
                            goto done;
                        }
                        int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                        int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                        if (rs1 - rs0 == 6 && ch->role_data && memcmp(ch->role_data + rs0, "system", 6u) == 0) {
                            has_system = 1;
                            break;
                        }
                    }
                }
                if (has_system) {
                    if (chat_buf_append(&buf, &cap, &w, P->bos, P->bos_len) != 0) {
                        status = -1;
                        goto done;
                    }
                } else {
                    if (chat_buf_append(&buf, &cap, &w, P->default_sys_block, P->default_sys_block_len) != 0) {
                        status = -1;
                        goto done;
                    }
                }
                if (prepend_sys) {
                    if (chat_has_non_ascii(P->system_prompt, P->system_prompt_len)) {
                        status = -2;
                        goto done;
                    }
                    size_t tmp_len = 0;
                    if (chat_normalize_effort_words(
                            &tmp_buf, &tmp_cap, &tmp_len, P->system_prompt, P->system_prompt_len
                        ) != 0) {
                        status = -1;
                        goto done;
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                        chat_buf_append(&buf, &cap, &w, tmp_buf, tmp_len) != 0) {
                        status = -1;
                        goto done;
                    }
                    if (!chat_contains_ci_ascii(tmp_buf, tmp_len, "reasoning strength", 18u)) {
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                            status = -1;
                            goto done;
                        }
                    }
                    if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                        chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                        chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                        status = -1;
                        goto done;
                    }
                }

                for (int64_t m = m0; m < m1; m++) {
                    int64_t r_idx = ch->role_arr_offset + m;
                    if (!arrow_bit_is_valid(ch->role_validity, r_idx)) {
                        status = -2;
                        goto done;
                    }
                    int64_t rs0 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx);
                    int64_t rs1 = arrow_read_offset(ch->role_offsets, ch->role_is_large, r_idx + 1);
                    int rc = (rs1 > rs0 && ch->role_data) ? role_code(ch->role_data + rs0, (size_t)(rs1 - rs0)) : 0;
                    if (rc == 1 || rc == 2) {
                        const char *hdr = (rc == 1) ? K_START_USR : K_START_AST;
                        size_t hdr_len = (rc == 1) ? (sizeof(K_START_USR) - 1u) : (sizeof(K_START_AST) - 1u);
                        if (chat_buf_append(&buf, &cap, &w, hdr, hdr_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        int64_t c_idx = ch->content_arr_offset + m;
                        if (arrow_bit_is_valid(ch->content_validity, c_idx)) {
                            int64_t cs0 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx);
                            int64_t cs1 = arrow_read_offset(ch->content_offsets, ch->content_is_large, c_idx + 1);
                            if (cs1 > cs0 && ch->content_data &&
                                chat_buf_append(&buf, &cap, &w, ch->content_data + cs0, (size_t)(cs1 - cs0)) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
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
                        if (clen > 0 && chat_has_non_ascii(cp, clen)) {
                            status = -2;
                            goto done;
                        }
                        size_t tmp_len = 0;
                        if (clen > 0 && chat_normalize_effort_words(&tmp_buf, &tmp_cap, &tmp_len, cp, clen) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_START_SYS, sizeof(K_START_SYS) - 1u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, tmp_buf, tmp_len) != 0) {
                            status = -1;
                            goto done;
                        }
                        if (!chat_contains_ci_ascii(tmp_buf, tmp_len, "reasoning strength", 18u)) {
                            if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                                chat_buf_append(&buf, &cap, &w, P->rs_line, P->rs_line_len) != 0) {
                                status = -1;
                                goto done;
                            }
                        }
                        if (chat_buf_append(&buf, &cap, &w, K_DBL_NL, 2u) != 0 ||
                            chat_buf_append(&buf, &cap, &w, P->sys_meta, P->sys_meta_len) != 0 ||
                            chat_buf_append(&buf, &cap, &w, K_EOT, sizeof(K_EOT) - 1u) != 0) {
                            status = -1;
                            goto done;
                        }
                    } else {
                        status = -2;
                        goto done;
                    }
                }
            }

            if (P->add_generation_prompt) {
                if (chat_buf_append(&buf, &cap, &w, K_ADD_GEN, sizeof(K_ADD_GEN) - 1u) != 0) {
                    status = -1;
                    goto done;
                }
            }

            if (P->strip_bos_len > 0 && (w - row_start) >= P->strip_bos_len &&
                memcmp(buf + row_start, P->strip_bos, P->strip_bos_len) == 0) {
                size_t rem_row = (w - row_start) - P->strip_bos_len;
                if (rem_row > 0) memmove(buf + row_start, buf + row_start + P->strip_bos_len, rem_row);
                w -= P->strip_bos_len;
            }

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
