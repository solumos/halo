/*
 * Cold once-per-run tokenizer.json metadata helpers: added-token matcher builder and JSON field locator.
 */
#include "bpe_tables.h"

int bpe_build_added_tokens(
    BpeModel *m,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    const int32_t *added_ids,
    int32_t num_added,
    int is_sp_mode
) {
    if (num_added <= 0) return 0;
    int32_t total_bytes = added_offsets[num_added];
    m->added_entries = (AddedEntry *)calloc((size_t)num_added, sizeof(AddedEntry));
    m->added_arena = (uint8_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1));
    if (!m->added_entries || !m->added_arena) return -1;
    if (total_bytes > 0) memcpy(m->added_arena, added_data, (size_t)total_bytes);
    m->num_added = num_added;
    int all_ge2 = 1;
    int common_b1 = -1;
    for (int32_t i = 0; i < num_added; i++) {
        int32_t s0 = added_offsets[i], s1 = added_offsets[i + 1];
        if (s1 <= s0) return -1;
        uint32_t alen = (uint32_t)(s1 - s0);
        uint8_t b0 = m->added_arena[s0];
        m->added_entries[i].off = (uint32_t)s0;
        m->added_entries[i].len = alen;
        m->added_entries[i].next = -1;
        m->added_entries[i].id = added_ids ? added_ids[i] : -1;
        if (!(m->scan_flags[b0] & 1u)) {
            m->scan_flags[b0] |= 1u;
            if (b0 < 0x80u) {
                m->added_ascii_lut[b0 & 0x0Fu] |= (uint8_t)(1u << (b0 >> 4));
            } else {
                m->added_has_non_ascii = 1;
            }
            if (is_sp_mode || b0 < 0x80u) {
                if (m->num_added_starts < 8) m->added_starts[m->num_added_starts] = b0;
                m->num_added_starts++;
            }
        }
        if (alen == 1) {
            all_ge2 = 0;
            m->trig1[b0] |= 1u;
            m->added_1b_id[b0] = m->added_entries[i].id;
        } else if (alen == 2) {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint32_t bucket = (((uint32_t)b0 * 257u) ^ (uint32_t)b1) & 1023u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            m->added_entries[i].next = m->added_2b_head[bucket];
            m->added_2b_head[bucket] = i;
        } else if (alen < 8u) {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint8_t b2 = m->added_arena[s0 + 2];
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint32_t bucket = (((((uint32_t)b0 * 257u) ^ (uint32_t)b1) * 257u) ^ (uint32_t)b2) & 1023u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            m->added_entries[i].next = m->added_3b_head[bucket];
            m->added_3b_head[bucket] = i;
        } else {
            uint8_t b1 = m->added_arena[s0 + 1];
            if (common_b1 < 0) common_b1 = (int)b1;
            else if (common_b1 != (int)b1) all_ge2 = 0;
            uint32_t pair = ((uint32_t)b0 << 8) | (uint32_t)b1;
            uint64_t w8;
            memcpy(&w8, m->added_arena + s0, 8);
            uint32_t bucket = (uint32_t)hash_u64(w8) & 4095u;
            m->trig1[b0] |= 2u;
            m->trig2_bits[pair >> 3] |= (uint8_t)(1u << (pair & 7u));
            if (m->added_8p_head[bucket] < 0) {
                m->added_8p_lcp_off[bucket] = (uint32_t)s0;
                m->added_8p_lcp_len[bucket] = alen;
            } else {
                uint32_t max_l = m->added_8p_lcp_len[bucket];
                if (alen < max_l) max_l = alen;
                const uint8_t *ref = m->added_arena + m->added_8p_lcp_off[bucket];
                const uint8_t *cur = m->added_arena + s0;
                uint32_t lcp = 0u;
                while (lcp < max_l && ref[lcp] == cur[lcp]) lcp++;
                m->added_8p_lcp_len[bucket] = lcp;
            }
            m->added_entries[i].next = m->added_8p_head[bucket];
            m->added_8p_head[bucket] = i;
        }
    }
    if (all_ge2 && m->num_added_starts == 1 && (is_sp_mode || !m->added_has_non_ascii) && common_b1 >= 0) {
        m->has_single_2b_prefix = 1;
        m->added_common_b1 = (uint8_t)common_b1;
    }
    return 0;
}

static int skip_json_string(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') return -1;
    i++;
    while (i < len) {
        uint8_t c = s[i++];
        if (c == '"') { *pos = i; return 0; }
        if (c == '\\') { if (i >= len) return -1; i++; }
    }
    return -1;
}

static int skip_json_value(const uint8_t *s, size_t len, size_t *pos) {
    skip_ws(s, len, pos);
    size_t i = *pos;
    if (i >= len) return -1;
    uint8_t c = s[i];
    if (c == '"') return skip_json_string(s, len, pos);
    if (c == '{' || c == '[') {
        int depth = 1;
        i++;
        while (i < len && depth > 0) {
            uint8_t ch = s[i];
            if (ch == '"') {
                *pos = i;
                if (skip_json_string(s, len, pos) != 0) return -1;
                i = *pos;
                continue;
            }
            if (ch == '{' || ch == '[') depth++;
            else if (ch == '}' || ch == ']') depth--;
            i++;
        }
        if (depth != 0) return -1;
        *pos = i;
        return 0;
    }
    while (i < len) {
        uint8_t ch = s[i];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        i++;
    }
    if (i == *pos) return -1;
    *pos = i;
    return 0;
}

static int enter_object_field(const uint8_t *s, size_t start, size_t end, const char *target, size_t *val_start) {
    size_t pos = start;
    skip_ws(s, end, &pos);
    if (pos >= end || s[pos] != '{') return -1;
    pos++;
    size_t tlen = strlen(target);
    ByteBuf key = {0};
    int rc = -1;
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == '}') break;
        key.len = 0;
        if (bpe_parse_json_string(s, end, &pos, &key) != 0) break;
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') break;
        pos++;
        skip_ws(s, end, &pos);
        if (key.len == tlen && memcmp(key.buf, target, tlen) == 0) {
            *val_start = pos;
            rc = 0;
            break;
        }
        if (skip_json_value(s, end, &pos) != 0) break;
        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else break;
    }
    free(key.buf);
    return rc;
}

static int locate_eof_merges_end(const uint8_t *s, size_t len, size_t vs, size_t *out_end) {
    size_t p = len;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != '}') return -1;
    p--;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != '}') return -1;
    p--;
    while (p > vs && (s[p - 1] == ' ' || s[p - 1] == '\t' || s[p - 1] == '\n' || s[p - 1] == '\r')) p--;
    if (p <= vs || s[p - 1] != ']') return -1;
    *out_end = p;
    return 0;
}

static int locate_fast_vocab_merges(
    const uint8_t *json, size_t json_len, size_t v_start,
    size_t *vocab_end, size_t *merges_start, size_t *merges_end
) {
    size_t p = v_start + 1;
    while (p < json_len) {
        const uint8_t *rb = (const uint8_t *)memchr(json + p, '}', json_len - p);
        if (!rb) return -1;
        size_t rb_pos = (size_t)(rb - json);
        size_t q = rb_pos + 1;
        skip_ws(json, json_len, &q);
        if (q < json_len && json[q] == ',') {
            q++;
            skip_ws(json, json_len, &q);
            if (q + 8u <= json_len && memcmp(json + q, "\"merges\"", 8u) == 0) {
                q += 8u;
                skip_ws(json, json_len, &q);
                if (q < json_len && json[q] == ':') {
                    q++;
                    skip_ws(json, json_len, &q);
                    if (q < json_len && json[q] == '[') {
                        size_t tail_end = 0;
                        if (locate_eof_merges_end(json, json_len, q, &tail_end) == 0) {
                            *vocab_end = rb_pos + 1;
                            *merges_start = q;
                            *merges_end = tail_end;
                            return 0;
                        }
                    }
                }
            }
        }
        p = rb_pos + 1;
    }
    return -1;
}

int bpe_locate_model_fields(
    const uint8_t *json, size_t json_len,
    size_t *vocab_start, size_t *vocab_end, size_t *merges_start, size_t *merges_end,
    int allow_tail_fast
) {
    size_t pos = 0;
    if (enter_object_field(json, 0, json_len, "model", &pos) != 0) return -1;
    if (pos >= json_len || json[pos] != '{') return -1;
    pos++;
    ByteBuf key = {0};
    int found_vocab = 0, found_merges = 0;
    while (pos < json_len) {
        skip_ws(json, json_len, &pos);
        if (pos < json_len && json[pos] == '}') break;
        key.len = 0;
        if (bpe_parse_json_string(json, json_len, &pos, &key) != 0) break;
        skip_ws(json, json_len, &pos);
        if (pos >= json_len || json[pos] != ':') break;
        pos++;
        skip_ws(json, json_len, &pos);
        size_t vs = pos;
        if (allow_tail_fast && !found_vocab && !found_merges && key.len == 5u &&
            memcmp(key.buf, "vocab", 5u) == 0 && vs < json_len && json[vs] == '{') {
            size_t ve = 0, ms = 0, me = 0;
            if (locate_fast_vocab_merges(json, json_len, vs, &ve, &ms, &me) == 0) {
                *vocab_start = vs;
                *vocab_end = ve;
                *merges_start = ms;
                *merges_end = me;
                found_vocab = 1;
                found_merges = 1;
                break;
            }
        }
        if (allow_tail_fast && found_vocab && !found_merges && key.len == 6u &&
            memcmp(key.buf, "merges", 6u) == 0 && vs < json_len && json[vs] == '[') {
            size_t tail_end = 0;
            if (locate_eof_merges_end(json, json_len, vs, &tail_end) == 0) {
                *merges_start = vs;
                *merges_end = tail_end;
                found_merges = 1;
                break;
            }
        }
        if (skip_json_value(json, json_len, &pos) != 0) break;
        size_t ve = pos;
        if (!found_vocab && key.len == 5u && memcmp(key.buf, "vocab", 5u) == 0) {
            *vocab_start = vs;
            *vocab_end = ve;
            found_vocab = 1;
        } else if (!found_merges && key.len == 6u && memcmp(key.buf, "merges", 6u) == 0) {
            *merges_start = vs;
            *merges_end = ve;
            found_merges = 1;
        }
        if (found_vocab && found_merges) break;
        skip_ws(json, json_len, &pos);
        if (pos < json_len && json[pos] == ',') pos++;
        else break;
    }
    free(key.buf);
    if (!found_vocab) return -2;
    if (!found_merges) return -3;
    return 0;
}
