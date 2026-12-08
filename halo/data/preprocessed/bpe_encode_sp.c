/*
 * SentencePiece-BPE pre-tokenizer and segment encoder (exact sp_cross pair-cut mode)
 * compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t next_pretoken_sp(const BpeModel *m, const uint8_t *s, size_t p, size_t end) {
    uint8_t c0 = s[p];
    size_t q = p + 1;
    if (c0 == ' ' && q < end) {
        uint8_t c1 = s[q];
        if (is_ascii_letter(c1) && (m->sp_cross[' '][c1 >> 6] & (1ULL << (c1 & 63u)))) {
            size_t q_alpha = scan_ascii_alpha(s, p + 2, end);
            q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
            if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q_alpha = scan_ascii_alpha(s, p + 1, end);
        q = (q_alpha - p > 16u) ? (p + 16u) : q_alpha;
        if (__builtin_expect(q >= end || (s[q] == ' ' && !m->sp_u_left_ok[s[q - 1]]), 1)) return q;
    }
    uint8_t prev = s[q - 1];
    while (q < end) {
        uint8_t cur = s[q];
        if (cur == ' ') {
            if (!m->sp_u_left_ok[prev]) break;
        } else if (cur < 0x80u && prev < 0x80u) {
            if ((!is_ascii_letter(prev) || !is_ascii_letter(cur) || q - p >= 16u) &&
                !(m->sp_cross[prev][cur >> 6] & (1ULL << (cur & 63u)))) {
                break;
            }
        }
        prev = cur;
        q++;
    }
    return q;
}

int bpe_encode_segment_sp(
    const BpeModel *m, BpeWorkerCache *cache,
    const uint8_t *s, size_t start, size_t end, IdVec *out, int64_t stop_at_len
) {
    size_t p = start;
    if (__builtin_expect(cache != NULL, 1)) {
        int use_ap = (!m->ignore_merges && m->ascii_pair != NULL);
        int32_t *wp = out->data + out->len;
        int32_t *wp_end = out->data + out->cap;
        PretokLookahead8 batch[8];
        int stopped = 0;
        while (p < end && !stopped) {
            if (stop_at_len >= 0 && (int64_t)(wp - out->data) >= stop_at_len) break;
            int n = 0;
            for (; n < 8 && p < end; n++) {
                size_t q = next_pretoken_sp(m, s, p, end);
                pretok8_fill_one(m, cache, s, p, q, end, use_ap, &batch[n]);
                p = q;
            }
            if (pretok8_emit_batch(m, cache, s, end, batch, n, 1, stop_at_len, out, &wp, &wp_end, &stopped) != 0) {
                return -1;
            }
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_sp(m, s, p, end);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
