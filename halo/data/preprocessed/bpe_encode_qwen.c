/*
 * Qwen3 / Llama-3 UTF-8 pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t next_pretoken_qwen3_llama3(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if (c0 == ' ' && p + 1 < end) {
        if (is_ascii_letter(s[p + 1])) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q = scan_ascii_alpha(s, p + 1, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
    } else if ((unsigned)(c0 - '0') <= 9u) {
        if (max_digits == 1) return p + 1;
        size_t q = p + 1;
        int taken = 1;
        while (taken < max_digits && q < end && (unsigned)(s[q] - '0') <= 9u) { q++; taken++; }
        if (__builtin_expect(taken == max_digits || q >= end || s[q] < 0x80u, 1)) return q;
    } else if (c0 < 0x80u && c0 != '\'' && ASCII_CLASS[c0] == CC_PUNCT) {
        if (p + 1 >= end || s[p + 1] == ' ') return p + 1;
        if (is_ascii_letter(s[p + 1])) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        }
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    }
    return bpe_next_pretoken_qwen3_llama3_slow(s, p, end, max_digits, has_nfc);
}

int bpe_encode_segment_qwen3_llama3(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int max_digits
) {
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (max_digits == 1) {
            while (p < end) {
                size_t q = next_pretoken_qwen3_llama3(s, p, end, 1, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        } else {
            while (p < end) {
                size_t q = next_pretoken_qwen3_llama3(s, p, end, 3, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_qwen3_llama3(s, p, end, max_digits, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
