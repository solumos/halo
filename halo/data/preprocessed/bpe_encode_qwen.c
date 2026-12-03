/*
 * Qwen3 / Llama-3 UTF-8 pre-tokenizer DFA and segment encoder compiled at -O1 -march=native.
 */
#include "bpe_utf8.h"

#ifdef __GNUC__
__attribute__((noinline))
#endif
static size_t next_pretoken_qwen3_llama3_slow(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if (c0 == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

    if (cls0 & CC_LETTER) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_LETTER)) break;
            q += lq;
        }
        return q;
    }
    if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + len0, end, has_nfc, &cls1);
        if (cls1 & CC_LETTER) {
            size_t q = p + len0 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_LETTER)) break;
                q += lq;
            }
            return q;
        }
    }
    if (cls0 & CC_DIGIT) {
        size_t q = p + len0;
        int taken = 1;
        while (taken < max_digits && q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_DIGIT)) break;
            q += lq;
            taken++;
        }
        return q;
    }
    if (cls0 & CC_NON_WS_ALNUM) {
        size_t q = p + len0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (!(cq & CC_NON_WS_ALNUM)) break;
            q += lq;
        }
        while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
        return q;
    }
    if (c0 == ' ' && p + 1 < end) {
        uint8_t cls1;
        size_t len1 = decode_cls(s, p + 1, end, has_nfc, &cls1);
        if (cls1 & CC_NON_WS_ALNUM) {
            size_t q = p + 1 + len1;
            while (q < end) {
                uint8_t cq;
                size_t lq = decode_cls(s, q, end, has_nfc, &cq);
                if (!(cq & CC_NON_WS_ALNUM)) break;
                q += lq;
            }
            while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
            return q;
        }
    }
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
    while (q < end) {
        uint8_t cq;
        size_t lq = decode_cls(s, q, end, has_nfc, &cq);
        if (!(cq & CC_SPACE)) break;
        if (cq & CC_NL) last_nl_end = q + lq;
        prev_q = q;
        q += lq;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    return (count > 1) ? prev_q : q;
}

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
    return next_pretoken_qwen3_llama3_slow(s, p, end, max_digits, has_nfc);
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
