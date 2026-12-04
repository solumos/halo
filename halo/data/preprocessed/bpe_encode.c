/*
 * O200K / Tekken ByteLevel-BPE pre-tokenizer DFA and segment encoder compiled at -O2 -march=native.
 */
#include "bpe_utf8.h"

static inline size_t scan_ascii_upper_lower(const uint8_t *s, size_t q, size_t end) {
    if (__builtin_expect(q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
        q = scan_ascii_upper(s, q + 1, end);
    }
    if (__builtin_expect(q < end && (unsigned)(s[q] - 'a') <= 25u, 1)) {
        q = scan_ascii_lower(s, q + 1, end);
    }
    return q;
}

static inline size_t next_pretoken_o200k_tekken(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if ((c0 == ' ' || (c0 < 0x80u && ASCII_CLASS[c0] == CC_PUNCT)) && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if ((unsigned)(c1 - 'a') <= 25u) {
            size_t q = scan_ascii_lower(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
                return q;
            }
        } else if ((unsigned)(c1 - 'A') <= 25u) {
            size_t q = scan_ascii_upper_lower(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
                return q;
            }
        } else if (c0 != ' ' && c1 == ' ') {
            return p + 1;
        } else if (c0 == ' ') {
            if ((unsigned)(c1 - '0') <= 9u) return p + 1;
            if (c1 < 0x80u && ASCII_CLASS[c1] == CC_PUNCT) {
                size_t q = p + 2;
                while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                    return q;
                }
            }
        } else if (c1 < 0x80u) {
            uint8_t cl1 = ASCII_CLASS[c1];
            if (cl1 == CC_PUNCT) {
                size_t q = p + 2;
                while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                    return q;
                }
            } else if (c1 == '\n' || c1 == '\r') {
                size_t q = p + 2;
                while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                return q;
            } else {
                return p + 1;
            }
        }
    } else if ((unsigned)(c0 - 'a') <= 25u) {
        size_t q = scan_ascii_lower(s, p + 1, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
            if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
            return q;
        }
    } else if ((unsigned)(c0 - 'A') <= 25u) {
        size_t q = scan_ascii_upper_lower(s, p + 1, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
            if (allow_contraction && q < end && s[q] == '\'') q += match_contraction(s, q, end);
            return q;
        }
    } else if ((unsigned)(c0 - '0') <= 9u) {
        if (max_digits == 1) return p + 1;
        size_t q = p + 1;
        int taken = 1;
        while (taken < max_digits && q < end && (unsigned)(s[q] - '0') <= 9u) { q++; taken++; }
        if (__builtin_expect(taken == max_digits || q >= end || s[q] < 0x80u, 1)) return q;
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    }
    return bpe_next_pretoken_o200k_tekken_slow(s, p, end, allow_contraction, max_digits, has_nfc);
}

int bpe_encode_segment_o200k_tekken(
    const BpeModel *m, BpeWorkerCache *cache, const uint8_t *s, size_t start, size_t end,
    IdVec *out, int64_t stop_at_len, int has_nfc, int allow_contraction, int max_digits
) {
    size_t p = start;
    if (__builtin_expect(stop_at_len < 0 && cache != NULL, 1)) {
        if (idvec_reserve(out, (int64_t)(end - start)) != 0) return -1;
        int32_t *wp = out->data + out->len;
        if (allow_contraction) {
            while (p < end) {
                size_t q = next_pretoken_o200k_tekken(s, p, end, 1, 3, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        } else {
            while (p < end) {
                size_t q = next_pretoken_o200k_tekken(s, p, end, 0, 1, has_nfc);
                if (emit_pretoken_fast(m, cache, s, p, q, end, out, &wp) != 0) return -1;
                p = q;
            }
        }
        out->len = (int64_t)(wp - out->data);
        return 0;
    }
    while (p < end) {
        if (stop_at_len >= 0 && out->len >= stop_at_len) break;
        size_t q = next_pretoken_o200k_tekken(s, p, end, allow_contraction, max_digits, has_nfc);
        if (bpe_encode_word_slow(m, cache, s + p, q - p, end - p, out) != 0) return -1;
        p = q;
    }
    return 0;
}
