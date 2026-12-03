/*
 * O200K / Tekken ByteLevel-BPE pre-tokenizer DFA and segment encoder compiled at -O1 -march=native.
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

#ifdef __GNUC__
__attribute__((noinline))
#endif
static size_t next_pretoken_o200k_tekken_slow(
    const uint8_t *s, size_t p, size_t end, int allow_contraction, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    const uint8_t ula = CC_LETTER | CC_MARK;
    uint8_t cls0;
    size_t len0 = decode_cls(s, p, end, has_nfc, &cls0);

    size_t letter_start = end;
    if (cls0 & ula) {
        letter_start = p;
    } else if (!(cls0 & (CC_NL | CC_DIGIT)) && p + len0 < end) {
        uint8_t cls1;
        (void)decode_cls(s, p + len0, end, has_nfc, &cls1);
        if (cls1 & ula) letter_start = p + len0;
    }
    if (letter_start < end) {
        size_t q = letter_start;
        int seen_lower = 0;
        size_t last_a_end = 0;
        while (q < end) {
            uint8_t cq;
            size_t lq = decode_cls(s, q, end, has_nfc, &cq);
            if (cq & CC_UPPER) {
                if (seen_lower) break;
                q += lq;
            } else if (cq & CC_LOWER) {
                seen_lower = 1;
                q += lq;
            } else if (cq & (CC_OTHER_LETTER | CC_MARK)) {
                if (!seen_lower) last_a_end = q + lq;
                q += lq;
            } else {
                break;
            }
        }
        size_t match_end = (seen_lower || last_a_end == 0) ? q : last_a_end;
        if (allow_contraction && match_end == q) match_end += match_contraction(s, match_end, end);
        return match_end;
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
        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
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
            while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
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
    return next_pretoken_o200k_tekken_slow(s, p, end, allow_contraction, max_digits, has_nfc);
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
