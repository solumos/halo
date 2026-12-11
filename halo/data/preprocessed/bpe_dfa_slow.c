/*
 * Out-of-line Unicode pre-tokenizer DFA fallbacks for Qwen3/Llama-3 and O200K/Tekken.
 */
#include "bpe_utf8.h"

typedef int bpe_dfa_slow_unit_nonempty_t;

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == BPE_REGEX_QWEN3 || BPE_ACTIVE_FAMILY == BPE_REGEX_LLAMA3
size_t bpe_next_pretoken_qwen3_llama3_slow(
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
#endif

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == BPE_REGEX_O200K || BPE_ACTIVE_FAMILY == BPE_REGEX_TEKKEN
size_t bpe_next_pretoken_o200k_tekken_slow(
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
#endif

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == BPE_REGEX_O200K
static inline size_t scan_ascii_ws_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    size_t q = p, prev_q = p, count = 0, last_nl_end = 0;
    while (q < end) {
        uint8_t b = s[q];
        if (b >= 0x80u) {
            return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 1, 3, has_nfc);
        }
        uint8_t cls = ASCII_CLASS[b];
        if (!(cls & CC_SPACE)) break;
        if (cls & CC_NL) last_nl_end = q + 1;
        prev_q = q;
        q++;
        count++;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (q == end) return q;
    return (count > 1) ? prev_q : q;
}

size_t bpe_next_pretoken_o200k(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    uint8_t c0 = s[p];
    if (__builtin_expect(c0 == ' ', 1)) {
        if (__builtin_expect(p + 1 < end, 1)) {
            uint8_t c1 = s[p + 1];
            if (__builtin_expect(is_ascii_letter(c1), 1)) {
                size_t q = p + 2;
                if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                    q = scan_ascii_upper(s, q + 1, end);
                }
                q = scan_ascii_lower(s, q, end);
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                    return q;
                }
            } else if ((unsigned)(c1 - '0') <= 9u) {
                return p + 1;
            } else if (c1 < 0x80u) {
                uint8_t cl1 = ASCII_CLASS[c1];
                if (cl1 == CC_PUNCT) {
                    size_t q = p + 2;
                    while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                    if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                        while (q < end && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                        return q;
                    }
                } else if (cl1 & CC_SPACE) {
                    return scan_ascii_ws_o200k(s, p, end, has_nfc);
                }
            }
        } else {
            return p + 1;
        }
    } else if (is_ascii_letter(c0)) {
        size_t q = p + 1;
        if (__builtin_expect(c0 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
            q = scan_ascii_upper(s, q + 1, end);
        }
        q = scan_ascii_lower(s, q, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
            if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
            return q;
        }
    } else if (c0 < 0x80u) {
        uint8_t cl0 = ASCII_CLASS[c0];
        if (cl0 == CC_PUNCT) {
            if (p + 1 < end) {
                uint8_t c1 = s[p + 1];
                if (is_ascii_letter(c1)) {
                    size_t q = p + 2;
                    if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                        q = scan_ascii_upper(s, q + 1, end);
                    }
                    q = scan_ascii_lower(s, q, end);
                    if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                        if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                        return q;
                    }
                } else if (c1 == ' ') {
                    return p + 1;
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
            } else {
                return p + 1;
            }
        } else if (cl0 == CC_DIGIT) {
            size_t q = p + 1;
            int taken = 1;
            while (taken < 3 && q < end && (unsigned)(s[q] - '0') <= 9u) { q++; taken++; }
            if (__builtin_expect(taken == 3 || q >= end || s[q] < 0x80u, 1)) return q;
        } else if (c0 == '\n') {
            size_t q = p + 1;
            while (q < end && s[q] == '\n') q++;
            if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
            if (s[q] < 0x80u) return scan_ascii_ws_o200k(s, p, end, has_nfc);
        } else if (cl0 & CC_SPACE) {
            if (!(cl0 & CC_NL) && p + 1 < end && is_ascii_letter(s[p + 1])) {
                uint8_t c1 = s[p + 1];
                size_t q = p + 2;
                if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                    q = scan_ascii_upper(s, q + 1, end);
                }
                q = scan_ascii_lower(s, q, end);
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    if (q < end && s[q] == '\'') q += match_contraction(s, q, end);
                    return q;
                }
            } else if ((cl0 & CC_NL) || p + 1 >= end || s[p + 1] < 0x80u) {
                return scan_ascii_ws_o200k(s, p, end, has_nfc);
            }
        }
    }
    return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 1, 3, has_nfc);
}
#endif

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == BPE_REGEX_QWEN3 || BPE_ACTIVE_FAMILY == BPE_REGEX_LLAMA3
size_t bpe_next_pretoken_qwen3_llama3(
    const uint8_t *s, size_t p, size_t end, int max_digits, int has_nfc
) {
    uint8_t c0 = s[p];
    if (c0 == ' ' && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        } else if ((unsigned)(c1 - '0') <= 9u) {
            return p + 1;
        } else if (c1 < 0x80u && ASCII_CLASS[c1] == CC_PUNCT) {
            size_t q = p + 2;
            while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            }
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
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = scan_ascii_alpha(s, p + 2, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
        } else if (c1 < 0x80u) {
            if (ASCII_CLASS[c1] == CC_PUNCT) {
                size_t q = p + 2;
                while (q < end && s[q] < 0x80u && ASCII_CLASS[s[q]] == CC_PUNCT) q++;
                if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) {
                    while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                    return q;
                }
            } else if (c1 == '\n' || c1 == '\r') {
                size_t q = p + 2;
                while (q < end && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            } else {
                return p + 1;
            }
        }
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    } else if (c0 == '\'') {
        size_t clen = match_contraction(s, p, end);
        if (clen) return p + clen;
    }
    return bpe_next_pretoken_qwen3_llama3_slow(s, p, end, max_digits, has_nfc);
}
#endif

#if !defined(BPE_ACTIVE_FAMILY) || BPE_ACTIVE_FAMILY == BPE_REGEX_TEKKEN
size_t bpe_next_pretoken_tekken(const uint8_t *s, size_t p, size_t end, int has_nfc) {
    uint8_t c0 = s[p];
    if ((c0 == ' ' || (c0 < 0x80u && ASCII_CLASS[c0] == CC_PUNCT)) && p + 1 < end) {
        uint8_t c1 = s[p + 1];
        if (is_ascii_letter(c1)) {
            size_t q = p + 2;
            if (__builtin_expect(c1 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
                q = scan_ascii_upper(s, q + 1, end);
            }
            q = scan_ascii_lower(s, q, end);
            if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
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
    } else if (is_ascii_letter(c0)) {
        size_t q = p + 1;
        if (__builtin_expect(c0 <= 'Z' && q < end && (unsigned)(s[q] - 'A') <= 25u, 0)) {
            q = scan_ascii_upper(s, q + 1, end);
        }
        q = scan_ascii_lower(s, q, end);
        if (__builtin_expect(q >= end || s[q] < 0x80u, 1)) return q;
    } else if ((unsigned)(c0 - '0') <= 9u) {
        return p + 1;
    } else if (c0 == '\n') {
        size_t q = p + 1;
        while (q < end && s[q] == '\n') q++;
        if (__builtin_expect(q >= end || (s[q] < 0x80u && !(ASCII_CLASS[s[q]] & CC_SPACE)), 1)) return q;
    }
    return bpe_next_pretoken_o200k_tekken_slow(s, p, end, 0, 1, has_nfc);
}
#endif
