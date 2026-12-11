/*
 * Parallel pthread workers for parsing BPE vocab JSON slices and radix partitioning.
 */
#include "bpe_tables.h"

int bpe_radix_partition_vocab_recs(
    RawVocabRec **recs_p, size_t count, const size_t seg_counts[16], size_t seg_off[17]
) {
    size_t cur[16];
    size_t acc = 0;
    for (int s = 0; s < 16; s++) {
        seg_off[s] = acc;
        cur[s] = acc;
        acc += seg_counts[s];
    }
    seg_off[16] = acc;
    if (count == 0) return 0;
    RawVocabRec *sorted = (RawVocabRec *)malloc(count * sizeof(RawVocabRec));
    if (!sorted) return -1;
    const RawVocabRec *src = *recs_p;
    for (size_t i = 0; i < count; i++) {
        uint32_t seg = (uint32_t)(src[i].hash >> 60) & 15u;
        sorted[cur[seg]++] = src[i];
    }
    free(*recs_p);
    *recs_p = sorted;
    return 0;
}

void bpe_sp_cp_populate(SpCpSlot *slots, uint32_t mask, const VocabSliceTask *slices, int32_t num_slices) {
    for (int32_t t = 0; t < num_slices; t++) {
        const SpCpRec *recs = slices[t].sp_cps;
        size_t n = slices[t].sp_cp_count;
        for (size_t i = 0; i < n; i++) {
            uint32_t cp = recs[i].cp;
            uint32_t pos = (uint32_t)hash_u64((uint64_t)cp) & mask;
            for (;;) {
                SpCpSlot *sl = &slots[pos];
                if (sl->cp == 0u || sl->cp == cp) {
                    sl->cp = cp;
                    sl->id = recs[i].id;
                    break;
                }
                pos = (pos + 1u) & mask;
            }
        }
    }
}

void *bpe_vocab_parse_worker(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *s = t->json;
    size_t pos = t->start;
    size_t end = t->end;
    int is_sp = t->is_sp_mode;
    t->cap = (end - pos) / 12 + 256;
    t->recs = (RawVocabRec *)malloc(t->cap * sizeof(RawVocabRec));
    if (!t->recs || bpe_bytebuf_reserve(&t->arena, (end - pos) / 4 + 256) != 0) {
        t->err = -1;
        return NULL;
    }
    ByteBuf scratch = {0};
    while (pos < end) {
        skip_ws(s, end, &pos);
        if (pos >= end) break;
        if (s[pos] == '}') { t->err = -1; break; }
        const uint8_t *kptr = NULL;
        size_t klen = 0;
        if (bpe_parse_json_string_view_fast(s, end, &pos, &kptr, &klen, &scratch) != 0) {
            t->err = -1;
            break;
        }
        skip_ws(s, end, &pos);
        if (pos >= end || s[pos] != ':') { t->err = -1; break; }
        pos++;
        int32_t tid = 0;
        if (bpe_parse_json_int32_fast(s, end, &pos, &tid) != 0 || tid < 0) { t->err = -1; break; }
        if (t->count == t->cap) {
            size_t ncap = t->cap * 2;
            RawVocabRec *nr = (RawVocabRec *)realloc(t->recs, ncap * sizeof(RawVocabRec));
            if (!nr) { t->err = -1; break; }
            t->recs = nr;
            t->cap = ncap;
        }
        uint64_t k64 = 0;
        uint32_t koff = 0;
        uint64_t h;
        if (__builtin_expect(klen >= 1u && klen <= 8u, 1)) {
            k64 = bpe_load_u64_zpad(kptr, klen);
            h = hash_u64(k64 ^ ((uint64_t)klen * 0xbf58476d1ce4e5b9ULL)) | 1ULL;
        } else {
            koff = (uint32_t)t->arena.len;
            if (klen > 0u) {
                if (bpe_bytebuf_reserve(&t->arena, klen) != 0) { t->err = -1; break; }
                memcpy(t->arena.buf + koff, kptr, klen);
                t->arena.len += klen;
            }
            h = hash_bytes(kptr, klen);
        }
        RawVocabRec *rec = &t->recs[t->count++];
        rec->hash = h;
        rec->k64 = k64;
        rec->off = koff;
        rec->len = (uint32_t)klen;
        rec->id = tid;
        rec->_pad = 0;
        t->seg_counts[(uint32_t)(h >> 60)]++;

        if (is_sp && klen >= 2u && klen <= 4u && kptr[0] >= 0x80u) {
            uint32_t cp = 0;
            if (decode_utf8_cp(kptr, 0, klen, &cp) == klen) {
                if (t->sp_cp_count == t->sp_cp_cap) {
                    size_t ncap = t->sp_cp_cap ? t->sp_cp_cap * 2 : 512;
                    SpCpRec *np = (SpCpRec *)realloc(t->sp_cps, ncap * sizeof(SpCpRec));
                    if (!np) { t->err = -1; break; }
                    t->sp_cps = np;
                    t->sp_cp_cap = ncap;
                }
                t->sp_cps[t->sp_cp_count].cp = cp;
                t->sp_cps[t->sp_cp_count].id = tid;
                t->sp_cp_count++;
            }
        }

        skip_ws(s, end, &pos);
        if (pos < end && s[pos] == ',') pos++;
        else if (pos < end) { t->err = -1; break; }
    }
    free(scratch.buf);
    if (t->err == 0) {
        if (bpe_radix_partition_vocab_recs(&t->recs, t->count, t->seg_counts, t->seg_off) != 0) t->err = -1;
    }
    return NULL;
}
