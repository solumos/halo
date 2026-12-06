/*
 * Internal task descriptors and pthread table-builder prototypes shared by
 * bpe_model.c, bpe_tables.c, bpe_direct.c, and bpe_merges.c.
 */
#ifndef HALO_BPE_TABLES_H
#define HALO_BPE_TABLES_H

#include "bpe_types.h"

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  id;
    uint64_t hash;
} RawVocabRec;

typedef struct {
    uint64_t key;
    uint64_t hash;
    uint32_t rank;
    int32_t  merged;
} MergeRec;

typedef struct {
    uint32_t cp;
    int32_t  id;
} SpCpRec;

typedef struct {
    const uint8_t *json;
    size_t         start;
    size_t         end;
    int32_t        is_sp_mode;
    ByteBuf        arena;
    RawVocabRec   *seg_recs[16];
    size_t         seg_counts[16];
    size_t         seg_caps[16];
    size_t         count;
    SpCpRec       *sp_cps;
    size_t         sp_cp_count;
    size_t         sp_cp_cap;
    uint32_t       arena_base;
    int            err;
} VocabSliceTask;

typedef struct {
    VocabSlot      *v_map;
    uint32_t        seg_mask;
    uint32_t        seg_shift;
    uint32_t        seg_and;
    const uint8_t  *arena;
    VocabSliceTask *slices;
    int32_t         num_slices;
    uint32_t        seg_id;
    size_t          unique_inserted;
} VocabInsertTask;

typedef struct {
    const uint8_t        *v_arena;
    const VocabSliceTask *v_slice;
    const int16_t        *cp_to_byte;
    const BpeModel       *model;
    int32_t               is_sp_mode;
    int32_t               verify_merges;
    ByteBuf               arena;
    RawVocabRec          *seg_recs[16];
    size_t                seg_counts[16];
    size_t                seg_caps[16];
    size_t                count;
    uint32_t              arena_base;
    int                   too_long;
    int                   err;
} DirectDecodeTask;

typedef struct {
    DirectVocabSlot  *v_map;
    uint32_t          seg_mask;
    uint32_t          seg_shift;
    uint32_t          seg_and;
    const uint8_t    *arena;
    DirectDecodeTask *slices;
    int32_t           num_slices;
    uint32_t          seg_id;
} DirectInsertTask;

typedef struct {
    const uint8_t   *json;
    size_t           start;
    size_t           end;
    const VocabSlot *v_map;
    uint32_t         v_seg_mask;
    uint32_t         v_seg_shift;
    uint32_t         v_seg_and;
    const uint8_t   *v_arena;
    int32_t          is_sp_mode;
    uint8_t          sp_u_left[256];
    uint64_t         sp_cross[128][2];
    MergeRec        *seg_recs[16];
    size_t           seg_counts[16];
    size_t           seg_caps[16];
    size_t           count;
    uint32_t         entries_total;
    uint32_t         rank_base;
    int              err;
} MergeSliceTask;

typedef struct {
    MergeSlot      *merges;
    uint32_t        seg_mask;
    uint32_t        seg_shift;
    uint32_t        seg_and;
    MergeSliceTask *slices;
    int32_t         num_slices;
    uint32_t        seg_id;
} MergeInsertTask;

static inline void bpe_free_raw_vocab_segs(RawVocabRec *segs[16]) {
    for (int s = 0; s < 16; s++) {
        free(segs[s]);
        segs[s] = NULL;
    }
}

static inline void bpe_free_merge_segs(MergeRec *segs[16]) {
    for (int s = 0; s < 16; s++) {
        free(segs[s]);
        segs[s] = NULL;
    }
}

static inline int bpe_push_raw_vocab_seg(
    RawVocabRec *segs[16], size_t counts[16], size_t caps[16], size_t init_cap,
    uint32_t off, uint32_t len, int32_t id, uint64_t h
) {
    uint32_t seg = (uint32_t)(h >> 60) & 15u;
    size_t n = counts[seg];
    if (__builtin_expect(n == caps[seg], 0)) {
        size_t ncap = caps[seg] ? caps[seg] * 2u : init_cap;
        RawVocabRec *nr = (RawVocabRec *)realloc(segs[seg], ncap * sizeof(RawVocabRec));
        if (!nr) return -1;
        segs[seg] = nr;
        caps[seg] = ncap;
    }
    segs[seg][n].off = off;
    segs[seg][n].len = len;
    segs[seg][n].id = id;
    segs[seg][n].hash = h;
    counts[seg] = n + 1u;
    return 0;
}

static inline int bpe_push_merge_seg(
    MergeRec *segs[16], size_t counts[16], size_t caps[16], size_t init_cap,
    uint64_t key, uint64_t h, uint32_t rank, int32_t merged
) {
    uint32_t seg = (uint32_t)(h >> 60) & 15u;
    size_t n = counts[seg];
    if (__builtin_expect(n == caps[seg], 0)) {
        size_t ncap = caps[seg] ? caps[seg] * 2u : init_cap;
        MergeRec *nr = (MergeRec *)realloc(segs[seg], ncap * sizeof(MergeRec));
        if (!nr) return -1;
        segs[seg] = nr;
        caps[seg] = ncap;
    }
    segs[seg][n].key = key;
    segs[seg][n].hash = h;
    segs[seg][n].rank = rank;
    segs[seg][n].merged = merged;
    counts[seg] = n + 1u;
    return 0;
}

int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
);
void bpe_direct_seg_insert(
    DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h
);
void bpe_sp_cp_populate(SpCpSlot *slots, uint32_t mask, const VocabSliceTask *slices, int32_t num_slices);
void bpe_build_ascii_pair_rows(BpeModel *m, int row_start, int row_end);
void *bpe_vocab_parse_worker(void *arg);
void *bpe_vocab_insert_worker(void *arg);
void *bpe_direct_decode_worker(void *arg);
void *bpe_direct_insert_worker(void *arg);
void *bpe_merge_parse_worker(void *arg);
void *bpe_merge_insert_worker(void *arg);

#endif
