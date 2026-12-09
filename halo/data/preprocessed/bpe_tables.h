/*
 * Internal task descriptors and pthread table-builder prototypes shared by
 * bpe_model.c, bpe_model_meta.c, bpe_vocab_parse.c, bpe_vocab_insert.c, bpe_direct.c, and bpe_merges.c.
 */
#ifndef HALO_BPE_TABLES_H
#define HALO_BPE_TABLES_H

#include "bpe_types.h"

typedef struct {
    uint64_t hash;
    uint64_t k64;
    uint32_t off;
    uint32_t len;
    int32_t  id;
    int32_t  _pad;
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
    RawVocabRec   *recs;
    size_t         count;
    size_t         cap;
    size_t         seg_counts[16];
    size_t         seg_off[17];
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
    const uint64_t       *merged_id_bits;
    int32_t               is_sp_mode;
    int32_t               verify_merges;
    ByteBuf               arena;
    RawVocabRec          *recs;
    size_t                count;
    size_t                seg_counts[16];
    size_t                seg_off[17];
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
    MergeRec        *recs;
    size_t           count;
    size_t           cap;
    uint32_t         entries_total;
    size_t           seg_counts[16];
    size_t           seg_off[17];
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
    uint64_t       *merged_id_bits;
} MergeInsertTask;

#define BPE_MERGED_ID_BITS_MAX 262144u
#define BPE_MERGED_ID_WORDS    (BPE_MERGED_ID_BITS_MAX / 64u)

int bpe_radix_partition_vocab_recs(
    RawVocabRec **recs_p, size_t count, const size_t seg_counts[16], size_t seg_off[17]
);
int bpe_vocab_seg_insert(
    VocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h, uint64_t k64
);
void bpe_direct_seg_insert(
    DirectVocabSlot *slots, uint32_t seg_mask, uint32_t seg_shift, uint32_t seg_and,
    const uint8_t *arena, uint32_t off, uint32_t len, int32_t id, uint64_t h, uint64_t k64
);
void bpe_sp_cp_populate(SpCpSlot *slots, uint32_t mask, const VocabSliceTask *slices, int32_t num_slices);
int bpe_build_added_tokens(
    BpeModel *m,
    const uint8_t *added_data,
    const int32_t *added_offsets,
    const int32_t *added_ids,
    int32_t num_added,
    int is_sp_mode
);
void bpe_build_ascii_pair_rows(BpeModel *m, int row_start, int row_end);
void *bpe_vocab_parse_worker(void *arg);
void *bpe_vocab_insert_worker(void *arg);
void *bpe_direct_decode_worker(void *arg);
void *bpe_direct_insert_worker(void *arg);
void *bpe_merge_parse_worker(void *arg);
void *bpe_merge_insert_worker(void *arg);

#endif
