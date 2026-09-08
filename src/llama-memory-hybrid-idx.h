#pragma once

#include "llama-memory-hybrid.h"

#include "ggml-cpp.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    ~llama_memory_hybrid_idx() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // blk_bias asks for the bias per block instead: [n_blocks, n_tokens/ns, ns]
    // the caller then adds the attention mask, the only part of the bias that varies within a block
    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias) const;

    // LAB step B (env LAB_QSA_CACHE=1): resident pooled/rotated indexer keys, one f32 row per block per seq per layer.
    // CONSTRAINTS (documented, not enforced beyond the asserts): (1) one plan slot (qsa_plan_cur) = one compress-ratio group per
    // model; a second ratio would trip GGML_ASSERT(!pl.committed) (abort, not corruption); the ctor asserts the ratio is uniform.
    // (2) one decode thread per process: qsa_plan/set_input and the process-wide shadow registry + timer globals are unsynchronised.
    // (3) the cache is per llama_memory object; main and draft contexts each own theirs.
    // See PLAN-stepB.md. The per-ubatch scan runs once at graph build time (qsa_plan) and set_input copies from the plan.
    struct qsa_plan_t {
        uint32_t ratio = 0, n_kv = 0, n_ns = 0, n_blocks = 0, n_tps = 0;
        bool     blk_bias = false;
        bool     full = false;                     // too many new rows: graph pools everything and rewrites the whole cache
        uint32_t n_new_max = 0;                    // padded per-stream new-row budget used by the graph
        std::vector<int32_t> cell_blk, blk_cells, blk_pos;
        std::vector<float>   bias;
        std::vector<std::vector<int32_t>> new_rows; // per stream: block rows to pool in this ubatch
        std::vector<uint32_t> stream_seq;           // seq id per stream
        bool    ranked = false;
        bool    committed = false;                  // entries are written only when set_input runs (reserve graphs never do)
        int64_t ubatch_uid = -1;
    };
    bool qsa_cache_on() const { return qsa_cache_enabled; }
    ggml_tensor * qsa_cache_tensor(int32_t il) const;        // [idx_dim, n_blocks_max + 1, n_seq_max] f32, or nullptr
    uint32_t qsa_n_blocks_max() const { return qsa_nbmax; }
    // build-time: run the scan, decide the new rows, return the plan (kept until set_input copies it)
    // written_cells: per stream, the cells this ubatch writes (the slot info's idxs); replaces per-cell position searches
    const qsa_plan_t & qsa_plan(const llama_ubatch * ubatch, uint32_t ratio, bool blk_bias, uint32_t n_kv, uint32_t n_ns, const std::vector<std::vector<uint32_t>> * written_cells) const;
    // set-inputs time: copy the planned arrays, fill the incremental inputs (new_blk_idx I64 [n_new_max, ns], new_blk_cells I32
    // [r*n_new_max, ns], new_blk_pos I32 [4*n_new_max*ns]); all_idx I64 [n_blocks] is filled when the plan is full
    void set_input_qsa_planned(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos, ggml_tensor * bias,
                               ggml_tensor * new_blk_idx, ggml_tensor * new_blk_cells, ggml_tensor * new_blk_pos, ggml_tensor * all_idx,
                               uint32_t ratio) const;
    void qsa_cache_invalidate(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;  // p0 < 0: whole seq; seq_id < 0: all

private:
    // the shared scan body: writes the four arrays through raw pointers (tensor data or plan vectors)
    void scan_qsa(int32_t * dst_cell_blk, int32_t * dst_blk_cells, int32_t * dst_blk_pos, float * dst_bias,
                  int64_t n_kv, int64_t n_ns, int64_t n_blocks, const llama_ubatch * ubatch, uint32_t ratio, bool blk_bias,
                  std::vector<uint32_t> * stream_seq, bool * ranked_out) const;

    bool     qsa_cache_enabled = false;
    uint32_t qsa_nbmax = 0;
    uint32_t qsa_ratio = 0;                                                  // the uniform compress ratio, from the GGUF at init
    std::vector<ggml_tensor *> qsa_cache_l;                                  // per layer, nullptr where no indexer
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> qsa_ctxs_bufs;
    struct qsa_entry { int32_t cells[64]; int32_t pos[4]; bool valid; };     // r <= 64 asserted by the scan
    mutable std::vector<std::vector<qsa_entry>> qsa_entries;                  // [seq][row]
    mutable std::vector<std::vector<int32_t>>   qsa_row_pos;                  // [seq][row]: block first position for range erase
    mutable qsa_plan_t qsa_plan_cur;

    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context() = default;

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias) const;

    // LAB step B pass-throughs
    const llama_memory_hybrid_idx * get_mem_hybrid_idx() const { return mem; }
    uint32_t get_idx_s0() const;   // first stream (seq) of the current indexer slot info

private:
    const llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;
};

// LAB timer accessor (experiment)
void llama_lab_qsa_times(int64_t * ns, int64_t * calls);

// LAB step B shadow validator registry: filled by the graph builder, consumed by llama_context after compute
struct llama_lab_qsa_shadow_item { int il; ggml_tensor * full; ggml_tensor * cache; int64_t n_blocks; int64_t n_stream; int64_t s0; ggml_tensor * topk = nullptr; ggml_tensor * topk_full = nullptr; };
std::vector<llama_lab_qsa_shadow_item> & llama_lab_qsa_shadow_list();
