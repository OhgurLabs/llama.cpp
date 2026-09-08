# Step B implementation plan — resident pooled/rotated QSA indexer keys (golden-scoped, flag LAB_QSA_CACHE=1, default OFF)
Tree: branch lab-stepb, the golden commit 2f97fdd via the timer commits (67252c4; timers env-gated). Same cmake as golden.

1. DATA (llama_memory_hybrid_idx, per attention layer with compress ratio r=4, per SEQ = stream, since kv_unified is off):
   - GPU: f32 tensor qsa_pool_l<il> [idx_dim=128, n_blocks_max+1, n_seq_max] on the layer's device (model.dev_layer(il)), where
     n_blocks_max = kv_size / r = 65,536 at 262k. f32 is REQUIRED: the score matmul (qwen4exp.cpp:856) consumes the f32 tensor at :841
     and the trace shows single-precision GEMMs; any narrower dtype breaks bit-equality. 33.5 MB per layer per seq; 403 MB per device
     on golden (3 attention layers x 4 seqs). Row n_blocks_max is a scratch row for padded (no-op) updates.
   - Host: per (layer-independent!) seq, per block row b in [0, n_blocks): entry = { cells[r] as emitted in blk_cells, pos[4] as emitted
     in blk_pos }. The pooled value of row b is a pure function of that tuple and the raw keys of those cells, so the tuple IS the
     validity key. Rows are treated uniformly, including the spare (dead) block and zero-filled unused rows (they read cell 0), so the
     cache is bit-equal for EVERY row 0..n_blocks-1 and the validator needs no live mask.
2. VALIDITY / "POOLED BIT" (no separate bit): row b of seq s is valid for this ubatch iff an entry exists, its tuple equals the tuple
   set_input_qsa just emitted, and none of its r cells is WRITTEN in this ubatch (cell written = its position is one of the ubatch's
   positions for that seq; cpy_k writes exactly those cells during the coming compute). Otherwise b is "new": it is pooled in this
   ubatch's graph and the entry is (re)written. Tail promotion is automatic: the block becomes a full group in the same ubatch its 4th
   member lands, gets a bid, is pooled in that graph, and the bias emitted by the same set_input_qsa call marks it non-tail; the
   spare block keeps the sentinel 1e9 (unchanged code path). The 256-cell padded region: n_blocks grows in steps of 64; new rows
   simply have no entry and are pooled once; the emitted arrays are unchanged (the old scan still runs and fills them).
3. HOOKS (host, set/clear): set = the per-ubatch pass inside set_input_qsa (runs after mctx->apply(), before compute; NOT cpy_k).
   clear = llama_memory_hybrid_idx::seq_rm (erase entries of that seq whose block position range [pos_b, pos_b+r) meets [p0,p1), or all
   of the seq when p0<0 / ranked mode), seq_cp (erase all entries of dst), seq_keep (erase every other seq), seq_add / seq_div (erase
   seq), clear() (erase all), state_read (erase seq: slot restore rewrites cells with no ubatch). MTP rejection = the server's
   seq_rm(pos_next, -1) every step -> only the tail rows are erased (cheap); truncation into a completed block -> that block's rows
   are erased and, since re-append writes its cells, also caught by the written rule. Overwrite of a reused cell index at a new
   position without seq_rm cannot happen through the memory API (allocation always goes through apply()); the written rule covers it.
4. GRAPH (qwen4exp.cpp build_qsa_top_k, flag on): inputs new_blk_idx [n_new_max, n_stream] I64, new_blk_cells [r*n_new_max, n_stream]
   I32, new_blk_pos [4*n_new_max*n_stream] I32 (padded entries -> scratch row, cells 0, pos 0). members = get_rows(k_all, new_blk_cells);
   pooled_new = the SAME op sequence as :823-841 (4 slice-adds in i order, scale 1/r, rms_norm, rope_multi) on [128, n_new, n_stream];
   ggml_set_rows(cache, pooled_new, new_blk_idx) expanded into gf BEFORE the score matmul (same ordering guarantee as cpy_k/get_k);
   score = mul_mat(view of cache [128, n_blocks, n_stream] at stream offset s0, q). n_new_max is padded to a multiple of 32 so graph
   shapes stay stable across steps. s0 from the idx cache context's current sinfo (new accessor).
5. SHADOW VALIDATOR (LAB_QSA_SHADOW=1): the graph also builds the old full path (:814-841) and marks it output; after compute the
   context downloads both (f32) and memcmps every row 0..n_blocks-1 per stream and layer; first mismatch aborts naming layer /
   stream / block / element. LAB_QSA_FAULT=<layer:stream:block> flips one cached element after the update (proves the validator fails).
6. COMMITS: (a) this plan; (b) memory: cache tensors, entries, hooks, new-list emission; (c) graph path + s0 accessor; (d) shadow +
   fault injection; (e) results. Tests at small context first (-c 32768, 4 seats) under the validator, then the adversarial suite at
   depth, then VRAM assertion, then the ON/OFF windows.

## Constraints (fix v, 2026-09-09)
- ONE plan slot: qsa_plan_cur serves one compress-ratio group; a model with two ratios trips GGML_ASSERT(!pl.committed). Uniform ratio asserted at init.
- ONE decode thread per process: the plan/commit pair, the shadow registry and the timer globals are unsynchronised.
- Graph reuse (fix ii): can_reuse recomputes the plan and reuses the graph when mode and padded new-row count match; set_input copies from that plan.
