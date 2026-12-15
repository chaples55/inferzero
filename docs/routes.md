# Routes: every kernel and where it goes

Generated from the code by the Researcher on 2026-11-30, after the three checks of the migration plan (design
section 6.0a). One row per `__kernel` in `zero/kernels/*.cl` and per inline kernel in the engine, and one per product
computed off the GPU (a CPU or NPU function, the file marked `(CPU)` / `(NPU)`). A family rule gives each kernel its
turn, destination and check, and a new kernel without a row fails `tests/test_route_table.ps1`. When a route moves,
its row's status column changes (old default, both, new default, old deleted), with the commit.

| File | Kernel | Turn | Destination | Checked by | Status |
|---|---|---|---|---|---|
| `asr.cl` | `q3a_gather` | Phase 3: encoders | stays Qwen3-ASR's own kernel | contributor with Qwen3-ASR | old default |
| `asr.cl` | `q3a_heads` | Phase 3: encoders | stays Qwen3-ASR's own kernel | contributor with Qwen3-ASR | old default |
| `asr.cl` | `q3a_im2col` | Phase 3: encoders | stays Qwen3-ASR's own kernel | contributor with Qwen3-ASR | old default |
| `asr.cl` | `q3a_pos` | Phase 3: encoders | stays Qwen3-ASR's own kernel | contributor with Qwen3-ASR | old default |
| `attn_fx.cl` | `attn_fx` | Phase 2 (discrete) | attention on XMX, stays its own kernel | contributors, golden at depth | old default |
| `attn_fx16.cl` | `attn_fx16` | Phase 2 (discrete) | attention on XMX, stays its own kernel | contributors, golden at depth | old default |
| `decode.cl` | `amax_probe` | Phase 2 | stays: the start check of the head's argmax (engine_compact.h amax_selfcheck); the argmax itself becomes the head GEMV's epilogue | golden, runz --sample-check | old default |
| `decode.cl` | `decode_w8_sb` | Phase 2 (dense), item 7 (experts) | the weight loaders (W8 / H8 forms) | golden, gemm_check | old default |
| `decode.cl` | `decode_w8_sl` | Phase 2 (dense), item 7 (experts) | the weight loaders (W8 / H8 forms) | golden, gemm_check | old default |
| `decode.cl` | `decode_w8_vb` | Phase 2 (dense), item 7 (experts) | the weight loaders (W8 / H8 forms) | golden, gemm_check | old default |
| `decode.cl` | `gemv` | Phase 2 | GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table) | golden, gemm_check | old default |
| `decode.cl` | `gemv_mt` | Phase 2 | GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table) | golden, gemm_check | old default |
| `decode.cl` | `gemv_mt_v` | Phase 2 | GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table) | golden, gemm_check | old default |
| `decode.cl` | `gemv_v` | Phase 2 | GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table) | golden, gemm_check | old default |
| `decode.cl` | `h8r_decode` | Phase 2 (dense), item 7 (experts) | the weight loaders (W8 / H8 forms) | golden, gemm_check | old default |
| `decode_moe.cl` | `moe_down_q` | item 7 (Inkling 2 Mini and the 35B) | `expert_small` and ExpertTiles strategies | golden 35B / Inkling, gemm_check experts | old default |
| `decode_moe.cl` | `moe_gateup_q` | item 7 (Inkling 2 Mini and the 35B) | `expert_small` and ExpertTiles strategies | golden 35B / Inkling, gemm_check experts | old default |
| `decode_moe.cl` | `moe_rg` | item 7 (Inkling 2 Mini and the 35B) | `expert_small` and ExpertTiles strategies | golden 35B / Inkling, gemm_check experts | old default |
| `engine.h (inline)` | `probe` | - | stays: the int8 peak probe (`Engine::int8_tops`, DP4a and XMX forms) | - | old default |
| `engine.h (inline)` | `rd_block` | - | stays: the bandwidth probe | - | old default |
| `engine.h (inline)` | `rd_strip` | - | stays: the bandwidth probe | - | old default |
| `engine_npu.h (inline)` | `npu_gelu16` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (inline)` | `npu_merge` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (inline)` | `npu_norm16` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (inline)` | `npu_put` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (inline)` | `npu_rowq` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (inline)` | `npu_to16` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy's helpers; follow the W8 layout if the loaders change it | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `gdn_x.cl` | `gdn_chunk_x` | Phase 2 | the DeltaNet chain, stays its own kernel | golden; XMX forms: contributors | old default |
| `gdn_x.cl` | `gdn_chunk_x8` | Phase 2 | the DeltaNet chain, stays its own kernel | golden; XMX forms: contributors | old default |
| `gemm.cl` | `gemm` | Phase 1 wraps; Phase 2 (27B pilot) | dense GEMM strategies (`tile_dp4a`, `tile_xmx16`), the W8 / H8 GEMM forms | golden (laptop: DP4a, H8 on the 4B / 9B), gemm_check; XMX: contributors | old default |
| `gemm_x16.cl` | `act_half` | Phase 2 | `tile_f16` (or deleted if it never beats int8); `act_half` its prologue | contributors (140T) | old default |
| `gemm_x16.cl` | `gemm_x16` | Phase 2 | `tile_f16` (or deleted if it never beats int8); `act_half` its prologue | contributors (140T) | old default |
| `gemm_x8.cl` | `gemm_x8` | Phase 2 (8-lane XMX: the 140T, Alchemist) | `tile_xmx8` strategy | contributors (140T, A770), gemm_check | old default |
| `gemm_xw.cl` | `gemm_xw` | Phase 2 (discrete / 140T) | `wide_h8r` strategy | contributors (B-series, 140T, A770), xw_peak | old default |
| `gemm_xw8.cl` | `gemm_xw8` | Phase 2 (discrete / 140T) | `wide_h8r` strategy | contributors (B-series, 140T, A770), xw_peak | old default |
| `h8.cl` | `h8_act` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `h8.cl` | `h8_unwgl` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `h8.cl` | `h8_weights` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `h8.cl` | `h8r_act` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `h8.cl` | `h8r_colmax` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `h8.cl` | `h8r_weights` | Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not) | the H8 rotation as the GEMM prologue (activations) and the weight loader (weights) | golden 4B / 9B, gemm_check | old default |
| `moe.cl` | `moe_combine` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_down` | item 7 | deleted once no supported model uses GSQ legacy (owner: the 35B 2-bit GSQ file) | golden with a GSQ file | old default |
| `moe.cl` | `moe_gateup` | item 7 | deleted once no supported model uses GSQ legacy (owner: the 35B 2-bit GSQ file) | golden with a GSQ file | old default |
| `moe.cl` | `moe_gelu_mul` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_quant` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_route` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_route1` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_scan` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe.cl` | `moe_scatter` | item 7 | ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them) | golden 35B / Inkling, test_route | old default |
| `moe_xw8.cl` | `moe_xw8` | item 7 (8-lane XMX: the 140T, Alchemist) | ExpertTiles strategy, the experts' wide tile | contributors (A770, 140T) | old default |
| `ops.cl` | `conv_state_update` | Phase 2 | the DeltaNet chain (its own kernels, prologue / epilogue around them) | golden | old default |
| `ops.cl` | `gated_norm_h8r` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `gated_norm_quant` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `gdn_conv` | Phase 2 | the DeltaNet chain (its own kernels, prologue / epilogue around them) | golden | old default |
| `ops.cl` | `gdn_gates` | Phase 2 | the DeltaNet chain (its own kernels, prologue / epilogue around them) | golden | old default |
| `ops.cl` | `gdn_recur` | Phase 2 | the DeltaNet chain (its own kernels, prologue / epilogue around them) | golden | old default |
| `ops.cl` | `outch_add` | Phase 2 | opt-in (`ARC_OUTCH=1`, accuracy only): a product's missing part, the residual's outlier channel times the weight's column; a GEMM epilogue, or deleted, after the owners' coding task tests | KL against f32 (prompt and decode); the logits bit for bit with it off | old default |
| `ops.cl` | `rmsnorm_h8r` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `rmsnorm_quant` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `swiglu_quant` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `wcopy_w` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops.cl` | `wh_gelu_quant` | Phase 3: encoders | stays Whisper's; moves to the encoder's file (names table) | contributor with Whisper | old default |
| `ops.cl` | `wh_ln_quant` | Phase 3: encoders | stays Whisper's; moves to the encoder's file (names table) | contributor with Whisper | old default |
| `ops.cl` | `zfill_w` | Phase 2 | GEMM prologue / epilogue (norm, quantization, rotation) | golden, gemm_check fused forms | old default |
| `ops_attn.cl` | `attn_combine` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_decode` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_dsplit` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_fa` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_gate_h8r` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_gate_quant` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_prep` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_ps` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_q8` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `attn_split` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `mtp_concat` | Phase 2 (drafters) | MTP drafter step, stays its own kernel | golden mtp | old default |
| `ops_attn.cl` | `mtp_concat_hc` | Phase 2 (drafters) | MTP drafter step, stays its own kernel | golden mtp | old default |
| `ops_attn.cl` | `qsa_fa_combine` | Phase 2 | attention, stays its own kernel (prompt and decode forms) | golden at depth | old default |
| `ops_attn.cl` | `rope_table_q` | Phase 2 (shared by every model) | a prologue (the Qwen attention's RoPE table) | golden | old default |
| `ops_attn_g.cl` | `add_norm_quant` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `add_rmsnorm` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `attn_fa_g` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `attn_fa_gc` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `attn_fa_gh` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `attn_prep_g` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `ple_combine` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `ple_gate_quant` | Phase 3: Gemma 4 (and Spark-X re-checked then) | Gemma's attention, stays its own kernel; norms and PLE as prologue / epilogue | contributor with Gemma 4, tiny Gemma 4 model | old default |
| `ops_attn_g.cl` | `rmsnorm_inplace` | Phase 3: Nanbeige4.3 | Nanbeige inter-loop RMSNorm, stays its own kernel | tiny Nanbeige model, KL on real Nanbeige4.3-3B | old default |
| `ops_attn_g.cl` | `rope_table` | Phase 2 (shared by every model) | a prologue / epilogue (RoPE table, the head's softcap) | golden | old default |
| `ops_attn_g.cl` | `softcap_rows` | Phase 2 (shared by every model) | a prologue / epilogue (RoPE table, the head's softcap) | golden | old default |
| `ops_dflash.cl` | `dfl_add` | Phase 2 (drafters) | the DFlash2 drafter's own kernels; its products through the layer | golden dflash kind (to add) | old default |
| `ops_dflash.cl` | `dfl_attn` | Phase 2 (drafters) | the DFlash2 drafter's own kernels; its products through the layer | golden dflash kind (to add) | old default |
| `ops_dflash.cl` | `dfl_conv` | Phase 2 (drafters) | the DFlash2 drafter's own kernels; its products through the layer | golden dflash kind (to add) | old default |
| `ops_dflash.cl` | `dfl_kv_store` | Phase 2 (drafters) | the DFlash2 drafter's own kernels; its products through the layer | golden dflash kind (to add) | old default |
| `ops_dflash.cl` | `dfl_norm_rope` | Phase 2 (drafters) | the DFlash2 drafter's own kernels; its products through the layer | golden dflash kind (to add) | old default |
| `ops_ds41.cl` | `ds_attn` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_attn_comb` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_attn_gh` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_attn_split` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_block_max` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_cand_map` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_collapse` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_compress` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_engram` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_expand` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_ix_scores` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_ix_scores16` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_mix` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_mix_fin` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_mix_part` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_norm_rope` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_pend_store` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_ring_store` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_ds41.cl` | `ds_topk` | Phase 3: DeepSeek-V4.1 | its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue | tiny DeepSeek model (make_tiny_deepseek41), contributor | old default |
| `ops_flashnext.cl` | `asc_transpose` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `gemv_bf16` | Phase 2 (the Qwen4 pilot; the MoE routers of every model use them; Inkling's sinks and router in prompt chunks on the B-series, Alchemist and Meteor Lake, `ARC_INK_F32SG=2`) | `f32_small` strategy; file renamed (names table) | golden Qwen4 / 35B / Inkling | old default |
| `ops_flashnext.cl` | `gemv_f32` | Phase 2 (the Qwen4 pilot; the MoE routers of every model use them) | `f32_small` strategy; file renamed (names table) | golden Qwen4 / 35B / Inkling | old default |
| `ops_flashnext.cl` | `hc_combine` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_combine_rms` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_down1` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_gate_mean_quant` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_gemm_f32` | Phase 2 (the Qwen4 pilot, its dense strategies) | the dense tile strategy on f32 / bf16 rows (the HC mixers' prompt form, PLE's key and value) | golden Qwen4; contributor with Flash Next | old default |
| `ops_flashnext.cl` | `hc_gemm_q8s` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_lo_quant` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_lo_quant_res` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_mean` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_norm_quant` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_up1` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `hc_xn_quant_res` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `ple_conv_add` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `ple_gate` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `ple_hist_update` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_pool` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_q` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_score` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_score_rt` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_select` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_tail` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_flashnext.cl` | `qsa_tq` | Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6) | its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small` | golden Qwen4; contributor with Flash Next, tiny Flash Next model | old default |
| `ops_gdn.cl` | `gdn_chunk` | Phase 2 | the DeltaNet chain, stays its own kernel | golden; XMX forms: contributors | old default |
| `ops_inkling.cl` | `dsp_addb` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_attn` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_block_init` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_cat` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_fold` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_gate` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_kv_store` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_mix` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_qk` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_select` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_topk` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `dsp_w1_gather` | item 7 (Inkling) | the DSpark drafter's own kernels; its products through the layer | golden dspark kind (to add) | old default |
| `ops_inkling.cl` | `ink_add` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_attn` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_attn_dec` | item 7 (Inkling) | opt-in (`ARC_INK_ATTN_DEC=1`): the decode attention, the keys in chunks over many work-groups; kept as the decode form or deleted with item 7 | KL against f32 (generation, the old kernel and this one each against f32); golden Inkling with it off | old default |
| `ops_inkling.cl` | `ink_attn_merge` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_attn_pp` | item 7 (Inkling) | on by default on integrated GPUs (`ARC_INK_ATTN_PP=0` off, `=1` discrete cards too): the prompt attention one sub-group a row and query head; kept as the prompt form or deleted with item 7 | KL against f32 (prompt chunks); golden Inkling with ARC_INK_ATTN_PP=0 | old default |
| `ops_inkling.cl` | `ink_attn_pt` | item 7 (Inkling) | the default on the B-series (`tile=2`, V fetched ahead), Alchemist and Meteor Lake (`tile=1`) since 2026-12-15 (`ARC_ATTN_PLAN=tile=0` off): the prompt attention with 16 keys a tile, one row a sub-group; kept as the prompt form or deleted with item 7 | KL against f32 (prompt chunks, code past the 1,024-key window and prose); `test_ink_attn`; golden Inkling with it off | old default |
| `ops_inkling.cl` | `ink_attn_ps` | item 7 (Inkling) | opt-in (`ARC_INK_ATTN_PS=S`): the prompt attention with each row's keys in slices of one work-group; kept as the prompt form or deleted with item 7 | KL against f32 (prompt chunks); golden Inkling with it off | old default |
| `ops_inkling.cl` | `ink_attn_qb` | item 7 (Inkling) | opt-in (`ARC_INK_ATTN_QB=1`): the prompt attention in query blocks, flash-attention style; kept as the prompt form or deleted with item 7 | KL against f32 (prompt chunks); golden Inkling with it off | old default |
| `ops_inkling.cl` | `ink_conv` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_conv1` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_conv1x2` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_conv1k` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_conv_commit` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_conv_state` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_convk` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_ctrl_apply` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_ctrl_fused` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_ctrl_fused3` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_ctrl_fused_t` | item 7 (Inkling) | opt-in (`ARC_INK_CTRL_TILE=1`; `=RTxRE` its rows and outputs a work-item, by kind: 6 x 4 on the B-series, 8 x 3 on Alchemist and Meteor Lake, else 8 x 2): the controller's gates for prompt chunks as a tiled product, the same values bit for bit; the default once a hash check shows it | golden Inkling with it on and off (bit for bit) | old default |
| `ops_inkling.cl` | `ink_expert_mv` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_expert_sum` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_kv_store` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mask_logits` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mix` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mix_out` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mix_sums` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mm_f32` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_mm_f32_sg` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_moe_out` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rms2` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rms2_quant` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rms2_quant3` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rmsnorm` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rmsnorm_quant` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rmsnorm_quant3` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_route` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rows` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_rows_kv` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_situ` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_inkling.cl` | `ink_take` | item 7 (Inkling) | Inkling's chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs | golden Inkling | old default |
| `ops_vit.cl` | `a4_attn` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `a4_glu_dw` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `a4_norm_axpy` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `a4_silu` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_clamp` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_geglu` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_norm` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_norm_add` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_pool` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_qkv` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_qkv_hd` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `g4v_std` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_add` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_attn_rows` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_bias_act` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_gemm_f16` | Phase 3: encoders | `f16_encoder` strategy | contributor with vision models | old default |
| `ops_vit.cl` | `vit_ln` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_qkv_rope` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `ops_vit.cl` | `vit_quant_pad` | Phase 3: encoders | stays the vision / audio tower's own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`) | contributor with vision / audio models | old default |
| `tp.cl` | `tp_add` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_half` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_moe_combine` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_moe_mask` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_moe_scatter` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_moe_tiles1` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_pack` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_rs_add` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_rs_add_r` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `tp.cl` | `tp_rs_sum` | with each model's split (3.15) | the device sum post-op (generation and prompt forms) | golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs | old default |
| `whisper.cl` | `wh_bias` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_bias_gelu` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_bias_res` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_ckv_pack` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_cross_comb` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_cross_part` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_embed` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_h2f` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_im2col1` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_im2col2` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_kv_copy` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_kv_store` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_layernorm` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_qkv_split` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `whisper.cl` | `wh_self_attn` | Phase 3: encoders | stays Whisper's own kernel (its GEMM: `f16_encoder`) | contributor with Whisper | old default |
| `engine_hostcpu.h (CPU)` | `host_cpu_gemv` | Phase 2 | the `host_cpu` strategy: one token's GEMV of a matrix kept in host memory, computed by the CPU (`ARC_HOST_CPU`, the discrete default) | golden with host weights (`ARC_HOST_WEIGHTS_GB`), gemm_check | old default |
| `engine_npu.h (NPU)` | `npu_gemma_ffn` | Phase 3: Gemma 4 | the `npu` strategy for Gemma 4's FFN | laptop (Meteor Lake NPU), golden Gemma 4 with the NPU on | old default |
| `engine_npu.h (NPU)` | `npu_qkv_start` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy for q / k / v, overlapped with the GPU | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_npu.h (NPU)` | `npu_rows` | Phase 2 (the 27B's `mtl-npu` setup) | the `npu` strategy: a dense product's rows on the Meteor Lake NPU | laptop (Meteor Lake NPU), golden with the NPU on | old default |
| `engine_xcpu.h (CPU)` | `xcpu_run` | item 7 | ExpertTiles' `cpu_experts` strategy: the experts the GPU cache misses, computed by the CPU (`ARC_XCPU`) | golden 35B with `ARC_XCPU=1`, gemm_check experts | old default |
| `whisper_npu.h (NPU)` | `WhisperNpuEncoder` | Phase 3: encoders | stays Whisper's encoder graphs on the NPU (`transcribez --device npu`) | laptop (Meteor Lake NPU), Whisper's transcript against the GPU's | old default |
