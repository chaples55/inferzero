// Spark-X2.5 / Spark-X2.6 dense Transformer (GGUF arch "spark2_5"): hybrid 3:1 SWA (window 512) + full attention,
// head_dim = 256, no QK-norm, dual NEOX RoPE (full 256-dim on SWA layers, partial 64-dim on full layers), head-wise
// sigmoid attention output gate (attn_gate.weight [E, nh] via linear_f32), exact erf GeGLU FFN (gelu = 2).
// Shares float SWA/global attention (gemma4_fa_run in zero/engine_gemma.h) and multi-GPU TP/PP infrastructure.
// A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
// Hooks outside this file (CONTRIBUTING.md 3.3):
//   zero/engine_setup.h         (load_hparams, kv_v4r)
//   zero/engine_load.h          (build_kernels, load_weights, --dflash refusal)
//   zero/engine_alloc.h         (alloc_spark)
//   zero/engine.h               (Hparams fields, q2_init, run_layer, #include)
//   zero/engine_gemma.h         (shared gemma4_fa_run)
//   zero/engine_sessions.h      (state_flags, kv_est)
//   zero/engine_slots.h         (kv_pos_bytes)
//   zero/xe2/engine_xe2.h       (unmeasured H8 presets off)
//   zero/mgpu/tp_rules.h        (Block::SparkAttention, Unit::AttnQkv)
//   zero/mgpu/engine_tp_shard.h (--gpus TP support)

  std::vector<cl_mem> spark_gate_w_;
  cl_mem spark_h_ = nullptr, spark_g_ = nullptr;
  cl_kernel k_sp_prep_swa_ = nullptr, k_sp_prep_full_ = nullptr;
  cl_kernel k_sp_gate_quant_ = nullptr;

  void load_hparams_spark() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("spark2_5: missing hparam " + k);
      return (int)v;
    };
    hp.spark = true;
    hp.swa_rings = true;
    static const bool kf32 = getenv("ARC_Q3_KF32") && atoi(getenv("ARC_Q3_KF32")) != 0;
    kf16_ = !kf32;
    hp.n_layer = I("block_count");
    hp.n_layer_kv = hp.n_layer;
    hp.n_embd = I("embedding_length");
    hp.n_ff = I("feed_forward_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.head_dim = I("attention.key_length", 256);
    hp.hd_swa = hp.head_dim;
    hp.hd_full = hp.head_dim;
    hp.n_rot = I("rope.dimension_count", 64);
    hp.n_rot_swa = I("rope.dimension_count_swa", hp.head_dim);
    hp.n_swa = I("attention.sliding_window", 512);
    hp.full_attn_interval = 1;
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 5000000.0);
    hp.rope_base_swa = (float)f_.get_float(a + ".rope.freq_base_swa", 10000.0);
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("spark2_5: invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)
      throw std::runtime_error("spark2_5: token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    // Leave hp.kv_heads empty (uniform hp.n_head_kv across all layers) so TP shards see their sliced n_head_kv.
    hp.swa.assign(hp.n_layer, 0);
    if (const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern")) {
      if ((int)pat->size() != hp.n_layer)
        throw std::runtime_error("spark2_5: sliding_window_pattern length != block_count");
      for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = (*pat)[i] ? 1 : 0;
    } else {
      for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = ((i + 1) % 4 != 0) ? 1 : 0;
    }
    if (hp.head_dim != 256 || hp.n_rot_swa != 256 || (hp.n_rot != 64 && hp.n_rot != 256) ||
        I("attention.value_length", 256) != 256 || hp.n_embd % 256 || hp.n_ff % 256 || hp.n_head % hp.n_head_kv ||
        (hp.n_head * hp.head_dim) % 256)
      throw std::runtime_error("spark2_5: unsupported model dimensions");
    if (!opt.attn_int8) throw std::runtime_error("f32 attention (--attn-f32) does not support Spark2.5 models");
  }

  void alloc_spark() {
    const size_t M = max_chunk;
    spark_h_ = buf(M * hp.n_embd * 4);
    spark_g_ = buf(M * hp.n_head * 4);
  }

  void load_weights_spark() {
    const int lb = std::max(0, opt.pp_begin), le = opt.pp_end < 0 ? hp.n_layer : std::min(opt.pp_end, hp.n_layer);
    layers_.resize(le - lb);
    spark_gate_w_.assign(le - lb, nullptr);
    swa_cap_ = std::min(ctx, (hp.n_swa + max_chunk + swa_margin() + 255) / 256 * 256);
    for (int il = lb; il < le; ++il) {
      Layer& L = layers_[il - lb];
      L.il = il;
      L.swa = hp.swa[il] != 0;
      L.nkv = hp.n_head_kv;
      L.hd = hp.head_dim;
      L.cap = L.swa ? swa_cap_ : ctx;
      L.i8 = false;
      const size_t kvb = (size_t)L.nkv * L.cap * L.hd;
      L.kq = buf(64);
      L.vq = buf(64);
      L.ksc = buf(64);
      L.vsc = buf(64);
      L.kc = buf(kvb * kc_bytes());
      L.vc = buf(kvb * 2);
      fill(L.kc, kvb * kc_bytes());
      fill(L.vc, kvb * 2);
      const std::string p = "blk." + std::to_string(il) + ".";
      L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
      L.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
      if (f_.find(p + "attn_qkv.weight")) {
        L.wq = load_w(p + "attn_qkv.weight");
        expect(L.wq, (hp.n_head + 2 * hp.n_head_kv) * hp.head_dim, hp.n_embd, p + "attn_qkv.weight");
      } else {
        const bool stack_qkv = f_.get(p + "attn_q.weight").type == f_.get(p + "attn_k.weight").type &&
                               f_.get(p + "attn_q.weight").type == f_.get(p + "attn_v.weight").type;
        if (stack_qkv) {
          L.wq = load_w_stack({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
          expect(L.wq, (hp.n_head + 2 * hp.n_head_kv) * hp.head_dim, hp.n_embd, p + "attn_q+k+v.weight");
        } else {
          L.wq = load_w(p + "attn_q.weight");
          L.wk = load_w(p + "attn_k.weight");
          L.wv = load_w(p + "attn_v.weight");
          expect(L.wq, hp.n_head * hp.head_dim, hp.n_embd, p + "attn_q.weight");
          expect(L.wk, hp.n_head_kv * hp.head_dim, hp.n_embd, p + "attn_k.weight");
          expect(L.wv, hp.n_head_kv * hp.head_dim, hp.n_embd, p + "attn_v.weight");
        }
      }
      {
        const GgufTensor& gt = T(p + "attn_gate.weight");
        if (gt.dims.size() != 2 || gt.dims[0] != (uint64_t)hp.n_embd || gt.dims[1] != (uint64_t)hp.n_head)
          throw std::runtime_error("spark2_5: unexpected shape for " + p + "attn_gate.weight");
        spark_gate_w_[il - lb] = load_f32(p + "attn_gate.weight");
      }
      L.wo = load_w(p + "attn_output.weight");
      expect(L.wo, hp.n_embd, hp.n_head * hp.head_dim, p + "attn_output.weight");
      if (f_.get(p + "ffn_gate.weight").type == f_.get(p + "ffn_up.weight").type) {
        L.gate = load_w_stack({p + "ffn_gate.weight", p + "ffn_up.weight"});
        expect(L.gate, 2 * hp.n_ff, hp.n_embd, p + "ffn_gate.weight + ffn_up.weight");
      } else {
        L.gate = load_w(p + "ffn_gate.weight");
        L.up = load_w(p + "ffn_up.weight");
        expect(L.gate, hp.n_ff, hp.n_embd, p + "ffn_gate.weight");
        expect(L.up, hp.n_ff, hp.n_embd, p + "ffn_up.weight");
      }
      L.down = load_w(p + "ffn_down.weight");
      expect(L.down, hp.n_embd, hp.n_ff, p + "ffn_down.weight");
      clFinish(cl_.queue);
    }
    if (!opt.dspark.empty()) load_spark_dspark(opt.dspark);
  }

  void layer_spark_attn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, nh = hp.n_head, nkv = L.nkv, hd = L.hd;
    const int ldq = (nh + 2 * nkv) * hd;
    const int a_in = act32_for(false);
    // Pre-attention RMSNorm: quantize for QKV AND write f32 normed hidden state to spark_h_ for attn_gate
    {
      h8_pre_live_ = false;
      float eps = hp.eps;
      int EE = E, MM = Mp, TT = T, r0 = 0, wh = 1, a32 = a_in;
      set_args(k_rmsnorm_, 0, x_, r0, L.attn_norm, EE, MM, TT, eps, aq_, asc_, absum_, spark_h_, wh, a32);
      size_t rgws[2] = {256, (size_t)Mp}, rlws[2] = {256, 1};
      run("rmsnorm_quant", k_rmsnorm_, 2, rgws, rlws);
    }
    if (!L.wk.N) {
      linear("gemm_qkv", L.wq, Mp, big_, ldq, 0, 0, a_in);
    } else {
      H8Share hs(this);
      linear("gemm_q", L.wq, Mp, big_, ldq, 0, 0, a_in);
      linear("gemm_k", L.wk, Mp, big_, ldq, nh * hd, 0, a_in);
      linear("gemm_v", L.wv, Mp, big_, ldq, (nh + nkv) * hd, 0, a_in);
    }
    // Head-wise attention output gate logits [T, nh] in f32
    const size_t li = (size_t)(&L - layers_.data());
    gemm::F32In ga;
    ga.in = spark_h_, ga.ld_in = E, ga.K = E, ga.w = spark_gate_w_[li], ga.wtype = (int)GGML_F32;
    ga.N = nh, ga.C = spark_g_, ga.ldc = nh, ga.T = T, ga.Mp = Mp, ga.tiles_from = 16;
    linear_f32("attn_gate", ga);

    const std::string kdef = kf16_ ? " -DK_F16" : "";
    if (!k_sp_prep_swa_) {
      k_sp_prep_swa_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + sb_opt(hd) +
                                         " -DRT_TABLE -DNO_QKNORM" + kdef, "attn_prep_g");
    }
    if (!k_sp_prep_full_) {
      const std::string rdef = hp.n_rot < hd ? " -DROT_DIM=" + std::to_string(hp.n_rot) : "";
      k_sp_prep_full_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + sb_opt(hd) +
                                          " -DRT_TABLE -DNO_QKNORM" + rdef + kdef, "attn_prep_g");
    }
    auto prep = [&](int r0, int Tq, int p0) {
      cl_kernel k = L.swa ? k_sp_prep_swa_ : k_sp_prep_full_;
      float eps = hp.eps, base = L.swa ? hp.rope_base_swa : hp.rope_base, qscale = 1.0f / std::sqrt((float)hd);
      int pp = p0, hv = 2, uff = 0, cap = L.cap, nn = nh, nk = nkv, ld = ldq, TT = Tq, f16 = 3;
      const int saved = pos;
      pos = p0;
      cl_mem rt = rope_table(L.swa ? 0 : 1, L.swa ? hp.n_rot_swa : hp.n_rot, base, nullptr, Tq);
      pos = saved;
      set_args(k, 0, from(big_, (size_t)r0 * ldq * 4), ld, nn, nk, hv, L.attn_norm, L.attn_norm, TT, pp, eps, base,
               L.attn_norm, uff, qscale, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, rt);
      set_args(k, 22, f16, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
      run("attn_prep", k, 2, gws, lws);
    };
    if (!batch_.empty()) {
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        prep(q.row, q.n, q.pos);
        gemma4_fa_run(L, q.row, q.n, q.pos, kdef);
        int& wh = slot_host_[q.slot].written_hi;
        wh = std::max(wh, q.pos + q.n);
      }
      rt_pos_[0] = rt_pos_[1] = -1;
    } else {
      prep(0, T, pos);
      gemma4_fa_run(L, 0, T, pos, kdef);
    }
    if (batch_.empty() && pos + T > written_hi_) written_hi_ = pos + T;
    // Fuse head-wise sigmoid gate with quantization for wo
    const int a_out = act32_for(true);
    {
      int nn = nh, MM = Mp, TT = T, a32 = a_out;
      set_args(k_sp_gate_quant_, 0, o_, spark_g_, nn, MM, TT, aq_, asc_, absum_, a32);
      if (wide_rows(T)) run_rows_wide("attn_gate_quant", k_sp_gate_quant_, nh * hd, T);
      else {
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("attn_gate_quant", k_sp_gate_quant_, 2, gws, lws);
      }
    }
    tp_out("gemm_o", L.wo, Mp, a_out);
  }

  void layer_spark_ffn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, F = hp.n_ff;
    const int a_in = act32_for(false);
    rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, a_in);
    if (!L.up.N) {
      linear("gemm_gate_up", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
    } else {
      H8Share hs(this);
      linear("gemm_gate", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
      linear("gemm_up", L.up, Mp, big_, 2 * F, F, 0, a_in);
    }
    const int a_dn = act32_for(false);
    {
      int gelu = 2, FF = F, MM = Mp, TT = T, fused = 0;  // exact erf GeGLU
      set_args(k_swiglu_, 0, big_, FF, MM, TT, aq_, asc_, absum_, a_dn, fused, gelu);
      run_rows_quant("swiglu_quant", F, T, Mp);
    }
    tp_out("gemm_down", L.down, Mp, a_dn);
  }

  void spark_layer(Layer& L, int T, int Mp) {
    layer_spark_attn(L, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    layer_spark_ffn(L, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    if (sp_dsp_) {
      const int keep = std::min(T, sp_dsp_tap_cap_), skip = T - keep;
      sp_dsp_tap(L.il, skip, keep);
      if (L.il == hp.n_layer - 1 && !spec_) sp_dsp_commit(0, keep, pos + skip);
    }
  }
