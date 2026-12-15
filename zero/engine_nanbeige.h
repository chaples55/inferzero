// Nanbeige4.3 looped dense Transformer (GGUF arch "nanbeige"): physical layers 0 .. n_layer_phys - 1 looped
// num_loops times (n_layer = n_layer_phys * num_loops logical layers), each logical layer owning its own f16 K / V
// cache while sharing the physical layer's GPU weights (stored once on layers_[0 .. n_layer_phys - 1]).
// Inter-loop RMSNorm with output_norm.weight runs after each loop boundary when !skip_loop_final_norm (matching
// modeling_nanbeige.py and llama.cpp src/models/nanbeige.cpp). No QK-norm; adjacent-pair NORM RoPE (-DROPE_NORM).
// A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
// Hooks outside this file (CONTRIBUTING.md 3.3):
//   zero/engine_setup.h    (load_hparams, kv_v4r, weight size scan)
//   zero/engine_load.h     (build_kernels, load_weights, --split layer guard, MTP skip)
//   zero/engine_alloc.h    (rope_tab_ allocation)
//   zero/engine.h          (Hparams fields, q2_init, run_layer, #include)
//   zero/engine_slots.h    (kv_pos_bytes)
//   zero/engine_sessions.h (state_flags, frows_est)
//   zero/mgpu/engine_tp_shard.h (--gpus guard)
//   zero/xe2/engine_xe2.h  (H8 / 140T guards when ARC_NB_Q2=1)

  cl_kernel k_rmsnorm_inplace_ = nullptr;
  cl_kernel k_nb_prep_ = nullptr, k_nb_fa_g_ = nullptr, k_nb_fa_gc_ = nullptr, k_nb_fa_gh_ = nullptr;

  static bool nb_q2_wanted() {
    static const bool on = getenv("ARC_NB_Q2") && atoi(getenv("ARC_NB_Q2")) != 0;
    return on;
  }

  void load_hparams_nanbeige() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("nanbeige: missing hparam " + k);
      return (int)v;
    };
    hp.nanbeige = true;
    static const bool kf32 = getenv("ARC_Q3_KF32") && atoi(getenv("ARC_Q3_KF32")) != 0;
    kf16_ = !kf32;
    hp.n_layer_phys = I("block_count");
    hp.num_loops = I("num_loops", 1);
    hp.skip_loop_final_norm = f_.get_int(a + ".skip_loop_final_norm", 0) != 0;
    if (hp.n_layer_phys <= 0 || hp.num_loops <= 0 || hp.n_layer_phys > 4096 ||
        (int64_t)hp.n_layer_phys * hp.num_loops > 4096)
      throw std::runtime_error("nanbeige: invalid block_count / num_loops in the GGUF");
    hp.n_layer = hp.n_layer_phys * hp.num_loops;
    hp.n_embd = I("embedding_length");
    hp.n_ff = I("feed_forward_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count", hp.head_dim);
    hp.full_attn_interval = 1;  // (every logical layer is full attention)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 1.2e8);
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("nanbeige: invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)
      throw std::runtime_error("nanbeige: token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    if (hp.head_dim != 128 || hp.n_rot != hp.head_dim || I("attention.value_length", 128) != 128 || hp.n_embd % 256 ||
        hp.n_ff % 256 || hp.n_head % hp.n_head_kv || (hp.n_head * hp.head_dim) % 256)
      throw std::runtime_error("nanbeige: unsupported model dimensions");
    if (!opt.attn_int8) throw std::runtime_error("f32 attention (--attn-f32) does not support Nanbeige models");
    if (opt.pp_size > 1)
      throw std::runtime_error("layer split (--split layer) does not support looped Nanbeige models yet");
  }

  void load_weights_nanbeige() {
    layers_.resize(hp.n_layer);
    const size_t kvb = (size_t)hp.n_head_kv * ctx * hp.head_dim;
    for (int il = 0; il < hp.n_layer; ++il) {
      Layer& L = layers_[il];
      L.il = il;
      // Distinct float K/V cache per logical layer (f16 K when kf16_, f16 V)
      L.nkv = hp.n_head_kv;
      L.hd = hp.head_dim;
      L.cap = ctx;
      L.i8 = false;
      L.kq = buf(64);
      L.vq = buf(64);
      L.ksc = buf(64);
      L.vsc = buf(64);
      L.kc = buf(kvb * kc_bytes());
      L.vc = buf(kvb * 2);
      fill(L.kc, kvb * kc_bytes());
      fill(L.vc, kvb * 2);
      // (logical loop passes reuse physical weights of layers_[il % n_layer_phys])
      if (il >= hp.n_layer_phys) continue;
      const std::string p = "blk." + std::to_string(il) + ".";
      L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
      L.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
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
  }

  void nanbeige_loop_norm(int T) {
    if (!k_rmsnorm_inplace_) k_rmsnorm_inplace_ = kernel("ops", "", "rmsnorm_inplace");
    int K = hp.n_embd;
    float eps = hp.eps;
    set_args(k_rmsnorm_inplace_, 0, x_, out_norm_, K, eps);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    run("loop_norm", k_rmsnorm_inplace_, 2, gws, lws);
  }

  void layer_nanbeige_attn(Layer& L, Layer& W, int T, int Mp) {
    const int E = hp.n_embd, nh = hp.n_head, nkv = hp.n_head_kv, hd = hp.head_dim, hpg = nh / nkv;
    const int ldq = (nh + 2 * nkv) * hd;
    const int a_in = act32_for(false);
    if (!W.wk.N) {
      rmsnorm_quant(x_, 0, W.attn_norm, E, Mp, T, a_in);
      linear("gemm_qkv", W.wq, Mp, big_, ldq, 0, false, a_in);
    } else {
      H8Share sh(this);
      rmsnorm_h8(x_, 0, W.attn_norm, E, Mp, T, a_in, W.wq);
      linear("gemm_q", W.wq, Mp, big_, ldq, 0, false, a_in);
      linear("gemm_k", W.wk, Mp, big_, ldq, nh * hd, false, a_in);
      linear("gemm_v", W.wv, Mp, big_, ldq, (nh + nkv) * hd, false, a_in);
    }
    if (!k_nb_prep_) {
      const std::string kdef = kf16_ ? " -DK_F16" : "";
      k_nb_prep_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + sb_opt(hd) +
                                     " -DRT_TABLE -DNO_QKNORM -DROPE_NORM" + kdef, "attn_prep_g");
    }
    auto prep = [&](int r0, int Tq, int p0) {
      float eps = hp.eps, base = hp.rope_base, qscale = 1.0f / std::sqrt((float)hd);
      int pp = p0, hv = 2, uff = 0, cap = ctx, nn = nh, nk = nkv, ld = ldq, TT = Tq, f16 = 3;
      const int saved = pos;
      pos = p0;
      cl_mem rt = rope_table(1, hd, base, nullptr, Tq);
      pos = saved;
      set_args(k_nb_prep_, 0, from(big_, (size_t)r0 * ldq * 4), ld, nn, nk, hv, W.attn_norm, W.attn_norm, TT, pp, eps,
               base, W.attn_norm, uff, qscale, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, rt);
      set_args(k_nb_prep_, 22, f16, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc);
      size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Tq}, lws[2] = {16, 1};
      run("attn_prep", k_nb_prep_, 2, gws, lws);
    };
    auto fa = [&](int r0, int n, int p0) {
      int cp = ctx, nn = nh, nk = nkv, pp = p0, MM = n, w = 0, nlo = -1, nhi = -1;
      if (n <= 8) {
        const int gq = gq_div(hpg, 4);
        if (!k_nb_fa_g_) {
          const std::string kdef = kf16_ ? " -DK_F16" : "";
          const std::string fd = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) +
                                 " -DGQ=" + std::to_string(gq) + kdef;
          k_nb_fa_g_ = kernel("ops", fd, "attn_fa_g");
          k_nb_fa_gc_ = kernel("ops", fd, "attn_fa_gc");
        }
        const int nb = (p0 + n - 1) / 16 + 1;
        int ns = std::min(64, (nb + 7) / 8);
        if (!fa_part_) fa_part_ = buf((size_t)8 * hp.n_head * 64 * (hp.head_dim + 2) * 4);
        set_args(k_nb_fa_g_, 0, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc, cp, nn, nk, pp, MM,
                 from(o_, (size_t)r0 * nh * hd * 4), w, nlo, nhi, ns, fa_part_);
        size_t gws[3] = {16, (size_t)(nh / gq), (size_t)n * ns}, lws[3] = {16, 1, 1};
        launch_flops(attn_f_bytes(nkv, hd, p0 + n, n, nh), attn_ops(nh, hd, p0, n, 0));
        run("attention", k_nb_fa_g_, 3, gws, lws);
        set_args(k_nb_fa_gc_, 0, fa_part_, nn, pp, MM, from(o_, (size_t)r0 * nh * hd * 4), w, nlo, nhi);
        size_t g2[3] = {(size_t)hd, (size_t)nh, (size_t)n};
        run("attention", k_nb_fa_gc_, 3, g2, nullptr);
        return;
      }
      const int fs = 2, gr = std::clamp(64 / (hpg * (hd / fs / 16)), 1, 4), kb = hpg * gr <= 8 ? 2 : 1;
      if (!k_nb_fa_gh_) {
        const std::string kdef = kf16_ ? " -DK_F16" : "";
        k_nb_fa_gh_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DFA_GH" + kdef + " -DHD=" + std::to_string(hd) +
                                        " -DHPG=" + std::to_string(hpg) + " -DFS=" + std::to_string(fs) + " -DGR=" +
                                        std::to_string(gr) + " -DKB=" + std::to_string(kb), "attn_fa_gh");
      }
      set_args(k_nb_fa_gh_, 0, from(qf_, (size_t)r0 * nh * hd * 4), L.kc, L.vc, cp, nn, nk, pp, MM,
               from(o_, (size_t)r0 * nh * hd * 4), w, nlo, nhi);
      size_t gws[3] = {(size_t)16 * fs, (size_t)nkv, (size_t)(n + gr - 1) / gr}, lws[3] = {(size_t)16 * fs, 1, 1};
      launch_flops(attn_f_bytes(nkv, hd, p0 + n, n, nh), attn_ops(nh, hd, p0, n, 0));
      run("attention", k_nb_fa_gh_, 3, gws, lws);
    };
    if (!batch_.empty()) {
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        prep(q.row, q.n, q.pos);
        fa(q.row, q.n, q.pos);
      }
      rt_pos_[1] = -1;
    } else {
      prep(0, T, pos);
      fa(0, T, pos);
    }
    const int a_out = act32_for(true);
    quant_rows(o_, nh * hd, Mp, T, a_out);
    linear("gemm_o", W.wo, Mp, x_, E, 0, 1, a_out);
  }

  void nanbeige_layer(Layer& L, int T, int Mp) {
    Layer& W = layers_[L.il % hp.n_layer_phys];
    layer_nanbeige_attn(L, W, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    layer_ffn(W, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    if (!hp.skip_loop_final_norm && (L.il + 1) % hp.n_layer_phys == 0 && L.il + 1 < hp.n_layer)
      nanbeige_loop_norm(T);
    if (dfl_) dfl_capture(L.il, T, Mp);
  }
