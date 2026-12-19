// Nanbeige4.3 looped dense Transformer (GGUF arch "nanbeige"): physical layers 0 .. n_layer_phys - 1 looped
// num_loops times (n_layer = n_layer_phys * num_loops logical layers), each logical layer owning its own KV cache
// while sharing the physical layer's GPU weights (stored once on nb_phys_[0 .. n_layer_phys - 1]).
// Inter-loop RMSNorm with output_norm.weight runs after each loop boundary when !skip_loop_final_norm (matching
// modeling_nanbeige.py and llama.cpp src/models/nanbeige.cpp), reusing ops_inkling.cl's ink_rmsnorm in place.
// Attention shares layer_qwen3_attn (zero/engine_qwen.h) with -DNO_QKNORM and -DROPE_NORM.
// A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
// Hooks outside this file (CONTRIBUTING.md 3.3):
//   zero/engine_setup.h         (load_hparams, kv_v4r, weight size scan)
//   zero/engine_load.h          (build_kernels, load_weights, --split layer, MTP skip)
//   zero/engine_alloc.h         (rope_tab_ allocation)
//   zero/engine.h               (Hparams fields, run_layer, #include)
//   zero/engine_qwen.h          (shared layer_qwen3_attn)
//   zero/engine_slots.h         (kv_pos_bytes)
//   zero/engine_sessions.h      (state_flags)
//   zero/gemm/strategies/attn.h (fx_hd = head_dim)
//   zero/xe2/engine_xe2.h       (head_dim for attn_q8/attn_fx, unmeasured H8 presets off)
//   zero/mgpu/engine_tp_shard.h (--gpus TP support)
//   zero/mgpu/engine_pp.h       (--split layer logical layer count)

  std::vector<Layer> nb_phys_;
  cl_kernel k_nb_loop_norm_ = nullptr;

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
  }

  void load_weights_nanbeige() {
    const int lb = std::max(0, opt.pp_begin), le = opt.pp_end < 0 ? hp.n_layer : std::min(opt.pp_end, hp.n_layer);
    layers_.resize(le - lb);
    nb_phys_.resize(hp.n_layer_phys);
    const size_t kvb = (size_t)hp.n_head_kv * ctx * hp.head_dim;
    const size_t scb = (size_t)hp.n_head_kv * ctx * 4;
    bool need_loop_norm = false;
    for (int il = lb; il < le; ++il) {
      Layer& L = layers_[il - lb];
      L.il = il;
      L.nkv = hp.n_head_kv;
      L.hd = hp.head_dim;
      L.cap = ctx;
      if (frows_) {
        L.i8 = false;
        L.kq = buf(64);
        L.vq = buf(64);
        L.ksc = buf(64);
        L.vsc = buf(64);
        L.kc = buf(kvb * kc_bytes());
        L.vc = buf(kvb * 2);
        fill(L.kc, kvb * kc_bytes());
        fill(L.vc, kvb * 2);
      } else {
        L.i8 = true;
        L.kc = buf(64);
        L.vc = buf(64);
        fill(L.kc, 64);
        fill(L.vc, 64);
        L.kq = buf(kvb);
        L.vq = buf(kvb);
        L.ksc = buf(scb);
        L.vsc = buf(scb);
        fill(L.kq, kvb);
        fill(L.vq, kvb);
        fill(L.ksc, scb);
        fill(L.vsc, scb);
      }
      if (!hp.skip_loop_final_norm && (il + 1) % hp.n_layer_phys == 0 && il + 1 < hp.n_layer) need_loop_norm = true;
      const int ip = il % hp.n_layer_phys;
      Layer& W = nb_phys_[ip];
      if (W.attn_norm) continue;  // (physical layer already loaded on an earlier loop pass)
      const std::string p = "blk." + std::to_string(ip) + ".";
      W.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
      W.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
      const bool stack_qkv = f_.get(p + "attn_q.weight").type == f_.get(p + "attn_k.weight").type &&
                             f_.get(p + "attn_q.weight").type == f_.get(p + "attn_v.weight").type;
      if (stack_qkv) {
        W.wq = load_w_stack({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
        expect(W.wq, (hp.n_head + 2 * hp.n_head_kv) * hp.head_dim, hp.n_embd, p + "attn_q+k+v.weight");
      } else {
        W.wq = load_w(p + "attn_q.weight");
        W.wk = load_w(p + "attn_k.weight");
        W.wv = load_w(p + "attn_v.weight");
        expect(W.wq, hp.n_head * hp.head_dim, hp.n_embd, p + "attn_q.weight");
        expect(W.wk, hp.n_head_kv * hp.head_dim, hp.n_embd, p + "attn_k.weight");
        expect(W.wv, hp.n_head_kv * hp.head_dim, hp.n_embd, p + "attn_v.weight");
      }
      W.wo = load_w(p + "attn_output.weight");
      expect(W.wo, hp.n_embd, hp.n_head * hp.head_dim, p + "attn_output.weight");
      // Keep gate and up unstacked under H8/p140_ so layer_ffn unlocks rmsnorm_h8, fused SwiGLU (acc=2 / linear_gu),
      // and zero-copy H8Src for gemm_down instead of materializing a 2 * n_ff buffer + swiglu_quant pass.
      if (!p140_ && !h8_ && f_.get(p + "ffn_gate.weight").type == f_.get(p + "ffn_up.weight").type) {
        W.gate = load_w_stack({p + "ffn_gate.weight", p + "ffn_up.weight"});
        expect(W.gate, 2 * hp.n_ff, hp.n_embd, p + "ffn_gate.weight + ffn_up.weight");
      } else {
        W.gate = load_w(p + "ffn_gate.weight");
        W.up = load_w(p + "ffn_up.weight");
        expect(W.gate, hp.n_ff, hp.n_embd, p + "ffn_gate.weight");
        expect(W.up, hp.n_ff, hp.n_embd, p + "ffn_up.weight");
      }
      W.down = load_w(p + "ffn_down.weight");
      expect(W.down, hp.n_embd, hp.n_ff, p + "ffn_down.weight");
      clFinish(cl_.queue);
    }
    if (need_loop_norm && !out_norm_) out_norm_ = load_vec("output_norm.weight", hp.n_embd);
  }

  void nanbeige_loop_norm(int T) {
    if (!k_nb_loop_norm_) k_nb_loop_norm_ = kernel("ops", "", "ink_rmsnorm");
    int E = hp.n_embd;
    float eps = hp.eps;
    set_args(k_nb_loop_norm_, 0, x_, E, out_norm_, x_, E, eps);
    size_t g = (size_t)T * 256, l = 256;
    run("loop_norm", k_nb_loop_norm_, 1, &g, &l);
  }

  void nanbeige_layer(Layer& L, int T, int Mp) {
    Layer& W = nb_phys_[L.il % hp.n_layer_phys];
    layer_qwen3_attn(L, W, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    layer_ffn(W, T, Mp);
    if (dbg_rows) dbg_row(T - 1);
    if (!hp.skip_loop_final_norm && (L.il + 1) % hp.n_layer_phys == 0 && L.il + 1 < hp.n_layer)
      nanbeige_loop_norm(T);
    if (dfl_) dfl_capture(L.il, T, Mp);
  }
