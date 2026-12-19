// Speculative decoding: the Gemma 4 assistant drafter, the DFlash2 block drafter, the MTP block, verification.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // ---------------------------------------------------------------- Gemma 4 assistant drafter
  // One drafter step for token `tok` at position P (the same position for every chained draft, as in llama.cpp and
  // transformers) with main-model hidden state `hsrc` (after the output norm): logits -> logits_, the next hidden
  // state -> d_h_. The attention of each drafter layer reads the main model's cache up to position P - 1.
  void gemma_draft_step(int tok, cl_mem hsrc, int P) {
    const int Em = hp.n_embd, E = d_E_, saved_T = cur_T_;
    cur_T_ = 1;
    const size_t rb = tok_embd_->nbytes / hp.n_vocab;
    dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tok * rb, Em, x_host_.data());
    const float sc = std::sqrt((float)Em);
    for (int i = 0; i < Em; ++i) x_host_[i] *= sc;
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, d_cat_, CL_TRUE, 0, (size_t)Em * 4, x_host_.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hsrc, d_cat_, 0, (size_t)Em * 4, (size_t)Em * 4, 0, nullptr, nullptr));
    quant_rows(d_cat_, 2 * Em, 16, 1, 1);
    linear("draft", d_pre_, 16, d_x_, E, 0, 0, true);
    for (auto& D : dl_) gemma_draft_layer(D, P);
    rmsnorm_quant(d_x_, 0, d_norm_, E, 16, 1, 1);
    linear("draft", d_lm_, 16, logits_, hp.n_vocab, 0, 0, true);
    linear("draft", d_post_, 16, d_h_, Em, 0, 0, true);
    cur_T_ = saved_T;
  }
  void gemma_draft_layer(DraftLayer& D, int P) {
    const int E = d_E_, F = d_F_, nh = d_nh_, hd = D.hd;
    Layer& TL = layers_[D.swa ? hp.n_layer - 2 : hp.n_layer - 1];
    const int nkv = TL.nkv, hpg = nh / nkv;
    rmsnorm_quant(d_x_, 0, D.attn_norm, E, 16, 1, 1);
    linear("draft", D.wq, 16, big_, nh * hd, 0, 0, true);
    {
      cl_kernel k = kernel("ops", "-DHD=" + std::to_string(hd) + sb_opt(hd), "attn_prep_g");
      float eps = hp.eps, base = D.swa ? d_base_swa_ : d_base_, qscale = 1.0f;
      int ld = nh * hd, nn = nh, nk = nkv, hv = 0, uff = D.rope_ff ? 1 : 0, TT = 1, p0 = P, cap = TL.cap;
      cl_mem no_table = nullptr;  // the angles are computed in the kernel
      set_args(k, 0, big_, ld, nn, nk, hv, D.q_norm, D.q_norm, TT, p0, eps, base, D.rope_ff ? D.rope_ff : D.q_norm, uff,
               qscale, qi_, qsc_, TL.kq, TL.ksc, TL.vq, TL.vsc, cap, no_table);
      int f16 = 0;
      set_args(k, 22, f16, qsc_, qsc_, qsc_);
      size_t gws[2] = {(size_t)nh * 16, 1}, lws[2] = {16, 1};  // q heads only: the cache is the main model's
      run("draft", k, 2, gws, lws);
    }
    // keys P - n_swa + 1 .. P - 1 (sliding) or 0 .. P - 1 (global): query row at P - 1 with a window one shorter
    attn_decode_rows("draft", TL, TL.cap, nkv, hpg, hd, P - 1, 1, D.swa ? d_swa_ - 1 : 0, nh);
    quant_rows(o_, nh * hd, 16, 1, 1);
    linear("draft", D.wo, 16, big_, E, 0, 0, true);
    draft_add_norm(D.post_attn, 1.0f);
    rmsnorm_quant(d_x_, 0, D.ffn_norm, E, 16, 1, 1);
    linear("draft", D.gate, 16, big_, 2 * F, 0, 0, true);
    linear("draft", D.up, 16, big_, 2 * F, F, 0, true);
    {
      int gelu = 1, FF = F, MM = 16, TT = 1, a32 = 1, fused = 0;
      set_args(k_swiglu_, 0, big_, FF, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
      size_t gws[2] = {256, 16}, lws[2] = {256, 1};
      run("draft", k_swiglu_, 2, gws, lws);
    }
    linear("draft", D.down, 16, big_, E, 0, 0, true);
    draft_add_norm(D.post_ffw, D.out_scale);
  }
  // d_x_ = (d_x_ + rmsnorm(big_) * w) * s (one row)
  void draft_add_norm(cl_mem w, float s) {
    if (!k_add_norm_) k_add_norm_ = kernel("ops", "", "add_rmsnorm");
    int E = d_E_;
    float eps = hp.eps, sc = s;
    set_args(k_add_norm_, 0, d_x_, big_, w, E, eps, sc);
    size_t gws[2] = {256, 1}, lws[2] = {256, 1};
    run("draft", k_add_norm_, 2, gws, lws);
  }
  std::vector<int> gemma_draft(int tok, int max_drafts) {
    struct Q2Off { bool& f; bool was; ~Q2Off() { f = was; } } q2_keep{q2_off_, q2_off_};  // (the drafter: one pass)
    q2_off_ = true;
    std::vector<int> drafts;
    cl_mem h = hlast_;
    int t = tok;
    for (;;) {
      gemma_draft_step(t, h, pos);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)hp.n_vocab * 4, mtp_logits_host_.data(), 0,
                                   nullptr, nullptr));
      const int d = (int)logit_scan::first_max(mtp_logits_host_.data(), mtp_logits_host_.size());
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      const double z = logit_scan::exp_sum(mtp_logits_host_.data(), mtp_logits_host_.size(), mtp_logits_host_[d]);
      if (1.0 / z < opt.mtp_min_p) break;  // not confident: verify fewer drafts
      t = d;
      h = d_h_;
    }
    collect_profile();
    return drafts;
  }


  // ---------------------------------------------------------------- DFlash2 block drafter (z-lab/dflash model.py)
  // Context: the target's hidden states after the layers dfl_tl_ (concatenated, fc, hidden_norm) give every
  // committed position a K / V entry per drafter layer (ring of dfl_R_ positions; attention looks back dfl_win_). A
  // draft is one pass over a block of dfl_B_ rows [token, mask...] at positions pos..: 5 layers (pre-norm attention and
  // MLP, each wrapped in a two-tap grouped dynamic causal conv, keys = context + block, non-causal), the target's
  // output head, then the candidate selector (top-k per position, a greedy path through bilinear codebook scores).
 public:
  bool dfl_ = false;
 private:
  struct DflLayer {
    GpuWeight q, k, v, qkv, o, gate, up, gu, down, akp, mkp;
    cl_mem in_norm = nullptr, post_norm = nullptr, qn = nullptr, kn = nullptr, abase = nullptr, mbase = nullptr,
           rk = nullptr, rv = nullptr;
  };
  static constexpr int kDflMaxSplits = 32;
  std::vector<DflLayer> dfl_l_;
  std::vector<GpuWeight> dfl_fc_;  // fc columns of each target layer (E x E)
  GpuWeight dfl_hproj_;
  cl_mem dfl_hnorm_ = nullptr, dfl_norm_ = nullptr;
  std::vector<int> dfl_tl_;
  bool dfl_causal_ = false;   // (the drafter's is_causal: a block row reads the block rows up to its own)
  int dfl_B_ = 8, dfl_K_ = 2, dfl_G_ = 16, dfl_mask_ = 0, dfl_topk_ = 16, dfl_rank_ = 256, dfl_win_ = 2048, dfl_R_ = 4096;
  int dfl_nh_ = 32, dfl_nkv_ = 8, dfl_F_ = 0, dfl_cap_lo_ = 0, dfl_cap_base_ = 0, dfl_cap_end_ = 0;
  float dfl_theta_ = 1e7f, dfl_eps_ = 1e-6f;
  std::vector<cl_mem> dfl_acc_;  // fc accumulators of the captured chunks
  cl_mem dfl_x_ = nullptr, dfl_h_ = nullptr, dfl_t_ = nullptr, dfl_dyn_ = nullptr, dfl_q_ = nullptr, dfl_k_ = nullptr,
         dfl_v_ = nullptr, dfl_qkv_ = nullptr, dfl_o_ = nullptr, dfl_gu_ = nullptr, dfl_hp_ = nullptr,
         dfl_ck_ = nullptr, dfl_cv_ = nullptr, dfl_part_ = nullptr, dfl_fcnt_ = nullptr;
  // GPU candidate selector buffers (FP16 codebooks + top-K scratch + single-readback result [ids[16], p[16]])
  cl_mem dfl_pred_g_ = nullptr, dfl_succ_g_ = nullptr, dfl_ids_map_g_ = nullptr, dfl_cidx_ = nullptr,
         dfl_cval_ = nullptr, dfl_rmx_ = nullptr, dfl_rz_ = nullptr, dfl_res_ = nullptr;
  float* dfl_x_h_ = nullptr;  // double-buffered host-USM staging for async dfl_x_ uploads
  int dfl_x_half_ = 0;
  // cache kernel handles used every draft step
  cl_kernel k_dfl_conv_quant_ = nullptr, k_dfl_conv_add_ = nullptr, k_dfl_conv_add_norm_quant_ = nullptr,
            k_dfl_norm_rope_ = nullptr, k_dfl_norm_rope_qk_ = nullptr, k_dfl_attn_ = nullptr,
            k_dfl_attn_q_ = nullptr, k_dfl_topk_ = nullptr, k_dfl_select_all_ = nullptr, k_dfl_kv_store_ = nullptr;
  // the selector codebooks (bf16 from safetensors, or quantized rows from a GGUF drafter)
  plat::FileMap dfl_fm_;  // (the safetensors file mapped, src/platform.h)
  const uint8_t* dfl_base_ = nullptr;
  const uint16_t *dfl_pred_ = nullptr, *dfl_succ_ = nullptr;
  std::unique_ptr<GgufFile> dfl_gf_;
  const GgufTensor *dfl_pred_t_ = nullptr, *dfl_succ_t_ = nullptr;
  bool dfl_base_2side_ = false;  // (conv base_kernel has separate input / output sides [2][K][E])
  std::vector<float> dfl_lg_, dfl_hph_, dfl_mask_emb_;
  uint64_t dfl_steps_ = 0;

  struct StTensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t n = 0; };
  std::map<std::string, StTensor> dfl_st_;
  // (the mapping stays open while the engine lives: the selector's codebooks are read from it; release_all closes it)
  void dfl_close() {
    dfl_fm_.close();
    dfl_base_ = nullptr;
    dfl_pred_ = dfl_succ_ = nullptr;
    dfl_st_.clear();
    dfl_gf_.reset();
    dfl_pred_t_ = dfl_succ_t_ = nullptr;
    dfl_base_2side_ = false;
    dfl_mask_emb_.clear();
  }
  void dfl_open(const std::string& file) {
    if (!dfl_fm_.open(file.c_str())) throw std::runtime_error("cannot open " + file);
    uint64_t size = 0;
    if (!dfl_fm_.size(size) || size < 8) throw std::runtime_error("DFlash: " + file + " is not a safetensors file");
    dfl_base_ = dfl_fm_.map() == 0 ? dfl_fm_.data() : nullptr;
    if (!dfl_base_) throw std::runtime_error("cannot map " + file);
    // (a damaged file: its header length and every tensor's byte range within the file, never read past it)
    uint64_t hn = 0;
    memcpy(&hn, dfl_base_, 8);
    if (hn > size - 8) throw std::runtime_error("DFlash: " + file + " is truncated (header)");
    const uint64_t data0 = 8 + hn, room = size - data0;
    const Json h = Json::parse(std::string((const char*)dfl_base_ + 8, (size_t)hn));
    for (const auto& [name, t] : h.entries()) {
      if (name == "__metadata__") continue;
      StTensor st;
      st.dtype = t["dtype"].str();
      for (const auto& d : t["shape"].items()) st.shape.push_back(d.as_int());
      const int64_t o0 = t["data_offsets"][0].as_int(), o1 = t["data_offsets"][1].as_int();
      if (o0 < 0 || o1 < o0 || (uint64_t)o1 > room) throw std::runtime_error("DFlash: tensor " + name + " lies outside " + file);
      st.data = dfl_base_ + data0 + (size_t)o0;
      st.n = (size_t)(o1 - o0);
      dfl_st_[name] = st;
    }
  }
  const StTensor& dfl_t(const std::string& n) {
    auto it = dfl_st_.find(n);
    if (it == dfl_st_.end() || it->second.dtype != "BF16") throw std::runtime_error("DFlash: missing bf16 tensor " + n);
    uint64_t ne = 1;  // (its shape must fit its bytes: the readers index by the shape)
    for (int64_t d : it->second.shape) {
      if (d < 0 || (d && ne > UINT64_MAX / 4 / (uint64_t)d)) throw std::runtime_error("DFlash: bad shape of " + n);
      ne *= (uint64_t)d;
    }
    if (ne * 2 > it->second.n) throw std::runtime_error("DFlash: tensor " + n + " is shorter than its shape");
    return it->second;
  }
  std::vector<float> dfl_f32(const StTensor& t, size_t off = 0, size_t n = 0) {
    if (!n) n = t.n / 2;
    std::vector<float> v(n);
    const uint16_t* b = (const uint16_t*)t.data + off;
#pragma omp parallel for if (n > 65536)
    for (int64_t i = 0; i < (int64_t)n; ++i) v[i] = bf16_to_f32(b[i]);
    return v;
  }
  cl_mem dfl_vec(const std::string& n) {
    const auto v = dfl_f32(dfl_t(n));
    return buf(v.size() * 4, v.data());
  }
  // a bf16 matrix [N][K] (columns k0 .. k0 + K of rows of Kfull) quantized to Q4_0 host bytes
  HostRows dfl_w_q4(const std::string& n, int& N, int& K, int k0 = 0, int Kc = 0) {
    const StTensor& t = dfl_t(n);
    if (t.shape.size() != 2 || t.shape[0] > INT_MAX || t.shape[1] > INT_MAX || k0 < 0 || (Kc ? (int64_t)k0 + Kc : 0) > t.shape[1])
      throw std::runtime_error("DFlash: " + n + " is not a matrix of the expected width");
    N = (int)t.shape[0];
    const int Kf = (int)t.shape[1];
    K = Kc ? Kc : Kf;
    // Q4_0: the drafter's weights are read for every draft block; at half the bytes of Q8_0 its layers take ~45 %
    // less time (27B code: 539 -> 296 ms per answer, 16.9 -> 17.2 tok/s; 35B 160 -> 105 ms), the drafts are taken
    // as often (27B code 84.5 vs 85.4 %, 35B equal) and the drafter needs 0.84 GiB less (27B; Q8_0 before 17 Oct)
    return host_rows(matrix_bytes(GGML_Q4_0, N, K), [&] {
      std::vector<float> v((size_t)N * K);
      const uint16_t* b = (const uint16_t*)t.data;
#pragma omp parallel for
      for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c) v[(size_t)r * K + c] = bf16_to_f32(b[(size_t)r * Kf + k0 + c]);
      return quantize_rows_q4_0(v.data(), N, K);
    });
  }
  GpuWeight dfl_w(const std::string& n, int k0 = 0, int Kc = 0) {
    int N = 0, K = 0;
    const HostRows q = dfl_w_q4(n, N, K, k0, Kc);
    return make_weight(GGML_Q4_0, q.data(), q.size(), N, K);
  }
  // Sub-buffer view of rows [row0, row0 + N) inside a stacked upload_padded buffer (no duplicate W8 allocation).
  GpuWeight dfl_view(const GpuWeight& stack, int row0, int N, uint32_t type, int K) {
    GpuWeight w;
    w.type = type;
    w.N = N;
    w.K = K;
    w.role = kRoles - 1;
    w.iq3t = stack.iq3t;
    w.host = stack.host;
    w.gemm_qtype = stack.gemm_qtype;
    w.w8_mins = stack.w8_mins;
    if (stack.raw) {
      const size_t sbr = (size_t)K / 256 * raw_padded_sb_bytes(type);
      cl_buffer_region reg{(size_t)row0 * sbr, (size_t)N * sbr + kRawSlack};
      cl_int err;
      cl_mem vm = clCreateSubBuffer(stack.raw, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
      CL_CHECK(err);
      mems_.push_back(vm);
      w.raw = vm;
    }
    stage_need_q_[w.role] = std::max(stage_need_q_[w.role], w8_bytes_q(N, K));
    stage_need_h_[w.role] = std::max(stage_need_h_[w.role], w8_bytes_h(N, K));
    return w;
  }
  GpuWeight dfl_upload_stack(uint32_t type, const uint8_t* data, size_t nbytes, int N, int K) {
    return make_weight(type, data, nbytes, N, K);
  }
  void load_dflash_gguf(const std::string& path) {
    dfl_close();
    dfl_tl_.clear();
    dfl_fc_.clear();
    dfl_l_.clear();
    struct DflGuard {
      Engine& e;
      bool armed = true;
      ~DflGuard() {
        if (!armed) return;
        e.dfl_close();
        e.dfl_tl_.clear();
        e.dfl_fc_.clear();
        e.dfl_l_.clear();
      }
    } guard{*this};
    dfl_gf_ = std::make_unique<GgufFile>(path);
    const GgufFile& g = *dfl_gf_;
    if (g.get_str("general.architecture", "") != "dflash")
      throw std::runtime_error("DFlash: " + path + " is not a dflash GGUF");
    if (!g.find("selector_hidden.weight") || !g.find("selector_predecessor.weight") ||
        !g.find("selector_successor.weight"))
      throw std::runtime_error("DFlash: " + path + " is not a DFlash2 drafter (missing selector tensors)");
    const int E = hp.n_embd;
    if (g.get_int("dflash.embedding_length", 0) != E || g.get_int("dflash.attention.key_length", 128) != 128 ||
        g.get_int("dflash.attention.value_length", 128) != 128)
      throw std::runtime_error("DFlash: drafter does not match this model");
    dfl_B_ = (int)g.get_int("dflash.block_size", 8);
    dfl_K_ = (int)g.get_int("dflash.conv_kernel_size", 2);
    dfl_G_ = (int)g.get_int("dflash.conv_group_size", 16);
    dfl_mask_ = (int)g.get_int("tokenizer.ggml.mask_token_id", g.get_int("dflash.mask_token_id", 0));
    dfl_topk_ = (int)g.get_int("dflash.selector_top_k", 16);
    dfl_rank_ = (int)g.get_int("dflash.selector_rank", 256);
    dfl_nh_ = (int)g.get_int("dflash.attention.head_count", 0);
    dfl_nkv_ = (int)g.get_int("dflash.attention.head_count_kv", 0);
    dfl_F_ = (int)g.get_int("dflash.feed_forward_length", 0);
    const int nl = (int)g.get_int("dflash.block_count", 0);
    const int64_t sw = g.get_int("dflash.attention.sliding_window", 2048);
    dfl_win_ = sw > 0 ? (int)std::min<int64_t>(sw, dfl_R_ - 64) : 2048;
    dfl_causal_ = g.get_int("dflash.is_causal", 0) != 0;
    dfl_eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    dfl_theta_ = (float)g.get_float("dflash.rope.freq_base", 1e7);
    const auto* tl = g.get_ints("dflash.target_layers");
    if (!tl || tl->empty()) throw std::runtime_error("DFlash: missing dflash.target_layers in " + path);
    dfl_tl_.clear();
    // (GGUF dflash.target_layers is 1-based input-to-layer index; dfl_capture records output of layer x - 1)
    for (int64_t x : *tl) {
      if (x < 1 || x > hp.n_layer) throw std::runtime_error("DFlash: target layer out of range");
      dfl_tl_.push_back((int)(x - 1));
    }
    if (nl < 1 || nl > 64 || dfl_B_ < 2 || dfl_B_ > 16 || dfl_K_ != 2 || E % dfl_G_ || dfl_F_ % 256 ||
        dfl_win_ < 1 || dfl_win_ + 64 > dfl_R_ || dfl_nh_ <= 0 || dfl_nkv_ <= 0 || dfl_nh_ % dfl_nkv_ ||
        dfl_nh_ * 128 > 8192 || dfl_topk_ < 1 || dfl_topk_ > 64 || dfl_rank_ < 1 || dfl_rank_ > 1024 ||
        dfl_mask_ < 0 || dfl_mask_ >= hp.n_vocab)
      throw std::runtime_error("DFlash: unsupported drafter configuration");
    auto gvec = [&](const std::string& n, uint64_t expect_n) {
      const GgufTensor& t = g.get(n);
      uint64_t ne = 1;
      for (uint64_t d : t.dims) ne *= d;
      if (expect_n && ne != expect_n) throw std::runtime_error("DFlash: unexpected shape for " + n);
      if (t.type == GGML_F32) return buf((size_t)ne * 4, t.data);
      std::vector<float> v((size_t)ne);
      dequant_row(t.type, t.data, (int)ne, v.data());
      return buf((size_t)ne * 4, v.data());
    };
    auto gw = [&](const std::string& n, int eN, int eK) {
      const GgufTensor& t = g.get(n);
      if (t.dims.size() != 2 || t.dims[0] != (uint64_t)eK || t.dims[1] != (uint64_t)eN)
        throw std::runtime_error("DFlash: unexpected matrix shape for " + n);
      if (float_type(t.type)) {
        std::vector<float> v((size_t)eN * eK);
        const size_t rb = t.nbytes / (size_t)eN;
#pragma omp parallel for
        for (int r = 0; r < eN; ++r) dequant_row(t.type, t.data + (size_t)r * rb, eK, &v[(size_t)r * eK]);
        auto q = quantize_rows_q4_0(v.data(), eN, eK);
        return make_weight(GGML_Q4_0, q.data(), q.size(), eN, eK);
      }
      return make_weight(t.type, t.data, t.nbytes, eN, eK);
    };
    {
      const GgufTensor& fc = g.get("fc.weight");
      const size_t nt = dfl_tl_.size();
      if (fc.dims.size() != 2 || fc.dims[0] != (uint64_t)nt * (uint64_t)E || fc.dims[1] != (uint64_t)E)
        throw std::runtime_error("DFlash: unexpected fc.weight shape");
      const size_t rb = fc.nbytes / (size_t)E, sb = rb / nt;
      if (rb * (size_t)E != fc.nbytes || sb * nt != rb)
        throw std::runtime_error("DFlash: fc.weight row stride is not divisible by target layer count");
      std::vector<uint8_t> sub((size_t)E * sb);
      for (size_t i = 0; i < nt; ++i) {
        for (int r = 0; r < E; ++r)
          memcpy(sub.data() + (size_t)r * sb, fc.data + (size_t)r * rb + i * sb, sb);
        if (float_type(fc.type)) {
          std::vector<float> v((size_t)E * E);
#pragma omp parallel for
          for (int r = 0; r < E; ++r) dequant_row(fc.type, sub.data() + (size_t)r * sb, E, &v[(size_t)r * E]);
          auto q = quantize_rows_q4_0(v.data(), E, E);
          dfl_fc_.push_back(make_weight(GGML_Q4_0, q.data(), q.size(), E, E));
        } else {
          dfl_fc_.push_back(make_weight(fc.type, sub.data(), sub.size(), E, E));
        }
      }
    }
    dfl_hnorm_ = gvec("enc.output_norm.weight", (uint64_t)E);
    dfl_norm_ = gvec("output_norm.weight", (uint64_t)E);
    dfl_hproj_ = gw("selector_hidden.weight", dfl_rank_, E);
    dfl_pred_t_ = &g.get("selector_predecessor.weight");
    dfl_succ_t_ = &g.get("selector_successor.weight");
    for (const GgufTensor* cb : {dfl_pred_t_, dfl_succ_t_})
      if (cb->dims.size() != 2 || cb->dims[0] != (uint64_t)dfl_rank_ || cb->dims[1] < (uint64_t)hp.n_vocab)
        throw std::runtime_error("DFlash: " + cb->name + " does not match the model's vocabulary and the rank");
    const GgufTensor& cb0 = g.get("blk.0.attn_conv_base");
    dfl_base_2side_ = cb0.dims.size() == 3 && cb0.dims[2] == 2;
    const uint64_t cbe = (uint64_t)(dfl_base_2side_ ? 2 : 1) * (uint64_t)dfl_K_ * (uint64_t)E;
    const int ldd = 2 * dfl_K_ * (E / dfl_G_);
    dfl_l_.resize(nl);
    for (int l = 0; l < nl; ++l) {
      DflLayer& D = dfl_l_[l];
      const std::string p = "blk." + std::to_string(l) + ".";
      const GgufTensor& tq = g.get(p + "attn_q.weight");
      const GgufTensor& tk = g.get(p + "attn_k.weight");
      const GgufTensor& tv = g.get(p + "attn_v.weight");
      const int QW = dfl_nh_ * 128, KW = dfl_nkv_ * 128;
      auto chk_mat = [&](const GgufTensor& t, int eN, int eK, const std::string& nm) {
        if (t.dims.size() != 2 || t.dims[0] != (uint64_t)eK || t.dims[1] != (uint64_t)eN)
          throw std::runtime_error("DFlash: unexpected matrix shape for " + nm);
      };
      chk_mat(tq, QW, E, p + "attn_q.weight");
      chk_mat(tk, KW, E, p + "attn_k.weight");
      chk_mat(tv, KW, E, p + "attn_v.weight");
      const bool qkv_flt = float_type(tq.type) && float_type(tk.type) && float_type(tv.type);
      const bool qkv_same = !qkv_flt && !float_type(tq.type) && tq.type == tk.type && tq.type == tv.type;
      if ((qkv_flt || qkv_same) && E % 256 == 0) {
        const uint32_t st = qkv_flt ? GGML_Q4_0 : tq.type;
        const size_t total = qkv_flt ? matrix_bytes(GGML_Q4_0, QW + 2 * KW, E) : tq.nbytes + tk.nbytes + tv.nbytes;
        const HostRows cat = host_rows(total, [&] {
          std::vector<uint8_t> buf_c;
          buf_c.reserve(total);
          auto append = [&](const GgufTensor& t, int eN) {
            if (qkv_flt) {
              std::vector<float> v((size_t)eN * E);
              const size_t rb = t.nbytes / (size_t)eN;
#pragma omp parallel for
              for (int r = 0; r < eN; ++r) dequant_row(t.type, t.data + (size_t)r * rb, E, &v[(size_t)r * E]);
              auto q = quantize_rows_q4_0(v.data(), eN, E);
              buf_c.insert(buf_c.end(), q.begin(), q.end());
            } else {
              buf_c.insert(buf_c.end(), t.data, t.data + t.nbytes);
            }
          };
          append(tq, QW);
          append(tk, KW);
          append(tv, KW);
          return buf_c;
        });
        D.qkv = dfl_upload_stack(st, cat.data(), cat.size(), QW + 2 * KW, E);
        D.q = dfl_view(D.qkv, 0, QW, st, E);
        D.k = dfl_view(D.qkv, QW, KW, st, E);
        D.v = dfl_view(D.qkv, QW + KW, KW, st, E);
      } else {
        D.q = gw(p + "attn_q.weight", QW, E);
        D.k = gw(p + "attn_k.weight", KW, E);
        D.v = gw(p + "attn_v.weight", KW, E);
      }
      D.o = gw(p + "attn_output.weight", E, QW);
      const GgufTensor& tg = g.get(p + "ffn_gate.weight");
      const GgufTensor& tu = g.get(p + "ffn_up.weight");
      chk_mat(tg, dfl_F_, E, p + "ffn_gate.weight");
      chk_mat(tu, dfl_F_, E, p + "ffn_up.weight");
      const bool gu_flt = float_type(tg.type) && float_type(tu.type);
      const bool gu_same = !gu_flt && !float_type(tg.type) && tg.type == tu.type;
      if ((gu_flt || gu_same) && E % 256 == 0) {
        const uint32_t st = gu_flt ? GGML_Q4_0 : tg.type;
        const size_t total = gu_flt ? matrix_bytes(GGML_Q4_0, 2 * dfl_F_, E) : tg.nbytes + tu.nbytes;
        const HostRows cat = host_rows(total, [&] {
          std::vector<uint8_t> buf_c;
          buf_c.reserve(total);
          auto append = [&](const GgufTensor& t, int eN) {
            if (gu_flt) {
              std::vector<float> v((size_t)eN * E);
              const size_t rb = t.nbytes / (size_t)eN;
#pragma omp parallel for
              for (int r = 0; r < eN; ++r) dequant_row(t.type, t.data + (size_t)r * rb, E, &v[(size_t)r * E]);
              auto q = quantize_rows_q4_0(v.data(), eN, E);
              buf_c.insert(buf_c.end(), q.begin(), q.end());
            } else {
              buf_c.insert(buf_c.end(), t.data, t.data + t.nbytes);
            }
          };
          append(tg, dfl_F_);
          append(tu, dfl_F_);
          return buf_c;
        });
        D.gu = dfl_upload_stack(st, cat.data(), cat.size(), 2 * dfl_F_, E);
      } else {
        D.gate = gw(p + "ffn_gate.weight", dfl_F_, E);
        D.up = gw(p + "ffn_up.weight", dfl_F_, E);
      }
      D.down = gw(p + "ffn_down.weight", E, dfl_F_);
      D.akp = gw(p + "attn_conv_proj.weight", ldd, E);
      D.mkp = gw(p + "ffn_conv_proj.weight", ldd, E);
      D.in_norm = gvec(p + "attn_norm.weight", (uint64_t)E);
      D.post_norm = gvec(p + "ffn_norm.weight", (uint64_t)E);
      D.qn = gvec(p + "attn_q_norm.weight", 128);
      D.kn = gvec(p + "attn_k_norm.weight", 128);
      D.abase = gvec(p + "attn_conv_base", cbe);
      D.mbase = gvec(p + "ffn_conv_base", cbe);
      const size_t rb = (size_t)dfl_R_ * dfl_nkv_ * 128 * 2;  // (FP16 context rings)
      D.rk = buf(rb);
      D.rv = buf(rb);
      fill(D.rk, rb);
      fill(D.rv, rb);
      clFinish(cl_.queue);
    }
    guard.armed = false;
    has_mtp = dfl_ = true;
    if (!opt.dry)
      zlog::eprintf("DFlash2 drafter: %d layers, block %d%s, %zu target layers, %s\n", nl, dfl_B_,
                    dfl_causal_ ? " (causal)" : "", dfl_tl_.size(), path.c_str());
  }
  void load_dflash(std::string path) {
    namespace fs = std::filesystem;
    {
      std::string ext = fs::path(path).extension().string();
      for (char& c : ext) c = (char)tolower((unsigned char)c);
      if (ext == ".gguf") return load_dflash_gguf(path);
    }
    if (fs::is_directory(path)) path = (fs::path(path) / "model.safetensors").string();
    const std::string cfgp = (fs::path(path).parent_path() / "config.json").string();
    const Json cfg = Json::parse(read_file(cfgp));
    const Json& dc = cfg["dflash_config"];
    const int E = hp.n_embd;
    if (cfg["hidden_size"].as_int() != E || cfg["head_dim"].as_int() != 128 || !dc.is_object())
      throw std::runtime_error("DFlash: drafter does not match this model");
    dfl_B_ = (int)(dc["block_size"].is_number() ? dc["block_size"].as_int(8) : cfg["block_size"].as_int(8));
    dfl_K_ = (int)dc["conv_kernel_size"].as_int(2);
    dfl_G_ = (int)dc["conv_group_size"].as_int(16);
    dfl_mask_ = (int)dc["mask_token_id"].as_int(0);
    dfl_topk_ = (int)dc["selector_top_k"].as_int(16);
    dfl_rank_ = (int)dc["selector_rank"].as_int(256);
    for (const auto& x : dc["target_layer_ids"].items()) dfl_tl_.push_back((int)x.as_int());
    dfl_nh_ = (int)cfg["num_attention_heads"].as_int();
    dfl_nkv_ = (int)cfg["num_key_value_heads"].as_int();
    dfl_F_ = (int)cfg["intermediate_size"].as_int();
    dfl_win_ = (int)cfg["sliding_window"].as_int(2048);
    dfl_causal_ = cfg["is_causal"].as_bool(false);
    dfl_eps_ = (float)cfg["rms_norm_eps"].as_number(1e-6);
    dfl_theta_ = (float)cfg["rope_parameters"]["rope_theta"].as_number(1e7);
    if (dfl_B_ < 2 || dfl_B_ > 8 || dfl_K_ != 2 || E % dfl_G_ || dfl_F_ % 256 || dfl_win_ < 1 || dfl_win_ + 64 > dfl_R_ || dfl_tl_.empty() ||
        dfl_nh_ * 128 > 8192 || dfl_topk_ < 1 || dfl_topk_ > 64 ||
        dfl_rank_ < 1 || dfl_rank_ > 1024)  // (dflash_draft: the selector's rows on the stack, float ph[1024])
      throw std::runtime_error("DFlash: unsupported drafter configuration");
    for (int l : dfl_tl_)
      if (l < 0 || l >= hp.n_layer) throw std::runtime_error("DFlash: target layer out of range");
    dfl_open(path);
    const int nl = (int)cfg["num_hidden_layers"].as_int();
    for (size_t i = 0; i < dfl_tl_.size(); ++i) dfl_fc_.push_back(dfl_w("fc.weight", (int)i * E, E));
    dfl_hnorm_ = dfl_vec("hidden_norm.weight");
    dfl_norm_ = dfl_vec("norm.weight");
    dfl_hproj_ = dfl_w("candidate_selector.hidden_projection.weight");
    // (the codebooks are read at token * rank: a row per vocabulary entry, rank columns)
    for (const char* cb : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
      const StTensor& t = dfl_t(cb);
      if (t.shape.size() != 2 || t.shape[0] < hp.n_vocab || t.shape[1] != dfl_rank_)
        throw std::runtime_error(std::string("DFlash: ") + cb + " does not match the model's vocabulary and the rank");
    }
    dfl_pred_ = (const uint16_t*)dfl_t("candidate_selector.predecessor_codebook").data;
    dfl_succ_ = (const uint16_t*)dfl_t("candidate_selector.successor_codebook").data;
    dfl_l_.resize(nl);
    for (int l = 0; l < nl; ++l) {
      DflLayer& D = dfl_l_[l];
      const std::string p = "layers." + std::to_string(l) + ".";
      int qN = 0, qK = 0, kN = 0, kK = 0, vN = 0, vK = 0, gN = 0, gK = 0, uN = 0, uK = 0;
      const HostRows qh = dfl_w_q4(p + "self_attn.q_proj.weight", qN, qK);
      const HostRows kh = dfl_w_q4(p + "self_attn.k_proj.weight", kN, kK);
      const HostRows vh = dfl_w_q4(p + "self_attn.v_proj.weight", vN, vK);
      if (qN != dfl_nh_ * 128 || kN != dfl_nkv_ * 128 || vN != dfl_nkv_ * 128 || qK != E || kK != E || vK != E)
        throw std::runtime_error("DFlash: unexpected layer shape");
      if (E % 256 == 0) {
        const size_t total = qh.size() + kh.size() + vh.size();
        const HostRows cat = host_rows(total, [&] {
          std::vector<uint8_t> c;
          c.reserve(total);
          c.insert(c.end(), qh.data(), qh.data() + qh.size());
          c.insert(c.end(), kh.data(), kh.data() + kh.size());
          c.insert(c.end(), vh.data(), vh.data() + vh.size());
          return c;
        });
        D.qkv = dfl_upload_stack(GGML_Q4_0, cat.data(), cat.size(), qN + kN + vN, E);
        D.q = dfl_view(D.qkv, 0, qN, GGML_Q4_0, E);
        D.k = dfl_view(D.qkv, qN, kN, GGML_Q4_0, E);
        D.v = dfl_view(D.qkv, qN + kN, vN, GGML_Q4_0, E);
      } else {
        D.q = make_weight(GGML_Q4_0, qh.data(), qh.size(), qN, qK);
        D.k = make_weight(GGML_Q4_0, kh.data(), kh.size(), kN, kK);
        D.v = make_weight(GGML_Q4_0, vh.data(), vh.size(), vN, vK);
      }
      D.o = dfl_w(p + "self_attn.o_proj.weight");
      const HostRows gh = dfl_w_q4(p + "mlp.gate_proj.weight", gN, gK);
      const HostRows uh = dfl_w_q4(p + "mlp.up_proj.weight", uN, uK);
      if (gN != dfl_F_ || uN != dfl_F_ || gK != E || uK != E)
        throw std::runtime_error("DFlash: unexpected layer shape");
      if (E % 256 == 0) {
        const size_t total = gh.size() + uh.size();
        const HostRows cat = host_rows(total, [&] {
          std::vector<uint8_t> c;
          c.reserve(total);
          c.insert(c.end(), gh.data(), gh.data() + gh.size());
          c.insert(c.end(), uh.data(), uh.data() + uh.size());
          return c;
        });
        D.gu = dfl_upload_stack(GGML_Q4_0, cat.data(), cat.size(), gN + uN, E);
      } else {
        D.gate = make_weight(GGML_Q4_0, gh.data(), gh.size(), gN, gK);
        D.up = make_weight(GGML_Q4_0, uh.data(), uh.size(), uN, uK);
      }
      D.down = dfl_w(p + "mlp.down_proj.weight");
      D.akp = dfl_w(p + "attention_conv.kernel_projection.weight");
      D.mkp = dfl_w(p + "mlp_conv.kernel_projection.weight");
      D.in_norm = dfl_vec(p + "input_layernorm.weight");
      D.post_norm = dfl_vec(p + "post_attention_layernorm.weight");
      D.qn = dfl_vec(p + "self_attn.q_norm.weight");
      D.kn = dfl_vec(p + "self_attn.k_norm.weight");
      D.abase = dfl_vec(p + "attention_conv.base_kernel");
      D.mbase = dfl_vec(p + "mlp_conv.base_kernel");
      const size_t rb = (size_t)dfl_R_ * dfl_nkv_ * 128 * 2;  // (FP16 context rings)
      D.rk = buf(rb);
      D.rv = buf(rb);
      fill(D.rk, rb);
      fill(D.rv, rb);
      if (D.akp.N != 2 * dfl_K_ * (E / dfl_G_))
        throw std::runtime_error("DFlash: unexpected layer shape");
      clFinish(cl_.queue);
    }
    has_mtp = dfl_ = true;
    if (!opt.dry)
      zlog::eprintf("DFlash2 drafter: %d layers, block %d%s, %zu target layers, %s\n", nl, dfl_B_,
                    dfl_causal_ ? " (causal)" : "", dfl_tl_.size(), path.c_str());
  }
  // Upload selector codebooks to FP16 GPU buffers for zero-readback GPU top-K + candidate selection.
  void dfl_upload_selector() {
    if (dfl_topk_ > 64 || dfl_rank_ > 1024) return;
    if (!dfl_pred_t_ && !dfl_pred_) return;
    if (!dfl_succ_t_ && !dfl_succ_) return;
    const int V = hp.n_vocab, rk = dfl_rank_, nd = std::min(dfl_B_ - 1, kMaxDrafts);
    const bool use_dh = dfl_head_on();
    const int dv = use_dh ? draft_head_.N : V;
    auto upload_cb = [&](cl_mem& dst, const GgufTensor* gt, const uint16_t* bf, int rows, bool map_ids) {
      dst = buf((size_t)rows * rk * 2);
      if (opt.dry || !dst) return;
      const size_t rb = gt ? gt->nbytes / (size_t)gt->dims[1] : 0;
      std::vector<float> f((size_t)rk);
      std::vector<uint16_t> h((size_t)std::min(4096, rows) * rk);
      for (int c0 = 0; c0 < rows; c0 += 4096) {
        const int n = std::min(4096, rows - c0);
        for (int c = 0; c < n; ++c) {
          const int tok_i = map_ids ? draft_ids_[c0 + c] : (c0 + c);
          if (gt) {
            dequant_row(gt->type, gt->data + (size_t)tok_i * rb, rk, f.data());
            for (int r = 0; r < rk; ++r) h[(size_t)c * rk + r] = f32_to_fp16(f[r]);
          } else {
            const uint16_t* src = bf + (size_t)tok_i * rk;
            for (int r = 0; r < rk; ++r) h[(size_t)c * rk + r] = f32_to_fp16(bf16_to_f32(src[r]));
          }
        }
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dst, CL_TRUE, (size_t)c0 * rk * 2, (size_t)n * rk * 2, h.data(), 0,
                                      nullptr, nullptr));
      }
    };
    upload_cb(dfl_pred_g_, dfl_pred_t_, dfl_pred_, V, false);
    upload_cb(dfl_succ_g_, dfl_succ_t_, dfl_succ_, dv, use_dh);
    if (use_dh) dfl_ids_map_g_ = buf((size_t)dv * 4, draft_ids_.data());
    dfl_cidx_ = buf((size_t)nd * 64 * 4);
    dfl_cval_ = buf((size_t)nd * 64 * 4);
    dfl_rmx_ = buf((size_t)nd * 4);
    dfl_rz_ = buf((size_t)nd * 4);
    dfl_res_ = buf(2 * 16 * 4);
  }
  void dfl_buffers() {
    const int E = hp.n_embd, M = max_chunk;
    const size_t R = 16;  // block rows (padded)
    const int nv = (dfl_win_ + M - 1) / M + 1;  // chunks overlapping the last dfl_win_ positions of a prompt
    for (int i = 0; i < nv; ++i) dfl_acc_.push_back(buf((size_t)M * E * 4));
    dfl_x_ = buf(R * E * 4);
    dfl_h_ = buf(R * E * 4);
    dfl_t_ = buf(R * E * 4);
    dfl_dyn_ = buf(R * 2 * dfl_K_ * (E / dfl_G_) * 4);
    dfl_q_ = buf(R * dfl_nh_ * 128 * 4);
    dfl_o_ = buf(R * dfl_nh_ * 128 * 4);
    dfl_k_ = buf(R * dfl_nkv_ * 128 * 4);
    dfl_v_ = buf(R * dfl_nkv_ * 128 * 4);
    dfl_qkv_ = buf(R * (dfl_nh_ + 2 * dfl_nkv_) * 128 * 4);
    dfl_part_ = buf((size_t)dfl_B_ * dfl_nh_ * kDflMaxSplits * (128 + 2) * 4);
    dfl_fcnt_ = buf((size_t)dfl_B_ * dfl_nh_ * 4);
    fill(dfl_fcnt_, (size_t)dfl_B_ * dfl_nh_ * 4);
    dfl_gu_ = buf(R * 2 * dfl_F_ * 4);
    dfl_hp_ = buf(R * dfl_rank_ * 4);
    dfl_ck_ = buf((size_t)M * dfl_nkv_ * 128 * 4);
    dfl_cv_ = buf((size_t)M * dfl_nkv_ * 128 * 4);
    const int nd = std::min(dfl_B_ - 1, kMaxDrafts);
    dfl_lg_.resize((size_t)nd * hp.n_vocab);
    dfl_hph_.resize((size_t)nd * dfl_rank_);
    dfl_upload_selector();
    if (!opt.dry) {
      dfl_x_h_ = (float*)zrt::host_alloc((size_t)2 * R * E * 4);
      host_ptrs_.push_back(dfl_x_h_);
      // Pre-dequantize the mask token row once instead of 7x per draft step.
      if (tok_embd_ && dfl_mask_ >= 0 && dfl_mask_ < hp.n_vocab) {
        dfl_mask_emb_.resize((size_t)E);
        const size_t rb = tok_embd_->nbytes / hp.n_vocab;
        dequant_row(tok_embd_->type, tok_embd_->data + (size_t)dfl_mask_ * rb, E, dfl_mask_emb_.data());
      }
    }
  }
  // the positions whose features this pass keeps: the last dfl_win_ of [p0, p0 + n)
  void dfl_window(int p0, int n) {
    dfl_cap_lo_ = std::max(p0, p0 + n - dfl_win_);
    dfl_cap_base_ = p0 + (dfl_cap_lo_ - p0) / max_chunk * max_chunk;
    dfl_cap_end_ = p0 + n;
  }
  // what the drafter reads of a model with several residual streams: the next layer's attention input, the model's own
  // learned mix of them (Qwen4), or their mean after the target layer (Flash Next, where the mix is not measured;
  // ARC_DFL_MIX=1 / 0 sets either). Qwen4 precise, 200 tokens of code / prose, tokens a pass: the mean 2.41 / 1.94, the
  // mix 3.77 / 2.47 (2026-12-13). The model's last layer has no next one: its mean
  bool dfl_mixed(int il) const {
    static const char* const e = getenv("ARC_DFL_MIX");
    return (e ? atoi(e) != 0 : hp.qwen4) && hp.hc && il + 1 < hp.n_layer;
  }
  // after target layer il: its rows' contribution to fc (the chunk at `pos`, when it overlaps the window).
  // mixed: hco_ holds the next layer's attention input, else the layer's output is read
  void dfl_capture(int il, int T, int Mp, bool mixed = false) {
    const auto it = std::find(dfl_tl_.begin(), dfl_tl_.end(), il);
    if (it != dfl_tl_.end() && mixed != dfl_mixed(il)) return;  // (taken at the other place)
    if (it == dfl_tl_.end() || pos + T <= dfl_cap_lo_ || pos < dfl_cap_base_) return;
    const int v = (pos - dfl_cap_base_) / max_chunk, li = (int)(it - dfl_tl_.begin());
    if (v >= (int)dfl_acc_.size()) return;
    struct Q2Off { bool& f; bool was; ~Q2Off() { f = was; } } q2_keep{q2_off_, q2_off_};  // (drafter: one pass)
    q2_off_ = true;
    // (a prompt in passes of 8 rows, see forward: each pass at its rows of the chunk's accumulator)
    const int r = pos - dfl_cap_base_ - v * max_chunk;
    const int a32 = act32_for(false);
    if (hp.hc && !mixed) hc_mean(T);
    quant_rows(hp.hc ? hco_ : x_, hp.n_embd, Mp, T, a32);
    linear("dfl_fc", dfl_fc_[li], Mp, from(dfl_acc_[v], (size_t)r * hp.n_embd * 4), hp.n_embd, 0, li > 0 ? 1 : 0, a32);
  }
  // the context K / V of rows r0 .. r0 + n of accumulator v (positions p0 ..) into every drafter layer's ring
  void dfl_commit(int v, int r0, int n, int p0, cl_mem src = nullptr) {
    if (n <= 0) return;
    struct Q2Off { bool& f; bool was; ~Q2Off() { f = was; } } q2_keep{q2_off_, q2_off_};  // (drafter: one pass)
    q2_off_ = true;
    if (!src) src = dfl_acc_[v];
    const int saved = cur_T_, E = hp.n_embd, KW = dfl_nkv_ * 128;
    for (int c0 = 0; c0 < n; c0 += max_chunk) {
      const int T = std::min(max_chunk, n - c0), Mp = T >= 128 ? std::min((T + 127) / 128 * 128, max_chunk) : (T + 15) / 16 * 16;
      cur_T_ = T;
      const int a32 = act32_for(false);
      {
        float eps = dfl_eps_;
        int rr = r0 + c0, EE = E, MM = Mp, TT = T, wh = 0, aa = a32;
        set_args(k_rmsnorm_, 0, src, rr, dfl_hnorm_, EE, MM, TT, eps, aq_, asc_, absum_, big_, wh, aa);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("dfl_ctx", k_rmsnorm_, 2, gws, lws);
      }
      float eps = dfl_eps_, ts = std::pow(dfl_theta_, -2.0f / 128);
      int pp = p0 + c0, kw = KW, R = dfl_R_;
      for (auto& D : dfl_l_) {
        linear("dfl_ctx", D.k, Mp, dfl_ck_, KW, 0, 0, a32);
        linear("dfl_ctx", D.v, Mp, dfl_cv_, KW, 0, 0, a32);
        if (!k_dfl_norm_rope_) k_dfl_norm_rope_ = kernel("ops", "", "dfl_norm_rope");
        if (!k_dfl_kv_store_) k_dfl_kv_store_ = kernel("ops", "", "dfl_kv_store");
        {
          set_args(k_dfl_norm_rope_, 0, dfl_ck_, kw, D.kn, eps, pp, ts);
          size_t gws[2] = {(size_t)16 * dfl_nkv_, (size_t)T}, lws[2] = {16, 1};
          run("dfl_ctx", k_dfl_norm_rope_, 2, gws, lws);
        }
        {
          set_args(k_dfl_kv_store_, 0, dfl_ck_, dfl_cv_, kw, pp, R, D.rk, D.rv);
          size_t gws[2] = {(size_t)KW, (size_t)T};
          run("dfl_ctx", k_dfl_kv_store_, 2, gws, nullptr);
        }
      }
    }
    cur_T_ = saved;
  }
  // after a prompt: the context of its kept positions (the chunks of the window)
  void dfl_commit_prompt(int p0) {
    (void)p0;
    for (int v = 0; v < (int)dfl_acc_.size(); ++v) {
      const int c0 = dfl_cap_base_ + v * max_chunk, a = std::max(c0, dfl_cap_lo_), b = std::min(c0 + max_chunk, dfl_cap_end_);
      if (b > a) dfl_commit(v, a - c0, b - a, a);
    }
    dfl_cap_lo_ = dfl_cap_end_ = 0;
  }
  void dfl_conv_quant(cl_mem x, cl_mem base, int half_, int rows) {
    if (!k_dfl_conv_quant_) k_dfl_conv_quant_ = kernel("ops", "", "dfl_conv_quant");
    cl_mem b = dfl_base_2side_ && half_ == 1 ? from(base, (size_t)dfl_K_ * hp.n_embd * 4) : base;
    int ldd = 2 * dfl_K_ * (hp.n_embd / dfl_G_), h = half_, E = hp.n_embd, G = dfl_G_, K = dfl_K_, M = 16, a32 = 1;
    set_args(k_dfl_conv_quant_, 0, x, dfl_dyn_, ldd, h, b, E, G, K, M, aq_, asc_, absum_, a32);
    size_t gws[2] = {(size_t)16 * (E / 256), (size_t)rows}, lws[2] = {16, 1};
    run("dfl", k_dfl_conv_quant_, 2, gws, lws);
    h8_last_K_ = -1;
  }
  void dfl_conv_add(cl_mem x, cl_mem t, cl_mem base, int half_, int rows) {
    if (!k_dfl_conv_add_) k_dfl_conv_add_ = kernel("ops", "", "dfl_conv_add");
    cl_mem b = dfl_base_2side_ && half_ == 1 ? from(base, (size_t)dfl_K_ * hp.n_embd * 4) : base;
    int ldd = 2 * dfl_K_ * (hp.n_embd / dfl_G_), h = half_, E = hp.n_embd, G = dfl_G_, K = dfl_K_;
    set_args(k_dfl_conv_add_, 0, x, t, dfl_dyn_, ldd, h, b, E, G, K);
    size_t gws[2] = {(size_t)E, (size_t)rows};
    run("dfl", k_dfl_conv_add_, 2, gws, nullptr);
  }
  void dfl_conv_add_norm_quant(cl_mem x, cl_mem t, cl_mem base, int half_, cl_mem nw, int rows, cl_mem hout,
                               int r0 = 0) {
    if (!k_dfl_conv_add_norm_quant_) k_dfl_conv_add_norm_quant_ = kernel("ops", "", "dfl_conv_add_norm_quant");
    cl_mem b = dfl_base_2side_ && half_ == 1 ? from(base, (size_t)dfl_K_ * hp.n_embd * 4) : base;
    int ldd = 2 * dfl_K_ * (hp.n_embd / dfl_G_), h = half_, E = hp.n_embd, G = dfl_G_, K = dfl_K_, M = 16, a32 = 1;
    int rr0 = r0, wh = hout ? 1 : 0;
    float eps = dfl_eps_;
    set_args(k_dfl_conv_add_norm_quant_, 0, x, t, dfl_dyn_, ldd, h, b, E, G, K, nw, M, eps, aq_, asc_, absum_,
             hout ? hout : dfl_h_, a32, rr0, wh);
    size_t gws[2] = {256, (size_t)rows}, lws[2] = {256, 1};
    run("dfl", k_dfl_conv_add_norm_quant_, 2, gws, lws);
    h8_last_K_ = -1;
  }
  void dfl_norm(cl_mem x, int r0, cl_mem w, int rows, cl_mem hout) {
    float eps = dfl_eps_;
    int rr = r0, E = hp.n_embd, M = 16, TT = rows, wh = hout ? 1 : 0, a32 = 1;
    set_args(k_rmsnorm_, 0, x, rr, w, E, M, TT, eps, aq_, asc_, absum_, hout ? hout : big_, wh, a32);
    size_t gws[2] = {256, (size_t)rows}, lws[2] = {256, 1};
    run("dfl", k_rmsnorm_, 2, gws, lws);
  }
  void dfl_add(cl_mem x, cl_mem y, int rows) {
    cl_kernel k = kernel("ops", "", "dfl_add");
    int E = hp.n_embd;
    set_args(k, 0, x, y, E);
    size_t gws[2] = {(size_t)E, (size_t)rows};
    run("dfl", k, 2, gws, nullptr);
  }
  // With both drafters: DFlash2 while its drafts are taken (recent accepted drafts per pass >= ARC_DFL_MIN, default 2),
  // else the MTP block, with a DFlash2 pass after 8 steps to see whether that changed (code: DFlash2 takes ~6 of 7
  // drafts; Indonesian prose ~1, where the MTP block does better). Dense models: each probe that does not bring
  // DFlash2 back doubles the wait, up to ARC_DFL_GAPMAX (32) steps, as their 8-row DFlash2 pass costs more than an MTP
  // pass (27B, Indonesian prose: 6.2 -> 6.5 tok/s; runs of 8 / 32 / 64 / no probes 5.6-6.3 / 6.55 / 6.4-6.5 /
  // 6.5-6.6); a probe that does resets it to 8. MoE models probe every 8 steps (35B: 22.5 vs 21.4-21.9 with 32).
  bool dfl_used_ = false, dfl_probe_ = false;
  double dfl_ema_ = 4.0;
  int dfl_wait_ = 0, dfl_gap_ = 8;
  static double dfl_min_acc() {
    static const double m = getenv("ARC_DFL_MIN") ? atof(getenv("ARC_DFL_MIN")) : 2.0;
    return m;
  }
  bool dfl_pick() {
    static const int gap_env = getenv("ARC_DFL_GAPMAX") ? atoi(getenv("ARC_DFL_GAPMAX")) : 0;
    const int gap_max = gap_env > 0 ? gap_env : hp.moe ? 8 : 32;
    if (dfl_ema_ >= dfl_min_acc()) return true;
    if (++dfl_wait_ >= std::min(dfl_gap_, gap_max)) {
      dfl_wait_ = 0;
      dfl_probe_ = true;
      return true;
    }
    return false;
  }
 public:
  bool last_draft_dflash() const { return dfl_used_; }  // the drafts of the last mtp_draft came from DFlash2
 private:
  std::vector<int> dflash_draft(int tok, int max_drafts) {
    struct Q2Off { bool& f; bool was; ~Q2Off() { f = was; } } q2_keep{q2_off_, q2_off_};  // (drafter: one pass)
    q2_off_ = true;
    const int E = hp.n_embd, B = dfl_B_, saved = cur_T_, start = pos, V = hp.n_vocab, F = dfl_F_;
    const int QW = dfl_nh_ * 128, KW = dfl_nkv_ * 128, QKVW = QW + 2 * KW, ldd = 2 * dfl_K_ * (E / dfl_G_);
    cur_T_ = B;
    {
      if (!dfl_x_h_) {
        dfl_x_h_ = (float*)zrt::host_alloc((size_t)2 * 16 * E * 4);
        host_ptrs_.push_back(dfl_x_h_);
      }
      float* const dst = dfl_x_h_ + (size_t)(dfl_x_half_ ^= 1) * 16 * E;
      const size_t rb = tok_embd_->nbytes / hp.n_vocab;
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tok * rb, E, dst);
      if (dfl_mask_emb_.size() == (size_t)E) {
        for (int r = 1; r < B; ++r) memcpy(&dst[(size_t)r * E], dfl_mask_emb_.data(), (size_t)E * 4);
      } else {
        for (int r = 1; r < B; ++r)
          dequant_row(tok_embd_->type, tok_embd_->data + (size_t)dfl_mask_ * rb, E, &dst[(size_t)r * E]);
      }
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dfl_x_->ptr, dst, (size_t)B * E * 4, nullptr, 0, nullptr));
    }
    const bool fuse_o_q = B <= 8 && (dfl_nh_ & 1) == 0 && !q2mm_;
    if (!k_dfl_norm_rope_qk_) k_dfl_norm_rope_qk_ = kernel("ops", "", "dfl_norm_rope_qk");
    if (fuse_o_q && !k_dfl_attn_q_) k_dfl_attn_q_ = kernel("ops", "-DDFL_FUSE_QUANT", "dfl_attn");
    if (!fuse_o_q && !k_dfl_attn_) k_dfl_attn_ = kernel("ops", "", "dfl_attn");
    float eps = dfl_eps_, ts = std::pow(dfl_theta_, -2.0f / 128);
    const int hpg = dfl_nh_ / dfl_nkv_;
    const int n_qblk = (B * hpg + 15) / 16;
    const int lo_min = std::max(0, start - dfl_win_ + 1);
    const int nk_max = (start - lo_min) + B;
    int ns = 1, split_k = ((nk_max + 15) / 16) * 16;
    if (nk_max >= 256) {
      const int want_ns = std::min(kDflMaxSplits, std::max(1, (nk_max + 127) / 128));
      split_k = ((nk_max + want_ns - 1) / want_ns + 15) / 16 * 16;
      ns = std::max(1, (nk_max + split_k - 1) / split_k);
    }
    const size_t nl = dfl_l_.size();
    const int nd = std::min(B - 1, kMaxDrafts);
    dfl_norm(dfl_x_, 0, dfl_l_[0].in_norm, B, dfl_h_);
    for (size_t li = 0; li < nl; ++li) {
      auto& D = dfl_l_[li];
      // attention, wrapped in the conv: prepare (input), finish (output) with the second half of its dynamic kernel
      linear("dfl", D.akp, 16, dfl_dyn_, ldd, 0, 0, true);
      dfl_conv_quant(dfl_h_, D.abase, 0, B);
      cl_mem q_buf = dfl_q_, kb_buf = dfl_k_, vb_buf = dfl_v_;
      int ldq = QW, ldkv = KW;
      if (D.qkv.raw) {
        linear("dfl", D.qkv, 16, dfl_qkv_, QKVW, 0, 0, true);
        q_buf = dfl_qkv_;
        kb_buf = from(dfl_qkv_, (size_t)QW * 4);
        vb_buf = from(dfl_qkv_, (size_t)(QW + KW) * 4);
        ldq = ldkv = QKVW;
      } else {
        linear("dfl", D.q, 16, dfl_q_, QW, 0, 0, true);
        linear("dfl", D.k, 16, dfl_k_, KW, 0, 0, true);
        linear("dfl", D.v, 16, dfl_v_, KW, 0, 0, true);
      }
      {
        int p0 = start, nh = dfl_nh_;
        set_args(k_dfl_norm_rope_qk_, 0, q_buf, ldq, D.qn, kb_buf, ldkv, D.kn, nh, eps, p0, ts);
        size_t gws[2] = {(size_t)16 * (dfl_nh_ + dfl_nkv_), (size_t)B}, lws[2] = {16, 1};
        run("dfl", k_dfl_norm_rope_qk_, 2, gws, lws);
      }
      {
        int R = dfl_R_, st = start, rows = B, win = dfl_win_, nh = dfl_nh_, nkv = dfl_nkv_;
        int causal = dfl_causal_ ? 1 : 0;
        if (win - 1 > R)  // (the context ring holds R positions: an older one would already be overwritten)
          throw std::runtime_error("dfl_attn: window " + std::to_string(win) + " is longer than the context ring (" + std::to_string(R) + ")");
        if (fuse_o_q) {
          int M_pad = 16;
          set_args(k_dfl_attn_q_, 0, q_buf, ldq, kb_buf, vb_buf, ldkv, D.rk, D.rv, R, st, rows, win, nh, nkv, dfl_o_,
                   causal, dfl_part_, dfl_fcnt_, ns, split_k, M_pad, aq_, asc_, absum_);
          size_t gws[3] = {(size_t)256 * n_qblk, (size_t)dfl_nkv_, (size_t)ns}, lws[3] = {256, 1, 1};
          run("dfl", k_dfl_attn_q_, 3, gws, lws);
          h8_last_K_ = -1;
        } else {
          set_args(k_dfl_attn_, 0, q_buf, ldq, kb_buf, vb_buf, ldkv, D.rk, D.rv, R, st, rows, win, nh, nkv, dfl_o_,
                   causal, dfl_part_, dfl_fcnt_, ns, split_k);
          size_t gws[3] = {(size_t)256 * n_qblk, (size_t)dfl_nkv_, (size_t)ns}, lws[3] = {256, 1, 1};
          run("dfl", k_dfl_attn_, 3, gws, lws);
          int KK = QW, MM = 16, TT = B, a32 = 1, fused = 1, gelu = 0;
          set_args(k_swiglu_, 0, dfl_o_, KK, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
          run_rows_quant("dfl", QW, B, 16);
          h8_last_K_ = -1;
        }
      }
      linear("dfl", D.o, 16, dfl_t_, E, 0, 0, true);
      dfl_conv_add_norm_quant(dfl_x_, dfl_t_, D.abase, 1, D.post_norm, B, dfl_h_);
      // MLP, wrapped the same way
      linear("dfl", D.mkp, 16, dfl_dyn_, ldd, 0, 0, true);
      dfl_conv_quant(dfl_h_, D.mbase, 0, B);
      if (D.gu.raw) {
        linear("dfl", D.gu, 16, dfl_gu_, 2 * F, 0, 0, true);
      } else {
        linear("dfl", D.gate, 16, dfl_gu_, 2 * F, 0, 0, true);
        linear("dfl", D.up, 16, dfl_gu_, 2 * F, F, 0, true);
      }
      {
        int FF = F, MM = 16, TT = B, a32 = 1, fused = 0, gelu = 0;
        set_args(k_swiglu_, 0, dfl_gu_, FF, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
        run_rows_quant("dfl", F, B, 16);
      }
      linear("dfl", D.down, 16, dfl_t_, E, 0, 0, true);
      if (li + 1 < nl)
        dfl_conv_add_norm_quant(dfl_x_, dfl_t_, D.mbase, 1, dfl_l_[li + 1].in_norm, B, dfl_h_);
      else
        dfl_conv_add_norm_quant(dfl_x_, dfl_t_, D.mbase, 1, dfl_norm_, nd, nullptr, 1);
    }
    // the drafts' rows 1 .. nd: already normed & quantized into aq_/asc_/absum_ by the final layer's fused conv+norm
    const int n_run = std::min(nd, max_drafts);
    const bool use_dh = dfl_head_on();
    const int DV = use_dh ? draft_head_.N : V;
    const int rk = dfl_rank_, K = std::min(dfl_topk_, DV);
    cur_T_ = nd;
    linear("dfl_head", use_dh ? draft_head_ : lm_head_, 16, logits_, DV, 0, 0, true);
    linear("dfl", dfl_hproj_, 16, dfl_hp_, dfl_rank_, 0, 0, true);
    // drafts are kept while the drafter's own probability of the chosen path stays >= ARC_DFL_P (each draft verified
    // costs more rows in the main model's pass: an unlikely tail is cheaper not to check)
    static const double min_p = getenv("ARC_DFL_P") ? atof(getenv("ARC_DFL_P")) : 0.3;  // (code 11.4 -> 11.6 tok/s, prose up)
    static const bool dfl_cpu = getenv("ARC_DFL_CPU") && atoi(getenv("ARC_DFL_CPU")) != 0;
    std::vector<int> out;
    if (!dfl_cpu && dfl_pred_g_ && dfl_succ_g_ && K > 0 && K <= 64 && rk <= 1024) {
      if (!k_dfl_topk_) k_dfl_topk_ = kernel("ops", "", "dfl_topk");
      if (!k_dfl_select_all_) k_dfl_select_all_ = kernel("ops", "", "dfl_select_all");
      {
        int dv = DV, kk = K;
        set_args(k_dfl_topk_, 0, logits_, dv, kk, dfl_cidx_, dfl_cval_, dfl_rmx_, dfl_rz_);
        size_t g = (size_t)n_run * 256, l = 256;
        run("dfl_topk", k_dfl_topk_, 1, &g, &l);
      }
      {
        const cl_mem id_map = use_dh && dfl_ids_map_g_ ? dfl_ids_map_g_ : dfl_cidx_;
        const int use_map = use_dh && dfl_ids_map_g_ ? 1 : 0;
        int n_sel = n_run, kk = K, Rk = rk, p0 = tok, um = use_map;
        set_args(k_dfl_select_all_, 0, dfl_cidx_, dfl_cval_, dfl_rmx_, dfl_rz_, n_sel, kk, dfl_pred_g_, dfl_succ_g_,
                 dfl_hp_, Rk, p0, id_map, um, dfl_res_);
        size_t g = 64, l = 64;
        run("dfl_select", k_dfl_select_all_, 1, &g, &l);
      }
      int res_raw[32];
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_res_, CL_TRUE, 0, sizeof(res_raw), res_raw, 0, nullptr, nullptr));
      cur_T_ = saved;
      const float* res_p = (const float*)(res_raw + 16);
      double path_p = 1.0;
      for (int t = 0; t < n_run; ++t) {
        if (min_p > 0) {
          path_p *= (double)res_p[t];
          if (t > 0 && path_p < min_p) break;  // (the first draft always goes)
        }
        out.push_back(res_raw[t]);
      }
      ++dfl_steps_;
      collect_profile();
      return out;
    }
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_FALSE, 0, (size_t)nd * DV * 4, dfl_lg_.data(),
                                 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_hp_, CL_TRUE, 0, (size_t)nd * dfl_rank_ * 4, dfl_hph_.data(), 0, nullptr, nullptr));
    cur_T_ = saved;
    // candidate selector (CPU fallback): per position top-k logits; score = logit + <pred[prev] * h, succ[cand]>
    int prev = tok;
    std::vector<int> idx(DV);
    const size_t prb = dfl_pred_t_ ? dfl_pred_t_->nbytes / (size_t)dfl_pred_t_->dims[1] : 0;
    const size_t srb = dfl_succ_t_ ? dfl_succ_t_->nbytes / (size_t)dfl_succ_t_->dims[1] : 0;
    double path_p = 1.0;
    for (int t = 0; t < n_run; ++t) {
      const float* l = &dfl_lg_[(size_t)t * DV];
      logit_scan::top_k(l, DV, K, idx.data());
      const float* h = &dfl_hph_[(size_t)t * rk];
      float ph[1024], pr[1024], sr[1024];
      if (dfl_pred_t_) {
        dequant_row(dfl_pred_t_->type, dfl_pred_t_->data + (size_t)prev * prb, rk, pr);
        for (int r = 0; r < rk; ++r) ph[r] = pr[r] * h[r];
      } else {
        for (int r = 0; r < rk; ++r) ph[r] = bf16_to_f32(dfl_pred_[(size_t)prev * rk + r]) * h[r];
      }
      double best = -1e300;
      int bt = idx[0];
      for (int k = 0; k < K; ++k) {
        const int c = idx[k];
        const int tok_c = use_dh ? draft_ids_[c] : c;
        double sc = l[c];
        if (dfl_succ_t_) {
          dequant_row(dfl_succ_t_->type, dfl_succ_t_->data + (size_t)tok_c * srb, rk, sr);
          for (int r = 0; r < rk; ++r) sc += (double)ph[r] * sr[r];
        } else {
          const uint16_t* sv = dfl_succ_ + (size_t)tok_c * rk;
          for (int r = 0; r < rk; ++r) sc += ph[r] * bf16_to_f32(sv[r]);
        }
        if (sc > best) { best = sc; bt = c; }
      }
      if (min_p > 0) {
        float mx = l[idx[0]];
        for (int k = 1; k < K; ++k) mx = std::max(mx, l[idx[k]]);
        const double z = logit_scan::exp_sum(l, DV, mx);
        path_p *= std::exp((double)l[bt] - mx) / z;
        if (t > 0 && path_p < min_p) break;  // (the first draft always goes)
      }
      const int tok_id = use_dh ? draft_ids_[bt] : bt;
      out.push_back(tok_id);
      prev = tok_id;
    }
    ++dfl_steps_;
    collect_profile();
    return out;
  }

  // ---------------------------------------------------------------- MTP block
  // Runs the nextn block over n rows at positions p0..: inputs [enorm(embedding(toks[r])) | hnorm(h row r)] with h
  // rows from `hsrc` (main-model hidden states after the output norm, one position earlier), then eh_proj, one
  // gated-attention layer and the FFN (own KV cache). With `logits`, the shared head on the last row -> logits_.
  void mtp_rows(const int* toks, cl_mem hsrc, int n, int p0, bool logits, cl_mem hout = nullptr) {
    MtpDims mtp_dims(*this);  // (a split: GPU 0's whole-shape layer; see engine_tp_shard.h)
    const PartScope part(*this, kDraft);
    if (hp.hc) return mtp_rows_hc(toks, hsrc, n, p0, logits, hout);
    const int E = hp.n_embd;
    const int Mp = n >= 128 ? std::min((n + 127) / 128 * 128, max_chunk) : (n + 15) / 16 * 16;
    const int saved_T = cur_T_, saved_pos = pos;
    cl_mem saved_x = x_;
    cur_T_ = n;
    const size_t row_bytes = tok_embd_->nbytes / hp.n_vocab;
#pragma omp parallel for if (n > 64)
    for (int t = 0; t < n; ++t) {
      if (toks[t] < 0 || toks[t] >= hp.n_vocab) {
        std::fill_n(&x_host_[(size_t)t * E], E, 0.0f);
        continue;
      }
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)toks[t] * row_bytes, E, &x_host_[(size_t)t * E]);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mtp_e_, CL_TRUE, 0, (size_t)n * E * 4, x_host_.data(), 0, nullptr, nullptr));
    {
      float eps = hp.eps;
      int EE = E, F2 = 2 * E, MM = Mp, TT = n, a32 = 1, fused = 1, gelu = 0;
      set_args(k_mtp_concat_, 0, mtp_e_, hsrc, enorm_, hnorm_, EE, eps, big_);
      size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
      run("mtp_concat", k_mtp_concat_, 2, gws, lws);
      set_args(k_swiglu_, 0, big_, F2, MM, TT, aq_, asc_, absum_, a32, fused, gelu);  // quantization only
      size_t g2[2] = {256, (size_t)Mp};
      run("mtp_concat", k_swiglu_, 2, g2, lws);
    }
    x_ = mtp_x_;
    pos = p0;
    linear("mtp_eh_proj", eh_proj_, Mp, x_, E, 0, 0, true);
    layer_attn(mtp_, n, Mp);
    if (hp.moe) layer_moe(mtp_, n, Mp);
    else layer_ffn(mtp_, n, Mp);
    if (logits) {  // (only the drafts ask for logits here: the reduced head when ARC_MTP_VOCAB is on)
      head_rows(n - 1, 1, shnorm_, hout, draft_head_on() ? &draft_head_ : nullptr);
    }
    x_ = saved_x;
    pos = saved_pos;
    cur_T_ = saved_T;
  }
  // Qwen3.8 Flash Next's MTP head (QUEUE F34; llama.cpp qwen4exp graph_mtp): h rows are the main model's residual
  // streams (hc * E, before its head mixer). Per row r and stream s: eh_proj([rmsnorm(e_r) * enorm | rmsnorm(h_r,s) *
  // hnorm_s]) = stream s of the MTP layer's residual row r (the (r, s) pairs as rows of one matmul: hc * E side by side
  // is the residual's own layout); then the layer as run_layer's Flash Next branch without PLE (its own KV / QSA state
  // at positions p0..); hout = the last row's streams (the next draft's h); with `logits`, the head's own mixer of
  // the last row and the model's lm_head -> logits_.
  void mtp_rows_hc(const int* toks, cl_mem hsrc, int n, int p0, bool logits, cl_mem hout) {
    const int E = hp.n_embd, HC = hp.hc_n;
    const size_t W4 = (size_t)hp.hce() * 4;
    const int P = std::max(1, max_chunk / HC);  // (rows per piece: each is hc rows of the eh_proj matmul)
    if (n > P) {
      for (int o = 0; o < n; o += P) {
        const int k = std::min(P, n - o);
        mtp_rows_hc(toks + o, from(hsrc, (size_t)o * W4), k, p0 + o, logits && o + k == n, hout);
      }
      return;
    }
    const int R = n * HC;
    auto pad = [&](int t) { return t >= 128 ? std::min((t + 127) / 128 * 128, max_chunk) : (t + 15) / 16 * 16; };
    const int Mp = pad(n), MpR = pad(R);
    const int saved_T = cur_T_, saved_pos = pos;
    cl_mem saved_x = x_;
    const size_t row_bytes = tok_embd_->nbytes / hp.n_vocab;
#pragma omp parallel for if (n > 64)
    for (int t = 0; t < n; ++t) {
      if (toks[t] < 0 || toks[t] >= hp.n_vocab) {
        std::fill_n(&x_host_[(size_t)t * E], E, 0.0f);
        continue;
      }
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)toks[t] * row_bytes, E, &x_host_[(size_t)t * E]);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mtp_e_, CL_TRUE, 0, (size_t)n * E * 4, x_host_.data(), 0, nullptr, nullptr));
    {
      cl_kernel kc = kernel("ops", "", "mtp_concat_hc");
      float eps = hp.eps;
      int EE = E, hc = HC, F2 = 2 * E, MM = MpR, TT = R, a32 = 1, fused = 1, gelu = 0;
      set_args(kc, 0, mtp_e_, hsrc, enorm_, hnorm_, EE, hc, eps, big_);
      size_t gws[2] = {256, (size_t)R}, lws[2] = {256, 1};
      run("mtp_concat", kc, 2, gws, lws);
      set_args(k_swiglu_, 0, big_, F2, MM, TT, aq_, asc_, absum_, a32, fused, gelu);  // quantization only
      size_t g2[2] = {256, (size_t)MpR};
      run("mtp_concat", k_swiglu_, 2, g2, lws);
    }
    x_ = mtp_x_;
    pos = p0;
    cur_T_ = R;
    linear("mtp_eh_proj", eh_proj_, MpR, x_, E, 0, 0, true);  // (row r * hc + s -> stream s of residual row r)
    cur_T_ = n;
    Layer& L = mtp_;
    hc_mix(L.hc_norm[0], L.hc_down[0], L.hc_up[0], n, Mp, act32_for(false), 0);
    layer_attn(L, n, Mp);
    hc_combine(L.hc_down[0].N, n);
    hc_mix(L.hc_norm[1], L.hc_down[1], L.hc_up[1], n, Mp, 1, 0);
    layer_moe(L, n, Mp);
    hc_combine(L.hc_down[1].N, n);
    if (hout) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hout, (size_t)(n - 1) * W4, 0, W4, 0, nullptr, nullptr));
    if (logits) {
      cur_T_ = 1;
      hc_mix(mtp_hc_norm_, mtp_hc_down_, mtp_hc_up_, 1, 16, 1, n - 1);
      if (draft_head_on()) linear("lm_head_draft", draft_head_, 16, logits_, draft_head_.N, 0, 0, true);  // (ARC_MTP_VOCAB)
      else linear("lm_head", lm_head_, 16, logits_, n_logits(), 0, 0, true);
    }
    x_ = saved_x;
    pos = saved_pos;
    cur_T_ = saved_T;
  }
  // Keeps the MTP KV cache in step with a main-model chunk at positions p0..p0+T-1 (x_ holds its final residual
  // stream): row r pairs token r with the hidden state of position p0+r-1. Leaves hlast_ = hidden of the last row.
  void mtp_prefill(const int* toks, int T, int Mp, int p0) {
    if (hp.hc) {  // (Flash Next: the rows' residual streams as they are, hc * E floats a row)
      const size_t W4 = mtp_hw() * 4;
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, 0, W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hfin_, 0, W4, (size_t)T * W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hfin_, hlast_, (size_t)T * W4, 0, W4, 0, nullptr, nullptr));
      mtp_rows(toks, hfin_, T, p0, false);
      return;
    }
    const size_t E4 = (size_t)hp.n_embd * 4;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, 0, E4, 0, nullptr, nullptr));
    {
      float eps = hp.eps;
      int E = hp.n_embd, M = Mp, TT = T, r0 = 0, wh = 1, a32 = 1;
      set_args(k_rmsnorm_, 0, x_, r0, out_norm_, E, M, TT, eps, aq_, asc_, absum_, hfin1_, wh, a32);
      size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
      run("mtp_concat", k_rmsnorm_, 2, gws, lws);
    }
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hfin_, hlast_, (size_t)T * E4, 0, E4, 0, nullptr, nullptr));
    mtp_rows(toks, hfin_, T, p0, false);
  }
  // The rows of accepted drafts (their MTP KV entries, now with the main model's hidden states) are processed
  // lazily, together with the next draft.
  void flush_mtp_pending() {
    if (pend_toks_.empty()) return;
    const std::vector<int> t = pend_toks_;
    pend_toks_.clear();
    mtp_rows(t.data(), hpend_, (int)t.size(), pos - (int)t.size(), false);
  }

 public:
  // ---------------------------------------------------------------- D1: drafting over a reduced vocabulary
  // ARC_MTP_VOCAB=N (2026-11-21, opt-in; QUEUE D1, the idea from FR-Spec, Zhao et al., ACL 2025; no code taken): the
  // MTP block's drafts read only N rows of the output head, the most frequent tokens of the model's vocabulary
  // (scripts/draft-vocab/vocab-<vocabulary size>.txt, tools/make_draft_vocab.ps1) and every control token, gathered
  // at load into a head of their own (draft_head_, N / V of lm_head's bytes). Every draft of the full head ran all
  // 248,320 rows: half of a Windows A770's drafting time (hansong80, #45), 23.7 % of the laptop's MTP GPU time.
  // Verification keeps the whole vocabulary: a draft is kept only when the model's own pass picks the same token, so
  // the text is plain's; a token outside the N is just never drafted (fewer drafts accepted, never a different text).
  // The confidence test for a further draft (opt.mtp_min_p) then reads the probability within the N. Qwen's MTP block
  // and Flash Next's; not Gemma's drafter or DFlash2, not a split model's shards
  GpuWeight draft_head_;        // (empty when off)
  std::vector<int> draft_ids_;  // (row i of draft_head_ is token draft_ids_[i], ascending)
  // (the variable's value, -1 when unset)
  static int mtp_vocab_var() {
    static const int n = getenv("ARC_MTP_VOCAB") ? std::max(0, atoi(getenv("ARC_MTP_VOCAB"))) : -1;
    return n;
  }
  mutable int dfl_vocab_file_ok_ = -1;  // (-1 unknown, 0 missing, 1 present)
  // ARC_DFL_VOCAB=N: reduced draft head vocabulary for DFlash2 (default 32768 on discrete GPUs with n_vocab > 65536
  // when scripts/draft-vocab/vocab-<V>.txt exists, else 0 = full head). Explicit ARC_DFL_VOCAB=N is always honored.
  // Verification always uses the full lm_head_, so greedy text stays bit-for-bit identical.
  static int dfl_vocab_var() {
    static const int n = getenv("ARC_DFL_VOCAB") ? std::max(0, atoi(getenv("ARC_DFL_VOCAB"))) : -1;
    return n;
  }
  int dfl_vocab_env() const {
    const int v = dfl_vocab_var();
    if (v >= 0) return v;
    if (zrt::integrated() || hp.n_vocab <= 65536) return 0;
    if (dfl_vocab_file_ok_ < 0) dfl_vocab_file_ok_ = draft_vocab_file(hp.n_vocab).empty() ? 0 : 1;
    return dfl_vocab_file_ok_ ? 32768 : 0;
  }
  bool dfl_head_on() const { return dfl_vocab_env() > 0 && draft_head_on(); }
  // (this engine's: EngineOptions::mtp_vocab when a model-list variant set it, else the environment's, else the
  //  GPU kind's, gemm::GpuDefaults::mtp_vocab: 65536 on the B-series since 2026-12-19; 0 the full head)
  int mtp_vocab_env() const {
    return opt.mtp_vocab >= 0 ? opt.mtp_vocab : mtp_vocab_var() >= 0 ? mtp_vocab_var() : gemm_defaults().mtp_vocab;
  }
  // the ranked list next to the package (zero/kernels/../../scripts, kernels/../scripts) or in the folder run from
  std::vector<int> draft_vocab_file(int V) const {
    namespace fs = std::filesystem;
    const std::string name = "vocab-" + std::to_string(V) + ".txt";
    const fs::path kd(opt.kernel_dir);
    std::vector<int> ids;
    for (const fs::path& p : {kd / ".." / ".." / "scripts" / "draft-vocab" / name, kd / ".." / "scripts" / "draft-vocab" / name,
                              fs::current_path() / "scripts" / "draft-vocab" / name}) {
      std::ifstream f(p);
      if (!f) continue;
      for (std::string l; std::getline(f, l);) {
        if (l.empty() || l[0] == '#') continue;
        const int id = atoi(l.c_str());
        if (id >= 0 && id < V) ids.push_back(id);
      }
      break;
    }
    return ids;
  }
  // (from load_head: the head's raw rows on the host, the type they were uploaded in)
  void load_draft_head(uint32_t type, const uint8_t* data, size_t nbytes, int full_vocab = 0) {
    if (tp_on()) return;  // (a split drafts from each shard's slice of the main head, mtp_draft_split)
    const bool for_dfl = !opt.dflash.empty() && !hp.gemma && !hp.inkling && !hp.ds41;
    const bool has_mtp_cand = !hp.nanbeige && opt.mtp && opt.mtp_block && pp_last();
    const int want_dfl = for_dfl ? dfl_vocab_env() : 0;
    const int want_mtp = has_mtp_cand ? mtp_vocab_env() : 0;
    const int want = (for_dfl && !has_mtp_cand) ? want_dfl : (want_dfl > 0 ? want_dfl : want_mtp);
    if (want <= 0) return;  // (the full head drafts)
    const int V = full_vocab > 0 ? full_vocab : lm_head_.N;
    if ((!has_mtp_cand && !for_dfl) || hp.gemma || V <= 0 || draft_head_on()) return;
    const int N = std::min(V, (want + 63) / 64 * 64);  // (whole groups of 64 rows: the GEMV's row groups)
    if (for_dfl && !has_mtp_cand && N >= V) return;  // (no reduction: keep using lm_head_ directly)
    std::vector<char> in(V, 0);
    std::vector<int> ids;
    auto take = [&](int id) {
      if (id >= 0 && id < V && !in[id] && (int)ids.size() < N) in[id] = 1, ids.push_back(id);
    };
    // (the control and user-defined tokens first: the end of a turn, <think>, the tool-call tags must stay draftable)
    if (const auto* ty = f_.get_ints("tokenizer.ggml.token_type"))
      for (int i = 0; i < (int)ty->size() && i < V; ++i)
        if ((*ty)[i] == 3 || (*ty)[i] == 4) take(i);
    const std::vector<int> ranked = draft_vocab_file(V);
    if (ranked.empty() && want_dfl <= 0) {
      // (a warning only when asked for: the GPU kind's default meets models of other vocabularies at every load)
      if (opt.mtp_vocab >= 0 || mtp_vocab_var() >= 0)
        LOG_WRN("ARC_MTP_VOCAB=%d: no scripts/draft-vocab/vocab-%d.txt for this vocabulary: the full head drafts\n", want, V);
      else
        LOG_INF("MTP drafts from the full head: no scripts/draft-vocab/vocab-%d.txt for this vocabulary (the GPU "
                "kind's default ARC_MTP_VOCAB=%d applies to Qwen's)\n", V, want);
      return;
    }
    for (int id : ranked) take(id);
    // (past the list: the lowest ids, BPE/SPM first merges)
    for (int id = 0; id < V && (int)ids.size() < N; ++id) take(id);
    std::sort(ids.begin(), ids.end());  // (so the first of equal logits is the lowest id, as in the full head)
    const size_t rb = nbytes / (size_t)V;
    const HostRows sub = host_rows((size_t)N * rb, [&] {
      std::vector<uint8_t> s((size_t)N * rb);
      for (int i = 0; i < N; ++i) memcpy(s.data() + (size_t)i * rb, data + (size_t)ids[i] * rb, rb);
      return s;
    });
    draft_head_.N = N;
    draft_head_.K = lm_head_.K;
    draft_head_.type = type;
    draft_head_.raw = upload_padded(type, sub.data(), sub.size());
    draft_head_.host = up_host_;
    draft_ids_ = ids;
    zlog::eprintf("inferzero: drafts from %d of the %d tokens (%s; %d listed, %.0f MB of the head), "
                  "verification from all\n", N, V, want_dfl > 0 ? "ARC_DFL_VOCAB" : "ARC_MTP_VOCAB",
                  (int)ranked.size(), sub.size() / 1e6);
  }
  bool draft_head_on() const { return draft_head_.N > 0; }

  // ---------------------------------------------------------------- MTP speculative decoding (has_mtp)
  // Drafts per verification pass: Qwen's DeltaNet keeps state copies after tokens 0 and 1 (two drafts); Gemma has
  // no recurrent state, a rejected draft only moves the position back.
  // (Qwen: one DeltaNet state copy per draft, allocated for --mtp-drafts; Gemma's drafter keeps no state)
  static constexpr int kMaxDrafts = 7;  // (Qwen3.8's MTP block is trained for 7)
  // default MTP drafts per step (later ones chained while the block is confident, opt.mtp_min_p). With the
  // token-outer verification GEMVs (16 Oct night), code answers: 27B 3 -> 7 drafts 12.6 -> 14.7 tok/s, 35B 3 -> 5
  // 34.2 -> 38.6; Indonesian prose equal (27B 7.0, 35B 23.4 / 23.1). 9B 2, 4B 3 (not re-measured); Gemma's drafter 2.
  // (Qwen3.8 Flash Next's MTP head, QUEUE F34, laptop, 128 code tokens: plain 6.65, 1 / 2 / 3 / 5 drafts 7.02 / 7.57 /
  //  7.84 / 7.06 tok/s; a verification pass reads every row's experts, from the SSD here: 3)
  int mtp_block_drafts() const {
    return hp.gemma ? (hp.moe ? 3 : 2) : hp.hc ? 3 : hp.moe ? 5 : hp.n_embd >= 5120 ? 7 : hp.n_embd <= 2560 ? 3 : 2;
  }
  int max_drafts() const { return gemma_mtp_ ? 3 : std::clamp(opt.mtp_drafts, 2, kMaxDrafts); }
  // The MTP block's KV rows of the pending accepted drafts and of `tok`, as its own drafts would write them, when
  // another drafter (DFlash2, copy drafting) drafts this step: the block attends to every position once it drafts again
  // (without the rows: stale memory)
  void mtp_sync_rows(int tok) {
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    std::vector<int> toks = pend_toks_;
    const int np = (int)toks.size();
    if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * E4, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * E4, E4, 0, nullptr, nullptr));
    toks.push_back(tok);
    pend_toks_.clear();
    mtp_rows(toks.data(), hfin_, np + 1, pos - np, false);
  }
  // copy drafting (R1): the context s = hist + [tok]; the most recent earlier place where s's last n tokens (n from
  // ARC_COPY_NGRAM, default 8, down to ARC_COPY_MIN, default 4) appear, and up to max_drafts of the tokens after it.
  // A pass over the context from its end per n (~0.1 ms each at 100K tokens); nothing found: empty
  // (--copy-draft or ARC_COPY_DRAFT=1, either one: no option turns the variable's on off; unset it for that)
  bool copy_on() const {
    static const bool e = getenv("ARC_COPY_DRAFT") && atoi(getenv("ARC_COPY_DRAFT")) != 0;
    return opt.copy_draft || e;
  }
  static std::vector<int> copy_lookup(const std::vector<int>& h, int tok, int max_drafts) {
    // (the 4B, 256 tokens, MTP 42.0 tok/s on a code edit, 29.4 on a summary: longest first from 8 down to 4 58.5 /
    //  30.2, from 4 to 2 56.8 / 28.7 (the summary's 2-token matches 27 % right); 3 to 2 51.6 / 28.1)
    static const int ng = getenv("ARC_COPY_NGRAM") ? std::clamp(atoi(getenv("ARC_COPY_NGRAM")), 1, 16) : 8;
    static const int nmin = getenv("ARC_COPY_MIN") ? std::clamp(atoi(getenv("ARC_COPY_MIN")), 1, ng) : std::min(ng, 4);
    const int L = (int)h.size() + 1;  // (s[L - 1] = tok)
    auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
    for (int n = std::min(ng, L - 1); n >= nmin; --n) {
      // j: the last token of an earlier match (j < L - 1), the drafts s[j + 1 ..]
      for (int j = L - 2; j >= n - 1; --j) {
        int k = 0;
        while (k < n && s(j - k) == s(L - 1 - k)) ++k;
        if (k < n) continue;
        std::vector<int> d;
        for (int i = j + 1; i < L && (int)d.size() < max_drafts; ++i) d.push_back(s(i));
        return d;
      }
    }
    return {};
  }
  bool copy_used_ = false;
  bool last_draft_copy() const { return copy_used_; }  // the drafts of the last mtp_draft were copied (R1)
  // Split draft step (--gpus N --mtp). GPU 0 alone holds the MTP layer: it runs it over the pending rows and `tok`,
  // then publishes the last output row (n_embd floats), head-mixed for hyper-connection models. Every shard runs its
  // own vocabulary slice over that row, and mtp_global_argmax picks one token, the same on every shard. The next draft
  // repeats with that token. A second draft is made only above opt.mtp_min_p: each shard publishes its slice's max and
  // sum of exponentials, GPU 0 combines them (the global softmax of the chosen token) and publishes stop or continue,
  // so no shard decides alone.
  // `tok` is the next token (sampled, not yet processed; it goes to position pos). Returns up to `max_drafts` greedy
  // drafts of the MTP block for the tokens after it: the second one is chained on the block's own output and only
  // made when the first has probability >= opt.mtp_min_p.
  // hist: the tokens before `tok` (positions 0 .. pos - 1, the accepted drafts included). With opt.copy_draft, when the
  // last tokens up to `tok` appeared earlier in it, the tokens that followed there are the drafts (copy drafting, R1)
  std::vector<int> mtp_draft(int tok, int max_drafts, const std::vector<int>* hist = nullptr) {
    // (copy drafting on a tensor split mirrors on every shard (PR #140); a layer split does not (#161): its last
    //  stage drafts alone, the earlier ones hold no MTP block or drafter buffer to run; they see the drafts in
    //  verify(), which does mirror)
    TpMirror tp_mirror_(tp_front_ != nullptr, this, [&](Engine& tp_e_) { tp_e_.mtp_draft(tok, max_drafts, hist); },
                        TpMirror::kNone, 0);
    const PartScope part(*this, kDraft);
    copy_used_ = false;
    if (sp_dsp_) return sp_dsp_draft(tok, max_drafts);  // (Spark2.5 DSpark drafter, zero/engine_dspark_spark.h)
    if (dsp_) return dsp_draft(tok, max_drafts);  // (Inkling 2's DSpark drafter, zero/engine_dspark.h)
    if (hist && copy_on()) {
      const int md = std::clamp(max_drafts, 1, std::min(this->max_drafts(), std::max(1, ctx - pos - 1)));
      std::vector<int> cd = copy_lookup(*hist, tok, md);
      if (!cd.empty()) {
        dfl_used_ = false;
        copy_used_ = true;
        // Each shard syncs its own MTP rows before a later MTP draft.
        if (mtp_block_) mtp_sync_rows(tok);
        return cd;
      }
    }
    // No drafter loaded (--copy-draft without --mtp: copy drafting alone; it fell through to the MTP block's null buffers,
    // a crash at the first request, issue #127, 2026-12-10): no drafts, the caller decodes the token alone. Not on a
    // split: GPUs 1.. have no MTP layer (has_mtp false) and must reach mtp_draft_split with GPU 0 (its collectives)
    if (!has_mtp && !tp_on()) return {};
    dfl_used_ = dfl_ && (!mtp_block_ || dfl_pick());
    if (dfl_used_) {
      if (mtp_block_) mtp_sync_rows(tok);
      max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, std::min(kMaxDrafts, dfl_B_ - 1)));
      if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
      return dflash_draft(tok, max_drafts);
    }
    if (gemma_mtp_) {
      max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, this->max_drafts()));
      if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
      return gemma_draft(tok, max_drafts);
    }
    if (tp_on() && tp_) {  // (a split: the MTP layer is on GPU 0 or MTP is off; copy drafting above is the same on every shard)
      if (!mtp_split_on_) return {};
      return mtp_draft_split(tok, max_drafts);
    }
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    std::vector<int> toks = pend_toks_;
    const int np = (int)toks.size();
    if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * E4, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * E4, E4, 0, nullptr, nullptr));
    toks.push_back(tok);
    pend_toks_.clear();
    max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, kMaxDrafts));
    if (dfl_) max_drafts = std::min(max_drafts, mtp_block_drafts());  // (with DFlash2 the drafts setting is its 7)
    if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
    std::vector<int> drafts;
    mtp_rows(toks.data(), hfin_, np + 1, pos - np, true, max_drafts > 1 ? mtp_h_ : nullptr);
    // (ARC_MTP_VOCAB: the reduced head's N logits, row i the token draft_ids_[i])
    const size_t nl = draft_head_on() ? (size_t)draft_head_.N : (size_t)hp.n_vocab;
    for (int k = 0;; ++k) {
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, nl * 4, mtp_logits_host_.data(), 0, nullptr, nullptr));
      // (the first of equal values is the lowest id: draft_ids_ is ascending too)
      const size_t at = logit_scan::first_max(mtp_logits_host_.data(), nl);
      const float mx = mtp_logits_host_[at];
      const int local_id = draft_head_on() ? draft_ids_[at] : (int)at;
      const int d = tp_on() ? mtp_global_argmax(mx, local_id, draft_head_on()) : local_id;
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      const double z = logit_scan::exp_sum(mtp_logits_host_.data(), nl, mx);
      // A vocab-sharded head has only a local softmax denominator; making this decision
      // per shard can desynchronize the next draft collective. Keep all TP ranks in lockstep.
      if (!tp_on() && 1.0 / z < opt.mtp_min_p) break;  // not confident: verify one draft only
      mtp_rows(&d, mtp_h_, 1, pos + 1 + k, true, mtp_h_);
    }
    collect_profile();
    // Emit rank-local draft IDs for the first 300 MTP steps. The GPU test harness compares
    // these logs across tensor shards; keep the drafter itself free of cross-shard traffic.
    if ((tp_on() || opt.pp_size > 1) && mtp_trace_on()) {
      static int mtp_debug_trace_steps = 0;
      if (mtp_debug_trace_steps < 300) {
        std::string ids;
        for (int id : drafts) {
          if (!ids.empty()) ids += ',';
          ids += std::to_string(id);
        }
        zlog::eprintf("MTP_DRAFT_IDS rank=%d step=%d ids=%s\n", opt.tp_rank, mtp_debug_trace_steps, ids.c_str());
      }
      ++mtp_debug_trace_steps;
    }
    return drafts;
  }
  // Main-model pass over [tok, drafts...] at positions pos, pos+1, ... Returns the logits of every row (row i
  // predicts the token after row i's token). The DeltaNet states after each draft-free prefix are kept so that
  // verify_done() can drop rejected drafts.
  // (a layer split, #161: the mirrored call runs this on every stage -- the rows of the stage before as forward
  //  takes them, this stage's rows saved for the next one; the last stage alone reads the head's rows)
  const std::vector<float>& verify(int tok, const std::vector<int>& drafts) {
    TP_MIRROR_ROWS(verify(tok, drafts), TpMirror::kSpecLogits, 1 + (int)drafts.size());
    const PartScope part(*this, kVerify);
    deferred_ = false;  // (engine_compact.h)
    if (sp_dsp_) return sp_dsp_verify(tok, drafts);
    if (dsp_) return dsp_verify(tok, drafts);
    const int T = 1 + (int)drafts.size();
    if (drafts.empty() || (int)drafts.size() > max_drafts()) throw std::runtime_error("verify: too many drafts");
    if (pos + T > ctx) throw std::runtime_error("context overflow");
    if (!pp_last()) pp_out_->assign((size_t)T * hp.hce(), 0.0f);  // (a stage before the last: its rows, not logits)
    if (has_mtp) flush_mtp_pending();
    std::vector<int> toks{tok};
    toks.insert(toks.end(), drafts.begin(), drafts.end());
    last_drafts_ = drafts;
    vrows_ = false;
    if (hp.hc && hp.ple_layer >= 0) hc_spec_save(tok);  // (before embed: it advances the token ids)
    else if (hp.qsa_own) qsa_spec_save();               // (the QSA 27B: its tails, engine_qwen.h)
    ring_guard(T);  // (Gemma: a snapshot's rings' window, see Engine::forward)
    if (pp_first()) embed(toks.data(), T, 16);
    else {  // (a layer split's later stage: the stage before's rows, as forward)
      pp_load(0, T, 16, x_);
      if (has_ple()) ple_embed_tokens(toks.data(), T);
    }
    if (dfl_) dfl_window(pos, T);
    spec_ = !gemma_mtp_;
    for (auto& L : layers_) run_layer(L, T, 16);
    fail_point();
    spec_ = false;
    pos += T;
    if (!pp_last()) {  // (an earlier stage: its rows to the next one, no head)
      pp_save(0, T, x_);
      if (pos > written_hi_) written_hi_ = pos;
      collect_profile();
      static const std::vector<float> none;
      return none;
    }
    head_rows(0, T, out_norm_, has_mtp ? hver_ : nullptr);
    if (!skip_logits_read())  // (engine_compact.h)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * T * 4, spec_logits_host_.data(),
                                   0, nullptr, nullptr));
    if (pos > written_hi_) written_hi_ = pos;
    collect_profile();
    return host_rows(spec_logits_host_);
  }
  // The first `accepted` drafts of the last verify() turned out right; the rest are dropped.
  void verify_done(int accepted) {
    TP_MIRROR(verify_done(accepted), TpMirror::kNone, 0);
    const PartScope part(*this, kSettle);
    if (sp_dsp_) return sp_dsp_verify_done(accepted);
    if (dsp_) return dsp_verify_done(accepted);
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    const cl_mem dfl_src = vrows_ ? dfl_vrows_ : nullptr;  // (a batched pass: the slot's own copy of its rows)
    vrows_ = false;
    const int nd = (int)last_drafts_.size();
    accepted = std::clamp(accepted, 0, nd);
    if (!gemma_mtp_)
      for (auto& L : layers_) {
        if (!hp.recurrent(L.il)) continue;
        if (accepted < nd) {
          // the states after token `accepted`: the same recurrence over the pass's first accepted + 1 tokens, from the
          // states before it (same kernel, same inputs: the values the pass computed there)
          const int C = hp.conv_dim(), nk = hp.ssm_nk, nv = hp.ssm_nv, rows = accepted + 1;
          // (ARC_GDN_SPEC_FUSE=1: the pass left the raw [alpha | beta] rows in L.abin and the history before it in
          //  L.conv_pre, so the replay makes the gates itself (-DFUSE_GATES) and the rebuild reads that history
          //  (-DCONV_SRC) instead of the copy back)
          const bool sf = gdn_spec_fuse_on();
          cl_kernel kr = sf && gdn_fuse_ ? k_gdn_recur_g_ : k_gdn_recur_;
          set_args(kr, 0, L.xin, C, L.abin, nk, nv, L.S, rows, o_, L.S_next);
          if (sf && gdn_fuse_) set_args(kr, 9, L.dt_bias, L.ssm_a);
          size_t g1 = (size_t)nv * 128, l1 = 64;
          run("gdn_recur", kr, 1, &g1, &l1);
          if (sf) {
            if (!k_conv_upd_src_) k_conv_upd_src_ = kernel("ops", "-DCONV_SRC", "conv_state_update");
            size_t g2 = ((size_t)C + 255) / 256 * 256, l2 = 256;
            set_args(k_conv_upd_src_, 0, L.qkvin, L.conv_state, C, rows, L.conv_pre);
            run("conv_state_update", k_conv_upd_src_, 1, &g2, &l2);
          } else {
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_pre, L.conv_state, 0, 0, (size_t)3 * C * 4, 0, nullptr,
                                         nullptr));
            size_t g2 = ((size_t)C + 255) / 256 * 256, l2 = 256;
            set_args(k_conv_upd_, 0, L.qkvin, L.conv_state, C, rows);
            run("conv_state_update", k_conv_upd_, 1, &g2, &l2);
          }
        }
        std::swap(L.S, L.S_next);
      }
    if (hp.hc && hp.ple_layer >= 0 && accepted < nd) hc_rollback(accepted + 1);
    else if (hp.qsa_own && accepted < nd) qsa_rollback(accepted + 1);
    if (accepted < nd) pos -= nd - accepted;
    if (!has_mtp) {
      last_drafts_.clear();
      return;
    }
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hver_, hlast_, accepted * E4, 0, E4, 0, nullptr, nullptr));
    if (gemma_mtp_) {  // the drafter keeps no state of its own
      last_drafts_.clear();
      return;
    }
    if (dfl_) {  // DFlash: the context of the token and the accepted drafts (rows 0 .. accepted of the pass)
      dfl_commit(0, 0, accepted + 1, pos - accepted - 1, dfl_src);
      if (dfl_used_) dfl_ema_ = 0.75 * dfl_ema_ + 0.25 * accepted;
      if (dfl_used_ && dfl_probe_) {
        dfl_gap_ = dfl_ema_ >= dfl_min_acc() ? 8 : std::min(2 * dfl_gap_, 1 << 16);
        dfl_probe_ = false;
      }
      if (!mtp_block_) {
        last_drafts_.clear();
        return;
      }
    }
    // accepted draft i sits at position pos - accepted + i; its MTP row pairs it with the hidden state of the row before
    pend_toks_.assign(last_drafts_.begin(), last_drafts_.begin() + accepted);
    if (accepted) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hver_, hpend_, 0, 0, accepted * E4, 0, nullptr, nullptr));
    last_drafts_.clear();
  }
