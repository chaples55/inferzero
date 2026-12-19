// Spark-X2.5 / Spark-X2.6 DSpark speculative drafter (GGUF arch "dflash", e.g. Spark-X2.6-4B-DSpark-Q8_0.gguf).
// SWA drafter layers (window 512, head_dim 256, head-wise sigmoid attn gate, exact erf GeGLU), per-tap fc_norm + fc +
// enc.output_norm context injection, and low-rank Markov head (markov_w1 / markov_w2) over the shared target lm_head.
// A part of class Engine (zero/engine.h), included inside the class body after zero/engine_spark.h, not a header of
// its own.
// Hooks outside this file (CONTRIBUTING.md 3.3):
//   zero/engine.h            (--dspark enablement, reset, zero_context, rewind, restore, --slots guard, #include)
//   zero/engine_spark.h      (load_spark_dspark, sp_dsp_tap, sp_dsp_commit)
//   zero/engine_drafters.h   (mtp_draft, verify, verify_done dispatch)
//   zero/engine_sessions.h   (load_state resets sp_dsp_cn_)
//   zero/engine_slots.h      (restore_host resets sp_dsp_cn_)
//   zero/kernels/ops_dflash.cl (spark_tap_norm, spark_dsp_kv_store, spark_dsp_rope, spark_dsp_attn)

  struct SpDspLayer {
    GpuWeight qkv, kv, q, k, v, o, gu, gate, up, down;
    cl_mem attn_norm = nullptr, ffn_norm = nullptr, attn_gate = nullptr;
    cl_mem kc = nullptr, vc = nullptr;
    int cap = 0;
  };
  bool sp_dsp_ = false;
  std::unique_ptr<GgufFile> sp_dsp_f_;
  std::vector<SpDspLayer> sp_dsp_l_;
  std::vector<int> sp_dsp_taps_;  // 0-based target layer outputs (e.g. 2, 10, 18, 25, 33)
  int sp_dsp_H_ = 16, sp_dsp_HKV_ = 4, sp_dsp_F_ = 10240, sp_dsp_B_ = 7, sp_dsp_win_ = 512;
  int sp_dsp_mask_id_ = 2, sp_dsp_R_ = 256, sp_dsp_cn_ = 0, sp_dsp_tap_cap_ = 512;
  int sp_dsp_commit_cap_ = 16;
  float sp_dsp_eps_ = 1e-6f, sp_dsp_base_ = 10000.0f;
  GpuWeight sp_dsp_fc_, sp_dsp_head_;
  std::vector<int> sp_dsp_ids_map_;
  cl_mem sp_dsp_vmap_ = nullptr;
  cl_mem sp_dsp_fc_norm_ = nullptr, sp_dsp_enc_norm_ = nullptr, sp_dsp_onorm_ = nullptr;
  const GgufTensor* sp_dsp_w1_ = nullptr;
  const GgufTensor* sp_dsp_w2_ = nullptr;
  cl_mem sp_dsp_w1g_ = nullptr, sp_dsp_w2g_ = nullptr;
  cl_mem sp_dsp_cidx_ = nullptr, sp_dsp_cval_ = nullptr, sp_dsp_ids_ = nullptr;
  cl_mem sp_dsp_tap_ = nullptr, sp_dsp_g_ = nullptr, sp_dsp_kv_ = nullptr, sp_dsp_rt_ = nullptr;
  cl_mem sp_dsp_x_ = nullptr, sp_dsp_xn_ = nullptr, sp_dsp_qkv_ = nullptr;
  cl_mem sp_dsp_gate_ = nullptr, sp_dsp_o_ = nullptr;
  cl_mem sp_dsp_attn_part_ = nullptr, sp_dsp_attn_cnt_ = nullptr;
  cl_kernel k_sp_tap_norm_ = nullptr, k_sp_dsp_kv_ = nullptr, k_sp_dsp_rope_ = nullptr;
  cl_kernel k_sp_dsp_attn_ = nullptr, k_sp_dsp_topk_ = nullptr, k_sp_dsp_sel_ = nullptr;
  cl_kernel k_sp_rope_tab_ = nullptr;
  std::vector<float> sp_dsp_lg_;

  static bool sp_dsp_cpu() {
    static const bool on = getenv("ARC_DSP_CPU") && atoi(getenv("ARC_DSP_CPU")) != 0;
    return on;
  }
  static int sp_dsp_vocab_env() {
    static const int v = getenv("ARC_DSP_VOCAB") ? std::max(0, atoi(getenv("ARC_DSP_VOCAB"))) : 0;
    return v;
  }

  cl_mem sp_dsp_load_f32(const GgufFile& d, const std::string& name, size_t expected_elems) {
    const GgufTensor& t = d.get(name);
    if (t.nelements() != expected_elems)
      throw std::runtime_error("Spark DSpark: unexpected element count for " + name);
    if (opt.dry) return buf(expected_elems * 4);
    std::vector<float> v(expected_elems);
    dequant_row(t.type, t.data, (int)expected_elems, v.data());
    return buf(v.size() * 4, v.data());
  }

  GpuWeight sp_dsp_load_w(const GgufFile& d, const std::string& name) {
    const GgufTensor& t = mat(d.get(name));
    const int K = (int)t.dims[0], N = (int)t.dims[1];
    up_name_ = name;
    if (float_type(t.type)) {
      const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, N, K), [&] {
        return requant_rows_q8_0(t.type, t.data, t.nbytes / (size_t)N, N, K);
      });
      return make_weight(GGML_Q8_0, q8.data(), q8.size(), N, K, kRoles - 1);
    }
    return make_weight(t.type, t.data, t.nbytes, N, K, kRoles - 1);
  }

  GpuWeight sp_dsp_load_w_stack(const GgufFile& d, std::initializer_list<std::string> names) {
    const GgufTensor& t0 = mat(d.get(*names.begin()));
    const bool flt = float_type(t0.type);
    const int K = (int)t0.dims[0];
    size_t cat_n = 0;
    int N = 0;
    for (const std::string& n : names) {
      const GgufTensor& t = mat(d.get(n));
      if (t.type != t0.type || t.dims[0] != t0.dims[0])
        throw std::runtime_error("Spark DSpark: mismatched stack tensor " + n);
      cat_n += flt ? matrix_bytes(GGML_Q8_0, (int)t.dims[1], K) : (size_t)t.nbytes;
      N += (int)t.dims[1];
    }
    const HostRows cat = host_rows(cat_n, [&] {
      std::vector<uint8_t> c;
      c.reserve(cat_n);
      for (const std::string& n : names) {
        const GgufTensor& t = d.get(n);
        if (flt) {
          const auto q = requant_rows_q8_0(t.type, t.data, t.nbytes / (size_t)t.dims[1], (int)t.dims[1], K);
          c.insert(c.end(), q.begin(), q.end());
        } else {
          c.insert(c.end(), t.data, t.data + t.nbytes);
        }
      }
      return c;
    });
    up_name_.clear();
    for (const std::string& n : names) up_name_ += (up_name_.empty() ? "" : " + ") + n;
    return make_weight(flt ? GGML_Q8_0 : t0.type, cat.data(), cat.size(), N, K, kRoles - 1);
  }

  cl_mem sp_dsp_load_f16_rows(const GgufTensor& t, const std::vector<int>* map) {
    const int R = (int)t.dims[0], V = (int)t.dims[1];
    const int n_rows = map ? (int)map->size() : V;
    cl_mem m = buf((size_t)n_rows * R * 2);
    if (opt.dry) return m;
    const size_t rb = t.nbytes / (size_t)V;
    std::vector<float> f((size_t)R);
    std::vector<uint16_t> h((size_t)4096 * R);
    for (int r0 = 0; r0 < n_rows; r0 += 4096) {
      const int n = std::min(4096, n_rows - r0);
      for (int c = 0; c < n; ++c) {
        const int src = map ? (*map)[r0 + c] : (r0 + c);
        dequant_row(t.type, t.data + (size_t)src * rb, R, f.data());
        for (int r = 0; r < R; ++r) h[(size_t)c * R + r] = f32_to_fp16(f[r]);
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, m, CL_TRUE, (size_t)r0 * R * 2, (size_t)n * R * 2,
                                    h.data(), 0, nullptr, nullptr));
    }
    return m;
  }

  void sp_dsp_build_vocab() {
    sp_dsp_ids_map_.clear();
    sp_dsp_head_ = {};
    sp_dsp_vmap_ = nullptr;
    const int want = sp_dsp_vocab_env(), V = hp.n_vocab;
    if (want <= 0 || want >= V) return;
    const std::vector<int> ranked = draft_vocab_file(V);
    if (ranked.empty()) {
      LOG_WRN("ARC_DSP_VOCAB=%d: no scripts/draft-vocab/vocab-%d.txt for this vocabulary: full head drafts\n",
              want, V);
      return;
    }
    const int N = std::min(V, (want + 63) / 64 * 64);
    std::vector<char> in(V, 0);
    std::vector<int> ids;
    auto take = [&](int id) {
      if (id >= 0 && id < V && !in[id] && (int)ids.size() < N) { in[id] = 1; ids.push_back(id); }
    };
    if (const auto* ty = f_.get_ints("tokenizer.ggml.token_type"))
      for (int i = 0; i < (int)ty->size() && i < V; ++i)
        if ((*ty)[i] == 3 || (*ty)[i] == 4) take(i);
    for (int id : ranked) take(id);
    for (int id = 0; id < V && (int)ids.size() < N; ++id) take(id);
    std::sort(ids.begin(), ids.end());
    const GgufTensor& ht = f_.find("output.weight") ? f_.get("output.weight") : *tok_embd_;
    const int E = hp.n_embd;
    const bool flt = float_type(ht.type);
    const size_t rb = ht.nbytes / (size_t)V;
    const uint32_t wtype = flt ? GGML_Q8_0 : ht.type;
    const size_t sbytes = flt ? matrix_bytes(GGML_Q8_0, N, E) : (size_t)N * rb;
    const HostRows sub = host_rows(sbytes, [&] {
      if (flt) {
        std::vector<float> tmp((size_t)N * E);
#pragma omp parallel for if (N > 256)
        for (int i = 0; i < N; ++i)
          dequant_row(ht.type, ht.data + (size_t)ids[i] * rb, E, &tmp[(size_t)i * E]);
        return quantize_rows_q8_0(tmp.data(), N, E);
      }
      std::vector<uint8_t> s(sbytes);
      for (int i = 0; i < N; ++i) memcpy(s.data() + (size_t)i * rb, ht.data + (size_t)ids[i] * rb, rb);
      return s;
    });
    up_name_ = "spark_dsp_head";
    sp_dsp_head_ = make_weight(wtype, sub.data(), sub.size(), N, E, kRoles - 1);
    sp_dsp_ids_map_ = ids;
    sp_dsp_vmap_ = buf((size_t)N * 4, opt.dry ? nullptr : ids.data());
    if (!opt.dry)
      LOG_INF("Spark DSpark: reduced draft vocab %d / %d tokens (ARC_DSP_VOCAB, target verifies full)\n", N, V);
  }

  void sp_dsp_rope_table(int p0, int n) {
    if (!k_sp_rope_tab_) k_sp_rope_tab_ = kernel("ops", "", "rope_table");
    int hd = 256, pp = p0, uff = 0;
    float base = sp_dsp_base_;
    set_args(k_sp_rope_tab_, 0, sp_dsp_rt_, hd, pp, base, sp_dsp_enc_norm_, uff);
    size_t gws[2] = {128, (size_t)n};
    run("dsp_rope_tab", k_sp_rope_tab_, 2, gws, nullptr);
  }

  void load_spark_dspark(const std::string& path) {
    if (opt.tp_size > 1 || opt.pp_size > 1) {
      if (!opt.dry && opt.tp_rank == 0 && pp_first())
        LOG_WRN("Spark DSpark: multi-GPU (--gpus / --split layer) is not supported yet; drafting disabled\n");
      return;
    }
    struct W8Off { bool& r; bool w; W8Off(bool& x) : r(x), w(x) { r = false; } ~W8Off() { r = w; } } w8off(w8_resident);
    try {
      sp_dsp_f_ = std::make_unique<GgufFile>(path);
      const GgufFile& d = *sp_dsp_f_;
      if (d.get_str("general.architecture") != "dflash" || !d.find("fc.weight") || !d.find("markov_w1.weight") ||
          !d.find("markov_w2.weight"))
        throw std::runtime_error("Spark DSpark: " + path +
                                 " is not a Spark DSpark drafter (arch dflash with fc + markov_w1/w2)");
      auto I = [&](const std::string& k, int64_t def = -1) { return (int)d.get_int("dflash." + k, def); };
      const int nl = I("block_count"), E = hp.n_embd;
      sp_dsp_H_ = I("attention.head_count", hp.n_head);
      sp_dsp_HKV_ = I("attention.head_count_kv", hp.n_head_kv);
      sp_dsp_F_ = I("feed_forward_length", hp.n_ff);
      sp_dsp_B_ = I("block_size", 7);
      sp_dsp_win_ = I("attention.sliding_window", 512);
      sp_dsp_eps_ = (float)d.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-6);
      sp_dsp_base_ = (float)d.get_float("dflash.rope.freq_base_swa", d.get_float("dflash.rope.freq_base", 10000.0));
      sp_dsp_mask_id_ = (int)d.get_int("tokenizer.ggml.mask_token_id", d.get_int("tokenizer.ggml.padding_token_id", 2));
      const auto* tl = d.get_ints("dflash.target_layers");
      if (!tl || tl->empty() || nl < 1 || I("embedding_length") != E || I("attention.key_length", 256) != 256 ||
          I("attention.value_length", 256) != 256 || sp_dsp_H_ <= 0 || sp_dsp_HKV_ <= 0 ||
          sp_dsp_H_ % sp_dsp_HKV_ != 0 || sp_dsp_F_ <= 0 || sp_dsp_F_ % 256 != 0 || sp_dsp_B_ < 2 || sp_dsp_B_ > 7 ||
          sp_dsp_win_ <= 0 || sp_dsp_mask_id_ < 0 || sp_dsp_mask_id_ >= hp.n_vocab)
        throw std::runtime_error("Spark DSpark: incompatible shape in " + path);
      sp_dsp_taps_.clear();
      for (int64_t t : *tl) {
        if (t < 1 || t > hp.n_layer)
          throw std::runtime_error("Spark DSpark: target_layer " + std::to_string(t) + " out of range");
        sp_dsp_taps_.push_back((int)t - 1);  // 1-based layer input -> 0-based layer output
      }
      const int nt = (int)sp_dsp_taps_.size(), QW = sp_dsp_H_ * 256, KG = sp_dsp_HKV_ * 256;
      const int max_fc_rows = (int)(((size_t)max_chunk * aq_max_k()) / ((size_t)nt * E));
      if (max_fc_rows < 16)
        throw std::runtime_error("Spark DSpark: activation buffer too small for " + std::to_string(nt) + " taps");
      sp_dsp_commit_cap_ = std::max(16, std::min({512, std::max(16, sp_dsp_win_), max_chunk, max_fc_rows}) / 16 * 16);
      sp_dsp_w1_ = &d.get("markov_w1.weight");
      sp_dsp_w2_ = &d.get("markov_w2.weight");
      if (sp_dsp_w1_->dims.size() != 2 || sp_dsp_w2_->dims.size() != 2 ||
          sp_dsp_w1_->dims[1] != (uint64_t)hp.n_vocab || sp_dsp_w2_->dims[1] != (uint64_t)hp.n_vocab ||
          sp_dsp_w1_->dims[0] == 0 || sp_dsp_w1_->dims[0] != sp_dsp_w2_->dims[0])
        throw std::runtime_error("Spark DSpark: unexpected markov_w1/w2 shape in " + path);
      sp_dsp_R_ = (int)sp_dsp_w1_->dims[0];
      sp_dsp_fc_norm_ = sp_dsp_load_f32(d, "fc_norm.weight", (size_t)nt * E);
      sp_dsp_fc_ = sp_dsp_load_w(d, "fc.weight");
      expect(sp_dsp_fc_, E, nt * E, "fc.weight");
      sp_dsp_enc_norm_ = sp_dsp_load_f32(d, "enc.output_norm.weight", (size_t)E);
      sp_dsp_onorm_ = sp_dsp_load_f32(d, "output_norm.weight", (size_t)E);
      sp_dsp_l_.clear();
      sp_dsp_l_.resize(nl);
      const int cap = swa_cap_ > 0 ? swa_cap_ : std::min(ctx, (sp_dsp_win_ + max_chunk + 255) / 256 * 256);
      for (int il = 0; il < nl; ++il) {
        SpDspLayer& L = sp_dsp_l_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.attn_norm = sp_dsp_load_f32(d, p + "attn_norm.weight", (size_t)E);
        L.ffn_norm = sp_dsp_load_f32(d, p + "ffn_norm.weight", (size_t)E);
        {
          const GgufTensor& gt = d.get(p + "attn_gate.weight");
          if (gt.dims.size() != 2 || gt.dims[0] != (uint64_t)E || gt.dims[1] != (uint64_t)sp_dsp_H_)
            throw std::runtime_error("Spark DSpark: unexpected shape for " + p + "attn_gate.weight");
          L.attn_gate = sp_dsp_load_f32(d, p + "attn_gate.weight", (size_t)E * sp_dsp_H_);
        }
        const uint32_t qt = d.get(p + "attn_q.weight").type;
        const uint32_t kt = d.get(p + "attn_k.weight").type;
        const uint32_t vt = d.get(p + "attn_v.weight").type;
        if (qt == kt && qt == vt) {
          L.qkv = sp_dsp_load_w_stack(d, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
          expect(L.qkv, QW + 2 * KG, E, p + "attn_q+k+v.weight");
          const size_t sbr = (size_t)E / 256 * raw_padded_sb_bytes(L.qkv.type);
          const size_t kv_off = (size_t)QW * sbr;
          if (!opt.dry && L.qkv.raw && kv_off % 128 == 0 && !(L.qkv.iq3t && (QW % 2))) {
            cl_buffer_region reg{kv_off, (size_t)(2 * KG) * sbr + kRawSlack};
            cl_int err;
            cl_mem vkv = clCreateSubBuffer(L.qkv.raw, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
            CL_CHECK(err);
            mems_.push_back(vkv);
            L.kv = make_weight(L.qkv.type, nullptr, (size_t)(2 * KG) * sbr, 2 * KG, E, kRoles - 1, &vkv);
            L.kv.iq3t = L.qkv.iq3t;
            L.kv.host = L.qkv.host;
          } else {
            L.k = sp_dsp_load_w(d, p + "attn_k.weight");
            L.v = sp_dsp_load_w(d, p + "attn_v.weight");
            expect(L.k, KG, E, p + "attn_k.weight");
            expect(L.v, KG, E, p + "attn_v.weight");
          }
        } else {
          L.q = sp_dsp_load_w(d, p + "attn_q.weight");
          L.k = sp_dsp_load_w(d, p + "attn_k.weight");
          L.v = sp_dsp_load_w(d, p + "attn_v.weight");
          expect(L.q, QW, E, p + "attn_q.weight");
          expect(L.k, KG, E, p + "attn_k.weight");
          expect(L.v, KG, E, p + "attn_v.weight");
        }
        L.o = sp_dsp_load_w(d, p + "attn_output.weight");
        expect(L.o, E, QW, p + "attn_output.weight");
        if (d.get(p + "ffn_gate.weight").type == d.get(p + "ffn_up.weight").type) {
          L.gu = sp_dsp_load_w_stack(d, {p + "ffn_gate.weight", p + "ffn_up.weight"});
          expect(L.gu, 2 * sp_dsp_F_, E, p + "ffn_gate+up.weight");
        } else {
          L.gate = sp_dsp_load_w(d, p + "ffn_gate.weight");
          L.up = sp_dsp_load_w(d, p + "ffn_up.weight");
          expect(L.gate, sp_dsp_F_, E, p + "ffn_gate.weight");
          expect(L.up, sp_dsp_F_, E, p + "ffn_up.weight");
        }
        L.down = sp_dsp_load_w(d, p + "ffn_down.weight");
        expect(L.down, E, sp_dsp_F_, p + "ffn_down.weight");
        L.cap = cap;
        const size_t kvb = (size_t)sp_dsp_HKV_ * cap * 256 * 2;
        L.kc = buf(kvb);
        L.vc = buf(kvb);
        fill(L.kc, kvb);
        fill(L.vc, kvb);
      }
      sp_dsp_build_vocab();
      sp_dsp_w1g_ = sp_dsp_load_f16_rows(*sp_dsp_w1_, nullptr);
      sp_dsp_w2g_ = sp_dsp_load_f16_rows(*sp_dsp_w2_, sp_dsp_ids_map_.empty() ? nullptr : &sp_dsp_ids_map_);
      // Only the trailing sp_dsp_win_ rows of a prompt chunk can ever be read by SWA drafter layers.
      sp_dsp_tap_cap_ = std::max(sp_dsp_win_, sp_dsp_B_ + 1);
      sp_dsp_tap_ = buf((size_t)sp_dsp_tap_cap_ * nt * E * 4);
      sp_dsp_g_ = buf((size_t)sp_dsp_commit_cap_ * E * 4);
      sp_dsp_kv_ = buf((size_t)sp_dsp_commit_cap_ * 2 * KG * 4);
      sp_dsp_rt_ = buf((size_t)std::max(sp_dsp_commit_cap_, sp_dsp_B_) * 128 * 8);
      sp_dsp_x_ = buf((size_t)sp_dsp_B_ * E * 4);
      sp_dsp_xn_ = buf((size_t)sp_dsp_B_ * E * 4);
      sp_dsp_qkv_ = buf((size_t)sp_dsp_B_ * (QW + 2 * KG) * 4);
      sp_dsp_gate_ = buf((size_t)sp_dsp_B_ * sp_dsp_H_ * 4);
      sp_dsp_o_ = buf((size_t)sp_dsp_B_ * QW * 4);
      sp_dsp_attn_part_ = buf((size_t)sp_dsp_B_ * sp_dsp_H_ * 8 * 260 * 4);
      {
        std::vector<int> z((size_t)sp_dsp_B_ * sp_dsp_H_, 0);
        sp_dsp_attn_cnt_ = buf(z.size() * 4, opt.dry ? nullptr : z.data());
      }
      sp_dsp_cidx_ = buf((size_t)sp_dsp_B_ * 128 * 4);
      sp_dsp_cval_ = buf((size_t)sp_dsp_B_ * 128 * 4);
      sp_dsp_ids_ = buf((size_t)sp_dsp_B_ * 4);
      if (sp_dsp_cpu()) sp_dsp_lg_.resize((size_t)sp_dsp_B_ * hp.n_vocab);
      has_mtp = dsp_ = sp_dsp_ = true;
      if (!opt.dry) {
        clFinish(cl_.queue);
        LOG_INF("Spark DSpark drafter: %d layers (SWA %d), block %d, Markov rank %d, taps [%d..%d], "
                "commit batch %d, %d drafts/step (%s)\n", nl, sp_dsp_win_, sp_dsp_B_, sp_dsp_R_,
                sp_dsp_taps_.front(), sp_dsp_taps_.back(), sp_dsp_commit_cap_, opt.mtp_drafts, path.c_str());
      }
    } catch (...) {
      sp_dsp_ = false;
      sp_dsp_l_.clear();
      sp_dsp_taps_.clear();
      sp_dsp_ids_map_.clear();
      sp_dsp_head_ = {};
      sp_dsp_f_.reset();
      throw;
    }
  }

  void sp_dsp_tap(int il, int r0, int n) {
    if (n <= 0) return;
    for (int k = 0; k < (int)sp_dsp_taps_.size(); ++k) {
      if (sp_dsp_taps_[k] != il) continue;
      if (!k_sp_tap_norm_) k_sp_tap_norm_ = kernel("ops", "", "spark_tap_norm");
      int E = hp.n_embd, NT = (int)sp_dsp_taps_.size(), kk = k, rr0 = r0;
      float eps = sp_dsp_eps_;
      set_args(k_sp_tap_norm_, 0, x_, sp_dsp_fc_norm_, sp_dsp_tap_, E, NT, kk, rr0, eps);
      size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
      run("dsp_tap", k_sp_tap_norm_, 2, gws, lws);
    }
  }

  void sp_dsp_commit(int r0, int n, int p0) {
    if (!sp_dsp_ || n <= 0) return;
    if (n > sp_dsp_win_) {
      const int skip = n - sp_dsp_win_;
      r0 += skip;
      p0 += skip;
      n = sp_dsp_win_;
    }
    const int E = hp.n_embd, NT = (int)sp_dsp_taps_.size(), KG = sp_dsp_HKV_ * 256;
    const int saved_T = cur_T_;
    struct Q2Off { bool& o; bool w; Q2Off(bool& x) : o(x), w(x) { o = true; } ~Q2Off() { o = w; } } q2off(q2_off_);
    if (!k_sp_dsp_kv_) k_sp_dsp_kv_ = kernel("ops", "-cl-intel-256-GRF-per-thread", "spark_dsp_kv_store");
    for (int g = 0; g < n; g += sp_dsp_commit_cap_) {
      const int m = std::min(sp_dsp_commit_cap_, n - g);
      const int Mp = m <= 8 ? 16 : (m + 15) / 16 * 16;
      cur_T_ = m;
      sp_dsp_rope_table(p0 + g, m);
      quant_rows(from(sp_dsp_tap_, (size_t)(r0 + g) * NT * E * 4), NT * E, Mp, m, 1);
      linear("dsp_fc", sp_dsp_fc_, Mp, sp_dsp_g_, E, 0, 0, true);
      rmsnorm_quant(sp_dsp_g_, 0, sp_dsp_enc_norm_, E, Mp, m, 1);
      for (auto& L : sp_dsp_l_) {
        if (L.kv.N) {
          linear("dsp_kv_inj", L.kv, Mp, sp_dsp_kv_, 2 * KG, 0, 0, true);
        } else {
          linear("dsp_k_inj", L.k, Mp, sp_dsp_kv_, 2 * KG, 0, 0, true);
          linear("dsp_v_inj", L.v, Mp, sp_dsp_kv_, 2 * KG, KG, 0, true);
        }
        int ld = 2 * KG, voff = KG, nkv = sp_dsp_HKV_, pp = p0 + g, cap = L.cap;
        set_args(k_sp_dsp_kv_, 0, sp_dsp_kv_, ld, voff, nkv, pp, sp_dsp_rt_, L.kc, L.vc, cap);
        size_t gws[2] = {(size_t)nkv * 16, (size_t)m}, lws[2] = {16, 1};
        run("dsp_kv_store", k_sp_dsp_kv_, 2, gws, lws);
      }
    }
    cur_T_ = saved_T;
    sp_dsp_cn_ = p0 + n;
  }

  std::vector<int> sp_dsp_draft(int anchor_tok, int max_drafts) {
    if (anchor_tok < 0 || anchor_tok >= hp.n_vocab) return {};
    const int nd = std::clamp(max_drafts, 1, std::min(sp_dsp_B_, std::max(1, ctx - pos - 1)));
    const int B = sp_dsp_B_, E = hp.n_embd, nh = sp_dsp_H_, nkv = sp_dsp_HKV_, F = sp_dsp_F_;
    const int QW = nh * 256, KG = nkv * 256, ldqkv = QW + 2 * KG, Mp = 16;
    const int hpg = nh / nkv;
    // 1. Embed [anchor_tok, mask, mask, ...] using target token_embd.weight
    std::vector<float> emb((size_t)B * E);
    const size_t rb = tok_embd_->nbytes / hp.n_vocab;
    for (int i = 0; i < B; ++i) {
      const int tid = (i == 0) ? anchor_tok : sp_dsp_mask_id_;
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tid * rb, E, &emb[(size_t)i * E]);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, sp_dsp_x_, CL_FALSE, 0, emb.size() * 4, emb.data(), 0, nullptr, nullptr));

    const int saved_T = cur_T_;
    cur_T_ = B;
    struct Q2Off { bool& o; bool w; Q2Off(bool& x) : o(x), w(x) { o = true; } ~Q2Off() { o = w; } } q2off(q2_off_);
    if (!k_sp_dsp_rope_) k_sp_dsp_rope_ = kernel("ops", "-cl-intel-256-GRF-per-thread", "spark_dsp_rope");
    if (!k_sp_dsp_attn_) k_sp_dsp_attn_ = kernel("ops", "-cl-intel-256-GRF-per-thread", "spark_dsp_attn");
    const int ctx_hi = std::min(pos, sp_dsp_cn_);
    const int ctx_lo = std::max(0, ctx_hi - sp_dsp_win_);
    const int ctx_len = std::max(0, ctx_hi - ctx_lo);
    const int ns = ctx_len > 0 ? std::min(8, (ctx_len + 63) / 64) : 1;
    const int n_pgrp = (hpg * B + 15) / 16;
    sp_dsp_rope_table(pos, B);

    for (auto& L : sp_dsp_l_) {
      {
        h8_pre_live_ = false;
        float eps = sp_dsp_eps_;
        int EE = E, MM = Mp, TT = B, r0 = 0, wh = 1, a32 = 1;
        set_args(k_rmsnorm_, 0, sp_dsp_x_, r0, L.attn_norm, EE, MM, TT, eps, aq_, asc_, absum_, sp_dsp_xn_, wh, a32);
        size_t rgws[2] = {256, (size_t)Mp}, rlws[2] = {256, 1};
        run("dsp_norm", k_rmsnorm_, 2, rgws, rlws);
      }
      if (L.qkv.N) {
        linear("dsp_qkv", L.qkv, Mp, sp_dsp_qkv_, ldqkv, 0, 0, true);
      } else {
        linear("dsp_q", L.q, Mp, sp_dsp_qkv_, ldqkv, 0, 0, true);
        linear("dsp_k", L.k, Mp, sp_dsp_qkv_, ldqkv, QW, 0, true);
        linear("dsp_v", L.v, Mp, sp_dsp_qkv_, ldqkv, QW + KG, 0, true);
      }
      {
        gemm::F32In ga;
        ga.in = sp_dsp_xn_, ga.ld_in = E, ga.K = E, ga.w = L.attn_gate, ga.wtype = (int)GGML_F32;
        ga.N = nh, ga.C = sp_dsp_gate_, ga.ldc = nh, ga.T = B, ga.Mp = Mp, ga.tiles_from = 16;
        linear_f32("dsp_gate", ga);
      }
      {
        int ld = ldqkv, nn = nh, nk = nkv;
        set_args(k_sp_dsp_rope_, 0, sp_dsp_qkv_, ld, nn, nk, sp_dsp_rt_);
        size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)B}, lws[2] = {16, 1};
        run("dsp_rope", k_sp_dsp_rope_, 2, gws, lws);
      }
      {
        int ld = ldqkv, koff = QW, voff = QW + KG, nn = nh, nk = nkv, BB = B;
        int cap = L.cap, clo = ctx_lo, chi = ctx_hi, nsp = ns;
        set_args(k_sp_dsp_attn_, 0, sp_dsp_qkv_, ld, koff, voff, L.kc, L.vc, sp_dsp_gate_, sp_dsp_o_,
                 sp_dsp_attn_part_, sp_dsp_attn_cnt_, nn, nk, BB, cap, clo, chi, nsp);
        size_t gws[3] = {256, (size_t)nkv * ns, (size_t)n_pgrp}, lws[3] = {256, 1, 1};
        run("dsp_attn", k_sp_dsp_attn_, 3, gws, lws);
      }
      quant_rows(sp_dsp_o_, QW, Mp, B, 1);
      linear("dsp_o", L.o, Mp, sp_dsp_x_, E, 0, 1, true);
      rmsnorm_quant(sp_dsp_x_, 0, L.ffn_norm, E, Mp, B, 1);
      if (L.gu.N) {
        linear("dsp_gu_ffn", L.gu, Mp, big_, 2 * F, 0, 0, true);
      } else {
        linear("dsp_gate_ffn", L.gate, Mp, big_, 2 * F, 0, 0, true);
        linear("dsp_up_ffn", L.up, Mp, big_, 2 * F, F, 0, true);
      }
      {
        int gelu = 2, FF = F, MM = Mp, TT = B, fused = 0;
        set_args(k_swiglu_, 0, big_, FF, MM, TT, aq_, asc_, absum_, 1, fused, gelu);
        run_rows_quant("dsp_gelu", F, B, Mp);
      }
      linear("dsp_down", L.down, Mp, sp_dsp_x_, E, 0, 1, true);
    }
    // Final norm + shared target LM head (or reduced draft vocab head) for the nd draft rows only.
    const bool use_vmap = sp_dsp_head_.N > 0;
    const int Vd = use_vmap ? sp_dsp_head_.N : hp.n_vocab;
    cur_T_ = nd;
    rmsnorm_quant(sp_dsp_x_, 0, sp_dsp_onorm_, E, Mp, nd, 1);
    linear("dsp_head", use_vmap ? sp_dsp_head_ : lm_head_, Mp, logits_, Vd, 0, 0, true);
    cur_T_ = saved_T;

    const int R = sp_dsp_R_;
    if (!sp_dsp_cpu()) {
      if (!k_sp_dsp_topk_) k_sp_dsp_topk_ = kernel("ops", "", "spark_dsp_topk");
      if (!k_sp_dsp_sel_) k_sp_dsp_sel_ = kernel("ops", "", "spark_dsp_select");
      const int K = std::min(128, Vd);
      int ld = Vd, VV = Vd, KK = K, nnd = nd, RR = R, anc = anchor_tok, uv = use_vmap ? 1 : 0;
      set_args(k_sp_dsp_topk_, 0, logits_, ld, VV, KK, sp_dsp_cidx_, sp_dsp_cval_);
      size_t tgws[2] = {256, (size_t)nd}, tlws[2] = {256, 1};
      run("dsp_topk", k_sp_dsp_topk_, 2, tgws, tlws);
      cl_mem vm = use_vmap ? sp_dsp_vmap_ : sp_dsp_ids_;
      set_args(k_sp_dsp_sel_, 0, sp_dsp_cidx_, sp_dsp_cval_, nnd, KK, sp_dsp_w1g_, sp_dsp_w2g_, RR, anc,
               vm, uv, sp_dsp_ids_);
      size_t sgws = 128, slws = 128;
      run("dsp_select", k_sp_dsp_sel_, 1, &sgws, &slws);
      std::vector<int> drafts((size_t)nd);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, sp_dsp_ids_, CL_TRUE, 0, (size_t)nd * 4, drafts.data(),
                                   0, nullptr, nullptr));
      return drafts;
    }

    // CPU fallback (ARC_DSP_CPU=1): markov_w1[prev] . markov_w2[v] over top-128 within max - 12.0f
    if (sp_dsp_lg_.size() < (size_t)nd * Vd) sp_dsp_lg_.resize((size_t)nd * Vd);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)nd * Vd * 4, sp_dsp_lg_.data(), 0,
                                 nullptr, nullptr));
    const int V = hp.n_vocab;
    const size_t rb1 = sp_dsp_w1_->nbytes / V, rb2 = sp_dsp_w2_->nbytes / V;
    std::vector<float> w1(R), w2(R);
    std::vector<int> drafts;
    drafts.reserve(nd);
    int prev = anchor_tok;
    for (int i = 0; i < nd; ++i) {
      const float* row = &sp_dsp_lg_[(size_t)i * Vd];
      float mx = row[0];
      int best0 = 0;
      for (int v = 1; v < Vd; ++v)
        if (row[v] > mx) { mx = row[v]; best0 = v; }
      std::vector<int> cands;
      cands.reserve(256);
      const float thr = mx - 12.0f;
      for (int v = 0; v < Vd; ++v) if (row[v] >= thr) cands.push_back(v);
      if (cands.empty()) cands.push_back(best0);
      if (cands.size() > 128) {
        std::nth_element(cands.begin(), cands.begin() + 128, cands.end(),
                         [&](int a, int b) { return row[a] > row[b]; });
        cands.resize(128);
      }
      dequant_row(sp_dsp_w1_->type, sp_dsp_w1_->data + (size_t)prev * rb1, R, w1.data());
      int best_v = use_vmap ? sp_dsp_ids_map_[cands[0]] : cands[0];
      float best_s = -1e30f;
      for (int v : cands) {
        const int tv = use_vmap ? sp_dsp_ids_map_[v] : v;
        dequant_row(sp_dsp_w2_->type, sp_dsp_w2_->data + (size_t)tv * rb2, R, w2.data());
        float dot = 0.0f;
        for (int r = 0; r < R; ++r) dot += w1[r] * w2[r];
        const float sc = row[v] + dot;
        if (sc > best_s) { best_s = sc; best_v = tv; }
      }
      drafts.push_back(best_v);
      prev = best_v;
    }
    return drafts;
  }

  const std::vector<float>& sp_dsp_verify(int tok, const std::vector<int>& drafts) {
    deferred_ = false;
    const int T = 1 + (int)drafts.size();
    if (drafts.empty() || (int)drafts.size() > max_drafts() || T > sp_dsp_B_ + 1)
      throw std::runtime_error("Spark DSpark verify: " + std::to_string(drafts.size()) + " drafts");
    if (pos + T > ctx) throw std::runtime_error("context overflow");
    std::vector<int> toks{tok};
    toks.insert(toks.end(), drafts.begin(), drafts.end());
    last_drafts_ = drafts;
    ring_guard(T);
    embed(toks.data(), T, 16);
    spec_ = true;
    struct Off { bool& s; ~Off() { s = false; } } off{spec_};
    for (auto& L : layers_) run_layer(L, T, 16);
    spec_ = false;
    pos += T;
    head_rows(0, T, out_norm_, nullptr);
    if (!skip_logits_read())
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)hp.n_vocab * T * 4,
                                   spec_logits_host_.data(), 0, nullptr, nullptr));
    if (pos > written_hi_) written_hi_ = pos;
    collect_profile();
    return host_rows(spec_logits_host_);
  }

  void sp_dsp_verify_done(int accepted) {
    if (last_drafts_.empty()) return;
    const int nd = (int)last_drafts_.size();
    accepted = std::clamp(accepted, 0, nd);
    const int rows = accepted + 1;
    pos -= nd - accepted;
    sp_dsp_commit(0, rows, pos - rows);
    ++dsp_steps_;
    dsp_drafted_ += nd;
    dsp_accepted_ += accepted;
    last_drafts_.clear();
  }
