// CPU f32 reference forward for Spark-X2.5 / Spark-X2.6 (GGUF arch "spark2_5"), included by tools/ref_forward.cpp.

static void spark25_layers(const std::vector<int>& toks, std::vector<float>& x) {
  const int T = (int)toks.size(), nl = hp("block_count"), E = hp("embedding_length");
  const int nh = hp("attention.head_count"), nkv = hp("attention.head_count_kv");
  const int hd = hp("attention.key_length", 256);
  const int n_swa = hp("attention.sliding_window", 512);
  const int n_rot_full = hp("rope.dimension_count", 64), n_rot_swa = hp("rope.dimension_count_swa", hd);
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-6);
  const double base_full = F->get_float(A + ".rope.freq_base", 5000000.0);
  const double base_swa = F->get_float(A + ".rope.freq_base_swa", 10000.0);
  const auto* pat = F->get_ints(A + ".attention.sliding_window_pattern");
  const GgufTensor& te = F->get("token_embd.weight");
  const int V = (int)te.dims[1];
  x.assign((size_t)T * E, 0.0f);
  for (int t = 0; t < T; ++t)
    dequant_row(te.type, te.data + (size_t)toks[t] * (te.nbytes / V), E, &x[(size_t)t * E]);

  const float scale = 1.0f / std::sqrt((float)hd);
  const int hpg = nh / nkv;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const bool swa = pat ? ((*pat)[il] != 0) : ((il + 1) % 4 != 0);
    const int rot = swa ? n_rot_swa : n_rot_full;
    const double base = swa ? base_swa : base_full;
    const int win = swa ? n_swa : 0;

    auto an = vecf(p + "attn_norm.weight");
    std::vector<float> h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, an.data(), eps);

    std::vector<float> q((size_t)T * nh * hd), kk((size_t)T * nkv * hd), vv((size_t)T * nkv * hd);
    if (F->find(p + "attn_qkv.weight")) {
      std::vector<float> qkv;
      matmul(p + "attn_qkv.weight", h, T, qkv);
      const int ld = (nh + 2 * nkv) * hd;
      for (int t = 0; t < T; ++t) {
        memcpy(&q[(size_t)t * nh * hd], &qkv[(size_t)t * ld], (size_t)nh * hd * 4);
        memcpy(&kk[(size_t)t * nkv * hd], &qkv[(size_t)t * ld + nh * hd], (size_t)nkv * hd * 4);
        memcpy(&vv[(size_t)t * nkv * hd], &qkv[(size_t)t * ld + (nh + nkv) * hd], (size_t)nkv * hd * 4);
      }
    } else {
      matmul(p + "attn_q.weight", h, T, q);
      matmul(p + "attn_k.weight", h, T, kk);
      matmul(p + "attn_v.weight", h, T, vv);
    }

    auto rope = [&](float* v, int pos) {
      const int half = rot / 2;
      for (int i = 0; i < half; ++i) {
        const double th = pos * std::pow(base, -2.0 * i / rot);
        const double c = std::cos(th), sn = std::sin(th), a = v[i], b = v[i + half];
        v[i] = (float)(a * c - b * sn);
        v[i + half] = (float)(b * c + a * sn);
      }
    };
    for (int t = 0; t < T; ++t) {
      for (int hh = 0; hh < nh; ++hh) rope(&q[((size_t)t * nh + hh) * hd], t);
      for (int hh = 0; hh < nkv; ++hh) rope(&kk[((size_t)t * nkv + hh) * hd], t);
    }

    std::vector<float> g;
    matmul(p + "attn_gate.weight", h, T, g);
    std::vector<float> ao((size_t)T * nh * hd, 0.0f);
#pragma omp parallel for
    for (int t = 0; t < T; ++t) {
      const int k0 = win > 0 ? std::max(0, t - win + 1) : 0;
      std::vector<double> sc(t - k0 + 1);
      for (int hh = 0; hh < nh; ++hh) {
        const int kvh = hh / hpg;
        const float* qt = &q[((size_t)t * nh + hh) * hd];
        double mx = -1e30;
        for (int s = k0; s <= t; ++s) {
          const float* ks = &kk[((size_t)s * nkv + kvh) * hd];
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += (double)qt[d] * ks[d];
          sc[s - k0] = dot * scale;
          if (sc[s - k0] > mx) mx = sc[s - k0];
        }
        double sum = 0.0;
        for (double& v : sc) { v = std::exp(v - mx); sum += v; }
        const float gate = 1.0f / (1.0f + std::exp(-g[(size_t)t * nh + hh]));
        float* dst = &ao[((size_t)t * nh + hh) * hd];
        for (int s = k0; s <= t; ++s) {
          const float w = (float)(sc[s - k0] / sum) * gate;
          const float* vs = &vv[((size_t)s * nkv + kvh) * hd];
          for (int d = 0; d < hd; ++d) dst[d] += w * vs[d];
        }
      }
    }
    std::vector<float> o;
    matmul(p + "attn_output.weight", ao, T, o);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

    auto fn = vecf(p + "ffn_norm.weight");
    h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, fn.data(), eps);
    std::vector<float> fg, fu;
    matmul(p + "ffn_gate.weight", h, T, fg);
    matmul(p + "ffn_up.weight", h, T, fu);
    for (size_t i = 0; i < fg.size(); ++i) {
      const float gv = fg[i];
      const float ge = 0.5f * gv * (1.0f + std::erff(gv * 0.70710678118654752f));
      fg[i] = ge * fu[i];
    }
    std::vector<float> fd;
    matmul(p + "ffn_down.weight", fg, T, fd);
    for (size_t i = 0; i < x.size(); ++i) x[i] += fd[i];
    zlog::eprintf("\rlayer %d/%d", il + 1, nl);
  }
}
