// Nanbeige4.3 (GGUF architecture "nanbeige") for tools/ref_forward.cpp: f32 CPU reference forward pass
// (dequantized weights, f32 activations, double dot-products), mirroring modeling_nanbeige.py and llama.cpp
// src/models/nanbeige.cpp: physical layers 0 .. block_count - 1 looped num_loops times, distinct causal attention
// per logical layer, no QK-norm, NORM (adjacent-pair) RoPE, SwiGLU FFN, and inter-loop output_norm RMSNorm
// after each loop boundary when !skip_loop_final_norm. Included by tools/ref_forward.cpp after its helpers.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

inline void nanbeige_layers(const std::vector<int>& toks, std::vector<float>& x) {
  const int T = (int)toks.size();
  const int nl_phys = hp("block_count");
  const int num_loops = hp("num_loops", 1);
  const bool skip_loop_norm = F->get_int(A + ".skip_loop_final_norm", 0) != 0;
  const int E = hp("embedding_length");
  const int nh = hp("attention.head_count");
  const int nkv = hp("attention.head_count_kv");
  const int hd = hp("attention.key_length");
  const int nrot = hp("rope.dimension_count", hd);
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-5);
  const double base = F->get_float(A + ".rope.freq_base", 1.2e8);
  const int hpg = nh / nkv;
  const std::vector<float> out_norm = vecf("output_norm.weight");

  FILE* df = getenv("REF_DUMP") ? fopen(getenv("REF_DUMP"), "wb") : nullptr;
  auto dump_last = [&]() {
    if (df) fwrite(&x[(size_t)(T - 1) * E], 4, E, df);
  };

  // Precompute inv_freq in f64 (matching llama.cpp / modeling_nanbeige.py)
  std::vector<double> inv_freq(nrot / 2);
  for (int i = 0; i < nrot / 2; ++i) inv_freq[i] = std::pow(base, -2.0 * (double)i / (double)nrot);

  const int total_layers = nl_phys * num_loops;
  std::vector<float> h, q, k, v, ao, o, g, u, d;

  for (int loop = 0; loop < num_loops; ++loop) {
    for (int il_p = 0; il_p < nl_phys; ++il_p) {
      const int il = loop * nl_phys + il_p;
      const std::string p = "blk." + std::to_string(il_p) + ".";

      // Attention pre-norm
      const std::vector<float> an = vecf(p + "attn_norm.weight");
      h = x;
      for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, an.data(), eps);

      // Q, K, V projections (no QK-norm)
      matmul(p + "attn_q.weight", h, T, q);
      matmul(p + "attn_k.weight", h, T, k);
      matmul(p + "attn_v.weight", h, T, v);

      // NORM RoPE (adjacent pairs (2i, 2i+1))
      for (int t = 0; t < T; ++t) {
        for (int hh = 0; hh < nh; ++hh) {
          float* qh = &q[((size_t)t * nh + hh) * hd];
          for (int i = 0; i < nrot / 2; ++i) {
            const double th = (double)t * inv_freq[i];
            const double c = std::cos(th), s = std::sin(th);
            const double x0 = qh[2 * i], x1 = qh[2 * i + 1];
            qh[2 * i] = (float)(x0 * c - x1 * s);
            qh[2 * i + 1] = (float)(x0 * s + x1 * c);
          }
        }
        for (int kh = 0; kh < nkv; ++kh) {
          float* khead = &k[((size_t)t * nkv + kh) * hd];
          for (int i = 0; i < nrot / 2; ++i) {
            const double th = (double)t * inv_freq[i];
            const double c = std::cos(th), s = std::sin(th);
            const double x0 = khead[2 * i], x1 = khead[2 * i + 1];
            khead[2 * i] = (float)(x0 * c - x1 * s);
            khead[2 * i + 1] = (float)(x0 * s + x1 * c);
          }
        }
      }

      // Causal GQA attention
      ao.assign((size_t)T * nh * hd, 0.0f);
      const double scale = 1.0 / std::sqrt((double)hd);
#pragma omp parallel for schedule(dynamic)
      for (int t = 0; t < T; ++t) {
        std::vector<double> sc(t + 1);
        for (int hh = 0; hh < nh; ++hh) {
          const int kh = hh / hpg;
          const float* qh = &q[((size_t)t * nh + hh) * hd];
          double mx = -1e30;
          for (int s = 0; s <= t; ++s) {
            const float* khead = &k[((size_t)s * nkv + kh) * hd];
            double dot = 0.0;
            for (int i = 0; i < hd; ++i) dot += (double)qh[i] * khead[i];
            sc[s] = dot * scale;
            if (sc[s] > mx) mx = sc[s];
          }
          double sum = 0.0;
          for (int s = 0; s <= t; ++s) {
            sc[s] = std::exp(sc[s] - mx);
            sum += sc[s];
          }
          const double inv = 1.0 / sum;
          std::vector<double> acc(hd, 0.0);
          for (int s = 0; s <= t; ++s) {
            const double w = sc[s] * inv;
            const float* vh = &v[((size_t)s * nkv + kh) * hd];
            for (int i = 0; i < hd; ++i) acc[i] += w * vh[i];
          }
          float* dst = &ao[((size_t)t * nh + hh) * hd];
          for (int i = 0; i < hd; ++i) dst[i] = (float)acc[i];
        }
      }

      matmul(p + "attn_output.weight", ao, T, o);
      for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
      dump_last();

      // FFN (SwiGLU)
      const std::vector<float> fn = vecf(p + "ffn_norm.weight");
      h = x;
      for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, fn.data(), eps);
      matmul(p + "ffn_gate.weight", h, T, g);
      matmul(p + "ffn_up.weight", h, T, u);
      for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
      matmul(p + "ffn_down.weight", g, T, d);
      for (size_t i = 0; i < x.size(); ++i) x[i] += d[i];
      dump_last();

      zlog::eprintf("\rlayer %d/%d", il + 1, total_layers);
    }

    // Inter-loop final norm (before entering the next loop; final loop's norm is applied by ref_forward.cpp)
    if (!skip_loop_norm && loop + 1 < num_loops) {
      for (int t = 0; t < T; ++t) rmsnorm(&x[(size_t)t * E], E, out_norm.data(), eps);
    }
  }

  if (df) {
    fclose(df);
    if (const char* cmp = getenv("REF_CMP")) ref_cmp_dumps(getenv("REF_DUMP"), cmp, (size_t)E, 2);
  }
}
