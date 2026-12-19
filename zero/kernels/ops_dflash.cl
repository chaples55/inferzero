// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. The DFlash2 block drafter (and dfl_add, which the multi-GPU path uses too).

// ---- DFlash2 block drafter (z-lab/dflash model.py; zero/dflash.h). Rows of a block of DB positions.
// Grouped dynamic causal conv over the block rows: out[t][c] = sum_k (base[k][c] + dyn[t][half][k][g(c)]) x[t-k][c]
// (x rows before 0 are zero), dyn rows [2][K][E/G] of ldd floats. grid (E, rows).
__kernel void dfl_conv(__global const float* x, __global const float* dyn, int ldd, int half_, __global const float* base,
                       int E, int G, int K, __global float* out) {
  const int c = get_global_id(0), t = get_global_id(1), N = E / G, g = c / G;
  float acc = 0.0f;
  for (int k = 0; k < K && k <= t; ++k)
    acc += (base[k * E + c] + dyn[(size_t)t * ldd + (half_ * K + k) * N + g]) * x[(size_t)(t - k) * E + c];
  out[(size_t)t * E + c] = acc;
}
// RMS norm (w) + RoPE over all QD dims of each head, in place: rows [rows][ld], heads at h * QD. grid (16 * nh, rows).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dfl_norm_rope(__global float* x, int ld, __global const float* w, float eps, int pos0, float theta_scale) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  __global float* r = x + (size_t)m * ld + hh * QD;
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = r[lane + 16 * j];
  // (1-D positions: no sections, every pair at t)
  qsa_norm_rope(v, w, eps, (int3)(pos0 + m, pos0 + m, pos0 + m), theta_scale, QD, (int4)(0, 0, 0, 0));
#pragma unroll
  for (int j = 0; j < QJ; ++j) r[lane + 16 * j] = v[j];
}
// k, v rows [rows][KVW] (k normed and rotated) into the context rings [R][KVW] at positions pos0 + row. grid (KVW, rows).
__kernel void dfl_kv_store(__global const float* k, __global const float* v, int KVW, int pos0, int R,
                           __global float* rk, __global float* rv) {
  const int i = get_global_id(0), m = get_global_id(1);
  const size_t dst = (size_t)((pos0 + m) % R) * KVW + i;
  rk[dst] = k[(size_t)m * KVW + i];
  rv[dst] = v[(size_t)m * KVW + i];
}
// Block attention: query row i (position start + i) of head h over the context keys at positions > start + i - win
// (ring of R positions) and every block key, or with causal the block's keys 0 .. i (the drafter's is_causal).
// q [rows][NH * QD], kb / vb [rows][NKV * QD] (k normed + rotated), out [rows][NH * QD]. grid (QD, rows * NH), local
// (QD, 1).
__kernel void dfl_attn(__global const float* q, __global const float* kb, __global const float* vb,
                       __global const float* rk, __global const float* rv, int R, int start, int rows, int win, int NH,
                       int NKV, __global float* out, int causal) {
  const int d = get_local_id(0), i = get_group_id(1) / NH, h = get_group_id(1) % NH, g = h / (NH / NKV);
  const int KVW = NKV * QD, lo = max(0, start + i - win + 1), nc = start - lo;
  const int nk = nc + (causal ? i + 1 : rows);
  __local float qv[QD];
  __local float sc[4096 + 64];
  __local float red[QD];
  qv[d] = q[((size_t)i * NH + h) * QD + d] * rsqrt((float)QD);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int k = d; k < nk; k += QD) {
    __global const float* kr = k < nc ? rk + (size_t)((lo + k) % R) * KVW + g * QD : kb + (size_t)(k - nc) * KVW + g * QD;
    float s = 0.0f;
    for (int e = 0; e < QD; ++e) s += qv[e] * kr[e];
    sc[k] = s;
    mx = fmax(mx, s);
  }
  mx = work_group_reduce_max(mx);
  float z = 0.0f;
  for (int k = d; k < nk; k += QD) {
    const float p = exp(sc[k] - mx);
    sc[k] = p;
    z += p;
  }
  z = work_group_reduce_add(z);
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f;
  for (int k = 0; k < nk; ++k) {
    __global const float* vr = k < nc ? rv + (size_t)((lo + k) % R) * KVW + g * QD : vb + (size_t)(k - nc) * KVW + g * QD;
    acc += sc[k] * vr[d];
  }
  out[((size_t)i * NH + h) * QD + d] = acc / z;
}
// x += y over rows [rows][E]. grid (E, rows).
__kernel void dfl_add(__global float* x, __global const float* y, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  x[j] += y[j];
}

// ---- Spark2.5 / Spark-X2.6 DSpark block drafter (zero/engine_dspark_spark.h).
// Copy target layer output x[r0 + m, E] into tap[m, k * E .. (k + 1) * E] with per-tap RMSNorm (fc_norm[k]).
// grid (256, n), local (256, 1).
__kernel void spark_tap_norm(__global const float* x, __global const float* w, __global float* tap, int E, int NT,
                             int k, int r0, float eps) {
  const int m = get_group_id(1), l = get_local_id(0);
  __global const float* xr = x + (size_t)(r0 + m) * E;
  float ss = 0.0f;
  for (int i = l; i < E; i += 256) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / E + eps);
  __global const float* wk = w + (size_t)k * E;
  __global float* dst = tap + ((size_t)m * NT + k) * E;
  for (int i = l; i < E; i += 256) dst[i] = xr[i] * r * wk[i];
}
// Apply NEOX RoPE (HD = 256, full 256 dims) via precomputed rope_table to injected K in kv_in
// [T, ld_kv] (K at 0, V at v_off) and store f16 K/V to ring cache. grid (16 * nkv, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_kv_store(__global const float* kv_in, int ld_kv, int v_off, int nkv, int p0,
                                 __global const float2* rt, __global half* kc, __global half* vc, int cap) {
  const int m = get_global_id(1), kvh = get_global_id(0) / 16, lane = get_sub_group_local_id();
  const int pos = p0 + m, slot = pos % cap;
  __global const float* ks = kv_in + (size_t)m * ld_kv + kvh * 256 + 16 * lane;
  __global const float* vs = kv_in + (size_t)m * ld_kv + v_off + kvh * 256 + 16 * lane;
  __global const float2* rt_row = rt + (size_t)m * 128 + 16 * (lane & 7);
  float kv[16];
  for (int i = 0; i < 16; ++i) kv[i] = ks[i];
  for (int i = 0; i < 16; ++i) {
    const float pv = intel_sub_group_shuffle_xor(kv[i], 8);
    const int e = 16 * lane + i;
    const float2 cs = rt_row[i];
    kv[i] = e < 128 ? kv[i] * cs.x - pv * cs.y : kv[i] * cs.x + pv * cs.y;
  }
  __global half* kd = kc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
  __global half* vd = vc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
  for (int i = 0; i < 16; ++i) {
    vstore_half(kv[i], 0, kd + i);
    vstore_half(vs[i], 0, vd + i);
  }
}
// Apply NEOX RoPE (HD = 256) in-place via precomputed rope_table to draft block Q and K in qkv
// [B, ld_qkv] (Q at 0, K at nh * 256). grid (16 * (nh + nkv), B), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_rope(__global float* qkv, int ld_qkv, int nh, int nkv, __global const float2* rt) {
  const int m = get_global_id(1), hs = get_global_id(0) / 16, lane = get_sub_group_local_id();
  if (hs >= nh + nkv) return;
  __global float* p = qkv + (size_t)m * ld_qkv + hs * 256 + 16 * lane;
  __global const float2* rt_row = rt + (size_t)m * 128 + 16 * (lane & 7);
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = p[i];
  for (int i = 0; i < 16; ++i) {
    const float pv = intel_sub_group_shuffle_xor(v[i], 8);
    const int e = 16 * lane + i;
    const float2 cs = rt_row[i];
    p[i] = e < 128 ? v[i] * cs.x - pv * cs.y : v[i] * cs.x + pv * cs.y;
  }
}
// Coalesced tiled split-K non-causal SWA attention for Spark DSpark (B <= 8, HD = 256).
// 16 sub-groups/work-group share f16->f32 K/V tiles (8 keys) in SLM across GQA heads and block rows,
// with lane-interleaved dim mapping (16*i + lane: 0 bank conflicts) and in-kernel last-split combine
// fused with the head-wise sigmoid output gate. grid (256, nkv * ns, ceil(hpg * B / 16)), local (256, 1, 1).
#define SP_DSP_TK 8
#define SP_DSP_NSMAX 8
#define SP_DSP_PSTR 260
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_attn(__global const float* qkv, int ld_qkv, int k_off, int v_off,
                             __global const half* kc, __global const half* vc,
                             __global const float* gate, __global float* out,
                             __global float* part, __global volatile int* fcnt,
                             int nh, int nkv, int B, int cap, int ctx_lo, int ctx_hi, int ns) {
  __local float sk[SP_DSP_TK * 256];
  __local float sv[SP_DSP_TK * 256];
  const int lid = get_local_id(0), sgi = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hpg = nh / nkv, kvh = get_group_id(1) / ns, sp = get_group_id(1) % ns;
  const int pair_id = get_group_id(2) * 16 + sgi;
  const bool pair_ok = pair_id < hpg * B;
  const int b = pair_ok ? pair_id / hpg : 0;
  const int h = kvh * hpg + (pair_ok ? pair_id % hpg : 0);
  const float scale = 0.0625f;  // 1 / sqrt(256)
  float qv[16], acc[16];
  if (pair_ok) {
    __global const float* qp = qkv + (size_t)b * ld_qkv + h * 256;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qv[i] = qp[(i << 4) + lane] * scale;
      acc[i] = 0.0f;
    }
  }
  float mx = -INFINITY, sum = 0.0f;
  const int ctx_len = max(0, ctx_hi - ctx_lo);
  const int per = ctx_len > 0 ? (ctx_len + ns - 1) / ns : 0;
  const int c0 = ctx_lo + sp * per;
  const int c1 = min(ctx_hi, c0 + per);
  const int ld_t = lid >> 5, ld_d8 = (lid & 31) << 3;
  for (int cb = c0; cb < c1; cb += SP_DSP_TK) {
    const int tk = min(SP_DSP_TK, c1 - cb);
    if (ld_t < tk) {
      const int slot = (cb + ld_t) % cap;
      const size_t src = ((size_t)kvh * cap + slot) * 256 + ld_d8;
      vstore8(vload_half8(0, kc + src), 0, sk + (ld_t << 8) + ld_d8);
      vstore8(vload_half8(0, vc + src), 0, sv + (ld_t << 8) + ld_d8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pair_ok) {
      for (int t = 0; t < tk; ++t) {
        const int row = (t << 8) + lane;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) dot = fma(qv[i], sk[row + (i << 4)], dot);
        dot = sub_group_reduce_add(dot);
        const float nm = fmax(mx, dot);
        const float alpha = exp(mx - nm), p = exp(dot - nm);
        sum = sum * alpha + p;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fma(p, sv[row + (i << 4)], acc[i] * alpha);
        mx = nm;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (sp == 0) {
    if (ld_t < B) {
      const size_t brow = (size_t)ld_t * ld_qkv + kvh * 256 + ld_d8;
      vstore8(vload8(0, qkv + k_off + brow), 0, sk + (ld_t << 8) + ld_d8);
      vstore8(vload8(0, qkv + v_off + brow), 0, sv + (ld_t << 8) + ld_d8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pair_ok) {
      for (int t = 0; t < B; ++t) {
        const int row = (t << 8) + lane;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) dot = fma(qv[i], sk[row + (i << 4)], dot);
        dot = sub_group_reduce_add(dot);
        const float nm = fmax(mx, dot);
        const float alpha = exp(mx - nm), p = exp(dot - nm);
        sum = sum * alpha + p;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fma(p, sv[row + (i << 4)], acc[i] * alpha);
        mx = nm;
      }
    }
  }
  if (!pair_ok) return;
  if (ns == 1) {
    const float g = 1.0f / (1.0f + exp(-gate[(size_t)b * nh + h]));
    const float inv = (sum > 0.0f ? g / sum : 0.0f);
    __global float* dst = out + ((size_t)b * nh + h) * 256;
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[(i << 4) + lane] = acc[i] * inv;
    return;
  }
  __global float* pp = part + (((size_t)b * nh + h) * SP_DSP_NSMAX + sp) * SP_DSP_PSTR;
#pragma unroll
  for (int i = 0; i < 16; ++i) pp[(i << 4) + lane] = acc[i];
  if (lane == 0) { pp[256] = sum; pp[257] = mx; }
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  __global volatile int* cnt = fcnt + (size_t)b * nh + h;
  int last = 0;
  if (lane == 0) last = atomic_inc(cnt) == ns - 1;
  if (!sub_group_broadcast(last, 0)) return;
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
  __global volatile const float* pv = (__global volatile const float*)part;
  const size_t pbase = ((size_t)b * nh + h) * SP_DSP_NSMAX * SP_DSP_PSTR;
  float gmx = -INFINITY;
  for (int s = 0; s < ns; ++s) {
    const float ls = pv[pbase + (size_t)s * SP_DSP_PSTR + 256];
    if (ls > 0.0f) gmx = fmax(gmx, pv[pbase + (size_t)s * SP_DSP_PSTR + 257]);
  }
  float num[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) num[i] = 0.0f;
  float den = 0.0f;
  for (int s = 0; s < ns; ++s) {
    const size_t at = pbase + (size_t)s * SP_DSP_PSTR;
    const float ls = pv[at + 256];
    if (ls <= 0.0f) continue;
    const float w = exp(pv[at + 257] - gmx);
#pragma unroll
    for (int i = 0; i < 16; ++i) num[i] = fma(pv[at + (i << 4) + lane], w, num[i]);
    den = fma(ls, w, den);
  }
  const float g = 1.0f / (1.0f + exp(-gate[(size_t)b * nh + h]));
  const float inv = (den > 0.0f ? g / den : 0.0f);
  __global float* dst = out + ((size_t)b * nh + h) * 256;
#pragma unroll
  for (int i = 0; i < 16; ++i) dst[(i << 4) + lane] = num[i] * inv;
  if (lane == 0) *cnt = 0;
}
#undef SP_DSP_TK
#undef SP_DSP_NSMAX
#undef SP_DSP_PSTR
// Top-K (K <= 128) logits per row for Spark DSpark draft selection (no softcap).
// grid (256, nd), local (256, 1).
#define SP_DSP_TL 8
#define SP_DSP_TN (256 * SP_DSP_TL)
__kernel void spark_dsp_topk(__global const float* lg, int ld, int V, int K,
                             __global int* idx, __global float* val) {
  __local float sv[SP_DSP_TN];
  __local int si[SP_DSP_TN];
  const int row = get_group_id(1), l = get_local_id(0);
  __global const float* x = lg + (size_t)row * ld;
  float tv[SP_DSP_TL];
  int ti[SP_DSP_TL];
  for (int k = 0; k < SP_DSP_TL; ++k) { tv[k] = -INFINITY; ti[k] = -1; }
  for (int c = l; c < V; c += 256) {
    const float v = x[c];
    if (!(v > tv[SP_DSP_TL - 1])) continue;
    int k = SP_DSP_TL - 1;
    while (k > 0 && tv[k - 1] < v) { tv[k] = tv[k - 1]; ti[k] = ti[k - 1]; --k; }
    tv[k] = v;
    ti[k] = c;
  }
  for (int k = 0; k < SP_DSP_TL; ++k) { sv[l * SP_DSP_TL + k] = tv[k]; si[l * SP_DSP_TL + k] = ti[k]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int size = 2; size <= SP_DSP_TN; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int t = l; t < SP_DSP_TN / 2; t += 256) {
        const int i = 2 * stride * (t / stride) + t % stride, j = i + stride;
        const bool up = (i & size) == 0;
        const float a = sv[i], b = sv[j];
        if (up ? a < b : a > b) {
          sv[i] = b; sv[j] = a;
          const int q = si[i];
          si[i] = si[j]; si[j] = q;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  for (int k = l; k < K; k += 256) {
    idx[(size_t)row * K + k] = si[k];
    val[(size_t)row * K + k] = sv[k];
  }
}
#undef SP_DSP_TL
#undef SP_DSP_TN
// Sequential Markov head selection over nd draft rows in one work-group of 128 threads (K <= 128).
// Adds dot(markov_w2[cand], markov_w1[prev]) for candidates >= row_max - 12.0f, maps via vmap if set.
// grid (128), local (128).
__kernel void spark_dsp_select(__global const int* idx, __global const float* val, int nd, int K,
                               __global const half* w1, __global const half* w2, int R, int anchor,
                               __global const int* vmap, int use_vmap, __global int* ids) {
  __local float sw1[256];
  __local float bv[128];
  __local int bc[128];
  __local int lprev;
  const int k = get_local_id(0);
  if (k == 0) lprev = anchor;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = 0; i < nd; ++i) {
    const int prev = lprev;
    const float thr = val[(size_t)i * K] - 12.0f;
    const int c = (k < K) ? idx[(size_t)i * K + k] : -1;
    float base_v = -INFINITY;
    bool active = false;
    if (c >= 0) {
      base_v = val[(size_t)i * K + k];
      active = (base_v >= thr);
    }
    const int w2_row = c >= 0 ? c : 0;
    float dot = 0.0f;
    for (int r0 = 0; r0 < R; r0 += 256) {
      const int rn = min(256, R - r0);
      for (int r = k; r < rn; r += 128) sw1[r] = vload_half((size_t)prev * R + r0 + r, w1);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (active) {
        for (int r = 0; r < rn; ++r) dot = fma(vload_half((size_t)w2_row * R + r0 + r, w2), sw1[r], dot);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    bv[k] = active ? (base_v + dot) : -INFINITY;
    bc[k] = c;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
      if (k < s && bv[k + s] > bv[k]) { bv[k] = bv[k + s]; bc[k] = bc[k + s]; }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (k == 0) {
      const int best_row = bc[0] < 0 ? max(0, idx[(size_t)i * K]) : bc[0];
      const int best_tok = use_vmap ? vmap[best_row] : best_row;
      ids[i] = best_tok;
      lprev = best_tok;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
