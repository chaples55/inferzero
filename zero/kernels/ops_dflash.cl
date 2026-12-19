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
// Apply NEOX RoPE (HD = 256, full 256 dims) to injected K [T, nkv * 256] and store f16 K/V to ring cache.
// grid (16 * nkv, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_kv_store(__global const float* kin, __global const float* vin, int nkv, int p0, float base,
                                 __global half* kc, __global half* vc, int cap) {
  const int m = get_global_id(1), kvh = get_global_id(0) / 16, lane = get_sub_group_local_id();
  const int pos = p0 + m, slot = pos % cap;
  __global const float* ks = kin + ((size_t)m * nkv + kvh) * 256 + 16 * lane;
  __global const float* vs = vin + ((size_t)m * nkv + kvh) * 256 + 16 * lane;
  float kv[16];
  for (int i = 0; i < 16; ++i) kv[i] = ks[i];
  for (int i = 0; i < 16; ++i) {
    const float pv = intel_sub_group_shuffle_xor(kv[i], 8);
    const int e = 16 * lane + i, fi = e & 127;
    const float th = (float)pos * pow(base, -2.0f * (float)fi / 256.0f);
    const float c = cos(th), sn = sin(th);
    kv[i] = e < 128 ? kv[i] * c - pv * sn : kv[i] * c + pv * sn;
  }
  __global half* kd = kc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
  __global half* vd = vc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
  for (int i = 0; i < 16; ++i) {
    vstore_half(kv[i], 0, kd + i);
    vstore_half(vs[i], 0, vd + i);
  }
}
// Apply NEOX RoPE (HD = 256) in-place to draft block Q [B, nh * 256] and K_blk [B, nkv * 256].
// grid (16 * (nh + nkv), B), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_rope(__global float* q, __global float* kb, int nh, int nkv, int p0, float base) {
  const int m = get_global_id(1), hs = get_global_id(0) / 16, lane = get_sub_group_local_id();
  const int pos = p0 + m;
  __global float* p = hs < nh ? q + ((size_t)m * nh + hs) * 256 + 16 * lane
                              : kb + ((size_t)m * nkv + (hs - nh)) * 256 + 16 * lane;
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = p[i];
  for (int i = 0; i < 16; ++i) {
    const float pv = intel_sub_group_shuffle_xor(v[i], 8);
    const int e = 16 * lane + i, fi = e & 127;
    const float th = (float)pos * pow(base, -2.0f * (float)fi / 256.0f);
    const float c = cos(th), sn = sin(th);
    p[i] = e < 128 ? v[i] * c - pv * sn : v[i] * c + pv * sn;
  }
}
// Non-causal SWA attention for draft block (B <= 8, HD = 256) over context f16 ring [ctx_lo..ctx_hi) plus all B
// block keys/values, fused with head-wise sigmoid output gate. grid (16, nh, B), local (16, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void spark_dsp_attn(__global const float* q, __global const half* kc, __global const half* vc,
                             __global const float* kb, __global const float* vb, __global const float* gate,
                             __global float* out, int nh, int nkv, int B, int cap, int ctx_lo, int ctx_hi) {
  const int lane = get_sub_group_local_id(), h = get_global_id(1), b = get_global_id(2);
  const int kvh = h / (nh / nkv);
  const float scale = 0.0625f;  // 1 / sqrt(256)
  __global const float* qp = q + ((size_t)b * nh + h) * 256 + 16 * lane;
  float qv[16], acc[16];
  for (int i = 0; i < 16; ++i) { qv[i] = qp[i] * scale; acc[i] = 0.0f; }
  float mx = -1e30f, sum = 0.0f;
  for (int c = ctx_lo; c < ctx_hi; ++c) {
    const int slot = c % cap;
    __global const half* kp = kc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
    __global const half* vp = vc + ((size_t)kvh * cap + slot) * 256 + 16 * lane;
    float dot = 0.0f;
    for (int i = 0; i < 16; ++i) dot += qv[i] * vload_half(i, kp);
    dot = sub_group_reduce_add(dot);
    const float nm = fmax(mx, dot);
    const float alpha = exp(mx - nm), p = exp(dot - nm);
    sum = sum * alpha + p;
    for (int i = 0; i < 16; ++i) acc[i] = acc[i] * alpha + p * vload_half(i, vp);
    mx = nm;
  }
  for (int j = 0; j < B; ++j) {
    __global const float* kp = kb + ((size_t)j * nkv + kvh) * 256 + 16 * lane;
    __global const float* vp = vb + ((size_t)j * nkv + kvh) * 256 + 16 * lane;
    float dot = 0.0f;
    for (int i = 0; i < 16; ++i) dot += qv[i] * kp[i];
    dot = sub_group_reduce_add(dot);
    const float nm = fmax(mx, dot);
    const float alpha = exp(mx - nm), p = exp(dot - nm);
    sum = sum * alpha + p;
    for (int i = 0; i < 16; ++i) acc[i] = acc[i] * alpha + p * vp[i];
    mx = nm;
  }
  const float g = 1.0f / (1.0f + exp(-gate[(size_t)b * nh + h]));
  const float inv = (sum > 0.0f ? g / sum : 0.0f);
  __global float* dst = out + ((size_t)b * nh + h) * 256 + 16 * lane;
  for (int i = 0; i < 16; ++i) dst[i] = acc[i] * inv;
}
