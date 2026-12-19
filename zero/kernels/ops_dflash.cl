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
// k, v rows [rows][KVW] (k normed and rotated) into FP16 context rings [R][KVW] at pos0 + row. grid (KVW, rows).
__kernel void dfl_kv_store(__global const float* k, __global const float* v, int KVW, int pos0, int R,
                           __global half* rk, __global half* rv) {
  const int i = get_global_id(0), m = get_global_id(1);
  const size_t dst = (size_t)((pos0 + m) % R) * KVW + i;
  const size_t src = (size_t)m * KVW + i;
  vstore_half(k[src], dst, rk);
  vstore_half(v[src], dst, rv);
}
// Coalesced, tiled, GQA + multi-row shared online-softmax block attention over FP16 KV rings [R][NKV * QD]
// (QD = 128, QJ = 8). Each work-group of 256 threads (16 sub-groups of 16 lanes) loads TK = 16 K/V rows into SLM
// with aligned 128-bit vector loads (ushort8 / float8 -> half8) and shares them across up to 16 (row, q_head) pairs
// of the same KV head g. Supports optional split-K (ns > 1 writes unnormalized (o[QD], mx, l) to `part`; ns == 1
// writes normalized output directly to `out`).
// grid: (256 * ceil(rows * (NH / NKV) / 16), NKV, ns), local: (256, 1, 1).
#define DFL_TK 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dfl_attn(__global const float* q, int ldq, __global const float* kb, __global const float* vb, int ldkv,
                       __global const half* rk, __global const half* rv, int R, int start, int rows, int win, int NH,
                       int NKV, __global float* out, int causal, __global float* part, int ns, int split_k) {
  __local half lk[DFL_TK][QD];
  __local half lv[DFL_TK][QD];
  const int lid = get_local_id(0);
  const int sg = lid >> 4;
  const int lane = lid & 15;
  const int q_blk = get_group_id(0);
  const int g = get_group_id(1);
  const int sp = get_group_id(2);
  const int dfl_hpg = NH / NKV;
  const int KVW = NKV * QD;
  const int n_qh = rows * dfl_hpg;
  const int qh_local = (q_blk << 4) + sg;
  const bool active = qh_local < n_qh;
  const int i = active ? (qh_local / dfl_hpg) : 0;
  const int hh = active ? (qh_local % dfl_hpg) : 0;
  const int h = g * dfl_hpg + hh;
  const int q_out_idx = i * NH + h;
  const int lo_min = max(0, start - win + 1);
  const int nc_max = start - lo_min;
  const int nk_max = nc_max + rows;
  const int lo_i = max(0, start + i - win + 1);
  const int blim_i = causal ? i + 1 : rows;
  const int t0 = sp * split_k;
  const int t1 = min(nk_max, t0 + split_k);
  const float scale = rsqrt((float)QD);
  float qv[QJ];
  float o[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) {
    qv[j] = active ? q[(size_t)i * ldq + (size_t)h * QD + lane + 16 * j] * scale : 0.0f;
    o[j] = 0.0f;
  }
  float mx = -INFINITY, l = 0.0f;
  const int r_l = lid >> 4;
  const int c_l = (lid & 15) * 8;
  for (int t_base = t0; t_base < t1; t_base += DFL_TK) {
    const int t_end = min(t1, t_base + DFL_TK);
    const int t_ld = t_base + r_l;
    if (t_ld < t_end) {
      if (t_ld < nc_max) {
        const size_t idx = (size_t)((lo_min + t_ld) % R) * KVW + (size_t)g * QD + c_l;
        vstore8(vload8(0, (__global const ushort*)(rk + idx)), 0, (__local ushort*)(&lk[r_l][c_l]));
        vstore8(vload8(0, (__global const ushort*)(rv + idx)), 0, (__local ushort*)(&lv[r_l][c_l]));
      } else {
        const size_t idx = (size_t)(t_ld - nc_max) * ldkv + (size_t)g * QD + c_l;
        vstore8(as_ushort8(convert_half8_rte(vload8(0, kb + idx))), 0, (__local ushort*)(&lk[r_l][c_l]));
        vstore8(as_ushort8(convert_half8_rte(vload8(0, vb + idx))), 0, (__local ushort*)(&lv[r_l][c_l]));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
      const int tile_n = t_end - t_base;
      for (int k = 0; k < tile_n; ++k) {
        const int tk = t_base + k;
        const bool vis = (tk < nc_max) ? ((lo_min + tk) >= lo_i) : ((tk - nc_max) < blim_i);
        if (!vis) continue;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < QJ; ++j) s += qv[j] * convert_float(lk[k][lane + 16 * j]);
        s = sub_group_reduce_add(s);
        if (s > mx) {
          const float alpha = exp(mx - s);
          l *= alpha;
#pragma unroll
          for (int j = 0; j < QJ; ++j) o[j] *= alpha;
          mx = s;
        }
        const float p = exp(s - mx);
        l += p;
#pragma unroll
        for (int j = 0; j < QJ; ++j) o[j] += p * convert_float(lv[k][lane + 16 * j]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (!active) return;
  if (ns == 1) {
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    __global float* dst = out + (size_t)q_out_idx * QD;
#pragma unroll
    for (int j = 0; j < QJ; ++j) dst[lane + 16 * j] = o[j] * inv;
  } else {
    __global float* dst = part + ((size_t)q_out_idx * ns + sp) * (QD + 2);
#pragma unroll
    for (int j = 0; j < QJ; ++j) dst[lane + 16 * j] = o[j];
    if (lane == 0) {
      dst[QD] = mx;
      dst[QD + 1] = l;
    }
  }
}
// Combine split-K partial online-softmax states from dfl_attn into out[rows * NH][QD].
// grid: (16, rows * NH), local: (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dfl_attn_comb(__global const float* part, int ns, __global float* out) {
  const int lane = get_local_id(0);
  const int q_out_idx = get_group_id(1);
  const size_t base = (size_t)q_out_idx * ns * (QD + 2);
  float mx = -INFINITY;
  for (int s = 0; s < ns; ++s) {
    const float ls = part[base + (size_t)s * (QD + 2) + QD + 1];
    if (ls > 0.0f) mx = fmax(mx, part[base + (size_t)s * (QD + 2) + QD]);
  }
  float acc[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) acc[j] = 0.0f;
  float z = 0.0f;
  for (int s = 0; s < ns; ++s) {
    const size_t sb = base + (size_t)s * (QD + 2);
    const float ls = part[sb + QD + 1];
    if (!(ls > 0.0f)) continue;
    const float w = exp(part[sb + QD] - mx);
    z += w * ls;
#pragma unroll
    for (int j = 0; j < QJ; ++j) acc[j] += w * part[sb + lane + 16 * j];
  }
  const float inv = z > 0.0f ? 1.0f / z : 0.0f;
  __global float* dst = out + (size_t)q_out_idx * QD;
#pragma unroll
  for (int j = 0; j < QJ; ++j) dst[lane + 16 * j] = acc[j] * inv;
}
// DFlash2 candidate top-K + single-pass online softmax (mx, z) per draft row (mirroring dsp_topk).
// grid: (256 * rows), local: (256).
#define DFL_TL 8
#define DFL_TN (256 * DFL_TL)
__kernel void dfl_topk(__global const float* lg, int nv, int K, __global int* cidx, __global float* cval,
                       __global float* row_mx, __global float* row_z) {
  __local float sv[DFL_TN];
  __local int si[DFL_TN];
  const int row = get_group_id(0), l = get_local_id(0);
  __global const float* x = lg + (size_t)row * nv;
  float tv[DFL_TL];
  int ti[DFL_TL];
  for (int k = 0; k < DFL_TL; ++k) tv[k] = -INFINITY, ti[k] = -1;
  float lmx = -INFINITY, lsum = 0.0f;
  for (int c = l; c < nv; c += 256) {
    const float v = x[c];
    if (v > lmx) {
      lsum = (lsum > 0.0f ? lsum * exp(lmx - v) : 0.0f) + 1.0f;
      lmx = v;
    } else if (v > -INFINITY) {
      lsum += exp(v - lmx);
    }
    if (!(v > tv[DFL_TL - 1])) continue;
    int k = DFL_TL - 1;
    while (k > 0 && tv[k - 1] < v) { tv[k] = tv[k - 1]; ti[k] = ti[k - 1]; --k; }
    tv[k] = v;
    ti[k] = c;
  }
  for (int k = 0; k < DFL_TL; ++k) sv[l * DFL_TL + k] = tv[k], si[l * DFL_TL + k] = ti[k];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int size = 2; size <= DFL_TN; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int t = l; t < DFL_TN / 2; t += 256) {
        const int i = 2 * stride * (t / stride) + t % stride, j = i + stride;
        const bool up = (i & size) == 0;
        const float a = sv[i], b = sv[j];
        if (up ? a < b : a > b) {
          sv[i] = b, sv[j] = a;
          const int q = si[i];
          si[i] = si[j], si[j] = q;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  const float gmx = sv[0];
  const float pz = (lsum > 0.0f && gmx > -INFINITY) ? lsum * exp(lmx - gmx) : 0.0f;
  const float gz = work_group_reduce_add(pz);
  if (l == 0) row_mx[row] = gmx, row_z[row] = gz;
  for (int k = l; k < K; k += 256) {
    cidx[(size_t)row * K + k] = si[k];
    cval[(size_t)row * K + k] = sv[k];
  }
}
// DFlash2 bilinear candidate selector on GPU (mirroring dsp_select). One work-group of 64 (K <= 64, R <= 1024).
// Writes target token ID to res[row], step prob to ((float*)(res + 16))[row], and target token ID to prev_buf[0].
__kernel void dfl_select(__global const int* cidx, __global const float* cval, __global const float* row_mx,
                         __global const float* row_z, int row, int K, __global const half* pred,
                         __global const half* succ, __global const float* hp, int R, int init_prev,
                         __global int* prev_buf, __global const int* id_map, int use_map, __global int* res) {
  __local float ph[1024];
  __local float bv[64];
  __local int bc[64], bk[64];
  const int k = get_local_id(0);
  const int prev = row == 0 ? init_prev : prev_buf[0];
  __global const half* prow = pred + (size_t)prev * R;
  __global const float* hrow = hp + (size_t)row * R;
  for (int r = k; r < R; r += 64) ph[r] = vload_half(r, prow) * hrow[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  float v = -INFINITY;
  int c = -1;
  if (k < K) {
    c = cidx[(size_t)row * K + k];
    if (c >= 0) {
      float s = cval[(size_t)row * K + k];
      __global const half* srow = succ + (size_t)c * R;
      for (int r = 0; r < R; ++r) s += ph[r] * vload_half(r, srow);
      v = s;
    }
  }
  bv[k] = v, bc[k] = c, bk[k] = k;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1) {
    if (k < s) {
      const bool take = bv[k + s] > bv[k] || (bv[k + s] == bv[k] && bk[k + s] < bk[k]);
      if (take) bv[k] = bv[k + s], bc[k] = bc[k + s], bk[k] = bk[k + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (k == 0) {
    const int win_c = bc[0] < 0 ? 0 : bc[0];
    const int win_k = bk[0];
    const int tok_id = use_map ? id_map[win_c] : win_c;
    const float rmx = row_mx[row], rz = row_z[row];
    const float win_l = (win_k >= 0 && win_k < K) ? cval[(size_t)row * K + win_k] : -INFINITY;
    const float p = (rz > 0.0f && win_l > -INFINITY) ? exp(win_l - rmx) / rz : 0.0f;
    res[row] = tok_id;
    ((__global float*)(res + 16))[row] = p;
    prev_buf[0] = tok_id;
  }
}
// x += y over rows [rows][E]. grid (E, rows).
__kernel void dfl_add(__global float* x, __global const float* y, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  x[j] += y[j];
}
