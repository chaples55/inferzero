#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Non-GEMM kernels of the forward passes (norms, activation quantization, Gated DeltaNet, RoPE, attention,
// Gemma 4 and MTP helpers). Activation quantization layout matches kernels/gemm.cl.
// The first part of them (KernelParts in zero/clrt.h): the common definitions, the norms and activation
// quantization, Whisper's helpers and Gated DeltaNet; the parts after it are ops_attn.cl, ops_attn_g.cl, ops_vit.cl,
// ops_flashnext.cl and ops_dflash.cl, each built with the ones before it.

#define SG 16
// int8 attention: scale blocks per q/K/V row (see attn_q8); the engine passes -DSB to the attention kernels
#ifndef SB
#define SB 1
#endif
// Gemma 4's float attention: the K rows in f32 (-DK_F16: in f16, Qwen3 dense: its float attention reads half the K
// bytes. Qwen3-ASR, 72-token prompt against f32: KL < 0.00001 either way (max 0.00004); attention -10 %, one token
// at 2048 of context 26.8 -> 27.9 tok/s; Gemma 4 too since 2026-11-11, ARC_G4_KF16=0: f32)
#ifdef K_F16
#define KC_T half
#define KLD16(p) vload_half16(0, p)
#define KST1(x, p) vstore_half(x, 0, p)
#else
#define KC_T float
#define KLD16(p) vload16(0, p)
#define KST1(x, p) (*(p) = (x))
#endif
// and the V rows in f16
#define VC_T half
#define VC_RAW ushort
#define VLD4(p) vload_half4(0, p)
#define VLD8(p) vload_half8(0, p)
#define VLD16(p) vload_half16(0, p)
#define VST1(x, p) vstore_half(x, 0, p)

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// Quantizes superblock s of row m to int8. Lane l holds v[i] = element s*256 + 16*l + i.
// Scale per 256 elements (asc [K/256][M]) or, with act32, per 32 elements (asc [K/32][M]).
// absum [K/16][M] holds the int8 sum of each 16-element block (for weight types with mins).
inline void quant_store16(const float* v, int s, int m, int M, int K, __global char* aq, __global float* asc,
                          __global ushort* absum, int act32) {
  const int lane = get_sub_group_local_id();
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  int sum = 0;
  uint pk[4] = {0, 0, 0, 0};
#ifdef Q2_AQ
  float res[16];  // (two passes: what the int8 values miss)
#endif
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q = convert_int_rte(v[i] * inv);
    sum += q;
    pk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
#ifdef Q2_AQ
    res[i] = v[i] - (float)q * (amax / 127.0f);
#endif
  }
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)m * K + s * 256 + 16 * lane));
#ifdef H8F
  // (zero/engine_h8.h h8_float: the values before rounding too, H8F bytes further on, for the H8 rotation)
  vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]), 0,
           (__global float*)(aq + H8F) + (size_t)m * K + s * 256 + 16 * lane);
#endif
  absum[((size_t)s * 16 + lane) * M + m] = (ushort)(short)sum;
  if (act32) {
    if ((lane & 1) == 0) asc[((size_t)s * 8 + lane / 2) * M + m] = amax / 127.0f;
  } else if (lane == 0) {
    asc[(size_t)s * M + m] = amax / 127.0f;
  }
#ifdef Q2_AQ
  // the residual rounded the same way, in the same layout, Q2_AQ bytes / Q2_SC floats / Q2_AB shorts further on
  {
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) rmax = fmax(rmax, fabs(res[i]));
    if (act32) rmax = fmax(rmax, intel_sub_group_shuffle_xor(rmax, 1));
    else rmax = sub_group_reduce_max(rmax);
    const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
    int rsum = 0;
    uint rk[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int q = convert_int_rte(res[i] * rinv);
      rsum += q;
      rk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
    }
    __global char* aq2 = aq + Q2_AQ;
    __global float* asc2 = asc + Q2_SC;
    __global ushort* ab2 = absum + Q2_AB;
    vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(aq2 + (size_t)m * K + s * 256 + 16 * lane));
    ab2[((size_t)s * 16 + lane) * M + m] = (ushort)(short)rsum;
    if (act32) {
      if ((lane & 1) == 0) asc2[((size_t)s * 8 + lane / 2) * M + m] = rmax / 127.0f;
    } else if (lane == 0) {
      asc2[(size_t)s * M + m] = rmax / 127.0f;
    }
  }
#endif
}

// y = rmsnorm(x[row_off + m]) * w, quantized for the next GEMM. Optionally also stores y as f32.
// Work-group: 256 items per row; grid (256, M), or (256 * G, T) for a 1-8 token pass: each of the G work-groups
// sums the whole row's squares the same way (bit-identical r) and quantizes its share of the superblocks.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void rmsnorm_quant(__global const float* x, int row_off, __global const float* w, int K, int M, int M_valid,
                            float eps, __global char* aq, __global float* asc, __global ushort* absum,
                            __global float* hout, int write_h, int act32
#ifdef OUTCH
                            , __global float* kept
#endif
) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)(m + row_off) * K;
  float ss = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  const int lane = get_sub_group_local_id();
  // (superblocks over every sub-group of the grid: grid (256, M) is one work-group per row as before; a 1-8 token
  //  pass may launch several along dim 0 (zero/engine.h wide_rows), the same arithmetic per superblock)
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
    if (valid) {  // (one vector load per lane and array, the row flag tested once; the same arithmetic)
      const float16 xa = vload16(0, xr + base), wa = vload16(0, w + base);
      const float xv[16] = {xa.s0, xa.s1, xa.s2, xa.s3, xa.s4, xa.s5, xa.s6, xa.s7, xa.s8, xa.s9, xa.sa, xa.sb, xa.sc, xa.sd, xa.se, xa.sf};
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7, wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = xv[i] * r * wv[i];
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    if (write_h)
#pragma unroll
      for (int i = 0; i < 16; ++i) hout[(size_t)m * K + base + i] = v[i];
#ifdef OUTCH  // (zero/engine_outch.h: the outlier channel's value kept apart, the row rounded without it)
    if (base == OUTCH / 16 * 16) {
      kept[m] = v[OUTCH % 16];
      v[OUTCH % 16] = 0.0f;
    }
#endif
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
// (zero/engine_outch.h: a product's missing part, row m's kept value times the weight's column)
__kernel void outch_add(__global float* C, int ldc, int c_off, __global const float* col, __global const float* kept,
                        int N) {
  const int n = get_global_id(0), m = get_global_id(1);
  if (n < N) C[(size_t)m * ldc + c_off + n] += kept[m] * col[n];
}

#ifdef H8NORM
// ---- rmsnorm_quant and h8.cl's h8r_act in one kernel (B60 prefill plan 13.5, zero/engine_h8.h rmsnorm_h8r;
// -DH8NORM -DHB=<rotation block> -DH8N_K=<K>, built without -DH8F): rmsnorm_quant's body unchanged (the same
// work-group of 256, the same reduction for r, the same int8 rows, scales and sums), but the f32 values go to local
// memory instead of the H8F copy, and the H8R rotation of the row is made from them as h8r_act makes it from that copy:
// the same floats, the same transform, the same scale, so h8_aq_ / h8_asc_ are the same bit for bit. Saves the f32
// copy's write and read and one launch per GEMM input. K / HB rotation blocks, one sub-group each (at most 16).
// (its limits, which engine_h8.h rmsnorm_h8 also checks before launching: K / HB rotation blocks, one sub-group each,
//  in a work-group of 256 = 16 sub-groups, and red[16]; the row in local memory. A wider K fails here, at the build,
//  instead of leaving blocks unrotated: audit 2026-11-14 I2)
#if H8N_K / HB > 16 || H8N_K % HB
#error "rmsnorm_h8r: K / HB must be a whole number of at most 16 blocks"
#endif
#if H8N_K * 4 + 64 > 60 * 1024
#error "rmsnorm_h8r: the row does not fit in local memory"
#endif
// ---- h8r_act on a row in local memory (rowv: K = H8N_K values), into h8_aq_ / h8_asc_ as h8.cl h8r_act makes them
// from the f32 copy: the same floats, the same transform and scale. The kernels below that make a GEMM input's row
// call it after their own values (rmsnorm_h8r; gated_norm_h8r and ops_attn.cl attn_gate_h8r, ARC_H8_OUT). A
// work-group of 256 (16 sub-groups), red[16]
// -DH8N_FORM (ARC_H8N_FORM, 2026-12-02, for the drivers' spill counts): the same rotated words and scale in other
// code shapes. The fused forms with -DXW_PACKA_OUT spill 1.3-1.5 KB a thread in form 0 on Alchemist and the 140T
// under Linux 26.35 / 26.40 (#117) and 0 on the laptop's Windows driver; ocloc 26.40 builds form 2 with no spill on
// every family it targets, so since 2026-12-04 the engine takes form 2 for blocks of 1,024 on the kinds where form 0
// spills (8-lane sub-groups: Alchemist, the 140T, Xe-LPG; engine_h8.h h8n_form_defs), form 0 elsewhere:
//  0: the scale and the stores in one `if (mine)`, the rotated values held across it;
//  1: the scale by every sub-group, each store tested on its own (no branch around the stores);
//  2: the rotated values back into the row's own block in local memory (the sub-groups past the row read zeros, not
//     the last block, so a block has one reader), then read back one 4-value group a store: none held across the
//     barrier.
#ifndef H8N_FORM
#define H8N_FORM 0
#endif
#if H8N_FORM == 2
// (one packed word from 4 rotated values in local memory: rot_pack on the same floats)
inline uint h8n_word_l(__local const float* p, float iv) {
  float g4[4] = {p[0], p[1], p[2], p[3]};
  return rot_pack(g4, iv);
}
#endif
inline void h8n_rotate(__local float* rowv, __local float* red, int K, int m, __global uint* restrict aqh,
                       __global float* restrict asch) {
  const int lane = get_sub_group_local_id();
  // ---- h8r_act on the row in local memory: sub-group bk rotates block bk, lane l holds values 64 r + 4 l + b
  const int nblk = K / HB, bk = get_sub_group_id();
  const uint l = lane;
  // (the sub-groups past the row's blocks rotate its last block too and write nothing: no branch around the rotation,
  //  which with one spilled 1-2 KB on Xe-LPG, ocloc mtl 2026-11-17)
  const bool mine = bk < nblk;
  float hv[ROT_NV];
  {
    const int b0 = min(bk, nblk - 1) * HB;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#if H8N_FORM == 2
        const float x = mine ? rowv[b0 + 64 * rr + 4 * l + b] : 0.0f;
#else
        const float x = rowv[b0 + 64 * rr + 4 * l + b];
#endif
        hv[4 * rr + b] = rot_sign(x, 64 * rr + 4 * l + b);
      }
  }
  rot_block(hv);
  float amax = sub_group_reduce_max(rot_amax(hv));
  if (mine && l == 0) red[bk] = amax;
#if H8N_FORM == 2
  if (mine) {  // (the block's only reader is this sub-group, done above: its slots take the rotated values)
    __local float* wb = rowv + bk * HB + 4 * l;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) wb[64 * rr + b] = hv[4 * rr + b];
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#if H8N_FORM != 0
  {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#if H8N_FORM == 2
    __local const float* rb = rowv + min(bk, nblk - 1) * HB + 4 * l;
#define H8N_WORD(rr) h8n_word_l(rb + 64 * (rr), iv)
#else
#define H8N_WORD(rr) rot_pack(hv + 4 * (rr), iv)
#endif
#ifdef XW_PACKA_OUT
#ifdef XW_WGLA
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) ar[128 * XW_WGLA * rr] = wd;
    }
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) ar[128 * rr] = wd;
    }
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) intel_sub_group_block_write(ar + rr * SG, wd);
    }
#endif
#undef H8N_WORD
  }
#else
  if (mine) {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#ifdef XW_PACKA_OUT
    // (gemm_xw8 -DXW_PACKA's order, as h8.cl h8r_act writes it: [M / 8][K / 64][2 halves][8 rows][8 words], 128 uints
    //  a 64-value chunk; lane l's word of chunk bk * HB / 64 + rr is word l % 8 of half l / 8)
#ifdef XW_WGLA
    // (-DXW_WGLA=U, ARC_GEMM_XW_WGL: the token groups in blocks of U, as h8.cl h8r_act writes them)
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * XW_WGLA * rr] = rot_pack(hv + 4 * rr, iv);
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * rr] = rot_pack(hv + 4 * rr, iv);
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) intel_sub_group_block_write(ar + rr * SG, rot_pack(hv + 4 * rr, iv));
#endif
  }
#endif  // H8N_FORM
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void rmsnorm_h8r(__global const float* x, int row_off, __global const float* w, int K, int M, int M_valid,
                          float eps, __global char* aq, __global float* asc, __global ushort* absum,
                          __global float* hout, int write_h, int act32, __global uint* restrict aqh,
                          __global float* restrict asch) {
  __local float rowv[H8N_K];
  __local float red[16];
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)(m + row_off) * K;
  float ss = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  const int lane = get_sub_group_local_id();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
    if (valid) {
      const float16 xa = vload16(0, xr + base), wa = vload16(0, w + base);
      const float xv[16] = {xa.s0, xa.s1, xa.s2, xa.s3, xa.s4, xa.s5, xa.s6, xa.s7, xa.s8, xa.s9, xa.sa, xa.sb, xa.sc, xa.sd, xa.se, xa.sf};
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7, wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = xv[i] * r * wv[i];
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    if (write_h)
#pragma unroll
      for (int i = 0; i < 16; ++i) hout[(size_t)m * K + base + i] = v[i];
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#pragma unroll
    for (int i = 0; i < 16; ++i) rowv[base + i] = v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if H8N_FORM != 0
  h8n_rotate(rowv, red, K, m, aqh, asch);  // (ARC_H8N_FORM: the shared rotation's other shapes)
#else
  // ---- h8r_act on the row in local memory: sub-group bk rotates block bk, lane l holds values 64 r + 4 l + b
  const int nblk = K / HB, bk = get_sub_group_id();
  const uint l = lane;
  // (the sub-groups past the row's blocks rotate its last block too and write nothing: no branch around the rotation,
  //  which with one spilled 1-2 KB on Xe-LPG, ocloc mtl 2026-11-17)
  const bool mine = bk < nblk;
  float hv[ROT_NV];
  {
    const int b0 = min(bk, nblk - 1) * HB;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) hv[4 * rr + b] = rot_sign(rowv[b0 + 64 * rr + 4 * l + b], 64 * rr + 4 * l + b);
  }
  rot_block(hv);
  float amax = sub_group_reduce_max(rot_amax(hv));
  if (mine && l == 0) red[bk] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (mine) {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#ifdef XW_PACKA_OUT
    // (gemm_xw8 -DXW_PACKA's order, as h8.cl h8r_act writes it: [M / 8][K / 64][2 halves][8 rows][8 words], 128 uints
    //  a 64-value chunk; lane l's word of chunk bk * HB / 64 + rr is word l % 8 of half l / 8)
#ifdef XW_WGLA
    // (-DXW_WGLA=U, ARC_GEMM_XW_WGL: the token groups in blocks of U, as h8.cl h8r_act writes them)
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * XW_WGLA * rr] = rot_pack(hv + 4 * rr, iv);
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * rr] = rot_pack(hv + 4 * rr, iv);
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) intel_sub_group_block_write(ar + rr * SG, rot_pack(hv + 4 * rr, iv));
#endif
  }
#endif  // H8N_FORM
}
#endif  // H8NORM

inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }
inline float wh_gelu_erf(float x) { return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f)); }

// y = silu(gate) * up (gelu=0), gelu_tanh(gate) * up (gelu=1), or gelu_erf(gate) * up (gelu=2), quantized (K = F).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void swiglu_quant(__global const float* gu, int F, int M, int M_valid, __global char* aq,
                           __global float* asc, __global ushort* absum, int act32, int fused, int gelu) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  // gu rows: [gate | up] (2F), or with `fused` the GEMM already wrote silu(gate) * up (F)
  __global const float* gr = gu + (size_t)m * (fused ? F : 2 * F);
  // superblocks over every sub-group along dim 0: grid (256, M) = one work-group per row; for a few rows the engine
  // launches (16 * F/256, M) with local (16, 1), one sub-group per superblock
  const int nsg = get_num_groups(0) * get_num_sub_groups();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < F / 256; s += nsg) {
    const int base = s * 256 + 16 * lane;
    // (the row's flags tested once, the 16 values of a lane as one vector load each: the per-element branches kept
    //  every load apart; the same arithmetic per element)
    float v[16];
    if (!valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
      const float16 g = vload16(0, gr + base);
      const float gv[16] = {g.s0, g.s1, g.s2, g.s3, g.s4, g.s5, g.s6, g.s7, g.s8, g.s9, g.sa, g.sb, g.sc, g.sd, g.se, g.sf};
      if (fused) {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = gv[i];
      } else {
        const float16 u = vload16(0, gr + F + base);
        const float uv[16] = {u.s0, u.s1, u.s2, u.s3, u.s4, u.s5, u.s6, u.s7, u.s8, u.s9, u.sa, u.sb, u.sc, u.sd, u.se, u.sf};
        if (gelu == 2) {
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = wh_gelu_erf(gv[i]) * uv[i];
        } else if (gelu) {
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = gelu_tanh(gv[i]) * uv[i];
        } else {
#ifdef SWI_CLAMP  // (DeepSeek-V4.1's shared expert: silu(min(g, L)) * clamp(u, -L, L))
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = silu(fmin(gv[i], SWI_CLAMP)) * clamp(uv[i], -SWI_CLAMP, SWI_CLAMP);
#else
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = silu(gv[i]) * uv[i];
#endif
        }
      }
    }
    quant_store16(v, s, m, M, F, aq, asc, absum, act32);
  }
}

// Spark-X2.6 head-wise sigmoid attention output gate + quantization for wo (HD = 256, 1 superblock = 1 head).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void spark_gate_quant(__global const float* o, __global const float* gate, int nh, int M, int M_valid,
                               __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  const int K = nh * 256;
  __global const float* orow = o + (size_t)m * K;
  const int nsg = get_num_groups(0) * get_num_sub_groups();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < nh; s += nsg) {
    const int base = s * 256 + 16 * lane;
    float v[16];
    if (!valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
      const float g = 1.0f / (1.0f + exp(-gate[(size_t)m * nh + s]));
      const float16 ov = vload16(0, orow + base);
      const float x[16] = {ov.s0, ov.s1, ov.s2, ov.s3, ov.s4, ov.s5, ov.s6, ov.s7,
                           ov.s8, ov.s9, ov.sa, ov.sb, ov.sc, ov.sd, ov.se, ov.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = x[i] * g;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}

// Spark DSpark: copy target layer output x[m, E] into tap[m, k * E .. (k + 1) * E] with per-tap RMSNorm (fc_norm[k]).
// grid (256, T), local (256, 1).
__kernel void spark_tap_norm(__global const float* x, __global const float* w, __global float* tap, int E, int NT,
                             int k, float eps) {
  const int m = get_group_id(1), l = get_local_id(0);
  __global const float* xr = x + (size_t)m * E;
  float ss = 0.0f;
  for (int i = l; i < E; i += 256) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / E + eps);
  __global const float* wk = w + (size_t)k * E;
  __global float* dst = tap + ((size_t)m * NT + k) * E;
  for (int i = l; i < E; i += 256) dst[i] = xr[i] * r * wk[i];
}

// Spark DSpark: apply NEOX RoPE (HD = 256, full 256 dims) to injected K [T, nkv * 256] and store f16 K/V to ring cache.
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

// Spark DSpark: apply NEOX RoPE (HD = 256) in-place to draft block Q [B, nh * 256] and K_blk [B, nkv * 256].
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

// Spark DSpark: non-causal SWA attention for draft block (B <= 8, HD = 256) over context f16 ring [ctx_lo..ctx_hi)
// plus all B block keys/values, fused with head-wise sigmoid output gate.
// grid (16, nh, B), local (16, 1, 1).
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
  // 1. Committed context keys/values in SWA ring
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
  // 2. All B draft-block keys/values (non-causal)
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

// ---- Whisper (zero/whisper_engine.h): its LayerNorms and the GELU of its FFN together with the next GEMM's
// quantization, one launch instead of two or three (the values as zero/kernels/whisper.cl wh_bias_res /
// wh_layernorm / wh_bias_gelu compute them, quantized as swiglu_quant does; no f32 copy written in between)
// with_res: x[m] += y[m] + rb first (the residual after a projection; rows < M_valid); then the LayerNorm (eps 1e-5,
// g, b) of row m, quantized; rows >= M_valid quantize as zeros. grid (256, Mp), local (256, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void wh_ln_quant(__global float* x, __global const float* y, __global const half* rb, int with_res, int D,
                          int M, int M_valid, __global const half* g, __global const half* b, __global char* aq,
                          __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1), l = get_local_id(0), lane = get_sub_group_local_id();
  const bool valid = m < M_valid;
  __global float* r = x + (size_t)m * D;
  __local float red[256];
  float mu = 0.0f, inv = 0.0f;
  if (valid) {  // (the work-group's own row: the branch is the same for all of it)
    if (with_res) {
      __global const float* yr = y + (size_t)m * D;
      for (int i = l; i < D; i += 256) r[i] += yr[i] + vload_half(i, rb);
      barrier(CLK_GLOBAL_MEM_FENCE);
    }
    float s = 0.0f;
    for (int i = l; i < D; i += 256) s += r[i];
    red[l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) {
      if (l < k) red[l] += red[l + k];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    mu = red[0] / D;
    barrier(CLK_LOCAL_MEM_FENCE);
    float q = 0.0f;
    for (int i = l; i < D; i += 256) { const float d = r[i] - mu; q += d * d; }
    red[l] = q;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) {
      if (l < k) red[l] += red[l + k];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    inv = rsqrt(red[0] / D + 1e-5f);
  }
  for (int s = get_sub_group_id(); s < D / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? (r[base + i] - mu) * inv * vload_half(base + i, g) + vload_half(base + i, b) : 0.0f;
    quant_store16(v, s, m, M, D, aq, asc, absum, act32);
  }
}
// gelu(ff[m] + b) quantized (the FFN's hidden rows); rows >= M_valid as zeros. grid (256, Mp), local (256, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void wh_gelu_quant(__global const float* ff, int F, __global const half* b, int M, int M_valid,
                            __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1), lane = get_sub_group_local_id();
  const bool valid = m < M_valid;
  __global const float* fr = ff + (size_t)m * F;
  for (int s = get_sub_group_id(); s < F / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? wh_gelu_erf(fr[base + i] + vload_half(base + i, b)) : 0.0f;
    quant_store16(v, s, m, M, F, aq, asc, absum, act32);
  }
}

// Causal depthwise conv (kernel 4) + SiLU over qkv channels, then L2-norm of each q/k head (128).
// q is additionally scaled by 1/sqrt(128) (the delta-net output scale). One sub-group per (128-channel
// group, CT consecutive tokens; CT = 1 measured fastest), with vector loads; groups [0, nqk) are q heads,
// [nqk, 2nqk) k heads, the rest v heads. grid (C/128*16, ceil(M/CT)).
#ifndef CT
#define CT 1
#endif
// -DCONV_UPD (one token, not a verification pass): conv_state_update fused in. With M_valid = 1 each lane already
// holds its channels' new history (h after the step), so it stores it: the same values, one launch fewer.
#ifdef CONV_UPD
#define CSTATE_T __global float*
#else
#define CSTATE_T __global const float*
#endif
// ---- gdn_conv_tok begin (the text up to "gdn_conv_tok end" is also put in front of decode.cl for the one-token GEMV
// whose epilogue runs the conv, -DGDN_CONV: zero/engine_setup.h kernel(); one copy of the arithmetic for both)
// One token of a 128-channel group for this lane's 8 channels (c0 = group * 128 + lane * 8; a sub-group of 16): the
// conv of the history h0, h1, h2 (oldest first) and x with the taps cwp, SiLU, then for a q / k group the l2-norm over
// the group (and q's scale). gdn_conv's loop body; the same products and sums in the same order.
inline float8 gdn_conv_tok(const float8 h0, const float8 h1, const float8 h2, const float8 x, __global const float* cwp,
                           const bool qk, const float qscale, const float eps) {
  float8 acc;
#define GDN_TAP(s, i)                                                     \
  {                                                                       \
    const float4 wi = vload4(i, cwp);                                     \
    acc.s = wi.x * h0.s + wi.y * h1.s + wi.z * h2.s + wi.w * x.s;         \
  }
  GDN_TAP(s0, 0); GDN_TAP(s1, 1); GDN_TAP(s2, 2); GDN_TAP(s3, 3);
  GDN_TAP(s4, 4); GDN_TAP(s5, 5); GDN_TAP(s6, 6); GDN_TAP(s7, 7);
#undef GDN_TAP
  float8 v = acc / (1.0f + exp(-acc));
  if (qk) {
    const float ss = sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi));
    v *= rsqrt(ss + eps) * qscale;
  }
  return v;
}
// One token's conv of group hg with the state's update, as gdn_conv -DCONV_UPD with M_valid = 1: qkv is the token's
// row (the GEMV's output, written by other work-groups of the same launch: read through volatile, after the caller's
// acquire), out its conv row, cstate the 3 history rows, which get the new history
inline void gdn_conv_head1(__global const float* qkv, __global float* cstate, __global const float* cw, const int C,
                           const int nqk, const float eps, __global float* out, const int hg, const int lane) {
  const int c0 = hg * 128 + lane * 8;
  __global const float* cwp = cw + (size_t)c0 * 4;
  const float8 h0 = vload8(0, cstate + c0), h1 = vload8(0, cstate + (size_t)C + c0), h2 = vload8(0, cstate + (size_t)2 * C + c0);
  __global volatile const float* xp = (__global volatile const float*)qkv + c0;
  const float8 x = (float8)(xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7]);
  const bool qk = hg < 2 * nqk;
  const float qscale = hg < nqk ? rsqrt(128.0f) : 1.0f;
  vstore8(gdn_conv_tok(h0, h1, h2, x, cwp, qk, qscale, eps), 0, out + c0);
  vstore8(h1, 0, cstate + c0);
  vstore8(h2, 0, cstate + (size_t)C + c0);
  vstore8(x, 0, cstate + (size_t)2 * C + c0);
}
// ---- gdn_conv_tok end
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gdn_conv(__global const float* qkv, CSTATE_T cstate, __global const float* cw, int C,
                       int nqk, int M_valid, float eps, __global float* out) {
  const int m0 = get_global_id(1) * CT, hg = get_global_id(0) / SG, lane = get_sub_group_local_id();
  const int c0 = hg * 128 + lane * 8;
  if (m0 >= M_valid) return;
  // taps: cw [c][4], the 4 taps of channel c0 + i read where channel i's sum takes them (GDN_TAP below). (Before,
  //  two float16 loads and the four float8 tap vectors built from them were all live, and the kernel spilled 1,024
  //  bytes a thread, 1,600 with CONV_UPD, on the Core Ultra 5 125H (Xe-LPG, driver 32.0.101.9175), as the driver
  //  reports it; 1,728 / 1,536 on Alchemist and Arrow Lake (#117). The eight taps held as float4s still spilled 768:
  //  with 32-byte registers a float takes 2 of the 128 at 16 lanes, so the taps alone were 64. The same products and
  //  sums in the same order)
  __global const float* cwp = cw + (size_t)c0 * 4;
  float8 h[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int tt = m0 - 3 + t;
    h[t] = tt >= 0 ? vload8(0, qkv + (size_t)tt * C + c0) : vload8(0, cstate + (size_t)(tt + 3) * C + c0);
  }
  const bool qk = hg < 2 * nqk;
  const float qscale = hg < nqk ? rsqrt(128.0f) : 1.0f;
  float8 xs[CT];
#pragma unroll
  for (int j = 0; j < CT; ++j) xs[j] = m0 + j < M_valid ? vload8(0, qkv + (size_t)(m0 + j) * C + c0) : (float8)0.0f;
#pragma unroll
  for (int j = 0; j < CT; ++j) {
    const int m = m0 + j;
    if (m >= M_valid) break;
    const float8 x = xs[j];
    vstore8(gdn_conv_tok(h[0], h[1], h[2], x, cwp, qk, qscale, eps), 0, out + (size_t)m * C + c0);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = x;
  }
#ifdef CONV_UPD
  if (M_valid == 1) {
    vstore8(h[0], 0, cstate + c0);
    vstore8(h[1], 0, cstate + (size_t)C + c0);
    vstore8(h[2], 0, cstate + (size_t)2 * C + c0);
  }
#endif
}
#undef CSTATE_T

// Keeps the last 3 raw qkv rows as conv history. grid (C).
__kernel void conv_state_update(__global const float* qkv, __global float* cstate, int C, int M_valid) {
  const int c = get_global_id(0);
  if (c >= C) return;
  const float old[3] = {cstate[c], cstate[C + c], cstate[2 * C + c]};
  float nw[3];
  for (int i = 0; i < 3; ++i) {
    const int t = M_valid - 3 + i;
    nw[i] = t >= 0 ? qkv[(size_t)t * C + c] : old[i + M_valid];
  }
  for (int i = 0; i < 3; ++i) cstate[(size_t)i * C + c] = nw[i];
}

// In place: ab[m] = [alpha | beta] (raw projections) -> [decay | beta] with
// decay = exp(softplus(alpha + dt_bias) * ssm_a), beta = sigmoid(beta). n = M_valid * 2 * nv.
__kernel void gdn_gates(__global float* ab, __global const float* dt_bias, __global const float* ssm_a, int nv, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int c = i % (2 * nv);
  const float x = ab[i];
  if (c < nv) {
    const float a = x + dt_bias[c];
    ab[i] = exp((a > 20.0f ? a : log(1.0f + exp(a))) * ssm_a[c]);
  } else {
    ab[i] = 1.0f / (1.0f + exp(-x));
  }
}

// Gated delta rule, sequential over tokens. State S[h][j][i] (i = key dim) f32.
// v-head h uses k-head h % nk (ggml repeat semantics). SIMD8: each lane owns one full state column j (128
// floats in registers). q and k are block-read across the 8 lanes and used through constant-index lane
// broadcasts (free register regioning), so no reductions or redundant loads are needed. Next-token
// operands are prefetched one step ahead. Needs the 256-GRF build.
// x: conv output [M][C] = [q (nk*128) | k (nk*128) | v (nv*128)]; ab: [M][2*nv] = [decay | beta].
// grid: nv*128 work-items. The state is read from S and written to Sout (the same buffer: in place; a speculative
// verification pass writes elsewhere and keeps S for the replay of its accepted tokens).
// (-DNO_SG8, GPUs without 8-lane sub-groups (Xe2 / Xe3): 16 lanes, the same arithmetic in the same order; their
//  64-byte registers hold the 128-float column as Xe-LPG's 32-byte ones do at 8 lanes)
#ifdef NO_SG8
#define GW 16
#else
#define GW 8
#endif
#define BCW(x, i) intel_sub_group_shuffle((x), (i))
// -DFUSE_GATES (not a verification pass): gdn_gates fused in; ab holds the raw [alpha | beta] projections, loaded
// as before (one token ahead), and each work-item turns its head's two into [decay | beta] where a token uses them,
// with gdn_gates' expressions: the same values, one launch fewer.
#ifdef FUSE_GATES
#define GDN_DECAY(x) gdn_decay((x), dtb, ssa)
#define GDN_BETA(x) (1.0f / (1.0f + exp(-(x))))
inline float gdn_decay(float x, float b, float sa) {
  const float a = x + b;
  return exp((a > 20.0f ? a : log(1.0f + exp(a))) * sa);
}
#else
#define GDN_DECAY(x) (x)
#define GDN_BETA(x) (x)
#endif
#ifdef GNORM_EPI  // (gated_norm_quant's GDN_GATE, defined further on)
#ifdef GATE_SIGMOID
#define GNE_GATE(z) (1.0f / (1.0f + exp(-(z))))
#else
#define GNE_GATE(z) silu(z)
#endif
#endif
__attribute__((intel_reqd_sub_group_size(GW)))
__kernel void gdn_recur(__global const float* x, int C, __global const float* ab, int nk, int nv,
                        __global const float* S, int M_valid, __global float* o, __global float* Sout
#ifdef FUSE_GATES
                        , __global const float* dt_bias, __global const float* ssm_a
#endif
#ifdef GNORM_EPI  // (gated_norm_quant's arguments after z: its w, eps, M, the int8 rows; the superblocks' counts)
                        , __global const float* gz, __global const float* gw, float geps, int gM, __global char* aq,
                        __global float* asc, __global ushort* absum, int act32, __global volatile int* gcnt
#endif
                        ) {
#ifdef GNORM_EPI
  __local int gn_last;
  __local float gn_t[3][16];
#endif
  const int col = get_global_id(0), lane = get_sub_group_local_id();
  const int h = col / 128, j = col % 128, kh = h % nk, jb = j - lane;
  // the first token's operands are requested before the state, so their latency hides under the state loads
  const int qo = kh * 128, ko = nk * 128 + kh * 128, vo = 2 * nk * 128 + h * 128 + jb;
  uint8 kn0 = 0, kn1 = 0, qn0 = 0, qn1 = 0;
  uint vn = 0;
  float dn = 0.0f, bn = 0.0f;
  if (M_valid > 0) {
    kn0 = intel_sub_group_block_read8((__global const uint*)(x + ko));
    qn0 = intel_sub_group_block_read8((__global const uint*)(x + qo));
#if GW == 8
    kn1 = intel_sub_group_block_read8((__global const uint*)(x + ko + 64));
    qn1 = intel_sub_group_block_read8((__global const uint*)(x + qo + 64));
#endif
    vn = intel_sub_group_block_read((__global const uint*)(x + vo));
    dn = ab[h];
    bn = ab[nv + h];
  }
#ifdef FUSE_GATES
  const float dtb = dt_bias[h], ssa = ssm_a[h];
#endif
  float s[128];
#ifdef GDN_LINE_SWAP
  // lanes 2c and 2c+1 move the two 32-byte halves of one 64-byte line (message 0: the even lane's row, message 1:
  // the odd lane's row) and swap 8 floats with each other
  const int hf = lane & 1;
  const float8 hm = (float8)(as_float(-(uint)hf));  // all ones on odd lanes: bitselect(a, b, hm) = hf ? b : a
  __global const float* sp0 = S + ((size_t)h * 128 + (j & ~1)) * 128 + 8 * hf;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float8 e0 = vload8(0, sp0 + 16 * q), e1 = vload8(0, sp0 + 128 + 16 * q);
    const float8 r = intel_sub_group_shuffle_xor(bitselect(e1, e0, hm), 1);
    const float8 lo = bitselect(e0, r, hm), hi = bitselect(r, e1, hm);
    s[16 * q] = lo.s0; s[16 * q + 1] = lo.s1; s[16 * q + 2] = lo.s2; s[16 * q + 3] = lo.s3;
    s[16 * q + 4] = lo.s4; s[16 * q + 5] = lo.s5; s[16 * q + 6] = lo.s6; s[16 * q + 7] = lo.s7;
    s[16 * q + 8] = hi.s0; s[16 * q + 9] = hi.s1; s[16 * q + 10] = hi.s2; s[16 * q + 11] = hi.s3;
    s[16 * q + 12] = hi.s4; s[16 * q + 13] = hi.s5; s[16 * q + 14] = hi.s6; s[16 * q + 15] = hi.s7;
  }
#else
  // 32 bytes per lane and message (vload16 = two d32x8 messages): all 16 state loads fit the 16 send tokens
  __global const float* sp = S + ((size_t)h * 128 + j) * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16) {
    const float16 v16 = vload16(i / 16, sp);
    s[i] = v16.s0; s[i + 1] = v16.s1; s[i + 2] = v16.s2; s[i + 3] = v16.s3;
    s[i + 4] = v16.s4; s[i + 5] = v16.s5; s[i + 6] = v16.s6; s[i + 7] = v16.s7;
    s[i + 8] = v16.s8; s[i + 9] = v16.s9; s[i + 10] = v16.sa; s[i + 11] = v16.sb;
    s[i + 12] = v16.sc; s[i + 13] = v16.sd; s[i + 14] = v16.se; s[i + 15] = v16.sf;
  }
#endif
#if defined(GDN_PF) && GDN_PF > 1
  // -DGDN_PF=P (ARC_GDN_PF, 2026-11-15): the operands of P tokens in flight instead of 1. A B70 took as long as a
  // B60 in gdn_recur (292 / 289 ms of a 27B 4K prompt, issue #27) with 60 % more Xe-cores: each token's step waits
  // for its q / k / v loads (~1 us of global latency against ~0.2 us of arithmetic), so loads are issued P tokens
  // ahead into a ring of P slots (compile-time indices: the token loop unrolled by P). The arithmetic and its order
  // are the default path's, token by token: the results are the same bit for bit.
  uint8 rk0[GDN_PF], rk1[GDN_PF], rq0[GDN_PF], rq1[GDN_PF];
  uint rv[GDN_PF];
  float rd[GDN_PF], rb[GDN_PF];
  rk0[0] = kn0; rk1[0] = kn1; rq0[0] = qn0; rq1[0] = qn1; rv[0] = vn; rd[0] = dn; rb[0] = bn;  // (token 0, read above)
#pragma unroll
  for (int u = 1; u < GDN_PF; ++u) {
    rk0[u] = rk1[u] = rq0[u] = rq1[u] = 0; rv[u] = 0; rd[u] = rb[u] = 0.0f;
    if (u < M_valid) {
      __global const float* nrow = x + (size_t)u * C;
      rk0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
      rq0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
      rk1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
      rq1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
      rv[u] = intel_sub_group_block_read((__global const uint*)(nrow + vo));
      rd[u] = ab[(size_t)u * 2 * nv + h];
      rb[u] = ab[(size_t)u * 2 * nv + nv + h];
    }
  }
  for (int t0 = 0; t0 < M_valid; t0 += GDN_PF) {
#pragma unroll
    for (int u = 0; u < GDN_PF; ++u) {
      const int t = t0 + u;
      if (t >= M_valid) break;
      const uint8 c0 = rk0[u], c1 = rk1[u], d0 = rq0[u], d1 = rq1[u];
      const float v = as_float(rv[u]), decay = GDN_DECAY(rd[u]), beta = GDN_BETA(rb[u]);
      if (t + GDN_PF < M_valid) {  // (this slot's next token, P ahead, requested before this token's arithmetic)
        __global const float* nrow = x + (size_t)(t + GDN_PF) * C;
        rk0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
        rq0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
        rk1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
        rq1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
        rv[u] = intel_sub_group_block_read((__global const uint*)(nrow + vo));
        rd[u] = ab[(size_t)(t + GDN_PF) * 2 * nv + h];
        rb[u] = ab[(size_t)(t + GDN_PF) * 2 * nv + nv + h];
      }
      const float kr[16] = {as_float(c0.s0), as_float(c0.s1), as_float(c0.s2), as_float(c0.s3),
                            as_float(c0.s4), as_float(c0.s5), as_float(c0.s6), as_float(c0.s7),
                            as_float(c1.s0), as_float(c1.s1), as_float(c1.s2), as_float(c1.s3),
                            as_float(c1.s4), as_float(c1.s5), as_float(c1.s6), as_float(c1.s7)};
      const float qr[16] = {as_float(d0.s0), as_float(d0.s1), as_float(d0.s2), as_float(d0.s3),
                            as_float(d0.s4), as_float(d0.s5), as_float(d0.s6), as_float(d0.s7),
                            as_float(d1.s0), as_float(d1.s1), as_float(d1.s2), as_float(d1.s3),
                            as_float(d1.s4), as_float(d1.s5), as_float(d1.s6), as_float(d1.s7)};
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
        a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
        a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
        a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
        a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
      }
      const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
      }
      intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                  as_uint((b0 + b1) + (b2 + b3)));
    }
  }
#elif defined(GDN_FUSE2)
  // -DGDN_FUSE2 (ARC_GDN_FUSE2=1, 2026-11-22, opt-in; the A770 plan's DeltaNet step): token t's second pass (the state
  // update and its q sums) and token t + 1's first pass (the decay and its k sums) in one sweep over the state, so 8
  // independent sum chains are in flight instead of 4 and the state is swept once a token instead of twice. Each
  // element gets the same operations in the same order, and each chain adds the same terms in the same order: bit for
  // bit the default. Token t + 2's operands are requested before the sweep that needs t + 1's (two tokens ahead).
#define GDN_KR(n0, n1)                                                                                              \
  {as_float(n0.s0), as_float(n0.s1), as_float(n0.s2), as_float(n0.s3), as_float(n0.s4), as_float(n0.s5),          \
   as_float(n0.s6), as_float(n0.s7), as_float(n1.s0), as_float(n1.s1), as_float(n1.s2), as_float(n1.s3),          \
   as_float(n1.s4), as_float(n1.s5), as_float(n1.s6), as_float(n1.s7)}
#define GDN_LOAD(tt, k0_, k1_, q0_, q1_, v_, d_, b_)                                                                \
  {                                                                                                                 \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                                             \
    k0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + ko));                                          \
    q0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + qo));                                          \
    GDN_LOAD_HI(nrow_, k1_, q1_)                                                                                    \
    v_ = intel_sub_group_block_read((__global const uint*)(nrow_ + vo));                                            \
    d_ = ab[(size_t)(tt) * 2 * nv + h];                                                                             \
    b_ = ab[(size_t)(tt) * 2 * nv + nv + h];                                                                        \
  }
#define GDN_LOADK(tt, k0_, k1_, d_)                                                       \
  {                                                                                     \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                 \
    k0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + ko));              \
    GDN_LOAD_K1(nrow_, k1_)                                                             \
    d_ = ab[(size_t)(tt) * 2 * nv + h];                                                 \
  }
#define GDN_LOADQ(tt, q0_, q1_, v_, b_)                                                   \
  {                                                                                     \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                 \
    q0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + qo));              \
    GDN_LOAD_Q1(nrow_, q1_)                                                             \
    v_ = intel_sub_group_block_read((__global const uint*)(nrow_ + vo));                \
    b_ = ab[(size_t)(tt) * 2 * nv + nv + h];                                            \
  }
#if GW == 8
#define GDN_LOAD_K1(r_, k1_) k1_ = intel_sub_group_block_read8((__global const uint*)((r_) + ko + 64));
#define GDN_LOAD_Q1(r_, q1_) q1_ = intel_sub_group_block_read8((__global const uint*)((r_) + qo + 64));
#else
#define GDN_LOAD_K1(r_, k1_)
#define GDN_LOAD_Q1(r_, q1_)
#endif
#if GW == 8
#define GDN_LOAD_HI(r_, k1_, q1_)                                                    \
  k1_ = intel_sub_group_block_read8((__global const uint*)((r_) + ko + 64));         \
  q1_ = intel_sub_group_block_read8((__global const uint*)((r_) + qo + 64));
#else
#define GDN_LOAD_HI(r_, k1_, q1_)
#endif
  // (c*: token t's operands; kn* and dn: token t + 1's k and decay, needed by the sweep of token t, so requested a
  //  token earlier; q, v and beta one token ahead as the default's: dg2-g10 spilled with all of them two ahead)
  uint8 ck0 = kn0, ck1 = kn1, cq0 = qn0, cq1 = qn1;
  uint cv = vn;
  float cd = dn, cb = bn;
  if (1 < M_valid) GDN_LOADK(1, kn0, kn1, dn)
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (M_valid > 0) {  // (token 0's first pass, as the default's)
    const float kr[16] = GDN_KR(ck0, ck1);
    const float decay = GDN_DECAY(cd);
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
      a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
      a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
      a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
      a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
    }
  }
  for (int t = 0; t < M_valid; ++t) {
    const float kr[16] = GDN_KR(ck0, ck1);
    const float qr[16] = GDN_KR(cq0, cq1);
    const float v = as_float(cv), beta = GDN_BETA(cb);
    const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
    // (requested now: token t + 1's q, v, beta, used by the next step; token t + 2's k and decay, by the next sweep)
    uint8 nq0 = 0, nq1 = 0, fk0 = 0, fk1 = 0;
    uint nv_ = 0;
    float nb = 0.0f, fd = 0.0f;
    if (t + 1 < M_valid) GDN_LOADQ(t + 1, nq0, nq1, nv_, nb)
    if (t + 2 < M_valid) GDN_LOADK(t + 2, fk0, fk1, fd)
#if defined(GDN_L1PF) && defined(cl_intel_subgroup_buffer_prefetch)
    if (t + 1 + GDN_L1PF < M_valid) {  // (as the default's, a token further: the loads above are two ahead)
      __global const float* prow = x + (size_t)(t + 1 + GDN_L1PF) * C;
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo));
#if GW == 8
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko + 64));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo + 64));
#endif
      intel_sub_group_block_prefetch_ui((__global const uint*)(prow + vo));
    }
#endif
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (t + 1 < M_valid) {
      // token t's update and q sums, then token t + 1's decay and k sums, element by element
      const float nk[16] = GDN_KR(kn0, kn1);
      const float ndecay = GDN_DECAY(dn);
      a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
        s[i] *= ndecay; s[i + 1] *= ndecay; s[i + 2] *= ndecay; s[i + 3] *= ndecay;
        a0 = fma(s[i], BCW(nk[i / GW], i % GW), a0);
        a1 = fma(s[i + 1], BCW(nk[(i + 1) / GW], (i + 1) % GW), a1);
        a2 = fma(s[i + 2], BCW(nk[(i + 2) / GW], (i + 2) % GW), a2);
        a3 = fma(s[i + 3], BCW(nk[(i + 3) / GW], (i + 3) % GW), a3);
      }
    } else {  // (the last token: its second pass alone)
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
      }
    }
    intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                as_uint((b0 + b1) + (b2 + b3)));
    ck0 = kn0, ck1 = kn1, cq0 = nq0, cq1 = nq1, cv = nv_, cd = dn, cb = nb;
    kn0 = fk0, kn1 = fk1, dn = fd;
  }
#undef GDN_KR
#undef GDN_LOAD
#undef GDN_LOAD_HI
#undef GDN_LOADK
#undef GDN_LOADQ
#undef GDN_LOAD_K1
#undef GDN_LOAD_Q1
#else
  for (int t = 0; t < M_valid; ++t) {
    // (element i of q / k: register i / GW of lane i % GW, as the sub-group block reads lay them out)
    const float kr[16] = {as_float(kn0.s0), as_float(kn0.s1), as_float(kn0.s2), as_float(kn0.s3),
                          as_float(kn0.s4), as_float(kn0.s5), as_float(kn0.s6), as_float(kn0.s7),
                          as_float(kn1.s0), as_float(kn1.s1), as_float(kn1.s2), as_float(kn1.s3),
                          as_float(kn1.s4), as_float(kn1.s5), as_float(kn1.s6), as_float(kn1.s7)};
    const float qr[16] = {as_float(qn0.s0), as_float(qn0.s1), as_float(qn0.s2), as_float(qn0.s3),
                          as_float(qn0.s4), as_float(qn0.s5), as_float(qn0.s6), as_float(qn0.s7),
                          as_float(qn1.s0), as_float(qn1.s1), as_float(qn1.s2), as_float(qn1.s3),
                          as_float(qn1.s4), as_float(qn1.s5), as_float(qn1.s6), as_float(qn1.s7)};
    const float v = as_float(vn), decay = GDN_DECAY(dn), beta = GDN_BETA(bn);
    if (t + 1 < M_valid) {
      __global const float* nrow = x + (size_t)(t + 1) * C;
      kn0 = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
      qn0 = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
      kn1 = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
      qn1 = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
      vn = intel_sub_group_block_read((__global const uint*)(nrow + vo));
      dn = ab[(size_t)(t + 1) * 2 * nv + h];
      bn = ab[(size_t)(t + 1) * 2 * nv + nv + h];
    }
#if defined(GDN_L1PF) && defined(cl_intel_subgroup_buffer_prefetch)
    // -DGDN_L1PF=D (ARC_GDN_L1PF, 2026-11-15): token t+D's k / q / v rows prefetched into L1 (no registers, no
    // arithmetic: the results are the default's bit for bit), so the one-ahead loads above find them there instead of
    // waiting ~1 us for global memory (a B70's gdn_recur took as long as a B60's, issue #27). Only where the driver
    // has cl_intel_subgroup_buffer_prefetch (Battlemage: yes; Meteor Lake: no, the switch does nothing there).
    if (t + GDN_L1PF < M_valid) {
      __global const float* prow = x + (size_t)(t + GDN_L1PF) * C;
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo));
#if GW == 8
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko + 64));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo + 64));
#endif
      intel_sub_group_block_prefetch_ui((__global const uint*)(prow + vo));
    }
#endif
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
      a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
      a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
      a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
      a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
    }
    const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
      s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
      s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
      s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
      b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
      b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
      b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
      b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
    }
    intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                as_uint((b0 + b1) + (b2 + b3)));
  }
#endif  // GDN_PF
#ifdef GDN_LINE_SWAP
  __global float* so0 = Sout + ((size_t)h * 128 + (j & ~1)) * 128 + 8 * hf;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float8 lo = (float8)(s[16 * q], s[16 * q + 1], s[16 * q + 2], s[16 * q + 3], s[16 * q + 4], s[16 * q + 5],
                               s[16 * q + 6], s[16 * q + 7]);
    const float8 hi = (float8)(s[16 * q + 8], s[16 * q + 9], s[16 * q + 10], s[16 * q + 11], s[16 * q + 12],
                               s[16 * q + 13], s[16 * q + 14], s[16 * q + 15]);
    const float8 r = intel_sub_group_shuffle_xor(bitselect(hi, lo, hm), 1);
    vstore8(bitselect(lo, r, hm), 0, so0 + 16 * q);
    vstore8(bitselect(r, hi, hm), 0, so0 + 128 + 16 * q);
  }
#else
  __global float* so = Sout + ((size_t)h * 128 + j) * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16)
    vstore16((float16)(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5], s[i + 6], s[i + 7], s[i + 8], s[i + 9],
                       s[i + 10], s[i + 11], s[i + 12], s[i + 13], s[i + 14], s[i + 15]), i / 16, so);
#endif
#ifdef GNORM_EPI
  // -DGNORM_EPI (ARC_GDN_NORM_EPI=1, one generated token, 2026-12-07; Phase 2 item 3 step 3, the gated norm in the
  // recurrence's epilogue): gated_norm_quant run here, one launch fewer a DeltaNet layer. The local size is 64 (the
  // host's), so 4 work-groups write a 256-value superblock of o; each counts in on gcnt[superblock] after its values
  // are written (a device-scope release before, an acquire after), and the last to
  // arrive runs the superblock's norm and quantization, then sets the count back to 0. No work-group waits for another.
  // Work-items 0-15 play gated_norm_quant's 16 lanes (lane L: values 16 L .. 16 L + 15) with its expressions in its
  // order; its shuffles become local memory (the xor butterfly sums each lane's own value first, as `ss += shuffle`;
  // the maxima are exact), so on 8- and 16-lane GPUs alike the int8 rows, scales and sums are meant to be its own bit
  // for bit. Row 0 only, as its wide-rows launch for one token (engine.h wide_rows: grid (256, T)); gM the rows'
  // stride. -DH8F: its f32 copy for H8 as well; -DQ2_AQ (two int8 passes, Qwen4's precise mode): the residual's pass
  // as well. Not H8's rows (gated_norm_h8r: the host's rule)
  {
    const int li = get_local_id(0), L = li & 15, sbk = get_group_id(0) * 64 / 256, K = nv * 128;
    // (every sub-group releases its own values to the device, then the barrier. Work-item 0's release alone, below,
    //  need not cover the other hardware threads' writes: on an A770 Inkling's merge of this form read parts not yet
    //  there and its text changed from run to run; #125, 2026-12-12)
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);  // (this work-group's o values written)
    if (li == 0) {
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
      gn_last = atomic_inc(&gcnt[sbk]) == 256 / 64 - 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (gn_last) {
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
      const int base = sbk * 256 + 16 * L, d0 = (16 * L) & 127;
      float v[16];
      float ss = 0.0f;
      __global volatile const float* op = (__global volatile const float*)o + base;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = op[i];
        ss += v[i] * v[i];
      }
      if (li < 16) gn_t[0][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[0][L] + gn_t[0][L ^ 1];
      if (li < 16) gn_t[1][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[1][L] + gn_t[1][L ^ 2];
      if (li < 16) gn_t[2][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[2][L] + gn_t[2][L ^ 4];
      const float r = rsqrt(ss / 128.0f + geps);
      const float16 wa = vload16(0, gw + d0), za = vload16(0, gz + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7, wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7, za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GNE_GATE(zv[i]);
      // (quant_store16 for lane L, row 0)
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
      if (li < 16) gn_t[0][L] = amax;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (act32) {
        amax = fmax(amax, gn_t[0][L ^ 1]);
      } else {
        amax = gn_t[0][0];
        for (int l = 1; l < 16; ++l) amax = fmax(amax, gn_t[0][l]);
      }
      // (the residual in the same loop as the int8 values, as quant_store16)
#ifdef Q2_AQ
      float res[16];  // (two passes: what the int8 values miss)
      float rmax = 0.0f;
#endif
      if (li < 16) {
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        int sum = 0;
        uint pk[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int q = convert_int_rte(v[i] * inv);
          sum += q;
          pk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
#ifdef Q2_AQ
          // (an fma: what -cl-mad-enable made of quant_store16's v - q * s inside gated_norm_quant on the 125H's
          //  driver, 32.0.101.9175; the same line written as quant_store16 compiled otherwise here. Another driver may
          //  contract it otherwise: the precise mode's check, ARC_GDN_NORM_EPI on against off, bit for bit)
          res[i] = fma(-(float)q, amax / 127.0f, v[i]);
#endif
        }
        vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)sbk * 256 + 16 * L));
#ifdef H8F  // (quant_store16's f32 copy for H8, H8F bytes further on)
        vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]),
                 0, (__global float*)(aq + H8F) + (size_t)sbk * 256 + 16 * L);
#endif
        absum[((size_t)sbk * 16 + L) * gM] = (ushort)(short)sum;
        if (act32) {
          if ((L & 1) == 0) asc[((size_t)sbk * 8 + L / 2) * gM] = amax / 127.0f;
        } else if (L == 0) {
          asc[(size_t)sbk * gM] = amax / 127.0f;
        }
#ifdef Q2_AQ
#pragma unroll
        for (int i = 0; i < 16; ++i) rmax = fmax(rmax, fabs(res[i]));
        gn_t[1][L] = rmax;
#endif
        if (li == 0) gcnt[sbk] = 0;
      }
#ifdef Q2_AQ
      // the residual rounded the same way, Q2_AQ bytes / Q2_SC floats / Q2_AB shorts further on (its maxima as above)
      barrier(CLK_LOCAL_MEM_FENCE);
      if (li < 16) {
        if (act32) {
          rmax = fmax(rmax, gn_t[1][L ^ 1]);
        } else {
          rmax = gn_t[1][0];
          for (int l = 1; l < 16; ++l) rmax = fmax(rmax, gn_t[1][l]);
        }
        const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        int rsum = 0;
        uint rk[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int q = convert_int_rte(res[i] * rinv);
          rsum += q;
          rk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
        }
        vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(aq + Q2_AQ + (size_t)sbk * 256 + 16 * L));
        absum[Q2_AB + ((size_t)sbk * 16 + L) * gM] = (ushort)(short)rsum;
        if (act32) {
          if ((L & 1) == 0) asc[Q2_SC + ((size_t)sbk * 8 + L / 2) * gM] = rmax / 127.0f;
        } else if (L == 0) {
          asc[Q2_SC + (size_t)sbk * gM] = rmax / 127.0f;
        }
      }
#endif
    }
  }
#endif
}
#undef GW
#undef GDN_DECAY
#undef GDN_BETA

// y = rmsnorm_head(o) * w * silu(z) per 128-dim head, quantized (K = nv*128). grid (256, M).
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef GATE_SIGMOID  // (Qwen3.8 Flash Next: the DeltaNet output gate is a sigmoid)
#define GDN_GATE(z) (1.0f / (1.0f + exp(-(z))))
#else
#define GDN_GATE(z) silu(z)
#endif
__kernel void gated_norm_quant(__global const float* o, __global const float* z, __global const float* w, int K,
                               int M, int M_valid, float eps, __global char* aq, __global float* asc,
                               __global ushort* absum, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  // (superblocks over every sub-group of the grid: grid (256, M) is one work-group per row as before; a 1-8 token
  //  pass may launch several along dim 0 (zero/engine.h wide_rows), the same arithmetic per superblock)
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, d0 = (16 * lane) & 127;
    float v[16];
    if (valid) {  // (the row flag tested once, vector loads; the same arithmetic. `valid` is the work-group's)
      const float16 oa = vload16(0, o + (size_t)m * K + base);
      const float ov[16] = {oa.s0, oa.s1, oa.s2, oa.s3, oa.s4, oa.s5, oa.s6, oa.s7, oa.s8, oa.s9, oa.sa, oa.sb, oa.sc, oa.sd, oa.se, oa.sf};
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = ov[i];
        ss += v[i] * v[i];
      }
      ss += intel_sub_group_shuffle_xor(ss, 1);
      ss += intel_sub_group_shuffle_xor(ss, 2);
      ss += intel_sub_group_shuffle_xor(ss, 4);
      const float r = rsqrt(ss / 128.0f + eps);
      const float16 wa = vload16(0, w + d0), za = vload16(0, z + (size_t)m * K + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7, wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7, za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GDN_GATE(zv[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
#ifdef H8NORM
// ---- gated_norm_quant and h8.cl's h8r_act in one kernel (ARC_H8_OUT, on by default on discrete 8-lane cards; zero/engine_h8.h h8_out_kernel; the A770
// plan's H8 passes): gated_norm_quant's values and int8 rows unchanged, the f32 values to local memory instead of the
// H8F copy, then the row rotated there (h8n_rotate), as rmsnorm_h8r does for the norm: h8_aq_ / h8_asc_ bit for bit
// h8r_act's from that copy, without the copy's write and read and h8_act's launch. grid (256, M), local (256, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gated_norm_h8r(__global const float* o, __global const float* z, __global const float* w, int K,
                             int M, int M_valid, float eps, __global char* aq, __global float* asc,
                             __global ushort* absum, int act32, __global uint* restrict aqh, __global float* restrict asch) {
  __local float rowv[H8N_K];
  __local float red[16];
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  for (int s = get_sub_group_id(); s < K / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, d0 = (16 * lane) & 127;
    float v[16];
    if (valid) {  // (gated_norm_quant's arithmetic, unchanged)
      const float16 oa = vload16(0, o + (size_t)m * K + base);
      const float ov[16] = {oa.s0, oa.s1, oa.s2, oa.s3, oa.s4, oa.s5, oa.s6, oa.s7, oa.s8, oa.s9, oa.sa, oa.sb, oa.sc, oa.sd, oa.se, oa.sf};
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = ov[i];
        ss += v[i] * v[i];
      }
      ss += intel_sub_group_shuffle_xor(ss, 1);
      ss += intel_sub_group_shuffle_xor(ss, 2);
      ss += intel_sub_group_shuffle_xor(ss, 4);
      const float r = rsqrt(ss / 128.0f + eps);
      const float16 wa = vload16(0, w + d0), za = vload16(0, z + (size_t)m * K + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7, wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7, za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GDN_GATE(zv[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#pragma unroll
    for (int i = 0; i < 16; ++i) rowv[base + i] = v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  h8n_rotate(rowv, red, K, m, aqh, asch);
}
#endif  // H8NORM

// A buffer's 32-bit words zeroed (zfill_w) or copied (wcopy_w), n of them from word offsets: the kernels that stand in
// for clEnqueueFillBuffer / clEnqueueCopyBuffer inside a step, which cut the immediate list and, for a fill, wait on
// the host (docs/design-step-waits.md step 1). The same words written: bit for bit. One work-item a word, launched
// with an explicit local size of 256 (Engine::zero_k / copy_k), bounds-checked, no local memory
__kernel void zfill_w(__global uint* b, ulong off, ulong n) {
  const ulong i = get_global_id(0);
  if (i < n) b[off + i] = 0u;
}
__kernel void wcopy_w(__global const uint* s, ulong so, __global uint* d, ulong doff, ulong n) {
  const ulong i = get_global_id(0);
  if (i < n) d[doff + i] = s[so + i];
}

// A generated token's logits compacted for the host's sampler (docs/design-step-waits.md step 5, Engine::
// compact_logits). Grid (G x 256, rows), an explicit local size of 256 (the local reductions are laid out for it).
// lg_max: group g of row r takes the max of its chunk [g chunk, (g+1) chunk) and whether it holds a NaN, into part;
// group 0 zeroes the row's count and histogram. lg_hist: R = the row's max from the parts; the logits within 64 of it
// counted in 256 buckets of a quarter, bucket (uint)((R - v) * 4). lg_compact: delta = the smallest bucket edge e / 4
// whose buckets below hold at least `need` logits, at most dmax (need 0: dmax); cut = R - delta; every logit >= cut
// appended as (token, bits) at a slot from the row's counter (any order: the host sorts), slots slot-major so that the
// first n of every row are one read; past cap only counted (the host then reads the row); and the logits of the
// n_extra tokens in extra gathered. The host checks its sampler's conditions against the cut it reads, so the cut's
// choice decides only how often the compacted row is enough, never a token. With use_mask, the tokens whose bit is
// set in mask (the ones the sampler may change: their raw logits are gathered) count neither in R nor in the
// histogram, so a penalty on the most likely token doesn't move the cut; they are still appended when >= cut.
// out: [rows][4] count, cut, NaN, R; [rows][n_extra]; the pairs. hist: [rows][256].
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_max(__global const float* lg, uint V, uint ld, uint chunk, __global uint* part, __global uint* out,
            __global uint* hist, __global const uint* mask, uint use_mask) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local float m[256];
  __local uint nn[256];
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  float mx = -INFINITY;
  uint nan = 0;
  for (uint i = lo + l; i < hi; i += 256) {
    const float v = lg[(ulong)r * ld + i];
    nan |= (as_uint(v) & 0x7fffffffu) > 0x7f800000u ? 1u : 0u;
    const uint p = use_mask ? (mask[i >> 5] >> (i & 31)) & 1u : 0u;  // (a token the sampler may change: not in R)
    mx = !p && v > mx ? v : mx;
  }
  m[l] = mx;
  nn[l] = nan;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = 128; s > 0; s >>= 1) {
    if (l < s) {
      m[l] = m[l + s] > m[l] ? m[l + s] : m[l];
      nn[l] |= nn[l + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) {
    part[((ulong)r * G + g) * 2] = as_uint(m[0]);
    part[((ulong)r * G + g) * 2 + 1] = nn[0];
    if (g == 0) out[(ulong)r * 4] = 0u;
  }
  if (g == 0) hist[(ulong)r * 256 + l] = 0u;
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_hist(__global const float* lg, uint V, uint ld, uint chunk, __global const uint* part, __global uint* hist,
             __global const uint* mask, uint use_mask) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local uint lh[256];
  __local float R_s;
  lh[l] = 0u;
  if (l == 0) {
    float R = -INFINITY;
    for (uint j = 0; j < G; ++j) {
      const float v = as_float(part[((ulong)r * G + j) * 2]);
      R = v > R ? v : R;
    }
    R_s = R;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float R = R_s;
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  for (uint i = lo + l; i < hi; i += 256) {
    const float d = (R - lg[(ulong)r * ld + i]) * 4.0f;  // (NaN, an infinite R or logit: not < 256, not counted)
    const uint p = use_mask ? (mask[i >> 5] >> (i & 31)) & 1u : 0u;
    if (!p && d < 256.0f) atomic_inc(&lh[(uint)d]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lh[l]) atomic_add(&hist[(ulong)r * 256 + l], lh[l]);
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_compact(__global const float* lg, uint V, uint ld, uint chunk, __global const uint* part,
                __global const uint* hist, uint need, float dmax, __global const int* extra, uint n_extra,
                __global uint* out, uint rows, uint cap) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local float R_s, d_s;
  __local uint nan_s;
  if (l == 0) {
    float R = -INFINITY;
    uint nan = 0;
    for (uint j = 0; j < G; ++j) {
      const float v = as_float(part[((ulong)r * G + j) * 2]);
      R = v > R ? v : R;
      nan |= part[((ulong)r * G + j) * 2 + 1];
    }
    float delta = dmax;
    if (need) {
      uint cum = 0;
      for (uint b = 0; b < 256; ++b) {
        cum += hist[(ulong)r * 256 + b];
        if (cum >= need) {
          delta = min(dmax, (float)(b + 1) * 0.25f);
          break;
        }
      }
    }
    R_s = R;
    d_s = delta;
    nan_s = nan;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float R = R_s, cut = R - d_s;
  if (g == 0 && l == 0) {
    out[(ulong)r * 4 + 1] = as_uint(cut);
    out[(ulong)r * 4 + 2] = nan_s;
    out[(ulong)r * 4 + 3] = as_uint(R);
  }
  const ulong P0 = (ulong)rows * 4 + (ulong)rows * n_extra;
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  for (uint i = lo + l; i < hi; i += 256) {
    const float v = lg[(ulong)r * ld + i];
    if (v >= cut) {
      const uint s = atomic_inc(&out[(ulong)r * 4]);
      if (s < cap) {
        out[P0 + ((ulong)s * rows + r) * 2] = i;
        out[P0 + ((ulong)s * rows + r) * 2 + 1] = as_uint(v);
      }
    }
  }
  for (uint e = g * 256 + l; e < n_extra; e += G * 256)
    out[(ulong)rows * 4 + (ulong)r * n_extra + e] = as_uint(lg[(ulong)r * ld + (uint)extra[e]]);
}


