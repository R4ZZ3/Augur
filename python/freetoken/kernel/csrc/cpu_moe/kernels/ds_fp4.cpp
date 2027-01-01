#include <type_traits>
#include <vector>

#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ----------------------- DeepSeek-V4 ds_fp4 (W4A8) ---------------------------
// Row-major e2m1 (2/byte, low nibble first) + e8m0 per-32 block scale, no global
// (w = E2M1[code] * 2^(e8m0-127)); activations are FP8-e4m3 round-tripped (per-128
// block, ue8m0 scale) before each GEMM. Matches kernel/triton/dsv4 (fused_moe +
// fp8_linear): silu(clamp(gate,max=lim)) * clamp(up,-lim,lim), router weight on the
// down output.

// Activations are pre-deinterleaved to fp32 (xe[m]=x[2m], xo[m]=x[2m+1]) once per
// token/route and reused across all output rows. This drops the hot dot to one
// vpmovzxbd + two vpermps per 32 weights (1.5 shuffle ops / 16 vs 4 for a bf16,
// dup-permute, per-element gather), so the row-major fp4 GEMV stops being port-5
// bound and approaches the bf16 memory-bandwidth ceiling.
using dsdot_fn = float (*)(const uint8_t*, const uint8_t*, const float*, const float*, int,
                           const float*, const float*);

float dot_dsfp4_scalar(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  float acc = 0.0f;
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const float sc = e8m0[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 16;  // 16 bytes = 32 codes
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    float bsum = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = pk[j];
      bsum += e2m1[byte & 0xF] * xeb[j];   // low nibble  -> even-K activation
      bsum += e2m1[byte >> 4] * xob[j];    // high nibble -> odd-K activation
    }
    acc += sc * bsum;
  }
  return acc;
}

#if CPU_MOE_X86
// One 32-block: 16 bytes -> 16 low + 16 high nibble values via two vpermps, times
// the pre-split even/odd fp32 activations, folded by the per-32 e8m0 scale.
CPU_MOE_TARGET("avx512f")
inline __m512 dsfp4_blk(const uint8_t* pk, const float* xeb, const float* xob, __m512 lut,
                        __m512i loma, float sc) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(xeb), _mm512_mul_ps(vhi, _mm512_loadu_ps(xob)));
  return _mm512_mul_ps(prod, _mm512_set1_ps(sc));
}

CPU_MOE_TARGET("avx512f")
float dot_dsfp4_avx512(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  const int nb = K / 32;  // 16 packed bytes + one e8m0 scale per block
  int b = 0;
  for (; b + 2 <= nb; b += 2) {  // two independent accumulators hide FMA latency
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
    acc1 = _mm512_add_ps(acc1, dsfp4_blk(packed + (size_t)(b + 1) * 16, xe + (size_t)(b + 1) * 16,
                                         xo + (size_t)(b + 1) * 16, lut, loma, e8m0[scale[b + 1]]));
  }
  for (; b < nb; ++b)
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// 4-row tiled AVX-512 dot: loads xe/xo once across 4 contiguous rows and prefetches 4 rows ahead.
// Keeps identical even/odd accumulator grouping per row -> bit-exact with dot_dsfp4_avx512.
CPU_MOE_TARGET("avx512f")
inline void dsfp4_blk_acc(const uint8_t* pk, float sc, __m512 vxeb, __m512 vxob,
                          __m512 lut, __m512i loma, __m512& acc) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, vxeb, _mm512_mul_ps(vhi, vxob));
  acc = _mm512_fmadd_ps(prod, _mm512_set1_ps(sc), acc);
}

CPU_MOE_TARGET("avx512f")
inline void dsfp4_blk_x4(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                         float s0, float s1, float s2, float s3,
                         __m512 vxeb, __m512 vxob, __m512 lut, __m512i loma,
                         __m512& a0, __m512& a1, __m512& a2, __m512& a3) {
  dsfp4_blk_acc(p0, s0, vxeb, vxob, lut, loma, a0);
  dsfp4_blk_acc(p1, s1, vxeb, vxob, lut, loma, a1);
  dsfp4_blk_acc(p2, s2, vxeb, vxob, lut, loma, a2);
  dsfp4_blk_acc(p3, s3, vxeb, vxob, lut, loma, a3);
}

CPU_MOE_TARGET("avx512f")
void dot4_dsfp4_avx512(const uint8_t* packed, const uint8_t* scale, size_t row_p, size_t row_s,
                       const float* xe, const float* xo, int K, const float* e2m1, const float* e8m0,
                       bool do_prefetch, float out4[4]) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
  __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
  const uint8_t* p0 = packed;
  const uint8_t* p1 = packed + row_p;
  const uint8_t* p2 = packed + 2 * row_p;
  const uint8_t* p3 = packed + 3 * row_p;
  const uint8_t* s0 = scale;
  const uint8_t* s1 = scale + row_s;
  const uint8_t* s2 = scale + 2 * row_s;
  const uint8_t* s3 = scale + 3 * row_s;
  const int nb = K / 32;
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    const size_t off = (size_t)b * 16;
    if (do_prefetch && (b & 3) == 0) {
      const uint8_t* pf = p0 + 4 * row_p + off;
      _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 2 * row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 3 * row_p), _MM_HINT_T0);
    }
    const __m512 vxeb0 = _mm512_loadu_ps(xe + off);
    const __m512 vxob0 = _mm512_loadu_ps(xo + off);
    dsfp4_blk_x4(p0 + off, p1 + off, p2 + off, p3 + off,
                 e8m0[s0[b]], e8m0[s1[b]], e8m0[s2[b]], e8m0[s3[b]],
                 vxeb0, vxob0, lut, loma, a0, a1, a2, a3);
    const size_t off1 = off + 16;
    const __m512 vxeb1 = _mm512_loadu_ps(xe + off1);
    const __m512 vxob1 = _mm512_loadu_ps(xo + off1);
    dsfp4_blk_x4(p0 + off1, p1 + off1, p2 + off1, p3 + off1,
                 e8m0[s0[b + 1]], e8m0[s1[b + 1]], e8m0[s2[b + 1]], e8m0[s3[b + 1]],
                 vxeb1, vxob1, lut, loma, b0, b1, b2, b3);
  }
  for (; b < nb; ++b) {
    const size_t off = (size_t)b * 16;
    const __m512 vxeb = _mm512_loadu_ps(xe + off);
    const __m512 vxob = _mm512_loadu_ps(xo + off);
    dsfp4_blk_x4(p0 + off, p1 + off, p2 + off, p3 + off,
                 e8m0[s0[b]], e8m0[s1[b]], e8m0[s2[b]], e8m0[s3[b]],
                 vxeb, vxob, lut, loma, a0, a1, a2, a3);
  }
  out4[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
  out4[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
  out4[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
  out4[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

// Multi-token AVX-512 dot: decodes each 32-element MXFP4 weight block ONCE and multiplies against
// M colliding tokens (M in {2, 3, 4}, e.g. R=4 MTP verify). Preserves identical even/odd block
// accumulator grouping per token -> bit-exact with dot_dsfp4_avx512 / dot4_dsfp4_avx512.
template <int M>
CPU_MOE_TARGET("avx512f")
void dot_dsfp4_multi_avx512(const uint8_t* packed, const uint8_t* scale, size_t row_p,
                            const float* const xe[M], const float* const xo[M], int K,
                            const float* e2m1, const float* e8m0, bool do_prefetch, float out[M]) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 a[M], b[M];
  for (int m = 0; m < M; ++m) {
    a[m] = _mm512_setzero_ps();
    b[m] = _mm512_setzero_ps();
  }
  const int nb = K / 32;
  int blk = 0;
  for (; blk + 2 <= nb; blk += 2) {
    const size_t off0 = (size_t)blk * 16;
    if (do_prefetch && (blk & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(packed + 4 * row_p + off0), _MM_HINT_T0);
    }
    {
      const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + off0)));
      const __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
      const __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
      const __m512 sc = _mm512_set1_ps(e8m0[scale[blk]]);
      for (int m = 0; m < M; ++m) {
        const __m512 vxeb = _mm512_loadu_ps(xe[m] + off0);
        const __m512 vxob = _mm512_loadu_ps(xo[m] + off0);
        const __m512 prod = _mm512_fmadd_ps(vlo, vxeb, _mm512_mul_ps(vhi, vxob));
        a[m] = _mm512_fmadd_ps(prod, sc, a[m]);
      }
    }
    const size_t off1 = off0 + 16;
    {
      const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + off1)));
      const __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
      const __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
      const __m512 sc = _mm512_set1_ps(e8m0[scale[blk + 1]]);
      for (int m = 0; m < M; ++m) {
        const __m512 vxeb = _mm512_loadu_ps(xe[m] + off1);
        const __m512 vxob = _mm512_loadu_ps(xo[m] + off1);
        const __m512 prod = _mm512_fmadd_ps(vlo, vxeb, _mm512_mul_ps(vhi, vxob));
        b[m] = _mm512_fmadd_ps(prod, sc, b[m]);
      }
    }
  }
  for (; blk < nb; ++blk) {
    const size_t off = (size_t)blk * 16;
    const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + off)));
    const __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
    const __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
    const __m512 sc = _mm512_set1_ps(e8m0[scale[blk]]);
    for (int m = 0; m < M; ++m) {
      const __m512 vxeb = _mm512_loadu_ps(xe[m] + off);
      const __m512 vxob = _mm512_loadu_ps(xo[m] + off);
      const __m512 prod = _mm512_fmadd_ps(vlo, vxeb, _mm512_mul_ps(vhi, vxob));
      a[m] = _mm512_fmadd_ps(prod, sc, a[m]);
    }
  }
  for (int m = 0; m < M; ++m) {
    out[m] = _mm512_reduce_add_ps(_mm512_add_ps(a[m], b[m]));
  }
}

// 2-row tiled multi-token AVX-512 dot: decodes each 32-element MXFP4 weight block ONCE per row
// across M colliding tokens (M in {2, 3, 4}, e.g. R=4 MTP verify) while loading xe[m]/xo[m]
// once across 2 contiguous output rows. Preserves identical pair-sum, scale FMA, and separate
// even/odd block accumulators (a, b) per (row, token) -> bit-exact batching invariance with
// dot_dsfp4_avx512 / dot4_dsfp4_avx512 across M=1,2,3,4 even under extreme cancellation.
template <int M>
CPU_MOE_TARGET("avx512f")
void dot2_dsfp4_multi_avx512(const uint8_t* packed, const uint8_t* scale, size_t row_p, size_t row_s,
                             const float* const xe[M], const float* const xo[M], int K,
                             const float* e2m1, const float* e8m0, bool do_prefetch,
                             float out0[M], float out1[M]) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 a0[M], b0[M], a1[M], b1[M];
  for (int m = 0; m < M; ++m) {
    a0[m] = _mm512_setzero_ps();
    b0[m] = _mm512_setzero_ps();
    a1[m] = _mm512_setzero_ps();
    b1[m] = _mm512_setzero_ps();
  }
  const uint8_t* p0 = packed;
  const uint8_t* p1 = packed + row_p;
  const uint8_t* s0 = scale;
  const uint8_t* s1 = scale + row_s;
  const int nb = K / 32;
  int blk = 0;
  for (; blk + 2 <= nb; blk += 2) {
    const size_t off0 = (size_t)blk * 16;
    if (do_prefetch && (blk & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(p0 + 4 * row_p + off0), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(p1 + 4 * row_p + off0), _MM_HINT_T0);
    }
    {
      const __m512i wi0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + off0)));
      const __m512 vlo0 = _mm512_permutexvar_ps(_mm512_and_si512(wi0, loma), lut);
      const __m512 vhi0 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi0, 4), loma), lut);
      const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk]]);
      const __m512i wi1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + off0)));
      const __m512 vlo1 = _mm512_permutexvar_ps(_mm512_and_si512(wi1, loma), lut);
      const __m512 vhi1 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi1, 4), loma), lut);
      const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk]]);
      for (int m = 0; m < M; ++m) {
        const __m512 vxeb = _mm512_loadu_ps(xe[m] + off0);
        const __m512 vxob = _mm512_loadu_ps(xo[m] + off0);
        a0[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo0, vxeb, _mm512_mul_ps(vhi0, vxob)), sc0, a0[m]);
        a1[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo1, vxeb, _mm512_mul_ps(vhi1, vxob)), sc1, a1[m]);
      }
    }
    const size_t off1 = off0 + 16;
    {
      const __m512i wi0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + off1)));
      const __m512 vlo0 = _mm512_permutexvar_ps(_mm512_and_si512(wi0, loma), lut);
      const __m512 vhi0 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi0, 4), loma), lut);
      const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk + 1]]);
      const __m512i wi1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + off1)));
      const __m512 vlo1 = _mm512_permutexvar_ps(_mm512_and_si512(wi1, loma), lut);
      const __m512 vhi1 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi1, 4), loma), lut);
      const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk + 1]]);
      for (int m = 0; m < M; ++m) {
        const __m512 vxeb = _mm512_loadu_ps(xe[m] + off1);
        const __m512 vxob = _mm512_loadu_ps(xo[m] + off1);
        b0[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo0, vxeb, _mm512_mul_ps(vhi0, vxob)), sc0, b0[m]);
        b1[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo1, vxeb, _mm512_mul_ps(vhi1, vxob)), sc1, b1[m]);
      }
    }
  }
  for (; blk < nb; ++blk) {
    const size_t off = (size_t)blk * 16;
    const __m512i wi0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + off)));
    const __m512 vlo0 = _mm512_permutexvar_ps(_mm512_and_si512(wi0, loma), lut);
    const __m512 vhi0 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi0, 4), loma), lut);
    const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk]]);
    const __m512i wi1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + off)));
    const __m512 vlo1 = _mm512_permutexvar_ps(_mm512_and_si512(wi1, loma), lut);
    const __m512 vhi1 = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi1, 4), loma), lut);
    const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk]]);
    for (int m = 0; m < M; ++m) {
      const __m512 vxeb = _mm512_loadu_ps(xe[m] + off);
      const __m512 vxob = _mm512_loadu_ps(xo[m] + off);
      a0[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo0, vxeb, _mm512_mul_ps(vhi0, vxob)), sc0, a0[m]);
      a1[m] = _mm512_fmadd_ps(_mm512_fmadd_ps(vlo1, vxeb, _mm512_mul_ps(vhi1, vxob)), sc1, a1[m]);
    }
  }
  for (int m = 0; m < M; ++m) {
    out0[m] = _mm512_reduce_add_ps(_mm512_add_ps(a0[m], b0[m]));
    out1[m] = _mm512_reduce_add_ps(_mm512_add_ps(a1[m], b1[m]));
  }
}

#ifdef CPU_MOE_HAS_AVX512BF16
// Exact BF16 bit patterns for all 16 E2M1 codes (every E2M1 value is exact in BF16).
alignas(64) static constexpr uint16_t kE2M1Bf16Lut[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
};

CPU_MOE_TARGET("avx512bf16,avx512bw,avx512f")
inline __m512bh load_bh_ds(const bf16_t* p) {
  __m512i raw = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
  __m512bh out;
  std::memcpy(&out, &raw, sizeof(out));
  return out;
}

// Decode 16 packed bytes (32 E2M1 codes, low nibble = even K, high nibble = odd K) directly into
// 32 contiguous BF16 values [w0..w31] matching contiguous bf16_t activations x[0..31].
CPU_MOE_TARGET("avx512bf16,avx512bw,avx512f")
inline __m512bh decode_e2m1_32_bf16(const uint8_t* pk, __m512i lut_bf16, __m128i mask0f) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pk));
  const __m128i lo = _mm_and_si128(raw, mask0f);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
  const __m128i i0 = _mm_unpacklo_epi8(lo, hi);
  const __m128i i1 = _mm_unpackhi_epi8(lo, hi);
  const __m256i idx8 = _mm256_inserti128_si256(_mm256_castsi128_si256(i0), i1, 1);
  const __m512i w16 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(idx8), lut_bf16);
  __m512bh w_bh;
  std::memcpy(&w_bh, &w16, sizeof(w_bh));
  return w_bh;
}

CPU_MOE_TARGET("avx512bf16,avx512bw,avx512f")
float dot_dsfp4_avx512bf16(const uint8_t* packed, const uint8_t* scale, const bf16_t* x, int K,
                           const float* e8m0) {
  const __m512i lut_bf16 = _mm512_loadu_si512(reinterpret_cast<const void*>(kE2M1Bf16Lut));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m512 zero = _mm512_setzero_ps();
  __m512 acc0 = zero, acc1 = zero;
  const int nb = K / 32;
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    const __m512bh w0 = decode_e2m1_32_bf16(packed + (size_t)b * 16, lut_bf16, mask0f);
    const __m512 prod0 = _mm512_dpbf16_ps(zero, w0, load_bh_ds(x + (size_t)b * 32));
    acc0 = _mm512_fmadd_ps(prod0, _mm512_set1_ps(e8m0[scale[b]]), acc0);
    const __m512bh w1 = decode_e2m1_32_bf16(packed + (size_t)(b + 1) * 16, lut_bf16, mask0f);
    const __m512 prod1 = _mm512_dpbf16_ps(zero, w1, load_bh_ds(x + (size_t)(b + 1) * 32));
    acc1 = _mm512_fmadd_ps(prod1, _mm512_set1_ps(e8m0[scale[b + 1]]), acc1);
  }
  for (; b < nb; ++b) {
    const __m512bh w = decode_e2m1_32_bf16(packed + (size_t)b * 16, lut_bf16, mask0f);
    const __m512 prod = _mm512_dpbf16_ps(zero, w, load_bh_ds(x + (size_t)b * 32));
    acc0 = _mm512_fmadd_ps(prod, _mm512_set1_ps(e8m0[scale[b]]), acc0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

CPU_MOE_TARGET("avx512bf16,avx512bw,avx512f")
void dot4_dsfp4_avx512bf16(const uint8_t* packed, const uint8_t* scale, size_t row_p, size_t row_s,
                           const bf16_t* x, int K, const float* e8m0, bool do_prefetch, float out4[4]) {
  const __m512i lut_bf16 = _mm512_loadu_si512(reinterpret_cast<const void*>(kE2M1Bf16Lut));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m512 zero = _mm512_setzero_ps();
  __m512 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  __m512 b0 = zero, b1 = zero, b2 = zero, b3 = zero;
  const uint8_t* p0 = packed;
  const uint8_t* p1 = packed + row_p;
  const uint8_t* p2 = packed + 2 * row_p;
  const uint8_t* p3 = packed + 3 * row_p;
  const uint8_t* s0 = scale;
  const uint8_t* s1 = scale + row_s;
  const uint8_t* s2 = scale + 2 * row_s;
  const uint8_t* s3 = scale + 3 * row_s;
  const int nb = K / 32;
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    const size_t off0 = (size_t)b * 16;
    if (do_prefetch && (b & 3) == 0) {
      const uint8_t* pf = p0 + 4 * row_p + off0;
      _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 2 * row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 3 * row_p), _MM_HINT_T0);
    }
    const __m512bh x0 = load_bh_ds(x + (size_t)b * 32);
    a0 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p0 + off0, lut_bf16, mask0f), x0),
                         _mm512_set1_ps(e8m0[s0[b]]), a0);
    a1 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p1 + off0, lut_bf16, mask0f), x0),
                         _mm512_set1_ps(e8m0[s1[b]]), a1);
    a2 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p2 + off0, lut_bf16, mask0f), x0),
                         _mm512_set1_ps(e8m0[s2[b]]), a2);
    a3 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p3 + off0, lut_bf16, mask0f), x0),
                         _mm512_set1_ps(e8m0[s3[b]]), a3);
    const size_t off1 = off0 + 16;
    const __m512bh x1 = load_bh_ds(x + (size_t)(b + 1) * 32);
    b0 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p0 + off1, lut_bf16, mask0f), x1),
                         _mm512_set1_ps(e8m0[s0[b + 1]]), b0);
    b1 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p1 + off1, lut_bf16, mask0f), x1),
                         _mm512_set1_ps(e8m0[s1[b + 1]]), b1);
    b2 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p2 + off1, lut_bf16, mask0f), x1),
                         _mm512_set1_ps(e8m0[s2[b + 1]]), b2);
    b3 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p3 + off1, lut_bf16, mask0f), x1),
                         _mm512_set1_ps(e8m0[s3[b + 1]]), b3);
  }
  for (; b < nb; ++b) {
    const size_t off = (size_t)b * 16;
    const __m512bh xb = load_bh_ds(x + (size_t)b * 32);
    a0 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p0 + off, lut_bf16, mask0f), xb),
                         _mm512_set1_ps(e8m0[s0[b]]), a0);
    a1 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p1 + off, lut_bf16, mask0f), xb),
                         _mm512_set1_ps(e8m0[s1[b]]), a1);
    a2 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p2 + off, lut_bf16, mask0f), xb),
                         _mm512_set1_ps(e8m0[s2[b]]), a2);
    a3 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, decode_e2m1_32_bf16(p3 + off, lut_bf16, mask0f), xb),
                         _mm512_set1_ps(e8m0[s3[b]]), a3);
  }
  out4[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
  out4[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
  out4[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
  out4[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

template <int M>
CPU_MOE_TARGET("avx512bf16,avx512bw,avx512f")
void dot2_dsfp4_multi_avx512bf16(const uint8_t* packed, const uint8_t* scale, size_t row_p, size_t row_s,
                                 const bf16_t* const xs[M], int K, const float* e8m0, bool do_prefetch,
                                 float out0[M], float out1[M]) {
  const __m512i lut_bf16 = _mm512_loadu_si512(reinterpret_cast<const void*>(kE2M1Bf16Lut));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m512 zero = _mm512_setzero_ps();
  __m512 a0[M], b0[M], a1[M], b1[M];
  for (int m = 0; m < M; ++m) {
    a0[m] = zero;
    b0[m] = zero;
    a1[m] = zero;
    b1[m] = zero;
  }
  const uint8_t* p0 = packed;
  const uint8_t* p1 = packed + row_p;
  const uint8_t* s0 = scale;
  const uint8_t* s1 = scale + row_s;
  const int nb = K / 32;
  int blk = 0;
  for (; blk + 2 <= nb; blk += 2) {
    const size_t off0 = (size_t)blk * 16;
    if (do_prefetch && (blk & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(p0 + 4 * row_p + off0), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(p1 + 4 * row_p + off0), _MM_HINT_T0);
    }
    {
      const __m512bh w0 = decode_e2m1_32_bf16(p0 + off0, lut_bf16, mask0f);
      const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk]]);
      const __m512bh w1 = decode_e2m1_32_bf16(p1 + off0, lut_bf16, mask0f);
      const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk]]);
      const size_t xoff = (size_t)blk * 32;
      for (int m = 0; m < M; ++m) {
        const __m512bh xm = load_bh_ds(xs[m] + xoff);
        a0[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w0, xm), sc0, a0[m]);
        a1[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w1, xm), sc1, a1[m]);
      }
    }
    const size_t off1 = off0 + 16;
    {
      const __m512bh w0 = decode_e2m1_32_bf16(p0 + off1, lut_bf16, mask0f);
      const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk + 1]]);
      const __m512bh w1 = decode_e2m1_32_bf16(p1 + off1, lut_bf16, mask0f);
      const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk + 1]]);
      const size_t xoff = (size_t)(blk + 1) * 32;
      for (int m = 0; m < M; ++m) {
        const __m512bh xm = load_bh_ds(xs[m] + xoff);
        b0[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w0, xm), sc0, b0[m]);
        b1[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w1, xm), sc1, b1[m]);
      }
    }
  }
  for (; blk < nb; ++blk) {
    const size_t off = (size_t)blk * 16;
    const __m512bh w0 = decode_e2m1_32_bf16(p0 + off, lut_bf16, mask0f);
    const __m512 sc0 = _mm512_set1_ps(e8m0[s0[blk]]);
    const __m512bh w1 = decode_e2m1_32_bf16(p1 + off, lut_bf16, mask0f);
    const __m512 sc1 = _mm512_set1_ps(e8m0[s1[blk]]);
    const size_t xoff = (size_t)blk * 32;
    for (int m = 0; m < M; ++m) {
      const __m512bh xm = load_bh_ds(xs[m] + xoff);
      a0[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w0, xm), sc0, a0[m]);
      a1[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w1, xm), sc1, a1[m]);
    }
  }
  for (int m = 0; m < M; ++m) {
    out0[m] = _mm512_reduce_add_ps(_mm512_add_ps(a0[m], b0[m]));
    out1[m] = _mm512_reduce_add_ps(_mm512_add_ps(a1[m], b1[m]));
  }
}
#endif  // CPU_MOE_HAS_AVX512BF16

// Sparse 4-row tiled AVX-512 dot over only nonzero 32-element blocks (exact ReLU^2 zero-block skipping).
CPU_MOE_TARGET("avx512f")
void dot4_dsfp4_sparse_avx512(const uint8_t* packed, const uint8_t* scale, size_t row_p, size_t row_s,
                              const float* xe, const float* xo, const uint16_t* nz_idx, int nz_cnt,
                              const float* e2m1, const float* e8m0, bool do_prefetch, float out4[4]) {
  if (nz_cnt == 0) {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
    return;
  }
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
  __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
  const uint8_t* p0 = packed;
  const uint8_t* p1 = packed + row_p;
  const uint8_t* p2 = packed + 2 * row_p;
  const uint8_t* p3 = packed + 3 * row_p;
  const uint8_t* s0 = scale;
  const uint8_t* s1 = scale + row_s;
  const uint8_t* s2 = scale + 2 * row_s;
  const uint8_t* s3 = scale + 3 * row_s;
  for (int k = 0; k < nz_cnt; ++k) {
    const int b = nz_idx[k];
    const size_t off = (size_t)b * 16;
    if (do_prefetch && (k & 3) == 0) {
      const uint8_t* pf = p0 + 4 * row_p + off;
      _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 2 * row_p), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pf + 3 * row_p), _MM_HINT_T0);
    }
    const __m512 vxeb = _mm512_loadu_ps(xe + off);
    const __m512 vxob = _mm512_loadu_ps(xo + off);
    if ((b & 1) == 0) {
      dsfp4_blk_x4(p0 + off, p1 + off, p2 + off, p3 + off,
                   e8m0[s0[b]], e8m0[s1[b]], e8m0[s2[b]], e8m0[s3[b]],
                   vxeb, vxob, lut, loma, a0, a1, a2, a3);
    } else {
      dsfp4_blk_x4(p0 + off, p1 + off, p2 + off, p3 + off,
                   e8m0[s0[b]], e8m0[s1[b]], e8m0[s2[b]], e8m0[s3[b]],
                   vxeb, vxob, lut, loma, b0, b1, b2, b3);
    }
  }
  out4[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
  out4[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
  out4[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
  out4[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

// AVX2: a 32-K block is 16 bytes -> two 8-lane halves (8 even + 8 odd each).
CPU_MOE_TARGET("avx2,fma")
inline __m256 dsfp4_half_avx2(const uint8_t* pk, const float* xeb, const float* xob, __m256 mag8) {
  __m256i wi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk)));
  __m256 vlo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
  __m256 vhi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
  return _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xeb), _mm256_mul_ps(vhi, _mm256_loadu_ps(xob)));
}

CPU_MOE_TARGET("avx2,fma")
float dot_dsfp4_avx2(const uint8_t* packed, const uint8_t* scale, const float* xe,
                     const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* pk = packed + (size_t)b * 16;
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m256 sc = _mm256_set1_ps(e8m0[scale[b]]);
    acc0 = _mm256_fmadd_ps(dsfp4_half_avx2(pk, xeb, xob, mag8), sc, acc0);
    acc1 = _mm256_fmadd_ps(dsfp4_half_avx2(pk + 8, xeb + 8, xob + 8, mag8), sc, acc1);
  }
  return hsum256(_mm256_add_ps(acc0, acc1));
}
#endif

dsdot_fn select_dsdot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return dot_dsfp4_avx512;
  if (t >= ISA_AVX2) return dot_dsfp4_avx2;
#endif
  (void)t;
  return dot_dsfp4_scalar;
}

// Round a clamped |x|<=448 to nearest float8-e4m3 (RNE), back to fp32. Matches
// torch.float8_e4m3fn / triton .to(float8e4nv).
inline float e4m3_round(float x) {
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float a = std::fabs(x);
  if (a == 0.0f) return 0.0f;
  if (a >= 448.0f) return sign * 448.0f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  float step = std::ldexp(1.0f, e - 4);
  const float min_step = std::ldexp(1.0f, -9);  // e4m3 subnormal step (2^-9)
  if (step < min_step) step = min_step;
  float r = std::nearbyint(a / step) * step;
  if (r > 448.0f) r = 448.0f;
  return sign * r;
}

// IEEE ceil(log2(v)) for v>0 (matches dsv4 _log2_ceil / fast_round_scale).
inline int ceil_log2_pos(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const int exp = (int)((bits >> 23) & 0xFF);
  const int man = (int)(bits & 0x7FFFFF);
  return exp - 127 + (man != 0 ? 1 : 0);
}

// DeepSeek-V4 / V4.1 activation FP8 round-trip (bf16 in/out): per `block` (the checkpoint's
// fp8 block: 128 on V4, 32 on V4.1), s = 2^ceil(log2(max(|x|,1e-4)/448));
// y = round_e4m3(clamp(x/s,+-448)) * s.
void fp8_roundtrip_bf16(const bf16_t* src, bf16_t* dst, int K, int block) {
  for (int b0 = 0; b0 < K; b0 += block) {
    const int b1 = std::min(K, b0 + block);
    float amax = 1e-4f;
    for (int i = b0; i < b1; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(src[i])));
    const float s = std::ldexp(1.0f, ceil_log2_pos(amax * (1.0f / 448.0f)));
    const float inv_s = 1.0f / s;
    for (int i = b0; i < b1; ++i) {
      float q = bf16_to_f32(src[i]) * inv_s;
      q = std::min(448.0f, std::max(-448.0f, q));
      dst[i] = f32_to_bf16(e4m3_round(q) * s);
    }
  }
}

class DsFp4Format final : public MoeFormat {
 public:
  DsFp4Format(const MoeParams& p, const FormatArgs& a) : MoeFormat(p), dot_(select_dsdot()) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    act_block_ = static_cast<int>(a.option("act_block"));
    input_prequant_ = a.option("input_prequant", 0) != 0;
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    xq_.resize(tokens * p.H);
    xe_.resize(tokens * (p.H / 2));
    xo_.resize(tokens * (p.H / 2));
    ge_.resize(routes * (p.I / 2));
    go_.resize(routes * (p.I / 2));
    for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kE2M1[i];
    for (int i = 0; i < 256; ++i) e8m0_lut_[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
  }

  std::string isa_name() const override { return tier_name(pick_isa()); }


  // DSV4 FP8-round-trips the input before the gate_up GEMV, unless the GPU already did.
  void prep_input(int tok, const bf16_t* x) override {
    const bf16_t* src = x;
    if (!input_prequant_) {
      bf16_t* xq = xq_.data() + (size_t)tok * p.H;
      fp8_roundtrip_bf16(x, xq, p.H, act_block_);
      src = xq;
    }
    deinterleave_bf16_f32(src, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    fp8_roundtrip_bf16(g, g, p.I, act_block_);
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I);
  }

  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* /*x*/, float /*w_in*/,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
    const int N2 = 2 * I, Hh = H / 2, Hs = H / 32;
    const float* xe = xe_.data() + (size_t)tok * (H / 2);
    const float* xo = xo_.data() + (size_t)tok * (H / 2);
    const uint8_t* gp = gu_packed_l + (size_t)e * N2 * Hh;
    const uint8_t* gs = gu_scale_l + (size_t)e * N2 * Hs;
    const float lim = p.swiglu_limit;
    for (int i = i0; i < i1; ++i) {
      // gate_up is stored bf16 by the reference GEMV before swiglu; round to match.
      float gate = bf16_to_f32(f32_to_bf16(
          dot_(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xe, xo, H, e2m1_lut_, e8m0_lut_)));
      float up = bf16_to_f32(f32_to_bf16(dot_(
          gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs, xe, xo, H, e2m1_lut_, e8m0_lut_)));
      if (lim > 0.0f) {
        if (gate > lim) gate = lim;
        if (up > lim) up = lim;
        else if (up < -lim) up = -lim;
      }
      const float glu = gate / (1.0f + std::exp(-gate));  // silu(gate)
      g[i] = f32_to_bf16(glu * up);
    }
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, Is = I / 32;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    for (int h = h0; h < h1; ++h) {
      for (int j = 0; j < n; ++j) {
        const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
        const uint8_t* dp = dn_packed_l + e * (size_t)H * Ih + (size_t)h * Ih;
        const uint8_t* ds = dn_scale_l + e * (size_t)H * Is + (size_t)h * Is;
        out[j * kRowBlock + h - h0] = dot_(dp, ds, ge_.data() + r * Ih, go_.data() + r * Ih, I, e2m1_lut_, e8m0_lut_);
      }
    }
  }

  // The reference rounds each route's weighted down output to bf16 before the fp32 sum over routes.
  bool rounds_routes() const override { return true; }

 private:
  dsdot_fn dot_;
  // e2m1 rows [E,2I,H/2] with e8m0 scales per 32 along K [E,2I,H/32]; down likewise with K = I.
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  // Activation FP8 round-trip block, the checkpoint's fp8 block.
  int act_block_ = 128;
  // The caller already FP8-round-tripped the input activations on the GPU
  // (same reference grid), so prep_input must not repeat it on the host-callback
  // thread. That scalar per-element pass is single-threaded ON THE DECODE CRITICAL
  // PATH (~0.3ms/layer at H=4096, every worker and the GPU waiting on it); moving
  // it to a captured GPU elementwise kernel removes it while keeping the official
  // W4A8 numerics bit-exact (see cpu_executor.py).
  bool input_prequant_ = false;
  float e2m1_lut_[16];
  float e8m0_lut_[256];
  AlignedVector<bf16_t> xq_;
  AlignedVector<float> xe_, xo_, ge_, go_;
};

class Mxfp4Crelu2Format final : public MoeFormat {
 public:
  Mxfp4Crelu2Format(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p),
        dot_(select_dsdot()),
#ifdef CPU_MOE_HAS_AVX512BF16
        use_avx512_bf16_(pick_isa() >= ISA_AVX512BF16),
#endif
        use_avx512_(pick_isa() >= ISA_AVX512),
        use_avx2_(pick_isa() >= ISA_AVX2) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    down_col_major_ = a.option("down_col_major", 0) != 0;
    nb_i_ = p.I / 32;
    xe_.resize(tokens * (p.H / 2));
    xo_.resize(tokens * (p.H / 2));
    if (down_col_major_) {
      if (p.H <= 0 || p.I <= 0 || (p.H & 31) != 0 || (p.I & 31) != 0 || p.I > 65536 || p.I == p.H) {
        throw std::invalid_argument("mxfp4_crelu2 down_col_major requires positive H/I multiples of 32, I <= 65536, and I != H");
      }
      nz_blk_cnt_.assign(routes * (size_t)nb_i_, 0);
      nz_blk_idx_.resize(routes * (size_t)p.I);
      nz_blk_val_.resize(routes * (size_t)p.I);
    } else {
      ge_.resize(routes * (p.I / 2));
      go_.resize(routes * (p.I / 2));
      nz_idx_.resize(routes * (size_t)nb_i_);
      nz_cnt_.assign(routes, 0);
    }
    for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kE2M1[i];
    for (int i = 0; i < 256; ++i) e8m0_lut_[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
  }

  std::string isa_name() const override { return tier_name(pick_isa()); }

  void prep_input(int tok, const bf16_t* x) override {
#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512BF16)
    if (use_avx512_bf16_) return;  // avx512bf16 Pass 1 consumes contiguous io_x directly
#endif
    deinterleave_bf16_f32(x, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H);
  }

  // Column-major mode records per-block nonzeros directly inside Pass 1 (gate_up_route / gate_up_multi),
  // eliminating the separate prep_inter pass and its spin barrier on every MoE layer.
  bool preps_inter() const override { return !down_col_major_; }

  void prep_inter(int64_t r, bf16_t* g) override {
    if (down_col_major_) return;
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I);
    // Record nonzero 32-element blocks after ReLU^2 so down() skips all-zero blocks bit-exactly.
    uint16_t* dst = nz_idx_.data() + (size_t)r * (size_t)nb_i_;
    int cnt = 0;
    for (int b = 0; b < nb_i_; ++b) {
      const bf16_t* gb = g + (size_t)b * 32;
      uint16_t acc = 0;
      for (int j = 0; j < 32; ++j) acc |= gb[j];
      if ((acc & 0x7FFFu) != 0) dst[cnt++] = static_cast<uint16_t>(b);
    }
    nz_cnt_[(size_t)r] = cnt;
  }

  inline void record_down_col_block(int64_t r, int i0, int i1, const bf16_t* g) const {
    const size_t base_r = (size_t)r * (size_t)p.I;
    const size_t cnt_base = (size_t)r * (size_t)nb_i_;
    for (int b0 = i0; b0 < i1; b0 += 32) {
      const int b = b0 >> 5;
      const int b1 = std::min(i1, b0 + 32);
      uint8_t* dst_i = nz_blk_idx_.data() + base_r + (size_t)b0;
      float* dst_v = nz_blk_val_.data() + base_r + (size_t)b0;
      uint8_t cnt = 0;
      for (int i = b0; i < b1; ++i) {
        const bf16_t bits = g[i];
        if ((bits & 0x7FFFu) != 0) {
          dst_i[cnt] = static_cast<uint8_t>(i - b0);
          dst_v[cnt] = bf16_to_f32(bits);
          ++cnt;
        }
      }
      nz_blk_cnt_[cnt_base + (size_t)b] = cnt;
    }
  }

  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* x, float /*w_in*/,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
    const int Hh = H / 2, Hs = H / 32;
    const uint8_t* gp = gu_packed_l + (size_t)e * I * Hh;
    const uint8_t* gs = gu_scale_l + (size_t)e * I * Hs;
    const float lim = p.swiglu_limit;
    auto finish_crelu2 = [lim](float raw) -> bf16_t {
      float v = bf16_to_f32(f32_to_bf16(raw));
      if (v < 0.0f) v = 0.0f;
      else if (lim > 0.0f && v > lim) v = lim;
      return f32_to_bf16(v * v);
    };
    int i = i0;
#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512BF16)
    if (use_avx512_bf16_) {
      float out4[4];
      for (; i + 4 <= i1; i += 4) {
        dot4_dsfp4_avx512bf16(gp + (size_t)i * Hh, gs + (size_t)i * Hs, (size_t)Hh, (size_t)Hs,
                              x, H, e8m0_lut_, i + 8 <= i1, out4);
        g[i] = finish_crelu2(out4[0]);
        g[i + 1] = finish_crelu2(out4[1]);
        g[i + 2] = finish_crelu2(out4[2]);
        g[i + 3] = finish_crelu2(out4[3]);
      }
      for (; i < i1; ++i) {
        g[i] = finish_crelu2(dot_dsfp4_avx512bf16(gp + (size_t)i * Hh, gs + (size_t)i * Hs, x, H, e8m0_lut_));
      }
      return;
    }
#endif
    const float* xe = xe_.data() + (size_t)tok * (H / 2);
    const float* xo = xo_.data() + (size_t)tok * (H / 2);
#if CPU_MOE_X86
    if (use_avx512_) {
      float out4[4];
      for (; i + 4 <= i1; i += 4) {
        dot4_dsfp4_avx512(gp + (size_t)i * Hh, gs + (size_t)i * Hs, (size_t)Hh, (size_t)Hs,
                          xe, xo, H, e2m1_lut_, e8m0_lut_, i + 8 <= i1, out4);
        g[i] = finish_crelu2(out4[0]);
        g[i + 1] = finish_crelu2(out4[1]);
        g[i + 2] = finish_crelu2(out4[2]);
        g[i + 3] = finish_crelu2(out4[3]);
      }
    }
#endif
    for (; i < i1; ++i) {
      g[i] = finish_crelu2(dot_(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xe, xo, H, e2m1_lut_, e8m0_lut_));
    }
  }

  void gate_up_route(int layer, int e, int tok, int64_t r, int i0, int i1, const bf16_t* x, float w_in,
                     bf16_t* g) const override {
    gate_up(layer, e, tok, i0, i1, x, w_in, g);
    if (down_col_major_) record_down_col_block(r, i0, i1, g);
  }

  void gate_up_multi(int layer, int e, const int* toks, const int64_t* rs, const float* w_ins,
                     bf16_t* const* gs, int n, int i0, int i1, const bf16_t* io_x) const override {
#if CPU_MOE_X86
    if (use_avx512_ && n >= 2) {
      const int H = p.H, I = p.I;
      const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
      const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
      const int Hh = H / 2, Hs = H / 32;
      const uint8_t* gp = gu_packed_l + (size_t)e * I * Hh;
      const uint8_t* gsc = gu_scale_l + (size_t)e * I * Hs;
      const float lim = p.swiglu_limit;
      auto finish_crelu2 = [lim](float raw) -> bf16_t {
        float v = bf16_to_f32(f32_to_bf16(raw));
        if (v < 0.0f) v = 0.0f;
        else if (lim > 0.0f && v > lim) v = lim;
        return f32_to_bf16(v * v);
      };
      int j = 0;
      auto run_chunk = [&](auto tag) {
        constexpr int M = decltype(tag)::value;
        int i = i0;
#ifdef CPU_MOE_HAS_AVX512BF16
        if (use_avx512_bf16_) {
          const bf16_t* xs[M];
          for (int m = 0; m < M; ++m) xs[m] = io_x + (size_t)toks[j + m] * H;
          float out0[M], out1[M];
          for (; i + 2 <= i1; i += 2) {
            dot2_dsfp4_multi_avx512bf16<M>(gp + (size_t)i * Hh, gsc + (size_t)i * Hs, (size_t)Hh, (size_t)Hs,
                                           xs, H, e8m0_lut_, i + 6 <= i1, out0, out1);
            for (int m = 0; m < M; ++m) {
              gs[j + m][i] = finish_crelu2(out0[m]);
              gs[j + m][i + 1] = finish_crelu2(out1[m]);
            }
          }
          for (; i < i1; ++i) {
            for (int m = 0; m < M; ++m) {
              gs[j + m][i] = finish_crelu2(
                  dot_dsfp4_avx512bf16(gp + (size_t)i * Hh, gsc + (size_t)i * Hs, xs[m], H, e8m0_lut_));
            }
          }
        } else
#endif
        {
          const float* xes[M];
          const float* xos[M];
          for (int m = 0; m < M; ++m) {
            xes[m] = xe_.data() + (size_t)toks[j + m] * (H / 2);
            xos[m] = xo_.data() + (size_t)toks[j + m] * (H / 2);
          }
          float out0[M], out1[M];
          for (; i + 2 <= i1; i += 2) {
            dot2_dsfp4_multi_avx512<M>(gp + (size_t)i * Hh, gsc + (size_t)i * Hs, (size_t)Hh, (size_t)Hs,
                                       xes, xos, H, e2m1_lut_, e8m0_lut_, i + 6 <= i1, out0, out1);
            for (int m = 0; m < M; ++m) {
              gs[j + m][i] = finish_crelu2(out0[m]);
              gs[j + m][i + 1] = finish_crelu2(out1[m]);
            }
          }
          for (; i < i1; ++i) {
            dot_dsfp4_multi_avx512<M>(gp + (size_t)i * Hh, gsc + (size_t)i * Hs, (size_t)Hh,
                                      xes, xos, H, e2m1_lut_, e8m0_lut_, i + 4 < i1, out0);
            for (int m = 0; m < M; ++m) {
              gs[j + m][i] = finish_crelu2(out0[m]);
            }
          }
        }
        if (down_col_major_) {
          for (int m = 0; m < M; ++m) {
            record_down_col_block(rs[j + m], i0, i1, gs[j + m]);
          }
        }
        j += M;
      };
      while (j + 4 <= n) run_chunk(std::integral_constant<int, 4>{});
      if (j + 3 == n) run_chunk(std::integral_constant<int, 3>{});
      else if (j + 2 == n) run_chunk(std::integral_constant<int, 2>{});
      if (j < n) {
        gate_up_route(layer, e, toks[j], rs[j], i0, i1, io_x + (size_t)toks[j] * H, w_ins[j], gs[j]);
      }
      return;
    }
#endif
    for (int j = 0; j < n; ++j) {
      gate_up_route(layer, e, toks[j], rs[j], i0, i1, io_x + (size_t)toks[j] * p.H, w_ins[j], gs[j]);
    }
  }

#if CPU_MOE_X86
  CPU_MOE_TARGET("avx512f")
  static inline __m512 decode_e8m0_16_avx512(const uint8_t* p) {
    __m512i codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    __m512i clamped = _mm512_min_epi32(codes, _mm512_set1_epi32(254));
    __m512i bits = _mm512_slli_epi32(clamped, 23);
    __mmask16 is_zero = _mm512_cmpeq_epi32_mask(clamped, _mm512_setzero_si512());
    bits = _mm512_mask_mov_epi32(bits, is_zero, _mm512_set1_epi32(0x00400000));
    return _mm512_castsi512_ps(bits);
  }

  CPU_MOE_TARGET("avx512f")
  static void down_col_sparse_avx512(const uint8_t* dp_e, const uint8_t* ds_e, int H, int Hh, int h0,
                                     int nb_i, const uint8_t* blk_cnt, const uint8_t* blk_idx,
                                     const float* blk_val, const float* e2m1, float* out32) {
    const __m512 lut = _mm512_loadu_ps(e2m1);
    const __m512i loma = _mm512_set1_epi32(0xF);
    const size_t tile_off = (size_t)(h0 / 32) * 16;
    __m512 acc_lo = _mm512_setzero_ps();
    __m512 acc_hi = _mm512_setzero_ps();
    for (int b = 0; b < nb_i; ++b) {
      const int cnt = blk_cnt[b];
      if (cnt == 0) continue;
      const size_t b0 = (size_t)b * 32;
      const uint8_t* bi = blk_idx + b0;
      const float* bv = blk_val + b0;
      __m512 blk_lo = _mm512_setzero_ps();
      __m512 blk_hi = _mm512_setzero_ps();
      for (int k = 0; k < cnt; ++k) {
        if (k + 4 < cnt) {
          _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0 + (size_t)bi[k + 4]) * Hh + tile_off), _MM_HINT_T0);
        }
        const uint8_t* col = dp_e + (b0 + (size_t)bi[k]) * Hh + tile_off;
        const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col)));
        const __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
        const __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
        const __m512 vv = _mm512_set1_ps(bv[k]);
        blk_lo = _mm512_fmadd_ps(vlo, vv, blk_lo);
        blk_hi = _mm512_fmadd_ps(vhi, vv, blk_hi);
      }
      const uint8_t* sc_ptr = ds_e + (size_t)b * H + h0;
      const __m512 sc_lo = decode_e8m0_16_avx512(sc_ptr);
      const __m512 sc_hi = decode_e8m0_16_avx512(sc_ptr + 16);
      acc_lo = _mm512_fmadd_ps(blk_lo, sc_lo, acc_lo);
      acc_hi = _mm512_fmadd_ps(blk_hi, sc_hi, acc_hi);
    }
    _mm512_storeu_ps(out32, acc_lo);
    _mm512_storeu_ps(out32 + 16, acc_hi);
  }

  CPU_MOE_TARGET("avx2,fma")
  static inline __m256 decode_e8m0_8_avx2(const uint8_t* p) {
    __m256i codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    __m256i clamped = _mm256_min_epi32(codes, _mm256_set1_epi32(254));
    __m256i bits = _mm256_slli_epi32(clamped, 23);
    __m256i is_zero = _mm256_cmpeq_epi32(clamped, _mm256_setzero_si256());
    bits = _mm256_blendv_epi8(bits, _mm256_set1_epi32(0x00400000), is_zero);
    return _mm256_castsi256_ps(bits);
  }

  CPU_MOE_TARGET("avx2,fma")
  static void down_col_sparse_avx2(const uint8_t* dp_e, const uint8_t* ds_e, int H, int Hh, int h0,
                                   int nb_i, const uint8_t* blk_cnt, const uint8_t* blk_idx,
                                   const float* blk_val, const float* e2m1, float* out32) {
    const __m256 mag8 = _mm256_loadu_ps(e2m1);
    const __m256i loma = _mm256_set1_epi32(0xF);
    const size_t tile_off = (size_t)(h0 / 32) * 16;
    __m256 acc_lo0 = _mm256_setzero_ps();
    __m256 acc_lo1 = _mm256_setzero_ps();
    __m256 acc_hi0 = _mm256_setzero_ps();
    __m256 acc_hi1 = _mm256_setzero_ps();
    for (int b = 0; b < nb_i; ++b) {
      const int cnt = blk_cnt[b];
      if (cnt == 0) continue;
      const size_t b0 = (size_t)b * 32;
      const uint8_t* bi = blk_idx + b0;
      const float* bv = blk_val + b0;
      __m256 blk_lo0 = _mm256_setzero_ps();
      __m256 blk_lo1 = _mm256_setzero_ps();
      __m256 blk_hi0 = _mm256_setzero_ps();
      __m256 blk_hi1 = _mm256_setzero_ps();
      for (int k = 0; k < cnt; ++k) {
        if (k + 4 < cnt) {
          _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0 + (size_t)bi[k + 4]) * Hh + tile_off), _MM_HINT_T0);
        }
        const uint8_t* col = dp_e + (b0 + (size_t)bi[k]) * Hh + tile_off;
        const __m256 vv = _mm256_set1_ps(bv[k]);
        const __m256i wi0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col)));
        const __m256 vlo0 = e2m1_decode8(_mm256_and_si256(wi0, loma), mag8);
        const __m256 vhi0 = e2m1_decode8(_mm256_srli_epi32(wi0, 4), mag8);
        blk_lo0 = _mm256_fmadd_ps(vlo0, vv, blk_lo0);
        blk_hi0 = _mm256_fmadd_ps(vhi0, vv, blk_hi0);
        const __m256i wi1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8)));
        const __m256 vlo1 = e2m1_decode8(_mm256_and_si256(wi1, loma), mag8);
        const __m256 vhi1 = e2m1_decode8(_mm256_srli_epi32(wi1, 4), mag8);
        blk_lo1 = _mm256_fmadd_ps(vlo1, vv, blk_lo1);
        blk_hi1 = _mm256_fmadd_ps(vhi1, vv, blk_hi1);
      }
      const uint8_t* sc_ptr = ds_e + (size_t)b * H + h0;
      acc_lo0 = _mm256_fmadd_ps(blk_lo0, decode_e8m0_8_avx2(sc_ptr), acc_lo0);
      acc_lo1 = _mm256_fmadd_ps(blk_lo1, decode_e8m0_8_avx2(sc_ptr + 8), acc_lo1);
      acc_hi0 = _mm256_fmadd_ps(blk_hi0, decode_e8m0_8_avx2(sc_ptr + 16), acc_hi0);
      acc_hi1 = _mm256_fmadd_ps(blk_hi1, decode_e8m0_8_avx2(sc_ptr + 24), acc_hi1);
    }
    _mm256_storeu_ps(out32, acc_lo0);
    _mm256_storeu_ps(out32 + 8, acc_lo1);
    _mm256_storeu_ps(out32 + 16, acc_hi0);
    _mm256_storeu_ps(out32 + 24, acc_hi1);
  }

  // Full 64-byte cache-line (128 output channels) column-major sparse down kernel for AVX-512.
  // Loads all 64 contiguous bytes of each nonzero column (4 x 16 B = 128 weights) once in 22/32 ZMM
  // registers (zero register spill, 100% cache-line utilization, bit-exact with 4 x 32-ch tiles).
  CPU_MOE_TARGET("avx512f")
  static void down_col_sparse_128_avx512(const uint8_t* dp_e, const uint8_t* ds_e, int H, int Hh, int h0,
                                         int nb_i, const uint8_t* blk_cnt, const uint8_t* blk_idx,
                                         const float* blk_val, const float* e2m1, float* out128) {
    const __m512 lut = _mm512_loadu_ps(e2m1);
    const __m512i loma = _mm512_set1_epi32(0xF);
    const size_t tile_off = (size_t)(h0 / 32) * 16;  // (h0 / 128) * 64: 64-byte aligned when h0 % 128 == 0
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    for (int b = 0; b < nb_i; ++b) {
      const int cnt = blk_cnt[b];
      if (cnt == 0) continue;
      const size_t b0 = (size_t)b * 32;
      const uint8_t* bi = blk_idx + b0;
      const float* bv = blk_val + b0;
      int b_next = b + 1;
      while (b_next < nb_i && blk_cnt[b_next] == 0) ++b_next;
      const int cnt_next = (b_next < nb_i) ? blk_cnt[b_next] : 0;
      const size_t b0_next = (size_t)b_next * 32;
      const uint8_t* bi_next = (b_next < nb_i) ? (blk_idx + b0_next) : nullptr;
      if (b_next < nb_i) {
        const char* sc_next = reinterpret_cast<const char*>(ds_e + (size_t)b_next * H + h0);
        _mm_prefetch(sc_next, _MM_HINT_T0);
        _mm_prefetch(sc_next + 64, _MM_HINT_T0);
      }
      __m512 b0_lo = _mm512_setzero_ps(), b0_hi = _mm512_setzero_ps();
      __m512 b1_lo = _mm512_setzero_ps(), b1_hi = _mm512_setzero_ps();
      __m512 b2_lo = _mm512_setzero_ps(), b2_hi = _mm512_setzero_ps();
      __m512 b3_lo = _mm512_setzero_ps(), b3_hi = _mm512_setzero_ps();
      for (int k = 0; k < cnt; ++k) {
        if (k + 4 < cnt) {
          _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0 + (size_t)bi[k + 4]) * Hh + tile_off), _MM_HINT_T0);
        } else if (bi_next) {
          const int nk = k + 4 - cnt;
          if (nk < cnt_next) {
            _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0_next + (size_t)bi_next[nk]) * Hh + tile_off), _MM_HINT_T0);
          }
        }
        const uint8_t* col = dp_e + (b0 + (size_t)bi[k]) * Hh + tile_off;
        const __m512 vv = _mm512_set1_ps(bv[k]);
        {
          const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col)));
          b0_lo = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut), vv, b0_lo);
          b0_hi = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut), vv, b0_hi);
        }
        {
          const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col + 16)));
          b1_lo = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut), vv, b1_lo);
          b1_hi = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut), vv, b1_hi);
        }
        {
          const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col + 32)));
          b2_lo = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut), vv, b2_lo);
          b2_hi = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut), vv, b2_hi);
        }
        {
          const __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col + 48)));
          b3_lo = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut), vv, b3_lo);
          b3_hi = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut), vv, b3_hi);
        }
      }
      const uint8_t* sc_ptr = ds_e + (size_t)b * H + h0;
      a0 = _mm512_fmadd_ps(b0_lo, decode_e8m0_16_avx512(sc_ptr), a0);
      a1 = _mm512_fmadd_ps(b0_hi, decode_e8m0_16_avx512(sc_ptr + 16), a1);
      a2 = _mm512_fmadd_ps(b1_lo, decode_e8m0_16_avx512(sc_ptr + 32), a2);
      a3 = _mm512_fmadd_ps(b1_hi, decode_e8m0_16_avx512(sc_ptr + 48), a3);
      a4 = _mm512_fmadd_ps(b2_lo, decode_e8m0_16_avx512(sc_ptr + 64), a4);
      a5 = _mm512_fmadd_ps(b2_hi, decode_e8m0_16_avx512(sc_ptr + 80), a5);
      a6 = _mm512_fmadd_ps(b3_lo, decode_e8m0_16_avx512(sc_ptr + 96), a6);
      a7 = _mm512_fmadd_ps(b3_hi, decode_e8m0_16_avx512(sc_ptr + 112), a7);
    }
    _mm512_storeu_ps(out128 + 0, a0);
    _mm512_storeu_ps(out128 + 16, a1);
    _mm512_storeu_ps(out128 + 32, a2);
    _mm512_storeu_ps(out128 + 48, a3);
    _mm512_storeu_ps(out128 + 64, a4);
    _mm512_storeu_ps(out128 + 80, a5);
    _mm512_storeu_ps(out128 + 96, a6);
    _mm512_storeu_ps(out128 + 112, a7);
  }

  // Full 64-byte cache-line (128 output channels) column-major sparse down kernel for AVX2+FMA.
  // Processes each 32-element block b across all 4 x 32-ch sub-tiles while the <= 2 KB of 64-byte
  // columns stay L1-resident (zero YMM spills, 100% cache-line reuse).
  CPU_MOE_TARGET("avx2,fma")
  static void down_col_sparse_128_avx2(const uint8_t* dp_e, const uint8_t* ds_e, int H, int Hh, int h0,
                                       int nb_i, const uint8_t* blk_cnt, const uint8_t* blk_idx,
                                       const float* blk_val, const float* e2m1, float* out128) {
    std::memset(out128, 0, sizeof(float) * 128);
    const __m256 mag8 = _mm256_loadu_ps(e2m1);
    const __m256i loma = _mm256_set1_epi32(0xF);
    const size_t tile_off = (size_t)(h0 / 32) * 16;
    for (int b = 0; b < nb_i; ++b) {
      const int cnt = blk_cnt[b];
      if (cnt == 0) continue;
      const size_t b0 = (size_t)b * 32;
      const uint8_t* bi = blk_idx + b0;
      const float* bv = blk_val + b0;
      const uint8_t* sc_base = ds_e + (size_t)b * H + h0;
      int b_next = b + 1;
      while (b_next < nb_i && blk_cnt[b_next] == 0) ++b_next;
      const int cnt_next = (b_next < nb_i) ? blk_cnt[b_next] : 0;
      const size_t b0_next = (size_t)b_next * 32;
      const uint8_t* bi_next = (b_next < nb_i) ? (blk_idx + b0_next) : nullptr;
      for (int sub = 0; sub < 4; ++sub) {
        __m256 blk_lo0 = _mm256_setzero_ps();
        __m256 blk_lo1 = _mm256_setzero_ps();
        __m256 blk_hi0 = _mm256_setzero_ps();
        __m256 blk_hi1 = _mm256_setzero_ps();
        const size_t sub_off = tile_off + (size_t)sub * 16;
        for (int k = 0; k < cnt; ++k) {
          if (sub == 0) {
            if (k + 4 < cnt) {
              _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0 + (size_t)bi[k + 4]) * Hh + tile_off), _MM_HINT_T0);
            } else if (bi_next) {
              const int nk = k + 4 - cnt;
              if (nk < cnt_next) {
                _mm_prefetch(reinterpret_cast<const char*>(dp_e + (b0_next + (size_t)bi_next[nk]) * Hh + tile_off), _MM_HINT_T0);
              }
            }
          }
          const uint8_t* col = dp_e + (b0 + (size_t)bi[k]) * Hh + sub_off;
          const __m256 vv = _mm256_set1_ps(bv[k]);
          const __m256i wi0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col)));
          blk_lo0 = _mm256_fmadd_ps(e2m1_decode8(_mm256_and_si256(wi0, loma), mag8), vv, blk_lo0);
          blk_hi0 = _mm256_fmadd_ps(e2m1_decode8(_mm256_srli_epi32(wi0, 4), mag8), vv, blk_hi0);
          const __m256i wi1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8)));
          blk_lo1 = _mm256_fmadd_ps(e2m1_decode8(_mm256_and_si256(wi1, loma), mag8), vv, blk_lo1);
          blk_hi1 = _mm256_fmadd_ps(e2m1_decode8(_mm256_srli_epi32(wi1, 4), mag8), vv, blk_hi1);
        }
        float* dst = out128 + sub * 32;
        const uint8_t* sc_ptr = sc_base + sub * 32;
        _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(blk_lo0, decode_e8m0_8_avx2(sc_ptr), _mm256_loadu_ps(dst + 0)));
        _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(blk_lo1, decode_e8m0_8_avx2(sc_ptr + 8), _mm256_loadu_ps(dst + 8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(blk_hi0, decode_e8m0_8_avx2(sc_ptr + 16), _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(blk_hi1, decode_e8m0_8_avx2(sc_ptr + 24), _mm256_loadu_ps(dst + 24)));
      }
    }
  }
#endif

  void down_col_sparse_scalar(const uint8_t* dp_e, const uint8_t* ds_e, int H, int Hh, int h0, int h1,
                              int nb_i, const uint8_t* blk_cnt, const uint8_t* blk_idx,
                              const float* blk_val, float* out_j) const {
    const int nh = h1 - h0;
    std::memset(out_j, 0, sizeof(float) * (size_t)nh);
    const size_t tile_off = (size_t)(h0 / 32) * 16;
    float blk[32];
    for (int b = 0; b < nb_i; ++b) {
      const int cnt = blk_cnt[b];
      if (cnt == 0) continue;
      const size_t b0 = (size_t)b * 32;
      const uint8_t* bi = blk_idx + b0;
      const float* bv = blk_val + b0;
      std::memset(blk, 0, sizeof(float) * (size_t)nh);
      for (int k = 0; k < cnt; ++k) {
        const uint8_t* col = dp_e + (b0 + (size_t)bi[k]) * Hh + tile_off;
        const float vv = bv[k];
        for (int t = 0; t < nh; ++t) {
          const uint8_t byte = col[t & 15];
          const uint8_t nib = (t < 16) ? (byte & 0x0Fu) : (byte >> 4);
          blk[t] += e2m1_lut_[nib] * vv;
        }
      }
      const uint8_t* sc_ptr = ds_e + (size_t)b * H + h0;
      for (int t = 0; t < nh; ++t) {
        out_j[t] += blk[t] * e8m0_lut_[sc_ptr[t]];
      }
    }
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, Is = I / 32, Hh = H / 2;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    if (down_col_major_) {
      for (int j = 0; j < n; ++j) {
        const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
        const uint8_t* dp_e = dn_packed_l + e * (size_t)I * Hh;
        const uint8_t* ds_e = dn_scale_l + e * (size_t)Is * H;
        const uint8_t* blk_cnt = nz_blk_cnt_.data() + r * (size_t)nb_i_;
        const uint8_t* blk_idx = nz_blk_idx_.data() + r * (size_t)I;
        const float* blk_val = nz_blk_val_.data() + r * (size_t)I;
        float* out_j = out + j * kRowBlock;
#if CPU_MOE_X86
        if (use_avx512_ && (h1 - h0) == 32 && (h0 & 31) == 0) {
          down_col_sparse_avx512(dp_e, ds_e, H, Hh, h0, nb_i_, blk_cnt, blk_idx, blk_val, e2m1_lut_, out_j);
          continue;
        }
        if (use_avx2_ && (h1 - h0) == 32 && (h0 & 31) == 0) {
          down_col_sparse_avx2(dp_e, ds_e, H, Hh, h0, nb_i_, blk_cnt, blk_idx, blk_val, e2m1_lut_, out_j);
          continue;
        }
#endif
        down_col_sparse_scalar(dp_e, ds_e, H, Hh, h0, h1, nb_i_, blk_cnt, blk_idx, blk_val, out_j);
      }
      return;
    }
    // Route-outer / h-inner streams one expert's contiguous [h0..h1) rows sequentially while keeping
    // its deinterleaved intermediate ge/go pinned in L1 cache.
    for (int j = 0; j < n; ++j) {
      const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
      const uint8_t* dp_e = dn_packed_l + e * (size_t)H * Ih;
      const uint8_t* ds_e = dn_scale_l + e * (size_t)H * Is;
      const float* ge = ge_.data() + r * Ih;
      const float* go = go_.data() + r * Ih;
      float* out_j = out + j * kRowBlock;
      const uint16_t* nz = nz_idx_.data() + r * (size_t)nb_i_;
      const int nzc = nz_cnt_[r];
      int h = h0;
#if CPU_MOE_X86
      if (use_avx512_) {
        float out4[4];
        for (; h + 4 <= h1; h += 4) {
          if (nzc == nb_i_) {
            dot4_dsfp4_avx512(dp_e + (size_t)h * Ih, ds_e + (size_t)h * Is, (size_t)Ih, (size_t)Is,
                              ge, go, I, e2m1_lut_, e8m0_lut_, h + 8 <= h1, out4);
          } else {
            dot4_dsfp4_sparse_avx512(dp_e + (size_t)h * Ih, ds_e + (size_t)h * Is, (size_t)Ih, (size_t)Is,
                                     ge, go, nz, nzc, e2m1_lut_, e8m0_lut_, h + 8 <= h1, out4);
          }
          out_j[h - h0] = out4[0];
          out_j[h - h0 + 1] = out4[1];
          out_j[h - h0 + 2] = out4[2];
          out_j[h - h0 + 3] = out4[3];
        }
      }
#endif
      for (; h < h1; ++h) {
        out_j[h - h0] = dot_(dp_e + (size_t)h * Ih, ds_e + (size_t)h * Is, ge, go, I, e2m1_lut_, e8m0_lut_);
      }
    }
  }

  bool supports_down_route_tile128() const override {
    return down_col_major_ && (p.H & 127) == 0;
  }

  void down_route_tile128(int layer, int e, int64_t r, int h0, float* out128) const override {
    const int H = p.H, I = p.I, Is = I / 32, Hh = H / 2;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    const uint8_t* dp_e = dn_packed_l + (size_t)e * (size_t)I * Hh;
    const uint8_t* ds_e = dn_scale_l + (size_t)e * (size_t)Is * H;
    const uint8_t* blk_cnt = nz_blk_cnt_.data() + (size_t)r * (size_t)nb_i_;
    const uint8_t* blk_idx = nz_blk_idx_.data() + (size_t)r * (size_t)I;
    const float* blk_val = nz_blk_val_.data() + (size_t)r * (size_t)I;
#if CPU_MOE_X86
    if (use_avx512_) {
      down_col_sparse_128_avx512(dp_e, ds_e, H, Hh, h0, nb_i_, blk_cnt, blk_idx, blk_val, e2m1_lut_, out128);
      return;
    }
    if (use_avx2_) {
      down_col_sparse_128_avx2(dp_e, ds_e, H, Hh, h0, nb_i_, blk_cnt, blk_idx, blk_val, e2m1_lut_, out128);
      return;
    }
#endif
    for (int sub = 0; sub < 4; ++sub) {
      down_col_sparse_scalar(dp_e, ds_e, H, Hh, h0 + sub * 32, h0 + (sub + 1) * 32, nb_i_,
                             blk_cnt, blk_idx, blk_val, out128 + sub * 32);
    }
  }

  bool rounds_routes() const override { return true; }

 private:
  dsdot_fn dot_;
#ifdef CPU_MOE_HAS_AVX512BF16
  bool use_avx512_bf16_ = false;
#endif
  bool use_avx512_ = false;
  bool use_avx2_ = false;
  bool down_col_major_ = false;
  int nb_i_ = 0;
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  float e2m1_lut_[16];
  float e8m0_lut_[256];
  AlignedVector<float> xe_, xo_, ge_, go_;
  std::vector<uint16_t> nz_idx_;
  std::vector<int> nz_cnt_;
  mutable std::vector<uint8_t> nz_blk_cnt_;
  mutable std::vector<uint8_t> nz_blk_idx_;
  mutable AlignedVector<float> nz_blk_val_;
};

}  // namespace

void repack_mxfp4_down_col(const uint8_t* src, uint8_t* dst, int E, int H, int I) {
  if (!src || !dst || E <= 0 || H <= 0 || I <= 0 || (H & 31) != 0 || (I & 31) != 0 || I > 65536 || I == H) {
    throw std::invalid_argument("repack_mxfp4_down_col: invalid pointers or geometry");
  }
  const size_t Ih = (size_t)(I / 2);
  if ((size_t)H > SIZE_MAX / Ih) {
    throw std::invalid_argument("repack_mxfp4_down_col: size overflow");
  }
  const size_t per_e = (size_t)H * Ih;
  if ((size_t)E > SIZE_MAX / per_e) {
    throw std::invalid_argument("repack_mxfp4_down_col: size overflow");
  }
  const size_t need_bytes = (size_t)E * per_e;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
  const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t diff = (sa >= da) ? (sa - da) : (da - sa);
  if (diff < need_bytes) {
    throw std::invalid_argument("repack_mxfp4_down_col: src and dst byte ranges overlap");
  }
  const size_t Hh = (size_t)(H / 2);
  const int n_tiles = H / 32;
  // Cache-blocked L1 tile [64 channels x 16 bytes]: reads contiguous source bytes and
  // writes contiguous 16-byte rows into dst[e, i, hb*16 .. hb*16+15].
  constexpr size_t kPBlk = 32;  // 32 byte-pairs = 64 i-channels
  uint8_t tile[2 * kPBlk][16];
  for (int e = 0; e < E; ++e) {
    const uint8_t* src_e = src + (size_t)e * (size_t)H * Ih;
    uint8_t* dst_e = dst + (size_t)e * (size_t)I * Hh;
    for (int hb = 0; hb < n_tiles; ++hb) {
      const size_t tile_off = (size_t)hb * 16;
      for (size_t p0 = 0; p0 < Ih; p0 += kPBlk) {
        const size_t p1 = std::min(Ih, p0 + kPBlk);
        const size_t np = p1 - p0;
        for (int k = 0; k < 16; ++k) {
          const uint8_t* row_lo = src_e + (size_t)(hb * 32 + k) * Ih + p0;
          const uint8_t* row_hi = src_e + (size_t)(hb * 32 + 16 + k) * Ih + p0;
          for (size_t dp = 0; dp < np; ++dp) {
            const uint8_t blo = row_lo[dp];
            const uint8_t bhi = row_hi[dp];
            tile[2 * dp][k] = static_cast<uint8_t>((blo & 0x0Fu) | ((bhi & 0x0Fu) << 4));
            tile[2 * dp + 1][k] = static_cast<uint8_t>((blo >> 4) | (bhi & 0xF0u));
          }
        }
        for (size_t di = 0; di < 2 * np; ++di) {
          std::memcpy(dst_e + (2 * p0 + di) * Hh + tile_off, tile[di], 16);
        }
      }
    }
  }
}

std::unique_ptr<MoeFormat> make_ds_fp4_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<DsFp4Format>(p, a);
}

std::unique_ptr<MoeFormat> make_mxfp4_crelu2_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<Mxfp4Crelu2Format>(p, a);
}

}  // namespace freetoken::cpu_moe
