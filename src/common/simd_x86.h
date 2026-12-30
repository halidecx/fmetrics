#ifndef FMETRICS_SIMD_X86_H
#define FMETRICS_SIMD_X86_H

#if defined(__AVX2__)
#include <immintrin.h>
#define FM_X86 1
#define FM_AVX2 1
#define FM_VW 8
typedef __m256 fm_vf;
typedef __m256i fm_vi;
#define FM_OP(x) _mm256_##x
#define FM_CAST_FI(a) _mm256_castps_si256(a)
#define FM_CAST_IF(a) _mm256_castsi256_ps(a)
#elif defined(__SSE2__)
#include <emmintrin.h>
#define FM_X86 1
#define FM_AVX2 0
#define FM_VW 4
typedef __m128 fm_vf;
typedef __m128i fm_vi;
#define FM_OP(x) _mm_##x
#define FM_CAST_FI(a) _mm_castps_si128(a)
#define FM_CAST_IF(a) _mm_castsi128_ps(a)
#else
#define FM_X86 0
#define FM_AVX2 0
#define FM_VW 4
#endif

#if FM_X86
#define FM_LD(p) FM_OP(loadu_ps)(p)
#define FM_ST(p, v) FM_OP(storeu_ps)((p), (v))
#define FM_SET(x) FM_OP(set1_ps)(x)
#define FM_ZERO() FM_OP(setzero_ps)()
#define FM_ADD(a, b) FM_OP(add_ps)((a), (b))
#define FM_SUB(a, b) FM_OP(sub_ps)((a), (b))
#define FM_MUL(a, b) FM_OP(mul_ps)((a), (b))
#define FM_MAX(a, b) FM_OP(max_ps)((a), (b))
#define FM_MIN(a, b) FM_OP(min_ps)((a), (b))
#define FM_SQRT(a) FM_OP(sqrt_ps)(a)
#define FM_RCP0(a) FM_OP(rcp_ps)(a)
#define FM_AND(a, b) FM_OP(and_ps)((a), (b))
#define FM_ANDNOT(a, b) FM_OP(andnot_ps)((a), (b))
#define FM_XOR(a, b) FM_OP(xor_ps)((a), (b))
#define FM_OR(a, b) FM_OP(or_ps)((a), (b))
#define FM_CVT_IF(a) FM_OP(cvtepi32_ps)(a)
#define FM_ISET(x) FM_OP(set1_epi32)(x)
#define FM_IADD(a, b) FM_OP(add_epi32)((a), (b))
#define FM_ISUB(a, b) FM_OP(sub_epi32)((a), (b))
#define FM_ABS(a) FM_ANDNOT(FM_SET(-0.0f), (a))
#define FM_SGN(a) FM_AND((a), FM_SET(-0.0f))
#if FM_AVX2 && defined(__FMA__)
#define FM_FMA(a, b, c) _mm256_fmadd_ps((b), (c), (a))
#define FM_FMS(a, b, c) _mm256_fnmadd_ps((b), (c), (a))
#else
#define FM_FMA(a, b, c) FM_ADD((a), FM_MUL((b), (c)))
#define FM_FMS(a, b, c) FM_SUB((a), FM_MUL((b), (c)))
#endif
static inline float fm_hsum(fm_vf v) {
#if FM_AVX2
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
#else
    __m128 s = v;
#endif
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
static inline fm_vf fm_rcp(fm_vf v) {
    fm_vf r = FM_RCP0(v);
    return FM_MUL(r, FM_FMS(FM_SET(2.0f), v, r));
}
#endif

#endif
