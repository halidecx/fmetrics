#ifndef FMETRICS_SIMD_X86_H
#define FMETRICS_SIMD_X86_H

#if defined(__AVX2__)
#include <immintrin.h>
#define FM_X86 1
#define FM_AVX2 1
#define FM_VW 8
typedef __m256 fm_vf;
typedef __m256i fm_vi;
#define FM_LD(p) _mm256_loadu_ps(p)
#define FM_ST(p, v) _mm256_storeu_ps((p), (v))
#define FM_SET(x) _mm256_set1_ps(x)
#define FM_ZERO() _mm256_setzero_ps()
#define FM_ADD(a, b) _mm256_add_ps((a), (b))
#define FM_SUB(a, b) _mm256_sub_ps((a), (b))
#define FM_MUL(a, b) _mm256_mul_ps((a), (b))
#define FM_DIV(a, b) _mm256_div_ps((a), (b))
#define FM_MAX(a, b) _mm256_max_ps((a), (b))
#define FM_MIN(a, b) _mm256_min_ps((a), (b))
#define FM_SQRT(a) _mm256_sqrt_ps(a)
#define FM_RCP0(a) _mm256_rcp_ps(a)
#define FM_AND(a, b) _mm256_and_ps((a), (b))
#define FM_ANDNOT(a, b) _mm256_andnot_ps((a), (b))
#define FM_XOR(a, b) _mm256_xor_ps((a), (b))
#define FM_OR(a, b) _mm256_or_ps((a), (b))
#define FM_CAST_FI(a) _mm256_castps_si256(a)
#define FM_CAST_IF(a) _mm256_castsi256_ps(a)
#define FM_CVT_IF(a) _mm256_cvtepi32_ps(a)
#define FM_ISET(x) _mm256_set1_epi32(x)
#define FM_IADD(a, b) _mm256_add_epi32((a), (b))
#define FM_ISUB(a, b) _mm256_sub_epi32((a), (b))
#if defined(__FMA__)
#define FM_FMA(a, b, c) _mm256_fmadd_ps((b), (c), (a))
#define FM_FMS(a, b, c) _mm256_fnmadd_ps((b), (c), (a))
#else
#define FM_FMA(a, b, c) FM_ADD((a), FM_MUL((b), (c)))
#define FM_FMS(a, b, c) FM_SUB((a), FM_MUL((b), (c)))
#endif
static inline float fm_hsum(fm_vf v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
static inline fm_vf fm_rcp(fm_vf v) {
    fm_vf r = FM_RCP0(v);
    return FM_MUL(r, FM_FMS(FM_SET(2.0f), v, r));
}
#elif defined(__SSE2__)
#include <emmintrin.h>
#define FM_X86 1
#define FM_AVX2 0
#define FM_VW 4
typedef __m128 fm_vf;
typedef __m128i fm_vi;
#define FM_LD(p) _mm_loadu_ps(p)
#define FM_ST(p, v) _mm_storeu_ps((p), (v))
#define FM_SET(x) _mm_set1_ps(x)
#define FM_ZERO() _mm_setzero_ps()
#define FM_ADD(a, b) _mm_add_ps((a), (b))
#define FM_SUB(a, b) _mm_sub_ps((a), (b))
#define FM_MUL(a, b) _mm_mul_ps((a), (b))
#define FM_DIV(a, b) _mm_div_ps((a), (b))
#define FM_MAX(a, b) _mm_max_ps((a), (b))
#define FM_MIN(a, b) _mm_min_ps((a), (b))
#define FM_SQRT(a) _mm_sqrt_ps(a)
#define FM_RCP0(a) _mm_rcp_ps(a)
#define FM_AND(a, b) _mm_and_ps((a), (b))
#define FM_ANDNOT(a, b) _mm_andnot_ps((a), (b))
#define FM_XOR(a, b) _mm_xor_ps((a), (b))
#define FM_OR(a, b) _mm_or_ps((a), (b))
#define FM_CAST_FI(a) _mm_castps_si128(a)
#define FM_CAST_IF(a) _mm_castsi128_ps(a)
#define FM_CVT_IF(a) _mm_cvtepi32_ps(a)
#define FM_ISET(x) _mm_set1_epi32(x)
#define FM_IADD(a, b) _mm_add_epi32((a), (b))
#define FM_ISUB(a, b) _mm_sub_epi32((a), (b))
#define FM_FMA(a, b, c) FM_ADD((a), FM_MUL((b), (c)))
#define FM_FMS(a, b, c) FM_SUB((a), FM_MUL((b), (c)))
static inline float fm_hsum(fm_vf v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
static inline fm_vf fm_rcp(fm_vf v) {
    fm_vf r = FM_RCP0(v);
    return FM_MUL(r, FM_FMS(FM_SET(2.0f), v, r));
}
#else
#define FM_X86 0
#define FM_AVX2 0
#define FM_VW 4
#endif

#if FM_X86
#define FM_ABS(a) FM_ANDNOT(FM_SET(-0.0f), (a))
#define FM_SGN(a) FM_AND((a), FM_SET(-0.0f))
#endif

#endif
