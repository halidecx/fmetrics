/*
 * Copyright © 2026, Halide Compression, LLC.
 * All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "../common/color.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define BA_NEON 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define BA_FP16 1
typedef float16_t f16;
#endif
#endif
#if defined(BA_FP16) || FM_X86
#define BA_SIMD 1
#endif
#include "../common/util.h"
#include "../fmetrics.h"
#include "internal.h"
#define NOINLINE __attribute__((noinline))
#define AINLINE static inline __attribute__((always_inline))
#define R restrict
static bool img_alloc(ImageF *im, size_t x, size_t y, ScratchBuffer *s) {
    im->x = x; im->y = y;
    if (!(im->p = scratch_alloc(s, (x * y + 16) * sizeof(float)))) return 0;
    memset(im->p + x * y, 0, 16 * sizeof(float)); return 1;
}
static bool img3_alloc(Image3F *im, size_t x, size_t y, ScratchBuffer *s) {
    for (int c = 0; c < 3; c++) if (!img_alloc(&im->c[c], x, y, s)) return 0;
    return 1;
}
static inline size_t align8(size_t n) { return (n + 7) & ~(size_t)7; }
static inline size_t minz(size_t a, size_t b) { return a < b ? a : b; }
static inline float sqf(float s) { return s * s; }
static inline size_t mirror_idx(int x, size_t n) {
    while (x < 0 || x >= (int)n) x = x < 0 ? -x - 1 : 2 * (int)n - 1 - x;
    return (size_t)x;
}
static inline float fmaxclamp(float v, float m) {
    float c = v > m ? m : v < -m ? -m : v; return (v - c) * 0.724216145665f + c;
}
static inline float remove_range(float w, float x) {
    return x > w ? x - w : x < -w ? x + w : 0;
}
static inline float amplify_range(float w, float x) {
    return x > w ? x + w : x < -w ? x - w : 2 * x;
}
static inline void store_min3(float v, float *m0, float *m1, float *m2) {
    if (v >= *m2) return;
    if (v < *m0) { *m2 = *m1; *m1 = *m0; *m0 = v; }
    else if (v < *m1) { *m2 = *m1; *m1 = v; } else *m2 = v;
}
#define FUZZY_ERODE(p, st, yb, w, h, x, y, res) do { \
    float e0 = (float)(p)[((y) - (yb)) * (st) + (x)], e1 = 2 * e0, e2 = e1; \
    for (int dy = -1; dy <= 1; dy++) { \
        if ((dy < 0 && (y) < 3) || (dy > 0 && (y) + 3 >= (h))) continue; \
        size_t ny = (size_t)((ptrdiff_t)(y) + dy * 3) - (yb); \
        for (int dx = -1; dx <= 1; dx++) \
            if ((dx || dy) && !(dx < 0 && (x) < 3) && \
                !(dx > 0 && (x) + 3 >= (w))) \
                store_min3((float)(p)[ny * (st) + \
                           (size_t)((ptrdiff_t)(x) + dx * 3)], &e0, &e1, &e2); \
    } \
    (res) = 0.45f * e0 + 0.3f * e1 + 0.25f * e2; \
} while (0)
static inline float mask_combine_dcv(float m, float acv, float dcv) {
    float va = (GLOBAL_SCALE) *
        (1 + 2.5485944793f / (0.451936922203f * m + 0.829591754942f));
    float vd = (GLOBAL_SCALE) *
        (1 + 0.505054525019f / (3.87449418804f * m + 0.20025578522f));
    return sqrtf(fmaxf(0, dcv * vd * vd + acv * va * va));
}
#define OPSIN_B0 1.7557483643287353f
#define OPSIN_B2 12.226454707163354f
static const double MALTA_W[6] = {W_UHF_MALTA, W_UHF_MALTA_X, W_HF_MALTA,
                                  W_HF_MALTA_X, W_MF_MALTA, W_MF_MALTA_X};
static const double MALTA_N[6] = {NORM_1_UHF, NORM_1_UHF_X, NORM_1_HF,
                                  NORM_1_HF_X, NORM_1_MF, NORM1_MF_X};
static const float OPSIN_M[8] = {
    0.29956550340058319f, 0.63373087833825936f, 0.077705617820981968f,
    0.22158691104574774f, 0.69391388044116142f, 0.0987313588422f,
    0.02f, 0.20480129041026129f};
static const float LSCALE[3] = {33.832837186260f, 14.458268100570f,
                                49.87984651440f};
#ifdef BA_NEON
typedef float32x4_t fm_vf;
#define FM_LD(p) vld1q_f32(p)
#define FM_ST(p, v) vst1q_f32((p), (v))
#define FM_SET(x) vdupq_n_f32(x)
#define FM_ZERO() vdupq_n_f32(0)
#define FM_ADD(a, b) vaddq_f32((a), (b))
#define FM_SUB(a, b) vsubq_f32((a), (b))
#define FM_MUL(a, b) vmulq_f32((a), (b))
#define FM_FMA(a, b, c) vfmaq_f32((a), (b), (c))
#define FM_MAX(a, b) vmaxq_f32((a), (b))
#define FM_SQRT(a) vsqrtq_f32(a)
#define FM_CAST_FI(a) vreinterpretq_s32_f32(a)
#define FM_ISUB(a, b) vsubq_s32((a), (b))
#define FM_ISET(x) vdupq_n_s32(x)
#define FM_CVT_IF(a) vcvtq_f32_s32(a)
AINLINE void v_zip2(fm_vf a, fm_vf b, fm_vf *o0, fm_vf *o1) {
    *o0 = vzip1q_f32(a, b); *o1 = vzip2q_f32(a, b);
}
#elif FM_X86
AINLINE void v_deint2(fm_vf a, fm_vf b, fm_vf *e, fm_vf *o) {
#if FM_AVX2
    fm_vf u = _mm256_shuffle_ps(a, b, 0x88), v = _mm256_shuffle_ps(a, b, 0xdd);
    *e = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(u), 0xd8));
    *o = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xd8));
#else
    *e = _mm_shuffle_ps(a, b, 0x88); *o = _mm_shuffle_ps(a, b, 0xdd);
#endif
}
AINLINE void v_zip2(fm_vf a, fm_vf b, fm_vf *o0, fm_vf *o1) {
#if FM_AVX2
    fm_vf lo = _mm256_unpacklo_ps(a, b), hi = _mm256_unpackhi_ps(a, b);
    *o0 = _mm256_permute2f128_ps(lo, hi, 0x20);
    *o1 = _mm256_permute2f128_ps(lo, hi, 0x31);
#else
    *o0 = _mm_unpacklo_ps(a, b); *o1 = _mm_unpackhi_ps(a, b);
#endif
}
#endif
static void load_rgb_row(const FmetricsImg *src, size_t y, float *R c0,
                         float *R c1, float *R c2) {
    size_t w = src->width, x = 0;
    const uint8_t *rp = (const uint8_t *)src->data + y * src->stride;
    if (src->format == FMETRICS_PIX_FMT_RGB_FLOAT) {
#ifdef BA_NEON
        for (; x + 4 <= w; x += 4) {
            float32x4x3_t t = fmetrics_load4(rp + x * 12);
            FM_ST(c0 + x, t.val[0]); FM_ST(c1 + x, t.val[1]);
            FM_ST(c2 + x, t.val[2]);
        }
#elif FM_X86
        for (; x + 4 <= w; x += 4) {
            float t[12]; memcpy(t, rp + x * 12, sizeof(t));
            __m128 a = _mm_loadu_ps(t), b = _mm_loadu_ps(t + 4);
            __m128 c = _mm_loadu_ps(t + 8), ab = _mm_shuffle_ps(a, b, 0x19);
            __m128 bc = _mm_shuffle_ps(b, c, 0x9e);
            _mm_storeu_ps(c0 + x, _mm_shuffle_ps(a, bc, 0x8c));
            _mm_storeu_ps(c1 + x, _mm_shuffle_ps(ab, bc, 0xdc));
            _mm_storeu_ps(c2 + x, _mm_shuffle_ps(ab, c, 0xc9));
        }
#endif
        for (; x < w; x++) {
            float rgb[3]; memcpy(rgb, rp + x * 12, sizeof(rgb));
            c0[x] = rgb[0]; c1[x] = rgb[1]; c2[x] = rgb[2];
        }
    } else for (; x < w; x++)
        c0[x] = SRGB_LUT[rp[x * 3]], c1[x] = SRGB_LUT[rp[x * 3 + 1]],
        c2[x] = SRGB_LUT[rp[x * 3 + 2]];
}
static void sub2_row(const float *R r0, const float *R r1, float *R o,
                     size_t w) {
    size_t w2 = w / 2, ox = 0;
    if (r1) {
#ifdef BA_NEON
        for (; ox + 4 <= w2; ox += 4)
            FM_ST(o + ox, vmulq_n_f32(vpaddq_f32(
                FM_ADD(FM_LD(r0 + 2 * ox), FM_LD(r1 + 2 * ox)),
                FM_ADD(FM_LD(r0 + 2 * ox + 4), FM_LD(r1 + 2 * ox + 4))),
                0.25f));
#elif FM_X86
        fm_vf v25 = FM_SET(0.25f);
        for (; ox + FM_VW <= w2; ox += FM_VW) {
            fm_vf a = FM_ADD(FM_LD(r0 + 2 * ox), FM_LD(r1 + 2 * ox));
            fm_vf b = FM_ADD(FM_LD(r0 + 2 * ox + FM_VW),
                             FM_LD(r1 + 2 * ox + FM_VW));
#if FM_AVX2
            fm_vf h = _mm256_hadd_ps(a, b);
            FM_ST(o + ox, FM_MUL(_mm256_castpd_ps(_mm256_permute4x64_pd(
                                 _mm256_castps_pd(h), 0xd8)), v25));
#else
            fm_vf ev, od; v_deint2(a, b, &ev, &od);
            FM_ST(o + ox, FM_MUL(FM_ADD(ev, od), v25));
#endif
        }
#endif
        for (; ox < w2; ox++)
            o[ox] = 0.25f * (r0[2 * ox] + r0[2 * ox + 1] +
                             r1[2 * ox] + r1[2 * ox + 1]);
        if (w & 1) o[w2] = 0.5f * (r0[w - 1] + r1[w - 1]);
    } else {
        for (; ox < w2; ox++) o[ox] = 0.5f * (r0[2 * ox] + r0[2 * ox + 1]);
        if (w & 1) o[w2] = r0[w - 1];
    }
}
#ifdef BA_SIMD
static const float K33_Q[5] = {0.2342472f, 0.2078698f, 0.1121562f,
                               0.0607333f, 0.0021171f};
static inline float kb_w(int j, int p, int n, float m0, float mp, float me,
                         const float *kf) {
    float kv = kf[j < p ? p - j : j - p];
    return j == 0 ? kv * m0 : j == n - 2 ? kv * mp : j == n - 1 ? kv * me : kv;
}
typedef struct { float w[3]; size_t y[3]; } Down2W;
static Down2W down2_w(size_t i, size_t n, size_t full, float m0, float m1) {
    if (!i) {
        float d = 0.5f * m0 + 0.25f;
        return (Down2W){{0, 0.5f * m0 / d, 0.25f / d}, {0, 0, 1}};
    }
    if (i + 1 == n) {
        if (!(full & 1))
            return (Down2W){{0, 1, 0}, {full - 1, full - 1, full - 1}};
        float d = 0.25f + 0.5f * m1;
        return (Down2W){{0.25f / d, 0.5f * m1 / d, 0},
                        {full - 2, full - 1, full - 1}};
    }
    float wp = i + 2 == n && 2 * i + 1 == full - 1 ? 0.25f * m1 : 0.25f;
    float d = 0.75f + wp;
    return (Down2W){{0.25f / d, 0.5f / d, wp / d},
                    {2 * i - 1, 2 * i, 2 * i + 1}};
}
#ifdef BA_FP16
typedef f16 wt, pt;
typedef float16x8_t wv, b7k_t;
typedef uint16x8_t wsgn_t;
typedef fm_vf b9k_t;
#define WW 8
#define BA_S 16.0f
#define BA_SUP 0.125f
#define WLD(p) vld1q_f16(p)
#define WST(p, v) vst1q_f16((p), (v))
#define PLD WLD
#define PST WST
#define WCVTF(x) ((float)(x))
#define WCVTT(x) ((f16)(x))
#define PCVTF WCVTF
#define PCVTT WCVTT
#define WSET(x) vdupq_n_f16((f16)(x))
#define WADD(a, b) vaddq_f16((a), (b))
#define WSUB(a, b) vsubq_f16((a), (b))
#define WMUL(a, b) vmulq_f16((a), (b))
#define WFMA(a, b, c) vfmaq_f16((a), (b), (c))
#define WMIN(a, b) vminq_f16((a), (b))
#define WMAX(a, b) vmaxq_f16((a), (b))
#define WABS(a) vabsq_f16(a)
#define w_sqrt_fast(v) vsqrtq_f16(v)
#define w_sgn(a) vandq_u16(vreinterpretq_u16_f16(a), vdupq_n_u16(0x8000u))
#define w_xor(a, s) vreinterpretq_f16_u16(veorq_u16( \
    vreinterpretq_u16_f16(a), (s)))
#define w_or(a, s) vreinterpretq_f16_u16(vorrq_u16( \
    vreinterpretq_u16_f16(a), (s)))
#define F_SHIFT1(p, c) vextq_f32((p), (c), 3)
#define W_SHIFT1(p, c) vextq_f16((p), (c), 7)
AINLINE fm_vf fm_rcp(fm_vf v) {
    fm_vf r = vrecpeq_f32(v); return FM_MUL(r, vrecpsq_f32(v, r));
}
AINLINE wv w_rcp(wv v) {
    wv r = vrecpeq_f16(v); return WMUL(r, vrecpsq_f16(v, r));
}
AINLINE void w_deint2(wv a, wv b, wv *e, wv *o) {
    *e = vuzp1q_f16(a, b); *o = vuzp2q_f16(a, b);
}
AINLINE void w_zip2(wv a, wv b, wv *o0, wv *o1) {
    *o0 = vzip1q_f16(a, b); *o1 = vzip2q_f16(a, b);
}
#define N_PAIR(T2, LD2, FMA, MUL, ADD, rm, r0, rp, x, v5, v25, ev, od) do { \
    T2 am = LD2((rm) + (x)), a0 = LD2((r0) + (x)), ap = LD2((rp) + (x)); \
    *(ev) = FMA(MUL(a0.val[0], v5), ADD(am.val[0], ap.val[0]), v25); \
    *(od) = FMA(MUL(a0.val[1], v5), ADD(am.val[1], ap.val[1]), v25); \
} while (0)
#define F_PAIR(rm, r0, rp, x, v5, v25, ev, od) N_PAIR(float32x4x2_t, \
    vld2q_f32, FM_FMA, FM_MUL, FM_ADD, rm, r0, rp, x, v5, v25, ev, od)
#define W_PAIR(rm, r0, rp, x, v5, v25, ev, od) N_PAIR(float16x8x2_t, \
    vld2q_f16, WFMA, WMUL, WADD, rm, r0, rp, x, v5, v25, ev, od)
AINLINE b9k_t b9k_init(void) { return FM_LD(K33_Q); }
AINLINE fm_vf b9_v(fm_vf c, fm_vf p1, fm_vf p2, fm_vf p3, fm_vf p4, b9k_t k) {
    fm_vf s = vfmaq_laneq_f32(vmulq_laneq_f32(c, k, 0), p1, k, 1);
    return vfmaq_n_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(s, p2, k, 2), p3, k, 3),
                       p4, K33_Q[4]);
}
AINLINE b7k_t b7k_init(const float kf[4]) {
    f16 t[8] = {(f16)kf[0], (f16)kf[1], (f16)kf[2], (f16)kf[3]}; return WLD(t);
}
AINLINE wv b7_v(wv c, wv p1, wv p2, wv p3, b7k_t k) {
    wv s = vfmaq_laneq_f16(vmulq_laneq_f16(c, k, 0), p1, k, 1);
    return vfmaq_laneq_f16(vfmaq_laneq_f16(s, p2, k, 2), p3, k, 3);
}
AINLINE void dcv_store4(float *d, fm_vf v0, fm_vf v1, fm_vf v2, fm_vf v3) {
    float32x4x4_t t = {{v0, v1, v2, v3}}; vst4q_f32(d, t);
}
AINLINE void erode_store(float *dmr, const float *dcv, wv ac, wv va2, wv vd2) {
#define CVL(v) vcvt_f32_f16(vget_low_f16(v))
#define CVH(v) vcvt_high_f32_f16(v)
    fm_vf z = FM_ZERO();
    FM_ST(dmr, FM_SQRT(FM_MAX(z, FM_FMA(FM_MUL(FM_LD(dcv), CVL(vd2)),
                                        CVL(ac), CVL(va2)))));
    FM_ST(dmr + 4, FM_SQRT(FM_MAX(z, FM_FMA(FM_MUL(FM_LD(dcv + 4), CVH(vd2)),
                                            CVH(ac), CVH(va2)))));
#undef CVL
#undef CVH
}
#else
#if FM_AVX2
#define FM_RSQRT0(a) _mm256_rsqrt_ps(a)
#else
#define FM_RSQRT0(a) _mm_rsqrt_ps(a)
#endif
#if FM_AVX2 && defined(__F16C__)
typedef uint16_t pt;
#define PLD(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
#define PST(p, v) _mm_storeu_si128((__m128i *)(p), \
    _mm256_cvtps_ph((v), _MM_FROUND_TO_NEAREST_INT))
#define PCVTF(x) _cvtsh_ss(x)
#define PCVTT(x) _cvtss_sh((x), _MM_FROUND_TO_NEAREST_INT)
#else
typedef float pt;
#define PLD FM_LD
#define PST FM_ST
#define PCVTF(x) (x)
#define PCVTT(x) (x)
#endif
typedef float wt;
typedef fm_vf wv, wsgn_t;
typedef struct { fm_vf v[5]; } b9k_t;
typedef struct { wv v[4]; } b7k_t;
#define WW FM_VW
#define BA_S 1.0f
#define BA_SUP 1.0f
#define WLD FM_LD
#define WST FM_ST
#define WCVTF(x) (x)
#define WCVTT(x) (x)
#define WSET FM_SET
#define WADD FM_ADD
#define WSUB FM_SUB
#define WMUL(a, b) FM_MUL((a), (b))
#define WFMA FM_FMA
#define WMIN FM_MIN
#define WMAX FM_MAX
#define WABS FM_ABS
#define w_rcp FM_RCP0
#define w_sqrt_fast(v) FM_MUL((v), FM_RSQRT0(FM_ADD((v), FM_SET(1e-20f))))
#define w_sgn FM_SGN
#define w_xor FM_XOR
#define w_or FM_OR
#define w_deint2 v_deint2
#define w_zip2 v_zip2
#define F_SHIFT1 v_shift1
#define W_SHIFT1 v_shift1
AINLINE fm_vf v_shift1(fm_vf p, fm_vf c) {
#if FM_AVX2
    __m256i t = _mm256_permute2x128_si256(FM_CAST_FI(p), FM_CAST_FI(c), 0x21);
    return FM_CAST_IF(_mm256_alignr_epi8(FM_CAST_FI(c), t, 12));
#else
    return _mm_shuffle_ps(_mm_shuffle_ps(p, c, 0x4f), c, 0x98);
#endif
}
#define X_PAIR(LD, rm, r0, rp, x, v5, v25, ev, od) do { \
    fm_vf a = FM_FMA(FM_MUL(LD((r0) + (x)), v5), \
                     FM_ADD(LD((rm) + (x)), LD((rp) + (x))), v25); \
    fm_vf b = FM_FMA(FM_MUL(LD((r0) + (x) + FM_VW), v5), \
                     FM_ADD(LD((rm) + (x) + FM_VW), LD((rp) + (x) + FM_VW)), \
                     v25); \
    v_deint2(a, b, (ev), (od)); \
} while (0)
#define F_PAIR(rm, r0, rp, x, v5, v25, ev, od) \
    X_PAIR(FM_LD, rm, r0, rp, x, v5, v25, ev, od)
#define P_PAIR(rm, r0, rp, x, v5, v25, ev, od) \
    X_PAIR(PLD, rm, r0, rp, x, v5, v25, ev, od)
AINLINE b9k_t b9k_init(void) {
    return (b9k_t){{FM_SET(K33_Q[0]), FM_SET(K33_Q[1]), FM_SET(K33_Q[2]),
                    FM_SET(K33_Q[3]), FM_SET(K33_Q[4])}};
}
AINLINE fm_vf b9_v(fm_vf c, fm_vf p1, fm_vf p2, fm_vf p3, fm_vf p4, b9k_t k) {
    return FM_FMA(FM_FMA(FM_FMA(FM_FMA(FM_MUL(c, k.v[0]), p1, k.v[1]),
                                p2, k.v[2]), p3, k.v[3]), p4, k.v[4]);
}
AINLINE b7k_t b7k_init(const float kf[4]) {
    return (b7k_t){{WSET(kf[0]), WSET(kf[1]), WSET(kf[2]), WSET(kf[3])}};
}
AINLINE wv b7_v(wv c, wv p1, wv p2, wv p3, b7k_t k) {
    return WFMA(WFMA(WFMA(WMUL(c, k.v[0]), p1, k.v[1]), p2, k.v[2]),
                p3, k.v[3]);
}
AINLINE void interleave4(fm_vf d0, fm_vf d1, fm_vf d2, fm_vf d3, fm_vf o[4]) {
#if FM_AVX2
    fm_vf t0 = _mm256_unpacklo_ps(d0, d1), t1 = _mm256_unpackhi_ps(d0, d1);
    fm_vf t2 = _mm256_unpacklo_ps(d2, d3), t3 = _mm256_unpackhi_ps(d2, d3);
    fm_vf u0 = _mm256_shuffle_ps(t0, t2, 0x44);
    fm_vf u1 = _mm256_shuffle_ps(t0, t2, 0xee);
    fm_vf u2 = _mm256_shuffle_ps(t1, t3, 0x44);
    fm_vf u3 = _mm256_shuffle_ps(t1, t3, 0xee);
    o[0] = _mm256_permute2f128_ps(u0, u1, 0x20);
    o[1] = _mm256_permute2f128_ps(u2, u3, 0x20);
    o[2] = _mm256_permute2f128_ps(u0, u1, 0x31);
    o[3] = _mm256_permute2f128_ps(u2, u3, 0x31);
#else
    o[0] = d0; o[1] = d1; o[2] = d2; o[3] = d3;
    _MM_TRANSPOSE4_PS(o[0], o[1], o[2], o[3]);
#endif
}
AINLINE void dcv_store4(float *d, fm_vf v0, fm_vf v1, fm_vf v2, fm_vf v3) {
    fm_vf o[4]; interleave4(v0, v1, v2, v3, o);
    for (size_t p = 0; p < 4; p++) FM_ST(d + p * FM_VW, o[p]);
}
AINLINE void erode_store(float *dmr, const float *dcv, wv ac, wv va2, wv vd2) {
    FM_ST(dmr, FM_SQRT(FM_MAX(FM_ZERO(), FM_FMA(FM_MUL(FM_LD(dcv), vd2),
                                                ac, va2))));
}
#endif
#define HBLUR_EDGE(T, RAD, CVTF, CVTT, WEXPR) do { \
    for (size_t x = x0; x < x1; x++) { \
        int a = x < (RAD) ? 0 : (int)x - (RAD); \
        int b = (int)minz(x + (RAD), n - 1); float sum = 0, wsum = 0; \
        for (int j = a; j <= b; j++) { \
            float kv = (WEXPR); sum += CVTF(r[j]) * kv; wsum += kv; \
        } \
        dst[x] = CVTT(sum / wsum); \
    } \
} while (0)
#define VBLUR_EDGE(T, RAD, IDX, CVTF, CVTT, WEXPR, W, H) do { \
    int y0 = y < (RAD) ? 0 : (int)y - (RAD), cnt = 0; \
    int y1 = (int)minz(y + (RAD), (H) - 1); \
    const T *rp[2 * (RAD) + 1]; float kw[2 * (RAD) + 1], wsum = 0; \
    for (int j = y0; j <= y1; j++) \
        rp[cnt] = ring + (IDX) * st, wsum += (kw[cnt++] = (WEXPR)); \
    for (int j = 0; j < cnt; j++) kw[j] /= wsum; \
    for (size_t x = 0; x < (W); x++) { \
        float s = CVTF(rp[0][x]) * kw[0]; \
        for (int j = 1; j < cnt; j++) s += CVTF(rp[j][x]) * kw[j]; \
        dst[x] = CVTT(s); \
    } \
} while (0)
#define RING_PTRS(rp, ring, st, y, RAD, M) do { \
    (rp)[0] = (ring) + ((y) M) * (st); \
    for (size_t d = 1; d <= (RAD); d++) \
        (rp)[2 * d - 1] = (ring) + (((y) - d) M) * (st), \
        (rp)[2 * d] = (ring) + (((y) + d) M) * (st); \
} while (0)
#define B3T(C, k) (dw.w[0] * C(rm[k]) + dw.w[1] * C(r0[k]) + dw.w[2] * C(rp[k]))
#define DEF_DOWN2(NAME, ST, DT, VT, STEP, PAIR, SHIFT, DSET, DST, DADD, DMUL, \
                  DFMA, SC, DC) \
NOINLINE static void NAME(const ST *src, size_t mask, size_t st, DT *R dst, \
                          size_t w, size_t hw, Down2W dw, float m0, float m1) \
{ \
    const ST *rm = src + (dw.y[0] & mask) * st; \
    const ST *r0 = src + (dw.y[1] & mask) * st; \
    const ST *rp = src + (dw.y[2] & mask) * st; \
    float v0 = B3T(SC, 0) * m0, v1 = B3T(SC, 1); \
    dst[0] = DC((0.5f * v0 + 0.25f * v1) / (0.5f * m0 + 0.25f)); \
    size_t hend = hw - (m1 != 1 ? 2 : 1), i = 1; \
    if (dw.w[1] == 0.5f) { \
        VT pod = DSET(v1), v5 = DSET(0.5f), v25 = DSET(0.25f); \
        for (; i + (STEP) <= hend; i += (STEP)) { \
            VT ev, od; PAIR(rm, r0, rp, 2 * i, v5, v25, &ev, &od); \
            DST(dst + i, DFMA(DMUL(ev, v5), DADD(SHIFT(pod, od), od), v25)); \
            pod = od; \
        } \
    } \
    for (; i < hend; i++) \
        dst[i] = DC(0.5f * B3T(SC, 2 * i) + \
                    0.25f * (B3T(SC, 2 * i - 1) + B3T(SC, 2 * i + 1))); \
    if (m1 != 1) { \
        size_t x2 = 2 * (hw - 2); \
        float wp = x2 + 1 == w - 1 ? 0.25f * m1 : 0.25f; \
        dst[hw - 2] = DC((0.25f * B3T(SC, x2 - 1) + 0.5f * B3T(SC, x2) + \
                          wp * B3T(SC, x2 + 1)) / (0.75f + wp)); \
    } \
    dst[hw - 1] = DC(w & 1 ? (0.25f * B3T(SC, w - 2) + \
                              0.5f * m1 * B3T(SC, w - 1)) / \
                             (0.25f + 0.5f * m1) : B3T(SC, w - 1)); \
}
#define ID_F(x) (x)
DEF_DOWN2(down2_f, float, float, fm_vf, FM_VW, F_PAIR, F_SHIFT1, FM_SET, FM_ST,
          FM_ADD, FM_MUL, FM_FMA, ID_F, ID_F)
#ifdef BA_FP16
DEF_DOWN2(down2_wf, wt, wt, wv, WW, W_PAIR, W_SHIFT1, WSET, WST, WADD, WMUL,
          WFMA, WCVTF, WCVTT)
#define down2_p down2_wf
#elif FM_AVX2 && defined(__F16C__)
DEF_DOWN2(down2_p, pt, wt, wv, WW, P_PAIR, W_SHIFT1, WSET, WST, WADD, WMUL,
          WFMA, PCVTF, WCVTT)
#define down2_wf down2_f
#else
#define down2_wf down2_f
#define down2_p down2_f
#endif
#undef B3T
#undef DEF_DOWN2
NOINLINE static void blur9_b(const float *R r, float *R dst, size_t n,
                             float mp, float me, size_t x0, size_t x1) {
    HBLUR_EDGE(float, 4, ID_F, ID_F, kb_w(j, (int)x, (int)n, 0.625f, mp, me,
               K33_Q));
}
#define P9(a, b) FM_ADD(FM_LD(a), FM_LD(b))
NOINLINE static void blur9_h(const float *R r, float *R dst, size_t qw,
                             float mp, float me) {
    if (qw <= 11) { blur9_b(r, dst, qw, mp, me, 0, qw); return; }
    blur9_b(r, dst, qw, mp, me, 0, 5); b9k_t k = b9k_init(); size_t x = 5;
    for (; x + FM_VW <= qw - 6; x += FM_VW) {
        const float *p = r + x;
        FM_ST(dst + x, b9_v(FM_LD(p), P9(p - 1, p + 1), P9(p - 2, p + 2),
                            P9(p - 3, p + 3), P9(p - 4, p + 4), k));
    }
    blur9_b(r, dst, qw, mp, me, x, qw);
}
NOINLINE static void blur9_v(const float *R ring, size_t st, size_t qw,
                             size_t qh, size_t y, float mp, float me,
                             float *R dst) {
    if (y >= 5 && y + 6 < qh) {
        const float *r[9]; RING_PTRS(r, ring, st, y, 4, & 15);
        b9k_t k = b9k_init();
        for (size_t x = 0; x < qw; x += FM_VW)
            FM_ST(dst + x, b9_v(FM_LD(r[0] + x), P9(r[1] + x, r[2] + x),
                                P9(r[3] + x, r[4] + x), P9(r[5] + x, r[6] + x),
                                P9(r[7] + x, r[8] + x), k));
    } else VBLUR_EDGE(float, 4, (size_t)j & 15, ID_F, ID_F,
                      kb_w(j, (int)y, (int)qh, 0.625f, mp, me, K33_Q), qw, qh);
    dst[qw] = dst[qw - 1];
}
#undef P9
#undef ID_F
#define VBLUR7(rp, x, k) b7_v(WLD((rp)[0] + (x)), \
    WADD(WLD((rp)[1] + (x)), WLD((rp)[2] + (x))), \
    WADD(WLD((rp)[3] + (x)), WLD((rp)[4] + (x))), \
    WADD(WLD((rp)[5] + (x)), WLD((rp)[6] + (x))), (k))
#define HBLUR7(p, k) b7_v(WLD(p), WADD(WLD((p) - 1), WLD((p) + 1)), \
    WADD(WLD((p) - 2), WLD((p) + 2)), WADD(WLD((p) - 3), WLD((p) + 3)), (k))
NOINLINE static void blur7_b(const wt *R r, wt *R dst, size_t n, float m0,
                             float me, const float *R kf, size_t x0,
                             size_t x1) {
    HBLUR_EDGE(wt, 3, WCVTF, WCVTT, kb_w(j, (int)x, (int)n, m0, 1, me, kf));
}
NOINLINE static void blur7_h(const wt *R r, wt *R dst, size_t w, float m0,
                             float me, const float *R kf) {
    size_t b = m0 == 1 && me == 1 ? 3 : 4;
    if (w <= 2 * b) { blur7_b(r, dst, w, m0, me, kf, 0, w); return; }
    blur7_b(r, dst, w, m0, me, kf, 0, b);
    b7k_t k = b7k_init(kf); size_t x = b, end = w - b;
    for (; x + 2 * WW <= end; x += 2 * WW)
        WST(dst + x, HBLUR7(r + x, k)),
        WST(dst + x + WW, HBLUR7(r + x + WW, k));
    for (; x + WW <= end; x += WW) WST(dst + x, HBLUR7(r + x, k));
    blur7_b(r, dst, w, m0, me, kf, x, w);
}
NOINLINE static void blur7_v(const wt *R ring, size_t st, size_t w, size_t h,
                             size_t y, float m0, float me, const float *R kf,
                             wt *R dst) {
    size_t b = m0 == 1 && me == 1 ? 3 : 4;
    if (y >= b && y + b < h) {
        const wt *rp[7]; RING_PTRS(rp, ring, st, y, 3, % 7);
        b7k_t k = b7k_init(kf);
        for (size_t x = 0; x < w; x += WW) WST(dst + x, VBLUR7(rp, x, k));
    } else VBLUR_EDGE(wt, 3, (size_t)j % 7, WCVTF, WCVTT,
                      kb_w(j, (int)y, (int)h, m0, 1, me, kf), w, h);
    dst[w] = dst[w - 1];
}
typedef struct {
    Image3F lf; pt *mf[3], *hf[2], *uhf[2]; size_t x, y, lfs;
} Psycho;
AINLINE wv remove_range_w(wv w, wv x) {
    return w_or(WMAX(WSUB(WABS(x), w), WSET(0)), w_sgn(x));
}
AINLINE wv amplify_range_w(wv w, wv x) {
    return WADD(x, w_or(WMIN(WABS(x), w), w_sgn(x)));
}
AINLINE wv fmaxclamp_w(wv v, wv m) {
    wv c = w_or(WMIN(WABS(v), m), w_sgn(v));
    return WFMA(c, WSUB(v, c), WSET(0.724216145665f));
}
#define U4L(k) (qp ? FM_FMA(FM_MUL(FM_LD(qp + (k)), vw0), FM_LD(qc + (k)), \
                            vw1) : FM_LD(qc + (k)))
AINLINE void up4_sub_core(const float *R qp, const float *R qc, float w0,
                          float w1, const float *R xr, pt *R mr, size_t w) {
    fm_vf v5 = FM_SET(0.5f), vw0 = FM_SET(w0), vw1 = FM_SET(w1); size_t i = 0;
#ifdef BA_FP16
    for (; 4 * i + 32 <= w; i += 8) {
        fm_vf d[2][4];
        for (size_t k = 0; k < 2; k++) {
            size_t j = i + 4 * k; fm_vf a = U4L(j), b = U4L(j + 1);
            fm_vf s2 = FM_MUL(FM_ADD(a, b), v5);
            float32x4x4_t xv = vld4q_f32(xr + 4 * j);
            d[k][0] = FM_SUB(xv.val[0], a); d[k][2] = FM_SUB(xv.val[2], s2);
            d[k][1] = FM_SUB(xv.val[1], FM_MUL(FM_ADD(a, s2), v5));
            d[k][3] = FM_SUB(xv.val[3], FM_MUL(FM_ADD(s2, b), v5));
        }
        float16x8x4_t out;
        for (int p = 0; p < 4; p++)
            out.val[p] = vcvt_high_f16_f32(vcvt_f16_f32(d[0][p]), d[1][p]);
        vst4q_f16(mr + 4 * i, out);
    }
#else
    for (; 4 * (i + FM_VW) <= w; i += FM_VW) {
        fm_vf a = U4L(i), b = U4L(i + 1), s2 = FM_MUL(FM_ADD(a, b), v5), o[4];
        interleave4(a, FM_MUL(FM_ADD(a, s2), v5), s2,
                    FM_MUL(FM_ADD(s2, b), v5), o);
        for (size_t p = 0; p < 4; p++)
            PST(mr + 4 * i + p * FM_VW,
                FM_SUB(FM_LD(xr + 4 * i + p * FM_VW), o[p]));
    }
#endif
    for (size_t x = 4 * i; x < w; x++) {
        size_t j = x >> 2; float u = (float)(x & 3) * 0.25f;
        float va = qp ? w0 * qp[j] + w1 * qc[j] : qc[j];
        float vb = qp ? w0 * qp[j + 1] + w1 * qc[j + 1] : qc[j + 1];
        mr[x] = PCVTT(xr[x] - ((1 - u) * va + u * vb));
    }
}
#undef U4L
NOINLINE static void up4_sub_row(const float *R qp, const float *R qc,
                                 float w0, float w1, const float *R xr,
                                 pt *R mr, size_t w) {
    if (qp) up4_sub_core(qp, qc, w0, w1, xr, mr, w);
    else up4_sub_core(NULL, qc, w0, w1, xr, mr, w);
}
AINLINE fm_vf opsin_v5(const float *const r[5], const float *cr, size_t x,
                       fm_vf k0, fm_vf k1, fm_vf k2, fm_vf vb) {
    fm_vf s = FM_FMA(FM_MUL(FM_LD(r[2] + x), k0),
                     FM_ADD(FM_LD(r[1] + x), FM_LD(r[3] + x)), k1);
    s = FM_MAX(FM_FMA(s, FM_ADD(FM_LD(r[0] + x), FM_LD(r[4] + x)), k2), vb);
    fm_vf gv = FM_FMA(
        FM_SET(-23.16046239805755f),
        FM_CVT_IF(FM_ISUB(FM_CAST_FI(FM_ADD(s, FM_SET(9.9710635769299145f))),
                          FM_ISET(0x3f800000))),
        FM_SET(19.245013259874995f * 0.69314718056f / 8388608.0f));
    return FM_MAX(FM_MUL(FM_LD(cr + x),
                         FM_MAX(FM_MUL(gv, fm_rcp(s)), FM_SET(1e-4f))), vb);
}
NOINLINE static void opsin_bv(const float *R cr0, const float *R cr1,
                              const float *R h0, const float *R h1, size_t st,
                              const size_t ys[5], float *R o0, float *R o1,
                              size_t w) {
    const BlurKernel *g = &BLUR_KERNELS[0];
    fm_vf k0 = FM_SET(g->k[2] * g->scale), k1 = FM_SET(g->k[3] * g->scale);
    fm_vf k2 = FM_SET(g->k[4] * g->scale);
    fm_vf vb = FM_SET(o1 ? OPSIN_B0 : OPSIN_B2);
    const float *a[5] = {h0 + ys[0] * st, h0 + ys[1] * st, h0 + ys[2] * st,
                         h0 + ys[3] * st, h0 + ys[4] * st};
    if (o1) {
        const float *b[5] = {h1 + ys[0] * st, h1 + ys[1] * st, h1 + ys[2] * st,
                             h1 + ys[3] * st, h1 + ys[4] * st};
        for (size_t x = 0; x < w; x += FM_VW) {
            fm_vf c0 = opsin_v5(a, cr0, x, k0, k1, k2, vb);
            fm_vf c1 = opsin_v5(b, cr1, x, k0, k1, k2, vb);
            FM_ST(o0 + x, FM_SUB(c0, c1)); FM_ST(o1 + x, FM_ADD(c0, c1));
        }
    } else for (size_t x = 0; x < w; x += FM_VW)
        FM_ST(o0 + x, opsin_v5(a, cr0, x, k0, k1, k2, vb));
}
AINLINE float up2_s(const wt *f0, const wt *f1, size_t x) {
    size_t j = x >> 1;
    float a = f1 ? 0.5f * (WCVTF(f0[j]) + WCVTF(f1[j])) : WCVTF(f0[j]);
    float b = f1 ? 0.5f * (WCVTF(f0[j + 1]) + WCVTF(f1[j + 1]))
                 : WCVTF(f0[j + 1]);
    return x & 1 ? 0.5f * (a + b) : a;
}
AINLINE void up2_mf_core(const wt *R f0, const wt *R f1, pt *R mr, pt *R hr,
                         wt *R hf1, const pt *R h0i, wt *R hf0, size_t w,
                         int mode) {
    size_t step = 2 * WW, we = w & ~(step - 1);
    const float sup_s = 0.653020556257f, ss = (BA_SUP) * (BA_SUP);
    wv vw = WSET(mode == 0 ? 0.29f : 0.1f), vs = WSET(sup_s), v5 = WSET(0.5f);
    wv v46 = WSET(46.0f * ss), vcs = WSET(46.0f * (1 - sup_s) * ss);
    for (size_t x = 0; x < we; x += step) {
        size_t j = x >> 1; wv a = WLD(f0 + j), an = WLD(f0 + j + 1), mv[2];
        if (f1) a = WMUL(WADD(a, WLD(f1 + j)), v5),
                an = WMUL(WADD(an, WLD(f1 + j + 1)), v5);
        w_zip2(a, WMUL(WADD(a, an), v5), &mv[0], &mv[1]);
        for (size_t k = 0; k < 2; k++) {
            size_t o = x + k * WW;
            if (mode == 2) { PST(mr + o, mv[k]); continue; }
            wv hv = WSUB(PLD(mr + o), mv[k]);
            if (!mode) PST(hr + o, hv), PST(mr + o, remove_range_w(vw, mv[k]));
            else {
                WST(hf1 + o, hv); PST(mr + o, amplify_range_w(vw, mv[k]));
                wv sv = (BA_SUP) == 1 ? hv : WMUL(hv, WSET(BA_SUP));
                WST(hf0 + o, WMUL(PLD(h0i + o),
                                  WFMA(vs, vcs, w_rcp(WFMA(v46, sv, sv)))));
            }
        }
    }
    const float sup_c = 46.0f * (1 - sup_s);
    for (size_t x = we; x < w; x++) {
        float mv = up2_s(f0, f1, x);
        if (mode == 2) { mr[x] = PCVTT(mv); continue; }
        float hv = PCVTF(mr[x]) - mv;
        if (!mode) hr[x] = PCVTT(hv), mr[x] = PCVTT(remove_range(0.29f, mv));
        else hf1[x] = WCVTT(hv), mr[x] = PCVTT(amplify_range(0.1f, mv)),
             hf0[x] = WCVTT(PCVTF(h0i[x]) * (sup_c / (hv * hv + 46) + sup_s));
    }
}
NOINLINE static void up2_mf(const wt *R f0, const wt *R f1, pt *R mr, pt *R hr,
                            wt *R hf1, const pt *R h0i, wt *R hf0, size_t w,
                            int mode) {
#define U2C(m, av) up2_mf_core(f0, av ? f1 : NULL, mr, hr, hf1, h0i, hf0, w, m)
    if (mode == 2) { if (f1) U2C(2, 1); else U2C(2, 0); }
    else if (!mode) { if (f1) U2C(0, 1); else U2C(0, 0); }
    else { if (f1) U2C(1, 1); else U2C(1, 0); }
#undef U2C
}
AINLINE void up2_w_core(const wt *R f0, const wt *R f1, wt *R dst, size_t w,
                        bool add) {
    size_t step = 2 * WW, we = w & ~(step - 1); wv v5 = WSET(0.5f);
    for (size_t x = 0; x < we; x += step) {
        size_t j = x >> 1; wv a = WLD(f0 + j), an = WLD(f0 + j + 1), m0, m1;
        if (f1) a = WMUL(WADD(a, WLD(f1 + j)), v5),
                an = WMUL(WADD(an, WLD(f1 + j + 1)), v5);
        w_zip2(a, WMUL(WADD(a, an), v5), &m0, &m1);
        WST(dst + x, add ? WADD(WLD(dst + x), m0) : m0);
        WST(dst + x + WW, add ? WADD(WLD(dst + x + WW), m1) : m1);
    }
    for (size_t x = we; x < w; x++) {
        float v = up2_s(f0, f1, x);
        dst[x] = WCVTT(add ? WCVTF(dst[x]) + v : v);
    }
}
NOINLINE static void up2_w(const wt *R f0, const wt *R f1, wt *R dst, size_t w,
                           bool add) {
    if (add) { if (f1) up2_w_core(f0, f1, dst, w, 1);
               else up2_w_core(f0, NULL, dst, w, 1); }
    else { if (f1) up2_w_core(f0, f1, dst, w, 0);
           else up2_w_core(f0, NULL, dst, w, 0); }
}
typedef struct {
    const Psycho *p; const pt *src; wt *pr, *kr, *fprev, *fcur, *drow;
    const float *kf; size_t w, h, st, hst, pd, hd, hy;
} Dec2Blur7;
static void dec2_step(Dec2Blur7 *ms, size_t y) {
    if (y && !(y & 1)) return;
    size_t w = ms->w, h = ms->h, st = ms->st, hst = ms->hst;
    size_t hw = w / 2 + 1, hh = h / 2 + 1;
    float mx = w & 1 ? 0.75f : 0.25f, my = h & 1 ? 0.75f : 0.25f;
    for (size_t nd = minz(ms->hy + 4, hh); ms->hd < nd; ms->hd++) {
        size_t hd = ms->hd; Down2W dw = down2_w(hd, hh, h, 1, 1);
        if (ms->p) {
            size_t pn = hd + 1 == hh ? h : minz(2 * hd + 2, h);
            const float mul = 6.19424080439f;
            wv v625 = WSET(0.625f), v01 = WSET(0.1f), vm = WSET(4 * mul);
            wv vb = WSET(mul * 12.61050594197f), vs = WSET(8.83812822207f);
            for (; ms->pd < pn; ms->pd++) {
                size_t o = ms->pd * w; wt *R d = ms->pr + (ms->pd & 3) * st;
                const pt *R u0 = ms->p->uhf[0] + o, *R h0p = ms->p->hf[0] + o;
                const pt *R u1 = ms->p->uhf[1] + o, *R h1p = ms->p->hf[1] + o;
                for (size_t x = 0; x < w; x += WW) {
                    wv xv = WMUL(WADD(PLD(u0 + x), PLD(h0p + x)), v625);
                    wv yv = WMUL(WADD(PLD(u1 + x), PLD(h1p + x)), v01);
                    wv mc = WMUL(w_sqrt_fast(WFMA(WMUL(xv, xv), yv, yv)), vm);
                    WST(d + x, WMUL(mc, w_rcp(WADD(w_sqrt_fast(WADD(vb, mc)),
                                                   vs))));
                }
            }
            down2_wf(ms->pr, 3, st, ms->drow, w, hw, dw, 1, 1);
        } else down2_p(ms->src, ~(size_t)0, w, ms->drow, w, hw, dw, 1, 1);
        blur7_h(ms->drow, ms->kr + (hd % 7) * hst, hw, 0.75f, mx, ms->kf);
    }
    wt *t = ms->fprev; ms->fprev = ms->fcur; ms->fcur = t;
    blur7_v(ms->kr, hst, hw, hh, ms->hy++, 0.75f, my, ms->kf, ms->fcur);
}
NOINLINE static void hf_uhf_v7(const wt *const *R rp, const wt *R hs, pt *R hr,
                               pt *R ur, size_t w, const float *R kf, int c) {
    b7k_t k = b7k_init(kf); size_t x = 0;
    if (!c) {
        wv v15 = WSET(1.5f), v04 = WSET(0.04f);
        for (; x + WW <= w; x += WW) {
            wv hv = VBLUR7(rp, x, k), uv = WSUB(WLD(hs + x), hv);
            PST(hr + x, remove_range_w(v15, hv));
            PST(ur + x, remove_range_w(v04, uv));
        }
    } else {
        wv mh = WSET(28.4691806922f), mu = WSET(5.19175294647f);
        wv sh = WSET(2.155f), su = WSET(2.69313763794f), wa = WSET(0.132f);
        for (; x + WW <= w; x += WW) {
            wv hv = VBLUR7(rp, x, k), uv = WSUB(WLD(hs + x), hv);
            PST(hr + x, amplify_range_w(wa, WMUL(fmaxclamp_w(hv, mh), sh)));
            PST(ur + x, WMUL(fmaxclamp_w(uv, mu), su));
        }
    }
    for (; x < w; x++) {
        float hv = WCVTF(rp[0][x]) * kf[0] +
                   (WCVTF(rp[1][x]) + WCVTF(rp[2][x])) * kf[1] +
                   (WCVTF(rp[3][x]) + WCVTF(rp[4][x])) * kf[2] +
                   (WCVTF(rp[5][x]) + WCVTF(rp[6][x])) * kf[3];
        float uv = WCVTF(hs[x]) - hv;
        hr[x] = PCVTT(!c ? remove_range(1.5f, hv) : amplify_range(
            0.132f, fmaxclamp(hv, 28.4691806922f) * 2.155f));
        ur[x] = PCVTT(!c ? remove_range(0.04f, uv)
                         : fmaxclamp(uv, 5.19175294647f) * 2.69313763794f);
    }
}
static bool separate_mf_hf_uhf(pt *mf[3], pt *hf[2], pt *uhf[2], size_t w,
                               size_t h, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    static const float kf[4] = {0.268798828125f, 0.211181640625f,
                                0.11688232421875f, 0.03753662109375f};
    const BlurKernel *g = &BLUR_KERNELS[1];
    size_t hst = align8(w / 2 + 9), st = align8(w + 8);
    wt *hring = scratch_alloc(s, (10 * hst + 23 * st) * sizeof(wt));
    if (!hring) return 0;
    wt *r0 = hring + 10 * hst, *r1 = r0 + 7 * st, *hf0r = r1 + 7 * st;
    wt *hf1r = hf0r + 4 * st, *vrow = hf1r + 4 * st;
    float kf7[4], kf1[4] = {1, 0, 0, 0};
    for (int d = 0; d < 4; d++) kf7[d] = g->k[3 + d] * g->scale;
    static const int ord[3] = {2, 0, 1};
    for (int ci = 0; ci < 3; ci++) {
        int c = ord[ci];
        Dec2Blur7 ms = {NULL, mf[c], NULL, hring, hring + 8 * hst,
                        hring + 9 * hst, hring + 7 * hst, kf, w, h, 0, hst,
                        0, 0, 0};
        if (c != 1) {
            for (size_t y = 0; y < h; y++)
                dec2_step(&ms, y),
                up2_mf(y & 1 ? ms.fprev : ms.fcur, y & 1 ? ms.fcur : NULL,
                       mf[c] + y * w, !c ? hf[0] + y * w : NULL, NULL, NULL,
                       NULL, w, c);
            continue;
        }
        for (size_t y = 0, hd = 0; y < h; y++) {
            for (size_t nd = minz(y + 4, h); hd < nd; hd++) {
                dec2_step(&ms, hd);
                wt *h1 = hf1r + (hd & 3) * st, *h0 = hf0r + (hd & 3) * st;
                up2_mf(hd & 1 ? ms.fprev : ms.fcur, hd & 1 ? ms.fcur : NULL,
                       mf[1] + hd * w, NULL, h1, hf[0] + hd * w, h0, w, 1);
                blur7_h(h1, r1 + (hd % 7) * st, w, 1, 1, kf7);
                blur7_h(h0, r0 + (hd % 7) * st, w, 1, 1, kf7);
            }
            bool mid = y >= 3 && y + 3 < h;
            for (int k = 1; k >= 0; k--) {
                wt *rg = k ? r1 : r0, *hs = (k ? hf1r : hf0r) + (y & 3) * st;
                const wt *rp[7] = {vrow, vrow, vrow, vrow, vrow, vrow, vrow};
                if (mid) RING_PTRS(rp, rg, st, y, 3, % 7);
                else blur7_v(rg, st, w, h, y, 1, 1, kf7, vrow);
                hf_uhf_v7(rp, hs, hf[k] + y * w, uhf[k] + y * w, w,
                          mid ? kf7 : kf1, k);
            }
        }
    }
    scratch_reset(s, mark); return 1;
}
static bool opsin_lf_mf(const Image3F *rgb, const FmetricsImg *img,
                        Image3F *sub, float intensity, Image3F *lf, pt *mf[3],
                        ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = img ? img->width : rgb->c[0].x;
    size_t h = img ? img->height : rgb->c[0].y, st = align8(w + 8);
    size_t hw = w / 2 + 1, hh = h / 2 + 1, hst = align8(hw + 4);
    size_t qw = hw / 2 + 1, qh = hh / 2 + 1, qst = align8(qw + 8);
    size_t xs = (w + 1) / 2, op_h = 0, op_y = 0, q_h = 0, hd_c[3] = {0};
    float m1x = w & 1 ? 0.75f : 0.25f, m1y = h & 1 ? 0.75f : 0.25f;
    static const float qmp[4] = {1, 1, 0.8125f, 0.9375f};
    static const float qme[4] = {0.375f, 0.625f, 0.0625f, 0.1875f};
    fm_vf vm[8];
    for (int i = 0; i < 8; i++) vm[i] = FM_SET(OPSIN_M[i] * intensity);
    float *buf = scratch_alloc(s, (126 * st + 12 * hst + 53 * qst) *
                               sizeof(float));
    if (!buf) return 0;
    float *xring = buf, *hring = xring + 96 * st, *cring = hring + 15 * st;
    float *rgbr = cring + 9 * st, *d2ring = rgbr + 6 * st;
    float *qring = d2ring + 12 * hst, *qcur = qring + 51 * qst;
    float *qprev[3] = {qring + 48 * qst, qring + 49 * qst, qring + 50 * qst};
    float *qtmp = qring + 52 * qst;
    const BlurKernel *go = &BLUR_KERNELS[0];
    fm_vf k0 = FM_SET(go->k[2] * go->scale), k1 = FM_SET(go->k[3] * go->scale);
    fm_vf k2 = FM_SET(go->k[4] * go->scale);
    float by_k = 0.362267051518f / 14.458268100570f;
    for (size_t qy0 = 0; qy0 < qh; qy0 += 2) {
        size_t qy1 = minz(qy0 + 2, qh), q_need = minz(qy1 + 4, qh);
        size_t hd_need = q_need == qh ? hh : minz(2 * q_need, hh);
        size_t op_need = hd_need == hh ? h : minz(2 * hd_need, h);
        for (; op_y < op_need; op_y++) {
            for (size_t hn = minz(op_y + 3, h); op_h < hn; op_h++) {
                size_t hs = op_h % 5, ro = op_h * w;
                float *R c0 = cring + (op_h % 3) * 3 * st;
                const float *R r0, *R r1, *R r2;
                if (img) {
                    float *rb = rgbr + (op_h & 1) * 3 * st;
                    load_rgb_row(img, op_h, rb, rb + st, rb + 2 * st);
                    for (int c = 0; c < 3; c++)
                        memset(rb + (size_t)c * st + w, 0, 8 * sizeof(float));
                    r0 = rb; r1 = rb + st; r2 = rb + 2 * st;
                    if (sub && ((op_h & 1) || op_h + 1 == h))
                        for (int c = 0; c < 3; c++)
                            sub2_row((op_h & 1 ? rgbr : rb) + (size_t)c * st,
                                     op_h & 1 ? rb + (size_t)c * st : NULL,
                                     sub->c[c].p + (op_h >> 1) * xs, w);
                } else r0 = rgb->c[0].p + ro, r1 = rgb->c[1].p + ro,
                       r2 = rgb->c[2].p + ro;
                fm_vf vb0 = FM_SET(OPSIN_B0), vb2 = FM_SET(OPSIN_B2);
                for (size_t x = 0; x < w; x += FM_VW) {
                    fm_vf r = FM_LD(r0 + x), g = FM_LD(r1 + x);
                    fm_vf b = FM_LD(r2 + x);
                    FM_ST(c0 + 2 + x, FM_FMA(FM_FMA(FM_FMA(vb0, r, vm[0]),
                                                    g, vm[1]), b, vm[2]));
                    FM_ST(c0 + st + 2 + x, FM_FMA(FM_FMA(FM_FMA(vb0, r, vm[3]),
                                                         g, vm[4]), b, vm[5]));
                    FM_ST(c0 + 2 * st + 2 + x,
                          FM_FMA(FM_FMA(vb2, FM_ADD(r, g), vm[6]), b, vm[7]));
                }
                for (int c = 0; c < 3; c++) {
                    float *R cc = c0 + (size_t)c * st;
                    float *R dst = hring + ((size_t)c * 5 + hs) * st;
                    cc[0] = cc[3]; cc[1] = cc[2];
                    cc[w + 2] = cc[w + 1]; cc[w + 3] = cc[w];
                    for (size_t x = 0; x < w; x += FM_VW) {
                        const float *p = cc + 2 + x;
                        fm_vf t = FM_FMA(FM_MUL(FM_LD(p), k0),
                                         FM_ADD(FM_LD(p - 1), FM_LD(p + 1)),
                                         k1);
                        FM_ST(dst + x,
                              FM_FMA(t, FM_ADD(FM_LD(p - 2), FM_LD(p + 2)),
                                     k2));
                    }
                }
            }
            size_t ys[5], xsl = op_y & 31;
            for (int d = -2; d <= 2; d++)
                ys[d + 2] = mirror_idx((int)op_y + d, h) % 5;
            const float *cr = cring + (op_y % 3) * 3 * st + 2;
            opsin_bv(cr, cr + st, hring, hring + 5 * st, st, ys,
                     xring + xsl * st, xring + (32 + xsl) * st, w);
            opsin_bv(cr + 2 * st, NULL, hring + 10 * st, NULL, st, ys,
                     xring + (64 + xsl) * st, NULL, w);
        }
        for (int c = 0; c < 3; c++) {
            const float *xr = xring + (size_t)c * 32 * st;
            float *dr = d2ring + (size_t)c * 4 * hst;
            float *qr = qring + (size_t)c * 16 * qst;
            for (size_t qd = q_h; qd < q_need; qd++) {
                size_t hn = qd + 1 == qh ? hh : minz(2 * qd + 2, hh);
                for (; hd_c[c] < hn; hd_c[c]++)
                    down2_f(xr, 31, st, dr + (hd_c[c] & 3) * hst, w, hw,
                            down2_w(hd_c[c], hh, h, 1, 1), 1, 1);
                down2_f(dr, 3, hst, qtmp, hw, qw,
                        down2_w(qd, qh, hh, 0.75f, m1y), 0.75f, m1x);
                blur9_h(qtmp, qr + (qd & 15) * qst, qw, qmp[w & 3], qme[w & 3]);
            }
            for (size_t qy = qy0; qy < qy1; qy++) {
                blur9_v(qr, qst, qw, qh, qy, qmp[h & 3], qme[h & 3], qcur);
                float *qlr = lf->c[c].p + qy * qst;
                const float *l1r = lf->c[1].p + qy * qst;
                for (size_t i = 0; i < qw; i++)
                    qlr[i] = (c < 2 ? qcur[i] : qcur[i] - by_k * l1r[i]) *
                             LSCALE[c];
                qlr[qw] = qlr[qw - 1];
                for (size_t r = qy ? 0 : 3; r < 4; r++) {
                    size_t yr = 4 * qy - 3 + r; float w1 = (r + 1) * 0.25f;
                    if (yr < h)
                        up4_sub_row(r < 3 ? qprev[c] : NULL, qcur, 1 - w1, w1,
                                    xr + (yr & 31) * st, mf[c] + yr * w, w);
                }
                float *tq = qprev[c]; qprev[c] = qcur; qcur = tq;
            }
        }
        q_h = q_need;
    }
    scratch_reset(s, mark); return 1;
}
static pt *alloc_p(size_t n, ScratchBuffer *s) {
    pt *p = scratch_alloc(s, (n + 16) * sizeof(pt));
    if (p) memset(p + n, 0, 16 * sizeof(pt));
    return p;
}
static bool compute_psycho(const Image3F *rgb, const FmetricsImg *img,
                           Image3F *sub, float intensity, Psycho *pi,
                           ScratchBuffer *s) {
    size_t x = img ? img->width : rgb->c[0].x;
    size_t y = img ? img->height : rgb->c[0].y, n = x * y;
    size_t qw = (x / 2 + 1) / 2 + 1, qh = (y / 2 + 1) / 2 + 1;
    pi->x = x; pi->y = y; pi->lfs = align8(qw + 8);
    if (!img3_alloc(&pi->lf, pi->lfs, qh, s)) return 0;
    for (int c = 0; c < 3; c++) if (!(pi->mf[c] = alloc_p(n, s))) return 0;
    for (int c = 0; c < 2; c++)
        if (!(pi->hf[c] = alloc_p(n, s)) || !(pi->uhf[c] = alloc_p(n, s)))
            return 0;
    return opsin_lf_mf(rgb, img, sub, intensity, &pi->lf, pi->mf, s) &&
           separate_mf_hf_uhf(pi->mf, pi->hf, pi->uhf, x, y, s);
}
AINLINE wv malta_diff_v(const pt *a, const pt *b, wv vk0, wv vk1, wv vin,
                        bool fast) {
    wv av = PLD(a), bv = PLD(b), f0 = WABS(av); wsgn_t sg = w_sgn(av);
    wv sb = w_xor(bv, sg);
    wv cl = WMIN(WMAX(sb, WMUL(f0, WSET(0.55f))), WMUL(f0, WSET(1.05f)));
    wv res = WFMA(WMUL(vk0, WSUB(av, bv)), vk1, w_xor(WSUB(cl, sb), sg));
    return fast ? res
                : WMUL(res, w_rcp(WFMA(WSET(1), vin, WADD(f0, WABS(bv)))));
}
NOINLINE static void malta_diff_row(const pt *R a, const pt *R b, wt *R dst,
                                    size_t w, size_t st, const float bk[3],
                                    bool fast) {
    memset(dst, 0, 4 * sizeof(wt)); wt *d = dst + 4;
    wv vk0 = WSET(bk[0]), vk1 = WSET(bk[1]), vin = WSET(bk[2]);
    if (fast) for (size_t x = 0; x < w; x += WW)
        WST(d + x, malta_diff_v(a + x, b + x, vk0, vk1, vin, 1));
    else for (size_t x = 0; x < w; x += WW)
        WST(d + x, malta_diff_v(a + x, b + x, vk0, vk1, vin, 0));
    memset(dst + w + 4, 0, (st - w - 4) * sizeof(wt));
}
NOINLINE static void malta_diff_deint(const pt *R a, const pt *R b, wt *R ev,
                                      wt *R od, size_t w, size_t hstr,
                                      const float bk[3]) {
    memset(ev, 0, 4 * sizeof(wt)); memset(od, 0, 4 * sizeof(wt));
    wt *de = ev + 4, *do_ = od + 4;
    wv vk0 = WSET(bk[0]), vk1 = WSET(bk[1]), vz = WSET(0);
    for (size_t x = 0; x < w; x += 2 * WW) {
        wv ve, vo;
        w_deint2(malta_diff_v(a + x, b + x, vk0, vk1, vz, 1),
                 malta_diff_v(a + x + WW, b + x + WW, vk0, vk1, vz, 1),
                 &ve, &vo);
        WST(de + (x >> 1), ve); WST(do_ + (x >> 1), vo);
    }
    size_t ew = (w + 1) >> 1, ow = w >> 1;
    memset(de + ew, 0, (hstr - ew - 4) * sizeof(wt));
    memset(do_ + ow, 0, (hstr - ow - 4) * sizeof(wt));
}
#define ML(i, o) WLD(r[i] + x + (o))
#define MSQ(acc, s) WFMA((acc), (s), (s))
#define M2(a, b) WADD((a), (b))
#define M3(a, b, c) M2(M2((a), (b)), (c))
#define M4(a, b, c, d) M2(M2((a), (b)), M2((c), (d)))
AINLINE wv malta_lf_v(const wt *const *r, size_t x, wv acc) {
    wv p0 = ML(4, 0);
    wv s0 = M2(M2(ML(4, -4), ML(4, -2)), M3(p0, ML(4, 2), ML(4, 4)));
    wv s1 = M2(M2(ML(0, 0), ML(2, 0)), M3(p0, ML(6, 0), ML(8, 0)));
    wv a0 = MSQ(acc, s0), a1 = WMUL(s1, s1);
    for (int i = 0; i < 2; i++) {
        int s = 2 * i - 1; wv qa = M3(ML(2, s), p0, ML(6, -s));
        wv qc = M3(ML(4 - s, -2), p0, ML(4 + s, 2));
        a0 = MSQ(a0, M3(qa, ML(0, s), ML(8, -s)));
        a1 = MSQ(a1, M2(M2(ML(1, -3 * s), ML(2, -2 * s)),
                        M3(p0, ML(6, 2 * s), ML(7, 3 * s))));
        a0 = MSQ(a0, M3(qc, ML(4 - s, -4), ML(4 + s, 4)));
        a1 = MSQ(a1, M3(qa, ML(1, 2 * s), ML(7, -2 * s)));
        a0 = MSQ(a0, M3(qc, ML(2, -3 * s), ML(6, 3 * s)));
        a1 = MSQ(a1, M3(qc, ML(4 - 2 * s, -4), ML(4 + 2 * s, 4)));
        a0 = MSQ(a0, M3(qa, ML(0, 2 * s), ML(8, -2 * s)));
    }
    return M2(a0, a1);
}
AINLINE wv malta_hf_v(const wt *const *r, size_t x, wv acc, bool set) {
    wv p0 = ML(4, 0), p2 = M2(p0, p0);
    wv hm = M3(ML(4, -1), p0, ML(4, 1)), vm = M3(ML(3, 0), p0, ML(5, 0));
    wv s0 = M2(M4(ML(4, -4), ML(4, -3), ML(4, -2), hm),
               M3(ML(4, 2), ML(4, 3), ML(4, 4)));
    wv s1 = M2(M4(ML(0, 0), ML(1, 0), ML(2, 0), vm),
               M3(ML(6, 0), ML(7, 0), ML(8, 0)));
    wv a0 = set ? WMUL(s0, s0) : MSQ(acc, s0), a1 = WMUL(s1, s1);
    for (int i = 0; i < 2; i++) {
        int s = 2 * i - 1; wv d = M3(ML(3, -s), p0, ML(5, s));
        wv sv = M2(M2(ML(0, s), ML(1, s)), M3(ML(2, s), vm, ML(6, -s)));
        a0 = MSQ(a0, sv);
        a1 = MSQ(a1, M2(M2(ML(1, -3 * s), ML(2, -2 * s)),
                        M4(d, p2, ML(6, 2 * s), ML(7, 3 * s))));
        a0 = MSQ(a0, M3(sv, ML(7, -s), ML(8, -s)));
        sv = M2(M2(ML(4 - s, -4), ML(4 - s, -3)),
                M3(ML(4 - s, -2), hm, ML(4 + s, 2)));
        a1 = MSQ(a1, sv); a0 = MSQ(a0, M3(sv, ML(4 + s, 3), ML(4 + s, 4)));
        a1 = MSQ(a1, M2(d, M4(ML(1, -2 * s), ML(2, -s),
                              ML(6, s), ML(7, 2 * s))));
        a0 = MSQ(a0, M2(d, M4(ML(2, -3 * s), ML(3, -2 * s),
                              ML(5, 2 * s), ML(6, 3 * s))));
    }
    return M2(a0, a1);
}
NOINLINE static void malta_row(const wt *const rp[9], wt *R acc, size_t w,
                               bool hf, bool set) {
    const wt *r[9] = {rp[0], rp[1], rp[2], rp[3], rp[4],
                      rp[5], rp[6], rp[7], rp[8]};
    if (!hf) for (size_t x = 0; x < w; x += WW)
        WST(acc + x, malta_lf_v(r, x, WLD(acc + x)));
    else if (set) for (size_t x = 0; x < w; x += WW)
        WST(acc + x, malta_hf_v(r, x, WSET(0), 1));
    else for (size_t x = 0; x < w; x += WW)
        WST(acc + x, malta_hf_v(r, x, WLD(acc + x), 0));
}
NOINLINE static void malta_lf_ev(const wt *const ep[9], size_t hstr, wt *R acc,
                                 size_t hw, bool set) {
    const wt *e[9] = {ep[0], ep[1], ep[2], ep[3], ep[4],
                      ep[5], ep[6], ep[7], ep[8]};
#define ME(i, o) WLD(e[i] + x + (o))
#define MO(i, o) WLD(e[i] + hstr + x + (o))
    for (size_t x = 0; x < hw; x += WW) {
        wv p0 = ME(4, 0);
        wv s0 = M2(M2(ME(4, -2), ME(4, -1)), M3(p0, ME(4, 1), ME(4, 2)));
        wv s1 = M2(M2(ME(0, 0), ME(2, 0)), M3(p0, ME(6, 0), ME(8, 0)));
        wv a0 = set ? WMUL(s0, s0) : MSQ(WLD(acc + x), s0), a1 = WMUL(s1, s1);
        for (int i = 0; i < 2; i++) {
            int s = 2 * i - 1, o1 = i - 1, m1 = -i, o3 = 1 - 3 * i;
            int m3 = 3 * i - 2;
            wv qa = M3(MO(2, o1), p0, MO(6, m1));
            wv qc = M3(ME(4 - s, -1), p0, ME(4 + s, 1));
            a0 = MSQ(a0, M3(qa, MO(0, o1), MO(8, m1)));
            a1 = MSQ(a1, M2(M2(MO(1, o3), ME(2, -s)),
                            M3(p0, ME(6, s), MO(7, m3))));
            a0 = MSQ(a0, M3(qc, ME(4 - s, -2), ME(4 + s, 2)));
            a1 = MSQ(a1, M3(qa, ME(1, s), ME(7, -s)));
            a0 = MSQ(a0, M3(qc, MO(2, o3), MO(6, m3)));
            a1 = MSQ(a1, M3(qc, ME(4 - 2 * s, -2), ME(4 + 2 * s, 2)));
            a0 = MSQ(a0, M3(qa, ME(0, s), ME(8, -s)));
        }
        WST(acc + x, M2(a0, a1));
    }
    acc[hw] = acc[hw - 1];
#undef ME
#undef MO
}
#undef ML
#undef MSQ
#undef M2
#undef M3
#undef M4
NOINLINE static void l2diff_row(const Psycho *p0, const Psycho *p1, size_t y,
                                const wt *R m0r, const wt *R m1r, wt *R macc) {
    size_t w = p0->x, off = y * w;
    double inv = 1.0 / ((double)(BA_S) * (double)(BA_S));
    wv sm[3], sh[2], sk = WSET(sqrtf((float)(10 * inv))), v04 = WSET(0.4f);
    for (int c = 0; c < 3; c++) sm[c] = WSET(sqrtf((float)(WMUL[3 + c] * inv)));
    for (int c = 0; c < 2; c++)
        sh[c] = WSET(sqrtf((float)(WMUL[c] * 0.8 * inv)));
    for (size_t i = 0; i < w; i += WW) {
        wv a0 = WLD(macc + i), a1 = WSET(0), d0, d1;
        for (int c = 0; c < 3; c++) {
            d0 = WMUL(WSUB(PLD(p0->mf[c] + off + i),
                           PLD(p1->mf[c] + off + i)), sm[c]);
            if (c & 1) a1 = WFMA(a1, d0, d0); else a0 = WFMA(a0, d0, d0);
        }
        d1 = WMUL(WSUB(WLD(m0r + i), WLD(m1r + i)), sk);
        a1 = WFMA(a1, d1, d1);
        for (int c = 1; c >= 0; c--) {
            wv ha = PLD(p0->hf[c] + off + i), hb = PLD(p1->hf[c] + off + i);
            wv f0 = WABS(ha), sb = w_xor(hb, w_sgn(ha));
            d0 = WMUL(WSUB(ha, hb), sh[c]);
            d1 = WMUL(WSUB(WMIN(WMAX(sb, WMUL(f0, v04)), f0), sb), sh[c]);
            a0 = WFMA(a0, d0, d0); a1 = WFMA(a1, d1, d1);
        }
        WST(macc + i, WADD(a0, a1));
    }
}
NOINLINE static void dcv_row_q4(const Psycho *p0, const Psycho *p1, size_t y,
                                float *R dcv) {
    size_t w = p0->x, qst = p0->lfs, qh = p0->lf.c[0].y;
    size_t q0 = y >> 2, q1 = q0 + 1 < qh ? q0 + 1 : q0;
    float t = (y & 3) * 0.25f;
    fm_vf vt = FM_SET(t), vt0 = FM_SET(1 - t), v5 = FM_SET(0.5f);
    fm_vf ws[3] = {FM_SET((float)WMUL[6]), FM_SET((float)WMUL[7]),
                   FM_SET((float)WMUL[8])};
    for (size_t i = 0; 4 * i < w; i += FM_VW) {
        fm_vf res[4] = {FM_ZERO(), FM_ZERO(), FM_ZERO(), FM_ZERO()};
        size_t o0 = q0 * qst + i, o1 = q1 * qst + i;
        for (int c = 0; c < 3; c++) {
            const float *a = p0->lf.c[c].p, *b = p1->lf.c[c].p;
            fm_vf da = FM_FMA(FM_MUL(FM_SUB(FM_LD(a + o0), FM_LD(b + o0)), vt0),
                              FM_SUB(FM_LD(a + o1), FM_LD(b + o1)), vt);
            fm_vf db = FM_FMA(FM_MUL(FM_SUB(FM_LD(a + o0 + 1),
                                            FM_LD(b + o0 + 1)), vt0),
                              FM_SUB(FM_LD(a + o1 + 1), FM_LD(b + o1 + 1)), vt);
            fm_vf s2 = FM_MUL(FM_ADD(da, db), v5);
            fm_vf qv[4] = {da, FM_MUL(FM_ADD(da, s2), v5), s2,
                           FM_MUL(FM_ADD(s2, db), v5)};
            for (int p = 0; p < 4; p++)
                res[p] = FM_FMA(res[p], FM_MUL(qv[p], qv[p]), ws[c]);
        }
        dcv_store4(dcv + 4 * i, res[0], res[1], res[2], res[3]);
    }
}
AINLINE void merge3(wv *a0, wv *a1, wv *a2, wv b0, wv b1, wv b2) {
    wv m0 = WMIN(*a0, b0), t1 = WMAX(*a0, b0);
    wv u = WMIN(*a1, b1), v = WMAX(*a1, b1);
    *a0 = m0; *a1 = WMIN(t1, u);
    *a2 = WMIN(WMIN(WMAX(t1, u), v), WMIN(*a2, b2));
}
NOINLINE static void erode_combine_row(
    const wt *R rm, const wt *R rc, const wt *R rp, wt *R c0, wt *R c1,
    wt *R c2, const float *R dcv, const wt *R acr, float *R dmr, size_t w) {
    for (size_t sx = 0; sx < w; sx += WW) {
        wv a = WLD(rm + sx), b = WLD(rc + sx), c = WLD(rp + sx);
        wv t0 = WMIN(a, b), t1 = WMAX(a, b), t2 = WMAX(t0, c);
        WST(c0 + sx, WMIN(t0, c)); WST(c1 + sx, WMIN(t1, t2));
        WST(c2 + sx, WMAX(t1, t2));
    }
    wv vgs = WSET(GLOBAL_SCALE), vgsa = WSET((BA_S) * (GLOBAL_SCALE));
    wv v1 = WSET(1), vcb = WSET(0.829591754942f), vca = WSET(0.451936922203f);
    wv vcn = WSET(2.5485944793f), vdb = WSET(0.20025578522f);
    wv vda = WSET(3.87449418804f), vdn = WSET(0.505054525019f);
    wv w0 = WSET(0.45f), w1 = WSET(0.3f), w2 = WSET(0.25f);
    for (size_t x = 3; x + WW <= w - 3; x += WW) {
        wv rc2 = WADD(WLD(rc + x), WLD(rc + x));
        wv m0 = WLD(c0 + x), m1 = WMIN(WLD(c1 + x), rc2);
        wv m2 = WMIN(WLD(c2 + x), rc2);
        merge3(&m0, &m1, &m2, WLD(c0 + x - 3), WLD(c1 + x - 3),
               WLD(c2 + x - 3));
        merge3(&m0, &m1, &m2, WLD(c0 + x + 3), WLD(c1 + x + 3),
               WLD(c2 + x + 3));
        wv mh = WFMA(WFMA(WMUL(m0, w0), m1, w1), m2, w2);
        wv va = WMUL(vgsa, WFMA(v1, w_rcp(WFMA(vcb, mh, vca)), vcn));
        wv vd = WMUL(vgs, WFMA(v1, w_rcp(WFMA(vdb, mh, vda)), vdn));
        erode_store(dmr + x, dcv + x, WLD(acr + x), WMUL(va, va), WMUL(vd, vd));
    }
}
static bool diffmap_psycho(const Psycho *p0, const Psycho *p1, ImageF *dm,
                           ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = p0->x, h = p0->y, bh = 128, mstr = align8(w + 16);
    size_t st = align8(w + 8), hst = align8(w / 2 + 9), m0_done = 0;
    size_t hw = (w + 1) >> 1, dstr = align8(hw + 16), hbh = bh / 2 + 2;
    size_t mbsz = 10 * mstr > 20 * dstr ? 10 * mstr : 20 * dstr;
    wt *mbuf = scratch_alloc(
        s, (mbsz + (2 * bh + 17) * st + (19 + hbh) * hst) * sizeof(wt));
    float *dcv = scratch_alloc(s, align8(w + 32) * sizeof(float));
    if (!mbuf || !dcv) { scratch_reset(s, mark); return 0; }
    wt *zrow = mbuf + mbsz - (mstr > 2 * dstr ? mstr : 2 * dstr);
    wt *m0tile = mbuf + mbsz, *mhtile = m0tile + (bh + 8) * st;
    wt *pr0 = mhtile + bh * st, *pr1 = pr0 + 4 * st, *m1cur = pr1 + 4 * st;
    wt *hkr0 = m1cur + st, *hkr1 = hkr0 + 7 * hst, *mdrow = hkr1 + 11 * hst;
    wt *hacc = mdrow + hst;
    memset(zrow, 0, (size_t)(m0tile - zrow) * sizeof(wt));
    static const float kf13[4] = {0.330810546875f, 0.2271728515625f,
                                  0.10015869140625f, 0.00726318359375f};
    Dec2Blur7 ms0 = {p0, NULL, pr0, hkr0, hkr1 + 7 * hst, hkr1 + 8 * hst, mdrow,
                     kf13, w, h, st, hst, 0, 0, 0};
    Dec2Blur7 ms1 = {p1, NULL, pr1, hkr1, hkr1 + 9 * hst, hkr1 + 10 * hst,
                     mdrow, kf13, w, h, st, hst, 0, 0, 0};
    const pt *pa[6] = {p0->uhf[1], p0->uhf[0], p0->hf[1],
                       p0->hf[0], p0->mf[1], p0->mf[0]};
    const pt *pb[6] = {p1->uhf[1], p1->uhf[0], p1->hf[1],
                       p1->hf[0], p1->mf[1], p1->mf[0]};
    for (size_t yb = 0; yb < h; yb += bh) {
        size_t yend = minz(yb + bh, h), th = yend - yb, nh = th / 2 + 1;
        for (int b = 0; b < 6; b++) {
            double m = (b < 2 ? 0.39905817637 : 0.611612573796) /
                       (8.5 * (double)(BA_S));
            float bk[3] = {(float)(m * sqrt(0.5 * MALTA_W[b])),
                           (float)(m * sqrt(0.33 * MALTA_W[b])),
                           (float)(0.5 / MALTA_N[b])};
            size_t dd = yb > 4 ? yb - 4 : 0, rs = b < 4 ? mstr : 2 * dstr;
            for (size_t iy = 0, ny = b < 4 ? th : nh; iy < ny; iy++) {
                size_t y = b < 4 ? yb + iy : minz(yb + 2 * iy, h - 1);
                for (size_t dn = minz(y + 5, h); dd < dn; dd++) {
                    wt *dst = mbuf + (dd % 9) * rs;
                    if (b < 4) malta_diff_row(pa[b] + dd * w, pb[b] + dd * w,
                                              dst, w, mstr, bk,
                                              MALTA_N[b] > 1e5);
                    else malta_diff_deint(pa[b] + dd * w, pb[b] + dd * w, dst,
                                          dst + dstr, w, dstr, bk);
                }
                const wt *rp[9];
                for (int dy = -4; dy <= 4; dy++) {
                    ptrdiff_t ry = (ptrdiff_t)y + dy;
                    rp[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ? zrow + 4
                                 : mbuf + ((size_t)ry % 9) * rs + 4;
                }
                if (b < 4) malta_row(rp, mhtile + iy * st, w, b < 2, !b);
                else malta_lf_ev(rp, dstr, hacc + iy * hst, hw, b == 4);
            }
        }
        for (size_t ty = 0; ty < th; ty++)
            up2_w(hacc + (ty >> 1) * hst,
                  ty & 1 ? hacc + ((ty >> 1) + 1) * hst : NULL,
                  mhtile + ty * st, w, 1);
        size_t m0_y0 = yb > 3 ? yb - 3 : 0, m0_y1 = minz(yend + 3, h);
        if (yb) memmove(m0tile,
                        m0tile + (m0_y0 - (yb - bh > 3 ? yb - bh - 3 : 0)) * st,
                        (m0_done - m0_y0) * st * sizeof(wt));
        for (; m0_done < m0_y1; m0_done++)
            dec2_step(&ms0, m0_done),
            up2_w(m0_done & 1 ? ms0.fprev : ms0.fcur,
                  m0_done & 1 ? ms0.fcur : NULL,
                  m0tile + (m0_done - m0_y0) * st, w, 0);
        for (size_t y = yb; y < yend; y++) {
            wt *acr = mhtile + (y - yb) * st, *m0r = m0tile + (y - m0_y0) * st;
            dec2_step(&ms1, y);
            up2_w(y & 1 ? ms1.fprev : ms1.fcur, y & 1 ? ms1.fcur : NULL,
                  m1cur, w, 0);
            l2diff_row(p0, p1, y, m0r, m1cur, acr); dcv_row_q4(p0, p1, y, dcv);
            float *dmr = dm->p + y * w; size_t x0 = 0, x1 = 0;
            if (y >= 3 && y + 3 < h && w > 6)
                erode_combine_row(m0r - 3 * st, m0r, m0r + 3 * st, mbuf,
                                  mbuf + st, mbuf + 2 * st, dcv, acr, dmr, w),
                x0 = 3, x1 = 3 + ((w - 6) & ~(size_t)(WW - 1));
            for (size_t x = 0; x < w; x++) {
                if (x == x0) { x = x1; if (x >= w) break; }
                float m; FUZZY_ERODE(m0tile, st, m0_y0, w, h, x, y, m);
                dmr[x] = mask_combine_dcv(m, WCVTF(acr[x]) * ((BA_S) * (BA_S)),
                                          dcv[x]);
            }
        }
    }
    scratch_reset(s, mark); return 1;
}
#undef HBLUR_EDGE
#undef VBLUR_EDGE
#undef RING_PTRS
#undef VBLUR7
#undef HBLUR7
#endif
AINLINE bool blur_f32(const float *src, float *dst, size_t w, size_t h,
                      const BlurKernel *g, bool mir, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t st = align8(w), d = (size_t)g->diff, len = (size_t)g->len;
    float *ring = scratch_alloc(s, len * st * sizeof(float));
    if (!ring) return 0;
#define BR(i, n, lo, hi) \
    int lo = mir || (i) >= d ? (int)(i) - g->diff : 0; \
    int hi = mir ? (int)(i) + g->diff : (int)minz((i) + d, (n) - 1)
    for (size_t y = 0, hd = 0; y < h; y++) {
        for (size_t nd = minz(y + d + 1, h); hd < nd; hd++) {
            const float *r = src + hd * w; float *hr = ring + (hd % len) * st;
            for (size_t x = 0; x < w; x++) {
                BR(x, w, x0, x1); float sum = 0, ws = 0;
                for (int j = x0; j <= x1; j++) {
                    float kv = g->k[j - (int)x + g->diff];
                    sum += r[mir ? mirror_idx(j, w) : (size_t)j] * kv; ws += kv;
                }
                hr[x] = mir ? sum * g->scale : sum / ws;
            }
        }
        const float *rp[33]; float kw[33], ws = 0; int cnt = 0;
        BR(y, h, y0, y1);
        for (int j = y0; j <= y1; j++)
            rp[cnt] = ring + ((mir ? mirror_idx(j, h) : (size_t)j) % len) * st,
            ws += (kw[cnt++] = g->k[j - (int)y + g->diff]);
        float inv = mir ? g->scale : 1 / ws, *dr = dst + y * w;
        for (int j = 0; j < cnt; j++) kw[j] *= inv;
        for (size_t x = 0; x < w; x++) {
            float v = rp[0][x] * kw[0];
            for (int j = 1; j < cnt; j++) v += rp[j][x] * kw[j];
            dr[x] = v;
        }
    }
#undef BR
    scratch_reset(s, mark); return 1;
}
static bool compute_psycho_f32(const Image3F *rgb, float intensity,
                               PsychoImage *pi, ScratchBuffer *s) {
    size_t w = rgb->c[0].x, h = rgb->c[0].y, n = w * h;
    if (!img3_alloc(&pi->lf, w, h, s) || !img3_alloc(&pi->mf, w, h, s) ||
        !img_alloc(&pi->hf[0], w, h, s) || !img_alloc(&pi->hf[1], w, h, s) ||
        !img_alloc(&pi->uhf[0], w, h, s) || !img_alloc(&pi->uhf[1], w, h, s))
        return 0;
    float *xy[3] = {pi->hf[0].p, pi->hf[1].p, pi->uhf[0].p}, m[8];
    for (int i = 0; i < 8; i++) m[i] = OPSIN_M[i] * intensity;
    for (int c = 0; c < 3; c++)
        if (!blur_f32(rgb->c[c].p, xy[c], w, h, &BLUR_KERNELS[0], 1, s))
            return 0;
    float b0 = OPSIN_B0, b2 = OPSIN_B2;
    for (size_t i = 0; i < n; i++) {
        float br = xy[0][i], bg = xy[1][i], bb = xy[2][i];
        float sv[3] = {fmaxf(m[0] * br + m[1] * bg + m[2] * bb + b0, b0),
                       fmaxf(m[3] * br + m[4] * bg + m[5] * bb + b0, b0),
                       fmaxf(m[6] * (br + bg) + m[7] * bb + b2, b2)};
        for (int c = 0; c < 3; c++)
            sv[c] = fmaxf((19.245013259874995f *
                           flogf(sv[c] + 9.9710635769299145f) -
                           23.16046239805755f) / sv[c], 1e-4f);
        float rv = rgb->c[0].p[i], gv = rgb->c[1].p[i], bv = rgb->c[2].p[i];
        float c0 = fmaxf((m[0] * rv + m[1] * gv + m[2] * bv + b0) * sv[0], b0);
        float c1 = fmaxf((m[3] * rv + m[4] * gv + m[5] * bv + b0) * sv[1], b0);
        xy[0][i] = c0 - c1; xy[1][i] = c0 + c1;
        xy[2][i] = fmaxf((m[6] * (rv + gv) + m[7] * bv + b2) * sv[2], b2);
    }
    float by_k = 0.362267051518f / 14.458268100570f;
    float sup_s = 0.653020556257f, sup_c = 46.0f * (1 - sup_s);
    for (int c = 0; c < 3; c++) {
        float *lr = pi->lf.c[c].p, *mr = pi->mf.c[c].p;
        if (!blur_f32(xy[c], lr, w, h, &BLUR_KERNELS[4], 0, s)) return 0;
        for (size_t i = 0; i < n; i++)
            mr[i] = xy[c][i] - lr[i],
            lr[i] = (c < 2 ? lr[i] : lr[i] - by_k * pi->lf.c[1].p[i]) *
                    LSCALE[c];
    }
    for (int c = 0; c < 3; c++) {
        float *mr = pi->mf.c[c].p, *dst = c < 2 ? pi->hf[c].p : mr;
        if (!blur_f32(mr, dst, w, h, &BLUR_KERNELS[3], 0, s)) return 0;
        if (c == 2) continue;
        for (size_t i = 0; i < n; i++) {
            float mv = dst[i], hv = mr[i] - mv; dst[i] = hv;
            if (!c) mr[i] = remove_range(0.29f, mv);
            else mr[i] = amplify_range(0.1f, mv),
                 pi->hf[0].p[i] *= sup_c / (hv * hv + 46) + sup_s;
        }
    }
    for (int c = 1; c >= 0; c--) {
        float *hr = pi->hf[c].p, *ur = pi->uhf[c].p;
        if (!blur_f32(hr, ur, w, h, &BLUR_KERNELS[1], 0, s)) return 0;
        for (size_t i = 0; i < n; i++) {
            float hv = ur[i], uv = hr[i] - hv;
            hr[i] = !c ? remove_range(1.5f, hv) : amplify_range(
                0.132f, fmaxclamp(hv, 28.4691806922f) * 2.155f);
            ur[i] = !c ? remove_range(0.04f, uv)
                       : fmaxclamp(uv, 5.19175294647f) * 2.69313763794f;
        }
    }
    return 1;
}
static void malta_diff_f32(const float *R a, const float *R b, float *R acc,
                           size_t w, size_t h, int bi, float *R ring,
                           size_t st) {
    float *zrow = ring + 9 * st; double bw = MALTA_W[bi], norm1 = MALTA_N[bi];
    bool lf = bi >= 2;
    double mul = (lf ? 0.611612573796 : 0.39905817637) / 8.5 * norm1;
    float n0 = (float)(mul * sqrt(0.5 * bw)), nf = (float)norm1;
    float n1 = (float)(mul * sqrt(0.33 * bw));
    static const int8_t lft[7][4] = {
        {-3, -3, -2, -2}, {-4, 1, -2, 1}, {-1, -4, -1, -2}, {-3, 2, -2, 1},
        {-2, -3, -1, -2}, {-2, -4, -1, -2}, {-4, 2, -2, 1}};
    for (size_t y = 0, dd = 0; y < h; y++) {
        for (size_t need = minz(y + 5, h); dd < need; dd++) {
            const float *ar = a + dd * w, *br = b + dd * w;
            float *dst = ring + (dd % 9) * st;
            memset(dst, 0, st * sizeof(float));
            for (size_t x = 0; x < w; x++) {
                float av = ar[x], bv = br[x], f0 = fabsf(av);
                float sg = av < 0 ? -1.0f : 1.0f, sb = bv * sg;
                float d = fmaxf(0.55f * f0 - sb, 0) - fmaxf(sb - 1.05f * f0, 0);
                dst[x + 4] = (n0 * (av - bv) + n1 * sg * d) /
                             (nf + 0.5f * (f0 + fabsf(bv)));
            }
        }
        const float *r[9];
        for (int dy = -4; dy <= 4; dy++) {
            ptrdiff_t ry = (ptrdiff_t)y + dy;
            r[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ? zrow + 4
                        : ring + ((size_t)ry % 9) * st + 4;
        }
        float *ar = acc + y * w;
#define G(i, o) (r[i] + x)[o]
#define SYM(dy, dx) (G(4 + (dy), (dx)) + G(4 - (dy), -(dx)))
        for (size_t x = 0; x < w; x++) {
            float p0 = G(4, 0), t;
            if (lf) {
                t = sqf(p0 + SYM(0, 4) + SYM(0, 2)) +
                    sqf(p0 + SYM(4, 0) + SYM(2, 0));
                for (int sv = -1; sv <= 1; sv += 2) for (int k = 0; k < 7; k++)
                    t += sqf(p0 + SYM(lft[k][0] * sv, lft[k][1]) +
                             SYM(lft[k][2] * sv, lft[k][3]));
            } else {
                float hm = p0 + SYM(0, 1), vm = p0 + SYM(1, 0);
                t = sqf(hm + SYM(0, 2) + SYM(0, 3) + SYM(0, 4)) +
                    sqf(vm + SYM(2, 0) + SYM(3, 0) + SYM(4, 0));
                for (int sv = -1; sv <= 1; sv += 2) {
                    float d = p0 + SYM(1, sv);
                    t += sqf(d + 2 * p0 + SYM(2, 2 * sv) + SYM(3, 3 * sv)) +
                         sqf(d + SYM(2, sv) + SYM(3, 2 * sv)) +
                         sqf(d + SYM(1, 2 * sv) + SYM(2, 3 * sv));
                    float q = G(0, sv) + G(1, sv) + G(2, sv) + vm + G(6, -sv);
                    t += sqf(q) + sqf(q + G(7, -sv) + G(8, -sv));
                    q = G(4 - sv, -4) + G(4 - sv, -3) + G(4 - sv, -2) + hm +
                        G(4 + sv, 2);
                    t += sqf(q) + sqf(q + G(4 + sv, 3) + G(4 + sv, 4));
                }
            }
            ar[x] += t;
        }
#undef G
#undef SYM
    }
}
static bool diffmap_psycho_f32(const PsychoImage *p0, const PsychoImage *p1,
                               ImageF *dm, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = dm->x, h = dm->y, n = w * h, st = align8(w + 16);
    float *ring = scratch_alloc(s, 10 * st * sizeof(float));
    if (!ring) return 0;
    memset(ring + 9 * st, 0, st * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        float a = 0;
        for (int c = 0; c < 3; c++)
            a += sqf(p0->mf.c[c].p[i] - p1->mf.c[c].p[i]) * (float)WMUL[3 + c];
        for (int c = 1; c >= 0; c--) {
            float va = p0->hf[c].p[i], vb = p1->hf[c].p[i], f0 = fabsf(va);
            float sb = va < 0 ? -vb : vb;
            float v = fmaxf(0.4f * f0 - sb, 0) + fmaxf(sb - f0, 0);
            a += (sqf(va - vb) + v * v) * (float)(WMUL[c] * 0.8);
        }
        dm->p[i] = a;
    }
    const float *pa[6] = {p0->uhf[1].p, p0->uhf[0].p, p0->hf[1].p,
                          p0->hf[0].p, p0->mf.c[1].p, p0->mf.c[0].p};
    const float *pb[6] = {p1->uhf[1].p, p1->uhf[0].p, p1->hf[1].p,
                          p1->hf[0].p, p1->mf.c[1].p, p1->mf.c[0].p};
    for (int b = 0; b < 6; b++)
        malta_diff_f32(pa[b], pb[b], dm->p, w, h, b, ring, st);
    scratch_reset(s, mark);
    float *ms = scratch_alloc(s, 2 * n * sizeof(float));
    if (!ms) return 0;
    const PsychoImage *ps[2] = {p0, p1};
    for (int k = 0; k < 2; k++) {
        float *mk = ms + (size_t)k * n;
        for (size_t i = 0; i < n; i++) {
            float xd = (ps[k]->uhf[0].p[i] + ps[k]->hf[0].p[i]) * 2.5f;
            float yd = (ps[k]->uhf[1].p[i] + ps[k]->hf[1].p[i]) * 0.4f;
            mk[i] = sqrtf(6.19424080439f *
                          (sqrtf(xd * xd + yd * yd) + 12.61050594197f)) -
                    8.83812822207f;
        }
        if (!blur_f32(mk, mk, w, h, &BLUR_KERNELS[2], 0, s))
            { scratch_reset(s, mark); return 0; }
    }
    for (size_t y = 0; y < h; y++) for (size_t x = 0; x < w; x++) {
        size_t i = y * w + x; float dcv = 0, m;
        for (int c = 0; c < 3; c++)
            dcv += sqf(p0->lf.c[c].p[i] - p1->lf.c[c].p[i]) *
                   (float)WMUL[6 + c];
        FUZZY_ERODE(ms, w, 0, w, h, x, y, m);
        dm->p[i] = mask_combine_dcv(
            m, dm->p[i] + 10 * sqf(ms[i] - ms[n + i]), dcv);
    }
    scratch_reset(s, mark); return 1;
}
static bool subsample2(const Image3F *in, Image3F *out, ScratchBuffer *s) {
    size_t w = in->c[0].x, h = in->c[0].y, xs = (w + 1) / 2, h2 = h / 2;
    if (!img3_alloc(out, xs, (h + 1) / 2, s)) return 0;
    for (int c = 0; c < 3; c++) {
        const float *src = in->c[c].p; float *dst = out->c[c].p;
        for (size_t oy = 0; oy < h2; oy++)
            sub2_row(src + 2 * oy * w, src + (2 * oy + 1) * w, dst + oy * xs,
                     w);
        if (h & 1) sub2_row(src + (h - 1) * w, NULL, dst + h2 * xs, w);
    }
    return 1;
}
static void add_sup2(const ImageF *R src, float w, ImageF *R dst) {
    float sc = 1 - 0.3f * w; size_t dw = dst->x, dh = dst->y, sw = src->x;
    for (size_t y = 0; y < dh; y++) {
        const float *R sr = src->p + (y / 2) * sw;
        float *R dr = dst->p + y * dw; size_t x = 0;
#if defined(BA_NEON) || FM_X86
        fm_vf vsc = FM_SET(sc), vw = FM_SET(w);
        for (; x + 2 * FM_VW <= dw; x += 2 * FM_VW) {
            fm_vf sv = FM_LD(sr + x / 2), s0, s1; v_zip2(sv, sv, &s0, &s1);
            FM_ST(dr + x, FM_FMA(FM_MUL(FM_LD(dr + x), vsc), s0, vw));
            FM_ST(dr + x + FM_VW,
                  FM_FMA(FM_MUL(FM_LD(dr + x + FM_VW), vsc), s1, vw));
        }
#endif
        for (; x < dw; x++) dr[x] = dr[x] * sc + w * sr[x / 2];
    }
}
static bool butter_diffmap(const Image3F *r0, const Image3F *r1, float it,
                           ImageF *dm, ScratchBuffer *s, bool simd) {
    ScratchMark mark = scratch_mark(s);
    size_t x = r0->c[0].x, y = r0->c[0].y;
    if (x < 8 || y < 8) { memset(dm->p, 0, x * y * sizeof(float)); return 1; }
    bool ok;
#ifdef BA_SIMD
    if (simd && x >= 32 && y >= 32) {
        Psycho p0 = {0}, p1 = {0};
        ok = compute_psycho(r0, NULL, NULL, it, &p0, s) &&
             compute_psycho(r1, NULL, NULL, it, &p1, s) &&
             diffmap_psycho(&p0, &p1, dm, s);
    } else
#endif
    {
        PsychoImage p0 = {0}, p1 = {0};
        ok = compute_psycho_f32(r0, it, &p0, s) &&
             compute_psycho_f32(r1, it, &p1, s) &&
             diffmap_psycho_f32(&p0, &p1, dm, s);
    }
    scratch_reset(s, mark);
    if (!ok) return 0;
    size_t xs = (x + 1) / 2, ys = (y + 1) / 2;
    if (xs >= 8 && ys >= 8) {
        Image3F s0 = {0}, s1 = {0}; ImageF sub = {0};
        ok = subsample2(r0, &s0, s) && subsample2(r1, &s1, s) &&
             img_alloc(&sub, xs, ys, s) &&
             butter_diffmap(&s0, &s1, it, &sub, s, simd);
        if (ok) add_sup2(&sub, 0.5f, dm);
        scratch_reset(s, mark);
        if (!ok) return 0;
    }
    return 1;
}
static double pnorm_score(const ImageF *dm, int pnorm) {
    double p = pnorm <= 0 ? 3.0 : (double)pnorm, sum[3] = {0}, v = 0, scale = 1;
    size_t n = dm->x * dm->y;
    if (fabs(p - 3) < 1e-6) {
        double s0 = 0, s1 = 0, s2 = 0;
        for (size_t i = 0; i < n; i++) {
            double d = dm->p[i], d3 = d * d * d, d6 = d3 * d3;
            s0 += d3; s1 += d6; s2 += d6 * d6;
        }
        sum[0] = s0; sum[1] = s1; sum[2] = s2;
    } else {
        scale = 0;
        for (size_t i = 0; i < n; i++) {
            if (!fmetrics_finite(dm->p[i])) return -1;
            scale = fmax(scale, dm->p[i]);
        }
        if (!scale) return 0;
        for (size_t i = 0; i < n; i++) {
            double d2 = pow(dm->p[i] / scale, p);
            sum[0] += d2; d2 *= d2; sum[1] += d2; sum[2] += d2 * d2;
        }
    }
    for (int k = 0; k < 3; k++)
        v += pow(sum[k] / (double)n, 1 / (p * (double)(1 << k)));
    return scale * (v / 3);
}
static bool load_rgb(const FmetricsImg *src, Image3F *dst, ScratchBuffer *s) {
    size_t w = src->width, h = src->height;
    if (!img3_alloc(dst, w, h, s)) return 0;
    for (size_t y = 0; y < h; y++)
        load_rgb_row(src, y, dst->c[0].p + y * w, dst->c[1].p + y * w,
                     dst->c[2].p + y * w);
    return 1;
}
static FmetricsErr butteraugli_cmp(FmetricsWorkspace *ws,
                                   const FmetricsImg *ref,
                                   const FmetricsImg *dst,
                                   const FmetricsButteraugliOptions *o,
                                   double *result, uint32_t *map) {
    if (!ref || !dst || !o || !result || !ref->data || !dst->data || !ws)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    FmetricsErr e;
    float peak = 1;
    if ((e = fmetrics_validate_limit(ref, 0x7e800000u, NULL, &peak)) ||
        (e = fmetrics_validate_limit(dst, 0x7e800000u, NULL, &peak))) return e;
    if (ref->width != dst->width || ref->height != dst->height)
        return FMETRICS_ERR_DIMENSION_MISMATCH;
    uint32_t bits; memcpy(&bits, &o->intensity_target, sizeof(bits));
    if (!bits || bits >= 0x7f800000u) return FMETRICS_ERR_INVALID_ARGUMENT;
    size_t w = ref->width, h = ref->height, pixel = 116, row = 304;
    size_t base = 65536;
#ifdef BA_SIMD
    bool simd = w >= 32 && h >= 32 &&
        (sizeof(pt) == 4 || (double)peak * o->intensity_target <= 65504);
    if (simd)
        pixel = sizeof(pt) == 2 ? 48 : 76, row = 1480, base = 262144;
#endif
    if (w + 64 > (SIZE_MAX - base) / row) return FMETRICS_ERR_OUT_OF_MEMORY;
    size_t need = (w + 64) * row + base;
    if (w > (SIZE_MAX - need) / pixel / h ||
        !workspace_reserve(ws, need + w * h * pixel))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    ScratchBuffer *s = &ws->scratch; ImageF dm = {0};
#ifdef BA_SIMD
    if (simd) {
        size_t xs = (w + 1) / 2, ys = (h + 1) / 2;
        Image3F s0 = {0}, s1 = {0}; ImageF sub = {0}; Psycho p0 = {0}, p1 = {0};
        if (!img_alloc(&dm, w, h, s) || !img3_alloc(&s0, xs, ys, s) ||
            !img3_alloc(&s1, xs, ys, s) || !img_alloc(&sub, xs, ys, s))
            return FMETRICS_ERR_OUT_OF_MEMORY;
        ScratchMark mark = scratch_mark(s);
        bool ok = compute_psycho(NULL, ref, &s0, o->intensity_target, &p0, s) &&
                  compute_psycho(NULL, dst, &s1, o->intensity_target, &p1, s) &&
                  diffmap_psycho(&p0, &p1, &dm, s);
        scratch_reset(s, mark);
        if (!ok || !butter_diffmap(&s0, &s1, o->intensity_target,
                                   &sub, s, true))
            return FMETRICS_ERR_OUT_OF_MEMORY;
        add_sup2(&sub, 0.5f, &dm);
    } else
#endif
    {
        Image3F r = {0}, d = {0};
        if (!load_rgb(ref, &r, s) || !load_rgb(dst, &d, s) ||
            !img_alloc(&dm, w, h, s) ||
            !butter_diffmap(&r, &d, o->intensity_target, &dm, s, false))
            return FMETRICS_ERR_OUT_OF_MEMORY;
    }
    double val = pnorm_score(&dm, o->pnorm);
    if (val < 0 || !fmetrics_finite(val)) return FMETRICS_ERR_INVALID_ARGUMENT;
    *result = val;
    if (map) for (size_t i = 0; i < dm.x * dm.y; i++)
        map[i] = TURBO_COLORMAP[iclip((int)lrint(
            fminf(1, dm.p[i] / 4) * 255), 0, 255)];
    return FMETRICS_OK;
}
FmetricsErr fmetrics_butteraugli_cmp(
    FmetricsWorkspace *ws, const FmetricsImg *ref, const FmetricsImg *dst,
    const FmetricsButteraugliOptions *o, double *result) {
    return butteraugli_cmp(ws, ref, dst, o, result, NULL);
}
FmetricsErr fmetrics_butteraugli_cmp_map(
    FmetricsWorkspace *ws, const FmetricsImg *ref, const FmetricsImg *dst,
    const FmetricsButteraugliOptions *o, double *result, uint32_t *error_map) {
    if (!error_map) return FMETRICS_ERR_INVALID_ARGUMENT;
    return butteraugli_cmp(ws, ref, dst, o, result, error_map);
}
