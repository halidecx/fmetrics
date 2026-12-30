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

#include "../common/util.h"
#include "../fmetrics.h"
#include "internal.h"

#define NOINLINE __attribute__((noinline))
#define AINLINE static inline __attribute__((always_inline))
#define R restrict

static bool img_alloc(ImageF *im, size_t x, size_t y, ScratchBuffer *s) {
    im->x = x; im->y = y;
    im->p = scratch_alloc(s, (x * y + 16) * sizeof(float));
    if (!im->p) return false;
    memset(im->p + x * y, 0, 16 * sizeof(float));
    return true;
}
static bool img3_alloc(Image3F *im, size_t x, size_t y, ScratchBuffer *s) {
    for (int c = 0; c < 3; c++)
        if (!img_alloc(&im->c[c], x, y, s)) return false;
    return true;
}
static inline size_t align8(size_t n) { return (n + 7) & ~(size_t)7; }
static inline size_t minz(size_t a, size_t b) { return a < b ? a : b; }
static inline float sqf(float s) { return s * s; }
static inline size_t mirror_idx(int x, size_t n) {
    while (x < 0 || x >= (int)n) x = x < 0 ? -x - 1 : 2 * (int)n - 1 - x;
    return (size_t)x;
}
static inline float fmaxclamp(float v, float m) {
    const float c = v > m ? m : v < -m ? -m : v;
    return (v - c) * 0.724216145665f + c;
}
static inline float remove_range(float w, float x) {
    return x > w ? x - w : x < -w ? x + w : 0.0f;
}
static inline float amplify_range(float w, float x) {
    return x > w ? x + w : x < -w ? x - w : 2.0f * x;
}
static inline void store_min3(float v, float *m0, float *m1, float *m2) {
    if (v >= *m2) return;
    if (v < *m0) { *m2 = *m1; *m1 = *m0; *m0 = v; }
    else if (v < *m1) { *m2 = *m1; *m1 = v; }
    else *m2 = v;
}
#define FUZZY_ERODE(p, st, yb, w, h, x, y, res) do { \
    float e0 = (float)(p)[((y) - (yb)) * (st) + (x)], e1 = 2 * e0, e2 = e1; \
    for (int dy = -1; dy <= 1; dy++) { \
        if ((dy < 0 && (y) < 3) || (dy > 0 && (y) + 3 >= (h))) continue; \
        const size_t ny = (size_t)((ptrdiff_t)(y) + dy * 3) - (yb); \
        for (int dx = -1; dx <= 1; dx++) \
            if ((dx || dy) && !(dx < 0 && (x) < 3) && \
                !(dx > 0 && (x) + 3 >= (w))) \
                store_min3((float)(p)[ny * (st) + \
                           (size_t)((ptrdiff_t)(x) + dx * 3)], &e0, &e1, &e2); \
    } \
    (res) = 0.45f * e0 + 0.3f * e1 + 0.25f * e2; \
} while (0)
static inline float mask_combine_dcv(float m, float acv, float dcv) {
    const float va = (GLOBAL_SCALE) *
        (1.0f + 2.5485944793f / (0.451936922203f * m + 0.829591754942f));
    const float vd = (GLOBAL_SCALE) *
        (1.0f + 0.505054525019f / (3.87449418804f * m + 0.20025578522f));
    return sqrtf(fmaxf(0.0f, dcv * vd * vd + acv * va * va));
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
    0.02f, 0.20480129041026129f,
};
static const float LSCALE[3] = {33.832837186260f, 14.458268100570f,
                                49.87984651440f};

#ifdef BA_NEON
typedef float32x4_t f32x4;
#define FLD(p) vld1q_f32(p)
#define FST(p, v) vst1q_f32((p), (v))
#define FDUP(v) vdupq_n_f32(v)
#define FADD(a, b) vaddq_f32((a), (b))
#define FSUB(a, b) vsubq_f32((a), (b))
#define FMUL(a, b) vmulq_f32((a), (b))
#define FMULN(a, c) vmulq_n_f32((a), (c))
#define FFMA(a, b, c) vfmaq_f32((a), (b), (c))
#define FFMAN(a, b, c) vfmaq_n_f32((a), (b), (c))
#define FMAX(a, b) vmaxq_f32((a), (b))
#endif

static void load_rgb_row(const FmetricsImg *src, size_t y, float *R c0,
                         float *R c1, float *R c2) {
    size_t w = src->width;
    const uint8_t *rp = (const uint8_t *)src->data + y * src->stride;
    if (src->format == FMETRICS_PIX_FMT_RGB_FLOAT) {
        size_t x = 0;
#ifdef BA_NEON
        for (; x + 4 <= w; x += 4) {
            float32x4x3_t rgb = fmetrics_load4(rp + x * 12);
            FST(c0 + x, rgb.val[0]); FST(c1 + x, rgb.val[1]);
            FST(c2 + x, rgb.val[2]);
        }
#elif FM_X86
        for (; x + 4 <= w; x += 4) {
            float t[12];
            memcpy(t, rp + x * 12, sizeof(t));
            __m128 a = _mm_loadu_ps(t), b = _mm_loadu_ps(t + 4);
            __m128 c = _mm_loadu_ps(t + 8);
            __m128 ab = _mm_shuffle_ps(a, b, 0x19);
            __m128 bc = _mm_shuffle_ps(b, c, 0x9e);
            _mm_storeu_ps(c0 + x, _mm_shuffle_ps(a, bc, 0x8c));
            _mm_storeu_ps(c1 + x, _mm_shuffle_ps(ab, bc, 0xdc));
            _mm_storeu_ps(c2 + x, _mm_shuffle_ps(ab, c, 0xc9));
        }
#endif
        for (; x < w; x++) {
            float rgb[3];
            memcpy(rgb, rp + x * 12, sizeof(rgb));
            c0[x] = rgb[0]; c1[x] = rgb[1]; c2[x] = rgb[2];
        }
    } else for (size_t x = 0; x < w; x++) {
        c0[x] = SRGB_LUT[rp[x * 3]]; c1[x] = SRGB_LUT[rp[x * 3 + 1]];
        c2[x] = SRGB_LUT[rp[x * 3 + 2]];
    }
}

#if defined(BA_FP16) || FM_X86
static const float K33_Q[5] = {0.2342472f, 0.2078698f, 0.1121562f,
                               0.0607333f, 0.0021171f};
static inline float kb_w(int j, int p, int n, float m0, float mp, float me,
                         const float *kf) {
    float kv = kf[j < p ? p - j : j - p];
    return j == 0 ? kv * m0 : j == n - 2 ? kv * mp : j == n - 1 ? kv * me : kv;
}

typedef struct { float w[3]; size_t y[3]; } Down2W;

static Down2W down2_w(size_t i, size_t n, size_t full, float m0, float m1) {
    if (i == 0) {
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

#define HBLUR_EDGE(T, RAD, WEXPR) do { \
    for (size_t x = x0; x < x1; x++) { \
        int a = x < (RAD) ? 0 : (int)x - (RAD); \
        int b = (int)minz(x + (RAD), n - 1); \
        float sum = 0.0f, wt = 0.0f; \
        for (int j = a; j <= b; j++) { \
            float kv = (WEXPR); sum += (float)r[j] * kv; wt += kv; \
        } \
        dst[x] = (T)(sum / wt); \
    } \
} while (0)
#define VBLUR_EDGE(T, RAD, IDX, WEXPR, W, H) do { \
    int y0 = y < (RAD) ? 0 : (int)y - (RAD); \
    int y1 = (int)minz(y + (RAD), (H) - 1), cnt = 0; \
    const T *rp[2 * (RAD) + 1]; \
    float kw[2 * (RAD) + 1], wt = 0.0f; \
    for (int j = y0; j <= y1; j++) { \
        rp[cnt] = ring + (IDX) * st; wt += (kw[cnt++] = (WEXPR)); \
    } \
    for (int j = 0; j < cnt; j++) kw[j] /= wt; \
    for (size_t x = 0; x < (W); x++) { \
        float s = (float)rp[0][x] * kw[0]; \
        for (int j = 1; j < cnt; j++) s += (float)rp[j][x] * kw[j]; \
        dst[x] = (T)s; \
    } \
} while (0)
#define RING_PTRS(rp, ring, st, y, RAD, M) do { \
    (rp)[0] = (ring) + ((y) M) * (st); \
    for (size_t d = 1; d <= (RAD); d++) { \
        (rp)[2 * d - 1] = (ring) + (((y) - d) M) * (st); \
        (rp)[2 * d] = (ring) + (((y) + d) M) * (st); \
    } \
} while (0)

NOINLINE static void blur9_b_f32(const float *R r, float *R dst, size_t n,
                                 float mp, float me, size_t x0, size_t x1) {
    HBLUR_EDGE(float, 4, kb_w(j, (int)x, (int)n, 0.625f, mp, me, K33_Q));
}
#endif

#ifdef BA_FP16
typedef float16x8_t f16x8;
#define HLD(p) vld1q_f16(p)
#define HST(p, v) vst1q_f16((p), (v))
#define HDUP(v) vdupq_n_f16((f16)(v))
#define HADD(a, b) vaddq_f16((a), (b))
#define HSUB(a, b) vsubq_f16((a), (b))
#define HMUL(a, b) vmulq_f16((a), (b))
#define HMULN(a, c) vmulq_n_f16((a), (f16)(c))
#define HFMA(a, b, c) vfmaq_f16((a), (b), (c))
#define HFMAN(a, b, c) vfmaq_n_f16((a), (b), (f16)(c))
#define HMIN(a, b) vminq_f16((a), (b))
#define HMAX(a, b) vmaxq_f16((a), (b))
#define HSGN(a, s) vandq_u16(vreinterpretq_u16_f16(a), (s))
#define HXOR(a, s) vreinterpretq_f16_u16(veorq_u16( \
    vreinterpretq_u16_f16(a), (s)))

#define B3T(k) (dw.w[0] * (float)rm[k] + dw.w[1] * (float)r0[k] + \
                dw.w[2] * (float)rp[k])
#define F52(a, b, c) FFMAN(FMULN((a), 0.5f), FADD((b), (c)), 0.25f)
#define H52(a, b, c) HFMAN(HMULN((a), 0.5f), HADD((b), (c)), 0.25f)
#define DEF_DOWN2(NAME, T, VT, V2T, STEP, VLD2, VST, VDUP, VEXT, M52) \
NOINLINE static void NAME(const T *src, size_t mask, size_t st, T *R dst, \
                          size_t w, size_t hw, Down2W dw, float m0, float m1) \
{ \
    const T *rm = src + (dw.y[0] & mask) * st; \
    const T *r0 = src + (dw.y[1] & mask) * st; \
    const T *rp = src + (dw.y[2] & mask) * st; \
    float v0 = B3T(0) * m0, v1 = B3T(1); \
    dst[0] = (T)((0.5f * v0 + 0.25f * v1) / (0.5f * m0 + 0.25f)); \
    size_t hend = hw - (m1 != 1.0f ? 2 : 1), i = 1; \
    if (dw.w[1] == 0.5f) { \
        VT pod = VDUP(v1); \
        for (; i + (STEP) <= hend; i += (STEP)) { \
            V2T am = VLD2(rm + 2 * i), a0 = VLD2(r0 + 2 * i); \
            V2T ap = VLD2(rp + 2 * i); \
            VT ev = M52(a0.val[0], am.val[0], ap.val[0]); \
            VT od = M52(a0.val[1], am.val[1], ap.val[1]); \
            VST(dst + i, M52(ev, VEXT(pod, od, (STEP) - 1), od)); \
            pod = od; \
        } \
    } \
    for (; i < hend; i++) \
        dst[i] = (T)(0.5f * B3T(2 * i) + \
                     0.25f * (B3T(2 * i - 1) + B3T(2 * i + 1))); \
    if (m1 != 1.0f) { \
        size_t x2 = 2 * (hw - 2); \
        float wp = x2 + 1 == w - 1 ? 0.25f * m1 : 0.25f; \
        dst[hw - 2] = (T)((0.25f * B3T(x2 - 1) + 0.5f * B3T(x2) + \
                           wp * B3T(x2 + 1)) / (0.75f + wp)); \
    } \
    dst[hw - 1] = (T)(w & 1 ? (0.25f * B3T(w - 2) + 0.5f * m1 * B3T(w - 1)) / \
                              (0.25f + 0.5f * m1) : B3T(w - 1)); \
}
DEF_DOWN2(down2_f32, float, f32x4, float32x4x2_t, 4, vld2q_f32, FST,
          vdupq_n_f32, vextq_f32, F52)
DEF_DOWN2(down2_hh, f16, f16x8, float16x8x2_t, 8, vld2q_f16, HST,
          HDUP, vextq_f16, H52)
#undef B3T
#undef F52
#undef H52
#undef DEF_DOWN2

AINLINE f32x4 b9_v4(f32x4 c, f32x4 p1, f32x4 p2, f32x4 p3, f32x4 p4, f32x4 k) {
    f32x4 s = vfmaq_laneq_f32(vmulq_laneq_f32(c, k, 0), p1, k, 1);
    return FFMAN(vfmaq_laneq_f32(vfmaq_laneq_f32(s, p2, k, 2), p3, k, 3), p4,
                 K33_Q[4]);
}
#define P9(a, b) FADD(FLD(a), FLD(b))
NOINLINE static void blur9_h_f32(const float *R r, float *R dst, size_t qw,
                                 float mp, float me) {
    if (qw <= 11) { blur9_b_f32(r, dst, qw, mp, me, 0, qw); return; }
    blur9_b_f32(r, dst, qw, mp, me, 0, 5);
    f32x4 k = FLD(K33_Q);
    size_t x = 5;
    for (; x + 4 <= qw - 6; x += 4) {
        const float *p = r + x;
        FST(dst + x, b9_v4(FLD(p), P9(p - 1, p + 1), P9(p - 2, p + 2),
                           P9(p - 3, p + 3), P9(p - 4, p + 4), k));
    }
    blur9_b_f32(r, dst, qw, mp, me, x, qw);
}
NOINLINE static void blur9_v_f32(const float *R ring, size_t st, size_t qw,
                                 size_t qh, size_t y, float mp, float me,
                                 float *R dst) {
    if (y >= 5 && y + 6 < qh) {
        const float *r[9];
        RING_PTRS(r, ring, st, y, 4, & 15);
        f32x4 k = FLD(K33_Q);
        for (size_t x = 0; x < qw; x += 4)
            FST(dst + x, b9_v4(FLD(r[0] + x), P9(r[1] + x, r[2] + x),
                               P9(r[3] + x, r[4] + x), P9(r[5] + x, r[6] + x),
                               P9(r[7] + x, r[8] + x), k));
    } else
        VBLUR_EDGE(float, 4, (size_t)j & 15,
                   kb_w(j, (int)y, (int)qh, 0.625f, mp, me, K33_Q), qw, qh);
    dst[qw] = dst[qw - 1];
}
#undef P9

#define B7(v0, p1, p2, p3, vk) vfmaq_laneq_f16(vfmaq_laneq_f16( \
    vfmaq_laneq_f16(vmulq_laneq_f16((v0), (vk), 0), (p1), (vk), 1), \
    (p2), (vk), 2), (p3), (vk), 3)
AINLINE f16x8 vblur7_f16(const f16 *const *rp, size_t x, f16x8 vk) {
    return B7(HLD(rp[0] + x), HADD(HLD(rp[1] + x), HLD(rp[2] + x)),
              HADD(HLD(rp[3] + x), HLD(rp[4] + x)),
              HADD(HLD(rp[5] + x), HLD(rp[6] + x)), vk);
}
AINLINE f16x8 hblur7_f16(const f16 *p, f16x8 vk) {
    return B7(HLD(p), HADD(HLD(p - 1), HLD(p + 1)),
              HADD(HLD(p - 2), HLD(p + 2)), HADD(HLD(p - 3), HLD(p + 3)), vk);
}
#undef B7
NOINLINE static void blur7_b_hh(const f16 *R r, f16 *R dst, size_t n,
                                float m0, float me, const float *R kf,
                                size_t x0, size_t x1) {
    HBLUR_EDGE(f16, 3, kb_w(j, (int)x, (int)n, m0, 1.0f, me, kf));
}
NOINLINE static void blur7_h_hh(const f16 *R r, f16 *R dst, size_t w,
                                float m0, float me, const float *R kf,
                                const f16 *R kh) {
    size_t b = m0 == 1.0f && me == 1.0f ? 3 : 4;
    if (w <= 2 * b) { blur7_b_hh(r, dst, w, m0, me, kf, 0, w); return; }
    blur7_b_hh(r, dst, w, m0, me, kf, 0, b);
    f16x8 vk = HLD(kh);
    size_t x = b, end = w - b;
    for (; x + 16 <= end; x += 16) {
        HST(dst + x, hblur7_f16(r + x, vk));
        HST(dst + x + 8, hblur7_f16(r + x + 8, vk));
    }
    for (; x + 8 <= end; x += 8) HST(dst + x, hblur7_f16(r + x, vk));
    blur7_b_hh(r, dst, w, m0, me, kf, x, w);
}
NOINLINE static void blur7_v_hh(const f16 *R ring, size_t st, size_t w,
                                size_t h, size_t y, float m0, float me,
                                const float *R kf, const f16 *R kh,
                                f16 *R dst) {
    size_t b = m0 == 1.0f && me == 1.0f ? 3 : 4;
    if (y >= b && y + b < h) {
        const f16 *rp[7];
        RING_PTRS(rp, ring, st, y, 3, % 7);
        f16x8 vk = HLD(kh);
        for (size_t x = 0; x < w; x += 8) HST(dst + x, vblur7_f16(rp, x, vk));
    } else
        VBLUR_EDGE(f16, 3, (size_t)j % 7,
                   kb_w(j, (int)y, (int)h, m0, 1.0f, me, kf), w, h);
    dst[w] = dst[w - 1];
}

typedef struct {
    Image3F lf;
    f16 *mf[3], *hf[2], *uhf[2];
    size_t x, y, lfs;
} PsychoH;

AINLINE f16x8 rcp_f16(f16x8 v) {
    f16x8 r = vrecpeq_f16(v);
    return HMUL(r, vrecpsq_f16(v, r));
}
AINLINE f16x8 remove_range_f16(f16x8 w, f16x8 x) {
    f16x8 r = HMAX(HSUB(vabsq_f16(x), w), HDUP(0));
    return vreinterpretq_f16_u16(vorrq_u16(
        vreinterpretq_u16_f16(r), HSGN(x, vdupq_n_u16(0x8000u))));
}
AINLINE f16x8 amplify_range_f16(f16x8 w, f16x8 x) {
    return HADD(x, HMAX(HMIN(x, w), vnegq_f16(w)));
}
AINLINE f16x8 fmaxclamp_f16(f16x8 v, f16x8 m) {
    f16x8 c = HMAX(HMIN(v, m), vnegq_f16(m));
    return HFMAN(c, HSUB(v, c), 0.724216145665f);
}

NOINLINE static void up4_sub_row_h(const float *R qp, const float *R qc,
                                   float w0, float w1, const float *R xr,
                                   f16 *R mr, size_t w) {
    size_t i = 0;
    for (; 4 * i + 32 <= w; i += 8) {
        f32x4 d[2][4];
        for (size_t k = 0; k < 2; k++) {
            size_t j = i + 4 * k;
            f32x4 a = FLD(qc + j), b = FLD(qc + j + 1);
            if (qp) {
                a = FFMAN(FMULN(FLD(qp + j), w0), a, w1);
                b = FFMAN(FMULN(FLD(qp + j + 1), w0), b, w1);
            }
            f32x4 s2 = FMULN(FADD(a, b), 0.5f);
            float32x4x4_t xv = vld4q_f32(xr + 4 * j);
            d[k][0] = FSUB(xv.val[0], a);
            d[k][1] = FSUB(xv.val[1], FMULN(FADD(a, s2), 0.5f));
            d[k][2] = FSUB(xv.val[2], s2);
            d[k][3] = FSUB(xv.val[3], FMULN(FADD(s2, b), 0.5f));
        }
        float16x8x4_t out;
        for (int p = 0; p < 4; p++)
            out.val[p] = vcvt_high_f16_f32(vcvt_f16_f32(d[0][p]), d[1][p]);
        vst4q_f16(mr + 4 * i, out);
    }
    for (size_t x = 4 * i; x < w; x++) {
        size_t j = x >> 2;
        float u = (float)(x & 3) * 0.25f;
        float va = qp ? w0 * qp[j] + w1 * qc[j] : qc[j];
        float vb = qp ? w0 * qp[j + 1] + w1 * qc[j + 1] : qc[j + 1];
        mr[x] = (f16)(xr[x] - ((1.0f - u) * va + u * vb));
    }
}
NOINLINE static void opsin_bv_row(const float *R cr, const float *R h,
                                  size_t st, const size_t ys[5], float *R o0,
                                  float *R o1, size_t w, float bias) {
    const BlurKernel *g = &BLUR_KERNELS[0];
    float k0 = g->k[2] * g->scale, k1 = g->k[3] * g->scale;
    float k2 = g->k[4] * g->scale;
    f32x4 vb = FDUP(bias);
    const float *r[5] = {h + ys[0] * st, h + ys[1] * st, h + ys[2] * st,
                         h + ys[3] * st, h + ys[4] * st};
    for (size_t x = 0; x < w; x += 4) {
        f32x4 s = FFMAN(FMULN(FLD(r[2] + x), k0),
                        FADD(FLD(r[1] + x), FLD(r[3] + x)), k1);
        s = FMAX(FFMAN(s, FADD(FLD(r[0] + x), FLD(r[4] + x)), k2), vb);
        int32x4_t u = vsubq_s32(
            vreinterpretq_s32_f32(FADD(s, FDUP(9.9710635769299145f))),
            vdupq_n_s32(0x3f800000));
        f32x4 gv = FFMAN(FDUP(-23.16046239805755f), vcvtq_f32_s32(u),
                         19.245013259874995f * 0.69314718056f / 8388608.0f);
        f32x4 ri = vrecpeq_f32(s);
        s = FMAX(FMUL(gv, FMUL(ri, vrecpsq_f32(s, ri))), FDUP(1e-4f));
        f32x4 cv = FMAX(FMUL(FLD(cr + x), s), vb);
        if (o1) {
            f32x4 c0 = FLD(o0 + x);
            FST(o0 + x, FSUB(c0, cv)); FST(o1 + x, FADD(c0, cv));
        } else FST(o0 + x, cv);
    }
}
AINLINE void up2_mf_16(const f16 *R f0, const f16 *R f1, f16 *R mr,
                       f16 *R hr, f16 *R h0, int mode, bool avg) {
    const float sup_s = 0.653020556257f, sup_c = 46.0f * (1.0f - sup_s);
    f16x8 vw = HDUP(mode == 0 ? 0.29f : 0.1f), vs = HDUP(sup_s);
    f16x8 v46s = HDUP(46.0f / 64.0f), vcs = HDUP(sup_c / 64.0f);
    f16x8 a = HLD(f0), an = HLD(f0 + 1);
    if (avg) {
        a = HMULN(HADD(a, HLD(f1)), 0.5f);
        an = HMULN(HADD(an, HLD(f1 + 1)), 0.5f);
    }
    f16x8 od = HMULN(HADD(a, an), 0.5f);
    f16x8 mv[2] = {vzip1q_f16(a, od), vzip2q_f16(a, od)};
    for (size_t k = 0; k < 2; k++) {
        size_t o = 8 * k;
        if (mode == 2) { HST(mr + o, mv[k]); continue; }
        f16x8 hv = HSUB(HLD(mr + o), mv[k]);
        HST(hr + o, hv);
        if (mode == 0) HST(mr + o, remove_range_f16(vw, mv[k]));
        else {
            HST(mr + o, amplify_range_f16(vw, mv[k]));
            f16x8 sv = HMULN(hv, 0.125f);
            HST(h0 + o, HMUL(HLD(h0 + o),
                             HFMA(vs, vcs, rcp_f16(HFMA(v46s, sv, sv)))));
        }
    }
}
NOINLINE static void up2_mf_tail(const f16 *R f0, const f16 *R f1, f16 *R mr,
                                 f16 *R hr, f16 *R h0, size_t n, int mode) {
    f16 tm[16] = {0}, th[16], t0[16] = {0};
    if (mode < 2) memcpy(tm, mr, n * sizeof(f16));
    if (mode == 1) memcpy(t0, h0, n * sizeof(f16));
    up2_mf_16(f0, f1, tm, th, t0, mode, f1 != NULL);
    memcpy(mr, tm, n * sizeof(f16));
    if (mode < 2) memcpy(hr, th, n * sizeof(f16));
    if (mode == 1) memcpy(h0, t0, n * sizeof(f16));
}
NOINLINE static void up2_mf_h(const f16 *R f0, const f16 *R f1, f16 *R mr,
                              f16 *R hr, f16 *R h0, size_t w, int mode) {
    size_t we = w & ~(size_t)15;
#define U2L(m, av) for (size_t x = 0; x < we; x += 16) \
    up2_mf_16(f0 + (x >> 1), av ? f1 + (x >> 1) : NULL, mr + x, \
              m < 2 ? hr + x : NULL, m == 1 ? h0 + x : NULL, m, av)
    if (mode == 2) { if (f1) U2L(2, 1); else U2L(2, 0); }
    else if (mode == 0) { if (f1) U2L(0, 1); else U2L(0, 0); }
    else { if (f1) U2L(1, 1); else U2L(1, 0); }
#undef U2L
    if (we < w) up2_mf_tail(f0 + (we >> 1), f1 ? f1 + (we >> 1) : NULL, mr + we,
                            hr ? hr + we : NULL, h0 ? h0 + we : NULL, w - we,
                            mode);
}

typedef struct {
    const PsychoH *p;
    const f16 *src;
    f16 *pr, *kr, *fprev, *fcur, *drow;
    const float *kf;
    size_t w, h, st, hst, pd, hd, hy;
} Dec2Blur7;

static void dec2_up_row(Dec2Blur7 *ms, size_t y, f16 *mr, f16 *hr, f16 *h0,
                        int mode) {
    size_t w = ms->w, h = ms->h, st = ms->st, hst = ms->hst;
    if (y == 0 || (y & 1)) {
        const float *kf = ms->kf;
        f16 kh[8] = {(f16)kf[0], (f16)kf[1], (f16)kf[2], (f16)kf[3]};
        size_t hw = w / 2 + 1, hh = h / 2 + 1;
        float mx = w & 1 ? 0.75f : 0.25f, my = h & 1 ? 0.75f : 0.25f;
        for (size_t nd = minz(ms->hy + 4, hh); ms->hd < nd; ms->hd++) {
            size_t hd = ms->hd;
            Down2W dw = down2_w(hd, hh, h, 1, 1);
            if (ms->p) {
                size_t pn = hd + 1 == hh ? h : minz(2 * hd + 2, h);
                const float mul = 6.19424080439f;
                f16x8 vb = HDUP(mul * 12.61050594197f);
                f16x8 vs = HDUP(8.83812822207f);
                for (; ms->pd < pn; ms->pd++) {
                    size_t off = ms->pd * w;
                    const f16 *R u0 = ms->p->uhf[0] + off;
                    const f16 *R h0p = ms->p->hf[0] + off;
                    const f16 *R u1 = ms->p->uhf[1] + off;
                    const f16 *R h1p = ms->p->hf[1] + off;
                    f16 *R d = ms->pr + (ms->pd & 3) * st;
                    for (size_t x = 0; x < w; x += 8) {
                        f16x8 xv = HMULN(HADD(HLD(u0 + x), HLD(h0p + x)),
                                         0.625f);
                        f16x8 yv = HMULN(HADD(HLD(u1 + x), HLD(h1p + x)), 0.1f);
                        f16x8 mc = HMULN(vsqrtq_f16(HFMA(HMUL(xv, xv), yv, yv)),
                                         4.0f * mul);
                        HST(d + x, HMUL(mc, rcp_f16(HADD(
                            vsqrtq_f16(HADD(vb, mc)), vs))));
                    }
                }
                down2_hh(ms->pr, 3, st, ms->drow, w, hw, dw, 1, 1);
            } else down2_hh(ms->src, ~(size_t)0, w, ms->drow, w, hw, dw, 1, 1);
            blur7_h_hh(ms->drow, ms->kr + (hd % 7) * hst, hw, 0.75f, mx,
                       kf, kh);
        }
        f16 *t = ms->fprev; ms->fprev = ms->fcur; ms->fcur = t;
        blur7_v_hh(ms->kr, hst, hw, hh, ms->hy++, 0.75f, my, kf, kh, ms->fcur);
    }
    up2_mf_h(y & 1 ? ms->fprev : ms->fcur, y & 1 ? ms->fcur : NULL, mr, hr, h0,
             w, mode);
}

static bool separate_mf_hf_h(f16 *mf[3], f16 *hf[2], size_t w,
                             size_t h, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    static const float kf[4] = {0.268798828125f, 0.211181640625f,
                                0.11688232421875f, 0.03753662109375f};
    size_t hst = align8(w / 2 + 9);
    f16 *hring = scratch_alloc(s, 10 * hst * sizeof(f16));
    if (!hring) return false;
    for (int c = 0; c < 3; c++) {
        Dec2Blur7 ms = {NULL, mf[c], NULL, hring, hring + 8 * hst,
                        hring + 9 * hst, hring + 7 * hst, kf, w, h, 0, hst,
                        0, 0, 0};
        for (size_t y = 0; y < h; y++)
            dec2_up_row(&ms, y, mf[c] + y * w, c < 2 ? hf[c] + y * w : NULL,
                        hf[0] + y * w, c);
    }
    scratch_reset(s, mark);
    return true;
}

AINLINE void hf_uhf_8(const f16 *const *rp, size_t x, const f16 *hr,
                      f16x8 vsk, int c, f16x8 *oh, f16x8 *ou) {
    f16x8 hv = vblur7_f16(rp, x, vsk), uv = HSUB(HLD(hr + x), hv);
    if (c == 0) {
        *oh = remove_range_f16(HDUP(1.5f), hv);
        *ou = remove_range_f16(HDUP(0.04f), uv);
    } else {
        *oh = amplify_range_f16(
            HDUP(0.132f), HMULN(fmaxclamp_f16(hv, HDUP(28.4691806922f)),
                                2.155f));
        *ou = HMULN(fmaxclamp_f16(uv, HDUP(5.19175294647f)), 2.69313763794f);
    }
}

NOINLINE static void hf_uhf_v7(const f16 *const *R rp, f16 *R hr, f16 *R ur,
                               size_t w, const f16 *R sk, int c) {
    f16x8 vsk = HLD(sk), hv, uv;
    size_t x = 0;
    for (; x + 8 <= w; x += 8) {
        hf_uhf_8(rp, x, hr, vsk, c, &hv, &uv);
        HST(hr + x, hv); HST(ur + x, uv);
    }
    if (x < w) {
        f16 th[8], tu[8];
        hf_uhf_8(rp, x, hr, vsk, c, &hv, &uv);
        HST(th, hv); HST(tu, uv);
        memcpy(hr + x, th, (w - x) * sizeof(f16));
        memcpy(ur + x, tu, (w - x) * sizeof(f16));
    }
}

static bool separate_hf_uhf_h(f16 *hf[2], f16 *uhf[2], size_t w, size_t h,
                              ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    const BlurKernel *g = &BLUR_KERNELS[1];
    size_t st = align8(w + 8);
    f16 *ring = scratch_alloc(s, 8 * st * sizeof(f16));
    if (!ring) return false;
    f16 *vrow = ring + 7 * st, sk[8] = {0}, sk1[8] = {(f16)1};
    float kf[4];
    for (int d = 0; d < 4; d++) {
        kf[d] = g->k[3 + d] * g->scale; sk[d] = (f16)kf[d];
    }
    for (int c = 1; c >= 0; c--) {
        size_t hd = 0;
        for (size_t y = 0; y < h; y++) {
            for (size_t need = minz(y + 4, h); hd < need; hd++)
                blur7_h_hh(hf[c] + hd * w, ring + (hd % 7) * st, w, 1, 1,
                           kf, sk);
            const f16 *rp[7] = {vrow, vrow, vrow, vrow, vrow, vrow, vrow};
            bool mid = y >= 3 && y + 3 < h;
            if (mid) RING_PTRS(rp, ring, st, y, 3, % 7);
            else blur7_v_hh(ring, st, w, h, y, 1, 1, kf, sk, vrow);
            hf_uhf_v7(rp, hf[c] + y * w, uhf[c] + y * w, w, mid ? sk : sk1, c);
        }
    }
    scratch_reset(s, mark);
    return true;
}

static bool opsin_lf_mf_h(const Image3F *rgb, float intensity, Image3F *lf,
                          f16 *mf[3], ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = rgb->c[0].x, h = rgb->c[0].y, st = align8(w + 8);
    size_t hw = w / 2 + 1, hh = h / 2 + 1, hst = align8(hw + 4);
    size_t qw = hw / 2 + 1, qh = hh / 2 + 1, qst = align8(qw + 4);
    float m1x = w & 1 ? 0.75f : 0.25f, m1y = h & 1 ? 0.75f : 0.25f;
    static const float qmp[4] = {1.0f, 1.0f, 0.8125f, 0.9375f};
    static const float qme[4] = {0.375f, 0.625f, 0.0625f, 0.1875f};
    float m[8];
    for (int i = 0; i < 8; i++) m[i] = OPSIN_M[i] * intensity;
    float *buf = scratch_alloc(s, (120 * st + 12 * hst + 53 * qst) *
                               sizeof(float));
    if (!buf) return false;
    float *xring = buf, *hring = xring + 96 * st, *cring = hring + 15 * st;
    float *d2ring = cring + 9 * st, *qring = d2ring + 12 * hst;
    float *qprev[3] = {qring + 48 * qst, qring + 49 * qst, qring + 50 * qst};
    float *qcur = qring + 51 * qst, *qtmp = qring + 52 * qst;
    const BlurKernel *go = &BLUR_KERNELS[0];
    float k0 = go->k[2] * go->scale, k1 = go->k[3] * go->scale;
    float k2 = go->k[4] * go->scale, by_k = 0.362267051518f / 14.458268100570f;
    size_t op_h = 0, op_y = 0, q_h = 0, hd_c[3] = {0};
    for (size_t qy0 = 0; qy0 < qh; qy0 += 2) {
        size_t qy1 = minz(qy0 + 2, qh), q_need = minz(qy1 + 4, qh);
        size_t hd_need = q_need == qh ? hh : minz(2 * q_need, hh);
        size_t op_need = hd_need == hh ? h : minz(2 * hd_need, h);
        for (; op_y < op_need; op_y++) {
            for (size_t hn = minz(op_y + 3, h); op_h < hn; op_h++) {
                size_t hs = op_h % 5, ro = op_h * w;
                float *R c0 = cring + (op_h % 3) * 3 * st;
                const float *R r0 = rgb->c[0].p + ro, *R r1 = rgb->c[1].p + ro;
                const float *R r2 = rgb->c[2].p + ro;
                f32x4 vb0 = FDUP(OPSIN_B0), vb2 = FDUP(OPSIN_B2);
                for (size_t x = 0; x < w; x += 4) {
                    f32x4 r = FLD(r0 + x), g = FLD(r1 + x), b = FLD(r2 + x);
                    FST(c0 + 2 + x,
                        FFMAN(FFMAN(FFMAN(vb0, r, m[0]), g, m[1]), b, m[2]));
                    FST(c0 + st + 2 + x,
                        FFMAN(FFMAN(FFMAN(vb0, r, m[3]), g, m[4]), b, m[5]));
                    FST(c0 + 2 * st + 2 + x,
                        FFMAN(FFMAN(vb2, FADD(r, g), m[6]), b, m[7]));
                }
                for (int c = 0; c < 3; c++) {
                    float *R cc = c0 + (size_t)c * st;
                    float *R dst = hring + ((size_t)c * 5 + hs) * st;
                    cc[0] = cc[3]; cc[1] = cc[2];
                    cc[w + 2] = cc[w + 1]; cc[w + 3] = cc[w];
                    for (size_t x = 0; x < w; x += 4) {
                        const float *p = cc + 2 + x;
                        f32x4 t = FFMAN(FMULN(FLD(p), k0),
                                        FADD(FLD(p - 1), FLD(p + 1)), k1);
                        FST(dst + x,
                            FFMAN(t, FADD(FLD(p - 2), FLD(p + 2)), k2));
                    }
                }
            }
            size_t ys[5], xs = op_y & 31;
            for (int d = -2; d <= 2; d++)
                ys[d + 2] = mirror_idx((int)op_y + d, h) % 5;
            const float *cr = cring + (op_y % 3) * 3 * st + 2;
            float *xo0 = xring + xs * st;
            for (int c = 0; c < 3; c++)
                opsin_bv_row(cr + (size_t)c * st, hring + (size_t)c * 5 * st,
                             st, ys, c < 2 ? xo0 : xring + (64 + xs) * st,
                             c == 1 ? xring + (32 + xs) * st : NULL, w,
                             c < 2 ? OPSIN_B0 : OPSIN_B2);
        }
        for (int c = 0; c < 3; c++) {
            const float *xr = xring + (size_t)c * 32 * st;
            float *dr = d2ring + (size_t)c * 4 * hst;
            float *qr = qring + (size_t)c * 16 * qst;
            for (size_t qd = q_h; qd < q_need; qd++) {
                size_t hn = qd + 1 == qh ? hh : minz(2 * qd + 2, hh);
                for (; hd_c[c] < hn; hd_c[c]++)
                    down2_f32(xr, 31, st, dr + (hd_c[c] & 3) * hst, w, hw,
                              down2_w(hd_c[c], hh, h, 1, 1), 1, 1);
                down2_f32(dr, 3, hst, qtmp, hw, qw,
                          down2_w(qd, qh, hh, 0.75f, m1y), 0.75f, m1x);
                blur9_h_f32(qtmp, qr + (qd & 15) * qst, qw, qmp[w & 3],
                            qme[w & 3]);
            }
            for (size_t qy = qy0; qy < qy1; qy++) {
                blur9_v_f32(qr, qst, qw, qh, qy, qmp[h & 3], qme[h & 3], qcur);
                float *qlr = lf->c[c].p + qy * qst;
                const float *l1r = lf->c[1].p + qy * qst;
                for (size_t i = 0; i < qw; i++)
                    qlr[i] = (c < 2 ? qcur[i] : qcur[i] - by_k * l1r[i]) *
                             LSCALE[c];
                qlr[qw] = qlr[qw - 1];
                for (size_t r = qy ? 0 : 3; r < 4; r++) {
                    size_t yr = 4 * qy - 3 + r;
                    float wt = (float)(r + 1) * 0.25f;
                    if (yr < h)
                        up4_sub_row_h(r < 3 ? qprev[c] : NULL, qcur, 1.0f - wt,
                                      wt, xr + (yr & 31) * st, mf[c] + yr * w,
                                      w);
                }
                float *tq = qprev[c]; qprev[c] = qcur; qcur = tq;
            }
        }
        q_h = q_need;
    }
    scratch_reset(s, mark);
    return true;
}

static f16 *alloc_h(size_t n, ScratchBuffer *s) {
    f16 *p = scratch_alloc(s, (n + 16) * sizeof(f16));
    if (p) memset(p + n, 0, 16 * sizeof(f16));
    return p;
}
static bool compute_psycho_h(const Image3F *rgb, float intensity, PsychoH *pi,
                             ScratchBuffer *s) {
    size_t x = rgb->c[0].x, y = rgb->c[0].y, n = x * y;
    size_t qw = (x / 2 + 1) / 2 + 1, qh = (y / 2 + 1) / 2 + 1;
    pi->x = x; pi->y = y; pi->lfs = align8(qw + 4);
    if (!img3_alloc(&pi->lf, pi->lfs, qh, s)) return false;
    for (int c = 0; c < 3; c++) if (!(pi->mf[c] = alloc_h(n, s))) return false;
    for (int c = 0; c < 2; c++)
        if (!(pi->hf[c] = alloc_h(n, s)) || !(pi->uhf[c] = alloc_h(n, s)))
            return false;
    return opsin_lf_mf_h(rgb, intensity, &pi->lf, pi->mf, s) &&
           separate_mf_hf_h(pi->mf, pi->hf, x, y, s) &&
           separate_hf_uhf_h(pi->hf, pi->uhf, x, y, s);
}

NOINLINE static void malta_diff_row_hh(const f16 *R a, const f16 *R b,
                                       f16 *R dst, size_t w, size_t st,
                                       const float bk[3], bool fast) {
    dst[0] = dst[1] = dst[2] = dst[3] = 0;
    f16 *d = dst + 4;
    f16x8 vk0 = HDUP(bk[0]), vk1 = HDUP(bk[1]), vin = HDUP(bk[2]);
    uint16x8_t vsgn = vdupq_n_u16(0x8000u);
    for (size_t x = 0; x < w; x += 8) {
        f16x8 av = HLD(a + x), bv = HLD(b + x), f0 = vabsq_f16(av);
        uint16x8_t sg = HSGN(av, vsgn);
        f16x8 sb = HXOR(bv, sg);
        f16x8 cl = HMIN(HMAX(sb, HMULN(f0, 0.55f)), HMULN(f0, 1.05f));
        f16x8 res = HFMA(HMUL(vk0, HSUB(av, bv)), vk1, HXOR(HSUB(cl, sb), sg));
        if (!fast) res = HMUL(res, rcp_f16(HFMA(HDUP(1), vin,
                                                HADD(f0, vabsq_f16(bv)))));
        HST(d + x, res);
    }
    memset(dst + w + 4, 0, (st - w - 4) * sizeof(f16));
}

#define ML(i, o) HLD(r[i] + x + (o))
#define MSQ(acc, s) HFMA((acc), (s), (s))
#define M2(a, b) HADD((a), (b))
#define M3(a, b, c) M2(M2((a), (b)), (c))
#define M4(a, b, c, d) M2(M2((a), (b)), M2((c), (d)))
AINLINE f16x8 malta_lf_vec(const f16 *const *r, size_t x) {
    f16x8 p0 = ML(4, 0);
    f16x8 s0 = M2(M2(ML(4, -4), ML(4, -2)), M3(p0, ML(4, 2), ML(4, 4)));
    f16x8 s1 = M2(M2(ML(0, 0), ML(2, 0)), M3(p0, ML(6, 0), ML(8, 0)));
    f16x8 t[2] = {HMUL(s0, s0), HMUL(s1, s1)};
    for (int i = 0; i < 2; i++) {
        int s = i ? 1 : -1;
        f16x8 qa = M3(ML(2, s), p0, ML(6, -s));
        f16x8 qc = M3(ML(4 - s, -2), p0, ML(4 + s, 2));
        f16x8 u = M3(qa, ML(0, s), ML(8, -s)), a = HMUL(u, u);
        t[i] = MSQ(t[i], M2(M2(ML(1, -3 * s), ML(2, -2 * s)),
                            M3(p0, ML(6, 2 * s), ML(7, 3 * s))));
        a = MSQ(a, M3(qc, ML(4 - s, -4), ML(4 + s, 4)));
        t[i] = MSQ(t[i], M3(qa, ML(1, 2 * s), ML(7, -2 * s)));
        a = MSQ(a, M3(qc, ML(2, -3 * s), ML(6, 3 * s)));
        t[i] = MSQ(t[i], M3(qc, ML(4 - 2 * s, -4), ML(4 + 2 * s, 4)));
        a = MSQ(a, M3(qa, ML(0, 2 * s), ML(8, -2 * s)));
        t[i] = M2(t[i], a);
    }
    return M2(t[0], t[1]);
}
AINLINE f16x8 malta_hf_vec(const f16 *const *r, size_t x) {
    f16x8 p0 = ML(4, 0), p2 = M2(p0, p0);
    f16x8 hm = M3(ML(4, -1), p0, ML(4, 1)), vm = M3(ML(3, 0), p0, ML(5, 0));
    f16x8 s0 = M2(M4(ML(4, -4), ML(4, -3), ML(4, -2), hm),
                  M3(ML(4, 2), ML(4, 3), ML(4, 4)));
    f16x8 s1 = M2(M4(ML(0, 0), ML(1, 0), ML(2, 0), vm),
                  M3(ML(6, 0), ML(7, 0), ML(8, 0)));
    f16x8 t[2] = {HMUL(s0, s0), HMUL(s1, s1)};
    for (int i = 0; i < 2; i++) {
        int s = i ? 1 : -1;
        f16x8 d = M3(ML(3, -s), p0, ML(5, s));
        f16x8 sv = M2(M2(ML(0, s), ML(1, s)), M3(ML(2, s), vm, ML(6, -s)));
        f16x8 a = HMUL(sv, sv);
        t[i] = MSQ(t[i], M2(M2(ML(1, -3 * s), ML(2, -2 * s)),
                            M4(d, p2, ML(6, 2 * s), ML(7, 3 * s))));
        a = MSQ(a, M3(sv, ML(7, -s), ML(8, -s)));
        sv = M2(M2(ML(4 - s, -4), ML(4 - s, -3)),
                M3(ML(4 - s, -2), hm, ML(4 + s, 2)));
        t[i] = MSQ(t[i], sv);
        a = MSQ(a, M3(sv, ML(4 + s, 3), ML(4 + s, 4)));
        t[i] = MSQ(t[i], M2(d, M4(ML(1, -2 * s), ML(2, -s),
                                  ML(6, s), ML(7, 2 * s))));
        a = MSQ(a, M2(d, M4(ML(2, -3 * s), ML(3, -2 * s),
                            ML(5, 2 * s), ML(6, 3 * s))));
        t[i] = M2(t[i], a);
    }
    return M2(t[0], t[1]);
}
#undef ML
#undef MSQ
#undef M2
#undef M3
#undef M4

NOINLINE static void malta_row_f16(const f16 *const rp[9], f16 *R acc,
                                   size_t w, bool hf, bool set) {
    if (!hf) for (size_t x = 0; x < w; x += 8)
        HST(acc + x, HADD(HLD(acc + x), malta_lf_vec(rp, x)));
    else if (set) for (size_t x = 0; x < w; x += 8)
        HST(acc + x, malta_hf_vec(rp, x));
    else for (size_t x = 0; x < w; x += 8)
        HST(acc + x, HADD(HLD(acc + x), malta_hf_vec(rp, x)));
}

NOINLINE static void l2diff_row_h(const PsychoH *p0, const PsychoH *p1,
                                  size_t y, const f16 *R m0r, const f16 *R m1r,
                                  f16 *R macc) {
    size_t w = p0->x, off = y * w;
    f16 sm[3], sh[2], sk = (f16)sqrtf(10.0f / 256.0f);
    for (int c = 0; c < 3; c++) sm[c] = (f16)sqrtf((float)WMUL[3 + c] / 256.0f);
    for (int c = 0; c < 2; c++) sh[c] = (f16)sqrtf((float)(WMUL[c] / 320.0));
    uint16x8_t vsgn = vdupq_n_u16(0x8000u);
    for (size_t i = 0; i < w; i += 8) {
        f16x8 a0 = HLD(macc + i), a1 = HDUP(0), d0, d1;
        for (int c = 0; c < 3; c++) {
            d0 = HMULN(HSUB(HLD(p0->mf[c] + off + i),
                            HLD(p1->mf[c] + off + i)), sm[c]);
            if (c & 1) a1 = HFMA(a1, d0, d0); else a0 = HFMA(a0, d0, d0);
        }
        d1 = HMULN(HSUB(HLD(m0r + i), HLD(m1r + i)), sk);
        a1 = HFMA(a1, d1, d1);
        for (int c = 1; c >= 0; c--) {
            f16x8 ha = HLD(p0->hf[c] + off + i), hb = HLD(p1->hf[c] + off + i);
            f16x8 f0 = vabsq_f16(ha), sb = HXOR(hb, HSGN(ha, vsgn));
            d0 = HMULN(HSUB(ha, hb), sh[c]);
            d1 = HMULN(HSUB(HMIN(HMAX(sb, HMULN(f0, 0.4f)), f0), sb), sh[c]);
            a0 = HFMA(a0, d0, d0); a1 = HFMA(a1, d1, d1);
        }
        HST(macc + i, HADD(a0, a1));
    }
}
NOINLINE static void dcv_row_q4(const PsychoH *p0, const PsychoH *p1, size_t y,
                                float *R dcv) {
    size_t w = p0->x, qst = p0->lfs, qh = p0->lf.c[0].y;
    size_t q0 = y >> 2, q1 = q0 + 1 < qh ? q0 + 1 : q0;
    float t = (float)(y & 3) * 0.25f, t0 = 1.0f - t;
    float ws[3] = {(float)WMUL[6], (float)WMUL[7], (float)WMUL[8]};
    for (size_t i = 0; 4 * i < w; i += 4) {
        f32x4 z = FDUP(0);
        float32x4x4_t res = {{z, z, z, z}};
        size_t o0 = q0 * qst + i, o1 = q1 * qst + i;
        for (int c = 0; c < 3; c++) {
            const float *a = p0->lf.c[c].p, *b = p1->lf.c[c].p;
            f32x4 da = FFMAN(FMULN(FSUB(FLD(a + o0), FLD(b + o0)), t0),
                             FSUB(FLD(a + o1), FLD(b + o1)), t);
            f32x4 db = FFMAN(FMULN(FSUB(FLD(a + o0 + 1), FLD(b + o0 + 1)), t0),
                             FSUB(FLD(a + o1 + 1), FLD(b + o1 + 1)), t);
            f32x4 s2 = FMULN(FADD(da, db), 0.5f);
            f32x4 qv[4] = {da, FMULN(FADD(da, s2), 0.5f), s2,
                           FMULN(FADD(s2, db), 0.5f)};
            for (int p = 0; p < 4; p++)
                res.val[p] = FFMAN(res.val[p], FMUL(qv[p], qv[p]), ws[c]);
        }
        vst4q_f32(dcv + 4 * i, res);
    }
}
AINLINE void merge3_f16(f16x8 *a0, f16x8 *a1, f16x8 *a2,
                        f16x8 b0, f16x8 b1, f16x8 b2) {
    f16x8 m0 = HMIN(*a0, b0), t1 = HMAX(*a0, b0);
    f16x8 u = HMIN(*a1, b1), v = HMAX(*a1, b1);
    *a0 = m0; *a1 = HMIN(t1, u);
    *a2 = HMIN(HMIN(HMAX(t1, u), v), HMIN(*a2, b2));
}
NOINLINE static void erode_combine_row_f16(
    const f16 *R rm, const f16 *R rc, const f16 *R rp, f16 *R c0, f16 *R c1,
    f16 *R c2, const float *R dcv, const f16 *R acr, float *R dmr, size_t w) {
    for (size_t sx = 0; sx < w; sx += 8) {
        f16x8 a = HLD(rm + sx), b = HLD(rc + sx), c = HLD(rp + sx);
        f16x8 t0 = HMIN(a, b), t1 = HMAX(a, b), t2 = HMAX(t0, c);
        HST(c0 + sx, HMIN(t0, c)); HST(c1 + sx, HMIN(t1, t2));
        HST(c2 + sx, HMAX(t1, t2));
    }
    f16x8 vgs = HDUP(GLOBAL_SCALE), vgs16 = HDUP(16.0f * (GLOBAL_SCALE));
    f16x8 vcb = HDUP(0.829591754942f), vdb = HDUP(0.20025578522f);
    for (size_t x = 3; x + 8 <= w - 3; x += 8) {
        f16x8 rc2 = HADD(HLD(rc + x), HLD(rc + x));
        f16x8 m0 = HLD(c0 + x), m1 = HMIN(HLD(c1 + x), rc2);
        f16x8 m2 = HMIN(HLD(c2 + x), rc2);
        merge3_f16(&m0, &m1, &m2, HLD(c0 + x - 3), HLD(c1 + x - 3),
                   HLD(c2 + x - 3));
        merge3_f16(&m0, &m1, &m2, HLD(c0 + x + 3), HLD(c1 + x + 3),
                   HLD(c2 + x + 3));
        f16x8 mh = HFMAN(HFMAN(HMULN(m0, 0.45f), m1, 0.3f), m2, 0.25f);
        f16x8 vah = HMUL(vgs16, HFMAN(HDUP(1), rcp_f16(
            HFMAN(vcb, mh, 0.451936922203f)), 2.5485944793f));
        f16x8 vdh = HMUL(vgs, HFMAN(HDUP(1), rcp_f16(
            HFMAN(vdb, mh, 3.87449418804f)), 0.505054525019f));
        f16x8 va2 = HMUL(vah, vah), vd2 = HMUL(vdh, vdh), ac = HLD(acr + x);
#define CVL(v) vcvt_f32_f16(vget_low_f16(v))
#define CVH(v) vcvt_high_f32_f16(v)
        FST(dmr + x, vsqrtq_f32(FFMA(FMUL(FLD(dcv + x), CVL(vd2)),
                                     CVL(ac), CVL(va2))));
        FST(dmr + x + 4, vsqrtq_f32(FFMA(FMUL(FLD(dcv + x + 4), CVH(vd2)),
                                         CVH(ac), CVH(va2))));
#undef CVL
#undef CVH
    }
}

static bool diffmap_psycho_h(const PsychoH *p0, const PsychoH *p1, ImageF *dm,
                             ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = p0->x, h = p0->y, bh = 128, mstr = align8(w + 16);
    size_t st = align8(w + 8), hst = align8(w / 2 + 9), m0_done = 0;
    f16 *mbuf = scratch_alloc(
        s, (10 * mstr + (2 * bh + 17) * st + 19 * hst) * sizeof(f16));
    float *dcv = scratch_alloc(s, align8(w + 16) * sizeof(float));
    if (!mbuf || !dcv) { scratch_reset(s, mark); return false; }
    f16 *zrow = mbuf + 9 * mstr, *m0tile = zrow + mstr;
    f16 *mhtile = m0tile + (bh + 8) * st, *pr0 = mhtile + bh * st;
    f16 *pr1 = pr0 + 4 * st, *m1cur = pr1 + 4 * st, *hkr0 = m1cur + st;
    f16 *hkr1 = hkr0 + 7 * hst, *mdrow = hkr1 + 11 * hst;
    memset(zrow, 0, mstr * sizeof(f16));
    static const float kf13[4] = {0.330810546875f, 0.2271728515625f,
                                  0.10015869140625f, 0.00726318359375f};
    Dec2Blur7 ms0 = {p0, NULL, pr0, hkr0, hkr1 + 7 * hst, hkr1 + 8 * hst, mdrow,
                     kf13, w, h, st, hst, 0, 0, 0};
    Dec2Blur7 ms1 = {p1, NULL, pr1, hkr1, hkr1 + 9 * hst, hkr1 + 10 * hst,
                     mdrow, kf13, w, h, st, hst, 0, 0, 0};
    const f16 *pa[6] = {p0->uhf[1], p0->uhf[0], p0->hf[1],
                            p0->hf[0], p0->mf[1], p0->mf[0]};
    const f16 *pb[6] = {p1->uhf[1], p1->uhf[0], p1->hf[1],
                            p1->hf[0], p1->mf[1], p1->mf[0]};
    for (size_t yb = 0; yb < h; yb += bh) {
        size_t yend = minz(yb + bh, h);
        for (int b = 0; b < 6; b++) {
            double m = (b < 2 ? 0.39905817637 : 0.611612573796) / 136.0;
            float bk[3] = {(float)(m * sqrt(0.5 * MALTA_W[b])),
                           (float)(m * sqrt(0.33 * MALTA_W[b])),
                           (float)(0.5 / MALTA_N[b])};
            size_t dd = yb > 4 ? yb - 4 : 0;
            for (size_t y = yb; y < yend; y++) {
                for (size_t dn = minz(y + 5, h); dd < dn; dd++)
                    malta_diff_row_hh(pa[b] + dd * w, pb[b] + dd * w,
                                      mbuf + (dd % 9) * mstr, w, mstr, bk,
                                      MALTA_N[b] > 1e5);
                const f16 *rp[9];
                for (int dy = -4; dy <= 4; dy++) {
                    ptrdiff_t ry = (ptrdiff_t)y + dy;
                    rp[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ?
                                 zrow + 4 : mbuf + ((size_t)ry % 9) * mstr + 4;
                }
                malta_row_f16(rp, mhtile + (y - yb) * st, w, b < 2, b == 0);
            }
        }
        size_t m0_y0 = yb > 3 ? yb - 3 : 0, m0_y1 = minz(yend + 3, h);
        if (yb > 0)
            memmove(m0tile,
                    m0tile + (m0_y0 - (yb - bh > 3 ? yb - bh - 3 : 0)) * st,
                    (m0_done - m0_y0) * st * sizeof(f16));
        for (; m0_done < m0_y1; m0_done++)
            dec2_up_row(&ms0, m0_done, m0tile + (m0_done - m0_y0) * st,
                        NULL, NULL, 2);
        for (size_t y = yb; y < yend; y++) {
            f16 *acr = mhtile + (y - yb) * st;
            f16 *m0r = m0tile + (y - m0_y0) * st;
            dec2_up_row(&ms1, y, m1cur, NULL, NULL, 2);
            l2diff_row_h(p0, p1, y, m0r, m1cur, acr);
            dcv_row_q4(p0, p1, y, dcv);
            float *dmr = dm->p + y * w;
            size_t x0 = 0, x1 = 0;
            if (y >= 3 && y + 3 < h && w > 6) {
                erode_combine_row_f16(m0r - 3 * st, m0r, m0r + 3 * st, mbuf,
                                      mbuf + st, mbuf + 2 * st, dcv, acr, dmr,
                                      w);
                x0 = 3; x1 = 3 + ((w - 6) & ~(size_t)7);
            }
            for (size_t x = 0; x < w; x++) {
                if (x == x0) { x = x1; if (x >= w) break; }
                float m;
                FUZZY_ERODE(m0tile, st, m0_y0, w, h, x, y, m);
                dmr[x] = mask_combine_dcv(m, (float)acr[x] * 256.0f, dcv[x]);
            }
        }
    }
    scratch_reset(s, mark);
    return true;
}
#elif FM_X86
#if FM_AVX2
#define FM_RSQRT0(a) _mm256_rsqrt_ps(a)
#else
#define FM_RSQRT0(a) _mm_rsqrt_ps(a)
#endif
#if FM_AVX2 && defined(__F16C__)
typedef uint16_t ba_t;
#define BA_LD(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
#define BA_ST(p, v) _mm_storeu_si128((__m128i *)(p), \
    _mm256_cvtps_ph((v), _MM_FROUND_TO_NEAREST_INT))
#define BA_CVTF(x) _cvtsh_ss(x)
#define BA_CVTT(x) _cvtss_sh((x), _MM_FROUND_TO_NEAREST_INT)
#else
typedef float ba_t;
#define BA_LD(p) FM_LD(p)
#define BA_ST(p, v) FM_ST((p), (v))
#define BA_CVTF(x) (x)
#define BA_CVTT(x) (x)
#endif

AINLINE fm_vf vshift1_x(fm_vf p, fm_vf c) {
#if FM_AVX2
    __m256i t = _mm256_permute2x128_si256(FM_CAST_FI(p), FM_CAST_FI(c), 0x21);
    return FM_CAST_IF(_mm256_alignr_epi8(FM_CAST_FI(c), t, 12));
#else
    return _mm_shuffle_ps(_mm_shuffle_ps(p, c, 0x4f), c, 0x98);
#endif
}
AINLINE void deint2_x(fm_vf a, fm_vf b, fm_vf *ev, fm_vf *od) {
#if FM_AVX2
    __m256 e = _mm256_shuffle_ps(a, b, 0x88), o = _mm256_shuffle_ps(a, b, 0xdd);
    *ev = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e), 0xd8));
    *od = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(o), 0xd8));
#else
    *ev = _mm_shuffle_ps(a, b, 0x88); *od = _mm_shuffle_ps(a, b, 0xdd);
#endif
}
AINLINE void zip2_x(fm_vf a, fm_vf b, fm_vf *o0, fm_vf *o1) {
#if FM_AVX2
    fm_vf lo = _mm256_unpacklo_ps(a, b), hi = _mm256_unpackhi_ps(a, b);
    *o0 = _mm256_permute2f128_ps(lo, hi, 0x20);
    *o1 = _mm256_permute2f128_ps(lo, hi, 0x31);
#else
    *o0 = _mm_unpacklo_ps(a, b); *o1 = _mm_unpackhi_ps(a, b);
#endif
}
AINLINE void interleave4_x(fm_vf d0, fm_vf d1, fm_vf d2, fm_vf d3, fm_vf o[4]) {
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

#define B3T(C, k) (dw.w[0] * C(rm[k]) + dw.w[1] * C(r0[k]) + \
                   dw.w[2] * C(rp[k]))
#define DEF_DOWN2_X(NAME, T, LD, C) \
NOINLINE static void NAME(const T *src, size_t mask, size_t st, float *R dst, \
                          size_t w, size_t hw, Down2W dw, float m0, float m1) \
{ \
    const T *rm = src + (dw.y[0] & mask) * st; \
    const T *r0 = src + (dw.y[1] & mask) * st; \
    const T *rp = src + (dw.y[2] & mask) * st; \
    float v0 = B3T(C, 0) * m0, v1 = B3T(C, 1); \
    dst[0] = (0.5f * v0 + 0.25f * v1) / (0.5f * m0 + 0.25f); \
    size_t hend = hw - (m1 != 1.0f ? 2 : 1), i = 1; \
    if (dw.w[1] == 0.5f) { \
        fm_vf pod = FM_SET(v1), v5 = FM_SET(0.5f), v25 = FM_SET(0.25f); \
        for (; i + FM_VW <= hend; i += FM_VW) { \
            size_t x = 2 * i; \
            fm_vf a = FM_FMA(FM_MUL(LD(r0 + x), v5), \
                             FM_ADD(LD(rm + x), LD(rp + x)), v25); \
            fm_vf b = FM_FMA(FM_MUL(LD(r0 + x + FM_VW), v5), \
                             FM_ADD(LD(rm + x + FM_VW), \
                                    LD(rp + x + FM_VW)), v25); \
            fm_vf ev, od; \
            deint2_x(a, b, &ev, &od); \
            FM_ST(dst + i, FM_FMA(FM_MUL(ev, v5), \
                                  FM_ADD(vshift1_x(pod, od), od), v25)); \
            pod = od; \
        } \
    } \
    for (; i < hend; i++) \
        dst[i] = 0.5f * B3T(C, 2 * i) + \
                 0.25f * (B3T(C, 2 * i - 1) + B3T(C, 2 * i + 1)); \
    if (m1 != 1.0f) { \
        size_t x2 = 2 * (hw - 2); \
        float wp = x2 + 1 == w - 1 ? 0.25f * m1 : 0.25f; \
        dst[hw - 2] = (0.25f * B3T(C, x2 - 1) + 0.5f * B3T(C, x2) + \
                       wp * B3T(C, x2 + 1)) / (0.75f + wp); \
    } \
    dst[hw - 1] = w & 1 ? (0.25f * B3T(C, w - 2) + \
                           0.5f * m1 * B3T(C, w - 1)) / \
                          (0.25f + 0.5f * m1) : B3T(C, w - 1); \
}
#define ID_F(x) (x)
DEF_DOWN2_X(down2_x, float, FM_LD, ID_F)
#if FM_AVX2 && defined(__F16C__)
DEF_DOWN2_X(down2_ba_x, ba_t, BA_LD, BA_CVTF)
#else
#define down2_ba_x down2_x
#endif
#undef ID_F
#undef B3T
#undef DEF_DOWN2_X

#define P9X(a, b) FM_ADD(FM_LD(a), FM_LD(b))
AINLINE fm_vf b9_vx(fm_vf c, fm_vf p1, fm_vf p2, fm_vf p3, fm_vf p4,
                    const fm_vf k[5]) {
    fm_vf s = FM_FMA(FM_MUL(c, k[0]), p1, k[1]);
    return FM_FMA(FM_FMA(FM_FMA(s, p2, k[2]), p3, k[3]), p4, k[4]);
}
NOINLINE static void blur9_h_x(const float *R r, float *R dst, size_t qw,
                               float mp, float me) {
    if (qw <= 11) { blur9_b_f32(r, dst, qw, mp, me, 0, qw); return; }
    blur9_b_f32(r, dst, qw, mp, me, 0, 5);
    fm_vf k[5];
    for (int d = 0; d < 5; d++) k[d] = FM_SET(K33_Q[d]);
    size_t x = 5;
    for (; x + FM_VW <= qw - 6; x += FM_VW) {
        const float *p = r + x;
        FM_ST(dst + x, b9_vx(FM_LD(p), P9X(p - 1, p + 1), P9X(p - 2, p + 2),
                             P9X(p - 3, p + 3), P9X(p - 4, p + 4), k));
    }
    blur9_b_f32(r, dst, qw, mp, me, x, qw);
}
NOINLINE static void blur9_v_x(const float *R ring, size_t st, size_t qw,
                               size_t qh, size_t y, float mp, float me,
                               float *R dst) {
    if (y >= 5 && y + 6 < qh) {
        const float *r[9];
        RING_PTRS(r, ring, st, y, 4, & 15);
        fm_vf k[5];
        for (int d = 0; d < 5; d++) k[d] = FM_SET(K33_Q[d]);
        for (size_t x = 0; x < qw; x += FM_VW)
            FM_ST(dst + x, b9_vx(FM_LD(r[0] + x), P9X(r[1] + x, r[2] + x),
                                 P9X(r[3] + x, r[4] + x),
                                 P9X(r[5] + x, r[6] + x),
                                 P9X(r[7] + x, r[8] + x), k));
    } else
        VBLUR_EDGE(float, 4, (size_t)j & 15,
                   kb_w(j, (int)y, (int)qh, 0.625f, mp, me, K33_Q), qw, qh);
    dst[qw] = dst[qw - 1];
}
#undef P9X

AINLINE fm_vf b7_vx(fm_vf c, fm_vf p1, fm_vf p2, fm_vf p3, const fm_vf k[4]) {
    return FM_FMA(FM_FMA(FM_FMA(FM_MUL(c, k[0]), p1, k[1]), p2, k[2]), p3,
                  k[3]);
}
AINLINE fm_vf vblur7_x(const float *const *rp, size_t x, const fm_vf k[4]) {
    return b7_vx(FM_LD(rp[0] + x), FM_ADD(FM_LD(rp[1] + x), FM_LD(rp[2] + x)),
                 FM_ADD(FM_LD(rp[3] + x), FM_LD(rp[4] + x)),
                 FM_ADD(FM_LD(rp[5] + x), FM_LD(rp[6] + x)), k);
}
AINLINE fm_vf hblur7_x(const float *p, const fm_vf k[4]) {
    return b7_vx(FM_LD(p), FM_ADD(FM_LD(p - 1), FM_LD(p + 1)),
                 FM_ADD(FM_LD(p - 2), FM_LD(p + 2)),
                 FM_ADD(FM_LD(p - 3), FM_LD(p + 3)), k);
}
NOINLINE static void blur7_b_x(const float *R r, float *R dst, size_t n,
                               float m0, float me, const float *R kf,
                               size_t x0, size_t x1) {
    HBLUR_EDGE(float, 3, kb_w(j, (int)x, (int)n, m0, 1.0f, me, kf));
}
NOINLINE static void blur7_h_x(const float *R r, float *R dst, size_t w,
                               float m0, float me, const float *R kf) {
    bool u1 = m0 == 1.0f && me == 1.0f;
    size_t b = u1 ? 3 : 4;
    if (w <= 2 * b) { blur7_b_x(r, dst, w, m0, me, kf, 0, w); return; }
    if (u1) {
        float k0 = kf[0], k1 = kf[1], k2 = kf[2], k3 = kf[3];
        float i0 = 1.0f / (k0 + k1 + k2 + k3);
        float i1 = 1.0f / (k0 + 2 * k1 + k2 + k3);
        float i2 = 1.0f / (k0 + 2 * k1 + 2 * k2 + k3);
        dst[0] = (r[0] * k0 + r[1] * k1 + r[2] * k2 + r[3] * k3) * i0;
        dst[1] = ((r[0] + r[2]) * k1 + r[1] * k0 + r[3] * k2 + r[4] * k3) * i1;
        dst[2] = ((r[0] + r[4]) * k2 + (r[1] + r[3]) * k1 + r[2] * k0 +
                  r[5] * k3) * i2;
    } else blur7_b_x(r, dst, w, m0, me, kf, 0, b);
    fm_vf k[4];
    for (int d = 0; d < 4; d++) k[d] = FM_SET(kf[d]);
    size_t x = b, end = w - b;
    for (; x + 2 * FM_VW <= end; x += 2 * FM_VW) {
        FM_ST(dst + x, hblur7_x(r + x, k));
        FM_ST(dst + x + FM_VW, hblur7_x(r + x + FM_VW, k));
    }
    for (; x + FM_VW <= end; x += FM_VW) FM_ST(dst + x, hblur7_x(r + x, k));
    if (u1) {
        for (; x < end; x++)
            dst[x] = r[x] * kf[0] + (r[x - 1] + r[x + 1]) * kf[1] +
                     (r[x - 2] + r[x + 2]) * kf[2] +
                     (r[x - 3] + r[x + 3]) * kf[3];
        float k0 = kf[0], k1 = kf[1], k2 = kf[2], k3 = kf[3];
        float i0 = 1.0f / (k0 + k1 + k2 + k3);
        float i1 = 1.0f / (k0 + 2 * k1 + k2 + k3);
        float i2 = 1.0f / (k0 + 2 * k1 + 2 * k2 + k3);
        dst[w - 3] = ((r[w - 5] + r[w - 1]) * k2 + (r[w - 4] + r[w - 2]) * k1 +
                      r[w - 3] * k0 + r[w - 6] * k3) * i2;
        dst[w - 2] = ((r[w - 3] + r[w - 1]) * k1 + r[w - 2] * k0 +
                      r[w - 4] * k2 + r[w - 5] * k3) * i1;
        dst[w - 1] = (r[w - 1] * k0 + r[w - 2] * k1 + r[w - 3] * k2 +
                      r[w - 4] * k3) * i0;
    } else blur7_b_x(r, dst, w, m0, me, kf, x, w);
}
NOINLINE static void blur7_v_x(const float *R ring, size_t st, size_t w,
                               size_t h, size_t y, float m0, float me,
                               const float *R kf, float *R dst) {
    size_t b = m0 == 1.0f && me == 1.0f ? 3 : 4;
    if (y >= b && y + b < h) {
        const float *rp[7];
        RING_PTRS(rp, ring, st, y, 3, % 7);
        fm_vf k[4];
        for (int d = 0; d < 4; d++) k[d] = FM_SET(kf[d]);
        for (size_t x = 0; x < w; x += FM_VW)
            FM_ST(dst + x, vblur7_x(rp, x, k));
    } else
        VBLUR_EDGE(float, 3, (size_t)j % 7,
                   kb_w(j, (int)y, (int)h, m0, 1.0f, me, kf), w, h);
    dst[w] = dst[w - 1];
}

typedef struct {
    Image3F lf;
    ba_t *mf[3], *hf[2], *uhf[2];
    size_t x, y, lfs;
} PsychoX;

AINLINE fm_vf remove_range_x(fm_vf w, fm_vf x) {
    return FM_OR(FM_MAX(FM_SUB(FM_ABS(x), w), FM_ZERO()), FM_SGN(x));
}
AINLINE fm_vf amplify_range_x(fm_vf w, fm_vf x) {
    return FM_ADD(x, FM_OR(FM_MIN(FM_ABS(x), w), FM_SGN(x)));
}
AINLINE fm_vf fmaxclamp_x(fm_vf v, fm_vf m) {
    fm_vf c = FM_OR(FM_MIN(FM_ABS(v), m), FM_SGN(v));
    return FM_FMA(c, FM_SUB(v, c), FM_SET(0.724216145665f));
}

NOINLINE static void up4_sub_row_x(const float *R qp, const float *R qc,
                                   float w0, float w1, const float *R xr,
                                   ba_t *R mr, size_t w) {
    fm_vf v5 = FM_SET(0.5f), vw0 = FM_SET(w0), vw1 = FM_SET(w1);
    size_t i = 0;
    if (qp) for (; 4 * (i + FM_VW) <= w; i += FM_VW) {
        fm_vf a = FM_FMA(FM_MUL(FM_LD(qp + i), vw0), FM_LD(qc + i), vw1);
        fm_vf b = FM_FMA(FM_MUL(FM_LD(qp + i + 1), vw0),
                         FM_LD(qc + i + 1), vw1);
        fm_vf s2 = FM_MUL(FM_ADD(a, b), v5), o[4];
        interleave4_x(a, FM_MUL(FM_ADD(a, s2), v5), s2,
                      FM_MUL(FM_ADD(s2, b), v5), o);
        for (size_t p = 0; p < 4; p++)
            BA_ST(mr + 4 * i + p * FM_VW,
                  FM_SUB(FM_LD(xr + 4 * i + p * FM_VW), o[p]));
    } else for (; 4 * (i + FM_VW) <= w; i += FM_VW) {
        fm_vf a = FM_LD(qc + i), b = FM_LD(qc + i + 1);
        fm_vf s2 = FM_MUL(FM_ADD(a, b), v5), o[4];
        interleave4_x(a, FM_MUL(FM_ADD(a, s2), v5), s2,
                      FM_MUL(FM_ADD(s2, b), v5), o);
        for (size_t p = 0; p < 4; p++)
            BA_ST(mr + 4 * i + p * FM_VW,
                  FM_SUB(FM_LD(xr + 4 * i + p * FM_VW), o[p]));
    }
    for (size_t x = 4 * i; x < w; x++) {
        size_t j = x >> 2;
        float u = (float)(x & 3) * 0.25f;
        float va = qp ? w0 * qp[j] + w1 * qc[j] : qc[j];
        float vb = qp ? w0 * qp[j + 1] + w1 * qc[j + 1] : qc[j + 1];
        mr[x] = BA_CVTT(xr[x] - ((1.0f - u) * va + u * vb));
    }
}
AINLINE fm_vf opsin_v5_x(const float *const r[5], const float *cr, size_t x,
                         fm_vf k0, fm_vf k1, fm_vf k2, fm_vf vb) {
    fm_vf v997 = FM_SET(9.9710635769299145f);
    fm_vf vm23 = FM_SET(-23.16046239805755f);
    fm_vf vlk = FM_SET(19.245013259874995f * 0.69314718056f / 8388608.0f);
    fm_vf s = FM_FMA(FM_MUL(FM_LD(r[2] + x), k0),
                     FM_ADD(FM_LD(r[1] + x), FM_LD(r[3] + x)), k1);
    s = FM_MAX(FM_FMA(s, FM_ADD(FM_LD(r[0] + x), FM_LD(r[4] + x)), k2), vb);
    fm_vi u = FM_ISUB(FM_CAST_FI(FM_ADD(s, v997)), FM_ISET(0x3f800000));
    fm_vf gv = FM_FMA(vm23, FM_CVT_IF(u), vlk);
    return FM_MAX(FM_MUL(FM_LD(cr + x),
                         FM_MAX(FM_MUL(gv, fm_rcp(s)), FM_SET(1e-4f))), vb);
}
NOINLINE static void opsin_bv_01_x(const float *R cr0, const float *R cr1,
                                   const float *R h0, const float *R h1,
                                   size_t st, const size_t ys[5], float *R o0,
                                   float *R o1, size_t w) {
    const BlurKernel *g = &BLUR_KERNELS[0];
    fm_vf k0 = FM_SET(g->k[2] * g->scale), k1 = FM_SET(g->k[3] * g->scale);
    fm_vf k2 = FM_SET(g->k[4] * g->scale), vb = FM_SET(OPSIN_B0);
    const float *a[5] = {h0 + ys[0] * st, h0 + ys[1] * st, h0 + ys[2] * st,
                         h0 + ys[3] * st, h0 + ys[4] * st};
    const float *b[5] = {h1 + ys[0] * st, h1 + ys[1] * st, h1 + ys[2] * st,
                         h1 + ys[3] * st, h1 + ys[4] * st};
    for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf c0 = opsin_v5_x(a, cr0, x, k0, k1, k2, vb);
        fm_vf c1 = opsin_v5_x(b, cr1, x, k0, k1, k2, vb);
        FM_ST(o0 + x, FM_SUB(c0, c1)); FM_ST(o1 + x, FM_ADD(c0, c1));
    }
}
NOINLINE static void opsin_bv_2_x(const float *R cr, const float *R h,
                                  size_t st, const size_t ys[5], float *R o0,
                                  size_t w) {
    const BlurKernel *g = &BLUR_KERNELS[0];
    fm_vf k0 = FM_SET(g->k[2] * g->scale), k1 = FM_SET(g->k[3] * g->scale);
    fm_vf k2 = FM_SET(g->k[4] * g->scale), vb = FM_SET(OPSIN_B2);
    const float *r[5] = {h + ys[0] * st, h + ys[1] * st, h + ys[2] * st,
                         h + ys[3] * st, h + ys[4] * st};
    for (size_t x = 0; x < w; x += FM_VW)
        FM_ST(o0 + x, opsin_v5_x(r, cr, x, k0, k1, k2, vb));
}
AINLINE void up2_mf_vec_x(const float *R f0, const float *R f1, ba_t *R mr,
                          ba_t *R hr, float *R hf1, const ba_t *R h0i,
                          float *R hf0, int mode, bool avg) {
    const float sup_s = 0.653020556257f, sup_c = 46.0f * (1.0f - sup_s);
    fm_vf vw = FM_SET(mode == 0 ? 0.29f : 0.1f), vs = FM_SET(sup_s);
    fm_vf v46 = FM_SET(46.0f), vcs = FM_SET(sup_c), v5 = FM_SET(0.5f);
    fm_vf a = FM_LD(f0), an = FM_LD(f0 + 1);
    if (avg) {
        a = FM_MUL(FM_ADD(a, FM_LD(f1)), v5);
        an = FM_MUL(FM_ADD(an, FM_LD(f1 + 1)), v5);
    }
    fm_vf mv[2];
    zip2_x(a, FM_MUL(FM_ADD(a, an), v5), &mv[0], &mv[1]);
    for (size_t k = 0; k < 2; k++) {
        size_t o = k * FM_VW;
        if (mode == 2) { BA_ST(mr + o, mv[k]); continue; }
        fm_vf hv = FM_SUB(BA_LD(mr + o), mv[k]);
        if (mode == 0) {
            BA_ST(hr + o, hv); BA_ST(mr + o, remove_range_x(vw, mv[k]));
        } else {
            FM_ST(hf1 + o, hv); BA_ST(mr + o, amplify_range_x(vw, mv[k]));
            FM_ST(hf0 + o, FM_MUL(BA_LD(h0i + o),
                                  FM_FMA(vs, vcs, FM_RCP0(FM_FMA(v46, hv,
                                                                 hv)))));
        }
    }
}
NOINLINE static void up2_mf_x(const float *R f0, const float *R f1, ba_t *R mr,
                              ba_t *R hr, float *R hf1, const ba_t *R h0i,
                              float *R hf0, size_t w, int mode) {
    size_t step = 2 * FM_VW, we = w & ~(step - 1);
#define U2X(m, av) for (size_t x = 0; x < we; x += step) \
    up2_mf_vec_x(f0 + (x >> 1), av ? f1 + (x >> 1) : NULL, mr + x, \
                 m == 0 ? hr + x : NULL, m == 1 ? hf1 + x : NULL, \
                 m == 1 ? h0i + x : NULL, m == 1 ? hf0 + x : NULL, m, av)
    if (mode == 2) { if (f1) U2X(2, 1); else U2X(2, 0); }
    else if (mode == 0) { if (f1) U2X(0, 1); else U2X(0, 0); }
    else { if (f1) U2X(1, 1); else U2X(1, 0); }
#undef U2X
    const float sup_s = 0.653020556257f, sup_c = 46.0f * (1.0f - sup_s);
    for (size_t x = we; x < w; x++) {
        size_t j = x >> 1;
        float a = f1 ? 0.5f * (f0[j] + f1[j]) : f0[j];
        float b = f1 ? 0.5f * (f0[j + 1] + f1[j + 1]) : f0[j + 1];
        float mv = x & 1 ? 0.5f * (a + b) : a;
        if (mode == 2) { mr[x] = BA_CVTT(mv); continue; }
        float hv = BA_CVTF(mr[x]) - mv;
        if (mode == 0) {
            hr[x] = BA_CVTT(hv); mr[x] = BA_CVTT(remove_range(0.29f, mv));
        } else {
            hf1[x] = hv; mr[x] = BA_CVTT(amplify_range(0.1f, mv));
            hf0[x] = BA_CVTF(h0i[x]) * (sup_c / (hv * hv + 46.0f) + sup_s);
        }
    }
}
#define DEF_UP2_X(NAME, VWR, SWR) \
NOINLINE static void NAME(const float *R f0, const float *R f1, float *R dst, \
                          size_t w) { \
    size_t step = 2 * FM_VW, we = w & ~(step - 1); \
    fm_vf v5 = FM_SET(0.5f); \
    if (f1) for (size_t x = 0; x < we; x += step) { \
        size_t j = x >> 1; \
        fm_vf a = FM_MUL(FM_ADD(FM_LD(f0 + j), FM_LD(f1 + j)), v5); \
        fm_vf an = FM_MUL(FM_ADD(FM_LD(f0 + j + 1), FM_LD(f1 + j + 1)), v5); \
        fm_vf m0, m1; \
        zip2_x(a, FM_MUL(FM_ADD(a, an), v5), &m0, &m1); \
        VWR(dst + x, m0); VWR(dst + x + FM_VW, m1); \
    } else for (size_t x = 0; x < we; x += step) { \
        size_t j = x >> 1; \
        fm_vf a = FM_LD(f0 + j), an = FM_LD(f0 + j + 1), m0, m1; \
        zip2_x(a, FM_MUL(FM_ADD(a, an), v5), &m0, &m1); \
        VWR(dst + x, m0); VWR(dst + x + FM_VW, m1); \
    } \
    for (size_t x = we; x < w; x++) { \
        size_t j = x >> 1; \
        float a = f1 ? 0.5f * (f0[j] + f1[j]) : f0[j]; \
        float b = f1 ? 0.5f * (f0[j + 1] + f1[j + 1]) : f0[j + 1]; \
        dst[x] SWR (x & 1 ? 0.5f * (a + b) : a); \
    } \
}
#define UP2_ST(p, v) FM_ST((p), (v))
#define UP2_AD(p, v) FM_ST((p), FM_ADD(FM_LD(p), (v)))
DEF_UP2_X(up2_mask_x, UP2_ST, =)
DEF_UP2_X(up2_add_x, UP2_AD, +=)
#undef DEF_UP2_X
#undef UP2_ST
#undef UP2_AD

typedef struct {
    const PsychoX *p;
    const ba_t *src;
    float *pr, *kr, *fprev, *fcur, *drow;
    const float *kf;
    size_t w, h, st, hst, pd, hd, hy;
} Dec2Blur7X;

static void dec2_step_x(Dec2Blur7X *ms, size_t y) {
    if (y != 0 && !(y & 1)) return;
    size_t w = ms->w, h = ms->h, st = ms->st, hst = ms->hst;
    const float *kf = ms->kf;
    size_t hw = w / 2 + 1, hh = h / 2 + 1;
    float mx = w & 1 ? 0.75f : 0.25f, my = h & 1 ? 0.75f : 0.25f;
    for (size_t nd = minz(ms->hy + 4, hh); ms->hd < nd; ms->hd++) {
        size_t hd = ms->hd;
        Down2W dw = down2_w(hd, hh, h, 1, 1);
        if (ms->p) {
            size_t pn = hd + 1 == hh ? h : minz(2 * hd + 2, h);
            const float mul = 6.19424080439f;
            fm_vf v25 = FM_SET(2.5f), v04 = FM_SET(0.4f), vm = FM_SET(mul);
            fm_vf vb = FM_SET(mul * 12.61050594197f);
            fm_vf vs = FM_SET(8.83812822207f);
            for (; ms->pd < pn; ms->pd++) {
                size_t off = ms->pd * w;
                const ba_t *R u0 = ms->p->uhf[0] + off;
                const ba_t *R h0p = ms->p->hf[0] + off;
                const ba_t *R u1 = ms->p->uhf[1] + off;
                const ba_t *R h1p = ms->p->hf[1] + off;
                float *R d = ms->pr + (ms->pd & 3) * st;
                fm_vf veps = FM_SET(1e-20f);
                for (size_t x = 0; x < w; x += FM_VW) {
                    fm_vf xv = FM_MUL(FM_ADD(BA_LD(u0 + x), BA_LD(h0p + x)),
                                      v25);
                    fm_vf yv = FM_MUL(FM_ADD(BA_LD(u1 + x), BA_LD(h1p + x)),
                                      v04);
                    fm_vf s2 = FM_FMA(FM_MUL(xv, xv), yv, yv);
                    fm_vf mc = FM_MUL(FM_MUL(s2, FM_RSQRT0(FM_ADD(s2, veps))),
                                      vm);
                    fm_vf bm = FM_ADD(vb, mc);
                    FM_ST(d + x, FM_MUL(mc, FM_RCP0(FM_ADD(
                        FM_MUL(bm, FM_RSQRT0(bm)), vs))));
                }
            }
            down2_x(ms->pr, 3, st, ms->drow, w, hw, dw, 1, 1);
        } else down2_ba_x(ms->src, ~(size_t)0, w, ms->drow, w, hw, dw, 1, 1);
        blur7_h_x(ms->drow, ms->kr + (hd % 7) * hst, hw, 0.75f, mx, kf);
    }
    float *t = ms->fprev; ms->fprev = ms->fcur; ms->fcur = t;
    blur7_v_x(ms->kr, hst, hw, hh, ms->hy++, 0.75f, my, kf, ms->fcur);
}

NOINLINE static void hf_uhf_v7_x(const float *const *R rp, const float *R hs,
                                 ba_t *R hr, ba_t *R ur, size_t w,
                                 const float *R kf, int c) {
    fm_vf k[4];
    for (int d = 0; d < 4; d++) k[d] = FM_SET(kf[d]);
    size_t x = 0;
    if (c == 0) {
        fm_vf v15 = FM_SET(1.5f), v04 = FM_SET(0.04f);
        for (; x + FM_VW <= w; x += FM_VW) {
            fm_vf hv = vblur7_x(rp, x, k), uv = FM_SUB(FM_LD(hs + x), hv);
            BA_ST(hr + x, remove_range_x(v15, hv));
            BA_ST(ur + x, remove_range_x(v04, uv));
        }
    } else {
        fm_vf mh = FM_SET(28.4691806922f), mu = FM_SET(5.19175294647f);
        fm_vf sh = FM_SET(2.155f), su = FM_SET(2.69313763794f);
        fm_vf wa = FM_SET(0.132f);
        for (; x + FM_VW <= w; x += FM_VW) {
            fm_vf hv = vblur7_x(rp, x, k), uv = FM_SUB(FM_LD(hs + x), hv);
            BA_ST(hr + x, amplify_range_x(wa, FM_MUL(fmaxclamp_x(hv, mh), sh)));
            BA_ST(ur + x, FM_MUL(fmaxclamp_x(uv, mu), su));
        }
    }
    for (; x < w; x++) {
        float hv = rp[0][x] * kf[0] + (rp[1][x] + rp[2][x]) * kf[1] +
                   (rp[3][x] + rp[4][x]) * kf[2] +
                   (rp[5][x] + rp[6][x]) * kf[3];
        float uv = hs[x] - hv;
        if (c == 0) {
            hr[x] = BA_CVTT(remove_range(1.5f, hv));
            ur[x] = BA_CVTT(remove_range(0.04f, uv));
        } else {
            hr[x] = BA_CVTT(amplify_range(0.132f,
                                          fmaxclamp(hv, 28.4691806922f) *
                                          2.155f));
            ur[x] = BA_CVTT(fmaxclamp(uv, 5.19175294647f) * 2.69313763794f);
        }
    }
}

static bool separate_mf_hf_uhf_x(ba_t *mf[3], ba_t *hf[2], ba_t *uhf[2],
                                 size_t w, size_t h, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    static const float kf[4] = {0.268798828125f, 0.211181640625f,
                                0.11688232421875f, 0.03753662109375f};
    const BlurKernel *g = &BLUR_KERNELS[1];
    size_t hst = align8(w / 2 + 9), st = align8(w + 8);
    float *hring = scratch_alloc(s, (10 * hst + 23 * st) * sizeof(float));
    if (!hring) return false;
    float *ring0 = hring + 10 * hst, *ring1 = ring0 + 7 * st;
    float *hf0r = ring1 + 7 * st, *hf1r = hf0r + 4 * st, *vrow = hf1r + 4 * st;
    float kf7[4], kf1[4] = {1.0f, 0, 0, 0};
    for (int d = 0; d < 4; d++) kf7[d] = g->k[3 + d] * g->scale;
    static const int ord[2] = {2, 0};
    for (int ci = 0; ci < 2; ci++) {
        int c = ord[ci];
        Dec2Blur7X ms = {NULL, mf[c], NULL, hring, hring + 8 * hst,
                         hring + 9 * hst, hring + 7 * hst, kf, w, h, 0, hst,
                         0, 0, 0};
        for (size_t y = 0; y < h; y++) {
            dec2_step_x(&ms, y);
            up2_mf_x(y & 1 ? ms.fprev : ms.fcur, y & 1 ? ms.fcur : NULL,
                     mf[c] + y * w, c == 0 ? hf[0] + y * w : NULL, NULL, NULL,
                     NULL, w, c);
        }
    }
    Dec2Blur7X ms1 = {NULL, mf[1], NULL, hring, hring + 8 * hst,
                      hring + 9 * hst, hring + 7 * hst, kf, w, h, 0, hst,
                      0, 0, 0};
    size_t hd = 0;
    for (size_t y = 0; y < h; y++) {
        for (size_t need = minz(y + 4, h); hd < need; hd++) {
            dec2_step_x(&ms1, hd);
            float *h1 = hf1r + (hd & 3) * st, *h0 = hf0r + (hd & 3) * st;
            up2_mf_x(hd & 1 ? ms1.fprev : ms1.fcur, hd & 1 ? ms1.fcur : NULL,
                     mf[1] + hd * w, NULL, h1, hf[0] + hd * w, h0, w, 1);
            blur7_h_x(h1, ring1 + (hd % 7) * st, w, 1, 1, kf7);
            blur7_h_x(h0, ring0 + (hd % 7) * st, w, 1, 1, kf7);
        }
        bool mid = y >= 3 && y + 3 < h;
        for (int c = 1; c >= 0; c--) {
            float *rg = c ? ring1 : ring0;
            float *hs = (c ? hf1r : hf0r) + (y & 3) * st;
            const float *rp[7] = {vrow, vrow, vrow, vrow, vrow, vrow, vrow};
            if (mid) RING_PTRS(rp, rg, st, y, 3, % 7);
            else blur7_v_x(rg, st, w, h, y, 1, 1, kf7, vrow);
            hf_uhf_v7_x(rp, hs, hf[c] + y * w, uhf[c] + y * w, w,
                        mid ? kf7 : kf1, c);
        }
    }
    scratch_reset(s, mark);
    return true;
}

static void sub2_row_x(const float *R r0, const float *R r1, float *R o,
                       size_t w) {
    size_t w2 = w / 2, ox = 0;
    if (r1) {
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
            fm_vf ev, od;
            deint2_x(a, b, &ev, &od);
            FM_ST(o + ox, FM_MUL(FM_ADD(ev, od), v25));
#endif
        }
        for (; ox < w2; ox++)
            o[ox] = 0.25f * (r0[2 * ox] + r0[2 * ox + 1] +
                             r1[2 * ox] + r1[2 * ox + 1]);
        if (w & 1) o[w2] = 0.5f * (r0[w - 1] + r1[w - 1]);
    } else {
        for (; ox < w2; ox++) o[ox] = 0.5f * (r0[2 * ox] + r0[2 * ox + 1]);
        if (w & 1) o[w2] = r0[w - 1];
    }
}

static bool opsin_lf_mf_x(const Image3F *rgb, const FmetricsImg *img,
                          Image3F *sub, float intensity, Image3F *lf,
                          ba_t *mf[3], ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = img ? img->width : rgb->c[0].x;
    size_t h = img ? img->height : rgb->c[0].y, st = align8(w + 8);
    size_t hw = w / 2 + 1, hh = h / 2 + 1, hst = align8(hw + 4);
    size_t qw = hw / 2 + 1, qh = hh / 2 + 1, qst = align8(qw + 4);
    size_t xs = (w + 1) / 2;
    float m1x = w & 1 ? 0.75f : 0.25f, m1y = h & 1 ? 0.75f : 0.25f;
    static const float qmp[4] = {1.0f, 1.0f, 0.8125f, 0.9375f};
    static const float qme[4] = {0.375f, 0.625f, 0.0625f, 0.1875f};
    fm_vf vm[8];
    for (int i = 0; i < 8; i++) vm[i] = FM_SET(OPSIN_M[i] * intensity);
    float *buf = scratch_alloc(s, (126 * st + 12 * hst + 53 * qst) *
                               sizeof(float));
    if (!buf) return false;
    float *xring = buf, *hring = xring + 96 * st, *cring = hring + 15 * st;
    float *rgbr = cring + 9 * st, *d2ring = rgbr + 6 * st;
    float *qring = d2ring + 12 * hst;
    float *qprev[3] = {qring + 48 * qst, qring + 49 * qst, qring + 50 * qst};
    float *qcur = qring + 51 * qst, *qtmp = qring + 52 * qst;
    const BlurKernel *go = &BLUR_KERNELS[0];
    fm_vf k0 = FM_SET(go->k[2] * go->scale), k1 = FM_SET(go->k[3] * go->scale);
    fm_vf k2 = FM_SET(go->k[4] * go->scale);
    float by_k = 0.362267051518f / 14.458268100570f;
    size_t op_h = 0, op_y = 0, q_h = 0, hd_c[3] = {0};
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
                    if (sub && (op_h & 1)) {
                        for (int c = 0; c < 3; c++)
                            sub2_row_x(rgbr + (size_t)c * st,
                                       rb + (size_t)c * st,
                                       sub->c[c].p + (op_h >> 1) * xs, w);
                    } else if (sub && op_h + 1 == h) {
                        for (int c = 0; c < 3; c++)
                            sub2_row_x(rb + (size_t)c * st, NULL,
                                       sub->c[c].p + (op_h >> 1) * xs, w);
                    }
                } else {
                    r0 = rgb->c[0].p + ro; r1 = rgb->c[1].p + ro;
                    r2 = rgb->c[2].p + ro;
                }
                fm_vf vb0 = FM_SET(OPSIN_B0), vb2 = FM_SET(OPSIN_B2);
                for (size_t x = 0; x < w; x += FM_VW) {
                    fm_vf r = FM_LD(r0 + x), g = FM_LD(r1 + x);
                    fm_vf b = FM_LD(r2 + x);
                    FM_ST(c0 + 2 + x,
                          FM_FMA(FM_FMA(FM_FMA(vb0, r, vm[0]), g, vm[1]),
                                 b, vm[2]));
                    FM_ST(c0 + st + 2 + x,
                          FM_FMA(FM_FMA(FM_FMA(vb0, r, vm[3]), g, vm[4]),
                                 b, vm[5]));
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
            size_t ys[5], xs = op_y & 31;
            for (int d = -2; d <= 2; d++)
                ys[d + 2] = mirror_idx((int)op_y + d, h) % 5;
            const float *cr = cring + (op_y % 3) * 3 * st + 2;
            opsin_bv_01_x(cr, cr + st, hring, hring + 5 * st, st, ys,
                          xring + xs * st, xring + (32 + xs) * st, w);
            opsin_bv_2_x(cr + 2 * st, hring + 10 * st, st, ys,
                         xring + (64 + xs) * st, w);
        }
        for (int c = 0; c < 3; c++) {
            const float *xr = xring + (size_t)c * 32 * st;
            float *dr = d2ring + (size_t)c * 4 * hst;
            float *qr = qring + (size_t)c * 16 * qst;
            for (size_t qd = q_h; qd < q_need; qd++) {
                size_t hn = qd + 1 == qh ? hh : minz(2 * qd + 2, hh);
                for (; hd_c[c] < hn; hd_c[c]++)
                    down2_x(xr, 31, st, dr + (hd_c[c] & 3) * hst, w, hw,
                            down2_w(hd_c[c], hh, h, 1, 1), 1, 1);
                down2_x(dr, 3, hst, qtmp, hw, qw,
                        down2_w(qd, qh, hh, 0.75f, m1y), 0.75f, m1x);
                blur9_h_x(qtmp, qr + (qd & 15) * qst, qw, qmp[w & 3],
                          qme[w & 3]);
            }
            for (size_t qy = qy0; qy < qy1; qy++) {
                blur9_v_x(qr, qst, qw, qh, qy, qmp[h & 3], qme[h & 3], qcur);
                float *qlr = lf->c[c].p + qy * qst;
                const float *l1r = lf->c[1].p + qy * qst;
                for (size_t i = 0; i < qw; i++)
                    qlr[i] = (c < 2 ? qcur[i] : qcur[i] - by_k * l1r[i]) *
                             LSCALE[c];
                qlr[qw] = qlr[qw - 1];
                for (size_t r = qy ? 0 : 3; r < 4; r++) {
                    size_t yr = 4 * qy - 3 + r;
                    float wt = (float)(r + 1) * 0.25f;
                    if (yr < h)
                        up4_sub_row_x(r < 3 ? qprev[c] : NULL, qcur, 1.0f - wt,
                                      wt, xr + (yr & 31) * st, mf[c] + yr * w,
                                      w);
                }
                float *tq = qprev[c]; qprev[c] = qcur; qcur = tq;
            }
        }
        q_h = q_need;
    }
    scratch_reset(s, mark);
    return true;
}

static ba_t *alloc_x(size_t n, ScratchBuffer *s) {
    ba_t *p = scratch_alloc(s, (n + 16) * sizeof(ba_t));
    if (p) memset(p + n, 0, 16 * sizeof(ba_t));
    return p;
}
static bool compute_psycho_x(const Image3F *rgb, const FmetricsImg *img,
                             Image3F *sub, float intensity, PsychoX *pi,
                             ScratchBuffer *s) {
    size_t x = img ? img->width : rgb->c[0].x;
    size_t y = img ? img->height : rgb->c[0].y, n = x * y;
    size_t qw = (x / 2 + 1) / 2 + 1, qh = (y / 2 + 1) / 2 + 1;
    pi->x = x; pi->y = y; pi->lfs = align8(qw + 4);
    if (!img3_alloc(&pi->lf, pi->lfs, qh, s)) return false;
    for (int c = 0; c < 3; c++) if (!(pi->mf[c] = alloc_x(n, s))) return false;
    for (int c = 0; c < 2; c++)
        if (!(pi->hf[c] = alloc_x(n, s)) || !(pi->uhf[c] = alloc_x(n, s)))
            return false;
    return opsin_lf_mf_x(rgb, img, sub, intensity, &pi->lf, pi->mf, s) &&
           separate_mf_hf_uhf_x(pi->mf, pi->hf, pi->uhf, x, y, s);
}

NOINLINE static void malta_diff_row_x(const ba_t *R a, const ba_t *R b,
                                      float *R dst, size_t w, size_t st,
                                      const float bk[3], bool fast) {
    dst[0] = dst[1] = dst[2] = dst[3] = 0;
    float *d = dst + 4;
    fm_vf vk0 = FM_SET(bk[0]), vk1 = FM_SET(bk[1]), vin = FM_SET(bk[2]);
    fm_vf v055 = FM_SET(0.55f), v105 = FM_SET(1.05f), v1 = FM_SET(1.0f);
    if (fast) for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf av = BA_LD(a + x), bv = BA_LD(b + x), f0 = FM_ABS(av);
        fm_vf sg = FM_SGN(av), sb = FM_XOR(bv, sg);
        fm_vf cl = FM_MIN(FM_MAX(sb, FM_MUL(f0, v055)), FM_MUL(f0, v105));
        FM_ST(d + x, FM_FMA(FM_MUL(vk0, FM_SUB(av, bv)), vk1,
                            FM_XOR(FM_SUB(cl, sb), sg)));
    } else for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf av = BA_LD(a + x), bv = BA_LD(b + x), f0 = FM_ABS(av);
        fm_vf sg = FM_SGN(av), sb = FM_XOR(bv, sg);
        fm_vf cl = FM_MIN(FM_MAX(sb, FM_MUL(f0, v055)), FM_MUL(f0, v105));
        fm_vf res = FM_FMA(FM_MUL(vk0, FM_SUB(av, bv)), vk1,
                           FM_XOR(FM_SUB(cl, sb), sg));
        FM_ST(d + x, FM_MUL(res, FM_RCP0(FM_FMA(v1, vin,
                                                FM_ADD(f0, FM_ABS(bv))))));
    }
    memset(dst + w + 4, 0, (st - w - 4) * sizeof(float));
}

#define ML(p, o) FM_LD((p) + x + (o))
#define MSQ(acc, s) FM_FMA((acc), (s), (s))
#define M2(a, b) FM_ADD((a), (b))
#define M3(a, b, c) M2(M2((a), (b)), (c))
#define M4(a, b, c, d) M2(M2((a), (b)), M2((c), (d)))
#define MLF_S(s, rm1, rp1, rm2, rp2) do { \
    fm_vf qa = M3(ML(r2, s), p0, ML(r6, -(s))); \
    fm_vf qc = M3(ML(rm1, -2), p0, ML(rp1, 2)); \
    a0 = MSQ(a0, M3(qa, ML(r0, s), ML(r8, -(s)))); \
    a1 = MSQ(a1, M2(M2(ML(r1, -3 * (s)), ML(r2, -2 * (s))), \
                    M3(p0, ML(r6, 2 * (s)), ML(r7, 3 * (s))))); \
    a0 = MSQ(a0, M3(qc, ML(rm1, -4), ML(rp1, 4))); \
    a1 = MSQ(a1, M3(qa, ML(r1, 2 * (s)), ML(r7, -2 * (s)))); \
    a0 = MSQ(a0, M3(qc, ML(r2, -3 * (s)), ML(r6, 3 * (s)))); \
    a1 = MSQ(a1, M3(qc, ML(rm2, -4), ML(rp2, 4))); \
    a0 = MSQ(a0, M3(qa, ML(r0, 2 * (s)), ML(r8, -2 * (s)))); \
} while (0)
#define MHF_S(s, rm1, rp1) do { \
    fm_vf d = M3(ML(r3, -(s)), p0, ML(r5, s)); \
    fm_vf sv = M2(M2(ML(r0, s), ML(r1, s)), M3(ML(r2, s), vm, ML(r6, -(s)))); \
    a0 = MSQ(a0, sv); \
    a1 = MSQ(a1, M2(M2(ML(r1, -3 * (s)), ML(r2, -2 * (s))), \
                    M4(d, p2, ML(r6, 2 * (s)), ML(r7, 3 * (s))))); \
    a0 = MSQ(a0, M3(sv, ML(r7, -(s)), ML(r8, -(s)))); \
    sv = M2(M2(ML(rm1, -4), ML(rm1, -3)), M3(ML(rm1, -2), hm, ML(rp1, 2))); \
    a1 = MSQ(a1, sv); \
    a0 = MSQ(a0, M3(sv, ML(rp1, 3), ML(rp1, 4))); \
    a1 = MSQ(a1, M2(d, M4(ML(r1, -2 * (s)), ML(r2, -(s)), \
                          ML(r6, s), ML(r7, 2 * (s))))); \
    a0 = MSQ(a0, M2(d, M4(ML(r2, -3 * (s)), ML(r3, -2 * (s)), \
                          ML(r5, 2 * (s)), ML(r6, 3 * (s))))); \
} while (0)

NOINLINE static void malta_row_x(const float *const rp[9], float *R acc,
                                 size_t w, bool hf, bool set) {
    const float *R r0 = rp[0], *R r1 = rp[1], *R r2 = rp[2], *R r3 = rp[3];
    const float *R r4 = rp[4], *R r5 = rp[5], *R r6 = rp[6], *R r7 = rp[7];
    const float *R r8 = rp[8];
    if (!hf) for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf p0 = ML(r4, 0);
        fm_vf s0 = M2(M2(ML(r4, -4), ML(r4, -2)), M3(p0, ML(r4, 2), ML(r4, 4)));
        fm_vf s1 = M2(M2(ML(r0, 0), ML(r2, 0)), M3(p0, ML(r6, 0), ML(r8, 0)));
        fm_vf a0 = FM_FMA(FM_LD(acc + x), s0, s0), a1 = FM_MUL(s1, s1);
        MLF_S(-1, r5, r3, r6, r2); MLF_S(1, r3, r5, r2, r6);
        FM_ST(acc + x, M2(a0, a1));
    } else if (set) for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf p0 = ML(r4, 0), p2 = M2(p0, p0);
        fm_vf hm = M3(ML(r4, -1), p0, ML(r4, 1));
        fm_vf vm = M3(ML(r3, 0), p0, ML(r5, 0));
        fm_vf s0 = M2(M4(ML(r4, -4), ML(r4, -3), ML(r4, -2), hm),
                      M3(ML(r4, 2), ML(r4, 3), ML(r4, 4)));
        fm_vf s1 = M2(M4(ML(r0, 0), ML(r1, 0), ML(r2, 0), vm),
                      M3(ML(r6, 0), ML(r7, 0), ML(r8, 0)));
        fm_vf a0 = FM_MUL(s0, s0), a1 = FM_MUL(s1, s1);
        MHF_S(-1, r5, r3); MHF_S(1, r3, r5);
        FM_ST(acc + x, M2(a0, a1));
    } else for (size_t x = 0; x < w; x += FM_VW) {
        fm_vf p0 = ML(r4, 0), p2 = M2(p0, p0);
        fm_vf hm = M3(ML(r4, -1), p0, ML(r4, 1));
        fm_vf vm = M3(ML(r3, 0), p0, ML(r5, 0));
        fm_vf s0 = M2(M4(ML(r4, -4), ML(r4, -3), ML(r4, -2), hm),
                      M3(ML(r4, 2), ML(r4, 3), ML(r4, 4)));
        fm_vf s1 = M2(M4(ML(r0, 0), ML(r1, 0), ML(r2, 0), vm),
                      M3(ML(r6, 0), ML(r7, 0), ML(r8, 0)));
        fm_vf a0 = FM_FMA(FM_LD(acc + x), s0, s0), a1 = FM_MUL(s1, s1);
        MHF_S(-1, r5, r3); MHF_S(1, r3, r5);
        FM_ST(acc + x, M2(a0, a1));
    }
}
NOINLINE static void malta_diff_deint_x(const ba_t *R a, const ba_t *R b,
                                        float *R ev, float *R od, size_t w,
                                        size_t hstr, const float bk[3]) {
    ev[0] = ev[1] = ev[2] = ev[3] = 0; od[0] = od[1] = od[2] = od[3] = 0;
    float *de = ev + 4, *do_ = od + 4;
    fm_vf vk0 = FM_SET(bk[0]), vk1 = FM_SET(bk[1]);
    fm_vf v055 = FM_SET(0.55f), v105 = FM_SET(1.05f);
    for (size_t x = 0; x < w; x += 2 * FM_VW) {
        fm_vf r[2];
        for (size_t k = 0; k < 2; k++) {
            size_t o = x + k * FM_VW;
            fm_vf av = BA_LD(a + o), bv = BA_LD(b + o), f0 = FM_ABS(av);
            fm_vf sg = FM_SGN(av), sb = FM_XOR(bv, sg);
            fm_vf cl = FM_MIN(FM_MAX(sb, FM_MUL(f0, v055)), FM_MUL(f0, v105));
            r[k] = FM_FMA(FM_MUL(vk0, FM_SUB(av, bv)), vk1,
                          FM_XOR(FM_SUB(cl, sb), sg));
        }
        fm_vf ve, vo;
        deint2_x(r[0], r[1], &ve, &vo);
        FM_ST(de + (x >> 1), ve); FM_ST(do_ + (x >> 1), vo);
    }
    size_t ew = (w + 1) >> 1, ow = w >> 1;
    memset(de + ew, 0, (hstr - ew - 4) * sizeof(float));
    memset(do_ + ow, 0, (hstr - ow - 4) * sizeof(float));
}
NOINLINE static void malta_lf_ev_x(const float *const ep[9], size_t hstr,
                                   float *R acc, size_t hw, bool set) {
    const float *R e0 = ep[0], *R e1 = ep[1], *R e2 = ep[2], *R e3 = ep[3];
    const float *R e4 = ep[4], *R e5 = ep[5], *R e6 = ep[6], *R e7 = ep[7];
    const float *R e8 = ep[8];
#define ME(p, o) FM_LD((p) + x + (o))
#define MO(p, o) FM_LD((p) + hstr + x + (o))
    for (size_t x = 0; x < hw; x += FM_VW) {
        fm_vf p0 = ME(e4, 0);
        fm_vf s0 = M2(M2(ME(e4, -2), ME(e4, -1)), M3(p0, ME(e4, 1), ME(e4, 2)));
        fm_vf s1 = M2(M2(ME(e0, 0), ME(e2, 0)), M3(p0, ME(e6, 0), ME(e8, 0)));
        fm_vf a0 = set ? FM_MUL(s0, s0) : FM_FMA(FM_LD(acc + x), s0, s0);
        fm_vf a1 = FM_MUL(s1, s1);
        fm_vf qa = M3(MO(e2, -1), p0, MO(e6, 0));
        fm_vf qc = M3(ME(e5, -1), p0, ME(e3, 1));
        a0 = MSQ(a0, M3(qa, MO(e0, -1), MO(e8, 0)));
        a1 = MSQ(a1, M2(M2(MO(e1, 1), ME(e2, 1)),
                        M3(p0, ME(e6, -1), MO(e7, -2))));
        a0 = MSQ(a0, M3(qc, ME(e5, -2), ME(e3, 2)));
        a1 = MSQ(a1, M3(qa, ME(e1, -1), ME(e7, 1)));
        a0 = MSQ(a0, M3(qc, MO(e2, 1), MO(e6, -2)));
        a1 = MSQ(a1, M3(qc, ME(e6, -2), ME(e2, 2)));
        a0 = MSQ(a0, M3(qa, ME(e0, -1), ME(e8, 1)));
        qa = M3(MO(e2, 0), p0, MO(e6, -1));
        qc = M3(ME(e3, -1), p0, ME(e5, 1));
        a0 = MSQ(a0, M3(qa, MO(e0, 0), MO(e8, -1)));
        a1 = MSQ(a1, M2(M2(MO(e1, -2), ME(e2, -1)),
                        M3(p0, ME(e6, 1), MO(e7, 1))));
        a0 = MSQ(a0, M3(qc, ME(e3, -2), ME(e5, 2)));
        a1 = MSQ(a1, M3(qa, ME(e1, 1), ME(e7, -1)));
        a0 = MSQ(a0, M3(qc, MO(e2, -2), MO(e6, 1)));
        a1 = MSQ(a1, M3(qc, ME(e2, -2), ME(e6, 2)));
        a0 = MSQ(a0, M3(qa, ME(e0, 1), ME(e8, -1)));
        FM_ST(acc + x, M2(a0, a1));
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
#undef MLF_S
#undef MHF_S

NOINLINE static void l2diff_row_x(const PsychoX *p0, const PsychoX *p1,
                                  size_t y, const float *R m0r,
                                  const float *R m1r, float *R macc) {
    size_t w = p0->x, off = y * w;
    fm_vf sm[3], sh[2], sk = FM_SET(sqrtf(10.0f)), v04 = FM_SET(0.4f);
    for (int c = 0; c < 3; c++) sm[c] = FM_SET(sqrtf((float)WMUL[3 + c]));
    for (int c = 0; c < 2; c++) sh[c] = FM_SET(sqrtf((float)(WMUL[c] * 0.8)));
    for (size_t i = 0; i < w; i += FM_VW) {
        fm_vf a0 = FM_LD(macc + i), a1 = FM_ZERO(), d0, d1;
        for (int c = 0; c < 3; c++) {
            d0 = FM_MUL(FM_SUB(BA_LD(p0->mf[c] + off + i),
                               BA_LD(p1->mf[c] + off + i)), sm[c]);
            if (c & 1) a1 = FM_FMA(a1, d0, d0); else a0 = FM_FMA(a0, d0, d0);
        }
        d1 = FM_MUL(FM_SUB(FM_LD(m0r + i), FM_LD(m1r + i)), sk);
        a1 = FM_FMA(a1, d1, d1);
        for (int c = 1; c >= 0; c--) {
            fm_vf ha = BA_LD(p0->hf[c] + off + i);
            fm_vf hb = BA_LD(p1->hf[c] + off + i);
            fm_vf f0 = FM_ABS(ha), sb = FM_XOR(hb, FM_SGN(ha));
            d0 = FM_MUL(FM_SUB(ha, hb), sh[c]);
            d1 = FM_MUL(FM_SUB(FM_MIN(FM_MAX(sb, FM_MUL(f0, v04)), f0), sb),
                        sh[c]);
            a0 = FM_FMA(a0, d0, d0); a1 = FM_FMA(a1, d1, d1);
        }
        FM_ST(macc + i, FM_ADD(a0, a1));
    }
}
NOINLINE static void dcv_row_q4_x(const PsychoX *p0, const PsychoX *p1,
                                  size_t y, float *R dcv) {
    size_t w = p0->x, qst = p0->lfs, qh = p0->lf.c[0].y;
    size_t q0 = y >> 2, q1 = q0 + 1 < qh ? q0 + 1 : q0;
    float t = (float)(y & 3) * 0.25f, t0 = 1.0f - t;
    fm_vf vt = FM_SET(t), vt0 = FM_SET(t0), v5 = FM_SET(0.5f);
    fm_vf ws[3] = {FM_SET((float)WMUL[6]), FM_SET((float)WMUL[7]),
                   FM_SET((float)WMUL[8])};
    size_t i = 0;
    for (; 4 * (i + FM_VW) <= w; i += FM_VW) {
        fm_vf res[4] = {FM_ZERO(), FM_ZERO(), FM_ZERO(), FM_ZERO()}, o[4];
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
        interleave4_x(res[0], res[1], res[2], res[3], o);
        for (size_t p = 0; p < 4; p++) FM_ST(dcv + 4 * i + p * FM_VW, o[p]);
    }
    for (size_t x = 4 * i; x < w; x++) {
        size_t j = x >> 2;
        float u = (float)(x & 3) * 0.25f, acc = 0.0f;
        size_t o0 = q0 * qst + j, o1 = q1 * qst + j;
        for (int c = 0; c < 3; c++) {
            const float *a = p0->lf.c[c].p, *b = p1->lf.c[c].p;
            float da = t0 * (a[o0] - b[o0]) + t * (a[o1] - b[o1]);
            float db = t0 * (a[o0 + 1] - b[o0 + 1]) +
                       t * (a[o1 + 1] - b[o1 + 1]);
            acc += sqf((1.0f - u) * da + u * db) * (float)WMUL[6 + c];
        }
        dcv[x] = acc;
    }
}
AINLINE void merge3_x(fm_vf *a0, fm_vf *a1, fm_vf *a2,
                      fm_vf b0, fm_vf b1, fm_vf b2) {
    fm_vf m0 = FM_MIN(*a0, b0), t1 = FM_MAX(*a0, b0);
    fm_vf u = FM_MIN(*a1, b1), v = FM_MAX(*a1, b1);
    *a0 = m0; *a1 = FM_MIN(t1, u);
    *a2 = FM_MIN(FM_MIN(FM_MAX(t1, u), v), FM_MIN(*a2, b2));
}
NOINLINE static void erode_combine_row_x(
    const float *R rm, const float *R rc, const float *R rp, float *R c0,
    float *R c1, float *R c2, const float *R dcv, const float *R acr,
    float *R dmr, size_t w) {
    for (size_t sx = 0; sx < w; sx += FM_VW) {
        fm_vf a = FM_LD(rm + sx), b = FM_LD(rc + sx), c = FM_LD(rp + sx);
        fm_vf t0 = FM_MIN(a, b), t1 = FM_MAX(a, b), t2 = FM_MAX(t0, c);
        FM_ST(c0 + sx, FM_MIN(t0, c)); FM_ST(c1 + sx, FM_MIN(t1, t2));
        FM_ST(c2 + sx, FM_MAX(t1, t2));
    }
    fm_vf vgs = FM_SET(GLOBAL_SCALE), v1 = FM_SET(1.0f), vz = FM_ZERO();
    fm_vf vcb = FM_SET(0.829591754942f), vca = FM_SET(0.451936922203f);
    fm_vf vcn = FM_SET(2.5485944793f), vdb = FM_SET(0.20025578522f);
    fm_vf vda = FM_SET(3.87449418804f), vdn = FM_SET(0.505054525019f);
    fm_vf w0 = FM_SET(0.45f), w1 = FM_SET(0.3f), w2 = FM_SET(0.25f);
    for (size_t x = 3; x + FM_VW <= w - 3; x += FM_VW) {
        fm_vf rc2 = FM_ADD(FM_LD(rc + x), FM_LD(rc + x));
        fm_vf m0 = FM_LD(c0 + x), m1 = FM_MIN(FM_LD(c1 + x), rc2);
        fm_vf m2 = FM_MIN(FM_LD(c2 + x), rc2);
        merge3_x(&m0, &m1, &m2, FM_LD(c0 + x - 3), FM_LD(c1 + x - 3),
                 FM_LD(c2 + x - 3));
        merge3_x(&m0, &m1, &m2, FM_LD(c0 + x + 3), FM_LD(c1 + x + 3),
                 FM_LD(c2 + x + 3));
        fm_vf mh = FM_FMA(FM_FMA(FM_MUL(m0, w0), m1, w1), m2, w2);
        fm_vf va = FM_MUL(vgs, FM_FMA(v1, FM_RCP0(FM_FMA(vcb, mh, vca)), vcn));
        fm_vf vd = FM_MUL(vgs, FM_FMA(v1, FM_RCP0(FM_FMA(vdb, mh, vda)), vdn));
        FM_ST(dmr + x, FM_SQRT(FM_MAX(vz, FM_FMA(
            FM_MUL(FM_LD(dcv + x), FM_MUL(vd, vd)),
            FM_LD(acr + x), FM_MUL(va, va)))));
    }
}

static bool diffmap_psycho_x(const PsychoX *p0, const PsychoX *p1, ImageF *dm,
                             ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t w = p0->x, h = p0->y, bh = 128, mstr = align8(w + 16);
    size_t st = align8(w + 8), hst = align8(w / 2 + 9), m0_done = 0;
    size_t hw = (w + 1) >> 1, dstr = align8(hw + 16), hbh = bh / 2 + 2;
    size_t mbsz = 10 * mstr > 20 * dstr ? 10 * mstr : 20 * dstr;
    float *mbuf = scratch_alloc(
        s, (mbsz + (2 * bh + 17) * st + (19 + hbh) * hst) * sizeof(float));
    float *dcv = scratch_alloc(s, align8(w + 16) * sizeof(float));
    if (!mbuf || !dcv) { scratch_reset(s, mark); return false; }
    float *zrow = mbuf + mbsz - (mstr > 2 * dstr ? mstr : 2 * dstr);
    float *m0tile = mbuf + mbsz;
    float *mhtile = m0tile + (bh + 8) * st, *pr0 = mhtile + bh * st;
    float *pr1 = pr0 + 4 * st, *m1cur = pr1 + 4 * st, *hkr0 = m1cur + st;
    float *hkr1 = hkr0 + 7 * hst, *mdrow = hkr1 + 11 * hst;
    float *hacc = mdrow + hst;
    memset(zrow, 0, (size_t)(m0tile - zrow) * sizeof(float));
    static const float kf13[4] = {0.330810546875f, 0.2271728515625f,
                                  0.10015869140625f, 0.00726318359375f};
    Dec2Blur7X ms0 = {p0, NULL, pr0, hkr0, hkr1 + 7 * hst, hkr1 + 8 * hst,
                      mdrow, kf13, w, h, st, hst, 0, 0, 0};
    Dec2Blur7X ms1 = {p1, NULL, pr1, hkr1, hkr1 + 9 * hst, hkr1 + 10 * hst,
                      mdrow, kf13, w, h, st, hst, 0, 0, 0};
    const ba_t *pa[6] = {p0->uhf[1], p0->uhf[0], p0->hf[1],
                         p0->hf[0], p0->mf[1], p0->mf[0]};
    const ba_t *pb[6] = {p1->uhf[1], p1->uhf[0], p1->hf[1],
                         p1->hf[0], p1->mf[1], p1->mf[0]};
    for (size_t yb = 0; yb < h; yb += bh) {
        size_t yend = minz(yb + bh, h), th = yend - yb, nh = th / 2 + 1;
        for (int b = 0; b < 4; b++) {
            double m = (b < 2 ? 0.39905817637 : 0.611612573796) / 8.5;
            float bk[3] = {(float)(m * sqrt(0.5 * MALTA_W[b])),
                           (float)(m * sqrt(0.33 * MALTA_W[b])),
                           (float)(0.5 / MALTA_N[b])};
            size_t dd = yb > 4 ? yb - 4 : 0;
            for (size_t y = yb; y < yend; y++) {
                for (size_t dn = minz(y + 5, h); dd < dn; dd++)
                    malta_diff_row_x(pa[b] + dd * w, pb[b] + dd * w,
                                     mbuf + (dd % 9) * mstr, w, mstr, bk,
                                     MALTA_N[b] > 1e5);
                const float *rp[9];
                for (int dy = -4; dy <= 4; dy++) {
                    ptrdiff_t ry = (ptrdiff_t)y + dy;
                    rp[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ? zrow + 4
                                 : mbuf + ((size_t)ry % 9) * mstr + 4;
                }
                malta_row_x(rp, mhtile + (y - yb) * st, w, b < 2, b == 0);
            }
        }
        for (int b = 4; b < 6; b++) {
            double m = 0.611612573796 / 8.5;
            float bk[3] = {(float)(m * sqrt(0.5 * MALTA_W[b])),
                           (float)(m * sqrt(0.33 * MALTA_W[b])), 0};
            size_t dd = yb > 4 ? yb - 4 : 0;
            for (size_t hy = 0; hy < nh; hy++) {
                size_t y = minz(yb + 2 * hy, h - 1);
                for (size_t dn = minz(y + 5, h); dd < dn; dd++) {
                    float *ev = mbuf + (dd % 9) * 2 * dstr;
                    malta_diff_deint_x(pa[b] + dd * w, pb[b] + dd * w, ev,
                                       ev + dstr, w, dstr, bk);
                }
                const float *ep[9];
                for (int dy = -4; dy <= 4; dy++) {
                    ptrdiff_t ry = (ptrdiff_t)y + dy;
                    ep[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ? zrow + 4
                                 : mbuf + ((size_t)ry % 9) * 2 * dstr + 4;
                }
                malta_lf_ev_x(ep, dstr, hacc + hy * hst, hw, b == 4);
            }
        }
        for (size_t ty = 0; ty < th; ty++) {
            size_t hy = ty >> 1;
            up2_add_x(hacc + hy * hst, ty & 1 ? hacc + (hy + 1) * hst : NULL,
                      mhtile + ty * st, w);
        }
        size_t m0_y0 = yb > 3 ? yb - 3 : 0, m0_y1 = minz(yend + 3, h);
        if (yb > 0)
            memmove(m0tile,
                    m0tile + (m0_y0 - (yb - bh > 3 ? yb - bh - 3 : 0)) * st,
                    (m0_done - m0_y0) * st * sizeof(float));
        for (; m0_done < m0_y1; m0_done++) {
            dec2_step_x(&ms0, m0_done);
            up2_mask_x(m0_done & 1 ? ms0.fprev : ms0.fcur,
                       m0_done & 1 ? ms0.fcur : NULL,
                       m0tile + (m0_done - m0_y0) * st, w);
        }
        for (size_t y = yb; y < yend; y++) {
            float *acr = mhtile + (y - yb) * st;
            float *m0r = m0tile + (y - m0_y0) * st;
            dec2_step_x(&ms1, y);
            up2_mask_x(y & 1 ? ms1.fprev : ms1.fcur, y & 1 ? ms1.fcur : NULL,
                       m1cur, w);
            l2diff_row_x(p0, p1, y, m0r, m1cur, acr);
            dcv_row_q4_x(p0, p1, y, dcv);
            float *dmr = dm->p + y * w;
            size_t x0 = 0, x1 = 0;
            if (y >= 3 && y + 3 < h && w > 6) {
                erode_combine_row_x(m0r - 3 * st, m0r, m0r + 3 * st, mbuf,
                                    mbuf + st, mbuf + 2 * st, dcv, acr, dmr, w);
                x0 = 3; x1 = 3 + ((w - 6) & ~(size_t)(FM_VW - 1));
            }
            for (size_t x = 0; x < w; x++) {
                if (x == x0) { x = x1; if (x >= w) break; }
                float m;
                FUZZY_ERODE(m0tile, st, m0_y0, w, h, x, y, m);
                dmr[x] = mask_combine_dcv(m, acr[x], dcv[x]);
            }
        }
    }
    scratch_reset(s, mark);
    return true;
}
#endif
#if defined(BA_FP16) || FM_X86
#undef HBLUR_EDGE
#undef VBLUR_EDGE
#undef RING_PTRS
#endif

AINLINE bool blur_f32(const float *src, float *dst, size_t w, size_t h,
                      const BlurKernel *g, bool mirror, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t st = align8(w), diff = (size_t)g->diff, len = (size_t)g->len, hd = 0;
    float *ring = scratch_alloc(s, len * st * sizeof(float));
    if (!ring) return false;
    float weight = 0;
    for (size_t j = 0; j < len; j++) weight += g->k[j];
    float scale = mirror ? g->scale : 1.0f / weight;
#define BRANGE(i, n, lo, hi) \
    int lo = mirror || (i) >= diff ? (int)(i) - g->diff : 0; \
    int hi = mirror ? (int)(i) + g->diff : (int)minz((i) + diff, (n) - 1)
    for (size_t y = 0; y < h; y++) {
        for (size_t need = minz(y + diff + 1, h); hd < need; hd++) {
            const float *r = src + hd * w;
            float *hr = ring + (hd % len) * st;
            size_t end = w > diff ? w - diff : 0;
            for (size_t x = diff; x < end; x++) {
                float sum = r[x];
                for (size_t j = 1; j <= diff; j++)
                    sum += (r[x - j] + r[x + j]) * g->k[diff + j];
                hr[x] = sum * scale;
            }
            for (size_t x = 0; x < w; x++) {
                if (x == diff && x < end) x = end;
                BRANGE(x, w, x0, x1);
                float sum = 0.0f, wt = 0.0f;
                for (int j = x0; j <= x1; j++) {
                    float kv = g->k[j - (int)x + g->diff];
                    sum += r[mirror ? mirror_idx(j, w) : (size_t)j] * kv;
                    wt += kv;
                }
                hr[x] = mirror ? sum * g->scale : sum / wt;
            }
        }
        const float *rp[33];
        float kw[33], wt = 0.0f;
        int cnt = 0;
        BRANGE(y, h, y0, y1);
        for (int j = y0; j <= y1; j++) {
            rp[cnt] = ring + ((mirror ? mirror_idx(j, h) : (size_t)j) % len) *
                      st;
            wt += (kw[cnt++] = g->k[j - (int)y + g->diff]);
        }
        float inv = mirror ? g->scale : 1.0f / wt, *dr = dst + y * w;
        for (int j = 0; j < cnt; j++) kw[j] *= inv;
        for (size_t x = 0; x < w; x++) dr[x] = rp[0][x] * kw[0];
        for (int j = 1; j < cnt; j++)
            for (size_t x = 0; x < w; x++) dr[x] += rp[j][x] * kw[j];
    }
#undef BRANGE
    scratch_reset(s, mark);
    return true;
}

static bool compute_psycho_f32(const Image3F *rgb, float intensity,
                               PsychoImage *pi, ScratchBuffer *s) {
    size_t w = rgb->c[0].x, h = rgb->c[0].y, n = w * h;
    if (!img3_alloc(&pi->lf, w, h, s) || !img3_alloc(&pi->mf, w, h, s) ||
        !img_alloc(&pi->hf[0], w, h, s) || !img_alloc(&pi->hf[1], w, h, s) ||
        !img_alloc(&pi->uhf[0], w, h, s) || !img_alloc(&pi->uhf[1], w, h, s))
        return false;
    float *xy[3] = {pi->hf[0].p, pi->hf[1].p, pi->uhf[0].p}, m[8];
    for (int i = 0; i < 8; i++) m[i] = OPSIN_M[i] * intensity;
    for (int c = 0; c < 3; c++)
        if (!blur_f32(rgb->c[c].p, xy[c], w, h, &BLUR_KERNELS[0], true, s))
            return false;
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
    float sup_s = 0.653020556257f, sup_c = 46.0f * (1.0f - sup_s);
    for (int c = 0; c < 3; c++) {
        float *lr = pi->lf.c[c].p, *mr = pi->mf.c[c].p;
        if (!blur_f32(xy[c], lr, w, h, &BLUR_KERNELS[4], false, s))
            return false;
        for (size_t i = 0; i < n; i++) {
            mr[i] = xy[c][i] - lr[i];
            lr[i] = (c < 2 ? lr[i] : lr[i] - by_k * pi->lf.c[1].p[i]) *
                    LSCALE[c];
        }
    }
    for (int c = 0; c < 3; c++) {
        float *mr = pi->mf.c[c].p, *dst = c < 2 ? pi->hf[c].p : mr;
        if (!blur_f32(mr, dst, w, h, &BLUR_KERNELS[3], false, s)) return false;
        if (c == 2) continue;
        for (size_t i = 0; i < n; i++) {
            float mv = dst[i], hv = mr[i] - mv;
            dst[i] = hv;
            if (c == 0) mr[i] = remove_range(0.29f, mv);
            else {
                mr[i] = amplify_range(0.1f, mv);
                pi->hf[0].p[i] *= sup_c / (hv * hv + 46.0f) + sup_s;
            }
        }
    }
    for (int c = 1; c >= 0; c--) {
        float *hr = pi->hf[c].p, *ur = pi->uhf[c].p;
        if (!blur_f32(hr, ur, w, h, &BLUR_KERNELS[1], false, s)) return false;
        for (size_t i = 0; i < n; i++) {
            float hv = ur[i], uv = hr[i] - hv;
            hr[i] = c == 0 ? remove_range(1.5f, hv)
                           : amplify_range(0.132f, fmaxclamp(hv, 28.4691806922f)
                                           * 2.155f);
            ur[i] = c == 0 ? remove_range(0.04f, uv)
                           : fmaxclamp(uv, 5.19175294647f) * 2.69313763794f;
        }
    }
    return true;
}

static void malta_diff_f32(const float *R a, const float *R b, float *R acc,
                           size_t w, size_t h, int bi, float *R ring,
                           size_t st) {
    float *zrow = ring + 9 * st;
    double bw = MALTA_W[bi], norm1 = MALTA_N[bi];
    bool lf = bi >= 2;
    double mul = (lf ? 0.611612573796 : 0.39905817637) / 8.5 * norm1;
    float n0 = (float)(mul * sqrt(0.5 * bw)), nf = (float)norm1;
    float n1 = (float)(mul * sqrt(0.33 * bw));
    static const int8_t lft[7][4] = {
        {-3, -3, -2, -2}, {-4, 1, -2, 1}, {-1, -4, -1, -2}, {-3, 2, -2, 1},
        {-2, -3, -1, -2}, {-2, -4, -1, -2}, {-4, 2, -2, 1},
    };
    size_t dd = 0;
    for (size_t y = 0; y < h; y++) {
        for (size_t need = minz(y + 5, h); dd < need; dd++) {
            const float *ar = a + dd * w, *br = b + dd * w;
            float *dst = ring + (dd % 9) * st;
            memset(dst, 0, st * sizeof(float));
            for (size_t x = 0; x < w; x++) {
                float av = ar[x], bv = br[x], f0 = fabsf(av);
                float sg = av < 0.0f ? -1.0f : 1.0f, sb = bv * sg;
                float d = fmaxf(0.55f * f0 - sb, 0.0f) -
                          fmaxf(sb - 1.05f * f0, 0.0f);
                dst[x + 4] = (n0 * (av - bv) + n1 * sg * d) /
                             (nf + 0.5f * (f0 + fabsf(bv)));
            }
        }
        const float *r[9];
        for (int dy = -4; dy <= 4; dy++) {
            ptrdiff_t ry = (ptrdiff_t)y + dy;
            r[dy + 4] = ry < 0 || ry >= (ptrdiff_t)h ?
                        zrow + 4 : ring + ((size_t)ry % 9) * st + 4;
        }
        float *ar = acc + y * w;
#define G(i, o) (r[i] + x)[o]
#define SYM(dy, dx) (G(4 + (dy), (dx)) + G(4 - (dy), -(dx)))
        for (size_t x = 0; x < w; x++) {
            float p0 = G(4, 0), t;
            if (lf) {
                t = sqf(p0 + SYM(0, 4) + SYM(0, 2)) +
                    sqf(p0 + SYM(4, 0) + SYM(2, 0));
                for (int sv = -1; sv <= 1; sv += 2)
                    for (int k = 0; k < 7; k++)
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
    if (!ring) return false;
    memset(ring + 9 * st, 0, st * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        float a = 0.0f;
        for (int c = 0; c < 3; c++)
            a += sqf(p0->mf.c[c].p[i] - p1->mf.c[c].p[i]) * (float)WMUL[3 + c];
        for (int c = 1; c >= 0; c--) {
            float va = p0->hf[c].p[i], vb = p1->hf[c].p[i], f0 = fabsf(va);
            float sb = va < 0.0f ? -vb : vb;
            float v = fmaxf(0.4f * f0 - sb, 0.0f) + fmaxf(sb - f0, 0.0f);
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
    if (!ms) return false;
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
        if (!blur_f32(mk, mk, w, h, &BLUR_KERNELS[2], false, s))
            { scratch_reset(s, mark); return false; }
    }
    for (size_t y = 0; y < h; y++)
        for (size_t x = 0; x < w; x++) {
            size_t i = y * w + x;
            float dcv = 0.0f, m;
            for (int c = 0; c < 3; c++)
                dcv += sqf(p0->lf.c[c].p[i] - p1->lf.c[c].p[i]) *
                       (float)WMUL[6 + c];
            FUZZY_ERODE(ms, w, 0, w, h, x, y, m);
            dm->p[i] = mask_combine_dcv(
                m, dm->p[i] + 10.0f * sqf(ms[i] - ms[n + i]), dcv);
        }
    scratch_reset(s, mark);
    return true;
}

static bool subsample2(const Image3F *in, Image3F *out, ScratchBuffer *s) {
    size_t w = in->c[0].x, h = in->c[0].y;
    size_t xs = (w + 1) / 2, ys = (h + 1) / 2, w2 = w / 2, h2 = h / 2;
    if (!img3_alloc(out, xs, ys, s)) return false;
    for (int c = 0; c < 3; c++) {
        const float *src = in->c[c].p;
        float *dst = out->c[c].p;
        for (size_t oy = 0; oy < h2; oy++) {
            const float *R r0 = src + (2 * oy) * w, *R r1 = r0 + w;
            float *R o = dst + oy * xs;
#if FM_X86
            sub2_row_x(r0, r1, o, w);
#else
            size_t ox = 0;
#ifdef BA_NEON
            for (; ox + 4 <= w2; ox += 4)
                FST(o + ox, FMULN(vpaddq_f32(
                    FADD(FLD(r0 + 2 * ox), FLD(r1 + 2 * ox)),
                    FADD(FLD(r0 + 2 * ox + 4), FLD(r1 + 2 * ox + 4))), 0.25f));
#endif
            for (; ox < w2; ox++)
                o[ox] = 0.25f * (r0[2 * ox] + r0[2 * ox + 1] +
                                 r1[2 * ox] + r1[2 * ox + 1]);
            if (w & 1) o[w2] = 0.5f * (r0[w - 1] + r1[w - 1]);
#endif
        }
        if (h & 1) {
            const float *R r0 = src + (h - 1) * w;
            float *R o = dst + h2 * xs;
            for (size_t ox = 0; ox < w2; ox++)
                o[ox] = 0.5f * (r0[2 * ox] + r0[2 * ox + 1]);
            if (w & 1) o[w2] = r0[w - 1];
        }
    }
    return true;
}
static void add_sup2(const ImageF *R src, float w, ImageF *R dst) {
    float sc = 1.0f - 0.3f * w;
    size_t dw = dst->x, dh = dst->y, sw = src->x;
    for (size_t y = 0; y < dh; y++) {
        const float *R sr = src->p + (y / 2) * sw;
        float *R dr = dst->p + y * dw;
        size_t x = 0;
#ifdef BA_NEON
        for (; x + 8 <= dw; x += 8) {
            f32x4 sv = FLD(sr + x / 2);
            FST(dr + x, FFMAN(FMULN(FLD(dr + x), sc), vzip1q_f32(sv, sv), w));
            FST(dr + x + 4, FFMAN(FMULN(FLD(dr + x + 4), sc),
                                  vzip2q_f32(sv, sv), w));
        }
#elif FM_X86
        fm_vf vsc = FM_SET(sc), vw = FM_SET(w);
        for (; x + 2 * FM_VW <= dw; x += 2 * FM_VW) {
            fm_vf sv = FM_LD(sr + x / 2), s0, s1;
            zip2_x(sv, sv, &s0, &s1);
            FM_ST(dr + x, FM_FMA(FM_MUL(FM_LD(dr + x), vsc), s0, vw));
            FM_ST(dr + x + FM_VW,
                  FM_FMA(FM_MUL(FM_LD(dr + x + FM_VW), vsc), s1, vw));
        }
#endif
        for (; x < dw; x++) dr[x] = dr[x] * sc + w * sr[x / 2];
    }
}
static bool butter_diffmap(const Image3F *r0, const Image3F *r1,
                           float intensity, ImageF *dm, ScratchBuffer *s) {
    ScratchMark mark = scratch_mark(s);
    size_t x = r0->c[0].x, y = r0->c[0].y;
    if (x < 8 || y < 8) {
        memset(dm->p, 0, x * y * sizeof(float)); return true;
    }
    bool ok;
#ifdef BA_FP16
    if (x >= 32 && y >= 32) {
        PsychoH p0 = {0}, p1 = {0};
        ok = compute_psycho_h(r0, intensity, &p0, s) &&
             compute_psycho_h(r1, intensity, &p1, s) &&
             diffmap_psycho_h(&p0, &p1, dm, s);
    } else
#elif FM_X86
    if (x >= 32 && y >= 32) {
        PsychoX p0 = {0}, p1 = {0};
        ok = compute_psycho_x(r0, NULL, NULL, intensity, &p0, s) &&
             compute_psycho_x(r1, NULL, NULL, intensity, &p1, s) &&
             diffmap_psycho_x(&p0, &p1, dm, s);
    } else
#endif
    {
        PsychoImage p0 = {0}, p1 = {0};
        ok = compute_psycho_f32(r0, intensity, &p0, s) &&
             compute_psycho_f32(r1, intensity, &p1, s) &&
             diffmap_psycho_f32(&p0, &p1, dm, s);
    }
    scratch_reset(s, mark);
    if (!ok) return false;
    size_t xs = (x + 1) / 2, ys = (y + 1) / 2;
    if (xs >= 8 && ys >= 8) {
        Image3F s0 = {0}, s1 = {0};
        ImageF sub = {0};
        ok = subsample2(r0, &s0, s) && subsample2(r1, &s1, s) &&
            img_alloc(&sub, xs, ys, s) &&
            butter_diffmap(&s0, &s1, intensity, &sub, s);
        if (ok) add_sup2(&sub, 0.5f, dm);
        scratch_reset(s, mark);
        if (!ok) return false;
    }
    return true;
}
static double pnorm_score(const ImageF *dm, int pnorm) {
    double p = pnorm <= 0 ? 3.0 : (double)pnorm, sum[3] = {0}, v = 0.0;
    bool p3 = fabs(p - 3.0) < 1e-6;
    size_t n = dm->x * dm->y, i = 0;
#ifdef BA_NEON
    if (p3) {
        float64x2_t s[3][2] = {{{0}}};
        for (; i + 4 <= n; i += 4) {
            f32x4 vf = FLD(dm->p + i);
            float64x2_t dv[2] = {vcvt_f64_f32(vget_low_f32(vf)),
                                 vcvt_high_f64_f32(vf)};
            for (int k = 0; k < 2; k++) {
                float64x2_t d3 = vmulq_f64(vmulq_f64(dv[k], dv[k]), dv[k]);
                s[0][k] = vaddq_f64(s[0][k], d3); d3 = vmulq_f64(d3, d3);
                s[1][k] = vaddq_f64(s[1][k], d3);
                s[2][k] = vfmaq_f64(s[2][k], d3, d3);
            }
        }
        for (int j = 0; j < 3; j++)
            sum[j] = vaddvq_f64(vaddq_f64(s[j][0], s[j][1]));
    }
#elif FM_AVX2
    if (p3) {
        __m256d s[3][2] = {{_mm256_setzero_pd(), _mm256_setzero_pd()},
                           {_mm256_setzero_pd(), _mm256_setzero_pd()},
                           {_mm256_setzero_pd(), _mm256_setzero_pd()}};
        for (; i + 8 <= n; i += 8) for (int k = 0; k < 2; k++) {
            __m256d d = _mm256_cvtps_pd(_mm_loadu_ps(dm->p + i + 4 * k));
            __m256d d3 = _mm256_mul_pd(_mm256_mul_pd(d, d), d);
            s[0][k] = _mm256_add_pd(s[0][k], d3); d3 = _mm256_mul_pd(d3, d3);
            s[1][k] = _mm256_add_pd(s[1][k], d3);
            s[2][k] = _mm256_add_pd(s[2][k], _mm256_mul_pd(d3, d3));
        }
        for (int j = 0; j < 3; j++) {
            __m256d t = _mm256_add_pd(s[j][0], s[j][1]);
            __m128d lo = _mm_add_pd(_mm256_castpd256_pd128(t),
                                    _mm256_extractf128_pd(t, 1));
            sum[j] = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
        }
    }
#elif FM_X86
    if (p3) {
        __m128d s[3][2] = {{_mm_setzero_pd(), _mm_setzero_pd()},
                           {_mm_setzero_pd(), _mm_setzero_pd()},
                           {_mm_setzero_pd(), _mm_setzero_pd()}};
        for (; i + 4 <= n; i += 4) {
            __m128 vf = _mm_loadu_ps(dm->p + i);
            __m128d dv[2] = {_mm_cvtps_pd(vf),
                             _mm_cvtps_pd(_mm_movehl_ps(vf, vf))};
            for (int k = 0; k < 2; k++) {
                __m128d d3 = _mm_mul_pd(_mm_mul_pd(dv[k], dv[k]), dv[k]);
                s[0][k] = _mm_add_pd(s[0][k], d3); d3 = _mm_mul_pd(d3, d3);
                s[1][k] = _mm_add_pd(s[1][k], d3);
                s[2][k] = _mm_add_pd(s[2][k], _mm_mul_pd(d3, d3));
            }
        }
        for (int j = 0; j < 3; j++) {
            __m128d t = _mm_add_pd(s[j][0], s[j][1]);
            sum[j] = _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
        }
    }
#endif
    double scale = 1;
    if (!p3) {
        scale = 0;
        for (size_t j = 0; j < n; j++) {
            if (!fmetrics_finite(dm->p[j])) return -1;
            scale = fmax(scale, dm->p[j]);
        }
        if (!scale) return 0;
    }
    for (; i < n; i++) {
        double d = dm->p[i], d2 = p3 ? d * d * d : pow(d / scale, p);
        sum[0] += d2; d2 *= d2; sum[1] += d2; sum[2] += d2 * d2;
    }
    for (int k = 0; k < 3; k++)
        v += pow(sum[k] / (double)n, 1.0 / (p * (double)(1 << k)));
    return scale * (v / 3.0);
}
static bool load_rgb(const FmetricsImg *src, Image3F *dst, ScratchBuffer *s) {
    size_t w = src->width, h = src->height;
    if (!img3_alloc(dst, w, h, s)) return false;
    for (size_t y = 0; y < h; y++)
        load_rgb_row(src, y, dst->c[0].p + y * w, dst->c[1].p + y * w,
                     dst->c[2].p + y * w);
    return true;
}
static FmetricsErr butteraugli_cmp(FmetricsWorkspace *ws,
                                   const FmetricsImg *ref,
                                   const FmetricsImg *dst,
                                   const FmetricsButteraugliOptions *o,
                                   double *result, uint32_t *map) {
    if (!ref || !dst || !o || !result || !ref->data || !dst->data || !ws)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    FmetricsErr e;
    if ((e = fmetrics_validate_rgb_sum4(ref)) != FMETRICS_OK ||
        (e = fmetrics_validate_rgb_sum4(dst)) != FMETRICS_OK) return e;
    if (ref->width != dst->width || ref->height != dst->height)
        return FMETRICS_ERR_DIMENSION_MISMATCH;
    uint32_t bits;
    memcpy(&bits, &o->intensity_target, sizeof(bits));
    if (!bits || bits >= 0x7f800000u)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    size_t w = ref->width, h = ref->height;
    size_t pixel = 116, row = 304, base = 65536;
#ifdef BA_FP16
    if (w >= 32 && h >= 32) pixel = 60, row = 800, base = 262144;
#elif FM_X86
    if (w >= 32 && h >= 32)
        pixel = sizeof(ba_t) == 2 ? 48 : 76, row = 1480, base = 262144;
#endif
    if (w + 64 > (SIZE_MAX - base) / row) return FMETRICS_ERR_OUT_OF_MEMORY;
    size_t need = (w + 64) * row + base;
    if (w > (SIZE_MAX - need) / pixel / h) return FMETRICS_ERR_OUT_OF_MEMORY;
    if (!workspace_reserve(ws, need + w * h * pixel))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    ScratchBuffer *s = &ws->scratch;
    ImageF dm = {0};
#if FM_X86
    if (w >= 32 && h >= 32) {
        size_t xs = (w + 1) / 2, ys = (h + 1) / 2;
        Image3F s0 = {0}, s1 = {0};
        ImageF sub = {0};
        PsychoX p0 = {0}, p1 = {0};
        if (!img_alloc(&dm, w, h, s) || !img3_alloc(&s0, xs, ys, s) ||
            !img3_alloc(&s1, xs, ys, s) || !img_alloc(&sub, xs, ys, s))
            return FMETRICS_ERR_OUT_OF_MEMORY;
        ScratchMark mark = scratch_mark(s);
        bool ok = compute_psycho_x(NULL, ref, &s0, o->intensity_target, &p0,
                                   s) &&
                  compute_psycho_x(NULL, dst, &s1, o->intensity_target, &p1,
                                   s) &&
                  diffmap_psycho_x(&p0, &p1, &dm, s);
        scratch_reset(s, mark);
        if (!ok || !butter_diffmap(&s0, &s1, o->intensity_target, &sub, s))
            return FMETRICS_ERR_OUT_OF_MEMORY;
        add_sup2(&sub, 0.5f, &dm);
    } else
#endif
    {
        Image3F r = {0}, d = {0};
        if (!load_rgb(ref, &r, s) || !load_rgb(dst, &d, s) ||
            !img_alloc(&dm, w, h, s) ||
            !butter_diffmap(&r, &d, o->intensity_target, &dm, s))
            return FMETRICS_ERR_OUT_OF_MEMORY;
    }
    double value = pnorm_score(&dm, o->pnorm);
    if (value < 0 || !fmetrics_finite(value))
        return FMETRICS_ERR_INVALID_ARGUMENT;
    *result = value;
    if (map)
        for (size_t i = 0; i < dm.x * dm.y; i++)
            map[i] = TURBO_COLORMAP[iclip((int)lrint(
                fminf(1.0f, dm.p[i] / 4.0f) * 255.0f), 0, 255)];
    return FMETRICS_OK;
}
FmetricsErr fmetrics_butteraugli_cmp(FmetricsWorkspace *ws,
                                     const FmetricsImg *ref,
                                     const FmetricsImg *dst,
                                     const FmetricsButteraugliOptions *o,
                                     double *result) {
    return butteraugli_cmp(ws, ref, dst, o, result, NULL);
}
FmetricsErr fmetrics_butteraugli_cmp_map(FmetricsWorkspace *ws,
                                         const FmetricsImg *ref,
                                         const FmetricsImg *dst,
                                         const FmetricsButteraugliOptions *o,
                                         double *result, uint32_t *error_map) {
    if (!error_map) return FMETRICS_ERR_INVALID_ARGUMENT;
    return butteraugli_cmp(ws, ref, dst, o, result, error_map);
}
