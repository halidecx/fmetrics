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
#include "../common/mem.h"
#include "../common/color.h"
#include "../common/util.h"
#include "../fmetrics.h"

#define RING_H 12
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define USE_FP16_NEON 1
#define ALIGN_W 8
#define LUMA_BIAS 0.5f
typedef __fp16 pix_t;
#else
#define USE_FP16_NEON 0
#define ALIGN_W (FM_X86 ? FM_VW : 4)
#define LUMA_BIAS 0.0f
typedef float pix_t;
#endif

typedef struct Scale {
    int w, h, s, y, oy;
    bool last, fast7;
    pix_t *row[2][2], *ring;
    double sum;
    struct Scale *next;
} Scale;

static const float LUMA_K[3] = { 0.299f, 0.587f, 0.114f };

static inline pix_t *ring_row(const Scale *sc, int y) {
    return sc->ring + (size_t)(iclip(y, 0, sc->h - 1) % RING_H) * sc->s * 4;
}

static inline bool f32_luma_px(const uint8_t *src, pix_t *out) {
    float p[3];
    memcpy(p, src, sizeof(p));
    float y = 0.0f;
    for (int c = 0; c < 3; c++) {
        uint32_t bits;
        memcpy(&bits, p + c, 4);
        if ((bits & 0x7f800000u) == 0x7f800000u) return false;
        const float a = fabsf(p[c]);
        y += LUMA_K[c] * copysignf(a <= 0.0031308f ? 12.92f * a :
            1.055f * powf(a, 1.0f / 2.4f) - 0.055f, p[c]);
    }
    *out = (pix_t)(y - LUMA_BIAS);
    return true;
}

#if USE_FP16_NEON
#define NOINLINE __attribute__((noinline))
#define FINLINE static inline __attribute__((always_inline))
#define D16(x) vdupq_n_f16(x)
#define D32(x) vdupq_n_f32(x)
#define LD16(p) vld1q_f16(p)
#define ST16(p, v) vst1q_f16(p, v)
#define FMA(a, b, c) vfmaq_f16(a, b, c)
typedef float16x8_t v8h;
typedef float32x4_t v4f;

static const float HA[2][5] = {
    { 0.045013428f, 0.036102295f, 0.018524170f, 0.006092072f, 0.001286507f },
    { 0.099487305f, 0.079772949f, 0.040954590f, 0.013465881f, 0.0f }
};
static const float HC[2][4] = {
    { 0.800737403f, 0.411112291f, 0.135335284f, 0.028565500f },
    { 0.800736971f, 0.411111909f, 0.135335283f, 0.0f }
};
static const float VK[2][5] = {
    { 35.00726385f, 28.03162553f, 14.39191644f, 4.737718006f, 1.0f },
    { 7.389056107f, 5.916690402f, 3.037728961f, 1.0f, 0.0f }
};
static const float C2K[2] = { 0.443408037f, 0.090778430f };

static inline void pad_row(pix_t *r, int w) {
    v8h vr = D16(r[w - 1]);
    ST16(r - 8, D16(r[0])); ST16(r + w, vr); ST16(r + w + 8, vr);
}

NOINLINE static void luma_pair_u8(const FmetricsImg *const im[2], size_t y,
                                  pix_t *const out[2]) {
    static const uint8_t kw[3] = { 77, 150, 29 };
    const uint8_t *row[2] = { (const uint8_t *)im[0]->data + y * im[0]->stride,
        (const uint8_t *)im[1]->data + y * im[1]->stride };
    size_t x = 0, w = im[0]->width;
    for (; x + 16 <= w; x += 16) for (int i = 0; i < 2; i++) {
        uint8x16x3_t c = vld3q_u8(row[i] + x * 3);
        for (int hi = 0; hi < 2; hi++) {
            uint16x8_t v = vdupq_n_u16(0);
            for (int ch = 0; ch < 3; ch++) v = vmlal_u8(v,
                hi ? vget_high_u8(c.val[ch]) : vget_low_u8(c.val[ch]),
                vdup_n_u8(kw[ch]));
            ST16(out[i] + x + hi * 8, FMA(D16(-0.5f),
                vcvtq_n_f16_u16(v, 8), D16(1.0f / 255.0f)));
        }
    }
    for (; x < w; x++) for (int i = 0; i < 2; i++) {
        float s = -0.5f;
        for (int c = 0; c < 3; c++) s += LUMA_K[c] * row[i][x * 3 + c] / 255.0f;
        out[i][x] = (pix_t)s;
    }
}

NOINLINE static bool luma_row_f32(const FmetricsImg *img, size_t y,
                                  pix_t *restrict dst) {
    const uint8_t *fr = (const uint8_t *)img->data + y * img->stride;
    uint16x8_t uone = vdupq_n_u16(0x3c00u), ok = vdupq_n_u16(0xffffu);
    size_t x = 0, w = img->width;
    for (; x + 8 <= w; x += 8) {
        float32x4x3_t a = fmetrics_load4(fr + x * 12);
        float32x4x3_t b = fmetrics_load4(fr + x * 12 + 48);
        v8h out = D16(-0.5f);
        for (int c = 0; c < 3; c++) {
            v8h v = vcvt_high_f16_f32(vcvt_f16_f32(a.val[c]), b.val[c]);
            ok = vandq_u16(ok, vcleq_u16(vreinterpretq_u16_f16(v), uone));
            v8h s = vsqrtq_f16(v);
            v8h n = FMA(FMA(D16(0.130562f), v, D16(-0.080723f)),
                s, D16(1.020406f));
            v8h d = FMA(D16(0.007399f) + v, s, D16(0.063026f));
            out = FMA(out, v * n * vrecpeq_f16(d), D16(LUMA_K[c]));
        }
        ST16(dst + x, out);
    }
    if (vminvq_u16(ok) != 0xffffu) x = 0;
    for (; x < w; x++) if (!f32_luma_px(fr + x * 12, dst + x)) return false;
    return true;
}

FINLINE v8h hblur_l(const pix_t *p, int x, v8h c, const v8h k[5], bool t7) {
    v8h o = c * k[0];
    for (int i = 1; i <= (t7 ? 3 : 4); i++)
        o = FMA(o, LD16(p + x - i) + LD16(p + x + i), k[i]);
    return o;
}
#define VX(M, C, N, K) (vextq_f16(M, C, 8 - (K)) + vextq_f16(C, N, K))
FINLINE v8h hblur_v(v8h m, v8h c, v8h n, const v8h k[4], bool t7) {
    v8h o = FMA(FMA(FMA(c, VX(m, c, n, 1), k[0]), VX(m, c, n, 2), k[1]),
        VX(m, c, n, 3), k[2]);
    return t7 ? o : FMA(o, VX(m, c, n, 4), k[3]);
}
#undef VX
FINLINE void hblur4_core(const pix_t *restrict a, const pix_t *restrict b,
                         pix_t *restrict dst, int s, bool tap7) {
    v8h ak[5], ck[4];
    for (int i = 0; i < 5; i++) ak[i] = D16(HA[tap7][i]);
    for (int i = 0; i < 4; i++) ck[i] = D16(HC[tap7][i]);
    v8h a0 = LD16(a - 8), a1 = LD16(a), b0 = LD16(b - 8), b1 = LD16(b);
    v8h c0 = a0 * b0, c1 = a1 * b1, t0 = a0 - b0, t1 = a1 - b1;
    v8h d0 = t0 * t0, d1 = t1 * t1;
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (int x = 0; x < s; x += 8) {
        v8h an = LD16(a + x + 8), bn = LD16(b + x + 8);
        v8h cn = an * bn, df = an - bn, dn = df * df;
        ST16(dst + x * 4, hblur_l(a, x, a1, ak, tap7));
        ST16(dst + x * 4 + 8, hblur_l(b, x, b1, ak, tap7));
        ST16(dst + x * 4 + 16, hblur_v(c0, c1, cn, ck, tap7));
        ST16(dst + x * 4 + 24, hblur_v(d0, d1, dn, ck, tap7));
        a1 = an; b1 = bn; c0 = c1; c1 = cn; d0 = d1; d1 = dn;
    }
}
NOINLINE static void hblur4_7(const pix_t *restrict a, const pix_t *restrict b,
    pix_t *restrict d, int s) { hblur4_core(a, b, d, s, true); }
NOINLINE static void hblur4_9(const pix_t *restrict a, const pix_t *restrict b,
    pix_t *restrict d, int s) { hblur4_core(a, b, d, s, false); }

#define V4A(O, J) do { \
    const int d = p - (J) - rad; \
    if (d == -rad) (O) = t; else if (d == rad) (O) += t; \
    else if (d > -rad && d < rad) (O) = FMA((O), t, kv[d < 0 ? -d : d]); \
} while (0)
FINLINE void vblur4_ch(const pix_t *const *r, size_t o, size_t c,
                       const v8h kv[4], int rad, v8h out[4]) {
    v8h o0, o1, o2, o3;
    for (int p = 0; p < 2 * rad + 4; p++) {
        v8h t = LD16(r[p] + o + c);
        V4A(o0, 0); V4A(o1, 1); V4A(o2, 2); V4A(o3, 3);
    }
    out[0] = o0; out[1] = o1; out[2] = o2; out[3] = o3;
}
#undef V4A
FINLINE double vblur4_core(const pix_t *const *r, int wn, bool tap7) {
    const int rad = tap7 ? 3 : 4;
    v8h kv[4], vc2 = D16(C2K[tap7]), v2 = D16(2.0f);
    for (int k = 0; k < 4; k++) kv[k] = D16(VK[tap7][k]);
    v4f acc = D32(0.0f);
    for (int xb = 0; xb < wn; xb += 256) {
        v8h hacc = D16(0.0f);
        for (int x = xb, xe = imin(xb + 256, wn); x < xe; x += 8) {
            const size_t o = (size_t)x * 4;
            v8h ch[3][4], d2[4], cn[4], md[4];
            for (int c = 0; c < 3; c++)
                vblur4_ch(r, o, (size_t)c * 8, kv, rad, ch[c]);
            for (int j = 0; j < 4; j++) {
                cn[j] = FMA(vc2, v2, vfmsq_f16(ch[2][j], ch[0][j], ch[1][j]));
                md[j] = ch[0][j] - ch[1][j];
            }
            vblur4_ch(r, o, 24, kv, rad, d2);
            for (int j = 0; j < 4; j++) {
                v8h dv = vfmsq_f16(d2[j], md[j], md[j]);
                hacc = FMA(hacc, dv, vrecpeq_f16(vmaxq_f16(cn[j] + dv, vc2)));
            }
        }
        acc += vcvt_f32_f16(vget_low_f16(hacc)) +
            vcvt_f32_f16(vget_high_f16(hacc));
    }
    return (double)vaddvq_f32(acc);
}
NOINLINE static double vblur4_7(const pix_t *const r[10], int wn)
{ return vblur4_core(r, wn, true); }
NOINLINE static double vblur4_9(const pix_t *const r[12], int wn)
{ return vblur4_core(r, wn, false); }

static void vblur(Scale *sc, int oy, int ny) {
    const pix_t *rr[12];
    for (int k = 0; k < ny + 8; k++) rr[k] = ring_row(sc, oy + k - 4);
    int x0 = 0;
    if (ny == 4 && !sc->last) {
        const int wn = sc->w & ~7;
        sc->sum += (double)(wn * 4) -
            (sc->fast7 ? vblur4_7(rr + 1, wn) : vblur4_9(rr, wn));
        if ((x0 = wn) == sc->w) return;
    }
    static const uint32_t i32[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    v8h kv[5];
    for (int k = 0; k < 5; k++) kv[k] = D16(VK[sc->fast7][k]);
    v4f acc = D32(0), vc2 = D32(C2K[sc->fast7]), f2 = D32(2);
    for (int i = 0; i < ny; i++) for (int x = x0; x < sc->w; x += 8) {
        const int rem = sc->w - x;
        v8h v[4];
        for (int c = 0; c < 4; c++) {
            const size_t co = (size_t)(x * 4 + c * 8);
            v[c] = LD16(rr[i + 4] + co) * kv[0];
            for (int k = 1; k <= 4; k++) v[c] = FMA(v[c],
                LD16(rr[i + 4 - k] + co) + LD16(rr[i + 4 + k] + co), kv[k]);
        }
        for (int hi = 0; hi < 2 && hi * 4 < rem; hi++) {
            v4f f[4], s;
            for (int c = 0; c < 4; c++) f[c] = vcvt_f32_f16(
                hi ? vget_high_f16(v[c]) : vget_low_f16(v[c]));
            v4f md = f[0] - f[1], md2 = md * md;
            v4f cn = vc2 + f2 * (f[2] - f[0] * f[1]);
            v4f dv = f[3] - md2, cd = cn + dv;
            if (!sc->last) s = D32(1) - dv * vrecpeq_f32(vmaxq_f32(cd, vc2));
            else {
                v4f hf = D32(11.09811033f);
                v4f ln = D32(0.049267560f) + f2 * ((f[0] + hf) * (f[1] + hf));
                s = (ln * cn) / ((ln + md2) * cd);
            }
            if (rem < 8) s = vbslq_f32(vcltq_u32(vld1q_u32(i32 + hi * 4),
                vdupq_n_u32((uint32_t)rem)), s, D32(0));
            acc += s;
        }
    }
    sc->sum += (double)vaddvq_f32(acc);
}

static void downsample_row(const pix_t *restrict r0, const pix_t *restrict r1,
                           pix_t *restrict dst, int ow, int os) {
    for (int x = 0; x < os; x += 8) {
        v8h s0 = LD16(r0 + x * 2) + LD16(r1 + x * 2);
        v8h s1 = LD16(r0 + x * 2 + 8) + LD16(r1 + x * 2 + 8);
        ST16(dst + x, vpaddq_f16(s0, s1) * D16(0.25f));
    }
    pad_row(dst, ow);
}
#else
static const float HK[2][5] = {
    { 0.002029699f, 0.001625256f, 0.000834434f, 0.000274690f, 0.000057979f },
    { 0.009915857f, 0.007940000f, 0.004076531f, 0.001341965f, 0.0f }
};
static const float VK[2][5] = {
    { 35.00726385f, 28.03162553f, 14.39191644f, 4.737718006f, 1.0f },
    { 7.389056107f, 5.916690402f, 3.037728961f, 1.0f, 0.0f }
};
static inline void pad_row(pix_t *r, int w) {
#if FM_AVX2
    fm_vf vl = FM_SET(r[0]), vr = FM_SET(r[w - 1]);
    FM_ST(r - 8, vl); FM_ST(r + w, vr); FM_ST(r + w + 8, vr);
#else
    for (int x = -8; x < 0; x++) r[x] = r[0];
    for (int x = 0; x < 16; x++) r[w + x] = r[w - 1];
#endif
}
static bool luma_row_f32(const FmetricsImg *img, size_t y, pix_t *dst) {
    const uint8_t *fr = (const uint8_t *)img->data + y * img->stride;
    for (size_t x = 0; x < img->width; x++)
        if (!f32_luma_px(fr + x * 12, dst + x)) return false;
    return true;
}
#if FM_X86
#define FINLINE static inline __attribute__((always_inline))
FINLINE fm_vf hblur_l(const float *p, fm_vf c, const fm_vf k[5], bool t7) {
    fm_vf o = FM_MUL(c, k[0]);
    o = FM_FMA(o, FM_ADD(FM_LD(p - 1), FM_LD(p + 1)), k[1]);
    o = FM_FMA(o, FM_ADD(FM_LD(p - 2), FM_LD(p + 2)), k[2]);
    o = FM_FMA(o, FM_ADD(FM_LD(p - 3), FM_LD(p + 3)), k[3]);
    return t7 ? o : FM_FMA(o, FM_ADD(FM_LD(p - 4), FM_LD(p + 4)), k[4]);
}
#if FM_AVX2
#define ALN(a, b, n) _mm256_castsi256_ps(_mm256_alignr_epi8( \
    _mm256_castps_si256(a), _mm256_castps_si256(b), (n)))
FINLINE fm_vf hblur_v(fm_vf lo, fm_vf c, fm_vf hi, const fm_vf k[5], bool t7) {
    fm_vf o = FM_MUL(c, k[0]);
    o = FM_FMA(o, FM_ADD(ALN(c, lo, 12), ALN(hi, c, 4)), k[1]);
    o = FM_FMA(o, FM_ADD(ALN(c, lo, 8), ALN(hi, c, 8)), k[2]);
    o = FM_FMA(o, FM_ADD(ALN(c, lo, 4), ALN(hi, c, 12)), k[3]);
    return t7 ? o : FM_FMA(o, FM_ADD(lo, hi), k[4]);
}
#undef ALN
#else
FINLINE fm_vf hblur_v(fm_vf m, fm_vf c, fm_vf n, const fm_vf k[5], bool t7) {
    fm_vf m2 = _mm_shuffle_ps(m, c, 0x4e);
    fm_vf p2 = _mm_shuffle_ps(c, n, 0x4e);
    fm_vf m1 = _mm_shuffle_ps(m2, c, 0x99);
    fm_vf p1 = _mm_shuffle_ps(c, p2, 0x99);
    fm_vf m3 = _mm_shuffle_ps(m, m2, 0x99);
    fm_vf p3 = _mm_shuffle_ps(p2, n, 0x99);
    fm_vf o = FM_MUL(c, k[0]);
    o = FM_FMA(o, FM_ADD(m1, p1), k[1]);
    o = FM_FMA(o, FM_ADD(m2, p2), k[2]);
    o = FM_FMA(o, FM_ADD(m3, p3), k[3]);
    return t7 ? o : FM_FMA(o, FM_ADD(m, n), k[4]);
}
#endif
FINLINE void hblur4_core(const float *restrict a, const float *restrict b,
                         float *restrict dst, int s, bool t7) {
    fm_vf k[5];
    for (int i = 0; i < 5; i++) k[i] = FM_SET(HK[t7][i]);
    float *d0p = dst, *d1p = dst + s, *d2p = dst + 2 * s, *d3p = dst + 3 * s;
    fm_vf a0 = FM_LD(a - FM_VW), a1 = FM_LD(a);
    fm_vf b0 = FM_LD(b - FM_VW), b1 = FM_LD(b);
    fm_vf c0 = FM_MUL(a0, b0), c1 = FM_MUL(a1, b1);
    fm_vf t0 = FM_SUB(a0, b0), t1 = FM_SUB(a1, b1);
    fm_vf d0 = FM_MUL(t0, t0), d1 = FM_MUL(t1, t1);
#if FM_AVX2
    fm_vf clo = _mm256_permute2f128_ps(c0, c1, 0x21);
    fm_vf dlo = _mm256_permute2f128_ps(d0, d1, 0x21);
#endif
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (int x = 0; x < s; x += FM_VW) {
        fm_vf an = FM_LD(a + x + FM_VW), bn = FM_LD(b + x + FM_VW);
        fm_vf cn = FM_MUL(an, bn), df = FM_SUB(an, bn), dn = FM_MUL(df, df);
        FM_ST(d0p + x, hblur_l(a + x, a1, k, t7));
        FM_ST(d1p + x, hblur_l(b + x, b1, k, t7));
#if FM_AVX2
        fm_vf chi = _mm256_permute2f128_ps(c1, cn, 0x21);
        fm_vf dhi = _mm256_permute2f128_ps(d1, dn, 0x21);
        FM_ST(d2p + x, hblur_v(clo, c1, chi, k, t7));
        FM_ST(d3p + x, hblur_v(dlo, d1, dhi, k, t7));
        clo = chi; dlo = dhi;
#else
        FM_ST(d2p + x, hblur_v(c0, c1, cn, k, t7));
        FM_ST(d3p + x, hblur_v(d0, d1, dn, k, t7));
        c0 = c1; d0 = d1;
#endif
        a1 = an; b1 = bn; c1 = cn; d1 = dn;
    }
}
static __attribute__((noinline)) void hblur4_7(
    const float *restrict a, const float *restrict b, float *restrict d, int s)
{ hblur4_core(a, b, d, s, true); }
static __attribute__((noinline)) void hblur4_9(
    const float *restrict a, const float *restrict b, float *restrict d, int s)
{ hblur4_core(a, b, d, s, false); }

#define V4S(o, k) o = FM_FMA(o, t, k)
FINLINE void vblur4_ch7(const float *const *r, size_t off,
                        const fm_vf kv[3], fm_vf out[4]) {
    fm_vf o0, o1, o2, o3, t;
    o0 = FM_LD(r[0] + off);
    t = FM_LD(r[1] + off); V4S(o0, kv[2]); o1 = t;
    t = FM_LD(r[2] + off); V4S(o0, kv[1]); V4S(o1, kv[2]); o2 = t;
    t = FM_LD(r[3] + off); V4S(o0, kv[0]); V4S(o1, kv[1]);
    V4S(o2, kv[2]); o3 = t;
    t = FM_LD(r[4] + off); V4S(o0, kv[1]); V4S(o1, kv[0]);
    V4S(o2, kv[1]); V4S(o3, kv[2]);
    t = FM_LD(r[5] + off); V4S(o0, kv[2]); V4S(o1, kv[1]);
    V4S(o2, kv[0]); V4S(o3, kv[1]);
    t = FM_LD(r[6] + off); o0 = FM_ADD(o0, t); V4S(o1, kv[2]);
    V4S(o2, kv[1]); V4S(o3, kv[0]);
    t = FM_LD(r[7] + off); o1 = FM_ADD(o1, t); V4S(o2, kv[2]); V4S(o3, kv[1]);
    t = FM_LD(r[8] + off); o2 = FM_ADD(o2, t); V4S(o3, kv[2]);
    t = FM_LD(r[9] + off); o3 = FM_ADD(o3, t);
    out[0] = o0; out[1] = o1; out[2] = o2; out[3] = o3;
}
#undef V4S
static __attribute__((noinline)) double vblur4_7(const float *const r[10],
                                                 int wn, int s) {
    fm_vf kv[3], vc2 = FM_SET(0.0009f), v2 = FM_SET(2.0f);
    for (int k = 0; k < 3; k++) kv[k] = FM_SET(VK[1][k]);
    const float *restrict p0 = r[0], *restrict p1 = r[1], *restrict p2 = r[2];
    const float *restrict p3 = r[3], *restrict p4 = r[4], *restrict p5 = r[5];
    const float *restrict p6 = r[6], *restrict p7 = r[7], *restrict p8 = r[8];
    const float *restrict p9 = r[9];
    const float *rp[10] = {p0, p1, p2, p3, p4, p5, p6, p7, p8, p9};
    double total = 0.0;
    alignas(32) float b1[4][64], b2[4][64];
    for (int xb = 0; xb < wn; xb += 64) {
        const int tw = imin(64, wn - xb);
        fm_vf a0 = FM_ZERO(), a1 = FM_ZERO();
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf m1[4], m2[4];
            vblur4_ch7(rp, (size_t)(xb + x), kv, m1);
            vblur4_ch7(rp, (size_t)s + xb + x, kv, m2);
            for (int j = 0; j < 4; j++) {
                fm_vf md = FM_SUB(m1[j], m2[j]);
                FM_ST(b1[j] + x, FM_MUL(m1[j], m2[j]));
                FM_ST(b2[j] + x, FM_MUL(md, md));
            }
        }
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf cr[4];
            vblur4_ch7(rp, (size_t)2 * s + xb + x, kv, cr);
            for (int j = 0; j < 4; j++)
                FM_ST(b1[j] + x, FM_FMA(vc2, v2,
                                        FM_SUB(cr[j], FM_LD(b1[j] + x))));
        }
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf d2[4];
            vblur4_ch7(rp, (size_t)3 * s + xb + x, kv, d2);
            for (int j = 0; j < 4; j++) {
                fm_vf dv = FM_SUB(d2[j], FM_LD(b2[j] + x));
                fm_vf cd = FM_MAX(FM_ADD(FM_LD(b1[j] + x), dv), vc2);
                if (j & 1) a1 = FM_FMA(a1, dv, FM_RCP0(cd));
                else a0 = FM_FMA(a0, dv, FM_RCP0(cd));
            }
        }
        total += (double)fm_hsum(FM_ADD(a0, a1));
    }
    return total;
}

static void vblur(Scale *sc, int oy, int ny) {
    const float *rr[12];
    for (int k = 0; k < ny + 8; k++) rr[k] = ring_row(sc, oy + k - 4);
    const int s = sc->s;
    int x0 = 0;
    if (ny == 4 && sc->fast7) {
        const int wn = sc->w & ~(FM_VW - 1);
        sc->sum += (double)(wn * 4) - vblur4_7(rr + 1, wn, s);
        if ((x0 = wn) == sc->w) return;
    }
    const float *vk = VK[sc->fast7];
    const int rad = sc->fast7 ? 3 : 4;
    double sum = 0.0;
    for (int i = 0; i < ny; i++) {
        int x = x0;
        if (sc->last) {
            fm_vf kv[5], acc = FM_ZERO(), vc1 = FM_SET(0.0001f);
            fm_vf vc2 = FM_SET(0.0009f), v2 = FM_SET(2.0f);
            for (int k = 0; k < 5; k++) kv[k] = FM_SET(vk[k]);
            for (; x + FM_VW <= sc->w; x += FM_VW) {
                fm_vf v[4];
                for (int c = 0; c < 4; c++) {
                    const size_t co = (size_t)c * s + x;
                    fm_vf sv = FM_MUL(FM_LD(rr[i + 4] + co), kv[0]);
                    for (int k = 1; k <= 4; k++)
                        sv = FM_FMA(sv, FM_ADD(FM_LD(rr[i + 4 - k] + co),
                                               FM_LD(rr[i + 4 + k] + co)),
                                    kv[k]);
                    v[c] = sv;
                }
                fm_vf m12 = FM_MUL(v[0], v[1]), md = FM_SUB(v[0], v[1]);
                fm_vf md2 = FM_MUL(md, md);
                fm_vf cn = FM_FMA(vc2, v2, FM_SUB(v[2], m12));
                fm_vf cd = FM_ADD(cn, FM_SUB(v[3], md2));
                fm_vf ln = FM_FMA(vc1, v2, m12);
                acc = FM_ADD(acc, FM_DIV(FM_MUL(ln, cn),
                                         FM_MUL(FM_ADD(ln, md2), cd)));
            }
            sum += (double)fm_hsum(acc);
        }
        for (; x < sc->w; x++) {
            float v[4];
            for (int c = 0; c < 4; c++) {
                const size_t co = (size_t)c * s + x;
                float sv = rr[i + 4][co] * vk[0];
                for (int k = 1; k <= rad; k++)
                    sv += (rr[i + 4 - k][co] + rr[i + 4 + k][co]) * vk[k];
                v[c] = sv;
            }
            const float m12 = v[0] * v[1], md = v[0] - v[1], md2 = md * md;
            const float cn = 2.0f * (v[2] - m12) + 0.0009f;
            const float cd = cn + (v[3] - md2), ln = 2.0f * m12 + 0.0001f;
            sum += sc->last ? (ln * cn) / ((ln + md2) * cd) : cn / cd;
        }
    }
    sc->sum += sum;
}
static void downsample_row(const float *restrict r0, const float *restrict r1,
                           float *restrict dst, int ow, int os) {
    (void)os;
    int x = 0;
#if FM_AVX2
    const __m256 q = _mm256_set1_ps(0.25f);
    for (; x + 8 <= ow; x += 8) {
        __m256 a = _mm256_add_ps(_mm256_loadu_ps(r0 + x * 2),
                                 _mm256_loadu_ps(r1 + x * 2));
        __m256 b = _mm256_add_ps(_mm256_loadu_ps(r0 + x * 2 + 8),
                                 _mm256_loadu_ps(r1 + x * 2 + 8));
        __m256 h = _mm256_hadd_ps(a, b);
        _mm256_storeu_ps(dst + x, _mm256_mul_ps(
            _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(h), 0xd8)),
            q));
    }
#else
    const __m128 q = _mm_set1_ps(0.25f);
    for (; x + 4 <= ow; x += 4) {
        __m128 a = _mm_add_ps(_mm_loadu_ps(r0 + x * 2),
                              _mm_loadu_ps(r1 + x * 2));
        __m128 b = _mm_add_ps(_mm_loadu_ps(r0 + x * 2 + 4),
                              _mm_loadu_ps(r1 + x * 2 + 4));
        _mm_storeu_ps(dst + x, _mm_mul_ps(
            _mm_add_ps(_mm_shuffle_ps(a, b, 0x88),
                       _mm_shuffle_ps(a, b, 0xdd)), q));
    }
#endif
    for (; x < ow; x++) dst[x] = (r0[x * 2] + r0[x * 2 + 1] +
        r1[x * 2] + r1[x * 2 + 1]) * 0.25f;
    pad_row(dst, ow);
}
#else
static void hblur4_9(const float *restrict a, const float *restrict b,
                     float *restrict dst, int s) {
    for (int x = 0; x < s; x++) {
        float v[4] = { 0, 0, 0, 0 };
        for (int i = -4; i <= 4; i++) {
            const float k = HK[0][i < 0 ? -i : i];
            const float ax = a[x + i], bx = b[x + i], d = ax - bx;
            v[0] += k * ax; v[1] += k * bx;
            v[2] += k * ax * bx; v[3] += k * d * d;
        }
        for (int c = 0; c < 4; c++) dst[c * s + x] = v[c];
    }
}
static inline float vertical(const float *const *r, int x) {
    return VK[0][0] * r[4][x] + VK[0][1] * (r[3][x] + r[5][x]) +
           VK[0][2] * (r[2][x] + r[6][x]) + VK[0][3] * (r[1][x] + r[7][x]) +
           VK[0][4] * (r[0][x] + r[8][x]);
}
static void vblur(Scale *sc, int oy, int ny) {
    const float *rr[12];
    for (int k = 0; k < ny + 8; k++) rr[k] = ring_row(sc, oy + k - 4);
    double sum = 0.0;
    for (int i = 0; i < ny; i++) {
        for (int x = 0; x < sc->w; x++) {
            const float *const *r = rr + i;
            const int s = sc->s;
            float v[4] = {vertical(r, x), vertical(r, x + s),
                          vertical(r, x + 2 * s), vertical(r, x + 3 * s)};
            const float m12 = v[0] * v[1], md = v[0] - v[1], md2 = md * md;
            const float cn = 2.0f * (v[2] - m12) + 0.0009f;
            const float cd = cn + (v[3] - md2), ln = 2 * m12 + 0.0001f;
            sum += sc->last ? (ln * cn) / ((ln + md2) * cd) : cn / cd;
        }
    }
    sc->sum += sum;
}
static void downsample_row(const float *restrict r0, const float *restrict r1,
                           float *restrict dst, int ow, int os) {
    (void)os;
    for (int x = 0; x < ow; x++) dst[x] = (r0[x * 2] + r0[x * 2 + 1] +
        r1[x * 2] + r1[x * 2 + 1]) * 0.25f;
    pad_row(dst, ow);
}
#endif
#endif

static void push_scale(Scale *sc) {
    const int y = sc->y, cur = y & 1;
    pix_t *dst = ring_row(sc, y);
#if USE_FP16_NEON || FM_X86
    if (sc->fast7) hblur4_7(sc->row[0][cur], sc->row[1][cur], dst, sc->s);
    else
#endif
    hblur4_9(sc->row[0][cur], sc->row[1][cur], dst, sc->s);
    if (sc->next && ((y & 1) || y == sc->h - 1)) {
        Scale *nx = sc->next;
        for (int k = 0; k < 2; k++) downsample_row(sc->row[k][0],
            sc->row[k][cur], nx->row[k][nx->y & 1], nx->w, nx->s);
        push_scale(nx);
    }
    const int lim = ++sc->y == sc->h ? sc->h : y - 3;
    while (sc->oy + 4 <= lim) { vblur(sc, sc->oy, 4); sc->oy += 4; }
    if (sc->y == sc->h && sc->oy < sc->h) vblur(sc, sc->oy, sc->h - sc->oy);
}

FmetricsErr fmetrics_msssim_cmp(FmetricsWorkspace *const ws,
    const FmetricsImg *const ref, const FmetricsImg *const dst,
    double *const res) {
    if (!res || !ref || !dst || !ref->data || !dst->data)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    const FmetricsImg *im[2] = { ref, dst };
    for (int i = 0; i < 2; i++) {
        FmetricsErr err = fmetrics_rgb_layout(im[i]);
        if (err) return err;
    }
    if (ref->width != dst->width || ref->height != dst->height)
        return FMETRICS_ERR_DIMENSION_MISMATCH;
    if (ref->width < 8 || ref->height < 8)
        return FMETRICS_ERR_IWSSIM_IMG_TOO_SMALL;
    const bool hdr = ref->hdr || dst->hdr;
    if (!ws || (hdr && (fmetrics_validate_rgb(ref) != FMETRICS_OK ||
                        fmetrics_validate_rgb(dst) != FMETRICS_OK)))
        return FMETRICS_ERR_INVALID_ARGUMENT;
    if (fmetrics_same_pixels(ref, dst)) {
        if (!hdr && fmetrics_validate_rgb(ref) != FMETRICS_OK)
            return FMETRICS_ERR_INVALID_ARGUMENT;
        *res = 1;
        return FMETRICS_OK;
    }
    if ((size_t)ref->width > (SIZE_MAX - 16384) / 512)
        return FMETRICS_ERR_OUT_OF_MEMORY;
    Scale sc[5] = {0};
    int sw = (int)ref->width, sh = (int)ref->height, n = 0;
    size_t sz = 4160;
    do {
        const int s = (sw + ALIGN_W - 1) & ~(ALIGN_W - 1);
        const bool last = n == 4 || sw / 2 < 8 || sh / 2 < 8;
        sc[n] = (Scale){ .w = sw, .h = sh, .s = s, .last = last,
            .fast7 = (USE_FP16_NEON ? !n : true) && !last };
        sz += ((size_t)(RING_H + 1) * (size_t)s + 24) * 4 * sizeof(pix_t) + 320;
        sw = (sw + 1) >> 1; sh = (sh + 1) >> 1;
    } while (!sc[n++].last);
#if USE_FP16_NEON
    const size_t fsz = (size_t)(sc[0].s + 16) * sizeof(float);
    float *ftmp;
    if (!workspace_reserve(ws, sz + fsz) ||
        !(ftmp = scratch_alloc(&ws->scratch, fsz)))
#else
    if (!workspace_reserve(ws, sz))
#endif
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int j = 0; j < n; j++) {
        const size_t s = (size_t)sc[j].s;
        if (!(sc[j].ring = scratch_alloc(&ws->scratch,
            ((RING_H + 1) * s + 24) * 4 * sizeof(pix_t))))
            return FMETRICS_ERR_OUT_OF_MEMORY;
        pix_t *rbuf = sc[j].ring + RING_H * s * 4 + 8;
        for (int p = 0; p < 4; p++)
            sc[j].row[p >> 1][p & 1] = rbuf + (size_t)p * (s + 24);
        if (j) sc[j - 1].next = &sc[j];
    }
    for (uint32_t y = 0; y < ref->height; y++) {
        pix_t *out[2] = { sc[0].row[0][y & 1], sc[0].row[1][y & 1] };
#if USE_FP16_NEON
        if (!hdr && !fmetrics_is_linear(ref) && !fmetrics_is_linear(dst))
            luma_pair_u8(im, y, out);
        else
#endif
        for (int i = 0; i < 2; i++) {
            if (!hdr && fmetrics_is_linear(im[i])) {
                if (!luma_row_f32(im[i], y, out[i]))
                    return FMETRICS_ERR_INVALID_ARGUMENT;
            }
#if !USE_FP16_NEON
            else fmetrics_luma_row(im[i], y, out[i], 1.0f / 255.0f, hdr);
#else
            else {
                fmetrics_luma_row(im[i], y, ftmp, 1.0f / 255.0f, hdr);
                for (size_t x = 0; x < im[i]->width; x++)
                    out[i][x] = (pix_t)(ftmp[x] - LUMA_BIAS);
            }
#endif
        }
        for (int i = 0; i < 2; i++) pad_row(out[i], sc[0].w);
        push_scale(&sc[0]);
    }
    static const double W[5] = { 0.0448, 0.2856, 0.3001, 0.2363, 0.1333 };
    double ls = 0.0, ws_sum = 0.0;
    for (int j = 0; j < n; j++) {
        if (!fmetrics_finite(sc[j].sum)) return FMETRICS_ERR_INVALID_ARGUMENT;
        ls += W[j] * log(fmax(1e-10, sc[j].sum / ((double)sc[j].w * sc[j].h)));
        ws_sum += W[j];
    }
    *res = fclip(exp(ls / ws_sum), 0.0, 1.0);
    return FMETRICS_OK;
}
