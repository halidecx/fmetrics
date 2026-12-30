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
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../fmetrics.h"
#include "internal.h"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define IW_FP16 1
#define IWSSIM_TILE_W 192
#define IWSSIM_STRIDE 208
typedef float16_t iw_band_t, f16;
typedef float16x8_t f16x8;
typedef float32x4_t f32x4;
typedef int16x8_t s16x8;
typedef uint16x8_t u16x8;
#define IW_PUT_L(v) ((f16)((v) * 0.0625f))
#else
#define IW_FP16 0
#define IWSSIM_TILE_W 128
#define IWSSIM_STRIDE 144
typedef float iw_band_t;
#define IW_PUT_L(v) (v)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define IW_NOINLINE __attribute__((noinline))
#define IW_AINLINE __attribute__((always_inline))
#else
#define IW_NOINLINE
#define IW_AINLINE
#endif

typedef struct {
    iw_band_t *h[IWSSIM_NSCALES - 1];
    int w[IWSSIM_NSCALES], hgt[IWSSIM_NSCALES];
    ImageD coarsest;
} Pyr;

static void band_dimensions(int w, int h, int bw[5], int bh[5]) {
    for (int s = 0; s < 5; s++, w = (w + 1) >> 1, h = (h + 1) >> 1)
        bw[s] = w, bh[s] = h;
}

static inline size_t reflect_index(int p, int n) {
    if (n <= 1) return 0;
    while (p < 0 || p >= n) p = p < 0 ? -p : 2 * n - p - 2;
    return (size_t)p;
}

static inline int burt_sy(int el, int h, size_t sy[5]) {
    int m = 0;
    for (int k = 0; k < 5; k++)
        m = imax(m, (int)(sy[k] = reflect_index(2 * el + k - 2, h)));
    return m;
}

static inline void enlarge2_t1_coeff(int sn, int t1, int ti, Enlarge2Coeff *c) {
    float p = ((float)ti + 0.5f) * (float)sn / (float)t1 - 0.5f;
    int p0 = (int)floorf(p);
    c->w = p - (float)p0;
    c->i0 = iclip(p0, 0, sn - 1); c->i1 = iclip(p0 + 1, 0, sn - 1);
}

static inline void ls_px(float sx, float sy, float sxy, float sx2, float sy2,
                         float tol, float *go, float *vo) {
    float mx = sx * INV9, my = sy * INV9, cov = sxy * INV9 - mx * my;
    float ssx = fmaxf(0, sx2 * INV9 - mx * mx);
    float ssy = fmaxf(0, sy2 * INV9 - my * my);
    float g = cov / (ssx + tol), vv = fmaxf(0, ssy - g * cov);
    if (ssx < tol) g = 0, vv = ssy;
    if (ssy < tol) g = 0, vv = 0;
    *go = g; *vo = vv;
}

static inline IW_AINLINE float ss_quad(const float v[10],
                                       const float *restrict mp, int nf) {
    float ss = 0;
#if defined(__clang__) && !IW_FP16
#pragma clang loop unroll(full)
#endif
    for (int i = 0, k = 0; i < nf; i++) {
        float t = mp[k++] * v[i];
        for (int j = i + 1; j < nf; j++, k++) t += mp[k] * v[j];
        ss += v[i] * t;
    }
    return fmaxf(0, ss);
}

static inline void iw_combine_px(double g, double vv, double ss, double cs,
                                 int nf, const float *restrict ev,
                                 double acc[3]) {
    double A = (vv + (1 + g * g) * SIGMA_NSQ) * ss * INV_SIGMA_NSQ_SQ;
    double base = 1 + vv / SIGMA_NSQ, prod = 1;
    for (int i = 0; i < nf; i++) prod *= base + A * ev[i];
    float infow = prod > 0 ? flog2(prod) : 0, iw = infow < TOL ? 0 : infow;
    acc[0] += cs * iw; acc[1] += iw; acc[2] += cs;
}

static void row_prods(const float *restrict r, const float *restrict d,
                      float *restrict rd, float *restrict r2,
                      float *restrict d2, int w) {
    for (int x = 0; x < w; x++)
        rd[x] = r[x] * d[x], r2[x] = r[x] * r[x], d2[x] = d[x] * d[x];
}

static void gauss11_hblur_f32(const float *restrict s, int tw,
                              float *restrict gd, float *restrict ld,
                              const float *restrict k, bool do_ls) {
    for (int x = 0; x < tw; x++) {
        float s46 = s[x + 4] + s[x + 6];
        if (ld) ld[x] = s46 + s[x + 5];
        gd[x] = k[5] * s[x + 5] + k[4] * s46 + k[3] * (s[x + 3] + s[x + 7]) +
                k[2] * (s[x + 2] + s[x + 8]) + k[1] * (s[x + 1] + s[x + 9]) +
                k[0] * (s[x] + s[x + 10]);
    }
}

static void gauss11_vblur1_f32(float *const ring[16], int y0, float *restrict d,
                               int n, const float *restrict k) {
    const float *r[11];
    for (int i = 0; i < 11; i++) r[i] = ring[(y0 + i) & 15];
    for (int x = 0; x < n; x++)
        d[x] = k[5] * r[5][x] + k[4] * (r[4][x] + r[6][x]) +
               k[3] * (r[3][x] + r[7][x]) + k[2] * (r[2][x] + r[8][x]) +
               k[1] * (r[1][x] + r[9][x]) + k[0] * (r[0][x] + r[10][x]);
}

static IW_NOINLINE bool reduce_and_laplacian_f32(
    const FmetricsImg *img, bool hdr, const float *g_in, int w, int h,
    iw_band_t *l_out, float *g_out, int ow, int oh, ScratchBuffer *scratch) {
    ScratchMark mark = scratch_mark(scratch);
    float *p = scratch_alloc(
        scratch, (5 * (size_t)ow + (img ? 11 : 3) * (size_t)w) * 4);
    if (!p) return false;
    float *rr[5], *er[3], *gr[8];
    for (int i = 0; i < 5; i++, p += ow) rr[i] = p;
    for (int i = 0; i < 3; i++, p += w) er[i] = p;
    for (int i = 0; img && i < 8; i++, p += w) gr[i] = p;
    const float *K = BURT_KRNL;
    for (int j = 0, gl = 0, el = 0; j < oh; j++) {
        size_t sp = reflect_index(j - 1, oh), sn = reflect_index(j + 1, oh);
        for (int me = imax(imax((int)sp, j), (int)sn); el <= me; el++) {
            size_t sy[5];
            for (int ms = burt_sy(el, h, sy); gl <= ms; gl++) {
                const float *sr = img ? gr[gl & 7] : g_in + (size_t)gl * w;
                if (img) fmetrics_luma_row(img, (size_t)gl, gr[gl & 7], 1, hdr);
                for (int x = 0; x < ow; x++) {
                    float s = 0;
                    for (int k = 0; k < 5; k++)
                        s += K[k] * sr[reflect_index(2 * x - 2 + k, w)];
                    rr[gl % 5][x] = s;
                }
            }
            float *dr = g_out + (size_t)el * (size_t)ow, *eh = er[el % 3];
            for (int x = 0; x < ow; x++)
                dr[x] = K[2] * rr[sy[2] % 5][x] +
                        K[1] * (rr[sy[1] % 5][x] + rr[sy[3] % 5][x]) +
                        K[0] * (rr[sy[0] % 5][x] + rr[sy[4] % 5][x]);
            eh[0] = K[2] * dr[0] + 2 * K[0] * dr[1];
            eh[1] = K[1] * (dr[0] + dr[1]);
            for (int x = 1; x < ow - 1; x++) {
                eh[2 * x] = K[2] * dr[x] + K[0] * (dr[x - 1] + dr[x + 1]);
                eh[2 * x + 1] = K[1] * (dr[x] + dr[x + 1]);
            }
            eh[2 * ow - 2] = K[2] * dr[ow - 1] + 2 * K[0] * dr[ow - 2];
            if (w == 2 * ow) eh[w - 1] = K[1] * (dr[ow - 1] + dr[ow - 2]);
        }
        int y0 = 2 * j;
        const float *ep = er[sp % 3], *ec = er[j % 3], *en = er[sn % 3];
        const float *s0 = img ? gr[y0 & 7] : g_in + (size_t)y0 * (size_t)w;
        const float *s1 = img ? gr[(y0 + 1) & 7] : s0 + w;
        iw_band_t *d0 = l_out + (size_t)y0 * (size_t)w;
        for (int x = 0; x < w; x++)
            d0[x] = IW_PUT_L(s0[x] - (K[2] * ec[x] + K[0] * (ep[x] + en[x])));
        for (int x = 0; y0 + 1 < h && x < w; x++)
            d0[w + x] = IW_PUT_L(s1[x] - K[1] * (ec[x] + en[x]));
    }
    scratch_reset(scratch, mark);
    return true;
}

static void compute_ev_mp(double a[10][10], int nf, float ev[12],
                          float mp[56]) {
    double v[10][10] = {0}, il[10] = {0}, sa = 0, sp = 0;
    for (int i = 0; i < nf; i++) v[i][i] = 1;
    for (int it = 0; it < 80; it++) {
        int p = 0, q = 1;
        double mx = 0;
        for (int r = 0; r < nf; r++)
            for (int c = r + 1; c < nf; c++)
                if (fabs(a[r][c]) > mx) mx = fabs(a[r][c]), p = r, q = c;
        if (mx < 1e-12) break;
        double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        double tau = (aqq - app) / (2 * apq);
        double t = copysign(1 / (fabs(tau) + sqrt(1 + tau * tau)), tau);
        double c = 1 / sqrt(1 + t * t), s = t * c;
        for (int k = 0; k < nf; k++) {
            if (k != p && k != q) {
                double kp = a[k][p], kq = a[k][q];
                a[k][p] = a[p][k] = c * kp - s * kq;
                a[k][q] = a[q][k] = s * kp + c * kq;
            }
            double vp = v[k][p], vq = v[k][q];
            v[k][p] = c * vp - s * vq; v[k][q] = s * vp + c * vq;
        }
        a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
        a[p][q] = a[q][p] = 0;
    }
    float sv[10];
    for (int i = 0; i < nf; i++) {
        sv[i] = (float)fmax(0, a[i][i]); sa += a[i][i];
        if (a[i][i] > 0) sp += a[i][i];
    }
    for (int i = 0; i < nf; i++)
        for (int j = i + 1; j < nf; j++)
            if (sv[j] < sv[i]) { float t = sv[i]; sv[i] = sv[j]; sv[j] = t; }
    for (int lo = 0, hi = nf - 1, o = 0; lo <= hi; ) {
        ev[o++] = sv[lo++];
        if (lo <= hi) ev[o++] = sv[hi--];
    }
    double es = sp > 0 ? sa / sp : 0;
    for (int c = 0; c < nf; c++)
        il[c] = a[c][c] * es > 1e-12 ? 1 / (a[c][c] * es) : 0;
    for (int r = 0, mi = 0; r < nf; r++)
        for (int c = r; c < nf; c++) {
            double s = 0;
            for (int k = 0; k < nf; k++) s += v[r][k] * v[c][k] * il[k];
            mp[mi++] = (float)((r == c ? 1 : 2) * s / nf);
        }
}

static bool score_scale_coarsest(const ImageD *ref, const ImageD *dis,
                                 const float k[12], double *out_wmcs,
                                 ScratchBuffer *scratch) {
    int w = ref->width, h = ref->height, ow = w - 10, oh = h - 10;
    ScratchMark mark = scratch_mark(scratch);
    float *p = scratch_alloc(scratch, (85 * (size_t)ow + 3 * (size_t)w) * 4);
    if (!p) return false;
    float *gh[5][16], *vo[5];
    for (int c = 0; c < 5; c++)
        for (int r = 0; r < 16; r++, p += ow) gh[c][r] = p;
    for (int c = 0; c < 5; c++, p += ow) vo[c] = p;
    float *rd = p, *r2 = rd + w, *d2 = r2 + w;
    double sum = 0;
    for (int yr = 0; yr < h; yr++) {
        const float *rr = ref->data + (size_t)yr * w;
        const float *dr = dis->data + (size_t)yr * w;
        const float *src[5] = {rr, dr, rd, r2, d2};
        row_prods(rr, dr, rd, r2, d2, w);
        for (int c = 0; c < 5; c++)
            gauss11_hblur_f32(src[c], ow, gh[c][yr & 15], NULL, k, false);
        if (yr < 10) continue;
        for (int c = 0; c < 5; c++)
            gauss11_vblur1_f32(gh[c], yr - 10, vo[c], ow, k);
        for (int x = 0; x < ow; x++) {
            float u1 = vo[0][x], u2 = vo[1][x];
            sum += (double)((2 * (vo[2][x] - u1 * u2) + C2) /
                            (fmaxf(0, vo[3][x] - u1 * u1) +
                             fmaxf(0, vo[4][x] - u2 * u2) + C2)) *
                   (double)((2 * u1 * u2 + C1) / (u1 * u1 + u2 * u2 + C1));
        }
    }
    *out_wmcs = sum / ((double)ow * oh);
    scratch_reset(scratch, mark);
    return true;
}

#if IW_FP16
static inline IW_AINLINE f16x8 fma_l16(f16x8 a, f16x8 b, f16x8 m, int l) {
#define F(k) case k: return vfmaq_laneq_f16(a, b, m, k)
    switch (l) {
    F(0); F(1); F(2); F(3); F(4); F(5); F(6);
    default: return vfmaq_laneq_f16(a, b, m, 7);
    }
#undef F
}

static inline f16x8 iw_lin_srgb8_unit_f16(f16x8 a) {
#define D(v) vdupq_n_f16((f16)(v))
    f16x8 t = vsqrtq_f16(vsqrtq_f16(a));
    f16x8 h = vfmaq_f16(D(0.2727522f), t, D(-0.0627590f));
    h = vfmaq_f16(D(-0.5575556f), t, h); h = vfmaq_f16(D(1.2442140f), t, h);
    h = vfmaq_f16(D(0.1649740f), t, h); h = vfmaq_f16(D(-0.0616297f), t, h);
    return vbslq_f16(vcleq_f16(a, D(0.0031308f)), vmulq_f16(a, D(12.92f)), h);
#undef D
}

static bool iw_luma_row_f32_s16(const FmetricsImg *img, size_t y,
                                int16_t *restrict dst) {
    size_t w = img->width, x = 0;
    const uint8_t *fr = (const uint8_t *)img->data + y * img->stride;
    f16x8 vr = vdupq_n_f16((f16)38.1225f), vg = vdupq_n_f16((f16)74.8425f);
    f16x8 vb = vdupq_n_f16((f16)14.535f), rnd = vdupq_n_f16((f16)(1.0f / 512));
    f16x8 mn = vdupq_n_f16(0), mx = vdupq_n_f16(1);
    for (; x + 8 <= w; x += 8) {
        float32x4x3_t a = fmetrics_load4(fr + x * 12);
        float32x4x3_t b = fmetrics_load4(fr + x * 12 + 48);
        f16x8 c[3];
        for (int i = 0; i < 3; i++)
            c[i] = vcombine_f16(vcvt_f16_f32(a.val[i]), vcvt_f16_f32(b.val[i]));
        mn = vminq_f16(mn, vminq_f16(c[0], vminq_f16(c[1], c[2])));
        mx = vmaxq_f16(mx, vmaxq_f16(c[0], vmaxq_f16(c[1], c[2])));
        f16x8 l = vfmaq_f16(vfmaq_f16(rnd, vr, iw_lin_srgb8_unit_f16(c[0])), vg,
                            iw_lin_srgb8_unit_f16(c[1]));
        vst1q_s16(dst + x, vcvtq_n_s16_f16(
            vfmaq_f16(l, vb, iw_lin_srgb8_unit_f16(c[2])), 8));
    }
    if (__builtin_expect((float)vminvq_f16(mn) < 0 || (float)vmaxvq_f16(mx) > 1,
                         0))
        return false;
    for (; x < w; x++) {
        float rgb[3];
        memcpy(rgb, fr + x * 12, sizeof(rgb));
        for (int c = 0; c < 3; c++)
            if (rgb[c] < 0 || rgb[c] > 1) return false;
        dst[x] = (int16_t)(fmetrics_sdr_luma(img, x, y) * 128.0 + 0.5);
    }
    return true;
}

static void iw_luma_row_s16(const FmetricsImg *img, size_t y,
                            int16_t *restrict dst) {
    size_t w = img->width, x = 0;
    const uint8_t *row = (const uint8_t *)img->data + y * img->stride;
    uint16x4_t kr = vdup_n_u16(19595), kg = vdup_n_u16(38470);
    uint16x4_t kb = vdup_n_u16(7471);
#define L4(r, g, b) vrshrn_n_u32(vmlal_u16(vmlal_u16(vmull_u16(r, kr), g, kg),\
                                           b, kb), 9)
#define L8(o, h) do { \
    u16x8 r = vmovl_u8(vget_##h##_u8(c.val[0])); \
    u16x8 g = vmovl_u8(vget_##h##_u8(c.val[1])); \
    u16x8 b = vmovl_u8(vget_##h##_u8(c.val[2])); \
    vst1q_s16(dst + (o), vreinterpretq_s16_u16(vcombine_u16( \
        L4(vget_low_u16(r), vget_low_u16(g), vget_low_u16(b)), \
        L4(vget_high_u16(r), vget_high_u16(g), vget_high_u16(b))))); \
} while (0)
    for (; x + 16 <= w; x += 16) {
        uint8x16x3_t c = vld3q_u8(row + x * 3);
        L8(x, low); L8(x + 8, high);
    }
#undef L8
#undef L4
    for (const uint8_t *p = row + x * 3; x < w; x++, p += 3)
        dst[x] = (int16_t)((19595u * p[0] + 38470u * p[1] + 7471u * p[2] +
                            256u) >> 9);
}

static inline s16x8 binom5_s16(s16x8 r0, s16x8 r1, s16x8 r2, s16x8 r3,
                               s16x8 r4) {
    return vrhaddq_s16(vrhaddq_s16(vhaddq_s16(vhaddq_s16(r0, r4), r2), r2),
                       vhaddq_s16(r1, r3));
}

static inline s16x8 exp_even_s16(s16x8 p, s16x8 c, s16x8 n) {
    return vrhaddq_s16(vhaddq_s16(vhaddq_s16(p, n), c), c);
}

static int16_t burt_edge_s16(const int16_t *restrict row, int w, int x,
                             bool exp) {
    static const int wt[5] = {1, 4, 6, 4, 1};
    int s = 0;
    for (int k = 0; k < 5; k++)
        if (!exp) s += wt[k] * row[reflect_index(x + k, w)];
        else if (!((x + k - 2) & 1))
            s += wt[k] * row[reflect_index((x + k - 2) >> 1, w)];
    return (int16_t)((s + (exp ? 4 : 8)) >> (exp ? 3 : 4));
}

static void burt_reduce_hrow_s16(const int16_t *restrict row, int w,
                                 int16_t *restrict out, int ow) {
    out[0] = burt_edge_s16(row, w, -2, false);
    int x = 1;
    if (ow >= 10 && w >= 32) {
#define B5E(a, b) binom5_s16((a).val[0], (a).val[1], \
    vextq_s16((a).val[0], (b).val[0], 1), \
    vextq_s16((a).val[1], (b).val[1], 1), vextq_s16((a).val[0], (b).val[0], 2))
        int16x8x2_t cur = vld2q_s16(row);
        for (; x + 16 <= ow - 1 && 2 * x + 46 <= w; x += 16) {
            int16x8x2_t m = vld2q_s16(row + 2 * x + 14);
            int16x8x2_t nxt = vld2q_s16(row + 2 * x + 30);
            vst1q_s16(out + x, B5E(cur, m));
            vst1q_s16(out + x + 8, B5E(m, nxt)); cur = nxt;
        }
        for (; x + 8 <= ow - 1 && 2 * x + 30 <= w; x += 8) {
            int16x8x2_t nxt = vld2q_s16(row + 2 * x + 14);
            vst1q_s16(out + x, B5E(cur, nxt)); cur = nxt;
        }
#undef B5E
    }
    for (int b = 2 * x - 2; x < ow - 1; x++, b += 2)
        out[x] = (int16_t)((row[b] + 4 * (row[b + 1] + row[b + 3]) +
                            6 * row[b + 2] + row[b + 4] + 8) >> 4);
    if (ow > 1) out[ow - 1] = burt_edge_s16(row, w, 2 * ow - 4, false);
}

static void burt_expand_hrow_s16(const int16_t *restrict row, int sw,
                                 int16_t *restrict out, int ow) {
    out[0] = burt_edge_s16(row, sw, 0, true);
    if (ow > 1) out[1] = burt_edge_s16(row, sw, 1, true);
    int i = 1;
    for (; i + 8 <= sw - 1; i += 8) {
        s16x8 vp = vld1q_s16(row + i - 1), vc = vld1q_s16(row + i);
        s16x8 vn = vld1q_s16(row + i + 1);
        int16x8x2_t pr = {{exp_even_s16(vp, vc, vn), vrhaddq_s16(vc, vn)}};
        vst2q_s16(out + 2 * i, pr);
    }
    for (; i < sw - 1; i++) {
        out[2 * i] = (int16_t)((row[i - 1] + 6 * row[i] + row[i + 1] + 4) >> 3);
        out[2 * i + 1] = (int16_t)((row[i] + row[i + 1] + 1) >> 1);
    }
    for (int x = 2 * i; x < ow; x++) out[x] = burt_edge_s16(row, sw, x, true);
}

static void burt_sub_pair_s16_f16(
    f16 *restrict d0, f16 *restrict d1, const int16_t *restrict s0,
    const int16_t *restrict s1, const int16_t *restrict rp,
    const int16_t *restrict rc, const int16_t *restrict rn, int n, int sc0) {
    float sc = ldexpf(1, sc0 - 11);
    f16x8 vsc = vdupq_n_f16((f16)ldexpf(1, sc0));
    int x = 0;
#define SUBP8(o, M) do { \
    s16x8 c = vld1q_s16(rc + (o)), nv = vld1q_s16(rn + (o)); \
    f16x8 f0 = vcvtq_n_f16_s16(vsubq_s16(vld1q_s16(s0 + (o)), \
        exp_even_s16(vld1q_s16(rp + (o)), c, nv)), 11); \
    f16x8 f1 = vcvtq_n_f16_s16(vsubq_s16(vld1q_s16(s1 + (o)), \
        vrhaddq_s16(c, nv)), 11); \
    vst1q_f16(d0 + (o), M ? vmulq_f16(f0, vsc) : f0); \
    vst1q_f16(d1 + (o), M ? vmulq_f16(f1, vsc) : f1); \
} while (0)
    if (!sc0) for (; x + 16 <= n; x += 16) { SUBP8(x, 0); SUBP8(x + 8, 0); }
    else for (; x + 16 <= n; x += 16) { SUBP8(x, 1); SUBP8(x + 8, 1); }
    for (; x + 8 <= n; x += 8) SUBP8(x, 1);
#undef SUBP8
    for (; x < n; x++) {
        d0[x] = (f16)((s0[x] - ((rp[x] + 6 * rc[x] + rn[x] + 4) >> 3)) * sc);
        d1[x] = (f16)((s1[x] - ((rc[x] + rn[x] + 1) >> 1)) * sc);
    }
}

static IW_NOINLINE bool reduce_and_laplacian_s16_f16(
    const FmetricsImg *img, const int16_t *g_in, int w, int h, f16 *l_out,
    int16_t *g_out, int ow, int oh, int scale, ScratchBuffer *scratch) {
    size_t gs = (size_t)((w + 15) & ~15) + 16;
    size_t rs = (size_t)((ow + 15) & ~15) + 16;
    ScratchMark mark = scratch_mark(scratch);
    int16_t *p = scratch_alloc(scratch, (5 * rs + (img ? 11 : 3) * gs) * 2);
    if (!p) return false;
    int16_t *rr[5], *er[3], *gr[8];
    for (int i = 0; i < 5; i++, p += rs) rr[i] = p;
    for (int i = 0; i < 3; i++, p += gs) er[i] = p;
    for (int i = 0; img && i < 8; i++, p += gs) gr[i] = p;
    for (int j = 0, gl = 0, el = 0; j < oh; j++) {
        size_t sp = reflect_index(j - 1, oh), sn = reflect_index(j + 1, oh);
        for (int me = imax(imax((int)sp, j), (int)sn); el <= me; el++) {
            size_t sy[5];
            int x = 0;
            for (int ms = burt_sy(el, h, sy); gl <= ms; gl++) {
                const int16_t *sr = img ? gr[gl & 7] : g_in + (size_t)gl * w;
                if (img && fmetrics_is_linear(img) &&
                    !iw_luma_row_f32_s16(img, (size_t)gl, gr[gl & 7])) {
                    scratch_reset(scratch, mark); return false;
                }
                if (img && !fmetrics_is_linear(img))
                    iw_luma_row_s16(img, (size_t)gl, gr[gl & 7]);
                burt_reduce_hrow_s16(sr, w, rr[gl % 5], ow);
            }
            int16_t *dr = g_out + (size_t)el * (size_t)ow;
            const int16_t *r[5];
            for (int k = 0; k < 5; k++) r[k] = rr[sy[k] % 5];
#define BV8(o) vst1q_s16(dr + (o), binom5_s16( \
    vld1q_s16(r[0] + (o)), vld1q_s16(r[1] + (o)), vld1q_s16(r[2] + (o)), \
    vld1q_s16(r[3] + (o)), vld1q_s16(r[4] + (o))))
            for (; x + 16 <= ow; x += 16) { BV8(x); BV8(x + 8); }
            for (; x + 8 <= ow; x += 8) BV8(x);
#undef BV8
            for (; x < ow; x++)
                dr[x] = (int16_t)((r[0][x] + 4 * (r[1][x] + r[3][x]) +
                                   6 * r[2][x] + r[4][x] + 8) >> 4);
            burt_expand_hrow_s16(dr, ow, er[el % 3], w);
        }
        int y0 = 2 * j;
        f16 *d0 = l_out + (size_t)y0 * (size_t)w;
        const int16_t *s0 = img ? gr[y0 & 7] : g_in + (size_t)y0 * (size_t)w;
        const int16_t *ep = er[sp % 3], *ec = er[j % 3], *en = er[sn % 3];
        if (y0 + 1 < h)
            burt_sub_pair_s16_f16(d0, d0 + w, s0, img ? gr[(y0 + 1) & 7]
                                                      : s0 + w,
                                  ep, ec, en, w, scale);
        else for (int x = 0; x < w; x++)
            d0[x] = (f16)((s0[x] - ((ep[x] + 6 * ec[x] + en[x] + 4) >> 3)) *
                          ldexpf(1, scale - 11));
    }
    scratch_reset(scratch, mark);
    return true;
}

static inline IW_AINLINE f16x8 hblur8_f16(const f16 *restrict s, f16x8 p[3],
                                          f16 *restrict ld, f16x8 kv,
                                          int offset) {
    f16x8 a3 = vld1q_f16(s + 3), a4 = vld1q_f16(s + 4), a5 = vld1q_f16(s + 5);
    f16x8 a6 = vld1q_f16(s + 6), a7 = vld1q_f16(s + 7), b0 = vld1q_f16(s + 8);
    f16x8 b1 = vld1q_f16(s + 9), b2 = vld1q_f16(s + 10);
    f16x8 s46 = vaddq_f16(a4, a6);
    if (ld) vst1q_f16(ld + offset, vaddq_f16(s46, a5));
    f16x8 r = vfmaq_laneq_f16(vmulq_laneq_f16(a5, kv, 5), s46, kv, 4);
    r = vfmaq_laneq_f16(r, vaddq_f16(a3, a7), kv, 3);
    r = vfmaq_laneq_f16(r, vaddq_f16(p[2], b0), kv, 2);
    r = vfmaq_laneq_f16(r, vaddq_f16(p[1], b1), kv, 1);
    r = vfmaq_laneq_f16(r, vaddq_f16(p[0], b2), kv, 0);
    p[0] = b0; p[1] = b1; p[2] = b2;
    return r;
}

static inline IW_AINLINE void gauss11_hblur_f16(const f16 *restrict s, int tw,
                                                f16 *restrict gd,
                                                f16 *restrict ld, f16x8 kv) {
    int x = 0;
    if (tw >= 8) {
        f16x8 p[3] = {vld1q_f16(s), vld1q_f16(s + 1), vld1q_f16(s + 2)};
        for (; x + 16 <= tw; x += 16) {
            vst1q_f16(gd + x, hblur8_f16(s + x, p, ld, kv, x));
            vst1q_f16(gd + x + 8,
                      hblur8_f16(s + x + 8, p, ld, kv, x + 8));
        }
        for (; x + 8 <= tw; x += 8)
            vst1q_f16(gd + x, hblur8_f16(s + x, p, ld, kv, x));
    }
    if (x < tw) {
        f16 kf[8];
        vst1q_f16(kf, kv);
        for (; x < tw; x++) {
            float s46 = (float)s[x + 4] + (float)s[x + 6];
            if (ld) ld[x] = (f16)(s46 + (float)s[x + 5]);
            float acc = (float)kf[5] * (float)s[x + 5] + (float)kf[4] * s46;
            for (int i = 0; i < 4; i++)
                acc += (float)kf[i] * ((float)s[x + i] + (float)s[x + 10 - i]);
            gd[x] = (f16)acc;
        }
    }
}

static IW_NOINLINE void gauss11_hblur_ls_f16(
    const f16 *restrict s, int tw, f16 *restrict g, f16 *restrict l, f16x8 kv) {
    gauss11_hblur_f16(s, tw, g, l, kv);
}

static IW_NOINLINE void gauss11_hblur_nols_f16(const f16 *restrict s, int tw,
                                               f16 *restrict g, f16x8 kv) {
    gauss11_hblur_f16(s, tw, g, NULL, kv);
}

static IW_NOINLINE void gauss11_vblur1_f16(f16 *const ring[16], int y0,
                                           f16 *restrict d, int x0, int n,
                                           const f16 *restrict kf) {
    const f16 *r[11];
    for (int i = 0; i < 11; i++) r[i] = ring[(y0 + i) & 15];
    for (int x = x0; x < n; x++) {
        float acc = (float)kf[5] * (float)r[5][x];
        for (int i = 0; i < 5; i++)
            acc += (float)kf[i] * ((float)r[i][x] + (float)r[10 - i][x]);
        d[x] = (f16)acc;
    }
}

static IW_NOINLINE void gauss11_vblur4_f16(f16 *const ring[16], int y0,
                                           f16 *const d[4], int n,
                                           const f16 *restrict kf) {
    const f16 *r[14];
    for (int i = 0; i < 14; i++) r[i] = ring[(y0 + i) & 15];
    f16x8 kv = vld1q_f16(kf);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        f16x8 v[14], a[4];
        for (int i = 0; i < 4; i++)
            a[i] = vmulq_laneq_f16((v[5 + i] = vld1q_f16(r[5 + i] + x)), kv, 5);
        for (int l = 4; l >= 0; l--) {
            v[l] = vld1q_f16(r[l] + x); v[13 - l] = vld1q_f16(r[13 - l] + x);
            for (int i = 0; i < 4; i++)
                a[i] = fma_l16(a[i], vaddq_f16(v[l + i], v[10 - l + i]), kv, l);
        }
        for (int i = 0; i < 4; i++) vst1q_f16(d[i] + x, a[i]);
    }
    for (int k = 0; x < n && k < 4; k++)
        gauss11_vblur1_f16(ring, y0 + k, d[k], x, n, kf);
}

static IW_NOINLINE void cs_row_from_f16(f16 *const v[5][4], int k,
                                        f16 *restrict cs, int n) {
    const f16 *m1 = v[0][k], *m2 = v[1][k], *crd = v[2][k];
    const f16 *cr2 = v[3][k], *cd2 = v[4][k];
    float c2s = C2 * (1.0f / 256.0f);
    f16x8 vc2 = vdupq_n_f16((f16)c2s), vz = vdupq_n_f16(0), v2 = vdupq_n_f16(2);
    int x = 0;
#define CS8(o) do { \
    f16x8 u1 = vld1q_f16(m1 + (o)), u2 = vld1q_f16(m2 + (o)); \
    f16x8 s12 = vfmsq_f16(vld1q_f16(crd + (o)), u1, u2); \
    f16x8 s1 = vmaxq_f16(vz, vfmsq_f16(vld1q_f16(cr2 + (o)), u1, u1)); \
    f16x8 s2 = vmaxq_f16(vz, vfmsq_f16(vld1q_f16(cd2 + (o)), u2, u2)); \
    vst1q_f16(cs + (o), vdivq_f16(vfmaq_f16(vc2, v2, s12), \
                                  vaddq_f16(vaddq_f16(s1, s2), vc2))); \
} while (0)
    for (; x + 16 <= n; x += 16) { CS8(x); CS8(x + 8); }
    for (; x + 8 <= n; x += 8) CS8(x);
#undef CS8
    for (; x < n; x++) {
        float u1 = (float)m1[x], u2 = (float)m2[x];
        cs[x] = (f16)((2 * ((float)crd[x] - u1 * u2) + c2s) /
                      (fmaxf(0, (float)cr2[x] - u1 * u1) +
                       fmaxf(0, (float)cd2[x] - u2 * u2) + c2s));
    }
}

static IW_NOINLINE void load_tile_row_f16(
    const f16 *restrict rr, const f16 *restrict dr, int tw, int yr, int ls_end,
    f16 *const gh[5][16], f16 *restrict ls_base, f16 *restrict f16buf,
    const f16 *restrict kf) {
    int gs = yr & 15, iw = tw + 10, x = 0;
    size_t st = IWSSIM_STRIDE;
    f16 *rd = f16buf, *r2 = rd + st, *d2 = r2 + st;
#define RP8(o) do { \
    f16x8 rh = vld1q_f16(rr + (o)), dh = vld1q_f16(dr + (o)); \
    vst1q_f16(rd + (o), vmulq_f16(rh, dh)); \
    vst1q_f16(r2 + (o), vmulq_f16(rh, rh)); \
    vst1q_f16(d2 + (o), vmulq_f16(dh, dh)); \
} while (0)
    for (; x + 16 <= iw; x += 16) { RP8(x); RP8(x + 8); }
    for (; x + 8 <= iw; x += 8) RP8(x);
#undef RP8
    for (; x < iw; x++) {
        float rh = (float)rr[x], dh = (float)dr[x];
        rd[x] = (f16)(rh * dh); r2[x] = (f16)(rh * rh); d2[x] = (f16)(dh * dh);
    }
    f16x8 kv = vld1q_f16(kf);
    const f16 *src[5] = {rr, dr, rd, r2, d2};
    f16 *lp = ls_base + (size_t)(yr & 7) * 5 * st;
    for (int c = 0; c < 5; c++)
        if (yr >= 4 && yr < ls_end)
            gauss11_hblur_ls_f16(src[c], tw, gh[c][gs], lp + c * st, kv);
        else gauss11_hblur_nols_f16(src[c], tw, gh[c][gs], kv);
}

static IW_NOINLINE void local_stats_vrow1_f16(const f16 *restrict ls_base,
                                              int y0, f16 *restrict go,
                                              f16 *restrict vo, int n) {
    size_t st = IWSSIM_STRIDE, s5 = 5 * st;
    const f16 *r0 = ls_base + (size_t)(y0 & 7) * s5;
    const f16 *r1 = ls_base + (size_t)((y0 + 1) & 7) * s5;
    const f16 *r2 = ls_base + (size_t)((y0 + 2) & 7) * s5;
    for (int x = 0; x < n; x++) {
        float s[5], g, vv;
        for (int c = 0; c < 5; c++)
            s[c] = (float)r0[c * st + x] + (float)r1[c * st + x] +
                   (float)r2[c * st + x];
        ls_px(s[0], s[1], s[2], s[3], s[4], TOL * (1.0f / 256.0f), &g, &vv);
        go[x] = (f16)g; vo[x] = (f16)vv;
    }
}

static IW_NOINLINE void local_stats_vrow4_f16(const f16 *restrict ls_base,
                                              int y0, f16 *const g[4],
                                              f16 *const v[4], int n) {
    size_t st = IWSSIM_STRIDE, s5 = 5 * st;
    const f16 *r[6];
    for (int i = 0; i < 6; i++) r[i] = ls_base + (size_t)((y0 + i) & 7) * s5;
    f16x8 v9 = vdupq_n_f16((f16)INV9), vz = vdupq_n_f16(0), v1 = vdupq_n_f16(1);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        f16x8 s[5][4];
        for (int c = 0; c < 5; c++) {
            size_t o = (size_t)c * st + (size_t)x;
            f16x8 v12 = vaddq_f16(vld1q_f16(r[1] + o), vld1q_f16(r[2] + o));
            f16x8 v34 = vaddq_f16(vld1q_f16(r[3] + o), vld1q_f16(r[4] + o));
            s[c][0] = vaddq_f16(vld1q_f16(r[0] + o), v12);
            s[c][1] = vaddq_f16(v12, vld1q_f16(r[3] + o));
            s[c][2] = vaddq_f16(vld1q_f16(r[2] + o), v34);
            s[c][3] = vaddq_f16(v34, vld1q_f16(r[5] + o));
        }
        for (int k = 0; k < 4; k++) {
            f16x8 mx = vmulq_f16(s[0][k], v9), my = vmulq_f16(s[1][k], v9);
            f16x8 cov = vfmsq_f16(vmulq_f16(s[2][k], v9), mx, my);
            f16x8 sx = vmaxq_f16(vz, vfmsq_f16(vmulq_f16(s[3][k], v9), mx, mx));
            f16x8 sy = vmaxq_f16(vz, vfmsq_f16(vmulq_f16(s[4][k], v9), my, my));
            u16x8 xok = vcgtq_f16(sx, vz), yok = vcgtq_f16(sy, vz);
            f16x8 gv = vbslq_f16(vandq_u16(xok, yok),
                                 vdivq_f16(cov, vbslq_f16(xok, sx, v1)), vz);
            vst1q_f16(g[k] + x, gv);
            vst1q_f16(v[k] + x, vbslq_f16(yok, vbslq_f16(
                xok, vmaxq_f16(vz, vfmsq_f16(sy, gv, cov)), sy), vz));
        }
    }
    for (int k = 0; x < n && k < 4; k++)
        local_stats_vrow1_f16(ls_base + x, y0 + k, g[k] + x, v[k] + x, n - x);
}

static inline void scale_row_f16(const f16 *restrict src, f16 *restrict dst,
                                 int n, float sc) {
    f16x8 vs = vdupq_n_f16((f16)sc);
    int x = 0;
    for (; x + 8 <= n; x += 8)
        vst1q_f16(dst + x, vmulq_f16(vld1q_f16(src + x), vs));
    for (; x < n; x++) dst[x] = (f16)((float)src[x] * sc);
}

static bool enlarge2_horiz_f16(const f16 *src, int sw, int sh, int ow,
                               f16 **out_tmp, ScratchBuffer *scratch) {
    f16 *tmp = scratch_alloc(scratch, (size_t)ow * (size_t)sh * 2);
    if (!tmp) return false;
    *out_tmp = tmp;
    ScratchMark m = scratch_mark(scratch);
    Enlarge2Coeff *xc = scratch_alloc(scratch, (size_t)ow * sizeof(*xc));
    f16 *we = scratch_alloc(scratch, (size_t)ow * 2);
    uint8_t *ok = scratch_alloc(scratch, (size_t)(ow / 16 + 2));
    if (!xc || !we || !ok) return false;
    f16 *wo = we + (ow >> 1);
    int xe = 2 * (ow - 1) == 4 * sw - 2 ? ow - 1 : ow;
    for (int x = 1; x < xe; x++)
        enlarge2_t1_coeff(sw, 4 * sw - 3, 2 * x - 1, &xc[x]);
    for (int b = 0, x = 1; x + 15 < xe; b++, x += 16) {
        int ie = xc[x].i0, io = xc[x + 1].i0;
        ok[b] = (uint8_t)(ie > 0 && io > 0 && xc[x + 14].i0 == ie + 7 &&
                          xc[x + 14].i1 == ie + 8 && xc[x + 15].i0 == io + 7 &&
                          xc[x + 15].i1 == io + 8);
        for (int k = 0; ok[b] && k < 8; k++)
            we[b * 8 + k] = (f16)xc[x + 2 * k].w,
            wo[b * 8 + k] = (f16)xc[x + 2 * k + 1].w;
    }
    for (int y = 0; y < sh; y++) {
        const f16 *row = src + (size_t)y * (size_t)sw;
        f16 *out = tmp + (size_t)y * (size_t)ow;
        out[0] = out[ow - 1] = 0;
        for (int b = 0, x = 1; x < xe; b++, x += 16) {
            if (x + 15 < xe && ok[b]) {
                const f16 *re = row + xc[x].i0, *ro = row + xc[x + 1].i0;
                f16x8 ae = vld1q_f16(re), ao = vld1q_f16(ro);
                float16x8x2_t pr = {{
                    vfmaq_f16(ae, vld1q_f16(we + b * 8),
                              vsubq_f16(vld1q_f16(re + 1), ae)),
                    vfmaq_f16(ao, vld1q_f16(wo + b * 8),
                              vsubq_f16(vld1q_f16(ro + 1), ao))
                }};
                vst2q_f16(out + x, pr);
            } else for (int i = x; i < imin(x + 16, xe); i++)
                out[i] = (f16)((float)row[xc[i].i0] + xc[i].w *
                               ((float)row[xc[i].i1] - (float)row[xc[i].i0]));
        }
    }
    scratch_reset(scratch, m);
    return true;
}

static inline void enlarge2_vslice2_f16(const f16 *tmp, int tw, int th, int y,
                                        f16 *restrict o0, f16 *restrict o1,
                                        int x0, int len, float inv_vs) {
    Enlarge2Coeff c0, c1;
    enlarge2_t1_coeff(th, 4 * th - 3, 2 * y - 1, &c0);
    if (o1) enlarge2_t1_coeff(th, 4 * th - 3, 2 * y + 1, &c1);
    const f16 *r0 = tmp + (size_t)c0.i0 * (size_t)tw + x0;
    const f16 *r1 = tmp + (size_t)c0.i1 * (size_t)tw + x0;
    float w00 = (1 - c0.w) * inv_vs, w01 = c0.w * inv_vs;
    f16x8 v00 = vdupq_n_f16((f16)w00), v01 = vdupq_n_f16((f16)w01);
    int x = 0;
    if (o1 && c0.i0 == c1.i0 && c0.i1 == c1.i1) {
        float w10 = (1 - c1.w) * inv_vs, w11 = c1.w * inv_vs;
        f16x8 v10 = vdupq_n_f16((f16)w10), v11 = vdupq_n_f16((f16)w11);
        for (; x + 8 <= len; x += 8) {
            f16x8 a = vld1q_f16(r0 + x), b = vld1q_f16(r1 + x);
            vst1q_f16(o0 + x, vfmaq_f16(vmulq_f16(a, v00), b, v01));
            vst1q_f16(o1 + x, vfmaq_f16(vmulq_f16(a, v10), b, v11));
        }
        for (; x < len; x++)
            o0[x] = (f16)((float)r0[x] * w00 + (float)r1[x] * w01),
            o1[x] = (f16)((float)r0[x] * w10 + (float)r1[x] * w11);
        return;
    }
    for (; x + 8 <= len; x += 8)
        vst1q_f16(o0 + x, vfmaq_f16(vmulq_f16(vld1q_f16(r0 + x), v00),
                                    vld1q_f16(r1 + x), v01));
    for (; x < len; x++) o0[x] = (f16)((float)r0[x] * w00 + (float)r1[x] * w01);
    if (o1) enlarge2_vslice2_f16(tmp, tw, th, y + 1, o1, NULL, x0, len, inv_vs);
}

static inline IW_AINLINE f16x8 dot_l16(const f16x8 *u, const f16x8 *m, int k,
                                       int n, f16x8 vz) {
    f16x8 t = fma_l16(vz, u[0], m[k >> 3], k & 7);
    for (int j = 1; j < n; j++)
        t = fma_l16(t, u[j], m[(k + j) >> 3], (k + j) & 7);
    return t;
}

static inline IW_AINLINE f16x8 ss_quad10_f16(const f16x8 u[10],
                                             const f16x8 m[7], f16x8 vz) {
#define QT(i, k, n) s = vfmaq_f16(s, u[i], dot_l16(u + (i), m, k, n, vz))
    f16x8 s = vmulq_f16(u[0], dot_l16(u, m, 0, 10, vz));
    QT(1, 10, 9); QT(2, 19, 8); QT(3, 27, 7); QT(4, 34, 6); QT(5, 40, 5);
    QT(6, 45, 4); QT(7, 49, 3); QT(8, 52, 2); QT(9, 54, 1);
#undef QT
    return s;
}

static IW_NOINLINE void ss_tile_10_2rows_f16(const f16 *const h[4],
                                             f16 *const hp[2], f16 *const o[2],
                                             int n, const f16 *restrict mph) {
    f16x8 m[7], vz = vdupq_n_f16(0);
    for (int i = 0; i < 7; i++) m[i] = vld1q_f16(mph + i * 8);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        f16x8 a[12], u[10], v[10];
        for (int i = 0; i < 12; i++) a[i] = vld1q_f16(h[i / 3] + x + (i % 3));
        for (int i = 0; i < 9; i++) u[i] = a[i], v[i] = a[i + 3];
        u[9] = vld1q_f16(hp[0] + x); v[9] = vld1q_f16(hp[1] + x);
        vst1q_f16(o[0] + x, vmaxq_f16(ss_quad10_f16(u, m, vz), vz));
        vst1q_f16(o[1] + x, vmaxq_f16(ss_quad10_f16(v, m, vz), vz));
    }
    if (x < n) {
        float mpf[55];
        for (int i = 0; i < 55; i++) mpf[i] = (float)mph[i];
        for (; x < n; x++)
            for (int r = 0; r < 2; r++) {
                float v[10];
                for (int i = 0; i < 9; i++)
                    v[i] = (float)h[r + i / 3][x + (i % 3)];
                v[9] = (float)hp[r][x]; o[r][x] = (f16)ss_quad(v, mpf, 10);
            }
    }
}

static void expand_add_f16(const f16 *restrict a, const f16 *restrict b, int w,
                           const double *s, double sg, double out[9]) {
#define S(i) (s ? s[i] : 0)
    double l0 = (double)a[0] * b[0], l1 = (double)a[1] * b[1];
    double r0 = (double)a[w - 2] * b[w - 2], r1 = (double)a[w - 1] * b[w - 1];
    out[0] += sg * S(2); out[1] += sg * (S(2) - l0 + r0);
    out[2] += sg * (S(2) - l0 - l1 + r0 + r1); out[3] += sg * S(3);
    out[4] += sg * (S(3) - (double)a[0] * b[1] + (double)a[w - 2] * b[w - 1]);
    out[5] += sg * S(1);
    out[6] += sg * (S(1) - (double)a[1] * b[0] + (double)a[w - 1] * b[w - 2]);
    out[7] += sg * S(4); out[8] += sg * S(0);
#undef S
}

static void diff_row_lags_add_f16(const f16 *restrict a, const f16 *restrict b,
                                  int w, double sg, double out[9]) {
    double s[5] = {0};
    for (int c = 0; c < w - 2; c++) {
        double a0 = a[c], b0 = b[c];
        s[0] += a[c + 2] * b0; s[1] += a[c + 1] * b0; s[2] += a0 * b0;
        s[3] += a0 * b[c + 1]; s[4] += a0 * b[c + 2];
    }
    expand_add_f16(a, b, w, s, sg, out);
}

static inline f32x4 add_f16_to_f32(f32x4 d, f16x8 s) {
    return vaddq_f32(d, vaddq_f32(vcvt_f32_f16(vget_low_f16(s)),
                                  vcvt_high_f32_f16(s)));
}

static IW_NOINLINE void cov_row_ref2_f16(const f16 *const r[4],
                                         const f16 *const u[4], int w,
                                         double inv_s2, double t0[9],
                                         double tm[9], double tb[9]) {
    static const int cp[5] = {2, 1, 0, 0, 0}, cq[5] = {0, 0, 0, 1, 2};
    int n = w - 2, c = 0;
    f32x4 f[13] = {0};
    while (c + 8 <= n) {
        int end = c + 256 <= n ? c + 256 : (n & ~7);
        f16x8 s[13] = {0};
        for (; c < end; c += 8) {
#define PFMA(i, x0, y0, x1, y1) \
            s[i] = vfmaq_f16(vfmaq_f16(s[i], x0, y0), x1, y1)
            f16x8 a[4][3];
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 3; k++) a[j][k] = vld1q_f16(r[j] + c + k);
            for (int k = 0; k < 3; k++)
                PFMA(k, a[0][0], a[0][k], a[1][0], a[1][k]);
            for (int k = 0; k < 5; k++) {
                PFMA(3 + k, a[0][cp[k]], a[1][cq[k]], a[1][cp[k]], a[2][cq[k]]);
                PFMA(8 + k, a[0][cp[k]], a[2][cq[k]], a[1][cp[k]], a[3][cq[k]]);
            }
#undef PFMA
        }
        for (int i = 0; i < 13; i++) f[i] = add_f16_to_f32(f[i], s[i]);
    }
    double d[15] = {0}, *dst[3] = {t0, tm, tb};
    for (int i = 0; i < 13; i++) d[i + 2] = vaddvq_f32(f[i]) * inv_s2;
    for (; c < n; c++) {
        for (int k = 0; k < 3; k++)
            d[k + 2] += (double)u[0][c] * u[0][c + k] +
                        (double)u[1][c] * u[1][c + k];
        for (int k = 0; k < 5; k++) {
            d[5 + k] += (double)u[0][c + cp[k]] * u[1][c + cq[k]] +
                        (double)u[1][c + cp[k]] * u[2][c + cq[k]];
            d[10 + k] += (double)u[0][c + cp[k]] * u[2][c + cq[k]] +
                         (double)u[1][c + cp[k]] * u[3][c + cq[k]];
        }
    }
    for (int i = 0; i < 3; i++)
        expand_add_f16(u[0], u[i], w, d + 5 * i, 1, dst[i]),
        expand_add_f16(u[1], u[i + 1], w, NULL, 1, dst[i]);
}

static IW_NOINLINE void cov_row_parent2_f16(
    const f16 *const r[4], const f16 *const u[4], const f16 *const p0[2],
    const f16 *const p1[2], const float wv[2], float sc, int w, double inv_s2,
    double pc[10]) {
    int n = w - 2, c = 0;
    f32x4 a[10] = {0};
    f16x8 v0[2], v1[2];
    for (int i = 0; i < 2; i++)
        v0[i] = vdupq_n_f16((f16)((1 - wv[i]) * sc)),
        v1[i] = vdupq_n_f16((f16)(wv[i] * sc));
    bool same = p0[0] == p0[1] && p1[0] == p1[1];
    while (c + 8 <= n) {
        int end = c + 256 <= n ? c + 256 : (n & ~7);
        f16x8 q[10] = {0};
        for (; c < end; c += 8) {
            f16x8 ra0 = vld1q_f16(p0[0] + c), ra1 = vld1q_f16(p1[0] + c);
            f16x8 pva = vfmaq_f16(vmulq_f16(ra0, v0[0]), ra1, v1[0]);
            f16x8 pvb = same ? vfmaq_f16(vmulq_f16(ra0, v0[1]), ra1, v1[1])
                             : vfmaq_f16(vmulq_f16(vld1q_f16(p0[1] + c), v0[1]),
                                         vld1q_f16(p1[1] + c), v1[1]);
            f16x8 t[12];
            for (int i = 0; i < 12; i++)
                t[i] = vld1q_f16(r[i / 3] + c + (i % 3));
            for (int i = 0; i < 9; i++)
                q[i] = vfmaq_f16(vfmaq_f16(q[i], pva, t[i]), pvb, t[i + 3]);
            q[9] = vfmaq_f16(vfmaq_f16(q[9], pva, pva), pvb, pvb);
        }
        for (int i = 0; i < 10; i++) a[i] = add_f16_to_f32(a[i], q[i]);
    }
    for (int i = 0; i < 10; i++) pc[i] += vaddvq_f32(a[i]) * inv_s2;
    for (; c < n; c++)
        for (int j = 0; j < 2; j++) {
            double pv = p0[j][c] + wv[j] * ((double)p1[j][c] - p0[j][c]);
            for (int i = 0; i < 9; i++)
                pc[i] += pv * u[j + i / 3][c + (i % 3)];
            pc[9] += pv * pv;
        }
}

static IW_NOINLINE void compute_cov_matrix_f16(
    const f16 *ref, int w, int h, const f16 *ptmp, int ph, double cov[10][10],
    ScratchBuffer *scratch) {
    bool up = ptmp != NULL;
    double t0[9] = {0}, tm[9] = {0}, tb[9] = {0}, pc[10] = {0}, ssum = 0;
    int step = h > 16 ? h / 16 : 1, y = 1;
    size_t scnt = 0;
    for (int sy = 0; sy < h; sy += step)
        for (int sx = 0; sx < w; sx += 4, scnt++) {
            double v = ref[(size_t)sy * (size_t)w + (size_t)sx];
            ssum += v * v;
        }
    float rms = (float)sqrt(ssum / (scnt > 0 ? scnt : 1));
    bool direct = rms >= 0.0625f && rms <= 2.0f;
    float sc = direct ? 1 : (rms > 1e-4f ? 0.5f / rms : 1);
    double inv_s2 = 1 / ((double)sc * sc);
    ScratchMark cm = scratch_mark(scratch);
    size_t rst = (size_t)((w + 15) & ~15) + 16;
    f16 *rbuf = direct ? NULL : scratch_alloc(scratch, 4 * rst * 2);
    f16 *hr[4];
    for (int i = 0; rbuf && i < 4; i++) hr[i] = rbuf + i * rst;
    if (rbuf) scale_row_f16(ref, hr[0], w, sc),
              scale_row_f16(ref + w, hr[1], w, sc);
    for (; y + 1 < h - 1; y += 2) {
        const f16 *u0 = ref + (size_t)(y - 1) * (size_t)w;
        const f16 *u[4] = {u0, u0 + w, u0 + 2 * (size_t)w, u0 + 3 * (size_t)w};
        const f16 *hrp[4] = {u[0], u[1], u[2], u[3]};
        if (rbuf) {
            scale_row_f16(u[2], hr[(y + 1) & 3], w, sc);
            scale_row_f16(u[3], hr[(y + 2) & 3], w, sc);
            for (int i = 0; i < 4; i++) hrp[i] = hr[(y - 1 + i) & 3];
        }
        cov_row_ref2_f16(hrp, u, w, rbuf ? inv_s2 : 1, t0, tm, tb);
        if (up) {
            const f16 *p0[2], *p1[2];
            float wv[2];
            for (int i = 0; i < 2; i++) {
                Enlarge2Coeff e;
                enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * (y + i) - 1, &e);
                p0[i] = ptmp + (size_t)e.i0 * (size_t)w + 1;
                p1[i] = ptmp + (size_t)e.i1 * (size_t)w + 1; wv[i] = e.w;
            }
            cov_row_parent2_f16(hrp, u, p0, p1, wv, rbuf ? sc : 1, w,
                                rbuf ? inv_s2 : 1, pc);
        }
    }
#define DL diff_row_lags_add_f16
    if (y < h - 1) {
        const f16 *u0 = ref + (size_t)(y - 1) * (size_t)w;
        DL(u0, u0, w, 1, t0); DL(u0, u0 + w, w, 1, tm);
        DL(u0, u0 + 2 * (size_t)w, w, 1, tb);
        if (up) {
            Enlarge2Coeff ec;
            enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * y - 1, &ec);
            const f16 *p0 = ptmp + (size_t)ec.i0 * (size_t)w + 1;
            const f16 *p1 = ptmp + (size_t)ec.i1 * (size_t)w + 1;
            for (int c = 0; c < w - 2; c++) {
                double pv = p0[c] + ec.w * ((double)p1[c] - p0[c]);
                for (int i = 0; i < 9; i++)
                    pc[i] += pv * u0[(size_t)(i / 3) * (size_t)w + c + (i % 3)];
                pc[9] += pv * pv;
            }
        }
    }
    scratch_reset(scratch, cm);
    double m0[9], b0[9], mb[9];
    memcpy(m0, t0, sizeof(m0)); memcpy(mb, tm, sizeof(mb));
    const f16 *rm2 = ref + (size_t)(h - 2) * (size_t)w, *rm1 = rm2 + w;
    DL(ref, ref, w, -1, m0); DL(rm2, rm2, w, 1, m0);
    memcpy(b0, m0, sizeof(b0));
    DL(ref + w, ref + w, w, -1, b0); DL(rm1, rm1, w, 1, b0);
    DL(ref, ref + w, w, -1, mb); DL(rm2, rm1, w, 1, mb);
#undef DL
    const double *blk[6] = {t0, m0, b0, tm, mb, tb};
    static const int br[6] = {0, 3, 6, 0, 3, 0}, bc[6] = {0, 3, 6, 3, 6, 6};
    static const int dr[9] = {0, 1, 2, 0, 1, 1, 2, 0, 2};
    static const int dc[9] = {0, 1, 2, 1, 2, 0, 1, 2, 0};
    for (int i = 0; i < 6; i++)
        for (int k = 0; k < 9; k++)
            cov[br[i] + dr[k]][bc[i] + dc[k]] = blk[i][k];
    for (int k = 0; up && k < 10; k++) cov[k][9] = pc[k];
    double inv_n = 256.0 / ((double)(w - 2) * (h - 2));
    for (int r = 0, nf = 9 + (int)up; r < nf; r++)
        for (int c = r; c < nf; c++) cov[c][r] = (cov[r][c] *= inv_n);
}

static inline u16x8 iw_log10_f16(f16x8 bv, f16x8 bb, f16x8 e0, f16x8 e1,
                                 f16x8 vcp, u16x8 v1h, u16x8 v10b, u16x8 vnf) {
    u16x8 u[4];
    for (int i = 0; i < 4; i++)
        u[i] = vshrq_n_u16(vreinterpretq_u16_f16(fma_l16(vcp, bv, e0, i)), 3);
    for (int i = 4; i < 10; i++)
        u[i & 3] = vsraq_n_u16(u[i & 3], vreinterpretq_u16_f16(
            fma_l16(vcp, bv, i < 8 ? e0 : e1, i & 7)), 3);
    u16x8 s = vaddq_u16(vaddq_u16(u[0], u[1]), vaddq_u16(u[2], u[3]));
    u16x8 ub = vshrq_n_u16(vsubq_u16(vreinterpretq_u16_f16(bb), v1h), 3);
    return vmlaq_u16(vsubq_u16(s, v10b), ub, vnf);
}

static IW_NOINLINE void iw_combine_tile2_f16(
    f16 *const ssa[2], f16 *const ga[2], f16 *const vva[2], f16 *const csa[2],
    int nrows, int n, const float *restrict ev, const f16 *restrict eh,
    float out_sc, float emul_p, int psh, int nf, double acc[3]) {
    if (__builtin_expect(emul_p < 32000.0f, 1)) {
        f16x8 e0 = vld1q_f16(eh), e1 = vld1q_f16(eh + 8), vone = vdupq_n_f16(1);
        f16x8 vz = vdupq_n_f16(0), v640 = vdupq_n_f16((f16)640.0f);
        f16x8 vem = vdupq_n_f16((f16)emul_p), maxv = vz, ach = vz;
        f16x8 vcp =
            vreinterpretq_f16_u16(vdupq_n_u16((uint16_t)((15 - psh) << 10)));
        u16x8 v1h = vdupq_n_u16(0x3c00u), vnf = vdupq_n_u16((uint16_t)nf);
        u16x8 v10b = vdupq_n_u16((uint16_t)(10 * ((15 - psh) << 7)));
        f32x4 aw0 = vdupq_n_f32(0), aw1 = aw0;
        uint32x4_t at0 = vdupq_n_u32(0), at1 = at0;
#if defined(__ARM_FEATURE_FP16_FML)
#define FMLAL(a, b, c) vfmlalq_high_f16(vfmlalq_low_f16(a, b, c), b, c)
#else
#define FMLAL(a, b, c) vfmaq_f32(vfmaq_f32(a, vcvt_f32_f16(vget_low_f16(b)), \
    vcvt_f32_f16(vget_low_f16(c))), vcvt_high_f32_f16(b), vcvt_high_f32_f16(c))
#endif
        for (int r = 0; r < nrows; r++) {
            const f16 *ssr = ssa[r], *gr = ga[r], *vvr = vva[r], *csr = csa[r];
            int x = 0;
#define IW_S8(o, AT, AW) do { \
            f16x8 g = vld1q_f16(gr + (o)), cs = vld1q_f16(csr + (o)); \
            f16x8 b = vfmaq_f16(vone, vld1q_f16(vvr + (o)), v640); \
            f16x8 se = vmulq_f16(vld1q_f16(ssr + (o)), vem); \
            f16x8 B = vfmaq_f16(se, se, vdivq_f16(vmulq_f16(g, g), b)); \
            maxv = vmaxq_f16(maxv, vmaxq_f16(b, B)); \
            u16x8 iu = iw_log10_f16(B, b, e0, e1, vcp, v1h, v10b, vnf); \
            AT = vpadalq_u16(AT, iu); ach = vaddq_f16(ach, cs); \
            AW = FMLAL(AW, cs, vcvtq_n_f16_u16(iu, 7)); \
        } while (0)
            for (; x + 16 <= n; x += 16) {
                IW_S8(x, at0, aw0); IW_S8(x + 8, at1, aw1);
            }
            for (; x + 8 <= n; x += 8) IW_S8(x, at0, aw0);
#undef IW_S8
#undef FMLAL
            for (; x < n; x++)
                iw_combine_px(gr[x], vvr[x] * 256.0, ssr[x] * (double)out_sc,
                              csr[x], nf, ev, acc);
        }
        if (__builtin_expect((float)vmaxvq_f16(maxv) < 60000.0f, 1)) {
            acc[0] += vaddvq_f32(vaddq_f32(aw0, aw1));
            acc[1] += vaddvq_u32(vaddq_u32(at0, at1)) * (1.0 / 128.0);
            acc[2] += vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(ach)),
                                           vcvt_high_f32_f16(ach)));
            return;
        }
    }
    int m = emul_p < 32000.0f ? (n & ~7) : n;
    for (int r = 0; r < nrows; r++)
        for (int x = 0; x < m; x++)
            iw_combine_px(ga[r][x], vva[r][x] * 256.0,
                          ssa[r][x] * (double)out_sc, csa[r][x], nf, ev, acc);
}

static bool score_scale_iw(const Pyr *ref_pyr, const Pyr *dis_pyr, int s,
                           const float kernel[12], double *out_wmcs,
                           ScratchBuffer *scratch) {
    const f16 *ref = ref_pyr->h[s], *dis = dis_pyr->h[s];
    int w = ref_pyr->w[s], h = ref_pyr->hgt[s], ow = w - 10, oh = h - 10;
    bool up = s < 3;
    int nf = 9 + (int)up, ph = up ? ref_pyr->hgt[s + 1] : 0, psh = 0;
    ScratchMark mark = scratch_mark(scratch);
    f16 *ptmp = NULL;
    if (up && !enlarge2_horiz_f16(ref_pyr->h[s + 1], ref_pyr->w[s + 1], ph, w,
                                  &ptmp, scratch))
        return false;
    double cov[10][10] = {0}, acc[3] = {0};
    compute_cov_matrix_f16(ref, w, h, ptmp, ph, cov, scratch);
    float ev[12] = {0}, mp[56] = {0}, mp10[56] = {0};
    compute_ev_mp(cov, nf, ev, mp);
    f16 kf[8] = {0}, mph[56], eh[16] = {0};
    for (int i = 0; i < 6; i++) kf[i] = (f16)kernel[i];
    float v_sc = fmaxf(1e-6f, (float)sqrt(fmax(0, cov[4][4])));
    bool ss_dir = v_sc >= 2 && v_sc <= 32;
    float v_eff = ss_dir ? 16 : v_sc, inv_vs = 16 / v_eff;
    float vs2 = v_eff * v_eff, m_max = 0, e_max = 0;
    if (up) memcpy(mp10, mp, 55 * sizeof(float));
    else for (int r = 0, k9 = 0, k10 = 0; r < 9; r++, k10++)
        for (int c = r; c < 9; c++) mp10[k10++] = mp[k9++];
    for (int i = 0; i < 55; i++) m_max = fmaxf(m_max, fabsf(mp10[i] * vs2));
    for (int i = 0; i < nf; i++) e_max = fmaxf(e_max, ev[i]);
    float inv_m = m_max > 0 ? vs2 / m_max : 0;
    float inv_em = e_max > 0 ? 1 / e_max : 0;
    for (int i = 0; i < 56; i++) mph[i] = (f16)(mp10[i] * inv_m);
    for (int i = 0; i < nf; i++) eh[i] = (f16)(ev[i] * inv_em);
    float emul_p = 2.5f * m_max * e_max;
    while (emul_p > 32 && psh < 12) emul_p *= 0.5f, psh++;

    size_t st = IWSSIM_STRIDE;
    f16 *p = scratch_alloc(scratch, 176 * st * 2);
    if (!p) return false;
    f16 *gh[5][16], *v[5][4], *rh_ss[6], *cs[4], *g[4], *vv[4];
    for (int c = 0; c < 5; c++)
        for (int r = 0; r < 16; r++, p += st) gh[c][r] = p;
    f16 *ls_base = p; p += 40 * st;
    for (int c = 0; c < 5; c++)
        for (int k = 0; k < 4; k++, p += st) v[c][k] = p;
    f16 *htmp = p, *hp[2] = {p + 9 * st, p + 10 * st};
    for (int k = 0; k < 6; k++) rh_ss[k] = p + (3 + k) * st;
    p += 11 * st;
    for (int k = 0; k < 4; k++, p += st)
        cs[k] = p, g[k] = p + 4 * st, vv[k] = p + 8 * st;
    f16 *ss[2] = {p + 8 * st, p + 9 * st};
    if (!up) memset(hp[0], 0, 2 * st * 2);

#define RP(b, r) ((b) + (size_t)(r) * (size_t)w + tx)
    int ls_end = oh + 6, ystep = w >= 2048 ? 256 : oh;
    for (int ty0 = 0; ty0 < oh; ty0 += ystep) {
        int ty1 = imin(oh, ty0 + ystep);
        for (int tx = 0; tx < ow; tx += IWSSIM_TILE_W) {
            int tw = imin(IWSSIM_TILE_W, ow - tx), y = ty0;
            for (int yr = ty0; yr < ty0 + 10; yr++)
                load_tile_row_f16(RP(ref, yr), RP(dis, yr), tw, yr, ls_end, gh,
                                  ls_base, htmp, kf);
            for (int k = 0; !ss_dir && y + 4 <= ty1 && k < 2; k++)
                scale_row_f16(RP(ref, y + 4 + k) + 4, rh_ss[k], tw + 2, inv_vs);
            for (; y + 4 <= ty1; y += 4) {
                local_stats_vrow4_f16(ls_base, y + 4, g, vv, tw);
                for (int k = 0; k < 4; k++) {
                    int yr = y + 10 + k;
                    const f16 *rr = RP(ref, yr), *dr = RP(dis, yr);
                    for (int o = 0; w >= 2048 && yr + 8 < h && o < 256; o += 64)
                        __builtin_prefetch(rr + 8 * (size_t)w + o, 0, 1),
                            __builtin_prefetch(dr + 8 * (size_t)w + o, 0, 1);
                    load_tile_row_f16(rr, dr, tw, yr, ls_end, gh, ls_base, htmp,
                                      kf);
                }
                for (int c = 0; c < 5; c++)
                    gauss11_vblur4_f16(gh[c], y, v[c], tw, kf);
                for (int k = 0; k < 4; k++) cs_row_from_f16(v, k, cs[k], tw);
                for (int k = 0; !ss_dir && k < 4; k++)
                    scale_row_f16(RP(ref, y + 6 + k) + 4, rh_ss[2 + k], tw + 2,
                                  inv_vs);
                for (int k = 0; k < 4; k += 2) {
                    if (up)
                        enlarge2_vslice2_f16(ptmp, w, ph, y + 5 + k, hp[0],
                                             hp[1], tx + 5, tw, inv_vs);
                    const f16 *r0 = RP(ref, y + 4 + k) + 4, *a[4];
                    for (int i = 0; i < 4; i++)
                        a[i] = ss_dir ? r0 + (size_t)i * (size_t)w
                                      : rh_ss[k + i];
                    ss_tile_10_2rows_f16(a, hp, ss, tw, mph);
                    iw_combine_tile2_f16(ss, g + k, vv + k, cs + k, 2, tw, ev,
                                         eh, m_max, emul_p, psh, nf, acc);
                }
                for (int k = 0; !ss_dir && k < 2; k++) {
                    f16 *t = rh_ss[k];
                    rh_ss[k] = rh_ss[4 + k]; rh_ss[4 + k] = t;
                }
            }
            for (; y < ty1; y++) {
                local_stats_vrow1_f16(ls_base, y + 4, g[0], vv[0], tw);
                load_tile_row_f16(RP(ref, y + 10), RP(dis, y + 10), tw, y + 10,
                                  ls_end, gh, ls_base, htmp, kf);
                for (int c = 0; c < 5; c++)
                    gauss11_vblur1_f16(gh[c], y, v[c][0], 0, tw, kf);
                cs_row_from_f16(v, 0, cs[0], tw);
                const f16 *r0 = RP(ref, y + 4) + 4, *a[4];
                if (up)
                    enlarge2_vslice2_f16(ptmp, w, ph, y + 5, hp[0], NULL,
                                         tx + 5, tw, inv_vs);
                for (int k = 0; k < 3; k++) {
                    if (!ss_dir)
                        scale_row_f16(r0 + (size_t)k * (size_t)w, rh_ss[k],
                                      tw + 2, inv_vs);
                    a[k] = ss_dir ? r0 + (size_t)k * (size_t)w : rh_ss[k];
                }
                a[3] = a[2];
                f16 *hp1[2] = {hp[0], hp[0]};
                ss_tile_10_2rows_f16(a, hp1, ss, tw, mph);
                iw_combine_tile2_f16(ss, g, vv, cs, 1, tw, ev, eh, m_max,
                                     emul_p, psh, nf, acc);
            }
        }
    }
#undef RP
    *out_wmcs = acc[1] > 0 ? acc[0] / acc[1] : acc[2] / ((double)ow * oh);
    scratch_reset(scratch, mark);
    return true;
}
#else
static inline float parent_row_f32(const float *ptmp, int w, int ph, int y,
                                   int x0, const float **p0, const float **p1) {
    Enlarge2Coeff ec;
    enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * y - 1, &ec);
    *p0 = ptmp + (size_t)ec.i0 * (size_t)w + x0;
    *p1 = ptmp + (size_t)ec.i1 * (size_t)w + x0;
    return ec.w;
}

static bool score_scale_iw(const Pyr *ref_pyr, const Pyr *dis_pyr, int s,
                           const float kernel[12], double *out_wmcs,
                           ScratchBuffer *scratch) {
    const float *ref = ref_pyr->h[s], *dis = dis_pyr->h[s];
    int w = ref_pyr->w[s], h = ref_pyr->hgt[s], ow = w - 10, oh = h - 10;
    bool up = s < 3;
    int nf = 9 + (int)up, ph = up ? ref_pyr->hgt[s + 1] : 0;
    ScratchMark mark = scratch_mark(scratch);
    float *ptmp = NULL;
    if (up) {
        int sw = ref_pyr->w[s + 1], xe = 2 * (w - 1) == 4 * sw - 2 ? w - 1 : w;
        if (!(ptmp = scratch_alloc(scratch, (size_t)w * (size_t)ph * 4)))
            return false;
        ScratchMark m = scratch_mark(scratch);
        Enlarge2Coeff *xc = scratch_alloc(scratch, (size_t)w * sizeof(*xc));
        if (!xc) return false;
        for (int x = 1; x < xe; x++)
            enlarge2_t1_coeff(sw, 4 * sw - 3, 2 * x - 1, &xc[x]);
        for (int y = 0; y < ph; y++) {
            const float *sr = ref_pyr->h[s + 1] + (size_t)y * (size_t)sw;
            float *o = ptmp + (size_t)y * (size_t)w;
            o[0] = o[w - 1] = 0;
            for (int x = 1; x < xe; x++)
                o[x] = sr[xc[x].i0] + xc[x].w * (sr[xc[x].i1] - sr[xc[x].i0]);
        }
        scratch_reset(scratch, m);
    }
    double cov[10][10] = {0}, acc[3] = {0};
    for (int r = 0; r < 9; r++) for (int k = r; k < 9; k++) {
        const float *a = ref + (size_t)(r / 3) * w + r % 3;
        const float *b = ref + (size_t)(k / 3) * w + k % 3;
        double sum = 0;
        if (r % 3 && k % 3) {
            sum = cov[r - 1][k - 1];
            for (int y = 0; y < h - 2; y++) {
                ptrdiff_t j = (ptrdiff_t)y * w - 1, i = j + w - 2;
                sum += (double)a[i] * b[i] - (double)a[j] * b[j];
            }
        } else if (r >= 3) {
            sum = cov[r - 3][k - 3];
            size_t last = (size_t)(h - 3) * w;
            for (int x = 0; x < w - 2; x++)
                sum += (double)a[last + x] * b[last + x] -
                       (double)a[x - w] * b[x - w];
        } else {
            for (int y = 0; y < h - 2; y++) {
                size_t off = (size_t)y * w;
                for (int x = 0; x < w - 2; x++)
                    sum += (double)a[off + x] * b[off + x];
            }
        }
        cov[r][k] = sum;
    }
    if (up) for (int y = 1; y < h - 1; y++) {
        const float *r0 = ref + (size_t)(y - 1) * w, *p0, *p1;
        float pw = parent_row_f32(ptmp, w, ph, y, 1, &p0, &p1);
        for (int c = 0; c < w - 2; c++) {
            double v = p0[c] + pw * (p1[c] - p0[c]);
            for (int i = 0; i < 9; i++)
                cov[i][9] += v * r0[(size_t)(i / 3) * w + c + i % 3];
            cov[9][9] += v * v;
        }
    }
    double inv_n = 1.0 / ((double)(w - 2) * (h - 2));
    for (int r = 0; r < nf; r++)
        for (int c = r; c < nf; c++) cov[c][r] = (cov[r][c] *= inv_n);
    float ev[12] = {0}, mp[56] = {0};
    compute_ev_mp(cov, nf, ev, mp);

    size_t st = IWSSIM_STRIDE;
    float *p = scratch_alloc(scratch, 128 * st * 4);
    if (!p) return false;
    float *gh[5][16], *v[5];
    for (int c = 0; c < 5; c++)
        for (int r = 0; r < 16; r++, p += st) gh[c][r] = p;
    float *ls_base = p; p += 40 * st;
    for (int c = 0; c < 5; c++, p += st) v[c] = p;
    float *rd = p, *r2 = rd + st, *d2 = r2 + st;
    for (int tx = 0; tx < ow; tx += IWSSIM_TILE_W) {
        int tw = imin(IWSSIM_TILE_W, ow - tx);
        for (int yr = 0; yr < h; yr++) {
            const float *rr = ref + (size_t)yr * w + tx;
            const float *dr = dis + (size_t)yr * w + tx;
            const float *src[5] = {rr, dr, rd, r2, d2};
            bool dl = yr >= 4 && yr < oh + 6;
            float *lp = dl ? ls_base + (size_t)(yr & 7) * 5 * st : NULL;
            row_prods(rr, dr, rd, r2, d2, tw + 10);
            for (int c = 0; c < 5; c++)
                gauss11_hblur_f32(src[c], tw, gh[c][yr & 15],
                                  dl ? lp + c * st : NULL, kernel, dl);
            if (yr < 10) continue;
            int y = yr - 10, ry = y + 5;
            for (int c = 0; c < 5; c++)
                gauss11_vblur1_f32(gh[c], y, v[c], tw, kernel);
            const float *l0 = ls_base + (size_t)((y + 4) & 7) * 5 * st;
            const float *l1 = ls_base + (size_t)((y + 5) & 7) * 5 * st;
            const float *l2 = ls_base + (size_t)((y + 6) & 7) * 5 * st;
            const float *r0p = ref + (size_t)(ry - 1) * w + tx + 4, *p0 = 0;
            const float *p1 = 0;
            float pw = up ? parent_row_f32(ptmp, w, ph, ry, tx + 5, &p0, &p1)
                          : 0;
#if defined(__clang__) && defined(__AVX2__)
#pragma clang loop vectorize_width(8)
#elif defined(__clang__) && defined(__x86_64__)
#pragma clang loop vectorize_width(4)
#endif
            for (int x = 0; x < tw; x++) {
                float u1 = v[0][x], u2 = v[1][x], ls[5], sv[10], g, vv;
                float cs = (2 * (v[2][x] - u1 * u2) + C2) /
                           (fmaxf(0, v[3][x] - u1 * u1) +
                            fmaxf(0, v[4][x] - u2 * u2) + C2);
                for (int c = 0; c < 5; c++)
                    ls[c] = l0[c * st + x] + l1[c * st + x] + l2[c * st + x];
                ls_px(ls[0], ls[1], ls[2], ls[3], ls[4], TOL, &g, &vv);
                for (int i = 0; i < 9; i++)
                    sv[i] = r0p[(size_t)(i / 3) * w + x + (i % 3)];
                sv[9] = up ? p0[x] + pw * (p1[x] - p0[x]) : 0;
                if (up)
                    iw_combine_px(g, vv, ss_quad(sv, mp, 10), cs, 10, ev, acc);
                else
                    iw_combine_px(g, vv, ss_quad(sv, mp, 9), cs, 9, ev, acc);
            }
        }
    }
    *out_wmcs = acc[1] > 0 ? acc[0] / acc[1] : acc[2] / ((double)ow * oh);
    scratch_reset(scratch, mark);
    return true;
}
#endif

static bool pyramid_build(const FmetricsImg *img, Pyr *pyr,
                          ScratchBuffer *scratch, bool hdr) {
    band_dimensions((int)img->width, (int)img->height, pyr->w, pyr->hgt);
    for (int s = 0; s < 4; s++) {
        size_t nb = (size_t)pyr->w[s] * pyr->hgt[s] * sizeof(iw_band_t);
        if (!(pyr->h[s] = scratch_alloc(scratch, nb))) return false;
    }
    if (!image_alloc(&pyr->coarsest, pyr->w[4], pyr->hgt[4], scratch))
        return false;
    ScratchMark mark = scratch_mark(scratch);
    size_t n1 = (size_t)pyr->w[1] * pyr->hgt[1];
    size_t n2 = (size_t)pyr->w[2] * pyr->hgt[2];
#if IW_FP16
    if (!hdr) {
        int16_t *g1 = scratch_alloc(scratch, n1 * 2);
        int16_t *g2 = scratch_alloc(scratch, n2 * 2);
        int16_t *gs[5] = {0, g1, g2, g1, g2};
        bool ok = g1 && g2;
        for (int s = 0; ok && s < 4; s++)
            ok = reduce_and_laplacian_s16_f16(
                s ? NULL : img, gs[s], pyr->w[s], pyr->hgt[s], pyr->h[s],
                gs[s + 1], pyr->w[s + 1], pyr->hgt[s + 1], s, scratch);
        if (ok) {
            size_t cn = (size_t)pyr->w[4] * pyr->hgt[4];
            for (size_t i = 0; i < cn; i++)
                pyr->coarsest.data[i] = g2[i] * 0.125f;
            scratch_reset(scratch, mark);
            return true;
        }
        scratch_reset(scratch, mark);
    }
#endif
    float *g1 = scratch_alloc(scratch, n1 * 4);
    float *g2 = scratch_alloc(scratch, n2 * 4);
    if (!g1 || !g2) return false;
    float *gs[5] = {0, g1, g2, g1, pyr->coarsest.data};
    for (int s = 0; s < 4; s++)
        if (!reduce_and_laplacian_f32(s ? NULL : img, s ? false : hdr, gs[s],
                                      pyr->w[s], pyr->hgt[s], pyr->h[s],
                                      gs[s + 1], pyr->w[s + 1], pyr->hgt[s + 1],
                                      scratch))
            return false;
    scratch_reset(scratch, mark);
    return true;
}

static size_t iwssim_scratch_size(uint32_t width, uint32_t height) {
    int bw[IWSSIM_NSCALES], bh[IWSSIM_NSCALES];
    band_dimensions((int)width, (int)height, bw, bh);
    size_t persistent = 2 * (size_t)bw[4] * (size_t)bh[4];
    for (int s = 0; s < 4; s++)
        persistent += (IW_FP16 ? 1 : 2) * (size_t)bw[s] * (size_t)bh[s];

    /* Temp peak: worst of pyramid_build, compute_quality_maps, compute_iw_maps
     * pyramid_build: 2*W*H (ping-pong) + W*H (expanded)
     *   + W*(H+1)/2 (expand temp) ≈ 3.5*W*H
     * compute_quality_maps: 5*(W-10)*(H-10) + (W-10)*H ≈ 6*W*H
     * compute_iw_maps: 3*W*H + W*H (parent) ≈ 4*W*H */
    size_t w0 = (size_t)bw[0], h0 = (size_t)bh[0];
    size_t tp0 = (size_t)bw[1] * (size_t)bh[1] + (size_t)bw[2] * (size_t)bh[2] +
                 w0 * ((h0 + 1) >> 1) / (IW_FP16 ? 2 : 1) + 84 * w0;
    size_t temp_peak = tp0 + 32768; // generous upper bound
    return (persistent + temp_peak) * sizeof(float) + 4096; // alignment padding
}

FmetricsErr fmetrics_iwssim_cmp(FmetricsWorkspace *const workspace,
                                const FmetricsImg *const ref,
                                const FmetricsImg *const dis,
                                double *const result) {
    if (!result || !ref || !dis || !ref->data || !dis->data)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    FmetricsErr err = fmetrics_validate_rgb(ref);
    if (err || (err = fmetrics_validate_rgb(dis))) return err;
    if (ref->width != dis->width || ref->height != dis->height)
        return FMETRICS_ERR_DIMENSION_MISMATCH;
    if (ref->width < 161 || ref->height < 161)
        return FMETRICS_ERR_IWSSIM_IMG_TOO_SMALL;
    if (!workspace) return FMETRICS_ERR_INVALID_ARGUMENT;
    if (ref->width > (SIZE_MAX - 262144) / 32 / ref->height)
        return FMETRICS_ERR_OUT_OF_MEMORY;
    if (fmetrics_same_pixels(ref, dis)) {
        *result = 1;
        return FMETRICS_OK;
    }
    if (!workspace_reserve(workspace,
                           iwssim_scratch_size(ref->width, ref->height)))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    ScratchBuffer *scratch = &workspace->scratch;
    float kernel[12] = {0};
    double ksum = 0, dk[11], wmcs[5] = {0}, score = 1;
    for (int x = 0; x < 11; x++)
        ksum += (dk[x] = exp(-((x - 5.0) * (x - 5.0)) / (2 * SIGMA * SIGMA)));
    for (int x = 0; x < 11; x++) kernel[x] = (float)(dk[x] / ksum);
    bool hdr = ref->hdr || dis->hdr;
    Pyr ref_pyr = {0}, dis_pyr = {0};
    if (!pyramid_build(ref, &ref_pyr, scratch, hdr) ||
        !pyramid_build(dis, &dis_pyr, scratch, hdr))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int s = 0; s < 4; s++)
        if (!score_scale_iw(&ref_pyr, &dis_pyr, s, kernel, &wmcs[s], scratch))
            return FMETRICS_ERR_OUT_OF_MEMORY;
    if (!score_scale_coarsest(&ref_pyr.coarsest, &dis_pyr.coarsest, kernel,
                              &wmcs[4], scratch))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int s = 0; s < 5; s++) score *= pow(fabs(wmcs[s]), MS_SSIM_WEIGHTS[s]);
    if (!fmetrics_finite(score)) return FMETRICS_ERR_INVALID_ARGUMENT;
    *result = fclip(score, 0, 1);
    return FMETRICS_OK;
}
