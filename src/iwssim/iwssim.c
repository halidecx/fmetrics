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
#include "../common/util.h"
#include "../fmetrics.h"
#include "internal.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define IW_FP16 1
#define IW_VW 8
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
#define IW_VW FM_VW
#define IWSSIM_TILE_W 160
#define IWSSIM_STRIDE 176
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

static inline IW_AINLINE float ss_quad(const float v[10],
                                       const float *restrict mp, int nf) {
    float ss = 0;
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

static IW_NOINLINE void local_stats_vrow1(const iw_band_t *restrict ls_base,
                                          int y0, iw_band_t *restrict go,
                                          iw_band_t *restrict vo, int n) {
    size_t st = IWSSIM_STRIDE, s5 = 5 * st;
    const iw_band_t *r0 = ls_base + (size_t)(y0 & 7) * s5;
    const iw_band_t *r1 = ls_base + (size_t)((y0 + 1) & 7) * s5;
    const iw_band_t *r2 = ls_base + (size_t)((y0 + 2) & 7) * s5;
    float tol = IW_FP16 ? TOL / 256.0f : TOL;
    for (int x = 0; x < n; x++) {
        float s[5];
        for (int c = 0; c < 5; c++)
            s[c] = (float)r0[c * st + x] + (float)r1[c * st + x] +
                   (float)r2[c * st + x];
        float mx = s[0] * INV9, my = s[1] * INV9, cov = s[2] * INV9 - mx * my;
        float sx = fmaxf(0, s[3] * INV9 - mx * mx);
        float sy = fmaxf(0, s[4] * INV9 - my * my);
        float g = cov / (sx + tol), vv = fmaxf(0, sy - g * cov);
        if (sx < tol) g = 0, vv = sy;
        if (sy < tol) g = 0, vv = 0;
        go[x] = (iw_band_t)g; vo[x] = (iw_band_t)vv;
    }
}

static void expand_add(const iw_band_t *restrict a, const iw_band_t *restrict b,
                       int w, const double *s, double sg, double out[9]) {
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

static void diff_row_lags_add(const iw_band_t *restrict a,
                              const iw_band_t *restrict b, int w, double sg,
                              double out[9]) {
    double s[5] = {0};
    for (int c = 0; c < w - 2; c++) {
        double a0 = a[c], b0 = b[c];
        s[0] += a[c + 2] * b0; s[1] += a[c + 1] * b0; s[2] += a0 * b0;
        s[3] += a0 * b[c + 1]; s[4] += a0 * b[c + 2];
    }
    expand_add(a, b, w, s, sg, out);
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
                float *ro = rr[gl % 5], se = 0;
                ro[0] = K[2] * sr[0] + 2 * K[1] * sr[1] + 2 * K[0] * sr[2];
                for (int x = 1; x < ow - 1; x++)
                    ro[x] = K[2] * sr[2 * x] + K[1] * (sr[2 * x - 1] +
                            sr[2 * x + 1]) + K[0] * (sr[2 * x - 2] +
                            sr[2 * x + 2]);
                for (int k = 0; k < 5; k++)
                    se += K[k] * sr[reflect_index(2 * ow - 4 + k, w)];
                ro[ow - 1] = se;
            }
            float *dr = g_out + (size_t)el * ow, *eh = er[el % 3];
            const float *r[5];
            for (int k = 0; k < 5; k++) r[k] = rr[sy[k] % 5];
            for (int x = 0; x < ow; x++)
                dr[x] = K[2] * r[2][x] + K[1] * (r[1][x] + r[3][x]) +
                        K[0] * (r[0][x] + r[4][x]);
            eh[0] = K[2] * dr[0] + 2 * K[0] * dr[1];
            eh[1] = K[1] * (dr[0] + dr[1]);
            for (int x = 1; x < ow - 1; x++)
                eh[2 * x] = K[2] * dr[x] + K[0] * (dr[x - 1] + dr[x + 1]),
                eh[2 * x + 1] = K[1] * (dr[x] + dr[x + 1]);
            eh[2 * ow - 2] = K[2] * dr[ow - 1] + 2 * K[0] * dr[ow - 2];
            if (w == 2 * ow) eh[w - 1] = K[1] * (dr[ow - 1] + dr[ow - 2]);
        }
        int y0 = 2 * j;
        const float *ep = er[sp % 3], *ec = er[j % 3], *en = er[sn % 3];
        const float *s0 = img ? gr[y0 & 7] : g_in + (size_t)y0 * w;
        const float *s1 = img ? gr[(y0 + 1) & 7] : s0 + w;
        iw_band_t *d0 = l_out + (size_t)y0 * w;
        for (int x = 0; x < w; x++)
            d0[x] = IW_PUT_L(s0[x] - (K[2] * ec[x] + K[0] * (ep[x] + en[x])));
        for (int x = 0; y0 + 1 < h && x < w; x++)
            d0[w + x] = IW_PUT_L(s1[x] - K[1] * (ec[x] + en[x]));
    }
    scratch_reset(scratch, mark);
    return true;
}

static void compute_ev_mp(double a[10][10], int nf, float ev[12],
                          float mp10[56]) {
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
            double vp = v[k][p], vq = v[k][q], kp = a[k][p], kq = a[k][q];
            if (k != p && k != q)
                a[k][p] = a[p][k] = c * kp - s * kq,
                a[k][q] = a[q][k] = s * kp + c * kq;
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
    for (int r = 0, mi = 0; r < nf; r++, mi += nf < 10)
        for (int c = r; c < nf; c++) {
            double s = 0;
            for (int k = 0; k < nf; k++) s += v[r][k] * v[c][k] * il[k];
            mp10[mi++] = (float)((r == c ? 1 : 2) * s / nf);
        }
}

static bool score_scale_coarsest(const ImageD *ref, const ImageD *dis,
                                 const double k[11], double *out_wmcs,
                                 ScratchBuffer *scratch) {
    int w = ref->width, h = ref->height, ow = w - 10, oh = h - 10;
    ScratchMark mark = scratch_mark(scratch);
    double *p = scratch_alloc(scratch, (85 * (size_t)ow + 5 * (size_t)w) * 8);
    if (!p) return false;
    double *gh[5][16], *vo[5], *src[5], sum = 0;
    for (int c = 0; c < 5; c++)
        for (int r = 0; r < 16; r++, p += ow) gh[c][r] = p;
    for (int c = 0; c < 5; c++, p += ow) vo[c] = p;
    for (int c = 0; c < 5; c++, p += w) src[c] = p;
    for (int yr = 0; yr < h; yr++) {
        const float *rr = ref->data + (size_t)yr * w;
        const float *dr = dis->data + (size_t)yr * w;
        for (int x = 0; x < w; x++) {
            double r = rr[x], d = dr[x];
            src[0][x] = r; src[1][x] = d;
            src[2][x] = r * d; src[3][x] = r * r; src[4][x] = d * d;
        }
        for (int c = 0; c < 5; c++)
            for (int x = 0; x < ow; x++) {
                double a = k[5] * src[c][x + 5];
                for (int i = 0; i < 5; i++)
                    a += k[i] * (src[c][x + i] + src[c][x + 10 - i]);
                gh[c][yr & 15][x] = a;
            }
        if (yr < 10) continue;
        for (int c = 0; c < 5; c++) {
            const double *r[11];
            for (int i = 0; i < 11; i++) r[i] = gh[c][(yr - 10 + i) & 15];
            for (int x = 0; x < ow; x++) {
                double a = k[5] * r[5][x];
                for (int i = 0; i < 5; i++)
                    a += k[i] * (r[i][x] + r[10 - i][x]);
                vo[c][x] = a;
            }
        }
        for (int x = 0; x < ow; x++) {
            double u1 = vo[0][x], u2 = vo[1][x];
            sum += ((2 * (vo[2][x] - u1 * u2) + C2) /
                    (fmax(0, vo[3][x] - u1 * u1) +
                     fmax(0, vo[4][x] - u2 * u2) + C2)) *
                   ((2 * u1 * u2 + C1) / (u1 * u1 + u2 * u2 + C1));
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

#define BINOM5_S16(r0, r1, r2, r3, r4) vrhaddq_s16( \
    vrhaddq_s16(vhaddq_s16(vhaddq_s16(r0, r4), r2), r2), vhaddq_s16(r1, r3))
#define EXPEV_S16(p, c, n) vrhaddq_s16(vhaddq_s16(vhaddq_s16(p, n), c), c)

static inline IW_AINLINE f16x8 hblur8_f16(const f16 *restrict s, f16x8 p[3],
                                          f16 *restrict ld, f16x8 kv, int o) {
    f16x8 a3 = vld1q_f16(s + 3), a4 = vld1q_f16(s + 4), a5 = vld1q_f16(s + 5);
    f16x8 a6 = vld1q_f16(s + 6), a7 = vld1q_f16(s + 7), b0 = vld1q_f16(s + 8);
    f16x8 b1 = vld1q_f16(s + 9), b2 = vld1q_f16(s + 10);
    f16x8 s46 = vaddq_f16(a4, a6);
    if (ld) vst1q_f16(ld + o, vaddq_f16(s46, a5));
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
        for (; x + 16 <= tw; x += 16)
            vst1q_f16(gd + x, hblur8_f16(s + x, p, ld, kv, x)),
            vst1q_f16(gd + x + 8, hblur8_f16(s + x + 8, p, ld, kv, x + 8));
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

static IW_NOINLINE void gauss11_hblur_ls_f16(const f16 *restrict s, int tw,
    f16 *restrict g, f16 *restrict l, f16x8 kv) {
    gauss11_hblur_f16(s, tw, g, l, kv);
}
static IW_NOINLINE void gauss11_hblur_nols_f16(const f16 *restrict s, int tw,
    f16 *restrict g, f16x8 kv) { gauss11_hblur_f16(s, tw, g, NULL, kv); }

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
    float c2s = C2 / 256.0f;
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
        local_stats_vrow1(ls_base + x, y0 + k, g[k] + x, v[k] + x, n - x);
}

static inline void scale_row_f16(const f16 *restrict src, f16 *restrict dst,
                                 int n, float sc) {
    f16x8 vs = vdupq_n_f16((f16)sc);
    int x = 0;
    for (; x + 8 <= n; x += 8)
        vst1q_f16(dst + x, vmulq_f16(vld1q_f16(src + x), vs));
    for (; x < n; x++) dst[x] = (f16)((float)src[x] * sc);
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
        for (int i = 0; i < 12; i++) a[i] = vld1q_f16(h[i / 3] + x + i % 3);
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
                for (int i = 0; i < 9; i++) v[i] = (float)h[r + i/3][x + i%3];
                v[9] = (float)hp[r][x]; o[r][x] = (f16)ss_quad(v, mpf, 10);
            }
    }
}

static inline f32x4 add_f16_to_f32(f32x4 d, f16x8 s) {
    return vaddq_f32(d, vaddq_f32(vcvt_f32_f16(vget_low_f16(s)),
                                  vcvt_high_f32_f16(s)));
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
#else
#if FM_X86
#if FM_AVX2
#define IW_CMPGE(a, b) _mm256_cmp_ps((a), (b), _CMP_GE_OQ)
#define IW_SRL3(a) _mm256_srli_epi32(FM_CAST_FI(a), 3)
#define IW_I16W 16
#define I16_LD(p) _mm256_loadu_si256((const __m256i *)(p))
#define I16_ST(p, v) _mm256_storeu_si256((__m256i *)(p), (v))
#define I16_ADD(a, b) _mm256_add_epi16((a), (b))
#define I16_SUB(a, b) _mm256_sub_epi16((a), (b))
#define I16_AVG(a, b) _mm256_avg_epu16((a), (b))
#define I16_SRL1(a) _mm256_srli_epi16((a), 1)
#define IW_INTST(p, e, o) do { \
    fm_vf _l = _mm256_unpacklo_ps(e, o), _h = _mm256_unpackhi_ps(e, o); \
    FM_ST(p, _mm256_permute2f128_ps(_l, _h, 0x20)); \
    FM_ST((p) + 8, _mm256_permute2f128_ps(_l, _h, 0x31)); \
} while (0)
#define IW_ALN(a, b, n) FM_CAST_IF(_mm256_alignr_epi8( \
    FM_CAST_FI(a), FM_CAST_FI(b), (n)))
static inline IW_AINLINE fm_vf iw_hb7_v(fm_vf lo, fm_vf c, fm_vf hi,
                                        const fm_vf k[4], fm_vf *ls) {
    fm_vf s1 = FM_ADD(IW_ALN(c, lo, 12), IW_ALN(hi, c, 4));
    if (ls) *ls = FM_ADD(s1, c);
    fm_vf o = FM_FMA(FM_MUL(c, k[3]), k[2], s1);
    o = FM_FMA(o, k[1], FM_ADD(IW_ALN(c, lo, 8), IW_ALN(hi, c, 8)));
    return FM_FMA(o, k[0], FM_ADD(IW_ALN(c, lo, 4), IW_ALN(hi, c, 12)));
}
#undef IW_ALN
static inline IW_AINLINE void iw_deint16(const int16_t *p, fm_vi *e, fm_vi *o) {
    __m256i sh = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    fm_vi a = _mm256_shuffle_epi8(I16_LD(p), sh);
    fm_vi b = _mm256_shuffle_epi8(I16_LD(p + 16), sh);
    fm_vi lo = _mm256_permute2x128_si256(a, b, 0x20);
    fm_vi hi = _mm256_permute2x128_si256(a, b, 0x31);
    *e = _mm256_unpacklo_epi64(lo, hi); *o = _mm256_unpackhi_epi64(lo, hi);
}
static inline IW_AINLINE void iw_sh12_16(fm_vi a, fm_vi b, fm_vi *s1,
                                         fm_vi *s2) {
    fm_vi ab = _mm256_permute2x128_si256(a, b, 0x21);
    *s1 = _mm256_alignr_epi8(ab, a, 2);
    if (s2) *s2 = _mm256_alignr_epi8(ab, a, 4);
}
static inline IW_AINLINE void iw_intst16(int16_t *p, fm_vi e, fm_vi o) {
    fm_vi lo = _mm256_unpacklo_epi16(e, o), hi = _mm256_unpackhi_epi16(e, o);
    I16_ST(p, _mm256_permute2x128_si256(lo, hi, 0x20));
    I16_ST(p + 16, _mm256_permute2x128_si256(lo, hi, 0x31));
}
static inline IW_AINLINE void iw_st_i16_f32(float *dst, fm_vi vi, fm_vf vsc) {
    FM_ST(dst, FM_MUL(FM_CVT_IF(_mm256_cvtepi16_epi32(
        _mm256_castsi256_si128(vi))), vsc));
    FM_ST(dst + 8, FM_MUL(FM_CVT_IF(_mm256_cvtepi16_epi32(
        _mm256_extracti128_si256(vi, 1))), vsc));
}
#else
#define IW_CMPGE(a, b) _mm_cmpge_ps((a), (b))
#define IW_SRL3(a) _mm_srli_epi32(FM_CAST_FI(a), 3)
#define IW_I16W 8
#define I16_LD(p) _mm_loadu_si128((const __m128i *)(p))
#define I16_ST(p, v) _mm_storeu_si128((__m128i *)(p), (v))
#define I16_ADD(a, b) _mm_add_epi16((a), (b))
#define I16_SUB(a, b) _mm_sub_epi16((a), (b))
#define I16_AVG(a, b) _mm_avg_epu16((a), (b))
#define I16_SRL1(a) _mm_srli_epi16((a), 1)
#define IW_INTST(p, e, o) do { \
    FM_ST(p, _mm_unpacklo_ps(e, o)); FM_ST((p) + 4, _mm_unpackhi_ps(e, o)); \
} while (0)
static inline IW_AINLINE fm_vf iw_hb7_v(fm_vf m, fm_vf c, fm_vf n,
                                        const fm_vf k[4], fm_vf *ls) {
    fm_vf m2 = _mm_shuffle_ps(m, c, 0x4e), p2 = _mm_shuffle_ps(c, n, 0x4e);
    fm_vf m1 = _mm_shuffle_ps(m2, c, 0x99), p1 = _mm_shuffle_ps(c, p2, 0x99);
    fm_vf m3 = _mm_shuffle_ps(m, m2, 0x99), p3 = _mm_shuffle_ps(p2, n, 0x99);
    fm_vf s1 = FM_ADD(m1, p1);
    if (ls) *ls = FM_ADD(s1, c);
    fm_vf o = FM_FMA(FM_MUL(c, k[3]), k[2], s1);
    return FM_FMA(FM_FMA(o, k[1], FM_ADD(m2, p2)), k[0], FM_ADD(m3, p3));
}
static inline IW_AINLINE void iw_deint16(const int16_t *p, fm_vi *e, fm_vi *o) {
    fm_vi a = I16_LD(p), b = I16_LD(p + 8), m = _mm_set1_epi32(0xffff);
    *e = _mm_packs_epi32(_mm_and_si128(a, m), _mm_and_si128(b, m));
    *o = _mm_packs_epi32(_mm_srli_epi32(a, 16), _mm_srli_epi32(b, 16));
}
static inline IW_AINLINE void iw_sh12_16(fm_vi a, fm_vi b, fm_vi *s1,
                                         fm_vi *s2) {
    *s1 = _mm_or_si128(_mm_srli_si128(a, 2), _mm_slli_si128(b, 14));
    if (s2) *s2 = _mm_or_si128(_mm_srli_si128(a, 4), _mm_slli_si128(b, 12));
}
static inline IW_AINLINE void iw_intst16(int16_t *p, fm_vi e, fm_vi o) {
    I16_ST(p, _mm_unpacklo_epi16(e, o));
    I16_ST(p + 8, _mm_unpackhi_epi16(e, o));
}
static inline IW_AINLINE void iw_st_i16_f32(float *dst, fm_vi vi, fm_vf vsc) {
    fm_vi sg = _mm_cmpgt_epi16(_mm_setzero_si128(), vi);
    FM_ST(dst, FM_MUL(FM_CVT_IF(_mm_unpacklo_epi16(vi, sg)), vsc));
    FM_ST(dst + 4, FM_MUL(FM_CVT_IF(_mm_unpackhi_epi16(vi, sg)), vsc));
}
#endif
#define VH_U16(a, b) I16_SRL1(I16_ADD((a), (b)))
#define BINOM5_X86(r0, r1, r2, r3, r4) \
    I16_AVG(I16_AVG(VH_U16(VH_U16(r0, r4), r2), r2), VH_U16(r1, r3))
#define EXPEV_X86(p, c, n) I16_AVG(VH_U16(VH_U16(p, n), c), c)
#endif

typedef struct {
    float mp10[56], ev[12];
#if FM_X86
    fm_vf mpv[55], vev[10];
#endif
} IwScaleP;

static IW_NOINLINE void gauss7_vblur4_f32(const float *restrict ring, int y0,
                                          float *const d[4], int n,
                                          const float *restrict k) {
    const float *r[10];
    for (int i = 0; i < 10; i++)
        r[i] = ring + (size_t)((y0 + 2 + i) & 15) * IWSSIM_STRIDE;
    int x = 0;
#if FM_X86
    fm_vf kv[3] = {FM_SET(k[1]), FM_SET(k[2]), FM_SET(k[3])};
    for (; x + FM_VW <= n; x += FM_VW) {
        fm_vf v[10], a[4];
        for (int i = 0; i < 4; i++)
            a[i] = FM_MUL(kv[2], (v[i + 3] = FM_LD(r[i + 3] + x)));
        for (int l = 2; l >= 0; l--) {
            v[l] = FM_LD(r[l] + x); v[9 - l] = FM_LD(r[9 - l] + x);
            for (int i = 0; i < 4; i++) {
                fm_vf s = FM_ADD(v[l + i], v[6 - l + i]);
                a[i] = l ? FM_FMA(a[i], kv[l - 1], s) : FM_ADD(a[i], s);
            }
        }
        for (int i = 0; i < 4; i++) FM_ST(d[i] + x, a[i]);
    }
#endif
    for (; x < n; x++)
        for (int i = 0; i < 4; i++)
            d[i][x] = k[3] * r[i + 3][x] + k[2] * (r[i + 2][x] + r[i + 4][x]) +
                      k[1] * (r[i + 1][x] + r[i + 5][x]) +
                      r[i][x] + r[i + 6][x];
}

static IW_NOINLINE void cs_row4_from_f32(float *const v[4][4],
                                         float *const cs[4], int nrows, int n) {
#if FM_X86
    fm_vf vc2 = FM_SET(C2), vz = FM_ZERO(), v2 = FM_SET(2.0f);
#endif
    for (int k = 0; k < nrows; k++) {
        const float *m1 = v[0][k], *m2 = v[1][k], *crd = v[2][k];
        const float *cd2 = v[3][k];
        float *o = cs[k];
        int x = 0;
#if FM_X86
        for (; x + FM_VW <= n; x += FM_VW) {
            fm_vf u1 = FM_LD(m1 + x), u2 = FM_LD(m2 + x), md = FM_SUB(u1, u2);
            fm_vf cn = FM_FMA(vc2, v2, FM_FMS(FM_LD(crd + x), u1, u2));
            fm_vf dv = FM_MAX(vz, FM_FMS(FM_LD(cd2 + x), md, md));
            FM_ST(o + x, FM_MUL(cn, fm_rcp(FM_ADD(cn, dv))));
        }
#endif
        for (; x < n; x++) {
            float u1 = m1[x], u2 = m2[x], md = u1 - u2;
            float cn = 2 * (crd[x] - u1 * u2) + C2;
            o[x] = cn / (cn + fmaxf(0, cd2[x] - md * md));
        }
    }
}

static inline IW_AINLINE void load_tile_row_core(
    const float *restrict rr, const float *restrict dr, int tw, int gs,
    float *const gh[4][16], float *restrict lp, const float *restrict k,
    bool dl) {
    size_t st = IWSSIM_STRIDE;
    float *g0 = gh[0][gs], *g1 = gh[1][gs], *g2 = gh[2][gs], *g3 = gh[3][gs];
    int x = 0;
#if FM_X86
    int vlim = tw + 5 - 2 * FM_VW;
    if (vlim >= 0) {
        fm_vf kv[4] = {FM_SET(k[0]), FM_SET(k[1]), FM_SET(k[2]), FM_SET(k[3])};
        const float *a = rr + 5, *b = dr + 5;
        fm_vf a0, b0;
        if (FM_VW == 8) {
            float pa[8] = {0, 0, 0, rr[0], rr[1], rr[2], rr[3], rr[4]};
            float pb[8] = {0, 0, 0, dr[0], dr[1], dr[2], dr[3], dr[4]};
            a0 = FM_LD(pa); b0 = FM_LD(pb);
        } else a0 = FM_LD(a - 4), b0 = FM_LD(b - 4);
        fm_vf a1 = FM_LD(a), b1 = FM_LD(b), c0 = FM_MUL(a0, b0);
        fm_vf c1 = FM_MUL(a1, b1), t0 = FM_SUB(a0, b0), t1 = FM_SUB(a1, b1);
        fm_vf d0 = FM_MUL(t0, t0), d1 = FM_MUL(t1, t1);
#if FM_AVX2
        fm_vf clo = _mm256_permute2f128_ps(c0, c1, 0x21);
        fm_vf dlo = _mm256_permute2f128_ps(d0, d1, 0x21);
#endif
#define HB7S(s, v1, gd, ld) do { \
        fm_vf s1 = FM_ADD(FM_LD((s) + x - 1), FM_LD((s) + x + 1)); \
        if (dl) FM_ST((ld) + x, FM_ADD(s1, (v1))); \
        fm_vf o = FM_FMA(FM_FMA(FM_MUL((v1), kv[3]), kv[2], s1), kv[1], \
                         FM_ADD(FM_LD((s) + x - 2), FM_LD((s) + x + 2))); \
        FM_ST((gd) + x, FM_FMA(o, kv[0], FM_ADD(FM_LD((s) + x - 3), \
                                                FM_LD((s) + x + 3)))); \
    } while (0)
        for (; x <= vlim; x += FM_VW) {
            fm_vf an = FM_LD(a + x + FM_VW), bn = FM_LD(b + x + FM_VW);
            HB7S(a, a1, g0, lp); HB7S(b, b1, g1, lp + st);
            fm_vf cn = FM_MUL(an, bn), df = FM_SUB(an, bn);
            fm_vf dn = FM_MUL(df, df), ls2;
#if FM_AVX2
            fm_vf chi = _mm256_permute2f128_ps(c1, cn, 0x21);
            fm_vf dhi = _mm256_permute2f128_ps(d1, dn, 0x21);
            FM_ST(g2 + x, iw_hb7_v(clo, c1, chi, kv, dl ? &ls2 : NULL));
            FM_ST(g3 + x, iw_hb7_v(dlo, d1, dhi, kv, NULL));
            clo = chi; dlo = dhi;
#else
            FM_ST(g2 + x, iw_hb7_v(c0, c1, cn, kv, dl ? &ls2 : NULL));
            FM_ST(g3 + x, iw_hb7_v(d0, d1, dn, kv, NULL));
            c0 = c1; d0 = d1;
#endif
            if (dl) FM_ST(lp + 2 * st + x, ls2);
            a1 = an; b1 = bn; c1 = cn; d1 = dn;
        }
#undef HB7S
#define SQ3(p, q) do { fm_vf u = FM_LD((p)-1), v = FM_LD(p), w = FM_LD((p)+1); \
    FM_ST(q, FM_FMA(FM_FMA(FM_MUL(u, u), v, v), w, w)); } while (0)
        for (int i = 0; dl && i < x; i += FM_VW) {
            SQ3(a + i, lp + 3 * st + i); SQ3(b + i, lp + 4 * st + i);
        }
#undef SQ3
    }
#endif
    for (; x < tw; x++) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, l[5] = {0};
        for (int j = -3; j <= 3; j++) {
            float ra = rr[x + 5 + j], db = dr[x + 5 + j], df = ra - db;
            float w = k[3 - (j < 0 ? -j : j)];
            s0 += w * ra; s1 += w * db; s2 += w * ra * db; s3 += w * df * df;
            if (dl && j >= -1 && j <= 1)
                l[0] += ra, l[1] += db, l[2] += ra * db,
                l[3] += ra * ra, l[4] += db * db;
        }
        g0[x] = s0; g1[x] = s1; g2[x] = s2; g3[x] = s3;
        for (int c = 0; dl && c < 5; c++) lp[c * st + x] = l[c];
    }
}

static IW_NOINLINE void load_tile_row_f32(
    const float *restrict rr, const float *restrict dr, int tw, int yr,
    int ls_end, float *const gh[4][16], float *restrict ls_base,
    const float *restrict k) {
    float *lp = ls_base + (size_t)(yr & 7) * 5 * IWSSIM_STRIDE;
    if (yr >= 4 && yr < ls_end)
        load_tile_row_core(rr, dr, tw, yr & 15, gh, lp, k, true);
    else load_tile_row_core(rr, dr, tw, yr & 15, gh, lp, k, false);
}

static IW_NOINLINE void local_stats_vrow4_f32(const float *restrict ls_base,
                                              int y0, float *const g[4],
                                              float *const v[4], int n) {
    int x = 0;
#if FM_X86
    size_t st = IWSSIM_STRIDE, s5 = 5 * st;
    const float *r[6];
    for (int i = 0; i < 6; i++) r[i] = ls_base + (size_t)((y0 + i) & 7) * s5;
    float *go[4] = {g[0], g[1], g[2], g[3]}, *vo[4] = {v[0], v[1], v[2], v[3]};
    fm_vf v9 = FM_SET(INV9), vz = FM_ZERO(), vt = FM_SET(TOL);
    for (; x + FM_VW <= n; x += FM_VW) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (int p = 0; p < 4; p += 2) {
            fm_vf s[2][5];
            for (int c = 0; c < 5; c++) {
                size_t o = (size_t)c * st + (size_t)x;
                fm_vf m = FM_ADD(FM_LD(r[p + 1] + o), FM_LD(r[p + 2] + o));
                s[0][c] = FM_ADD(FM_LD(r[p] + o), m);
                s[1][c] = FM_ADD(m, FM_LD(r[p + 3] + o));
            }
            for (int k = 0; k < 2; k++) {
                fm_vf mx = FM_MUL(s[k][0], v9), my = FM_MUL(s[k][1], v9);
                fm_vf cov = FM_FMS(FM_MUL(s[k][2], v9), mx, my);
                fm_vf sx = FM_MAX(vz, FM_FMS(FM_MUL(s[k][3], v9), mx, mx));
                fm_vf sy = FM_MAX(vz, FM_FMS(FM_MUL(s[k][4], v9), my, my));
                fm_vf xok = IW_CMPGE(sx, vt), yok = IW_CMPGE(sy, vt);
                fm_vf gv = FM_AND(FM_AND(xok, yok),
                                  FM_MUL(cov, fm_rcp(FM_ADD(sx, vt))));
                FM_ST(go[p + k] + x, gv);
                FM_ST(vo[p + k] + x,
                      FM_AND(yok, FM_MAX(vz, FM_FMS(sy, gv, cov))));
            }
        }
    }
#endif
    for (int k = 0; x < n && k < 4; k++)
        local_stats_vrow1(ls_base + x, y0 + k, g[k] + x, v[k] + x, n - x);
}

static IW_NOINLINE void ss_tile_10_2rows_f32(
    const float *const h[4], float *const hp[2], float *const o[2], int n,
    const IwScaleP *restrict sp) {
    int x = 0;
#if FM_X86
    fm_vf vz = FM_ZERO();
    for (int r = 0; r < 2; r++) {
        const float *h0 = h[r], *h1 = h[r + 1], *h2 = h[r + 2], *pr = hp[r];
        float *dst = o[r];
        int xi = 0;
        for (; xi + FM_VW <= n; xi += FM_VW) {
            const fm_vf *m = sp->mpv;
            __asm__ __volatile__("" : "+r"(m));
            fm_vf v[10] = {FM_LD(h0 + xi), FM_LD(h0 + xi + 1),
                           FM_LD(h0 + xi + 2), FM_LD(h1 + xi),
                           FM_LD(h1 + xi + 1), FM_LD(h1 + xi + 2),
                           FM_LD(h2 + xi), FM_LD(h2 + xi + 1),
                           FM_LD(h2 + xi + 2), FM_LD(pr + xi)};
            fm_vf s[2] = {vz, vz};
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int i = 0, k = 0; i < 10; i++) {
                fm_vf t = FM_MUL(v[i], m[k++]);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                for (int j = i + 1; j < 10; j++, k++) t = FM_FMA(t, v[j], m[k]);
                s[i & 1] = i < 2 ? FM_MUL(v[i], t) : FM_FMA(s[i & 1], v[i], t);
            }
            FM_ST(dst + xi, FM_MAX(vz, FM_ADD(s[0], s[1])));
        }
        x = xi;
    }
#endif
    for (; x < n; x++)
        for (int r = 0; r < 2; r++) {
            float v[10];
            for (int i = 0; i < 9; i++) v[i] = h[r + i / 3][x + i % 3];
            v[9] = hp[r][x]; o[r][x] = ss_quad(v, sp->mp10, 10);
        }
}

static IW_NOINLINE void iw_combine_tile4_f32(
    float *const ssa[4], float *const ga[4], float *const vva[4],
    float *const csa[4], int nrows, int n, const IwScaleP *restrict sp, int nf,
    double acc[3]) {
#if FM_X86
    fm_vf vone = FM_SET(1.0f), v2_5 = FM_SET(2.5f), vtol = FM_SET(TOL);
    fm_vf vscl = FM_SET(8.0f / 8388608.0f), maxp = vone;
    fm_vf a0 = FM_ZERO(), a1 = a0, a2 = a0;
    fm_vi v3b = FM_ISET(3 * (0x3f800000 >> 3));
    bool has10 = nf == 10, ok = true;
    for (int r = 0; r < nrows; r++) {
        const float *ssr = ssa[r], *gr = ga[r], *vvr = vva[r], *csr = csa[r];
        int x = 0;
#define F(i) FM_FMA(base, A, ve[i])
        for (; x + FM_VW <= n; x += FM_VW) {
            const fm_vf *ve = sp->vev;
            __asm__ __volatile__("" : "+r"(ve));
            fm_vf g = FM_LD(gr + x), cs = FM_LD(csr + x);
            fm_vf base = FM_FMA(vone, FM_LD(vvr + x), v2_5);
            fm_vf A = FM_MUL(FM_LD(ssr + x), FM_FMA(base, g, g)), f1 = F(1);
            maxp = FM_MAX(maxp, f1);
            fm_vi isum = IW_SRL3(FM_MUL(FM_MUL(F(0), f1), FM_MUL(F(2), F(3))));
            isum = FM_IADD(isum, IW_SRL3(FM_MUL(FM_MUL(F(4), F(5)),
                                                FM_MUL(F(6), F(7)))));
            isum = FM_ISUB(FM_IADD(isum, IW_SRL3(
                has10 ? FM_MUL(F(8), F(9)) : F(8))), v3b);
            fm_vf infow = FM_MUL(FM_CVT_IF(isum), vscl);
            fm_vf iw = FM_AND(IW_CMPGE(infow, vtol), infow);
            a0 = FM_FMA(a0, cs, iw); a1 = FM_ADD(a1, iw); a2 = FM_ADD(a2, cs);
        }
#undef F
        for (; x < n; x++)
            iw_combine_px(gr[x], vvr[x], ssr[x], csr[x], nf, sp->ev, acc);
    }
    uint32_t mb[FM_VW];
    memcpy(mb, &maxp, sizeof(mb));
    for (int i = 0; i < FM_VW; i++) if (mb[i] >= 0x4e700000u) ok = false;
    if (__builtin_expect(ok, 1)) {
        acc[0] += fm_hsum(a0); acc[1] += fm_hsum(a1); acc[2] += fm_hsum(a2);
        return;
    }
    int m = n & ~(FM_VW - 1);
#else
    int m = n;
#endif
    for (int r = 0; r < nrows; r++)
        for (int x = 0; x < m; x++)
            iw_combine_px(ga[r][x], vva[r][x], ssa[r][x], csa[r][x], nf,
                          sp->ev, acc);
}
#endif

#if IW_FP16
typedef f16x8 iw_bv;
#define B_LD(p) vld1q_f16(p)
#define B_ST(p, v) vst1q_f16((p), (v))
#define B_SET(x) vdupq_n_f16((f16)(x))
#define B_SUB(a, b) vsubq_f16((a), (b))
#define B_MUL(a, b) vmulq_f16((a), (b))
#define B_FMA(a, b, c) vfmaq_f16((a), (b), (c))
#define B_INTST(p, e, o) vst2q_f16((p), ((float16x8x2_t){{(e), (o)}}))
#elif FM_X86
typedef fm_vf iw_bv;
#define B_LD(p) FM_LD(p)
#define B_ST(p, v) FM_ST((p), (v))
#define B_SET(x) FM_SET(x)
#define B_SUB(a, b) FM_SUB((a), (b))
#define B_MUL(a, b) FM_MUL((a), (b))
#define B_FMA(a, b, c) FM_FMA((a), (b), (c))
#define B_INTST(p, e, o) IW_INTST((p), (e), (o))
#endif

static bool enlarge2_horiz(const iw_band_t *src, int sw, int sh, int ow,
                           iw_band_t **out_tmp, ScratchBuffer *scratch) {
    iw_band_t *tmp = scratch_alloc(scratch,
                                   (size_t)ow * (size_t)sh * sizeof(*tmp));
    if (!tmp) return false;
    *out_tmp = tmp;
    ScratchMark m = scratch_mark(scratch);
    Enlarge2Coeff *xc = scratch_alloc(scratch, (size_t)ow * sizeof(*xc));
    if (!xc) return false;
    int xe = 2 * (ow - 1) == 4 * sw - 2 ? ow - 1 : ow;
    for (int x = 1; x < xe; x++)
        enlarge2_t1_coeff(sw, 4 * sw - 3, 2 * x - 1, &xc[x]);
#if IW_FP16 || FM_X86
    int bs = 2 * IW_VW;
    iw_band_t *we = scratch_alloc(scratch, (size_t)(ow + bs) * sizeof(*we));
    uint8_t *ok = scratch_alloc(scratch, (size_t)(ow / bs + 2));
    if (!we || !ok) return false;
    iw_band_t *wo = we + ((ow + bs) >> 1);
    for (int b = 0, x = 1; x + bs - 1 < xe; b++, x += bs) {
        int ie = xc[x].i0, io = xc[x + 1].i0;
        ok[b] = (uint8_t)(ie > 0 && io > 0 &&
                          xc[x + bs - 2].i0 == ie + IW_VW - 1 &&
                          xc[x + bs - 2].i1 == ie + IW_VW &&
                          xc[x + bs - 1].i0 == io + IW_VW - 1 &&
                          xc[x + bs - 1].i1 == io + IW_VW);
        for (int k = 0; ok[b] && k < IW_VW; k++)
            we[b * IW_VW + k] = (iw_band_t)xc[x + 2 * k].w,
            wo[b * IW_VW + k] = (iw_band_t)xc[x + 2 * k + 1].w;
    }
#endif
    for (int y = 0; y < sh; y++) {
        const iw_band_t *row = src + (size_t)y * sw;
        iw_band_t *out = tmp + (size_t)y * ow;
        out[0] = out[ow - 1] = 0;
#if IW_FP16 || FM_X86
        for (int b = 0, x = 1; x < xe; b++, x += bs)
            if (x + bs - 1 < xe && ok[b]) {
                const iw_band_t *re = row + xc[x].i0, *ro = row + xc[x + 1].i0;
                iw_bv ae = B_LD(re), ao = B_LD(ro);
                B_INTST(out + x, B_FMA(ae, B_LD(we + b * IW_VW),
                                       B_SUB(B_LD(re + 1), ae)),
                        B_FMA(ao, B_LD(wo + b * IW_VW),
                              B_SUB(B_LD(ro + 1), ao)));
            } else for (int i = x; i < imin(x + bs, xe); i++)
                out[i] = (iw_band_t)((float)row[xc[i].i0] + xc[i].w *
                    ((float)row[xc[i].i1] - (float)row[xc[i].i0]));
#else
        for (int x = 1; x < xe; x++)
            out[x] = row[xc[x].i0] + xc[x].w * (row[xc[x].i1] - row[xc[x].i0]);
#endif
    }
    scratch_reset(scratch, m);
    return true;
}

static inline void enlarge2_vslice2(const iw_band_t *tmp, int tw,
                                    const Enlarge2Coeff *yc, int y,
                                    iw_band_t *restrict o0,
                                    iw_band_t *restrict o1, int x0, int len,
                                    float inv_vs) {
    Enlarge2Coeff c0 = yc[y], c1 = o1 ? yc[y + 1] : c0;
    const iw_band_t *r0 = tmp + (size_t)c0.i0 * tw + x0;
    const iw_band_t *r1 = tmp + (size_t)c0.i1 * tw + x0;
    float w00 = (1 - c0.w) * inv_vs, w01 = c0.w * inv_vs;
    float w10 = (1 - c1.w) * inv_vs, w11 = c1.w * inv_vs;
    bool pair = o1 && c0.i0 == c1.i0 && c0.i1 == c1.i1;
    int x = 0;
#if IW_FP16 || FM_X86
    iw_bv v00 = B_SET(w00), v01 = B_SET(w01);
    iw_bv v10 = B_SET(w10), v11 = B_SET(w11);
    for (; x + IW_VW <= len; x += IW_VW) {
        iw_bv a = B_LD(r0 + x), b = B_LD(r1 + x);
        B_ST(o0 + x, B_FMA(B_MUL(a, v00), b, v01));
        if (pair) B_ST(o1 + x, B_FMA(B_MUL(a, v10), b, v11));
    }
#endif
    for (; x < len; x++) {
        o0[x] = (iw_band_t)((float)r0[x] * w00 + (float)r1[x] * w01);
        if (pair) o1[x] = (iw_band_t)((float)r0[x] * w10 + (float)r1[x] * w11);
    }
    if (o1 && !pair)
        enlarge2_vslice2(tmp, tw, yc, y + 1, o1, NULL, x0, len, inv_vs);
}

static IW_NOINLINE void cov_row_ref2(const iw_band_t *const r[4],
                                     const iw_band_t *const u[4], int w,
                                     double inv_s2, double t0[9], double tm[9],
                                     double tb[9]) {
    static const int cp[5] = {2, 1, 0, 0, 0}, cq[5] = {0, 0, 0, 1, 2};
    int n = w - 2, c = 0;
    double d[15] = {0}, *dst[3] = {t0, tm, tb};
#if IW_FP16
    f32x4 f[13] = {0};
    while (c + 8 <= n) {
        int end = c + 256 <= n ? c + 256 : (n & ~7);
        f16x8 s[13] = {0};
        for (; c < end; c += 8) {
#define PF(i, x0, y0, x1, y1) s[i] = vfmaq_f16(vfmaq_f16(s[i], x0, y0), x1, y1)
            f16x8 a[4][3];
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 3; k++) a[j][k] = vld1q_f16(r[j] + c + k);
            for (int k = 0; k < 3; k++)
                PF(k, a[0][0], a[0][k], a[1][0], a[1][k]);
            for (int k = 0; k < 5; k++)
                PF(3 + k, a[0][cp[k]], a[1][cq[k]], a[1][cp[k]], a[2][cq[k]]),
                PF(8 + k, a[0][cp[k]], a[2][cq[k]], a[1][cp[k]], a[3][cq[k]]);
#undef PF
        }
        for (int i = 0; i < 13; i++) f[i] = add_f16_to_f32(f[i], s[i]);
    }
    for (int i = 0; i < 13; i++) d[i + 2] = vaddvq_f32(f[i]) * inv_s2;
#elif FM_X86
    (void)r; (void)inv_s2;
    const float *r0 = u[0], *r1 = u[1], *r2 = u[2], *r3 = u[3];
    while (c + FM_VW <= n) {
        int end = c + 256 <= n ? c + 256 : (n & ~(FM_VW - 1));
        fm_vf s[8], t[5];
        for (int k = 0; k < 8; k++) s[k] = FM_ZERO();
        for (int k = 0; k < 5; k++) t[k] = FM_ZERO();
#define PF(v, x0, y0, x1, y1) (v) = FM_FMA(FM_FMA((v), (x0), (y0)), (x1), (y1))
        for (int i = c; i < end; i += FM_VW) {
            fm_vf a0 = FM_LD(r0 + i), a1 = FM_LD(r1 + i), a2 = FM_LD(r2 + i);
            fm_vf b0 = FM_LD(r0 + i + 1), b1 = FM_LD(r1 + i + 1);
            fm_vf c0 = FM_LD(r0 + i + 2), c1 = FM_LD(r1 + i + 2);
            PF(s[0], a0, a0, a1, a1); PF(s[1], a0, b0, a1, b1);
            PF(s[2], a0, c0, a1, c1); PF(s[3], c0, a1, c1, a2);
            PF(s[4], b0, a1, b1, a2); PF(s[5], a0, a1, a1, a2);
            PF(s[6], a0, b1, a1, FM_LD(r2 + i + 1));
            PF(s[7], a0, c1, a1, FM_LD(r2 + i + 2));
        }
        for (; c < end; c += FM_VW) {
            fm_vf a0 = FM_LD(r0 + c), a1 = FM_LD(r1 + c);
            fm_vf a2 = FM_LD(r2 + c), a3 = FM_LD(r3 + c);
            PF(t[0], FM_LD(r0 + c + 2), a2, FM_LD(r1 + c + 2), a3);
            PF(t[1], FM_LD(r0 + c + 1), a2, FM_LD(r1 + c + 1), a3);
            PF(t[2], a0, a2, a1, a3);
            PF(t[3], a0, FM_LD(r2 + c + 1), a1, FM_LD(r3 + c + 1));
            PF(t[4], a0, FM_LD(r2 + c + 2), a1, FM_LD(r3 + c + 2));
        }
#undef PF
        for (int k = 0; k < 8; k++) d[k + 2] += fm_hsum(s[k]);
        for (int k = 0; k < 5; k++) d[k + 10] += fm_hsum(t[k]);
    }
#else
    (void)r; (void)inv_s2;
#endif
    for (; c < n; c++) {
        for (int k = 0; k < 3; k++)
            d[k + 2] += (double)u[0][c] * u[0][c + k] +
                        (double)u[1][c] * u[1][c + k];
        for (int k = 0; k < 5; k++)
            d[5 + k] += (double)u[0][c + cp[k]] * u[1][c + cq[k]] +
                        (double)u[1][c + cp[k]] * u[2][c + cq[k]],
            d[10 + k] += (double)u[0][c + cp[k]] * u[2][c + cq[k]] +
                         (double)u[1][c + cp[k]] * u[3][c + cq[k]];
    }
    for (int i = 0; i < 3; i++)
        expand_add(u[0], u[i], w, d + 5 * i, 1, dst[i]),
        expand_add(u[1], u[i + 1], w, NULL, 1, dst[i]);
}

static IW_NOINLINE void cov_row_parent2(
    const iw_band_t *const r[4], const iw_band_t *const u[4],
    const iw_band_t *const p0[2], const iw_band_t *const p1[2],
    const float wv[2], float sc, int w, double inv_s2, double pc[10]) {
    int n = w - 2, c = 0;
#if IW_FP16 || FM_X86
    bool same = p0[0] == p0[1] && p1[0] == p1[1];
    iw_bv v0[2] = {B_SET((1 - wv[0]) * sc), B_SET((1 - wv[1]) * sc)};
    iw_bv v1[2] = {B_SET(wv[0] * sc), B_SET(wv[1] * sc)};
#if IW_FP16
    f32x4 a[10] = {0};
#else
    (void)inv_s2;
#endif
    while (c + IW_VW <= n) {
        int end = c + 256 <= n ? c + 256 : (n & ~(IW_VW - 1));
        iw_bv q[10];
        for (int i = 0; i < 10; i++) q[i] = B_SET(0);
        for (; c < end; c += IW_VW) {
            iw_bv ra0 = B_LD(p0[0] + c), ra1 = B_LD(p1[0] + c);
            iw_bv pva = B_FMA(B_MUL(ra0, v0[0]), ra1, v1[0]);
            iw_bv pvb = same ? B_FMA(B_MUL(ra0, v0[1]), ra1, v1[1])
                             : B_FMA(B_MUL(B_LD(p0[1] + c), v0[1]),
                                     B_LD(p1[1] + c), v1[1]);
            for (int i = 0; i < 9; i++)
                q[i] = B_FMA(B_FMA(q[i], pva, B_LD(r[i / 3] + c + i % 3)),
                             pvb, B_LD(r[1 + i / 3] + c + i % 3));
            q[9] = B_FMA(B_FMA(q[9], pva, pva), pvb, pvb);
        }
#if IW_FP16
        for (int i = 0; i < 10; i++) a[i] = add_f16_to_f32(a[i], q[i]);
#else
        for (int i = 0; i < 10; i++) pc[i] += fm_hsum(q[i]);
#endif
    }
#if IW_FP16
    for (int i = 0; i < 10; i++) pc[i] += vaddvq_f32(a[i]) * inv_s2;
#endif
#else
    (void)r; (void)sc; (void)inv_s2;
#endif
    for (; c < n; c++)
        for (int j = 0; j < 2; j++) {
            double pv = p0[j][c] + wv[j] * ((double)p1[j][c] - p0[j][c]);
            for (int i = 0; i < 9; i++) pc[i] += pv * u[j + i / 3][c + i % 3];
            pc[9] += pv * pv;
        }
}

static IW_NOINLINE void compute_cov_matrix(
    const iw_band_t *ref, int w, int h, const iw_band_t *ptmp, int ph,
    double cov[10][10], ScratchBuffer *scratch) {
    bool up = ptmp != NULL;
    double t0[9] = {0}, tm[9] = {0}, tb[9] = {0}, pc[10] = {0}, is2 = 1;
    int y = 1;
    float rsc = 1;
#if IW_FP16
    double ssum = 0;
    size_t scnt = 0;
    for (int sy = 0, step = h > 16 ? h / 16 : 1; sy < h; sy += step)
        for (int sx = 0; sx < w; sx += 4, scnt++) {
            double v = ref[(size_t)sy * w + sx];
            ssum += v * v;
        }
    float rms = (float)sqrt(ssum / (scnt > 0 ? scnt : 1));
    bool direct = rms >= 0.0625f && rms <= 2.0f;
    float sc = direct ? 1 : (rms > 1e-4f ? 0.5f / rms : 1);
    ScratchMark cm = scratch_mark(scratch);
    size_t rst = (size_t)((w + 15) & ~15) + 16;
    f16 *rbuf = direct ? NULL : scratch_alloc(scratch, 4 * rst * 2), *hr[4];
    for (int i = 0; rbuf && i < 4; i++) hr[i] = rbuf + i * rst;
    if (rbuf) scale_row_f16(ref, hr[0], w, sc),
              scale_row_f16(ref + w, hr[1], w, sc),
              rsc = sc, is2 = 1 / ((double)sc * sc);
#else
    (void)scratch;
#endif
    for (; y + 1 < h - 1; y += 2) {
        const iw_band_t *u0 = ref + (size_t)(y - 1) * w;
        const iw_band_t *u[4] = {u0, u0 + w, u0 + 2 * (size_t)w,
                                 u0 + 3 * (size_t)w};
        const iw_band_t *hrp[4] = {u[0], u[1], u[2], u[3]};
#if IW_FP16
        if (rbuf) {
            scale_row_f16(u[2], hr[(y + 1) & 3], w, sc);
            scale_row_f16(u[3], hr[(y + 2) & 3], w, sc);
            for (int i = 0; i < 4; i++) hrp[i] = hr[(y - 1 + i) & 3];
        }
#endif
        cov_row_ref2(hrp, u, w, is2, t0, tm, tb);
        if (up) {
            const iw_band_t *p0[2], *p1[2];
            float wv[2];
            for (int i = 0; i < 2; i++) {
                Enlarge2Coeff e;
                enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * (y + i) - 1, &e);
                p0[i] = ptmp + (size_t)e.i0 * w + 1;
                p1[i] = ptmp + (size_t)e.i1 * w + 1; wv[i] = e.w;
            }
            cov_row_parent2(hrp, u, p0, p1, wv, rsc, w, is2, pc);
        }
    }
#define DL diff_row_lags_add
    if (y < h - 1) {
        const iw_band_t *u0 = ref + (size_t)(y - 1) * w;
        DL(u0, u0, w, 1, t0); DL(u0, u0 + w, w, 1, tm);
        DL(u0, u0 + 2 * (size_t)w, w, 1, tb);
        if (up) {
            Enlarge2Coeff ec;
            enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * y - 1, &ec);
            const iw_band_t *p0 = ptmp + (size_t)ec.i0 * w + 1;
            const iw_band_t *p1 = ptmp + (size_t)ec.i1 * w + 1;
            for (int c = 0; c < w - 2; c++) {
                double pv = p0[c] + ec.w * ((double)p1[c] - p0[c]);
                for (int i = 0; i < 9; i++)
                    pc[i] += pv * u0[(size_t)(i / 3) * w + c + i % 3];
                pc[9] += pv * pv;
            }
        }
    }
#if IW_FP16
    scratch_reset(scratch, cm);
#endif
    double m0[9], b0[9], mb[9];
    memcpy(m0, t0, sizeof(m0)); memcpy(mb, tm, sizeof(mb));
    const iw_band_t *rm2 = ref + (size_t)(h - 2) * w, *rm1 = rm2 + w;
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
    double inv_n = (IW_FP16 ? 256.0 : 1.0) / ((double)(w - 2) * (h - 2));
    for (int r = 0, nf = 9 + (int)up; r < nf; r++)
        for (int c = r; c < nf; c++) cov[c][r] = (cov[r][c] *= inv_n);
}

static bool score_scale_iw(const Pyr *ref_pyr, const Pyr *dis_pyr, int s,
                           const float kernel[12], double *out_wmcs,
                           ScratchBuffer *scratch) {
    const iw_band_t *ref = ref_pyr->h[s], *dis = dis_pyr->h[s];
    int w = ref_pyr->w[s], h = ref_pyr->hgt[s], ow = w - 10, oh = h - 10;
    bool up = s < 3;
    int nf = 9 + (int)up, ph = up ? ref_pyr->hgt[s + 1] : 0;
    ScratchMark mark = scratch_mark(scratch);
    iw_band_t *ptmp = NULL;
    if (up && !enlarge2_horiz(ref_pyr->h[s + 1], ref_pyr->w[s + 1], ph, w,
                              &ptmp, scratch))
        return false;
    double cov[10][10] = {0}, acc[3] = {0};
    compute_cov_matrix(ref, w, h, ptmp, ph, cov, scratch);
    Enlarge2Coeff *yc = NULL;
    if (up) {
        if (!(yc = scratch_alloc(scratch, (size_t)h * sizeof(*yc))))
            return false;
        for (int y = 0; y < h; y++)
            enlarge2_t1_coeff(ph, 4 * ph - 3, 2 * y - 1, &yc[y]);
    }
    enum { NC = IW_FP16 ? 5 : 4 };
    size_t st = IWSSIM_STRIDE;
    float inv_vs = 1;
    iw_band_t *p = scratch_alloc(scratch,
                                 (IW_FP16 ? 176 : 139) * st * sizeof(*p));
    if (!p) return false;
    iw_band_t *gh[NC][16], *v[NC][4], *cs[4], *g[4], *vv[4], *hp[2];
    for (int c = 0; c < NC; c++)
        for (int r = 0; r < 16; r++, p += st) gh[c][r] = p;
    iw_band_t *ls_base = p; p += 40 * st;
    for (int c = 0; c < NC; c++)
        for (int k = 0; k < 4; k++, p += st) v[c][k] = p;
#if IW_FP16
    float ev[12] = {0}, mp10[56] = {0}, m_max = 0, e_max = 0;
    compute_ev_mp(cov, nf, ev, mp10);
    f16 kf[8] = {0}, mph[56], eh[16] = {0};
    for (int i = 0; i < 6; i++) kf[i] = (f16)kernel[i];
    float v_sc = fmaxf(1e-6f, (float)sqrt(fmax(0, cov[4][4])));
    bool ss_dir = v_sc >= 2 && v_sc <= 32;
    float v_eff = ss_dir ? 16 : v_sc, vs2 = v_eff * v_eff;
    inv_vs = 16 / v_eff;
    for (int i = 0; i < 55; i++) m_max = fmaxf(m_max, fabsf(mp10[i] * vs2));
    for (int i = 0; i < nf; i++) e_max = fmaxf(e_max, ev[i]);
    float inv_m = m_max > 0 ? vs2 / m_max : 0, inv_em = e_max > 0 ? 1/e_max : 0;
    for (int i = 0; i < 56; i++) mph[i] = (f16)(mp10[i] * inv_m);
    for (int i = 0; i < nf; i++) eh[i] = (f16)(ev[i] * inv_em);
    float emul_p = 2.5f * m_max * e_max;
    int psh = 0;
    while (emul_p > 32 && psh < 12) emul_p *= 0.5f, psh++;
    f16 *htmp = p, *rh_ss[6];
    for (int k = 0; k < 6; k++) rh_ss[k] = p + (3 + k) * st;
    hp[0] = p + 9 * st; hp[1] = p + 10 * st; p += 11 * st;
    for (int k = 0; k < 4; k++, p += st)
        cs[k] = p, g[k] = p + 4 * st, vv[k] = p + 8 * st;
    f16 *ss[2] = {p + 8 * st, p + 9 * st};
#define LTR(rr, dr, yr) \
    load_tile_row_f16((rr), (dr), tw, (yr), ls_end, gh, ls_base, htmp, kf)
#else
    (void)kernel;
    static const float hk7[4] = {
        0.001341965f, 0.004076531f, 0.007940000f, 0.009915857f};
    static const float vk7[4] = {
        1.0f, 3.037728961f, 5.916690402f, 7.389056107f};
    IwScaleP sp = {0};
    compute_ev_mp(cov, nf, sp.ev, sp.mp10);
#if FM_X86
    for (int i = 0; i < 55; i++) sp.mpv[i] = FM_SET(sp.mp10[i]);
    for (int i = 0; i < nf; i++) sp.vev[i] = FM_SET(2.5f * sp.ev[i]);
#endif
    hp[0] = p; hp[1] = p + st; p += 2 * st;
    float *ss[4];
    for (int k = 0; k < 4; k++, p += st)
        cs[k] = p, g[k] = p + 4 * st, vv[k] = p + 8 * st, ss[k] = p + 12 * st;
#define LTR(rr, dr, yr) \
    load_tile_row_f32((rr), (dr), tw, (yr), ls_end, gh, ls_base, hk7)
#endif
    if (!up) memset(hp[0], 0, 2 * st * sizeof(iw_band_t));
    int ls_end = oh + 6, ystep = w >= 2048 ? 256 : oh;
#define RP(b, r) ((b) + (size_t)(r) * (size_t)w + tx)
    for (int ty0 = 0; ty0 < oh; ty0 += ystep) {
        int ty1 = imin(oh, ty0 + ystep);
        for (int tx = 0; tx < ow; tx += IWSSIM_TILE_W) {
            int tw = imin(IWSSIM_TILE_W, ow - tx), y = ty0;
            for (int yr = ty0; yr < ty0 + 10; yr++)
                LTR(RP(ref, yr), RP(dis, yr), yr);
#if IW_FP16
            for (int k = 0; !ss_dir && y + 4 <= ty1 && k < 2; k++)
                scale_row_f16(RP(ref, y + 4 + k) + 4, rh_ss[k], tw + 2, inv_vs);
#endif
            for (; y + 4 <= ty1; y += 4) {
#if IW_FP16
                local_stats_vrow4_f16(ls_base, y + 4, g, vv, tw);
#else
                local_stats_vrow4_f32(ls_base, y + 4, g, vv, tw);
#endif
                for (int k = 0; k < 4; k++) {
                    int yr = y + 10 + k, pw = IW_FP16 ? 2048 : 512;
                    int po = IW_FP16 ? 256 : 176, ps = IW_FP16 ? 64 : 16;
                    const iw_band_t *rr = RP(ref, yr), *dr = RP(dis, yr);
                    for (int o = 0; w >= pw && yr + 8 < h && o < po; o += ps)
                        __builtin_prefetch(rr + 8 * (size_t)w + o, 0, 1),
                        __builtin_prefetch(dr + 8 * (size_t)w + o, 0, 1);
                    LTR(rr, dr, yr);
                }
#if IW_FP16
                for (int c = 0; c < 5; c++)
                    gauss11_vblur4_f16(gh[c], y, v[c], tw, kf);
                for (int k = 0; k < 4; k++) cs_row_from_f16(v, k, cs[k], tw);
                for (int k = 0; !ss_dir && k < 4; k++)
                    scale_row_f16(RP(ref, y + 6 + k) + 4, rh_ss[2 + k], tw + 2,
                                  inv_vs);
#else
                for (int c = 0; c < 4; c++)
                    gauss7_vblur4_f32(gh[c][0], y, v[c], tw, vk7);
                cs_row4_from_f32(v, cs, 4, tw);
#endif
                for (int k = 0; k < 4; k += 2) {
                    if (up) enlarge2_vslice2(ptmp, w, yc, y + 5 + k, hp[0],
                                             hp[1], tx + 5, tw, inv_vs);
                    const iw_band_t *r0 = RP(ref, y + 4 + k) + 4, *a[4];
#if IW_FP16
                    for (int i = 0; i < 4; i++)
                        a[i] = ss_dir ? r0 + (size_t)i * w : rh_ss[k + i];
                    ss_tile_10_2rows_f16(a, hp, ss, tw, mph);
                    iw_combine_tile2_f16(ss, g + k, vv + k, cs + k, 2, tw, ev,
                                         eh, m_max, emul_p, psh, nf, acc);
#else
                    for (int i = 0; i < 4; i++) a[i] = r0 + (size_t)i * w;
                    ss_tile_10_2rows_f32(a, hp, ss + k, tw, &sp);
#endif
                }
#if IW_FP16
                for (int k = 0; !ss_dir && k < 2; k++) {
                    f16 *t = rh_ss[k];
                    rh_ss[k] = rh_ss[4 + k]; rh_ss[4 + k] = t;
                }
#else
                iw_combine_tile4_f32(ss, g, vv, cs, 4, tw, &sp, nf, acc);
#endif
            }
            for (; y < ty1; y++) {
                local_stats_vrow1(ls_base, y + 4, g[0], vv[0], tw);
                LTR(RP(ref, y + 10), RP(dis, y + 10), y + 10);
                const iw_band_t *r0 = RP(ref, y + 4) + 4, *a[4];
                iw_band_t *hp1[2] = {hp[0], hp[0]};
                if (up) enlarge2_vslice2(ptmp, w, yc, y + 5, hp[0], NULL,
                                         tx + 5, tw, inv_vs);
#if IW_FP16
                for (int c = 0; c < 5; c++)
                    gauss11_vblur1_f16(gh[c], y, v[c][0], 0, tw, kf);
                cs_row_from_f16(v, 0, cs[0], tw);
                for (int k = 0; k < 3; k++) {
                    if (!ss_dir)
                        scale_row_f16(r0 + (size_t)k * w, rh_ss[k], tw + 2,
                                      inv_vs);
                    a[k] = ss_dir ? r0 + (size_t)k * w : rh_ss[k];
                }
                a[3] = a[2];
                ss_tile_10_2rows_f16(a, hp1, ss, tw, mph);
                iw_combine_tile2_f16(ss, g, vv, cs, 1, tw, ev, eh, m_max,
                                     emul_p, psh, nf, acc);
#else
                for (int c = 0; c < 4; c++) {
                    const float *r[7];
                    for (int i = 0; i < 7; i++) r[i] = gh[c][(y + 2 + i) & 15];
                    for (int x = 0; x < tw; x++)
                        v[c][0][x] = vk7[3] * r[3][x] +
                                     vk7[2] * (r[2][x] + r[4][x]) +
                                     vk7[1] * (r[1][x] + r[5][x]) +
                                     r[0][x] + r[6][x];
                }
                cs_row4_from_f32(v, cs, 1, tw);
                for (int k = 0; k < 3; k++) a[k] = r0 + (size_t)k * w;
                a[3] = a[2];
                ss_tile_10_2rows_f32(a, hp1, ss, tw, &sp);
                iw_combine_tile4_f32(ss, g, vv, cs, 1, tw, &sp, nf, acc);
#endif
            }
        }
    }
#undef LTR
#undef RP
    *out_wmcs = acc[1] > 0 ? acc[0] / acc[1] : acc[2] / ((double)ow * oh);
    scratch_reset(scratch, mark);
    return true;
}

#if IW_FP16 || FM_X86
static bool iw_luma_row_s16(const FmetricsImg *img, size_t y,
                            int16_t *restrict dst) {
    size_t w = img->width, x = 0;
    const uint8_t *row = (const uint8_t *)img->data + y * img->stride;
#if IW_FP16
    if (fmetrics_is_linear(img)) {
        f16x8 vr = vdupq_n_f16((f16)38.1225f), vg = vdupq_n_f16((f16)74.8425f);
        f16x8 vb = vdupq_n_f16((f16)14.535f), rn = vdupq_n_f16((f16)(1.f/512));
        f16x8 mn = vdupq_n_f16(0), mx = vdupq_n_f16(1);
        for (; x + 8 <= w; x += 8) {
            float32x4x3_t a = fmetrics_load4(row + x * 12);
            float32x4x3_t b = fmetrics_load4(row + x * 12 + 48);
            f16x8 c[3];
            for (int i = 0; i < 3; i++)
                c[i] = vcombine_f16(vcvt_f16_f32(a.val[i]),
                                    vcvt_f16_f32(b.val[i]));
            mn = vminq_f16(mn, vminq_f16(c[0], vminq_f16(c[1], c[2])));
            mx = vmaxq_f16(mx, vmaxq_f16(c[0], vmaxq_f16(c[1], c[2])));
            f16x8 l = vfmaq_f16(vfmaq_f16(rn, vr, iw_lin_srgb8_unit_f16(c[0])),
                                vg, iw_lin_srgb8_unit_f16(c[1]));
            vst1q_s16(dst + x, vcvtq_n_s16_f16(
                vfmaq_f16(l, vb, iw_lin_srgb8_unit_f16(c[2])), 8));
        }
        if (__builtin_expect((float)vminvq_f16(mn) < 0 ||
                             (float)vmaxvq_f16(mx) > 1, 0))
            return false;
        for (; x < w; x++) {
            float rgb[3];
            memcpy(rgb, row + x * 12, sizeof(rgb));
            for (int c = 0; c < 3; c++)
                if (rgb[c] < 0 || rgb[c] > 1) return false;
            dst[x] = (int16_t)(fmetrics_sdr_luma(img, x, y) * 128.0 + 0.5);
        }
        return true;
    }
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
#elif FM_AVX2
    __m128i sh = _mm_setr_epi8(0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1,
                               -1);
    __m256i kr = _mm256_set1_epi16(19595), kg = _mm256_set1_epi16((short)38470);
    __m256i kb = _mm256_set1_epi16(7471), v1 = _mm256_set1_epi16(1);
#define LD4(o) _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + (o))), sh)
#define MC(v, k) _mm256_mulhi_epu16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(v), \
                                                      7), (k))
    for (; x + 18 <= w; x += 16) {
        const uint8_t *p = row + x * 3;
        if (y + 4 < img->height) __builtin_prefetch(p + 4 * img->stride, 0, 1);
        __m128i a = LD4(0), b = LD4(12), c = LD4(24), d = LD4(36);
        __m128i rg0 = _mm_unpacklo_epi32(a, b), rg1 = _mm_unpacklo_epi32(c, d);
        I16_ST(dst + x, I16_ADD(
            I16_ADD(MC(_mm_unpacklo_epi64(rg0, rg1), kr),
                    MC(_mm_unpackhi_epi64(rg0, rg1), kg)),
            I16_ADD(MC(_mm_unpacklo_epi64(_mm_unpackhi_epi32(a, b),
                                          _mm_unpackhi_epi32(c, d)), kb), v1)));
    }
#undef MC
#undef LD4
#else
    __m128i kr = _mm_set1_epi16(19595), kg = _mm_set1_epi16((short)38470);
    __m128i kb = _mm_set1_epi16(7471), v1 = _mm_set1_epi16(1);
#define M8(o, k) _mm_mulhi_epu16(_mm_slli_epi16(_mm_setr_epi16( \
    p[o], p[o+3], p[o+6], p[o+9], p[o+12], p[o+15], p[o+18], p[o+21]), 7), (k))
    for (; x + 8 <= w; x += 8) {
        const uint8_t *p = row + x * 3;
        I16_ST(dst + x, I16_ADD(I16_ADD(M8(0, kr), M8(1, kg)),
                                I16_ADD(M8(2, kb), v1)));
    }
#undef M8
#endif
    for (const uint8_t *p = row + x * 3; x < w; x++, p += 3)
        dst[x] = (int16_t)((19595u * p[0] + 38470u * p[1] + 7471u * p[2] +
                            256u) >> 9);
    return true;
}

#define B5S(a, b, c, d, e) \
    ((int16_t)(((a) + 4 * ((b) + (d)) + 6 * (c) + (e) + 8) >> 4))
#define EXPE(a, b, c) (((a) + 6 * (b) + (c) + 4) >> 3)
#define EXPB(a, b) (((a) + (b) + 1) >> 1)

static IW_NOINLINE bool reduce_and_laplacian_s16(
    const FmetricsImg *img, const int16_t *g_in, int w, int h, iw_band_t *l_out,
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
    float sc = ldexpf(1, scale - (IW_FP16 ? 11 : 7));
#if IW_FP16
    f16x8 vsc = vdupq_n_f16((f16)ldexpf(1, scale));
#else
    fm_vf vsc = FM_SET(sc);
#endif
    for (int j = 0, gl = 0, el = 0; j < oh; j++) {
        size_t sp = reflect_index(j - 1, oh), sn = reflect_index(j + 1, oh);
        for (int me = imax(imax((int)sp, j), (int)sn); el <= me; el++) {
            size_t sy[5];
            for (int ms = burt_sy(el, h, sy); gl <= ms; gl++) {
                const int16_t *sr = img ? gr[gl & 7] : g_in + (size_t)gl * w;
                if (img && !iw_luma_row_s16(img, (size_t)gl, gr[gl & 7])) {
                    scratch_reset(scratch, mark); return false;
                }
                int16_t *ro = rr[gl % 5];
                ro[0] = B5S(sr[2], sr[1], sr[0], sr[1], sr[2]);
                int x = 1, se = 8;
#if IW_FP16
                if (ow >= 10 && w >= 32) {
#define B5E(a, b) BINOM5_S16((a).val[0], (a).val[1], \
    vextq_s16((a).val[0], (b).val[0], 1), \
    vextq_s16((a).val[1], (b).val[1], 1), vextq_s16((a).val[0], (b).val[0], 2))
                    int16x8x2_t cur = vld2q_s16(sr);
                    for (; x + 16 <= ow - 1 && 2 * x + 46 <= w; x += 16) {
                        int16x8x2_t m = vld2q_s16(sr + 2 * x + 14);
                        int16x8x2_t nxt = vld2q_s16(sr + 2 * x + 30);
                        vst1q_s16(ro + x, B5E(cur, m));
                        vst1q_s16(ro + x + 8, B5E(m, nxt)); cur = nxt;
                    }
                    for (; x + 8 <= ow - 1 && 2 * x + 30 <= w; x += 8) {
                        int16x8x2_t nxt = vld2q_s16(sr + 2 * x + 14);
                        vst1q_s16(ro + x, B5E(cur, nxt)); cur = nxt;
                    }
#undef B5E
                }
#else
                if (x + IW_I16W <= ow - 1 && 2 * x + 4 * IW_I16W - 2 <= w) {
                    fm_vi ec, oc, en, on, e1, e2, o1;
                    iw_deint16(sr, &ec, &oc);
                    for (; x + IW_I16W <= ow - 1 &&
                           2 * x + 4 * IW_I16W - 2 <= w; x += IW_I16W) {
                        iw_deint16(sr + 2 * x + 2 * IW_I16W - 2, &en, &on);
                        iw_sh12_16(ec, en, &e1, &e2);
                        iw_sh12_16(oc, on, &o1, NULL);
                        I16_ST(ro + x, BINOM5_X86(ec, oc, e1, o1, e2));
                        ec = en; oc = on;
                    }
                }
#endif
                for (int b = 2 * x - 2; x < ow - 1; x++, b += 2)
                    ro[x] = B5S(sr[b], sr[b + 1], sr[b + 2], sr[b + 3],
                                sr[b + 4]);
                static const int wt[5] = {1, 4, 6, 4, 1};
                for (int k = 0; k < 5; k++)
                    se += wt[k] * sr[reflect_index(2 * ow - 4 + k, w)];
                ro[ow - 1] = (int16_t)(se >> 4);
            }
            int16_t *dr = g_out + (size_t)el * ow, *eh = er[el % 3];
            const int16_t *r[5];
            for (int k = 0; k < 5; k++) r[k] = rr[sy[k] % 5];
            int x = 0;
#if IW_FP16
#define BV8(o) vst1q_s16(dr + (o), BINOM5_S16(vld1q_s16(r[0] + (o)), \
    vld1q_s16(r[1] + (o)), vld1q_s16(r[2] + (o)), vld1q_s16(r[3] + (o)), \
    vld1q_s16(r[4] + (o))))
            for (; x + 16 <= ow; x += 16) { BV8(x); BV8(x + 8); }
            for (; x + 8 <= ow; x += 8) BV8(x);
#undef BV8
#else
            for (; x + IW_I16W <= ow; x += IW_I16W)
                I16_ST(dr + x, BINOM5_X86(
                    I16_LD(r[0] + x), I16_LD(r[1] + x), I16_LD(r[2] + x),
                    I16_LD(r[3] + x), I16_LD(r[4] + x)));
#endif
            for (; x < ow; x++)
                dr[x] = B5S(r[0][x], r[1][x], r[2][x], r[3][x], r[4][x]);
            eh[0] = (int16_t)EXPE(dr[1], dr[0], dr[1]);
            eh[1] = (int16_t)EXPB(dr[0], dr[1]);
            x = 1;
#if IW_FP16
            for (; x + 8 <= ow - 1; x += 8) {
                s16x8 vp = vld1q_s16(dr + x - 1), vc = vld1q_s16(dr + x);
                s16x8 vn = vld1q_s16(dr + x + 1);
                vst2q_s16(eh + 2 * x, ((int16x8x2_t){{
                    EXPEV_S16(vp, vc, vn), vrhaddq_s16(vc, vn)}}));
            }
#else
            for (; x + IW_I16W <= ow - 1; x += IW_I16W) {
                fm_vi vp = I16_LD(dr + x - 1), vc = I16_LD(dr + x);
                fm_vi vn = I16_LD(dr + x + 1);
                iw_intst16(eh + 2 * x, EXPEV_X86(vp, vc, vn), I16_AVG(vc, vn));
            }
#endif
            for (; x < ow - 1; x++)
                eh[2 * x] = (int16_t)EXPE(dr[x - 1], dr[x], dr[x + 1]),
                eh[2 * x + 1] = (int16_t)EXPB(dr[x], dr[x + 1]);
            eh[2 * ow - 2] = (int16_t)EXPE(dr[ow - 2], dr[ow - 1], dr[ow - 2]);
            if (w == 2 * ow) eh[w - 1] = (int16_t)EXPB(dr[ow - 1], dr[ow - 2]);
        }
        int y0 = 2 * j, x = 0;
        iw_band_t *d0 = l_out + (size_t)y0 * w;
        const int16_t *s0 = img ? gr[y0 & 7] : g_in + (size_t)y0 * w;
        const int16_t *ep = er[sp % 3], *ec = er[j % 3], *en = er[sn % 3];
        if (y0 + 1 < h) {
            const int16_t *s1 = img ? gr[(y0 + 1) & 7] : s0 + w;
#if IW_FP16
#define SUBP8(o, M) do { \
    s16x8 c = vld1q_s16(ec + (o)), nv = vld1q_s16(en + (o)); \
    f16x8 f0 = vcvtq_n_f16_s16(vsubq_s16(vld1q_s16(s0 + (o)), \
        EXPEV_S16(vld1q_s16(ep + (o)), c, nv)), 11); \
    f16x8 f1 = vcvtq_n_f16_s16(vsubq_s16(vld1q_s16(s1 + (o)), \
        vrhaddq_s16(c, nv)), 11); \
    vst1q_f16(d0 + (o), M ? vmulq_f16(f0, vsc) : f0); \
    vst1q_f16(d0 + w + (o), M ? vmulq_f16(f1, vsc) : f1); \
} while (0)
            if (!scale)
                for (; x + 16 <= w; x += 16) { SUBP8(x, 0); SUBP8(x + 8, 0); }
            else
                for (; x + 16 <= w; x += 16) { SUBP8(x, 1); SUBP8(x + 8, 1); }
            for (; x + 8 <= w; x += 8) SUBP8(x, 1);
#undef SUBP8
#else
            for (; x + IW_I16W <= w; x += IW_I16W) {
                fm_vi vc = I16_LD(ec + x), vn = I16_LD(en + x);
                iw_st_i16_f32(d0 + x, I16_SUB(I16_LD(s0 + x),
                    EXPEV_X86(I16_LD(ep + x), vc, vn)), vsc);
                iw_st_i16_f32(d0 + w + x,
                              I16_SUB(I16_LD(s1 + x), I16_AVG(vc, vn)), vsc);
            }
#endif
            for (; x < w; x++)
                d0[x] = (iw_band_t)((s0[x] - EXPE(ep[x], ec[x], en[x])) * sc),
                d0[w + x] = (iw_band_t)((s1[x] - EXPB(ec[x], en[x])) * sc);
        } else for (; x < w; x++)
            d0[x] = (iw_band_t)((s0[x] - EXPE(ep[x], ec[x], en[x])) * sc);
    }
    scratch_reset(scratch, mark);
    return true;
}
#undef B5S
#undef EXPE
#undef EXPB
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
#if IW_FP16 || FM_X86
    if (!hdr && (IW_FP16 || !fmetrics_is_linear(img))) {
        int16_t *g1 = scratch_alloc(scratch, n1 * 2);
        int16_t *g2 = scratch_alloc(scratch, n2 * 2);
        int16_t *gs[5] = {0, g1, g2, g1, g2};
        bool ok = g1 && g2;
        for (int s = 0; ok && s < 4; s++)
            ok = reduce_and_laplacian_s16(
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
    if (fmetrics_same_pixels(ref, dis)) { *result = 1; return FMETRICS_OK; }
    if (!workspace_reserve(workspace,
                           iwssim_scratch_size(ref->width, ref->height)))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    ScratchBuffer *scratch = &workspace->scratch;
    float kernel[12] = {0};
    double ksum = 0, dk[11], wmcs[5] = {0}, score = 1;
    for (int x = 0; x < 11; x++)
        ksum += (dk[x] = exp(-((x - 5.0) * (x - 5.0)) / (2 * SIGMA * SIGMA)));
    for (int x = 0; x < 11; x++) kernel[x] = (float)(dk[x] /= ksum);
    bool hdr = ref->hdr || dis->hdr;
    Pyr ref_pyr = {0}, dis_pyr = {0};
    if (!pyramid_build(ref, &ref_pyr, scratch, hdr) ||
        !pyramid_build(dis, &dis_pyr, scratch, hdr))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int s = 0; s < 4; s++)
        if (!score_scale_iw(&ref_pyr, &dis_pyr, s, kernel, &wmcs[s], scratch))
            return FMETRICS_ERR_OUT_OF_MEMORY;
    if (!score_scale_coarsest(&ref_pyr.coarsest, &dis_pyr.coarsest, dk,
                              &wmcs[4], scratch))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int s = 0; s < 5; s++) score *= pow(fabs(wmcs[s]), MS_SSIM_WEIGHTS[s]);
    if (!fmetrics_finite(score)) return FMETRICS_ERR_INVALID_ARGUMENT;
    *result = fclip(score, 0, 1);
    return FMETRICS_OK;
}
