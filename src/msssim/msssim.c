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
#if FM_NEON
typedef float32x4_t fm_vf;
#define FM_LD vld1q_f32
#define FM_ST vst1q_f32
#define FM_ZERO() vdupq_n_f32(0)
#define FM_SET vdupq_n_f32
#define FM_ADD vaddq_f32
#define FM_SUB vsubq_f32
#define FM_MUL vmulq_f32
#define FM_FMA vfmaq_f32
#define FM_MAX vmaxq_f32
static inline fm_vf FM_RCP0(fm_vf v) {
    fm_vf r = vrecpeq_f32(v);
    return r * vrecpsq_f32(v, r);
}
#define fm_hsum vaddvq_f32
#endif

typedef struct Scale {
    int w, h, s, y, oy;
    bool last;
    float *row[2][2], *ring;
    double sum;
    struct Scale *next;
} Scale;

static const float LUMA_K[3] = { 0.299f, 0.587f, 0.114f };

static inline size_t scale_size(size_t s) {
    return ((RING_H + 1) * s + 24) * 4 * sizeof(float) + 63;
}

static inline float *ring_row(const Scale *sc, int y) {
    return sc->ring + (size_t)(iclip(y, 0, sc->h - 1) % RING_H) * sc->s * 4;
}

static inline bool f32_luma_px(const uint8_t *src, float *out) {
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
    *out = y;
    return true;
}

static const float HK[5] = {
    0.002029699f, 0.001625256f, 0.000834434f, 0.000274690f, 0.000057979f
};
static const float VK[5] = {
    35.00726385f, 28.03162553f, 14.39191644f, 4.737718006f, 1.0f
};
static inline void pad_row(float *r, int w) {
    for (int x = -8; x < 0; x++) r[x] = r[0];
    for (int x = 0; x < 16; x++) r[w + x] = r[w - 1];
}
static bool luma_row_f32(const FmetricsImg *img, size_t y, float *dst) {
    const uint8_t *fr = (const uint8_t *)img->data + y * img->stride;
    size_t x = 0;
#if FM_NEON
    uint32x4_t peak = {0};
    for (; x + 4 <= img->width; x += 4) {
        float32x4x3_t rgb = fmetrics_load4(fr + x * 12);
        fm_vf l = FM_ZERO();
        for (int c = 0; c < 3; c++) {
            fm_vf v = rgb.val[c], a = vabsq_f32(v);
            peak = vmaxq_u32(peak, vreinterpretq_u32_f32(a));
            fm_vf g = fmetrics_pow4_pos(a, 1.0f / 2.4f);
            g = vbslq_f32(vcleq_f32(a, FM_SET(0.0031308f)), a * 12.92f,
                          g * 1.055f - FM_SET(0.055f));
            l = vfmaq_n_f32(l, vbslq_f32(vcltzq_f32(v), -g, g), LUMA_K[c]);
        }
        FM_ST(dst + x, l);
    }
    if (vmaxvq_u32(peak) >= 0x7f800000u) return false;
#endif
    for (; x < img->width; x++)
        if (!f32_luma_px(fr + x * 12, dst + x)) return false;
    return true;
}
#if FM_X86 || FM_NEON
#define FINLINE static inline __attribute__((always_inline))
FINLINE fm_vf hblur_l(const float *p, fm_vf c, const fm_vf k[5]) {
    fm_vf o = FM_MUL(c, k[0]);
    for (int i = 1; i <= 4; i++)
        o = FM_FMA(o, FM_ADD(FM_LD(p - i), FM_LD(p + i)), k[i]);
    return o;
}
#if FM_NEON
FINLINE fm_vf hblur_v(fm_vf m, fm_vf c, fm_vf n, const fm_vf k[5]) {
    fm_vf o = vfmaq_f32(c * k[0], m + n, k[4]);
#define PAIR(i) (vextq_f32(m, c, 4 - i) + vextq_f32(c, n, i))
    o = vfmaq_f32(o, PAIR(1), k[1]);
    o = vfmaq_f32(o, PAIR(2), k[2]);
    return vfmaq_f32(o, PAIR(3), k[3]);
#undef PAIR
}
#else
FINLINE fm_vf hblur_v(fm_vf m, fm_vf c, fm_vf n, const fm_vf k[5]) {
    fm_vf m2 = FM_OP(shuffle_ps)(m, c, 0x4e);
    fm_vf p2 = FM_OP(shuffle_ps)(c, n, 0x4e);
    fm_vf o = FM_FMA(FM_MUL(c, k[0]), FM_ADD(
        FM_OP(shuffle_ps)(m2, c, 0x99), FM_OP(shuffle_ps)(c, p2, 0x99)), k[1]);
    o = FM_FMA(o, FM_ADD(m2, p2), k[2]);
    o = FM_FMA(o, FM_ADD(FM_OP(shuffle_ps)(m, m2, 0x99),
                         FM_OP(shuffle_ps)(p2, n, 0x99)), k[3]);
    return FM_FMA(o, FM_ADD(m, n), k[4]);
}
#endif
static __attribute__((noinline)) void hblur4_9(
    const float *restrict a, const float *restrict b, float *restrict dst,
    int s) {
    fm_vf k[5];
    for (int i = 0; i < 5; i++) k[i] = FM_SET(HK[i]);
    fm_vf ap = FM_LD(a - 4), bp = FM_LD(b - 4);
    fm_vf cp = ap * bp, dp = (ap - bp) * (ap - bp);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int x = 0; x < s; x += FM_VW) {
        fm_vf ac = FM_LD(a + x), bc = FM_LD(b + x);
        fm_vf an = FM_LD(a + x + 4), bn = FM_LD(b + x + 4);
        fm_vf cn = an * bn, dc = ac - bc, dn = (an - bn) * (an - bn);
        FM_ST(dst + x, hblur_l(a + x, ac, k));
        FM_ST(dst + s + x, hblur_l(b + x, bc, k));
        FM_ST(dst + 2 * s + x, hblur_v(cp, ac * bc, cn, k));
        FM_ST(dst + 3 * s + x, hblur_v(dp, dc * dc, dn, k));
        if (FM_VW == 8) { cp = cn; dp = dn; }
        else { cp = ac * bc; dp = dc * dc; }
    }
}
FINLINE void vblur4_ch(const float *const *r, size_t off,
                        const fm_vf kv[4], fm_vf out[4]) {
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
    for (int p = 0; p < 12; p++) {
        fm_vf t = FM_LD(r[p] + off);
        for (int j = 0; j < 4; j++) {
            int d = p - j - 4;
            if (d == -4) out[j] = t;
            else if (d == 4) out[j] = FM_ADD(out[j], t);
            else if (d > -4 && d < 4)
                out[j] = FM_FMA(out[j], t, kv[d < 0 ? -d : d]);
        }
    }
}
static __attribute__((noinline)) double vblur4_9(const float *const r[12],
                                                 int wn, int s) {
    fm_vf kv[4], vc2 = FM_SET(0.0009f), v2 = FM_SET(2.0f);
    for (int k = 0; k < 4; k++) kv[k] = FM_SET(VK[k]);
    fm_vf a0 = FM_ZERO(), a1 = FM_ZERO();
    alignas(32) float b1[4][64], b2[4][64];
    for (int xb = 0; xb < wn; xb += 64) {
        const int tw = imin(64, wn - xb);
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf m1[4], m2[4];
            vblur4_ch(r, (size_t)(xb + x), kv, m1);
            vblur4_ch(r, (size_t)s + xb + x, kv, m2);
            for (int j = 0; j < 4; j++) {
                fm_vf md = FM_SUB(m1[j], m2[j]);
                FM_ST(b1[j] + x, FM_MUL(m1[j], m2[j]));
                FM_ST(b2[j] + x, FM_MUL(md, md));
            }
        }
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf cr[4];
            vblur4_ch(r, (size_t)2 * s + xb + x, kv, cr);
            for (int j = 0; j < 4; j++) FM_ST(b1[j] + x,
                FM_FMA(vc2, v2, FM_SUB(cr[j], FM_LD(b1[j] + x))));
        }
        for (int x = 0; x < tw; x += FM_VW) {
            fm_vf d2[4];
            vblur4_ch(r, (size_t)3 * s + xb + x, kv, d2);
            for (int j = 0; j < 4; j++) {
                fm_vf dv = FM_SUB(d2[j], FM_LD(b2[j] + x));
                fm_vf cd = FM_MAX(FM_ADD(FM_LD(b1[j] + x), dv), vc2);
                if (j & 1) a1 = FM_FMA(a1, dv, FM_RCP0(cd));
                else a0 = FM_FMA(a0, dv, FM_RCP0(cd));
            }
        }
    }
    return fm_hsum(FM_ADD(a0, a1));
}
#else
static void hblur4_9(const float *restrict a, const float *restrict b,
                     float *restrict dst, int s) {
    for (int x = 0; x < s; x++) {
        float v[4] = { 0, 0, 0, 0 };
        for (int i = -4; i <= 4; i++) {
            const float k = HK[i < 0 ? -i : i];
            const float ax = a[x + i], bx = b[x + i], d = ax - bx;
            v[0] += k * ax; v[1] += k * bx;
            v[2] += k * ax * bx; v[3] += k * d * d;
        }
        for (int c = 0; c < 4; c++) dst[c * s + x] = v[c];
    }
}
#endif
static void vblur(Scale *sc, int oy, int ny) {
    const float *rr[12];
    for (int k = 0; k < ny + 8; k++) rr[k] = ring_row(sc, oy + k - 4);
    const int s = sc->s;
    int x0 = 0;
#if FM_X86 || FM_NEON
    if (ny == 4 && !sc->last) {
        const int wn = sc->w & ~(FM_VW - 1);
        sc->sum += (double)(wn * 4) - vblur4_9(rr, wn, s);
        if ((x0 = wn) == sc->w) return;
    }
#endif
    double sum = 0.0;
    for (int i = 0; i < ny; i++) for (int x = x0; x < sc->w; x++) {
        float v[4];
        for (int c = 0; c < 4; c++) {
            const size_t co = (size_t)c * s + x;
            float sv = rr[i + 4][co] * VK[0];
            for (int k = 1; k <= 4; k++)
                sv += (rr[i + 4 - k][co] + rr[i + 4 + k][co]) * VK[k];
            v[c] = sv;
        }
        const float m12 = v[0] * v[1], md = v[0] - v[1], md2 = md * md;
        const float cn = 2.0f * (v[2] - m12) + 0.0009f;
        const float cd = cn + (v[3] - md2), ln = 2.0f * m12 + 0.0001f;
        sum += sc->last ? (ln * cn) / ((ln + md2) * cd) : cn / cd;
    }
    sc->sum += sum;
}
static void downsample_row(const float *restrict r0, const float *restrict r1,
                           float *restrict dst, int ow) {
    for (int x = 0; x < ow; x++) dst[x] = (r0[x * 2] + r0[x * 2 + 1] +
        r1[x * 2] + r1[x * 2 + 1]) * 0.25f;
    pad_row(dst, ow);
}

static void push_scale(Scale *sc) {
    const int y = sc->y, cur = y & 1;
    float *dst = ring_row(sc, y);
    hblur4_9(sc->row[0][cur], sc->row[1][cur], dst, sc->s);
    if (sc->next && ((y & 1) || y == sc->h - 1)) {
        Scale *nx = sc->next;
        for (int k = 0; k < 2; k++) downsample_row(sc->row[k][0],
            sc->row[k][cur], nx->row[k][nx->y & 1], nx->w);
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
    size_t sz = 0;
    do {
        const int s = (sw + FM_VW - 1) & ~(FM_VW - 1);
        const bool last = n == 4 || sw / 2 < 8 || sh / 2 < 8;
        sc[n] = (Scale){ .w = sw, .h = sh, .s = s, .last = last };
        sz += scale_size(s) + 63;
        sw = (sw + 1) >> 1; sh = (sh + 1) >> 1;
    } while (!sc[n++].last);
    if (!workspace_reserve(ws, sz))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    for (int j = 0; j < n; j++) {
        const size_t s = (size_t)sc[j].s;
        void *buf = scratch_alloc(&ws->scratch, scale_size(s));
        if (!buf) return FMETRICS_ERR_OUT_OF_MEMORY;
        sc[j].ring = (float *)(((uintptr_t)buf + 63) & ~(uintptr_t)63);
        float *rbuf = sc[j].ring + RING_H * s * 4 + 8;
        for (int p = 0; p < 4; p++)
            sc[j].row[p >> 1][p & 1] = rbuf + (size_t)p * (s + 24);
        if (j) sc[j - 1].next = &sc[j];
    }
    for (uint32_t y = 0; y < ref->height; y++) {
        float *out[2] = { sc[0].row[0][y & 1], sc[0].row[1][y & 1] };
        for (int i = 0; i < 2; i++) {
            if (!hdr && fmetrics_is_linear(im[i])) {
                if (!luma_row_f32(im[i], y, out[i]))
                    return FMETRICS_ERR_INVALID_ARGUMENT;
            } else fmetrics_luma_row(im[i], y, out[i], 1.0f / 255.0f, hdr);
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
