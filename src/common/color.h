#ifndef FMETRICS_COLOR_H
#define FMETRICS_COLOR_H

#include "../fmetrics.h"
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "simd_x86.h"
#if defined(__ARM_NEON) && defined(__aarch64__)
#define FM_NEON 1
#include <arm_neon.h>

static inline float32x4x3_t fmetrics_load4(const uint8_t *p) {
    if (!((uintptr_t)p % _Alignof(float))) return vld3q_f32((const float *)p);
    float rgb[12];
    memcpy(rgb, p, sizeof(rgb));
    return vld3q_f32(rgb);
}
#else
#define FM_NEON 0
#endif

static inline bool fmetrics_finite(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    volatile uint64_t raw = bits;
    return ((raw >> 52) & 2047) != 2047;
}

static inline bool fmetrics_is_linear(const FmetricsImg *img) {
    return img->format == FMETRICS_PIX_FMT_RGB_FLOAT &&
        img->colorspace == FMETRICS_COLORSPACE_LINEAR_SRGB;
}

static inline FmetricsErr fmetrics_rgb_layout(const FmetricsImg *img) {
    const bool linear = fmetrics_is_linear(img);
    if (!linear && !(img->format == FMETRICS_PIX_FMT_RGB_UINT8 &&
        img->colorspace == FMETRICS_COLORSPACE_SRGB))
        return FMETRICS_ERR_UNSUPPORTED_FORMAT;
    if (!img->width || !img->height || img->width > (INT_MAX - 128) / 4 ||
        img->height > INT_MAX / 2 - 2 ||
        img->width > img->stride / (linear ? 12u : 3u) ||
        img->height > SIZE_MAX / img->stride)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    return FMETRICS_OK;
}

static inline FmetricsErr fmetrics_validate_limit(const FmetricsImg *img,
                                                  uint32_t limit,
                                                  bool *negative,
                                                  float *peak_out) {
    FmetricsErr err = fmetrics_rgb_layout(img);
    if (err || !fmetrics_is_linear(img)) return err;
    uint32_t high = 0, raw_max = 0;
    for (uint32_t y = 0; y < img->height; y++) {
        const uint8_t *row = (const uint8_t *)img->data +
            (size_t)y * img->stride;
        const size_t n = (size_t)img->width * 3;
        size_t x = 0;
#if FM_NEON
        uint32x4_t acc[4] = {0}, raw = {0};
        for (; x + 16 <= n; x += 16) for (int k = 0; k < 4; k++) {
            uint8x16_t v = vld1q_u8(row + x * 4 + k * 16);
            uint32x4_t u = vreinterpretq_u32_u8(v);
            if (negative) raw = vmaxq_u32(raw, u);
            acc[k] = vmaxq_u32(acc[k], vshlq_n_u32(u, 1));
        }
        uint32x4_t peak = vmaxq_u32(vmaxq_u32(acc[0], acc[1]),
                                    vmaxq_u32(acc[2], acc[3]));
        for (; x + 4 <= n; x += 4) {
            uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(row + x * 4));
            if (negative) raw = vmaxq_u32(raw, v);
            peak = vmaxq_u32(peak, vshlq_n_u32(v, 1));
        }
        uint32_t max_abs = vmaxvq_u32(peak) >> 1;
        if (max_abs > high) high = max_abs;
        if (negative && vmaxvq_u32(raw) > raw_max) raw_max = vmaxvq_u32(raw);
#endif
        for (; x < n; x++) {
            uint32_t bits;
            memcpy(&bits, row + x * sizeof(float), sizeof(bits));
            if (negative && bits > raw_max) raw_max = bits;
            bits &= 0x7fffffffu;
            if (bits > high) high = bits;
        }
        if (high >= limit) return FMETRICS_ERR_INVALID_ARGUMENT;
    }
    if (negative && raw_max > 0x80000000u) *negative = true;
    if (peak_out) {
        float v;
        memcpy(&v, &high, sizeof(v));
        *peak_out = fmaxf(*peak_out, v);
    }
    return FMETRICS_OK;
}

static inline FmetricsErr fmetrics_validate_rgb(const FmetricsImg *img) {
    return fmetrics_validate_limit(img, 0x7f800000u, NULL, NULL);
}

static inline bool fmetrics_same_pixels(const FmetricsImg *a,
                                        const FmetricsImg *b) {
    if (a->format != b->format) return false;
    size_t bytes = (size_t)a->width * (fmetrics_is_linear(a) ? 12 : 3);
    for (size_t y = 0; y < a->height; y++)
        if (memcmp((const uint8_t *)a->data + y * a->stride,
                   (const uint8_t *)b->data + y * b->stride, bytes))
            return false;
    return true;
}

static inline float fmetrics_srgb_linear(const float v) {
    return v <= 0.04045f ? v / 12.92f :
        powf((v + 0.055f) / 1.055f, 2.4f);
}

static inline void fmetrics_linear_rgb(const FmetricsImg *img,
                                       size_t x, size_t y, float rgb[3])
{
    const uint8_t *row = (const uint8_t *)img->data + y * img->stride;
    if (fmetrics_is_linear(img)) memcpy(rgb, row + x * 12, 12);
    else for (unsigned ch = 0; ch < 3; ch++)
        rgb[ch] = fmetrics_srgb_linear(row[x * 3 + ch] / 255.0f);
}

static inline float fmetrics_pq_luma(const FmetricsImg *img,
                                    size_t x, size_t y)
{
    float rgb[3];
    fmetrics_linear_rgb(img, x, y, rgb);
    const double luminance = fmax(0.0, 0.2126 * rgb[0] +
        0.7152 * rgb[1] + 0.0722 * rgb[2]) * 203.0;
    const double p = pow(luminance / 10000.0, 2610.0 / 16384.0);
    return (float)pow((3424.0 / 4096.0 + 2413.0 / 128.0 * p) /
                      (1.0 + 2392.0 / 128.0 * p), 2523.0 / 32.0);
}

#if FM_NEON
static inline float32x4_t fmetrics_pow4_pos(const float32x4_t x,
                                            const float p)
{
    const float32x4_t one = vdupq_n_f32(1.0f);
    const int32x4_t bi = vreinterpretq_s32_f32(
        vmaxq_f32(x, vdupq_n_f32(1e-30f)));
    const int32x4_t ei = vshrq_n_s32(vsubq_s32(bi, vdupq_n_s32(0x3f3504f3)),
                                     23);
    const float32x4_t m = vreinterpretq_f32_s32(
        vsubq_s32(bi, vshlq_n_s32(ei, 23)));
    const float32x4_t t = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    const float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t lp = vfmaq_f32(vdupq_n_f32(0.2f), t2, vdupq_n_f32(1.0f / 7));
    lp = vfmaq_f32(one, t2, vfmaq_f32(vdupq_n_f32(1.0f / 3), t2, lp));
    const float32x4_t y = vmulq_f32(vfmaq_f32(vcvtq_f32_s32(ei),
        vmulq_f32(vdupq_n_f32(2.88539008178f), t), lp), vdupq_n_f32(p));
    const float32x4_t kf = vrndnq_f32(y);
    const float32x4_t u = vmulq_f32(vsubq_f32(y, kf),
                                    vdupq_n_f32(0.69314718056f));
    float32x4_t ep = vfmaq_f32(vdupq_n_f32(1.0f / 120), u,
                               vdupq_n_f32(1.0f / 720));
    ep = vfmaq_f32(vdupq_n_f32(1.0f / 6), u,
                   vfmaq_f32(vdupq_n_f32(1.0f / 24), u, ep));
    ep = vfmaq_f32(one, u, vfmaq_f32(one, u,
                   vfmaq_f32(vdupq_n_f32(0.5f), u, ep)));
    const float32x4_t r = vreinterpretq_f32_s32(vaddq_s32(
        vreinterpretq_s32_f32(ep), vshlq_n_s32(vcvtq_s32_f32(kf), 23)));
    return vbslq_f32(vcgtq_f32(x, vdupq_n_f32(0.0f)), r, vdupq_n_f32(0.0f));
}
#endif

static inline bool fmetrics_linear_luma_row(const uint8_t *row, size_t w,
                                             float *dst, float scale) {
    static const float k[3] = {0.299f, 0.587f, 0.114f};
    size_t x = 0;
#if FM_NEON
    uint32x4_t peak = {0};
    for (; x + 4 <= w; x += 4) {
        float32x4x3_t rgb = fmetrics_load4(row + x * 12);
        float32x4_t l = vdupq_n_f32(0);
        for (int c = 0; c < 3; c++) {
            float32x4_t v = rgb.val[c], a = vabsq_f32(v);
            peak = vmaxq_u32(peak, vreinterpretq_u32_f32(a));
            float32x4_t g = fmetrics_pow4_pos(a, 1.0f / 2.4f);
            g = vbslq_f32(vcleq_f32(a, vdupq_n_f32(0.0031308f)), a * 12.92f,
                          g * 1.055f - vdupq_n_f32(0.055f));
            l = vfmaq_n_f32(l, vbslq_f32(vcltzq_f32(v), -g, g), k[c]);
        }
        vst1q_f32(dst + x, l * scale);
    }
    if (vmaxvq_u32(peak) >= 0x7f800000u) return false;
#endif
    for (; x < w; x++) {
        float p[3];
        memcpy(p, row + x * 12, sizeof(p));
        float l = 0.0f;
        for (int c = 0; c < 3; c++) {
            uint32_t bits;
            memcpy(&bits, p + c, 4);
            if ((bits & 0x7f800000u) == 0x7f800000u) return false;
            const float a = fabsf(p[c]);
            l += k[c] * copysignf(a <= 0.0031308f ? 12.92f * a :
                1.055f * powf(a, 1.0f / 2.4f) - 0.055f, p[c]);
        }
        dst[x] = l * scale;
    }
    return true;
}

static inline bool fmetrics_luma_row(const FmetricsImg *const img,
                                     const size_t y, float *const dst,
                                     const float scale, const bool hdr)
{
    const size_t w = img->width;
    const uint8_t *const row = (const uint8_t *)img->data + y * img->stride;
    size_t x = 0;
    if (!hdr) {
        if (fmetrics_is_linear(img))
            return fmetrics_linear_luma_row(row, w, dst, scale * 255.0f);
        const float kr = 0.299f * scale, kg = 0.587f * scale;
        const float kb = 0.114f * scale;
#if FM_AVX2
        const __m256i sh = _mm256_setr_epi8(
            0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11,
            0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
        const __m256i w8 = _mm256_set1_epi32(0x09070503);
        const __m256i w16 = _mm256_set1_epi32(3266 | (415 << 16));
        const fm_vf vsc = FM_SET(scale * (1.0f / 32768.0f));
#if defined(__clang__)
#pragma clang loop unroll_count(8)
#endif
        for (; x + 10 <= w; x += 8) {
            __m128i lo = _mm_loadu_si128((const __m128i *)(row + x * 3));
            __m128i hi = _mm_loadu_si128(
                (const __m128i *)(row + x * 3 + 12));
            __m256i v = _mm256_inserti128_si256(
                _mm256_castsi128_si256(lo), hi, 1);
            v = _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, sh), w8);
            v = _mm256_madd_epi16(v, w16);
            FM_ST(dst + x, FM_MUL(FM_CVT_IF(v), vsc));
        }
#elif FM_X86
        const fm_vi wrb = FM_ISET(9798 | (3735 << 16));
        for (; x + 5 <= w; x += 4) {
            const uint8_t *p = row + x * 3;
            fm_vi lo = _mm_unpacklo_epi32(_mm_loadu_si32(p),
                                          _mm_loadu_si32(p + 3));
            fm_vi hi = _mm_unpacklo_epi32(_mm_loadu_si32(p + 6),
                                          _mm_loadu_si32(p + 9));
            fm_vi v = _mm_unpacklo_epi64(lo, hi);
            fm_vi rb = _mm_and_si128(v, FM_ISET(0xff00ff));
            fm_vi g = _mm_and_si128(_mm_srli_epi32(v, 8), FM_ISET(255));
            fm_vi l = FM_IADD(_mm_madd_epi16(rb, wrb),
                              _mm_madd_epi16(g, FM_ISET(19235)));
            FM_ST(dst + x, FM_MUL(FM_CVT_IF(l), FM_SET(scale / 32768)));
        }
#endif
        for (; x < w; x++) dst[x] = kr * row[x * 3] +
            kg * row[x * 3 + 1] + kb * row[x * 3 + 2];
        return true;
    }
    const float hscale = 255.0f * scale;
#if FM_NEON
    if (fmetrics_is_linear(img)) {
        for (; x + 4 <= w; x += 4) {
            const float32x4x3_t c = fmetrics_load4(row + x * 12);
            float32x4_t l = vmulq_f32(vdupq_n_f32(0.2126f * 0.0203f), c.val[0]);
            l = vfmaq_f32(l, vdupq_n_f32(0.7152f * 0.0203f), c.val[1]);
            l = vmaxq_f32(vdupq_n_f32(0.0f),
                vfmaq_f32(l, vdupq_n_f32(0.0722f * 0.0203f), c.val[2]));
            const float32x4_t p = fmetrics_pow4_pos(l, 2610.0f / 16384.0f);
            const float32x4_t q = vdivq_f32(
                vfmaq_f32(vdupq_n_f32(3424.0f / 4096.0f),
                          vdupq_n_f32(2413.0f / 128.0f), p),
                vfmaq_f32(vdupq_n_f32(1.0f),
                          vdupq_n_f32(2392.0f / 128.0f), p));
            vst1q_f32(dst + x, vmulq_f32(vdupq_n_f32(hscale),
                fmetrics_pow4_pos(q, 2523.0f / 32.0f)));
        }
    }
#endif
    for (; x < w; x++) dst[x] = hscale * fmetrics_pq_luma(img, x, y);
    return true;
}

#endif
