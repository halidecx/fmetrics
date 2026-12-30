#include "../common/srgb.h"
#include "../common/mem.h"
#include "../common/color.h"
#include "../common/util.h"
#include <limits.h>
#if FM_X86
#define S2_LP FM_VW
#else
#define S2_LP 4
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
typedef float32x4_t vf4;
#define F4(x) vdupq_n_f32(x)
#endif
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define S2_FP16 1
typedef __fp16 f16;
typedef float16x8_t vh8;
#define H8(x) vdupq_n_f16((f16)(x))
#else
#define S2_FP16 0
#endif

static const double weight[108] = {
    0, 0.0007376606707406586, 0, 0, 0.0007793481682867309, 0, 0,
    0.0004371155730107379, 0, 1.1041726426657346, 0.00066284834129271,
    0.00015231632783718752, 0, 0.0016406437456599754, 0, 1.8422455520539298,
    11.441172603757666, 0, 0.0007989109436015163, 0.000176816438078653, 0,
    1.8787594979546387, 10.94906990605142, 0, 0.0007289346991508072,
    0.9677937080626833, 0, 0.00014003424285435884, 0.9981766977854967,
    0.00031949755934435053, 0.0004550992113792063, 0, 0, 0.0013648766163243398,
    0, 0, 0, 0, 0, 7.466890328078848, 0, 17.445833984131262,
    0.0006235601634041466, 0, 0, 6.683678146179332, 0.00037724407979611296,
    1.027889937768264, 225.20515300849274, 0, 0, 19.213238186143016,
    0.0011401524586618361, 0.001237755635509985, 176.39317598450694, 0, 0,
    24.43300999870476, 0.28520802612117757, 0.0004485436923833408, 0, 0, 0,
    34.77906344483772, 44.835625328877896, 0, 0, 0, 0, 0, 0, 0, 0,
    0.0008680556573291698, 0, 0, 0, 0, 0, 0.0005313191874358747, 0,
    0.00016533814161379112, 0, 0, 0, 0, 0, 0.0004179171803251336,
    0.0017290828234722833, 0, 0.0020827005846636437, 0, 0, 8.826982764996862,
    23.19243343998926, 0, 95.1080498811086, 0.9863978034400682,
    0.9834382792465353, 0.0012286405048278493, 171.2667255897307,
    0.9807858872435379, 0, 0, 0, 0.0005130064588990679, 0,
    0.00010854057858411537,
};
static const float K32[5] = {
    0.2665599883f, 0.2134445459f, 0.1095860824f, 0.0360749699f, 0.0076144189f};

typedef struct Plane {
    bool ssim, edge, fp16;
    int mode, wp, raw_stride;
    void *ring_h, *raw[2];
    double sum[6];
} Plane;

typedef struct Scale {
    int w, h, y, my, level;
    bool row_fp16;
    float y_shift, *error;
    void *row, *pair;
    Plane plane[3];
    struct Scale *next;
} Scale;

static inline void *raw_row(const Plane *p, int img, int slot) {
    return (char *)p->raw[img] + (size_t)slot * p->raw_stride * (2 << !p->fp16);
}
static inline void *ring_row(const Plane *p, int slot) {
    return (char *)p->ring_h +
        (size_t)slot * p->wp * (p->ssim ? 4 : 2) * (2 << !p->fp16);
}
static inline int reflect(int x, int n) {
    return x < 0 ? -x : x >= n ? 2 * n - 2 - x : x;
}
static inline float root(float x) {
    x = fmaxf(x, 1e-12f);
    uint32_t b;
    float y;
    memcpy(&b, &x, 4); b = 0x2a511000u + b / 3; memcpy(&y, &b, 4);
    const float y3 = y * y * y;
    return y * (y3 + 2.0f * x) / (2.0f * y3 + x);
}
static inline float xyb1(float r, float g, float b, float *ox) {
    const float lx = 0.30f * r + 0.622f * g + 0.078f * b + 0.0037930734f;
    const float cx = root(lx), cy = root(lx + 0.07f * (g - r));
    if (ox) *ox = (cx - cy) * 7.0f;
    return (cx + cy) * 0.5f;
}
static inline void st1(void *dst, int x, bool fp16, float v) {
#if S2_FP16
    if (fp16) { ((f16 *)dst)[x] = (f16)v; return; }
#endif
    (void)fp16; ((float *)dst)[x] = v;
}
static inline float ld1(const void *src, int x, bool fp16) {
#if S2_FP16
    if (fp16) return (float)((const f16 *)src)[x];
#endif
    (void)fp16; return ((const float *)src)[x];
}
static inline void load_rgb1(const uint8_t *p, bool lin, float rgb[3]) {
    if (lin) memcpy(rgb, p, 12);
    else for (int c = 0; c < 3; c++)
        rgb[c] = SRGB_LUT[p[c]];
}

static inline void ssim_edge_1(float m1, float m2, float cr, float sq,
                               float a, float b, bool ssim, bool edge,
                               const double *wt, float *err, double sum[6]) {
    float v[3] = {0};
    if (ssim) {
        const float df = m1 - m2, cov = 2 * (cr - m1 * m2) + 0.0009f;
        const float var = fmaxf(sq - df * df, 0);
        v[0] = fmaxf((var + df * df * cov) / fmaxf(cov + var, 0.0009f), 0);
    }
    if (edge) {
        const float n1 = fabsf(a - m1), dl = (fabsf(b - m2) - n1) / (1 + n1);
        v[1] = fmaxf(dl, 0); v[2] = fmaxf(-dl, 0);
    }
    for (int k = 0; k < 3; k++) {
        sum[k] += v[k]; sum[k + 3] += (double)v[k] * v[k] * v[k] * v[k];
        if (err) *err += (float)((wt[k] + wt[k + 3]) * v[k]);
    }
}
#define PAD_ROWS(a, b, w) for (int i = 1; i <= 4; i++) { \
    (a)[-i] = (a)[i]; (a)[(w) - 1 + i] = (a)[(w) - 1 - i]; \
    (b)[-i] = (b)[i]; (b)[(w) - 1 + i] = (b)[(w) - 1 - i]; }

#if FM_X86
#if FM_AVX2
#define FM_SRLI(a, n) _mm256_srli_epi32((a), (n))
#define FM_MASK(a) _mm256_movemask_ps(a)
#define FM_ILD(p) _mm256_loadu_si256((const __m256i *)(p))
#define FM_SHUF(a, b, m) _mm256_shuffle_ps((a), (b), (m))
#define FM_LD2(a, b) _mm256_insertf128_ps( \
    _mm256_castps128_ps256(_mm_loadu_ps(a)), _mm_loadu_ps(b), 1)
static inline fm_vf ds_x86(fm_vf s0, fm_vf s1, fm_vf sc) {
    fm_vf h = _mm256_hadd_ps(s0, s1);
    return FM_MUL(FM_CAST_IF(_mm256_permute4x64_epi64(
        FM_CAST_FI(h), 0xd8)), sc);
}
#else
#define FM_SRLI(a, n) _mm_srli_epi32((a), (n))
#define FM_MASK(a) _mm_movemask_ps(a)
#define FM_ILD(p) _mm_loadu_si128((const __m128i *)(p))
#define FM_SHUF(a, b, m) _mm_shuffle_ps((a), (b), (m))
static inline fm_vf ds_x86(fm_vf s0, fm_vf s1, fm_vf sc) {
    return FM_MUL(FM_ADD(_mm_shuffle_ps(s0, s1, 0x88),
                         _mm_shuffle_ps(s0, s1, 0xdd)), sc);
}
#endif
static inline fm_vf dot3_x86(fm_vf r, fm_vf g, fm_vf b, float cr, float cg,
                             float cb) {
    return FM_FMA(FM_FMA(FM_FMA(FM_SET(0.0037930734f), b, FM_SET(cb)),
                         g, FM_SET(cg)), r, FM_SET(cr));
}
static inline fm_vf root_pos_x86(fm_vf x) {
    fm_vi b = FM_CAST_FI(x);
    fm_vi t = FM_IADD(FM_SRLI(b, 2), FM_SRLI(b, 4));
    t = FM_IADD(t, FM_SRLI(t, 4));
    t = FM_IADD(t, FM_SRLI(t, 8));
    fm_vf y = FM_CAST_IF(FM_IADD(FM_ISET(0x2a511000), t));
    fm_vf y3 = FM_MUL(FM_MUL(y, y), y);
    return FM_FMA(y, FM_MUL(y, FM_SUB(x, y3)),
                  fm_rcp(FM_FMA(x, FM_SET(2.0f), y3)));
}
static inline fm_vf xyb_y_x86(fm_vf r, fm_vf g, fm_vf b, fm_vf ysh) {
    fm_vf m = dot3_x86(r, g, b, 0.265f, 0.657f, 0.078f);
    fm_vf c = root_pos_x86(m);
    fm_vf u = FM_MUL(FM_MUL(FM_SET(0.035f), FM_SUB(r, g)), FM_RCP0(m));
    return FM_SUB(FM_MUL(c, FM_FMS(FM_SET(1.0f), FM_SET(1.0f / 9),
                                   FM_MUL(u, u))), ysh);
}
static inline void load_rgb_f32_x86(const uint8_t *p, fm_vf *r, fm_vf *g,
                                    fm_vf *b) {
#if FM_AVX2
    const fm_vf a = FM_LD2((const float *)p, (const float *)(p + 48));
    const fm_vf c = FM_LD2((const float *)(p + 16), (const float *)(p + 64));
    const fm_vf d = FM_LD2((const float *)(p + 32), (const float *)(p + 80));
#else
    const fm_vf a = FM_LD((const float *)p), c = FM_LD((const float *)(p + 16));
    const fm_vf d = FM_LD((const float *)(p + 32));
#endif
    const fm_vf r23 = FM_SHUF(c, d, _MM_SHUFFLE(1, 1, 2, 2));
    const fm_vf g01 = FM_SHUF(a, c, _MM_SHUFFLE(0, 0, 1, 1));
    const fm_vf g23 = FM_SHUF(c, d, _MM_SHUFFLE(2, 2, 3, 3));
    const fm_vf b01 = FM_SHUF(a, c, _MM_SHUFFLE(1, 1, 2, 2));
    *r = FM_SHUF(a, r23, _MM_SHUFFLE(2, 0, 3, 0));
    *g = FM_SHUF(g01, g23, _MM_SHUFFLE(2, 0, 2, 0));
    *b = FM_SHUF(b01, d, _MM_SHUFFLE(3, 0, 2, 0));
}
static inline void load_rgb_u8_x86(const uint8_t *p, fm_vf *r, fm_vf *g,
                                   fm_vf *b, int hi) {
#if FM_AVX2
    const __m128i s0 = _mm_setr_epi8(
        0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1);
    const __m128i s1 = _mm_setr_epi8(
        4, 7, 10, 13, 5, 8, 11, 14, 6, 9, 12, 15, -1, -1, -1, -1);
    __m128i a = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), s0);
    __m128i c = _mm_shuffle_epi8(
        _mm_loadu_si128((const __m128i *)(p + (hi ? 8 : 12))), hi ? s1 : s0);
    __m128i rg = _mm_unpacklo_epi32(a, c), bb = _mm_unpackhi_epi32(a, c);
    *r = _mm256_i32gather_ps(SRGB_LUT, _mm256_cvtepu8_epi32(rg), 4);
    *g = _mm256_i32gather_ps(SRGB_LUT, _mm256_cvtepu8_epi32(
        _mm_srli_si128(rg, 8)), 4);
    *b = _mm256_i32gather_ps(SRGB_LUT, _mm256_cvtepu8_epi32(bb), 4);
#else
    (void)hi;
    *r = _mm_setr_ps(SRGB_LUT[p[0]], SRGB_LUT[p[3]], SRGB_LUT[p[6]],
                     SRGB_LUT[p[9]]);
    *g = _mm_setr_ps(SRGB_LUT[p[1]], SRGB_LUT[p[4]], SRGB_LUT[p[7]],
                     SRGB_LUT[p[10]]);
    *b = _mm_setr_ps(SRGB_LUT[p[2]], SRGB_LUT[p[5]], SRGB_LUT[p[8]],
                     SRGB_LUT[p[11]]);
#endif
}
static inline void vblur_q1_x86(const void *const *r, int off, fm_vf a[4]) {
    const fm_vf k0 = FM_SET(K32[0]), k1 = FM_SET(K32[1]), k2 = FM_SET(K32[2]);
    const fm_vf k3 = FM_SET(K32[3]), k4 = FM_SET(K32[4]);
    fm_vf x;
#define QL(i) x = FM_LD((const float *)r[i] + off)
#define QI(j) a[j] = FM_MUL(x, k4)
#define QA(j, k) a[j] = FM_FMA(a[j], x, k)
    QL(0); QI(0); QL(1); QA(0, k3); QI(1);
    QL(2); QA(0, k2); QA(1, k3); QI(2);
    QL(3); QA(0, k1); QA(1, k2); QA(2, k3); QI(3);
    QL(4); QA(0, k0); QA(1, k1); QA(2, k2); QA(3, k3);
    QL(5); QA(0, k1); QA(1, k0); QA(2, k1); QA(3, k2);
    QL(6); QA(0, k2); QA(1, k1); QA(2, k0); QA(3, k1);
    QL(7); QA(0, k3); QA(1, k2); QA(2, k1); QA(3, k0);
    QL(8); QA(0, k4); QA(1, k3); QA(2, k2); QA(3, k1);
    QL(9); QA(1, k4); QA(2, k3); QA(3, k2);
    QL(10); QA(2, k4); QA(3, k3); QL(11); QA(3, k4);
#undef QL
#undef QI
#undef QA
}
static inline __attribute__((always_inline)) void mq_x86_core(
    const void *const *r, const void *const *a, const void *const *b, int w,
    double sum[6], int mode) {
    static const uint32_t TM[16] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
    const bool ssim = mode != 1, edge = mode != 0;
    const fm_vf z = FM_ZERO(), one = FM_SET(1.0f), c0 = FM_SET(9e-4f);
    const fm_vf two = FM_SET(2.0f);
    const int step = ssim ? 4 * FM_VW : 2 * FM_VW, wm = w & ~(FM_VW - 1);
    fm_vf acc[6] = {z, z, z, z, z, z};
#define MQ_BODY(MASK) do { \
    fm_vf m1[4], m2[4], cr[4], sq[4]; \
    vblur_q1_x86(r, off, m1); vblur_q1_x86(r, off + FM_VW, m2); \
    if (edge) for (int q = 0; q < 4; q++) { \
        const fm_vf n1 = FM_ABS(FM_SUB(FM_LD((const float *)a[q] + x), m1[q]));\
        const fm_vf n2 = FM_ABS(FM_SUB(FM_LD((const float *)b[q] + x), m2[q]));\
        const fm_vf iv = fm_rcp(FM_ADD(one, n1)); \
        if (mode == 2) { \
            fm_vf _v = FM_MUL(FM_MAX(FM_SUB(n1, n2), z), iv); MASK; \
            const fm_vf _v2 = FM_MUL(_v, _v); \
            acc[5] = FM_FMA(acc[5], _v2, _v2); \
        } else { \
            const fm_vf e = FM_MUL(FM_SUB(n2, n1), iv); \
            fm_vf _v = FM_MAX(e, z); MASK; fm_vf _v2 = FM_MUL(_v, _v); \
            acc[1] = FM_ADD(acc[1], _v); acc[4] = FM_FMA(acc[4], _v2, _v2); \
            _v = FM_MAX(FM_SUB(z, e), z); MASK; _v2 = FM_MUL(_v, _v); \
            acc[2] = FM_ADD(acc[2], _v); acc[5] = FM_FMA(acc[5], _v2, _v2); \
        } \
    } \
    if (ssim) { \
        vblur_q1_x86(r, off + 2 * FM_VW, cr); \
        for (int q = 0; q < 4; q++) { \
            const fm_vf df = FM_SUB(m1[q], m2[q]); \
            cr[q] = FM_FMA(c0, two, FM_FMS(cr[q], m1[q], m2[q])); \
            m1[q] = FM_MUL(df, df); \
        } \
        vblur_q1_x86(r, off + 3 * FM_VW, sq); \
        for (int q = 0; q < 4; q++) { \
            const fm_vf d2 = m1[q], cov = cr[q]; \
            const fm_vf var = FM_MAX(FM_SUB(sq[q], d2), z); \
            fm_vf _v = FM_MAX(FM_MUL(FM_FMA(var, d2, cov), \
                fm_rcp(FM_MAX(FM_ADD(cov, var), c0))), z); MASK; \
            const fm_vf _v2 = FM_MUL(_v, _v); \
            if (mode != 2) acc[0] = FM_ADD(acc[0], _v); \
            acc[3] = FM_FMA(acc[3], _v2, _v2); \
        } \
    } } while (0)
    int x = 0, off = 0;
    for (; x < wm; x += FM_VW, off += step) MQ_BODY((void)0);
    if (x < w) {
        const fm_vf tm = FM_CAST_IF(FM_ILD(TM + 8 - (w - x)));
        MQ_BODY(_v = FM_AND(_v, tm));
    }
#undef MQ_BODY
    for (int i = 0; i < 6; i++) sum[i] += fm_hsum(acc[i]);
}
#define DEF_MQ_X86(M) static __attribute__((noinline)) void mq_x86_m##M( \
    const void *const *r, const void *const *a, const void *const *b, int w, \
    double sum[6]) { mq_x86_core(r, a, b, w, sum, M); }
DEF_MQ_X86(0) DEF_MQ_X86(1) DEF_MQ_X86(2) DEF_MQ_X86(3)
#undef DEF_MQ_X86
#endif

#if defined(__ARM_NEON)
#define HORIZ_0(V, LD, SUB, MUL, ML, k) \
    const V ac = LD(a + x), bc = LD(b + x), dc = SUB(ac, bc); \
    V h0 = ML(ac, k, 0), h1 = ML(bc, k, 0); \
    V h2 = ML(MUL(ac, bc), k, 0), h3 = ML(MUL(dc, dc), k, 0)
#define HORIZ_T(V, LD, ADD, SUB, MUL, FMA, ACC, t, sm) do { \
    const V am = LD(a + x - t), ap = LD(a + x + t); \
    const V bm = LD(b + x - t), bp = LD(b + x + t); \
    h0 = ACC(h0, ADD(am, ap), t); h1 = ACC(h1, ADD(bm, bp), t); \
    if (sm) { \
        const V dm = SUB(am, bm), dp = SUB(ap, bp); \
        h2 = ACC(h2, FMA(MUL(am, bm), ap, bp), t); \
        h3 = ACC(h3, FMA(MUL(dm, dm), dp, dp), t); \
    } \
} while (0)
static inline vf4 dot3_f32(vf4 r, vf4 g, vf4 b, float cr, float cg, float cb) {
    return vfmaq_f32(vfmaq_f32(vfmaq_f32(F4(0.0037930734f), F4(cb), b),
                               F4(cg), g), F4(cr), r);
}
static inline void st4(void *d, int x, bool fp16, vf4 v) {
#if S2_FP16
    if (fp16) { vst1_f16((f16 *)d + x, vcvt_f16_f32(v)); return; }
#endif
    (void)fp16; vst1q_f32((float *)d + x, v);
}
static inline vf4 root4_pos(const vf4 x) {
    const vf4 y = vreinterpretq_f32_s32(vaddq_s32(vdupq_n_s32(0x2a511000),
        vqdmulhq_s32(vreinterpretq_s32_f32(x), vdupq_n_s32(0x2aaaaaab))));
    const vf4 y3 = vmulq_f32(vmulq_f32(y, y), y), two = F4(2.0f);
    const vf4 den = vfmaq_f32(x, two, y3), r0 = vrecpeq_f32(den);
    return vmulq_f32(y, vmulq_f32(vfmaq_f32(y3, two, x),
                                  vmulq_f32(r0, vrecpsq_f32(den, r0))));
}
static inline void vblur4_p2(const void *const *r, int o, vf4 k03, vf4 k4,
                             vf4 a[2], vf4 b[2]) {
    vf4 x, y;
#define L4(i) x = vld1q_f32((const float *)r[i] + o); \
              y = vld1q_f32((const float *)r[i] + o + 4)
#define F4A(v, l) a[v] = vfmaq_laneq_f32(a[v], x, k03, l); \
                  b[v] = vfmaq_laneq_f32(b[v], y, k03, l)
    L4(0); a[0] = vmulq_f32(x, k4); b[0] = vmulq_f32(y, k4);
    L4(1); F4A(0, 3); a[1] = vmulq_f32(x, k4); b[1] = vmulq_f32(y, k4);
    L4(2); F4A(0, 2); F4A(1, 3); L4(3); F4A(0, 1); F4A(1, 2);
    L4(4); F4A(0, 0); F4A(1, 1); L4(5); F4A(0, 1); F4A(1, 0);
    L4(6); F4A(0, 2); F4A(1, 1); L4(7); F4A(0, 3); F4A(1, 2);
    L4(8); a[0] = vfmaq_f32(a[0], x, k4); b[0] = vfmaq_f32(b[0], y, k4);
    F4A(1, 3);
    L4(9); a[1] = vfmaq_f32(a[1], x, k4); b[1] = vfmaq_f32(b[1], y, k4);
#undef L4
#undef F4A
}

static inline __attribute__((always_inline)) void mp_f32_core(
    const void *const *r, const void *const *a, const void *const *b, int w,
    double sum[6], int mode) {
    const bool ssim = mode != 1, edge = mode != 0;
    const vf4 k03 = vld1q_f32(K32), k4 = F4(K32[4]), z = F4(0), c0 = F4(9e-4f);
    vf4 acc[6] = {z, z, z, z, z, z};
    const int n = w & 3, step = ssim ? 16 : 8;
    const uint32x4_t tm = {n > 0 ? ~0u : 0u, n > 1 ? ~0u : 0u,
                           n > 2 ? ~0u : 0u, n > 3 ? ~0u : 0u};
    for (int x = 0, off = 0, wp = (w + 3) & ~3; x < wp; x += 4, off += step) {
        const bool tail = x + 4 > w;
        vf4 m1[2], m2[2], cr[2], sq[2];
        vblur4_p2(r, off, k03, k4, m1, m2);
#define A4(v, k) do { vf4 _v = (v); \
    if (__builtin_expect(tail, 0)) _v = vreinterpretq_f32_u32( \
        vandq_u32(vreinterpretq_u32_f32(_v), tm)); \
    const vf4 _v2 = vmulq_f32(_v, _v); \
    acc[k] = vaddq_f32(acc[k], _v); \
    acc[(k) + 3] = vfmaq_f32(acc[(k) + 3], _v2, _v2); } while (0)
        if (edge) for (int q = 0; q < 2; q++) {
            const vf4 n1 = vabdq_f32(vld1q_f32((const float *)a[q] + x), m1[q]);
            const vf4 n2 = vabdq_f32(vld1q_f32((const float *)b[q] + x), m2[q]);
            const vf4 e = vdivq_f32(vsubq_f32(n2, n1), vaddq_f32(F4(1), n1));
            A4(vmaxq_f32(e, z), 1); A4(vmaxq_f32(vnegq_f32(e), z), 2);
        }
        if (ssim) {
            vblur4_p2(r, off + 8, k03, k4, cr, sq);
            for (int q = 0; q < 2; q++) {
                const vf4 df = vsubq_f32(m1[q], m2[q]), d2 = vmulq_f32(df, df);
                const vf4 cov = vfmaq_f32(
                    c0, F4(2), vfmsq_f32(cr[q], m1[q], m2[q]));
                const vf4 var = vmaxq_f32(vsubq_f32(sq[q], d2), z);
                A4(vmaxq_f32(vdivq_f32(vfmaq_f32(var, d2, cov),
                   vmaxq_f32(vaddq_f32(cov, var), c0)), z), 0);
            }
        }
#undef A4
    }
    for (int i = 0; i < 6; i++) sum[i] += vaddvq_f32(acc[i]);
}
#define DEF_MP_F32(M) static __attribute__((noinline)) void mp_f32_m##M( \
    const void *const *r, const void *const *a, const void *const *b, int w, \
    double sum[6]) { mp_f32_core(r, a, b, w, sum, M); }
DEF_MP_F32(0) DEF_MP_F32(1) DEF_MP_F32(3)
#undef DEF_MP_F32
#endif

#if S2_FP16
static const f16 K16[8] = {
    (f16)0.2666015625f, (f16)0.2135009765625f, (f16)0.10943603515625f,
    (f16)0.036163330078125f, (f16)0.007598876953125f, (f16)0.0018f, 4, 1};
static const f16 KS16[8] = {
    (f16)0.07769775f, (f16)0.07708740f, (f16)-0.13989258f,
    (f16)0.51025391f, (f16)0.56103516f, 0, 0, 0};
static const f16 KX0[8] = {
    (f16)(0.0037930734f / 3), (f16)(0.265f / 3), (f16)(0.657f / 3),
    (f16)(0.078f / 3), 0, (f16)(2.0f / 3), 0, 0};
static const f16 KX1[8] = {
    (f16)(0.0037930734f / 3), (f16)(0.265f / 12), (f16)(0.657f / 12),
    (f16)(0.078f / 12), (f16)(0.035f * 14 / 36), (f16)(2.0f / 3), 0, 0};

static inline vh8 m3_f16(vh8 r, vh8 g, vh8 b, vh8 kx) {
    return vfmaq_laneq_f16(vfmaq_laneq_f16(vfmaq_laneq_f16(
        vdupq_laneq_f16(kx, 0), b, kx, 3), g, kx, 2), r, kx, 1);
}
static inline vh8 root8_f16(vh8 m3, vh8 kx, vh8 ysh) {
    const vh8 y = vreinterpretq_f16_s16(vaddq_s16(vdupq_n_s16(0x29fe),
        vqdmulhq_s16(vreinterpretq_s16_f16(m3), vdupq_n_s16(0x2aab))));
    return vfmaq_f16(vsubq_f16(vmulq_laneq_f16(y, kx, 5), ysh),
                     m3, vrecpeq_f16(vmulq_f16(y, y)));
}

static __attribute__((noinline)) void horiz_f16(Plane *p, int w, int slot) {
    f16 *a = raw_row(p, 0, slot), *b = raw_row(p, 1, slot);
    PAD_ROWS(a, b, w);
    memset(a + w + 4, 0, 32); memset(b + w + 4, 0, 32);
    const vh8 k04 = vld1q_f16(K16);
    f16 *restrict dst = ring_row(p, slot);
    vh8 a4p = vld1q_f16(a - 4), b4p = vld1q_f16(b - 4);
    vh8 ab4p = vmulq_f16(a4p, b4p), d4p = vsubq_f16(a4p, b4p);
    vh8 sq4p = vmulq_f16(d4p, d4p);
    for (int x = 0; x < p->wp; x += 8, dst += 32) {
        const vh8 a4n = vld1q_f16(a + x + 4), b4n = vld1q_f16(b + x + 4);
        const vh8 ab4n = vmulq_f16(a4n, b4n), d4n = vsubq_f16(a4n, b4n);
        const vh8 sq4n = vmulq_f16(d4n, d4n);
        HORIZ_0(vh8, vld1q_f16, vsubq_f16, vmulq_f16, vmulq_laneq_f16, k04);
#define A16(h, s, t) vfmaq_laneq_f16(h, s, k04, t)
#define H16(t) HORIZ_T(vh8, vld1q_f16, vaddq_f16, vsubq_f16, \
                       vmulq_f16, vfmaq_f16, A16, t, 1)
        H16(1); H16(2); H16(3);
#undef H16
#undef A16
        vst1q_f16(dst, vfmaq_laneq_f16(h0, vaddq_f16(a4p, a4n), k04, 4));
        vst1q_f16(dst + 8, vfmaq_laneq_f16(h1, vaddq_f16(b4p, b4n), k04, 4));
        vst1q_f16(dst + 16, vfmaq_laneq_f16(h2, vaddq_f16(ab4p, ab4n), k04, 4));
        vst1q_f16(dst + 24, vfmaq_laneq_f16(h3, vaddq_f16(sq4p, sq4n), k04, 4));
        a4p = a4n; b4p = b4n; ab4p = ab4n; sq4p = sq4n;
    }
}

static inline void vblur8_q2(const void *const *r, int off, vh8 k04,
                             vh8 a[4], vh8 b[4]) {
    vh8 x, y;
#define Q2L(i) x = vld1q_f16((const f16 *)r[i] + off); \
               y = vld1q_f16((const f16 *)r[i] + off + 8)
#define Q2I(j) a[j] = vmulq_laneq_f16(x, k04, 4); \
               b[j] = vmulq_laneq_f16(y, k04, 4)
#define Q2A(j, l) a[j] = vfmaq_laneq_f16(a[j], x, k04, l); \
                  b[j] = vfmaq_laneq_f16(b[j], y, k04, l)
    Q2L(0); Q2I(0); Q2L(1); Q2A(0, 3); Q2I(1);
    Q2L(2); Q2A(0, 2); Q2A(1, 3); Q2I(2);
    Q2L(3); Q2A(0, 1); Q2A(1, 2); Q2A(2, 3); Q2I(3);
    Q2L(4); Q2A(0, 0); Q2A(1, 1); Q2A(2, 2); Q2A(3, 3);
    Q2L(5); Q2A(0, 1); Q2A(1, 0); Q2A(2, 1); Q2A(3, 2);
    Q2L(6); Q2A(0, 2); Q2A(1, 1); Q2A(2, 0); Q2A(3, 1);
    Q2L(7); Q2A(0, 3); Q2A(1, 2); Q2A(2, 1); Q2A(3, 0);
    Q2L(8); Q2A(0, 4); Q2A(1, 3); Q2A(2, 2); Q2A(3, 1);
    Q2L(9); Q2A(1, 4); Q2A(2, 3); Q2A(3, 2);
    Q2L(10); Q2A(2, 4); Q2A(3, 3); Q2L(11); Q2A(3, 4);
#undef Q2L
#undef Q2I
#undef Q2A
}
static inline vh8 ssim8_m12(vh8 m1, vh8 m2, vh8 cr, vh8 sq, vh8 k04) {
    const vh8 hz = H8(0), c2 = vdupq_laneq_f16(k04, 5);
    const vh8 df = vsubq_f16(m1, m2), d2 = vmulq_f16(df, df);
    const vh8 v = vmaxq_f16(vsubq_f16(sq, d2), hz), v2 = vaddq_f16(v, v);
    const vh8 cov2 = vmaxq_f16(vfmaq_laneq_f16(
        c2, vfmsq_f16(cr, m1, m2), k04, 6), vsubq_f16(c2, v));
    return vdivq_f16(vmaxq_f16(vfmaq_f16(v2, d2, cov2), hz),
                     vaddq_f16(cov2, v2));
}
static inline vh8 edge8(const f16 *a, const f16 *b, vh8 m1, vh8 m2, vh8 k04,
                        bool art) {
    const vh8 n1 = vabdq_f16(vld1q_f16(a), m1);
    const vh8 n2 = vabdq_f16(vld1q_f16(b), m2);
    return vdivq_f16(vmaxq_f16(art ? vsubq_f16(n2, n1) : vsubq_f16(n1, n2),
                               H8(0)), vaddq_f16(vdupq_laneq_f16(k04, 7), n1));
}
static inline void acc_p4(vh8 hv, vf4 *v4) {
    const vh8 h2 = vmulq_f16(hv, hv);
#if defined(__ARM_FEATURE_FP16_FML)
    *v4 = vfmlalq_high_f16(vfmlalq_low_f16(*v4, h2, h2), h2, h2);
#else
    const vf4 lo = vcvt_f32_f16(vget_low_f16(h2)), hi = vcvt_high_f32_f16(h2);
    *v4 = vfmaq_f32(vfmaq_f32(*v4, lo, lo), hi, hi);
#endif
}
static inline void acc_f16_tail(vh8 m0, vh8 m1, vh8 m2, vh8 m3, const f16 *a,
                                const f16 *b, bool edge, const double *wt,
                                float *err, int rem, double sum[6]) {
    f16 mv[4][8];
    vst1q_f16(mv[0], m0); vst1q_f16(mv[1], m1);
    vst1q_f16(mv[2], m2); vst1q_f16(mv[3], m3);
    for (int i = 0; i < rem; i++)
        ssim_edge_1((float)mv[0][i], (float)mv[1][i], (float)mv[2][i],
                    (float)mv[3][i], edge ? (float)a[i] : 0,
                    edge ? (float)b[i] : 0, true, edge, wt,
                    err ? err + i : NULL, sum);
}
static __attribute__((noinline)) void mq_f16_tail(
    const void *const *r, const void *const *a, const void *const *b,
    int x, int w, bool edge, double sum[6]) {
    const vh8 k04 = vld1q_f16(K16);
    vh8 m1[4], m2[4], cr[4], sq[4];
    vblur8_q2(r, x * 4, k04, m1, m2);
    vblur8_q2(r, x * 4 + 16, k04, cr, sq);
    for (int i = 0; i < 4; i++)
        acc_f16_tail(m1[i], m2[i], cr[i], sq[i], (const f16 *)a[i] + x,
                     (const f16 *)b[i] + x, edge, NULL, NULL, w - x, sum);
}

static inline __attribute__((always_inline)) void mq_f16_core(
    const void *const *r, const void *const *a, const void *const *b,
    int wm, double sum[6], int mode) {
    const vh8 k04 = vld1q_f16(K16);
    vf4 vd4[2] = {F4(0), F4(0)}, ve4[2] = {F4(0), F4(0)};
    for (int x = 0, off = 0; x < wm; x += 8, off += 32) {
        vh8 m1[4], m2[4], cr[4], sq[4];
        vblur8_q2(r, off, k04, m1, m2);
        if (mode >= 2) for (int i = 0; i < 4; i++)
            acc_p4(edge8((const f16 *)a[i] + x, (const f16 *)b[i] + x,
                         m1[i], m2[i], k04, mode == 3), &ve4[i & 1]);
        vblur8_q2(r, off + 16, k04, cr, sq);
        for (int i = 0; i < 4; i++)
            acc_p4(ssim8_m12(m1[i], m2[i], cr[i], sq[i], k04), &vd4[i & 1]);
    }
    sum[3] += (double)vaddvq_f32(vd4[0]) + vaddvq_f32(vd4[1]);
    if (mode >= 2) sum[7 - mode] +=
        (double)vaddvq_f32(ve4[0]) + vaddvq_f32(ve4[1]);
}
#define DEF_MQ_F16(M) static __attribute__((noinline)) void mq_f16_m##M( \
    const void *const *r, const void *const *a, const void *const *b, \
    int wm, double sum[6]) { mq_f16_core(r, a, b, wm, sum, M); }
DEF_MQ_F16(0) DEF_MQ_F16(2) DEF_MQ_F16(3)
#undef DEF_MQ_F16

static void xyb_row_s1_f16(const f16 *r, const f16 *g, const f16 *b, f16 *ox,
                           f16 *oy, int w, float y_shift) {
    int x = 0;
    const vh8 kx = vld1q_f16(KX1), ysh = H8(y_shift);
    for (; x + 8 <= w; x += 8) {
        const vh8 vr = vld1q_f16(r + x), vg = vld1q_f16(g + x);
        const vh8 m = m3_f16(vr, vg, vld1q_f16(b + x), kx);
        const vh8 c = root8_f16(m, kx, H8(0));
        vst1q_f16(oy + x, vsubq_f16(c, ysh));
        vst1q_f16(ox + x, vmulq_f16(c, vmulq_f16(
            vmulq_laneq_f16(vsubq_f16(vr, vg), kx, 4), vrecpeq_f16(m))));
    }
    for (; x < w; x++) {
        float vx = 0;
        oy[x] = (f16)(xyb1(0.25f * (float)r[x], 0.25f * (float)g[x],
                           0.25f * (float)b[x], &vx) - y_shift);
        ox[x] = (f16)vx;
    }
}
static inline void row16_f16(const uint8_t *row, f16 *oy, vh8 ysh, vh8 out[3],
                             bool lin) {
    const vh8 ks = vld1q_f16(KS16), kx = vld1q_f16(KX0);
    vh8 h[2][3];
    uint8x16x3_t u;
    if (!lin) u = vld3q_u8(row);
    for (int i = 0; i < 2; i++) {
        if (!lin) for (int c = 0; c < 3; c++) {
            const vh8 t = vcvtq_n_f16_u16(vmovl_u8(
                i ? vget_high_u8(u.val[c]) : vget_low_u8(u.val[c])), 8);
            const vh8 p = vfmaq_f16(
                vfmaq_laneq_f16(vdupq_laneq_f16(ks, 1), t, ks, 3),
                vfmaq_laneq_f16(vdupq_laneq_f16(ks, 2), t, ks, 4),
                vsqrtq_f16(t));
            h[i][c] = vmulq_f16(t, vmaxq_f16(vdupq_laneq_f16(ks, 0), p));
        } else {
            const uint8_t *f = row + i * 96;
            const float32x4x3_t p0 = fmetrics_load4(f);
            const float32x4x3_t p1 = fmetrics_load4(f + 48);
            for (int c = 0; c < 3; c++)
                h[i][c] = vcvt_high_f16_f32(vcvt_f16_f32(p0.val[c]), p1.val[c]);
        }
        vst1q_f16(oy + i * 8,
                  root8_f16(m3_f16(h[i][0], h[i][1], h[i][2], kx), kx, ysh));
    }
    for (int c = 0; c < 3; c++) out[c] = vpaddq_f16(h[0][c], h[1][c]);
}
#endif

static void horiz_f32(Plane *p, int w, int slot) {
    const int wp = p->wp;
    const bool ssim = p->ssim;
    float *a = raw_row(p, 0, slot), *b = raw_row(p, 1, slot);
    PAD_ROWS(a, b, w);
    for (int i = w + 4; i < wp + S2_LP; i++) a[i] = b[i] = 0;
    float *restrict dst = ring_row(p, slot);
#if defined(__ARM_NEON)
    const int stride = ssim ? 4 : 2;
    const vf4 k03 = vld1q_f32(K32), k4 = F4(K32[4]);
    for (int x = 0; x < wp; x += 4, dst += stride * 4) {
        HORIZ_0(vf4, vld1q_f32, vsubq_f32, vmulq_f32, vmulq_laneq_f32, k03);
#define A32(h, s, t) vfmaq_laneq_f32(h, s, k03, t)
#define A32K(h, s, t) vfmaq_f32(h, s, k4)
#define H32(A, t) HORIZ_T(vf4, vld1q_f32, vaddq_f32, vsubq_f32, \
                          vmulq_f32, vfmaq_f32, A, t, ssim)
        H32(A32, 1); H32(A32, 2); H32(A32, 3); H32(A32K, 4);
#undef H32
#undef A32
#undef A32K
        vst1q_f32(dst, h0); vst1q_f32(dst + 4, h1);
        if (ssim) { vst1q_f32(dst + 8, h2); vst1q_f32(dst + 12, h3); }
    }
#elif FM_X86
    const fm_vf k0 = FM_SET(K32[0]), k1 = FM_SET(K32[1]), k2 = FM_SET(K32[2]);
    const fm_vf k3 = FM_SET(K32[3]), k4 = FM_SET(K32[4]);
    if (ssim) {
        fm_vf a4p = FM_LD(a - 4), b4p = FM_LD(b - 4), d4p = FM_SUB(a4p, b4p);
        fm_vf ab4p = FM_MUL(a4p, b4p), sq4p = FM_MUL(d4p, d4p);
#if !FM_AVX2
        fm_vf ac = FM_LD(a), bc = FM_LD(b), dc = FM_SUB(ac, bc);
        fm_vf abc = FM_MUL(ac, bc), sqc = FM_MUL(dc, dc);
#endif
        for (int x = 0; x < wp; x += FM_VW, dst += 4 * FM_VW) {
            const fm_vf a4n = FM_LD(a + x + 4), b4n = FM_LD(b + x + 4);
            const fm_vf d4n = FM_SUB(a4n, b4n);
            const fm_vf ab4n = FM_MUL(a4n, b4n), sq4n = FM_MUL(d4n, d4n);
#if FM_AVX2
            const fm_vf ac = FM_LD(a + x), bc = FM_LD(b + x);
            const fm_vf dc = FM_SUB(ac, bc);
            const fm_vf abc = FM_MUL(ac, bc), sqc = FM_MUL(dc, dc);
#endif
            fm_vf h0 = FM_FMA(FM_MUL(ac, k0), FM_ADD(a4p, a4n), k4);
            fm_vf h1 = FM_FMA(FM_MUL(bc, k0), FM_ADD(b4p, b4n), k4);
            fm_vf h2 = FM_FMA(FM_MUL(abc, k0), FM_ADD(ab4p, ab4n), k4);
            fm_vf h3 = FM_FMA(FM_MUL(sqc, k0), FM_ADD(sq4p, sq4n), k4);
#define HT(t, kt) do { \
    const fm_vf am = FM_LD(a + x - (t)), ap = FM_LD(a + x + (t)); \
    const fm_vf bm = FM_LD(b + x - (t)), bp = FM_LD(b + x + (t)); \
    const fm_vf dm = FM_SUB(am, bm), dp = FM_SUB(ap, bp); \
    h0 = FM_FMA(h0, FM_ADD(am, ap), kt); \
    h1 = FM_FMA(h1, FM_ADD(bm, bp), kt); \
    h2 = FM_FMA(h2, FM_FMA(FM_MUL(am, bm), ap, bp), kt); \
    h3 = FM_FMA(h3, FM_FMA(FM_MUL(dm, dm), dp, dp), kt); } while (0)
            HT(1, k1); HT(2, k2); HT(3, k3);
#undef HT
            FM_ST(dst, h0); FM_ST(dst + FM_VW, h1);
            FM_ST(dst + 2 * FM_VW, h2); FM_ST(dst + 3 * FM_VW, h3);
#if FM_AVX2
            a4p = a4n; b4p = b4n; ab4p = ab4n; sq4p = sq4n;
#else
            a4p = ac; ac = a4n; b4p = bc; bc = b4n;
            ab4p = abc; abc = ab4n; sq4p = sqc; sqc = sq4n;
#endif
        }
    } else for (int x = 0; x < wp; x += FM_VW, dst += 2 * FM_VW) {
        fm_vf h0 = FM_MUL(FM_LD(a + x), k0), h1 = FM_MUL(FM_LD(b + x), k0);
        const fm_vf ks[4] = {k1, k2, k3, k4};
        for (int t = 1; t <= 4; t++) {
            h0 = FM_FMA(h0, FM_ADD(FM_LD(a + x - t), FM_LD(a + x + t)),
                        ks[t - 1]);
            h1 = FM_FMA(h1, FM_ADD(FM_LD(b + x - t), FM_LD(b + x + t)),
                        ks[t - 1]);
        }
        FM_ST(dst, h0); FM_ST(dst + FM_VW, h1);
    }
#else
    const int stride = ssim ? 4 : 2;
    for (int x = 0; x < wp; x += 4, dst += stride * 4)
        for (int i = 0; i < 4; i++) {
            float h[4] = {0};
            for (int t = -4; t <= 4; t++) {
                const float k = K32[t < 0 ? -t : t];
                const float av = a[x + i + t], bv = b[x + i + t], d = av - bv;
                h[0] += k * av; h[1] += k * bv;
                if (ssim) { h[2] += k * av * bv; h[3] += k * d * d; }
            }
            for (int q = 0; q < stride; q++) dst[q * 4 + i] = h[q];
        }
#endif
}
static inline __attribute__((always_inline)) void horiz_row(Plane *p, int w,
                                                            int slot) {
#if S2_FP16
    if (p->fp16) { horiz_f16(p, w, slot); return; }
#endif
    horiz_f32(p, w, slot);
}

static void measure_one(Scale *s, int y) {
    const int w = s->w;
    float *err = s->error ? s->error + (size_t)y * w : NULL;
    for (int c = 0; c < 3; c++) {
        Plane *p = &s->plane[c];
        if (!p->ssim && !p->edge) continue;
        const double *wt = weight + c * 36 + s->level * 6;
        const void *r[12], *a = raw_row(p, 0, y % 12);
        const void *b = raw_row(p, 1, y % 12);
        for (int k = 0; k < 12; k++)
            r[k] = ring_row(p, reflect(y + (k < 9 ? k : 8) - 4, s->h) % 12);
#if S2_FP16
        if (p->fp16) {
            const vh8 k04 = vld1q_f16(K16);
            const f16 *ah = a, *bh = b;
            vf4 acc[3] = {F4(0), F4(0), F4(0)};
            for (int x = 0, off = 0; x < p->wp; x += 8, off += 32) {
                vh8 m1[4], m2[4], cr[4], sq[4];
                vblur8_q2(r, off, k04, m1, m2);
                vblur8_q2(r, off + 16, k04, cr, sq);
                if (x + 8 <= w) {
                    const vh8 h[3] = {
                        ssim8_m12(m1[0], m2[0], cr[0], sq[0], k04),
                        p->edge ? edge8(ah + x, bh + x, m1[0], m2[0], k04, 1)
                                : H8(0),
                        p->edge ? edge8(ah + x, bh + x, m1[0], m2[0], k04, 0)
                                : H8(0)};
                    acc_p4(h[0], &acc[0]);
                    if (p->mode >= 2) acc_p4(h[4 - p->mode], &acc[4 - p->mode]);
                    if (err) for (int k = 0; k < 3; k++) {
                        f16 bv[8];
                        vst1q_f16(bv, h[k]);
                        for (int i = 0; i < 8; i++) err[x + i] +=
                            (float)((wt[k] + wt[k + 3]) * (float)bv[i]);
                    }
                } else acc_f16_tail(m1[0], m2[0], cr[0], sq[0], ah + x, bh + x,
                                    p->edge, wt, err ? err + x : NULL,
                                    w - x, p->sum);
            }
            for (int i = 0; i < 3; i++) p->sum[i + 3] += vaddvq_f32(acc[i]);
            continue;
        }
#endif
        const float *af = a, *bf = b;
        const int stride = p->ssim ? 4 : 2;
        int x = 0;
#if FM_X86
        if (!err) {
            const fm_vf z = FM_ZERO(), c0 = FM_SET(9e-4f), one = FM_SET(1.0f);
            const fm_vf two = FM_SET(2.0f);
            fm_vf acc[6] = {z, z, z, z, z, z};
            for (; x + FM_VW <= w; x += FM_VW) {
                fm_vf m[4];
                for (int q = 0; q < stride; q++) {
                    int off = x * stride + q * FM_VW;
                    m[q] = FM_MUL(FM_LD((const float *)r[4] + off),
                                  FM_SET(K32[0]));
                    for (int t = 1; t <= 4; t++)
                        m[q] = FM_FMA(m[q], FM_ADD(
                            FM_LD((const float *)r[4 - t] + off),
                            FM_LD((const float *)r[4 + t] + off)),
                            FM_SET(K32[t]));
                }
                if (p->ssim) {
                    const fm_vf df = FM_SUB(m[0], m[1]), d2 = FM_MUL(df, df);
                    const fm_vf cov = FM_FMA(c0, two, FM_FMS(m[2], m[0], m[1]));
                    const fm_vf var = FM_MAX(FM_SUB(m[3], d2), z);
                    const fm_vf v = FM_MAX(FM_MUL(FM_FMA(var, d2, cov),
                        fm_rcp(FM_MAX(FM_ADD(cov, var), c0))), z);
                    const fm_vf v2 = FM_MUL(v, v);
                    acc[0] = FM_ADD(acc[0], v);
                    acc[3] = FM_FMA(acc[3], v2, v2);
                }
                if (p->edge) {
                    const fm_vf n1 = FM_ABS(FM_SUB(FM_LD(af + x), m[0]));
                    const fm_vf n2 = FM_ABS(FM_SUB(FM_LD(bf + x), m[1]));
                    const fm_vf d = FM_MUL(FM_SUB(n2, n1),
                                           fm_rcp(FM_ADD(one, n1)));
                    const fm_vf v1 = FM_MAX(d, z), v2 = FM_MAX(FM_SUB(z, d), z);
                    const fm_vf s1 = FM_MUL(v1, v1), s2 = FM_MUL(v2, v2);
                    acc[1] = FM_ADD(acc[1], v1);
                    acc[4] = FM_FMA(acc[4], s1, s1);
                    acc[2] = FM_ADD(acc[2], v2);
                    acc[5] = FM_FMA(acc[5], s2, s2);
                }
            }
            for (int k = 0; k < 6; k++) p->sum[k] += fm_hsum(acc[k]);
        }
#endif
        for (; x < w; x++) {
            float m[4] = {0};
            int off = (x & ~(S2_LP - 1)) * stride + (x & (S2_LP - 1));
            for (int q = 0; q < stride; q++)
                for (int t = -4; t <= 4; t++) m[q] += K32[t < 0 ? -t : t] *
                    ((const float *)r[4 + t])[off + q * S2_LP];
            ssim_edge_1(m[0], m[1], m[2], m[3], p->edge ? af[x] : 0,
                        p->edge ? bf[x] : 0, p->ssim, p->edge,
                        wt, err ? err + x : NULL, p->sum);
        }
    }
}

static void measure_quad(Scale *s, int y) {
#if defined(__ARM_NEON) || FM_X86
    if (!s->error) {
        int rows[12];
        for (int k = 0; k < 12; k++) rows[k] = reflect(y + k - 4, s->h) % 12;
        for (int c = 0; c < 3; c++) {
            Plane *p = &s->plane[c];
            if (!p->ssim && !p->edge) continue;
            const void *rp[12], *ap[4], *bp[4];
            for (int k = 0; k < 12; k++) rp[k] = ring_row(p, rows[k]);
            for (int i = 0; i < 4; i++) {
                ap[i] = raw_row(p, 0, (y + i) % 12);
                bp[i] = raw_row(p, 1, (y + i) % 12);
            }
#if S2_FP16
            if (p->fp16) {
                const int wm = s->w & ~7;
                if (wm) (p->mode == 2 ? mq_f16_m2 : p->mode == 3 ?
                         mq_f16_m3 : mq_f16_m0)(rp, ap, bp, wm, p->sum);
                if (s->w & 7)
                    mq_f16_tail(rp, ap, bp, wm, s->w, p->edge, p->sum);
                continue;
            }
#endif
#if FM_X86
            (p->mode == 0 ? mq_x86_m0 : p->mode == 1 ? mq_x86_m1 :
             p->mode == 2 ? mq_x86_m2 : mq_x86_m3)(rp, ap, bp, s->w, p->sum);
#else
            for (int q = 0; q < 4; q += 2)
                (p->mode == 0 ? mp_f32_m0 : p->mode == 1 ? mp_f32_m1 :
                 mp_f32_m3)(rp + q, ap + q, bp + q, s->w, p->sum);
#endif
        }
        return;
    }
#endif
    for (int i = 0; i < 4; i++) measure_one(s, y + i);
}

static inline void maybe_quad(Scale *s, int y) {
    if (y >= 7 && s->my + 3 <= y - 4) { measure_quad(s, s->my); s->my += 4; }
}
static inline void flush_scale(Scale *s) {
    while (s->my + 3 < s->h) { measure_quad(s, s->my); s->my += 4; }
    while (s->my < s->h) measure_one(s, s->my++);
}

static void xyb_row_f32(const float *r, const float *g, const float *b,
                        Scale *s, int img, int slot) {
    const int w = s->w;
    Plane *pl = s->plane;
    void *oxv = pl[0].raw[img] ? raw_row(&pl[0], img, slot) : NULL;
    void *oyv = raw_row(&pl[1], img, slot);
    void *obv = pl[2].raw[img] ? raw_row(&pl[2], img, slot) : NULL;
    int x = 0;
#if FM_X86
    const fm_vf one = FM_SET(1.0f), ysh = FM_SET(s->y_shift);
    if (!obv) for (; x + FM_VW <= w; x += FM_VW) {
        const fm_vf vr = FM_LD(r + x), vg = FM_LD(g + x), vb = FM_LD(b + x);
        if (__builtin_expect(FM_MASK(FM_MIN(vr, FM_MIN(vg, vb))), 0)) break;
        const fm_vf m = dot3_x86(vr, vg, vb, 0.265f, 0.657f, 0.078f);
        const fm_vf c = root_pos_x86(m);
        const fm_vf u = FM_MUL(FM_MUL(FM_SET(0.035f), FM_SUB(vr, vg)),
                               FM_RCP0(m));
        const fm_vf u2 = FM_MUL(u, u);
        FM_ST((float *)oyv + x, FM_SUB(FM_MUL(c, FM_FMS(one, FM_SET(1.0f / 9),
                                                        u2)), ysh));
        if (oxv) FM_ST((float *)oxv + x, FM_MUL(
            FM_MUL(FM_MUL(c, FM_SET(14.0f / 3)), u),
            FM_FMA(one, FM_SET(5.0f / 27), u2)));
    } else for (; x + FM_VW <= w; x += FM_VW) {
        const fm_vf vr = FM_LD(r + x), vg = FM_LD(g + x), vb = FM_LD(b + x);
        if (__builtin_expect(FM_MASK(FM_MIN(vr, FM_MIN(vg, vb))), 0)) break;
        const fm_vf m = dot3_x86(vr, vg, vb, 0.265f, 0.657f, 0.078f);
        const fm_vf c = root_pos_x86(m);
        const fm_vf u = FM_MUL(FM_MUL(FM_SET(0.035f), FM_SUB(vr, vg)),
                               FM_RCP0(m));
        const fm_vf u2 = FM_MUL(u, u);
        const fm_vf yy = FM_MUL(c, FM_FMS(one, FM_SET(1.0f / 9), u2));
        FM_ST((float *)oyv + x, FM_SUB(yy, ysh));
        if (oxv) FM_ST((float *)oxv + x, FM_MUL(
            FM_MUL(FM_MUL(c, FM_SET(14.0f / 3)), u),
            FM_FMA(one, FM_SET(5.0f / 27), u2)));
        FM_ST((float *)obv + x, FM_SUB(root_pos_x86(FM_MAX(
            dot3_x86(vr, vg, vb, 0.24342269f, 0.20476745f, 0.55180986f),
            FM_SET(1e-12f))), yy));
    }
#elif defined(__ARM_NEON)
    const vf4 one = F4(1.0f), ysh = F4(s->y_shift);
    for (; x + 4 <= w; x += 4) {
        const vf4 vr = vld1q_f32(r + x), vg = vld1q_f32(g + x);
        const vf4 vb = vld1q_f32(b + x);
        if (__builtin_expect(
                vminvq_f32(vminq_f32(vr, vminq_f32(vg, vb))) < 0, 0)) break;
        const vf4 m = dot3_f32(vr, vg, vb, 0.265f, 0.657f, 0.078f);
        const vf4 c = root4_pos(m);
        const vf4 u = vmulq_f32(vmulq_f32(F4(0.035f), vsubq_f32(vr, vg)),
                                vrecpeq_f32(m));
        const vf4 u2 = vmulq_f32(u, u);
        const vf4 yy = vmulq_f32(c, vfmsq_f32(one, F4(1.0f / 9), u2));
        st4(oyv, x, pl[1].fp16, vsubq_f32(yy, ysh));
        if (oxv) st4(oxv, x, pl[0].fp16, vmulq_f32(
            vmulq_f32(vmulq_f32(c, F4(14.0f / 3)), u),
            vfmaq_f32(one, F4(5.0f / 27), u2)));
        if (obv) st4(obv, x, pl[2].fp16, vsubq_f32(root4_pos(vmaxq_f32(
            dot3_f32(vr, vg, vb, 0.24342269f, 0.20476745f, 0.55180986f),
            F4(1e-12f))), yy));
    }
#endif
    for (; x < w; x++) {
        float vx = 0;
        const float yy = xyb1(r[x], g[x], b[x], oxv ? &vx : NULL);
        st1(oyv, x, pl[1].fp16, yy - s->y_shift);
        if (oxv) st1(oxv, x, pl[0].fp16, vx);
        if (obv) st1(obv, x, pl[2].fp16, root(0.24342269f * r[x] +
            0.20476745f * g[x] + 0.55180986f * b[x] + 0.0037930734f) - yy);
    }
}

static void push(Scale *s) {
    const int w = s->w, y = s->y, slot = y % 12;
    for (int img = 0; img < 2; img++) {
#if S2_FP16
        if (s->row_fp16) {
            const f16 *r = (const f16 *)s->row + (size_t)img * 3 * w;
            xyb_row_s1_f16(r, r + w, r + 2 * w,
                           raw_row(&s->plane[0], img, slot),
                           raw_row(&s->plane[1], img, slot), w, s->y_shift);
            continue;
        }
#endif
        const float *r = (const float *)s->row + (size_t)img * 3 * w;
        xyb_row_f32(r, r + w, r + 2 * w, s, img, slot);
    }
    if (s->next && ((y & 1) || y == s->h - 1)) {
        const int nw = s->next->w, hw = w / 2;
        const bool f16r = s->row_fp16;
        const float sc = f16r ? 0.0625f : 0.25f;
        const void *pa = (y & 1) ? s->pair : s->row;
        for (int c = 0; c < 6; c++) {
            float *out = (float *)s->next->row + (size_t)c * nw;
            const size_t co = (size_t)c * w * (2 << !f16r);
            const void *ap = (const char *)pa + co;
            const void *bp = (const char *)s->row + co;
            int x = 0;
#define DS_V(LD, ADD, PAD, MUL, S, N, a, b) \
    MUL(PAD(ADD(LD((a) + 2 * x), LD((b) + 2 * x)), \
            ADD(LD((a) + 2 * x + (N)), LD((b) + 2 * x + (N)))), S)
#if S2_FP16
            if (f16r) for (const f16 *ah = ap, *bh = bp; x + 8 <= hw; x += 8) {
                const vh8 rv = DS_V(vld1q_f16, vaddq_f16, vpaddq_f16, vmulq_f16,
                                    H8(0.0625f), 8, ah, bh);
                vst1q_f32(out + x, vcvt_f32_f16(vget_low_f16(rv)));
                vst1q_f32(out + x + 4, vcvt_high_f32_f16(rv));
            }
#endif
#if FM_X86
            for (const float *af = ap, *bf = bp; x + FM_VW <= hw; x += FM_VW)
                FM_ST(out + x, ds_x86(
                    FM_ADD(FM_LD(af + 2 * x), FM_LD(bf + 2 * x)),
                    FM_ADD(FM_LD(af + 2 * x + FM_VW),
                           FM_LD(bf + 2 * x + FM_VW)), FM_SET(0.25f)));
#elif defined(__ARM_NEON)
            if (!f16r) for (const float *af = ap, *bf = bp; x + 4 <= hw; x += 4)
                vst1q_f32(out + x, DS_V(vld1q_f32, vaddq_f32, vpaddq_f32,
                                        vmulq_f32, F4(0.25f), 4, af, bf));
#endif
#undef DS_V
            for (; x < hw; x++) out[x] = (ld1(ap, 2 * x, f16r) +
                ld1(ap, 2 * x + 1, f16r) + ld1(bp, 2 * x, f16r) +
                ld1(bp, 2 * x + 1, f16r)) * sc;
            if (w & 1) out[nw - 1] =
                (ld1(ap, w - 1, f16r) + ld1(bp, w - 1, f16r)) * sc * 2;
        }
        push(s->next);
    } else if (s->next) { void *t = s->row; s->row = s->pair; s->pair = t; }
    for (int c = 0; c < 3; c++)
        if (s->plane[c].ssim || s->plane[c].edge)
            horiz_row(&s->plane[c], w, slot);
    maybe_quad(s, y);
    if (++s->y == s->h) flush_scale(s);
}

static __attribute__((noinline)) void load_pair_tail(
    const uint8_t *r0, const uint8_t *r1, void *oy0, void *oy1, void *dr,
    bool ds16, int x, int w, bool two, float ysh, bool lin) {
    const int st = lin ? 12 : 3, nw = (w + 1) / 2;
    for (; x < w; x += 2) {
        const int nx = 1 + (x + 1 < w);
        float sum[3] = {0};
        for (int row = 0; row <= two; row++) for (int i = 0; i < nx; i++) {
            float rgb[3];
            load_rgb1((row ? r1 : r0) + (size_t)(x + i) * st, lin, rgb);
            st1(row ? oy1 : oy0, x + i, S2_FP16,
                xyb1(rgb[0], rgb[1], rgb[2], NULL) - ysh);
            for (int k = 0; k < 3; k++) sum[k] += rgb[k];
        }
        if (dr) for (int k = 0; k < 3; k++)
            st1((char *)dr + (size_t)k * nw * (2 << !ds16), x / 2, ds16,
                sum[k] * (ds16 ? 4.0f : 1.0f) / (nx * (1 + two)));
    }
}
static inline __attribute__((always_inline)) void load_pair_core(
    const uint8_t *r0, const uint8_t *r1, void *oy0, void *oy1, void *dr,
    bool ds16, int w, bool two, float ysh, bool lin) {
    int x = 0;
#if FM_X86
    if (two && dr) {
        const int st = lin ? 12 : 3, nw = (w + 1) / 2;
        const fm_vf vysh = FM_SET(ysh), q = FM_SET(0.25f);
        float *o0 = oy0, *o1 = oy1, *df = dr;
        if (!lin) {
            for (; x + 2 * FM_VW <= w; x += 2 * FM_VW) {
                fm_vf ra, ga, ba, rb, gb, bb;
                load_rgb_u8_x86(r0 + (size_t)x * 3, &ra, &ga, &ba, 0);
                FM_ST(o0 + x, xyb_y_x86(ra, ga, ba, vysh));
                load_rgb_u8_x86(r0 + (size_t)(x + FM_VW) * 3,
                                &rb, &gb, &bb, 1);
                FM_ST(o0 + x + FM_VW, xyb_y_x86(rb, gb, bb, vysh));
                FM_ST(df + x / 2, ds_x86(ra, rb, q));
                FM_ST(df + nw + x / 2, ds_x86(ga, gb, q));
                FM_ST(df + 2 * nw + x / 2, ds_x86(ba, bb, q));
            }
            for (int x1 = 0; x1 < x; x1 += 2 * FM_VW) {
                fm_vf ra, ga, ba, rb, gb, bb;
                load_rgb_u8_x86(r1 + (size_t)x1 * 3, &ra, &ga, &ba, 0);
                FM_ST(o1 + x1, xyb_y_x86(ra, ga, ba, vysh));
                load_rgb_u8_x86(r1 + (size_t)(x1 + FM_VW) * 3,
                                &rb, &gb, &bb, 1);
                FM_ST(o1 + x1 + FM_VW, xyb_y_x86(rb, gb, bb, vysh));
                FM_ST(df + x1 / 2,
                      FM_ADD(FM_LD(df + x1 / 2), ds_x86(ra, rb, q)));
                FM_ST(df + nw + x1 / 2,
                      FM_ADD(FM_LD(df + nw + x1 / 2), ds_x86(ga, gb, q)));
                FM_ST(df + 2 * nw + x1 / 2,
                      FM_ADD(FM_LD(df + 2 * nw + x1 / 2), ds_x86(ba, bb, q)));
            }
        } else for (; x + 2 * FM_VW <= w; x += 2 * FM_VW) {
            fm_vf s[2][3];
            for (int h = 0; h < 2; h++) {
                const size_t xo = (size_t)(x + h * FM_VW) * st;
                fm_vf ra, ga, ba, rb, gb, bb;
                load_rgb_f32_x86(r0 + xo, &ra, &ga, &ba);
                load_rgb_f32_x86(r1 + xo, &rb, &gb, &bb);
                fm_vf mn = FM_MIN(FM_MIN(ra, ga), FM_MIN(ba, rb));
                if (__builtin_expect(FM_MASK(FM_MIN(mn, FM_MIN(gb, bb))), 0))
                    goto tail;
                FM_ST(o0 + x + h * FM_VW, xyb_y_x86(ra, ga, ba, vysh));
                FM_ST(o1 + x + h * FM_VW, xyb_y_x86(rb, gb, bb, vysh));
                s[h][0] = FM_ADD(ra, rb); s[h][1] = FM_ADD(ga, gb);
                s[h][2] = FM_ADD(ba, bb);
            }
            for (int c = 0; c < 3; c++)
                FM_ST(df + (size_t)c * nw + x / 2, ds_x86(s[0][c], s[1][c], q));
        }
    }
tail:
#endif
#if S2_FP16
    if (two && ds16 && dr) {
        const int st = lin ? 12 : 3, nw = (w + 1) / 2;
        const vh8 vysh = H8(ysh);
        f16 *dh = dr;
        for (; x + 16 <= w; x += 16) {
            vh8 s0[3], s1[3];
            row16_f16(r0 + (size_t)x * st, (f16 *)oy0 + x, vysh, s0, lin);
            row16_f16(r1 + (size_t)x * st, (f16 *)oy1 + x, vysh, s1, lin);
            for (int c = 0; c < 3; c++)
                vst1q_f16(dh + (size_t)c * nw + x / 2, vaddq_f16(s0[c], s1[c]));
        }
    }
#endif
    if (x < w)
        load_pair_tail(r0, r1, oy0, oy1, dr, ds16, x, w, two, ysh, lin);
}
#define DEF_LOAD_PAIR(N, L) static __attribute__((noinline)) void \
    load_pair_##N(const uint8_t *r0, const uint8_t *r1, void *oy0, void *oy1, \
                  void *dr, bool ds16, int w, bool two, float ysh) { \
    load_pair_core(r0, r1, oy0, oy1, dr, ds16, w, two, ysh, L); }
DEF_LOAD_PAIR(u8, false) DEF_LOAD_PAIR(f32, true)
#undef DEF_LOAD_PAIR

static double score(double v) {
    v *= 0.9562382616834844;
    v = (6.248496625763138e-5 * v * v) * v +
        2.326765642916932 * v - 0.020884521182843837 * v * v;
    return v > 0 ? 100.0 - 10.0 * pow(v, 0.6276336467831387) : 100.0;
}
static void render_map(Scale *s, int count, uint32_t *out, int w, int h) {
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float v = 0;
        for (int i = 0; i < count && i < 3; i++) {
            const float fx = (float)x * s[i].w / w, fy = (float)y * s[i].h / h;
            const int sw = s[i].w, x0 = imin((int)fx, sw - 1);
            const int y0 = imin((int)fy, s[i].h - 1);
            const int x1 = x0 + (x0 + 1 < sw), y1 = y0 + (y0 + 1 < s[i].h);
            const float dx = x1 == x0 ? 0 : fx - x0;
            const float dy = y1 == y0 ? 0 : fy - y0;
            const float *r0 = s[i].error + (size_t)y0 * sw;
            const float *r1 = s[i].error + (size_t)y1 * sw;
            v += (r0[x0] * (1 - dx) + r0[x1] * dx) * (1 - dy) +
                 (r1[x0] * (1 - dx) + r1[x1] * dx) * dy;
        }
        out[(size_t)y * w + x] = TURBO_COLORMAP[
            (int)(255 * fmin(fmax(1 - score(v) / 100, 0), 1))];
    }
}
static float est_y_shift(const FmetricsImg *img, bool *sdr) {
    const int w = (int)img->width, h = (int)img->height;
    const bool lin = fmetrics_is_linear(img);
    float ymin = 1e30f, ymax = -1e30f;
    for (int ky = 0; ky < 4; ky++) for (int kx = 0; kx < 4; kx++) {
        float rgb[3];
        load_rgb1((const uint8_t *)img->data +
                  ((size_t)(ky * 2 + 1) * h / 8) * img->stride +
                  ((size_t)(kx * 2 + 1) * w / 8) * (lin ? 12 : 3), lin, rgb);
        const float oy = xyb1(rgb[0], rgb[1], rgb[2], NULL);
        ymin = fminf(ymin, oy); ymax = fmaxf(ymax, oy);
    }
    *sdr = !lin || (ymax <= 1.05f && ymin >= 0);
    return 0.5f * (ymin + ymax);
}

static int setup_scales(Scale scales[5], int w, int h, bool sdr, float ysh,
                        bool map, ScratchBuffer *sc, size_t *sz) {
    int count = 0;
#define SC_A(n) (sc ? scratch_alloc(sc, (n)) : \
                 (*sz += ((n) + 63) & ~(size_t)63, (void *)NULL))
    for (int lv = 0; lv <= 4; lv++, w = (w + 1) / 2, h = (h + 1) / 2) {
        if (w < 8 || h < 8) break;
        Scale *s = &scales[count++];
        *s = (Scale){.w = w, .h = h, .level = lv, .y_shift = ysh,
                     .row_fp16 = S2_FP16 && sdr && lv == 1};
        if (lv) {
            const size_t rb = (size_t)w * (s->row_fp16 ? 12 : 24);
            s->row = SC_A(rb); s->pair = SC_A(rb);
        }
        if (map && lv < 3) {
            s->error = SC_A((size_t)w * h * 4);
            if (sc) memset(s->error, 0, (size_t)w * h * 4);
        }
        for (int c = 0; c < 3; c++) {
            Plane *p = &s->plane[c];
            const double *wt = weight + c * 36 + lv * 6;
            p->ssim = wt[0] + wt[3] > 0.01;
            p->edge = wt[1] + wt[2] + wt[4] + wt[5] > 0.01;
            if (!p->ssim && !p->edge) continue;
            p->fp16 = S2_FP16 && (!lv || (sdr && lv <= 3 && wt[0] < 50));
            p->mode = !p->edge ? 0 : !p->ssim ? 1 : wt[4] < 0.01 ? 2 : 3;
            const int lp = p->fp16 ? 8 : S2_LP, esz = p->fp16 ? 2 : 4;
            p->wp = (w + lp - 1) & ~(lp - 1);
            p->raw_stride = p->wp + lp + 16;
            for (int k = 0; k < 2; k++) {
                char *b = SC_A(((size_t)p->raw_stride * 12 + lp) * esz);
                if (sc) p->raw[k] = b + lp * esz;
            }
            p->ring_h = SC_A((size_t)p->wp * (p->ssim ? 4 : 2) * 12 * esz);
        }
        if (count > 1) scales[count - 2].next = s;
    }
#undef SC_A
    return count;
}

static FmetricsErr compute(FmetricsWorkspace *ws, const FmetricsImg *ref,
                           const FmetricsImg *dist, double *result,
                           uint32_t *map) {
    if (!ws || !ref || !dist || !result || !ref->data || !dist->data)
        return FMETRICS_ERR_INVALID_ARGUMENT;
    if (ref->width != dist->width || ref->height != dist->height)
        return FMETRICS_ERR_DIMENSION_MISMATCH;
    FmetricsErr err;
    if ((err = fmetrics_validate_rgb_sum4(ref)) ||
        (err = fmetrics_validate_rgb_sum4(dist))) return err;
    const int w = (int)ref->width, h = (int)ref->height;
    if ((size_t)w > (SIZE_MAX - 65536) / 2560 ||
        (map && (size_t)w * h > (SIZE_MAX - (size_t)w * 2560 - 65536) / 8))
        return FMETRICS_ERR_OUT_OF_MEMORY;
    if (fmetrics_same_pixels(ref, dist)) {
        *result = 100;
        if (map) for (size_t i = 0; i < (size_t)w * h; i++)
            map[i] = TURBO_COLORMAP[0];
        return FMETRICS_OK;
    }
    bool sdr = true;
    const float y_shift = est_y_shift(ref, &sdr);
    Scale scales[5] = {0}; size_t size = 0;
    setup_scales(scales, w, h, sdr, y_shift, map != NULL, NULL, &size);
    if (!workspace_reserve(ws, size)) return FMETRICS_ERR_OUT_OF_MEMORY;
    const int count = setup_scales(scales, w, h, sdr, y_shift, map != NULL,
                                   &ws->scratch, NULL);
    double total = 0;
    if (!count) goto done;
    Scale *s0 = &scales[0]; Plane *py = &s0->plane[1];
    const int nw = s0->next ? s0->next->w : 0;
    const bool ds16 = s0->next && s0->next->row_fp16;
    for (int y = 0; y < h; y += 2) {
        const int two = y + 1 < h, y1 = y + two;
        for (int img = 0; img < 2; img++) {
            const FmetricsImg *in = img ? dist : ref;
            const uint8_t *d = in->data;
            void *dr = s0->next ? (char *)s0->next->row +
                (size_t)img * 3 * nw * (2 << !ds16) : NULL;
            (fmetrics_is_linear(in) ? load_pair_f32 : load_pair_u8)(
                d + (size_t)y * in->stride, d + (size_t)y1 * in->stride,
                raw_row(py, img, y % 12), raw_row(py, img, y1 % 12),
                dr, ds16, w, two, y_shift);
        }
        horiz_row(py, w, y % 12);
        if (two) horiz_row(py, w, y1 % 12);
        maybe_quad(s0, y1);
        if (s0->next) push(s0->next);
    }
    flush_scale(s0);
    for (int i = 0; i < count; i++) for (int c = 0; c < 3; c++) {
        const Scale *s = &scales[i];
        for (int j = 0; j < 6; j++) {
            double v = s->plane[c].sum[j] / ((double)s->w * s->h);
            total += weight[c * 36 + s->level * 6 + j] *
                (j >= 3 ? sqrt(sqrt(v)) : v);
        }
    }
done:
    if (!fmetrics_finite(total)) return FMETRICS_ERR_INVALID_ARGUMENT;
    *result = score(total);
    if (!fmetrics_finite(*result)) return FMETRICS_ERR_INVALID_ARGUMENT;
    if (map) render_map(scales, count, map, w, h);
    return FMETRICS_OK;
}

FmetricsErr fmetrics_ssimu2_cmp(FmetricsWorkspace *ws, const FmetricsImg *ref,
                                const FmetricsImg *dist, double *result) {
    return compute(ws, ref, dist, result, NULL);
}
FmetricsErr fmetrics_ssimu2_cmp_map(FmetricsWorkspace *ws,
                                    const FmetricsImg *ref,
                                    const FmetricsImg *dist, double *result,
                                    uint32_t *error_map) {
    if (!error_map) return FMETRICS_ERR_INVALID_ARGUMENT;
    return compute(ws, ref, dist, result, error_map);
}
