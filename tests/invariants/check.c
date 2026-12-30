#include "src/fmetrics.h"
#include "src/common/mem.h"
#include <assert.h>
#include <float.h>
#include <string.h>

static FmetricsButteraugliOptions opt = {80, 3};

static FmetricsErr butter(FmetricsWorkspace *ws, const FmetricsImg *a,
                          const FmetricsImg *b, double *out) {
    return fmetrics_butteraugli_cmp(ws, a, b, &opt, out);
}

typedef FmetricsErr Metric(FmetricsWorkspace *, const FmetricsImg *,
                           const FmetricsImg *, double *);

static Metric *metrics[] = {fmetrics_iwssim_cmp, fmetrics_msssim_cmp,
                            fmetrics_ssimu2_cmp, butter};

static void check(int w, int h, bool linear) {
    size_t row = w * (linear ? 12 : 3), n = (size_t)w * h;
    uint8_t *a = malloc(row * h), *b = malloc(row * h);
    uint8_t *pad = calloc(h, row + 1);
    uint32_t *map = malloc(n * sizeof(*map));
    FmetricsWorkspace *ws = fmetrics_workspace_create();
    assert(ws && a && b && pad && map);
    for (size_t i = 0; i < n * 3; i++) {
        uint8_t v = i * 19;
        if (linear) {
            ((float *)a)[i] = v / 255.0f;
            ((float *)b)[i] = (v ^ 31) / 255.0f;
        } else a[i] = v, b[i] = v ^ 31;
    }
    for (int y = 0; y < h; y++)
        memcpy(pad + 1 + y * (row + 1), a + y * row, row);
    FmetricsImg r = {a, w, h, row, linear ? 2 : 1, linear ? 2 : 1, false};
    FmetricsImg d = r, p = r;
    d.data = b; p.data = pad + 1; p.stride++;
    double s, t;
    for (int i = 0; i < 4; i++) {
        Metric *cmp = metrics[i];
        if (!i && (w < 161 || h < 161)) {
            assert(cmp(ws, &r, &d, &s) == FMETRICS_ERR_IWSSIM_IMG_TOO_SMALL);
            continue;
        }
        assert(!cmp(ws, &r, &p, &s));
        assert(s == (i == 3 ? 0 : i == 2 ? 100 : 1));
        assert(!cmp(ws, &r, &d, &s) && isfinite(s));
        assert(!cmp(ws, &p, &d, &t) && s == t);
        if (i == 2) {
            assert(!fmetrics_ssimu2_cmp_map(ws, &p, &d, &t, map));
            assert(fabs(t - s) < 0.001);
        }
        if (i == 3) {
            assert(!fmetrics_butteraugli_cmp_map(ws, &p, &d, &opt, &t, map));
            assert(s == t);
            opt.pnorm = 1024;
            assert(!butter(ws, &p, &d, &t) && isfinite(t) && t >= s);
            opt.pnorm = 3;
        }
    }
    if (linear && w >= 161 && h >= 161) {
        memset(a, 0, row * h);
        for (size_t j = 0; j < 3 * n; j++) ((float *)b)[j] = FLT_MAX;
        for (int i = 0; i < 4; i++) {
            FmetricsErr e = metrics[i](ws, &r, &d, &s);
            assert(e == FMETRICS_ERR_INVALID_ARGUMENT ||
                   (!e && isfinite(s) && (i != 2 || s < 100)));
        }
        float bad = NAN;
        for (int k = 0; k < 2; k++) {
            size_t at = k ? row * h - 4 : 0;
            memcpy(a + at, &bad, 4);
            for (int i = 0; i < 4; i++)
                assert(metrics[i](ws, &r, &r, &s) ==
                       FMETRICS_ERR_INVALID_ARGUMENT);
            memset(a + at, 0, 4);
        }
    }
    free(a); free(b); free(pad); free(map);
    fmetrics_workspace_destroy(ws);
}

#if defined(__x86_64__)
static void check_scores(void) {
    enum { w = 207, h = 162, n = w * h * 3 };
    uint8_t a[n], b[n];
    uint32_t seed = 42;
    for (int i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        a[i] = seed >> 24;
        b[i] = a[i] ^ ((seed >> 16) & 31);
    }
    FmetricsImg r = {a, w, h, w * 3, 1, 1, false}, d = r;
    d.data = b;
    FmetricsWorkspace *ws = fmetrics_workspace_create();
    for (int i = 0; i < 4; i++) {
        double s;
        assert(!metrics[i](ws, &r, &d, &s));
        const double expected[] = {0.98587688, 0.98795481,
                                   39.76566, 1.4935095};
        const double tolerance[] = {0.0002, 0.00002, 0.002, 0.00002};
        assert(fabs(s - expected[i]) < tolerance[i]);
    }
    fmetrics_workspace_destroy(ws);
}
#endif

int main(void) {
#if defined(__x86_64__)
    check_scores();
#endif
    char data[128];
    ScratchBuffer buf = {data, 128, 1};
    assert(!scratch_alloc(&buf, SIZE_MAX) && buf.offset == 1);
    assert(scratch_alloc(&buf, 64) == data + 64 && buf.offset == 128);
    buf.offset = SIZE_MAX;
    assert(!scratch_alloc(&buf, 1) && buf.offset == SIZE_MAX);
    FmetricsWorkspace ws = {0};
    FmetricsImg r = {data, 1, 1, 3, 1, 1, false};
    double s;
    opt.intensity_target = INFINITY;
    assert(butter(&ws, &r, &r, &s) == FMETRICS_ERR_INVALID_ARGUMENT);
    opt.intensity_target = 80;
    r.height = UINT32_MAX;
    for (int i = 0; i < 4; i++)
        assert(metrics[i](&ws, &r, &r, &s) == FMETRICS_ERR_INVALID_ARGUMENT);
    int widths[] = {8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 160, 161,
                    162, 191, 192, 193, 207, 257, 321};
    for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); i++)
        for (int k = 0; k < 2; k++) check(widths[i], 161 + i % 2, k);
    check(207, 162, false);
    check(2049, 259, false);
    return 0;
}
