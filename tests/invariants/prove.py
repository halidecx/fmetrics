from pathlib import Path
import re

from z3 import And, If, Ints, Not, Solver, unsat


def prove(name, assumptions, *claims):
    solver = Solver()
    solver.add(*assumptions, Not(And(*claims)))
    result = solver.check()
    if result != unsat:
        raise AssertionError((name, result, solver.model()))
    print(name)


def up(x, n):
    return (x + n - 1) / n * n


w, h, x, y, i, j = Ints("w h x y i j")
offset, size, count = Ints("offset size count")
for bits in (32, 64):
    limit = 2**bits - 1
    aligned = up(offset, 64)
    valid = [0 <= offset, offset <= limit, 0 <= size, size <= limit,
             0 <= count, count <= limit]
    prove(f"scratch {bits}", valid,
          And(offset <= limit - 63, aligned <= size, count <= size - aligned)
          == (aligned + count <= size),
          offset <= aligned, aligned < offset + 64, aligned % 64 == 0)

imax = 2**31 - 1
layout = [w > 0, h > 0, w <= (imax - 128) // 4, h <= imax // 2 - 2]
prove("signed row offsets", layout, 4 * up(w, 8) + 32 <= imax,
      4 * ((h + 1) / 2) <= imax, 2 * h + 2 <= imax)
prove("IW five scales", [w > 0], ((w + 15) / 16 >= 11) == (w >= 161))
prove("IW horizontal blur", [0 <= x, x + 8 <= w - 10], x + 10 + 7 < w)
prove("IW integer luma", [0 <= x, x <= 255, 0 <= y, y <= 255,
                          0 <= i, i <= 255],
      (19595 * x + 38470 * y + 7471 * i + 256) / 512 <= 32767)
prove("Butteraugli Malta", [w >= 8, 0 <= x, x < w, -4 <= i, i <= 4],
      0 <= 4 + x + i, 4 + x + i + 7 < up(w + 16, 8))

root = Path(__file__).resolve().parents[2] / "src"
ms = (root / "msssim/msssim.c").read_text()
ring = int(re.search(r"#define RING_H (\d+)", ms)[1])
prove("MS live rows", [y >= 0, y - 4 <= i, i < j, j <= y + 7],
      i % ring != j % ring)
prove("MS row padding", [w >= 8], up(w, 8) + 8 <= w + 16,
      2 * up((w + 1) / 2, 8) <= w + 16,
      8 + 3 * (up(w, 8) + 24) + w + 16 <= 4 * (up(w, 8) + 24))
prove("SSIMULACRA2 reflection", [h >= 8, -4 <= y, y <= h + 3],
      0 <= If(y < 0, -y, If(y >= h, 2 * h - 2 - y, y)),
      If(y < 0, -y, If(y >= h, 2 * h - 2 - y, y)) < h)
prove("SSIMULACRA2 samples", [w > 0, 0 <= i, i < 4],
      (2 * i + 1) * w / 8 < w)
prove("SSIMULACRA2 raw padding", [w >= 8], w + 20 <= up(w, 8) + 24,
      up(w, 8) + 4 <= w + 20)

ms_bytes = 4160 + 4 * (up(w, 8) + 16)
s2_bytes = 0
for level in range(5):
    sw = (w + 2**level - 1) / 2**level
    stride = up(sw, 8)
    ms_bytes += ((ring + 1) * stride + 24) * 16 + 320
    raw = ((stride + 24) * 12 + 8) * 4
    s2_bytes += 3 * (2 * (raw + 63) + stride * 4 * 12 * 4 + 63)
    if level:
        s2_bytes += 2 * (sw * 24 + 63)
    if level < 3:
        s2_bytes += 63
prove("MS reserve", [w >= 8], ms_bytes <= 512 * w + 16384)
prove("SSIMULACRA2 non-map storage", [w >= 8],
      s2_bytes <= 2560 * w + 65536)
prove("SSIMULACRA2 map shrink", [w >= 8], 3 * ((w + 1) / 2) <= 2 * w)

pixels, child, quarter = Ints("pixels child quarter")
prove("IW shrink", [w >= 161], 16 * ((w + 1) / 2) <= 9 * w,
      16 * ((w + 3) / 4) <= 5 * w, 16 * ((w + 7) / 8) <= 3 * w,
      16 * ((w + 15) / 16) <= 2 * w)
iw_extra = (84 * w + 32768) * 4 + 4096
prove("IW temporary storage", [w >= 161],
      16 * (w + 31) * 4 + 16 * 63 <= iw_extra,
      88 * ((w + 15) / 16) * 4 + 11 * 63 <= iw_extra,
      16 * w + 16 * 63 + 4 <= iw_extra,
      176 * 208 * 2 + 16 * 63 + 4 <= iw_extra,
      128 * 144 * 4 + 16 * 63 <= iw_extra)
bands = 256 + 81 + 25 + 9 + 4
prove("IW reserve", [w >= 161, pixels >= 161 * w],
      (8 * bands + 4 * (81 + 25 + 9 * 16)) * pixels + 256 * iw_extra
      <= 256 * (32 * pixels + 262144))

qstride = up((w / 2 + 1) / 2 + 5, 8)
prove("Butteraugli quarter plane", [w >= 32], 15 * qstride <= 8 * w,
      10 * ((w / 2 + 1) / 2 + 1) <= 3 * w)
st, half, full = up(w + 8, 8), up(w / 2 + 9, 8), up(w + 16, 8)
fast = 60 * pixels + (w + 64) * 800 + 262144
slow = 116 * pixels + (w + 64) * 304 + 65536
fixed = 56 * pixels + 24 * quarter + 29 * 127
prove("Butteraugli FP16 storage",
      [w >= 32, pixels >= 32 * w, 25 * quarter <= 4 * pixels],
      fixed + 4 * (120 * st + 12 * half + 53 * qstride) <= fast,
      fixed + 2 * (10 * full + 273 * st + 19 * half) + 4 * full <= fast,
      fixed + 20 * half <= fast, fixed + 16 * st <= fast)
prove("Butteraugli FP32 storage", [w >= 1, pixels >= w],
      116 * pixels + 29 * 127 + 33 * full * 4 <= slow)
prove("Butteraugli recursion shrink", [w >= 15],
      15 * ((w + 1) / 2) <= 8 * w)
prove("Butteraugli FP16 recursion shrink", [w >= 32],
      64 * ((w + 1) / 2) <= 33 * w)
live = 28 * pixels + 7 * 127
next_w = (w + 1) / 2
next_slow = 116 * child + (next_w + 64) * 304 + 65536
next_fast = 60 * child + (next_w + 64) * 800 + 262144
prove("Butteraugli FP32 recursion", [w >= 15, pixels >= 15 * w,
      225 * child <= 64 * pixels], live + next_slow <= slow)
prove("Butteraugli FP16 recursion", [w >= 32, pixels >= 32 * w,
      4096 * child <= 1089 * pixels],
      live + next_slow <= fast, live + next_fast <= fast)

s2 = (root / "ssimulacra2/ssimulacra2.c").read_text()
table = re.search(r"weight\[108\] = \{([^}]+)\}", s2)[1]
weights = [float(v) for v in table.split(",") if v.strip()]
requirements = [len(weights) == 108]
for channel in range(3):
    for level in range(6):
        start = channel * 36 + level * 6
        a, b, c, d, e, f = weights[start:start + 6]
        ssim = a + d > 0.01
        edge = b + c + e + f > 0.01
        if level == 0:
            requirements.append((ssim or edge) == (channel == 1))
        if level == 5 or (channel == 2 and level == 1):
            requirements.append(not (ssim or edge))
        if level <= 3 and a < 50 and edge:
            requirements.append(ssim)
prove("SSIMULACRA2 plane dependencies", [], *requirements)

u = Ints("u")[0]
prove("RGB sign stripping", [0 <= u, u < 2**32],
      ((2 * u) % 2**32) / 2 == u % 2**31)
prove("RGB four-term sum", [0 <= x, x <= (2**24 - 1) * 2**102],
      4 * x <= (2**24 - 1) * 2**104)
