# Direct metric invariants

Run from the repository root.

```sh
uv run --no-project --with z3-solver python tests/invariants/prove.py
zig build --release=fast
cc -std=c2x -I. tests/invariants/check.c zig-out/lib/libfmetrics.a -lm -o /tmp/fmetrics-check
/tmp/fmetrics-check
```

For sanitizer coverage, compile the harness separately so its assertions
retain IEEE semantics. Repeat with the two ARM feature macros undefined
to exercise the portable kernels on Apple Silicon.

```sh
cc -std=c2x -I. -O2 -fsanitize=address,undefined -fno-sanitize-recover=all \
    -c tests/invariants/check.c -o /tmp/fmetrics-check.o
for mode in native portable; do
    set --
    if [ "$mode" = portable ]; then
        set -- -U__ARM_NEON -U__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    fi
    cc -std=c2x -O3 -ffast-math -fsanitize=address,undefined \
        -fno-sanitize-recover=all "$@" /tmp/fmetrics-check.o src/fmetrics.c \
        src/iwssim/iwssim.c src/msssim/msssim.c src/ssimulacra2/ssimulacra2.c \
        src/butteraugli/butteraugli.c -lm -o /tmp/fmetrics-check
    /tmp/fmetrics-check || exit 1
done
```

## Proof boundary

Each solver query asks for a violation. An unsatisfiable query proves the
listed implication for every integer in its domain. The plane check enumerates
the actual weight table. The other models use hand-transcribed expressions,
apart from the MS-SSIM ring height. Update them when changing the kernels.
The proofs assume 32-bit signed int, 32- or 64-bit size_t, IEEE binary32 and
binary64, two-byte half precision, and valid buffers with the stated extents.
The C API cannot inspect caller allocation lengths. A workspace needs exclusive
use during each call. Scratch alignment is relative to the allocation base.

- **Scratch.** Rounding up to a multiple of 64 can add at most 63. The
  subtraction check is equivalent to the mathematical fit test. Previously
  offset 1, capacity 128 and request SIZE_MAX wrapped the end to 63.
- **IW-SSIM.** Repeated ceiling halves give ceil(n/16) at the last level.
  The minimum dimension 161 is necessary and sufficient for an 11-wide
  window. The reserve proof bounds each dimension by fractions of its
  original size, then multiplies those fractions for the band areas. The
  two pyramids persist. The temporary phases reuse storage after reset.
  The FP16 parent allocation may need two bytes beyond the rounded-down
  float count, covered by the spare bytes.
- **MS-SSIM.** A batch of four outputs with radius four needs at most
  twelve consecutive rows. Their residues are distinct. The row proof
  covers the eight preceding and sixteen trailing half samples, including
  the last vector of a downsampled odd width.
- **SSIMULACRA2.** The raw and ring estimates allow all three planes at
  every level, including inactive planes. When a smaller map exists, each
  dimension is at most two thirds of its parent. Three maps therefore take
  at most 4(1 + 4/9 + 16/81) bytes per original pixel, below eight.
  At width 16777220 the last coordinate rounds up to the width in
  binary32. Clamp both interpolation neighbors to the allocated plane.

- **Butteraugli.** The local peak includes seven input/output float planes,
  both sets of psychoacoustic planes, and the largest live row or tile
  buffers. Each padded allocation costs at most 64 extra bytes and 63
  alignment bytes. The recursion proof uses the local bound as the base
  case. Only seven planes survive into the strictly smaller child. The
  child can switch from half to float precision. A float parent cannot
  switch to half. For a finite nonnegative map with maximum M > 0,
  M times the power mean of d/M equals the power mean of d. The normalized
  powers are at most one and at least one term equals one. The all-zero
  case returns zero. This is a real-arithmetic identity, with floating-point
  rounding tested separately.

## Counterexamples and limits

The C harness exercises identical images with distinct storage and padding,
unaligned float rows, nonfinite inputs, boundary sizes, maps, large exponents
and workspace reuse. With byte i equal to 19i modulo 256, identical 207×162
images previously scored about 0.99668 in native IW-SSIM. Portable 8×8
SSIMULACRA2 gave about 99.99935. The identity checks apply after validation
and compare active bytes only. Equality of metric scores does not imply
equal pixels. In particular, SSIMULACRA2 and Butteraugli retain the existing
empty-scale behavior for dimensions below eight.

The signed index limits are conservative. Width is at most (INT_MAX − 128)/4
and height is at most INT_MAX/2 − 2. SSIMULACRA2 and Butteraugli reject
magnitudes at or above 2^126 before a float addition can overflow. The final
accumulator checks inspect the exponent through a volatile integer. Without
that barrier the release compiler optimized away a finite check, and
Butteraugli returned success with NaN for black versus FLT_MAX. Detected
nonfinite results return an invalid argument error. These checks do
not establish numerical accuracy for every finite HDR or negative input.
The solver does not verify all C memory accesses, compiler transformations,
floating-point approximations, CLI parsers, bindings, or third-party CVVDP.

## Linux x86-64

The x86-64 score check uses a fixed 207×162 RGB8 pair with a partial SIMD
block. The expected values come from the float kernels at 2d4aca9. Tolerances
allow for differences in floating-point contraction and reduction order
across GCC, Clang and Zig. Run the sanitizer loop above with
`-march=x86-64` and `-march=native` to exercise baseline and native builds.

For a 1920×1080 RGB8 PAM pair on an Intel Core Ultra 9 386H, Zig 0.17.0
ReleaseFast, these are mean CLI wall times in milliseconds. Each command
ran on one performance core with two warmups and ten timed runs. The
measurements include PAM decoding and workspace allocation.

| Metric | main (e6333bc) | Original PR (2d4aca9) | Updated | vs main |
| --- | ---: | ---: | ---: | ---: |
| IW-SSIM | 56.1 | 180.3 | 45.8 | 1.22× |
| MS-SSIM | 19.3 | 32.1 | 13.9 | 1.39× |
| SSIMULACRA2 | 149.0 | 155.1 | 36.6 | 4.07× |
| Butteraugli | 434.1 | 512.0 | 255.6 | 1.70× |

Generate the inputs once and reuse them for each build.

```sh
python - <<'PY'
import random
from pathlib import Path

rng = random.Random(8)
a = rng.randbytes(1920 * 1080 * 3)
b = bytes(x ^ (y & 7) for x, y in zip(a, rng.randbytes(len(a))))
header = b"P7\nWIDTH 1920\nHEIGHT 1080\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n"
for name, data in (("ref", a), ("dst", b)):
    with Path(f"zig-out/bin/{name}.pam").open("xb") as f:
        f.write(header + data)
PY
for metric in iwssim msssim ssimu2 butter; do
    taskset -c 0 hyperfine -N --warmup 2 --runs 10 \
        "./zig-out/bin/fmetrics $metric zig-out/bin/ref.pam zig-out/bin/dst.pam"
done
```
