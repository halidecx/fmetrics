const std = @import("std");
const imgio = @import("simpleimgio");
const Converter = @This();
const Vec = @Vector(8, f32);

width: usize,
height: usize,
stride: usize,
scratch: []f32,
transfer: *const Transfer,

fn encode(v: f32) u8 {
    const encoded = if (v <= 0.0031308) v * 12.92 else 1.055 * std.math.pow(f32, v, 1.0 / 2.4) - 0.055;
    return @intFromFloat(@round(std.math.clamp(encoded, 0, 1) * 255));
}

pub const Transfer = struct {
    gamma: [4097]f32,
    base: [4096]u8,
    threshold: [4096]f32,

    pub fn init(height: usize) Transfer {
        var self: Transfer = undefined;
        const hd = height > 650;
        for (&self.gamma, 0..) |*v, i| v.* = std.math.pow(f32, @as(f32, @floatFromInt(i)) / 4096, if (hd) 2.4 else 2.6);
        for (&self.base, &self.threshold, 0..) |*base, *threshold, i| {
            const x: f32 = @floatFromInt(i);
            base.* = encode(if (hd) self.gamma[i] else x / 4096);
            const next = encode(if (hd) self.gamma[i + 1] else (x + 1) / 4096);
            threshold.* = std.math.inf(f32);
            if (base.* == next) continue;
            std.debug.assert(next == base.* + 1);
            var lo: u32 = @bitCast(x);
            var hi: u32 = @bitCast(x + 1);
            while (hi - lo > 1) {
                const mid = lo + (hi - lo) / 2;
                const value: f32 = @bitCast(mid);
                if (encode(if (hd) self.linear(value) else value / 4096) == base.*) lo = mid else hi = mid;
            }
            threshold.* = @bitCast(hi);
        }
        return self;
    }

    fn linear(self: *const Transfer, x: f32) f32 {
        const i: usize = @min(@as(usize, @intFromFloat(x)), 4095);
        return self.gamma[i] + (x - @as(f32, @floatFromInt(i))) * (self.gamma[i + 1] - self.gamma[i]);
    }

    fn lookup(self: *const Transfer, values: Vec) @Vector(8, u8) {
        const x = scaled(values);
        const indices: @Vector(8, u32) = @intFromFloat(@min(x, splat(4095)));
        var base: @Vector(8, u8) = undefined;
        var threshold: Vec = undefined;
        inline for (0..8) |k| {
            base[k] = self.base[indices[k]];
            threshold[k] = self.threshold[indices[k]];
        }
        return base + @as(@Vector(8, u8), @intFromBool(x >= threshold));
    }

    fn decode(self: *const Transfer, values: Vec) Vec {
        const x = scaled(values);
        var out: Vec = undefined;
        inline for (0..8) |k| out[k] = self.linear(x[k]);
        return out;
    }
};

fn splat(x: f32) Vec {
    return @splat(x);
}

fn scaled(x: Vec) Vec {
    return @min(@max(x, splat(0)), splat(1)) * splat(4096);
}

pub fn init(allocator: std.mem.Allocator, width: usize, height: usize, transfer: *const Transfer) !Converter {
    const stride = std.mem.alignForward(usize, width, 16);
    return .{ .width = width, .height = height, .stride = stride, .scratch = try allocator.alloc(f32, stride * 9 + 4), .transfer = transfer };
}

pub fn deinit(self: *Converter, allocator: std.mem.Allocator) void {
    allocator.free(self.scratch);
}

fn cubic(a: Vec, b: Vec, c: Vec, d: Vec, t: Vec) Vec {
    const m0 = (c - a) * splat(0.5);
    const m1 = (d - b) * splat(0.5);
    return ((splat(2) * b + m0 - splat(2) * c + m1) * t + (-splat(3) * b + splat(3) * c - splat(2) * m0 - m1)) * t * t + m0 * t + b;
}

fn normalize(comptime T: type, src: []const u8, dst: []f32, offset: f32, scale: f32) void {
    const samples = std.mem.bytesAsSlice(T, src);
    var i: usize = 0;
    while (i + 8 <= samples.len) : (i += 8) {
        var v: @Vector(8, T) = samples[i..][0..8].*;
        if (comptime @import("builtin").cpu.arch.endian() == .big and T == u16) v = @byteSwap(v);
        dst[i..][0..8].* = (@as(Vec, @floatFromInt(v)) - splat(offset)) * splat(scale);
    }
    while (i < samples.len) : (i += 1) dst[i] = (@as(f32, @floatFromInt(std.mem.littleToNative(T, samples[i]))) - offset) * scale;
    @memset(dst[samples.len..], dst[samples.len - 1]);
}

fn horizontal(samples: []const f32, out: []f32, center: bool) void {
    var i: usize = 0;
    while (i < out.len / 2) : (i += 8) {
        const a: Vec = samples[i..][0..8].*;
        const b: Vec = samples[i + 1 ..][0..8].*;
        const c: Vec = samples[i + 2 ..][0..8].*;
        const d: Vec = samples[i + 3 ..][0..8].*;
        const e: Vec = samples[i + 4 ..][0..8].*;
        const even = if (center) cubic(a, b, c, d, splat(0.75)) else c;
        const odd = cubic(b, c, d, e, splat(if (center) 0.25 else 0.5));
        inline for (0..8) |k| {
            out[2 * (i + k)] = even[k];
            out[2 * (i + k) + 1] = odd[k];
        }
    }
}

fn vertical(rows: [4][]f32, x: usize, t: Vec) Vec {
    return cubic(rows[0][x..][0..8].*, rows[1][x..][0..8].*, rows[2][x..][0..8].*, rows[3][x..][0..8].*, t);
}

pub fn convert(self: *const Converter, frame: imgio.YuvFrame, rgb: []u8) !void {
    if (frame.width != self.width or frame.height != self.height) return error.DimensionMismatch;
    if (frame.chroma != .yuv420) return error.UnsupportedChroma;
    if (rgb.len != self.width * self.height * 3) return error.BadImageData;
    if (frame.bit_depth == .b8) return self.convertTyped(u8, frame, rgb);
    return self.convertTyped(u16, frame, rgb);
}

fn convertTyped(self: *const Converter, comptime T: type, frame: imgio.YuvFrame, rgb: []u8) !void {
    const width = self.width;
    const height = self.height;
    const cw = (width + 1) / 2;
    const ch = (height + 1) / 2;
    const ybytes = width * @sizeOf(T);
    const cbytes = cw * @sizeOf(T);
    if (frame.y.len != ybytes * height or frame.u.len != cbytes * ch or frame.v.len != cbytes * ch) return error.BadPlaneSize;
    const full = frame.color_range == .full;
    const bits: u5 = @intCast(@backingInt(frame.bit_depth));
    const scale: f32 = @floatFromInt(@as(u32, 1) << (bits - 8));
    const peak: f32 = @floatFromInt((@as(u32, 1) << bits) - 1);
    const yoff: f32 = if (full) 0 else 16 * scale;
    const yscale: f32 = 1 / (if (full) peak else 219 * scale);
    const coff: f32 = if (full) peak * 0.5 else 128 * scale;
    const cscale: f32 = 1 / (if (full) peak else 224 * scale);
    const center = frame.chroma_location == .center;
    const top = frame.chroma_location == .top_left;
    const hd = height > 650;
    const kr: f32 = if (hd) 0.2126 else 0.299;
    const kb: f32 = if (hd) 0.0722 else 0.114;
    const stride = self.stride;
    const tmp = self.scratch[8 * stride ..];
    var cached: [4]usize = @splat(ch);
    // Convert to sRGB8 after range expansion and chroma reconstruction.
    // Linear RGB keeps the source bit depth until the final quantization.
    for (0..height) |y| {
        const pos = (@as(f32, @floatFromInt(y)) - @as(f32, if (top) 0 else 0.5)) * 0.5;
        const base: isize = @intFromFloat(@floor(pos));
        const t = splat(pos - @floor(pos));
        var rows: [2][4][]f32 = undefined;
        for (0..4) |k| {
            const cy: usize = @intCast(std.math.clamp(base + @as(isize, @intCast(k)) - 1, 0, @as(isize, @intCast(ch)) - 1));
            const slot = cy % 4;
            for ([_][]const u8{ frame.u, frame.v }, 0..) |plane, c| {
                const row = self.scratch[(4 * c + slot) * stride ..][0..stride];
                rows[c][k] = row;
                if (cached[slot] == cy) continue;
                normalize(T, plane[cy * cbytes ..][0..cbytes], tmp[2 .. stride / 2 + 4], coff, cscale);
                @memset(tmp[0..2], tmp[2]);
                horizontal(tmp, row, center);
            }
            cached[slot] = cy;
        }
        normalize(T, frame.y[y * ybytes ..][0..ybytes], tmp[0..stride], yoff, yscale);
        var x: usize = 0;
        while (x < width) : (x += 8) {
            const luma: Vec = tmp[x..][0..8].*;
            const u = vertical(rows[0], x, t);
            const v = vertical(rows[1], x, t);
            var r = luma + splat(2 * (1 - kr)) * v;
            var b = luma + splat(2 * (1 - kb)) * u;
            var g = (luma - splat(kr) * r - splat(kb) * b) / splat(1 - kr - kb);
            if (!hd) {
                const lr = self.transfer.decode(r);
                const lg = self.transfer.decode(g);
                const lb = self.transfer.decode(b);
                r = splat(1.04375680) * lr - splat(0.0439694773) * lg - splat(0.0000922670094) * lb;
                g = splat(0.000131826807) * lr + splat(0.999990747) * lg + splat(0.00000768246702) * lb;
                b = splat(0.0000418516525) * lr + splat(0.0118355748) * lg + splat(0.988007223) * lb;
            }
            const red = self.transfer.lookup(r);
            const green = self.transfer.lookup(g);
            const blue = self.transfer.lookup(b);
            var packed_rgb: [24]u8 = undefined;
            inline for (0..8) |k| packed_rgb[3 * k ..][0..3].* = .{ red[k], green[k], blue[k] };
            const n = 3 * @as(usize, @min(8, width - x));
            @memcpy(rgb[3 * (y * width + x) ..][0..n], packed_rgb[0..n]);
        }
    }
}

test "RGB8 conversion matches simpleimgio and sRGB quantization" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(1234);
    const random = prng.random();
    for ([_]usize{ 652, 651, 650, 1 }, [_]usize{ 32, 33, 17, 1 }) |height, width| {
        const transfer = Transfer.init(height);
        var converter = try Converter.init(allocator, width, height, &transfer);
        defer converter.deinit(allocator);
        var reference = try imgio.YuvRgbConverter.init(allocator, width, height);
        defer reference.deinit();
        const rgb = try allocator.alloc(u8, width * height * 3);
        defer allocator.free(rgb);
        const linear = try allocator.alloc(f32, rgb.len);
        defer allocator.free(linear);
        const expected = try allocator.alloc(u8, rgb.len);
        defer allocator.free(expected);
        for ([_]imgio.BitDepth{ .b8, .b9, .b10, .b12, .b16 }) |depth| {
            const bytes: usize = if (depth == .b8) 1 else 2;
            const n = width * height * bytes;
            const c = ((width + 1) / 2) * ((height + 1) / 2) * bytes;
            const buf = try allocator.alloc(u8, n + 2 * c);
            defer allocator.free(buf);
            var frame = imgio.YuvFrame{ .width = width, .height = height, .bit_depth = depth, .y = buf[0..n], .u = buf[n..][0..c], .v = buf[n + c ..] };
            for ([_]imgio.yuv.ChromaLocation{ .unspecified, .left, .center, .top_left }) |location| {
                frame.chroma_location = location;
                for ([_]imgio.yuv.ColorRange{ .limited, .full }) |range| {
                    frame.color_range = range;
                    random.bytes(buf);
                    if (bytes == 2) {
                        for (0..buf.len / 2) |i| buf[2 * i + 1] >>= @intCast(16 - @backingInt(depth));
                    }
                    try converter.convert(frame, rgb);
                    try reference.convert(frame, linear);
                    for (linear, expected) |v, *dst| dst.* = encode(v);
                    try std.testing.expectEqualSlices(u8, expected, rgb);
                }
            }
        }
    }
}

test "RGB8 rounding boundaries" {
    for ([_]usize{ 650, 651 }) |height| {
        const transfer = Transfer.init(height);
        for (transfer.threshold) |cut| {
            if (!std.math.isFinite(cut)) continue;
            var values: Vec = undefined;
            inline for (0..8) |k| {
                const bits: u32 = @bitCast(cut);
                const v: f32 = @bitCast(bits - 4 + @as(u32, k));
                values[k] = v / 4096;
            }
            const actual = transfer.lookup(values);
            inline for (0..8) |k| {
                const v = if (height > 650) transfer.linear(values[k] * 4096) else values[k];
                try std.testing.expectEqual(encode(v), actual[k]);
            }
        }
    }
}
