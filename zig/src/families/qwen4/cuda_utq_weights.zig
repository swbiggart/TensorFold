//! Qwen4 CUDA UTQ session, including the scratch charged by the shared admission plan.
const std = @import("std");
const utq = @import("core").utq;
const ckpt = @import("utq_serve.zig");
const moe = @import("moe_quant.zig");

pub fn Weights(comptime C: type) type {
    const uc = C.utq.Backend(utq);
    const Store = C.utq_store.Store(utq);
    return struct {
        const Self = @This();
        const route = @import("cuda_experts.zig");
        ranked: ?C.Function = null,
        mix: ?C.Function = null,
        store: Store,
        kernels: uc.Kernels,
        x_rot: C.DeviceBuffer,
        partial: C.DeviceBuffer,
        gate_buf: C.DeviceBuffer,
        up_buf: C.DeviceBuffer,
        inter_buf: C.DeviceBuffer,
        slot_out: C.DeviceBuffer,
        max_rows: usize,
        hidden: usize,
        intermediate: usize,

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, d: *const C.Driver, c: anytype, max_rows: usize, p: anytype) !Self {
            try ckpt.verifyOpen(a, io, dir, c, p);
            try moe.geometry(c);
            const layout = try ckpt.servingLayout(max_rows, c.top_k, c.hidden, c.intermediate, c.vocab);
            var kernels = try uc.Kernels.load(d);
            errdefer kernels.unload();
            var cp = try ckpt.openPlan(a, io, dir, c);
            defer cp.deinit();
            var store = try Store.loadPlan(a, io, dir, d, &cp);
            errdefer store.deinit();
            var x_rot = try C.DeviceBuffer.alloc(d, layout.x_rot_bytes);
            errdefer x_rot.free();
            var partial = try C.DeviceBuffer.alloc(d, layout.part_bytes);
            errdefer partial.free();
            var gate_buf = try C.DeviceBuffer.alloc(d, @max(layout.gate_up_bytes, 64));
            errdefer gate_buf.free();
            var up_buf = try C.DeviceBuffer.alloc(d, @max(layout.gate_up_bytes, 64));
            errdefer up_buf.free();
            var inter_buf = try C.DeviceBuffer.alloc(d, @max(layout.inter_bytes, 64));
            errdefer inter_buf.free();
            var slot_out = try C.DeviceBuffer.alloc(d, @max(layout.slot_out_bytes, 64));
            errdefer slot_out.free();

            return .{
                .store = store,
                .kernels = kernels,
                .x_rot = x_rot,
                .partial = partial,
                .gate_buf = gate_buf,
                .up_buf = up_buf,
                .inter_buf = inter_buf,
                .slot_out = slot_out,
                .max_rows = max_rows,
                .hidden = c.hidden,
                .intermediate = c.intermediate,
            };
        }

        pub fn deinit(self: *Self) void {
            self.slot_out.free();
            self.inter_buf.free();
            self.up_buf.free();
            self.gate_buf.free();
            self.partial.free();
            self.x_rot.free();
            self.kernels.unload();
            self.store.deinit();
            self.* = undefined;
        }

        pub fn bindRouting(self: *Self, g: anytype) !void {
            for (0..g.c.layers) |layer| _ = try self.expertWeights(layer);
            self.ranked = try g.activation.?.module.function("q4_route_ranked");
            self.mix = try self.kernels.mod.function("utq_qwen4_mix");
        }

        pub fn expertWeights(self: *const Self, layer: usize) ![3]uc.MoeWeight {
            var ws: [3]uc.MoeWeight = undefined;
            var buf: [96]u8 = undefined;
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |part, i| {
                const name = try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{s}", .{ layer, part });
                const w = self.store.getMoe(name) orelse return error.MissingUtqWeights;
                if (w.num_experts != moe.experts or w.n != w.eff_n or w.k != w.eff_k or
                    w.n != (if (i == 2) self.hidden else self.intermediate) or
                    w.k != (if (i == 2) self.intermediate else self.hidden)) return error.IncompatibleMoeShapes;
                ws[i] = w;
            }
            return ws;
        }

        pub fn projectInt8Gs64(self: *Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !void {
            const n: u32 = @intCast(w.params.n);
            const k: u32 = @intCast(w.params.k);
            const size = try C.utq.gs64Bytes(n, k);
            if (w.params.group != 64 or w.params.scale_kind != .f16 or w.weight.len < size.weight or
                w.scales.len < size.scales or w.scales.ptr & 1 != 0) return error.InvalidAuxShape;
            const src = try route.bind(x, x.rows, k, .bf16);
            const dst = try route.bind(y, x.rows, n, .bf16);
            try self.kernels.launchInt8Gs64Bf16(stream, w.weight.ptr, w.scales.ptr, src.addr, dst.addr, @intCast(x.rows), n, k);
        }

        pub fn projectTrellis(self: *Self, stream: C.Stream, matrix: anytype, x: anytype, y: anytype) !void {
            const name = matrix.utq_name orelse return error.MissingUtqWeights;
            const w = self.store.getDense(name) orelse return error.MissingUtqWeights;
            if (w.n != w.eff_n or w.k != w.eff_k) return error.PaddedUtqShapeUnsupported;
            const src = try route.bind(x, x.rows, w.k, .bf16);
            const dst = try route.bind(y, x.rows, w.n, .bf16);
            if (x.rows > self.max_rows or x.rows > self.x_rot.len / 2 / w.k) return error.ScratchCapacityExceeded;
            const rows: u32 = @intCast(x.rows);
            const split = uc.pickSplitK(w.n, w.k);
            if (rows <= 16 and split > 1 and rows > self.partial.len / 4 / w.n / split)
                return error.ScratchCapacityExceeded;
            try self.kernels.launchPrepDenseBf16(stream, src.addr, w.signs, self.x_rot.ptr, w.k, w.k, rows);
            try self.kernels.launchDense(stream, w, self.x_rot.ptr, self.partial.ptr, dst.addr, rows);
        }

        pub fn routedExperts(self: *Self, stream: C.Stream, layer: usize, x: anytype, logits: anytype, gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
            try @import("cuda_utq_ops.zig").forward(C, self, stream, layer, x, logits, gate, shared, picks, weights, y);
        }
    };
}
