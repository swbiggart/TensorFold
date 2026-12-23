//! UTQ CUDA kernel launch limits (image "utq"); cubin resource measurements stay pending until measured per SM.
const std = @import("std");
const registry = @import("registry.zig");

const R = registry.CudaRecord;

const Pair = struct { cb: u8, r: u8 };
const pairs = [_]Pair{
    .{ .cb = 0, .r = 3 }, .{ .cb = 0, .r = 4 }, .{ .cb = 0, .r = 5 },  .{ .cb = 0, .r = 6 },  .{ .cb = 0, .r = 7 },
    .{ .cb = 1, .r = 8 }, .{ .cb = 1, .r = 9 }, .{ .cb = 1, .r = 10 }, .{ .cb = 1, .r = 11 }, .{ .cb = 1, .r = 12 },
    .{ .cb = 2, .r = 8 }, .{ .cb = 2, .r = 9 }, .{ .cb = 2, .r = 10 }, .{ .cb = 2, .r = 11 }, .{ .cb = 2, .r = 12 },
};

const Spec = struct { prefix: []const u8, suffix: []const u8, threads: u32 };
const pair_specs = [_]Spec{
    .{ .prefix = "utq_dec_sk_", .suffix = "_b1", .threads = 128 },
    .{ .prefix = "utq_dec_sk_", .suffix = "_b4", .threads = 128 },
    .{ .prefix = "utq_dense_dec_", .suffix = "_b1", .threads = 256 },
    .{ .prefix = "utq_dense_dec_", .suffix = "_b2", .threads = 256 },
    .{ .prefix = "utq_dense_tc_", .suffix = "_b8", .threads = 128 },
    .{ .prefix = "utq_dense_tc_", .suffix = "_b16", .threads = 128 },
    .{ .prefix = "utq_dense_tc_", .suffix = "_b32", .threads = 128 },
    .{ .prefix = "utq_pre_bf16_", .suffix = "", .threads = 128 },
    .{ .prefix = "utq_deq_bf16_", .suffix = "", .threads = 128 },
    .{ .prefix = "utq_emb_bf16_", .suffix = "", .threads = 128 },
};

fn rec(comptime sym: [:0]const u8, threads: u32) R {
    return .{
        .launch = .{ .name = "utq " ++ sym, .symbol = sym, .image = "utq", .threads = threads, .min_sm = 80 },
        .usage = registry.none,
        .later_pending = true,
    };
}

const common = [_]R{
    rec("utq_prep_bf16_su", 128),
    rec("utq_prep_dense_bf16", 128),
    rec("utq_fill_dense_tiles", 256),
    rec("utq_splitk_reduce_f32", 256),
    rec("utq_dense_splitk_reduce_bf16", 256),
    rec("utq_build_expert_tiles", 256),
    rec("utq_swiglu_bf16", 256),
    rec("utq_round_bf16", 256),
    rec("utq_qwen4_mix", 128),
    rec("utq_int8_gs64_bf16", 128),
};

const pair_records = blk: {
    @setEvalBranchQuota(100_000);
    var out: [pairs.len * pair_specs.len]R = undefined;
    var i: usize = 0;
    for (pairs) |p| {
        for (pair_specs) |s| {
            const sym = std.fmt.comptimePrint("{s}cb{d}_r{d}{s}", .{ s.prefix, p.cb, p.r, s.suffix });
            out[i] = rec(sym, s.threads);
            i += 1;
        }
    }
    break :blk out;
};

pub const cuda = common ++ pair_records;

test "UTQ CUDA launch records cover every initial kernel with pending resource usage" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 160), cuda.len);
    for (cuda) |r| {
        try t.expectEqualStrings("utq", r.launch.image);
        try t.expectEqual(@as(u32, 80), r.launch.min_sm);
        try t.expect(r.later_pending);
        for (r.usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
    }
    var seen: usize = 0;
    for (registry.cuda_pending) |r| {
        if (std.mem.eql(u8, r.launch.image, "utq")) seen += 1;
    }
    try t.expectEqual(cuda.len, seen);
}
