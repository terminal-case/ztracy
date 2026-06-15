//! Generic Vulkan GPU timing context for Tracy (comptime duck-typed over vk module + dispatch).

const std = @import("std");
const Src = std.builtin.SourceLocation;

const c = @import("c");
const gpu = @import("gpu.zig");

pub const default_query_count: u32 = 4096;

pub fn VkContext(comptime vk: type, comptime Dispatch: type) type {
    return struct {
        const Self = @This();

        context: u8,
        query_pool: vk.QueryPool,
        query_count: u32,
        head: u64,
        tail: u64,
        old_cnt: u32,
        results: []i64,
        period: f32,
        device: vk.Device,
        vkd: Dispatch,
        allocator: std.mem.Allocator,

        pub const InitParams = struct {
            vkd: Dispatch,
            device: vk.Device,
            queue: vk.Queue,
            cmd: vk.CommandBuffer,
            timestamp_period: f32,
            context_name: []const u8 = "Vulkan",
            query_count: u32 = default_query_count,
            allocator: std.mem.Allocator,
        };

        pub fn init(params: InitParams) !Self {
            if (params.query_count == 0 or params.query_count > 65536) return error.InvalidQueryCount;
            if (params.timestamp_period <= 0.0) return error.InvalidTimestampPeriod;

            const context = gpu.allocContextId();

            const query_pool = try params.vkd.createQueryPool(params.device, &.{
                .query_type = .timestamp,
                .query_count = params.query_count,
                .pipeline_statistics = .{},
                .p_next = null,
            }, null);
            errdefer params.vkd.destroyQueryPool(params.device, query_pool, null);

            // Reset the full query pool once at init (mirrors TracyVulkan.hpp).
            {
                try params.vkd.resetCommandBuffer(params.cmd, .{});
                try params.vkd.beginCommandBuffer(params.cmd, &.{ .flags = .{ .one_time_submit_bit = true } });
                params.vkd.cmdResetQueryPool(params.cmd, query_pool, 0, params.query_count);
                try params.vkd.endCommandBuffer(params.cmd);
                try submitAndWait(params.vkd, params.queue, params.cmd);
            }

            // Seed GPU timestamp at query 0 for context registration.
            {
                try params.vkd.resetCommandBuffer(params.cmd, .{});
                try params.vkd.beginCommandBuffer(params.cmd, &.{ .flags = .{ .one_time_submit_bit = true } });
                params.vkd.cmdWriteTimestamp(params.cmd, .{ .top_of_pipe_bit = true }, query_pool, 0);
                try params.vkd.endCommandBuffer(params.cmd);
                try submitAndWait(params.vkd, params.queue, params.cmd);
            }

            var seed_gpu_time: i64 = 0;
            _ = params.vkd.getQueryPoolResults(params.device, query_pool, 0, 1, @sizeOf(i64), @ptrCast(&seed_gpu_time), @sizeOf(i64), .{ .@"64_bit" = true, .wait_bit = true }) catch return error.SeedTimestampFailed;

            {
                try params.vkd.resetCommandBuffer(params.cmd, .{});
                try params.vkd.beginCommandBuffer(params.cmd, &.{ .flags = .{ .one_time_submit_bit = true } });
                params.vkd.cmdResetQueryPool(params.cmd, query_pool, 0, 1);
                try params.vkd.endCommandBuffer(params.cmd);
                try submitAndWait(params.vkd, params.queue, params.cmd);
            }

            gpu.emitNewContext(.{
                .context = context,
                .gpu_time = seed_gpu_time,
                .period = params.timestamp_period,
                .flags = 0,
                .context_type = .vulkan,
            });
            gpu.emitContextName(context, params.context_name);

            const results = try params.allocator.alloc(i64, params.query_count * 2);
            errdefer params.allocator.free(results);

            return .{
                .context = context,
                .query_pool = query_pool,
                .query_count = params.query_count,
                .head = 0,
                .tail = 0,
                .old_cnt = 0,
                .results = results,
                .period = params.timestamp_period,
                .device = params.device,
                .vkd = params.vkd,
                .allocator = params.allocator,
            };
        }

        pub fn deinit(self: *Self) void {
            self.vkd.destroyQueryPool(self.device, self.query_pool, null);
            self.query_pool = .null_handle;
            self.allocator.free(self.results);
            self.results = &.{};
        }

        pub const Scope = struct {
            ctx: *Self,
            cmd: vk.CommandBuffer,
            active: bool,

            pub fn end(self: Scope) void {
                if (!self.active) return;
                const end_query_id = self.ctx.nextQueryId();
                self.ctx.vkd.cmdWriteTimestamp(self.cmd, .{ .bottom_of_pipe_bit = true }, self.ctx.query_pool, end_query_id);
                gpu.emitGpuZoneEnd(self.ctx.context, end_query_id);
            }
        };

        pub fn zone(self: *Self, cmd: vk.CommandBuffer, comptime src: Src, name: []const u8) Scope {
            const srcloc = gpu.allocSrcloc(src, name, 0);
            return self.zoneSrcloc(cmd, srcloc);
        }

        pub fn zoneSrcloc(self: *Self, cmd: vk.CommandBuffer, srcloc: u64) Scope {
            if (c.___tracy_connected() == 0) {
                return .{ .ctx = self, .cmd = cmd, .active = false };
            }

            const begin_query_id = self.nextQueryId();
            self.vkd.cmdWriteTimestamp(cmd, .{ .bottom_of_pipe_bit = true }, self.query_pool, begin_query_id);
            gpu.emitGpuZoneBeginAlloc(self.context, begin_query_id, srcloc);

            return .{ .ctx = self, .cmd = cmd, .active = true };
        }

        pub fn collect(self: *Self, cmd: vk.CommandBuffer) void {
            if (c.___tracy_connected() == 0) {
                self.vkd.cmdResetQueryPool(cmd, self.query_pool, 0, self.query_count);
                self.tail = self.head;
                self.old_cnt = 0;
                return;
            }

            const head = self.head;
            if (self.tail == head) return;

            const wrapped_tail: u32 = @intCast(self.tail % self.query_count);

            var cnt: u32 = undefined;
            if (self.old_cnt != 0) {
                cnt = self.old_cnt;
                self.old_cnt = 0;
            } else {
                cnt = @intCast(head - self.tail);
                if (cnt > self.query_count) cnt = self.query_count;
                if (wrapped_tail + cnt > self.query_count) {
                    cnt = self.query_count - wrapped_tail;
                }
            }

            const stride: vk.DeviceSize = @sizeOf(i64) * 2;
            const data_size: vk.DeviceSize = @as(vk.DeviceSize, cnt) * stride;
            _ = self.vkd.getQueryPoolResults(
                self.device,
                self.query_pool,
                wrapped_tail,
                cnt,
                data_size,
                @ptrCast(self.results.ptr),
                stride,
                .{ .@"64_bit" = true, .with_availability_bit = true },
            ) catch return;

            var idx: u32 = 0;
            while (idx < cnt) : (idx += 1) {
                const avail = self.results[idx * 2 + 1];
                if (avail == 0) {
                    self.old_cnt = cnt - idx;
                    cnt = idx;
                    break;
                }
                const query_id: u16 = @intCast(wrapped_tail + idx);
                gpu.emitGpuTime(self.context, query_id, self.results[idx * 2]);
            }

            if (cnt > 0) {
                self.vkd.cmdResetQueryPool(cmd, self.query_pool, wrapped_tail, cnt);
            }

            self.tail += cnt;
        }

        fn nextQueryId(self: *Self) u16 {
            const id = self.head;
            self.head += 1;
            return @intCast(id % self.query_count);
        }

        fn submitAndWait(vkd: Dispatch, queue: vk.Queue, cmd: vk.CommandBuffer) !void {
            try vkd.queueSubmit(queue, 1, @ptrCast(&vk.SubmitInfo{
                .wait_semaphore_count = 0,
                .p_wait_semaphores = null,
                .p_wait_dst_stage_mask = null,
                .command_buffer_count = 1,
                .p_command_buffers = @ptrCast(&cmd),
                .signal_semaphore_count = 0,
                .p_signal_semaphores = null,
            }), .null_handle);
            try vkd.queueWaitIdle(queue);
        }
    };
}
