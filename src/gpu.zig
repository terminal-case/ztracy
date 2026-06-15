//! Tracy GPU protocol wrappers (Tracy 0.13.0 / protocol 76). No Vulkan types here.

const std = @import("std");
const Src = std.builtin.SourceLocation;

const c = @import("c");

pub const GpuContextType = enum(u8) {
    invalid = 0,
    opengl = 1,
    vulkan = 2,
    opencl = 3,
    direct3d12 = 4,
    direct3d11 = 5,
};

pub const GpuContextFlags = struct {
    pub const calibration: u8 = 1 << 0;
};

var next_context_id: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

/// Allocate a unique GPU context id (`u8`, must stay below 255).
pub fn allocContextId() u8 {
    const id = next_context_id.fetchAdd(1, .monotonic);
    if (id >= 255) @panic("ztracy: exhausted GPU context ids (max 254)");
    return id;
}

pub fn allocSrcloc(comptime src: Src, name: []const u8, color: u32) u64 {
    return c.___tracy_alloc_srcloc_name(
        src.line,
        src.file.ptr,
        src.file.len,
        src.fn_name.ptr,
        src.fn_name.len,
        name.ptr,
        name.len,
        color,
    );
}

pub const NewContextParams = struct {
    context: u8,
    gpu_time: i64,
    period: f32,
    flags: u8,
    context_type: GpuContextType,
};

pub fn emitNewContext(params: NewContextParams) void {
    c.___tracy_emit_gpu_new_context_serial(.{
        .gpuTime = params.gpu_time,
        .period = params.period,
        .context = params.context,
        .flags = params.flags,
        .type = @intFromEnum(params.context_type),
    });
}

pub fn emitContextName(context: u8, name: []const u8) void {
    c.___tracy_emit_gpu_context_name_serial(.{
        .context = context,
        .name = name.ptr,
        .len = @intCast(name.len),
    });
}

pub fn emitGpuTime(context: u8, query_id: u16, gpu_time: i64) void {
    c.___tracy_emit_gpu_time_serial(.{
        .gpuTime = gpu_time,
        .queryId = query_id,
        .context = context,
    });
}

pub fn emitGpuZoneBeginAlloc(context: u8, query_id: u16, srcloc: u64) void {
    c.___tracy_emit_gpu_zone_begin_alloc_serial(.{
        .srcloc = srcloc,
        .queryId = query_id,
        .context = context,
    });
}

pub fn emitGpuZoneEnd(context: u8, query_id: u16) void {
    c.___tracy_emit_gpu_zone_end_serial(.{
        .queryId = query_id,
        .context = context,
    });
}

pub const CalibrationParams = struct {
    context: u8,
    gpu_time: i64,
    cpu_delta: i64,
};

pub fn emitCalibration(params: CalibrationParams) void {
    c.___tracy_emit_gpu_calibration_serial(.{
        .gpuTime = params.gpu_time,
        .cpuDelta = params.cpu_delta,
        .context = params.context,
    });
}

pub fn emitGpuTimeSync(context: u8, gpu_time: i64) void {
    c.___tracy_emit_gpu_time_sync_serial(.{
        .gpuTime = gpu_time,
        .context = context,
    });
}
