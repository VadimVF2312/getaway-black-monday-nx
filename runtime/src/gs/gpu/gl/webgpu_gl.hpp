#pragma once

// The part of the WebGPU C API that gpu.cpp uses for buffers and readback, over OpenGL.
// Calls take effect at once, so encoders and command buffers are only placeholders.

#include "gl_api.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

struct GlBuffer {
    gl::Uint id = 0;
    std::uint64_t size = 0;
    void *fence = nullptr, *mapped = nullptr;
};
using WGPUBuffer = GlBuffer *;
using WGPUDevice = const void *;
using WGPUQueue = const void *;
using WGPUInstance = const void *;
using WGPUCommandEncoder = const void *;
using WGPUCommandBuffer = const void *;
using WGPUBufferUsage = unsigned;
inline constexpr WGPUBufferUsage WGPUBufferUsage_MapRead = 1, WGPUBufferUsage_CopySrc = 4, WGPUBufferUsage_CopyDst = 8, WGPUBufferUsage_Uniform = 64, WGPUBufferUsage_Storage = 128;
inline constexpr std::size_t WGPU_STRLEN = static_cast<std::size_t>(-1);
struct WGPUStringView { const char *data = nullptr; std::size_t length = 0; };
enum WGPUMapAsyncStatus { WGPUMapAsyncStatus_Success = 1 };
enum WGPUQueueWorkDoneStatus { WGPUQueueWorkDoneStatus_Success = 1 };
enum WGPUCallbackMode { WGPUCallbackMode_AllowProcessEvents };
inline constexpr int WGPUMapMode_Read = 1;
struct WGPUBufferDescriptor { std::uint64_t size = 0; WGPUBufferUsage usage = 0; };
struct WGPUBufferMapCallbackInfo {
    WGPUCallbackMode mode{};
    void (*callback)(WGPUMapAsyncStatus, WGPUStringView, void *, void *) = nullptr;
    void *userdata1 = nullptr, *userdata2 = nullptr;
};
struct WGPUQueueWorkDoneCallbackInfo {
    WGPUCallbackMode mode{};
    void (*callback)(WGPUQueueWorkDoneStatus, WGPUStringView, void *, void *) = nullptr;
    void *userdata1 = nullptr, *userdata2 = nullptr;
};
#define WGPU_BUFFER_DESCRIPTOR_INIT {}
#define WGPU_BUFFER_MAP_CALLBACK_INFO_INIT {}
#define WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT {}

struct GlPendingMap { WGPUBuffer buffer; WGPUBufferMapCallbackInfo info; };
inline std::vector<GlPendingMap> g_gl_maps;

inline WGPUBuffer wgpuDeviceCreateBuffer(WGPUDevice, const WGPUBufferDescriptor *d) {
    auto *b = new GlBuffer;
    b->size = d->size;
    gl::GenBuffers(1, &b->id);
    gl::BindBuffer(gl::kCopyWrite, b->id);
    gl::BufferData(gl::kCopyWrite, static_cast<gl::Ptr>(d->size), nullptr, d->usage & WGPUBufferUsage_MapRead ? gl::kStreamRead : gl::kDynamicCopy);
    // WebGPU promises zeroed memory
    const std::uint32_t zero = 0;
    gl::ClearBufferData(gl::kCopyWrite, 0x8236, 0x8D94, 0x1405, &zero);
    return b;
}
inline void wgpuBufferRelease(WGPUBuffer b) {
    if (b->fence) gl::DeleteSync(b->fence);
    gl::DeleteBuffers(1, &b->id);
    delete b;
}
inline void wgpuQueueWriteBuffer(WGPUQueue, WGPUBuffer b, std::uint64_t offset, const void *data, std::size_t bytes) {
    if (!bytes) return;
    gl::BindBuffer(gl::kCopyWrite, b->id);
    gl::BufferSubData(gl::kCopyWrite, static_cast<gl::Ptr>(offset), static_cast<gl::Ptr>(bytes), data);
}
// For buffers rewritten whole on every submit: the driver hands out fresh memory instead of waiting for the GPU.
// Only the used part is mapped: the Switch's driver copies every mapped byte.
inline void gl_stream(WGPUBuffer b, const void *data, std::size_t bytes) {
    if (!bytes) return;
    gl::BindBuffer(gl::kCopyWrite, b->id);
    if (void *to = gl::MapBufferRange(gl::kCopyWrite, 0, static_cast<gl::Ptr>(bytes), gl::kMapWrite | gl::kMapInvalidate)) {
        std::memcpy(to, data, bytes);
        gl::UnmapBuffer(gl::kCopyWrite);
    } else {
        gl::BufferSubData(gl::kCopyWrite, 0, static_cast<gl::Ptr>(bytes), data);
    }
}
inline WGPUCommandEncoder wgpuDeviceCreateCommandEncoder(WGPUDevice, const void *) { return nullptr; }
inline WGPUCommandBuffer wgpuCommandEncoderFinish(WGPUCommandEncoder, const void *) { return nullptr; }
inline void wgpuQueueSubmit(WGPUQueue, std::size_t, const WGPUCommandBuffer *) {}
inline void wgpuCommandBufferRelease(WGPUCommandBuffer) {}
inline void wgpuCommandEncoderRelease(WGPUCommandEncoder) {}
inline void wgpuCommandEncoderCopyBufferToBuffer(WGPUCommandEncoder, WGPUBuffer from, std::uint64_t at, WGPUBuffer to, std::uint64_t to_at, std::uint64_t bytes) {
    gl::MemoryBarrier(gl::kAfterShaders);
    gl::BindBuffer(gl::kCopyRead, from->id);
    gl::BindBuffer(gl::kCopyWrite, to->id);
    gl::CopyBufferSubData(gl::kCopyRead, gl::kCopyWrite, static_cast<gl::Ptr>(at), static_cast<gl::Ptr>(to_at), static_cast<gl::Ptr>(bytes));
}
inline void wgpuBufferMapAsync(WGPUBuffer b, int, std::uint64_t, std::uint64_t, const WGPUBufferMapCallbackInfo &info) {
    b->fence = gl::FenceSync(0x9117, 0);
    gl::Flush();
    g_gl_maps.push_back({b, info});
}
inline const void *wgpuBufferGetConstMappedRange(WGPUBuffer b, std::uint64_t offset, std::uint64_t bytes) {
    gl::BindBuffer(gl::kCopyRead, b->id);
    return b->mapped = gl::MapBufferRange(gl::kCopyRead, static_cast<gl::Ptr>(offset), static_cast<gl::Ptr>(bytes), gl::kMapRead);
}
inline void wgpuBufferUnmap(WGPUBuffer b) {
    if (!b->mapped) return;
    gl::BindBuffer(gl::kCopyRead, b->id);
    gl::UnmapBuffer(gl::kCopyRead);
    b->mapped = nullptr;
}
inline void wgpuDevicePoll(WGPUDevice, bool wait, const void *) {
    for (std::size_t i = 0; i < g_gl_maps.size();) {
        const GlPendingMap m = g_gl_maps[i];
        const gl::Enum state = gl::ClientWaitSync(m.buffer->fence, 1, wait ? 100000000ull : 0ull);
        if (state == 0x911B) { // GL_TIMEOUT_EXPIRED
            ++i;
            continue;
        }
        gl::DeleteSync(m.buffer->fence);
        m.buffer->fence = nullptr;
        g_gl_maps.erase(g_gl_maps.begin() + static_cast<std::ptrdiff_t>(i));
        m.info.callback(state == 0x911D ? static_cast<WGPUMapAsyncStatus>(0) : WGPUMapAsyncStatus_Success, {}, m.info.userdata1, m.info.userdata2);
    }
}
inline void wgpuInstanceProcessEvents(WGPUInstance) { wgpuDevicePoll(nullptr, false, nullptr); }
inline void wgpuQueueOnSubmittedWorkDone(WGPUQueue, const WGPUQueueWorkDoneCallbackInfo &info) {
    gl::Finish();
    info.callback(WGPUQueueWorkDoneStatus_Success, {}, info.userdata1, info.userdata2);
}
