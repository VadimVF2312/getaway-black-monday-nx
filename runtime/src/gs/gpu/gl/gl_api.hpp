#pragma once

// The handful of OpenGL 4.3 entry points the renderer needs, loaded through the host.

#include <cstddef>
#include <cstdint>

namespace gl {

using Enum = unsigned int;
using Uint = unsigned int;
using Int = int;
using Ptr = std::ptrdiff_t;

#define PS2_GL_FUNCTIONS(X) \
    X(const unsigned char *, GetString, (Enum)) \
    X(void, GetIntegerv, (Enum, Int *)) \
    X(Enum, GetError, (void)) \
    X(void, GenBuffers, (Int, Uint *)) \
    X(void, DeleteBuffers, (Int, const Uint *)) \
    X(void, BindBuffer, (Enum, Uint)) \
    X(void, BindBufferBase, (Enum, Uint, Uint)) \
    X(void, BindBufferRange, (Enum, Uint, Uint, Ptr, Ptr)) \
    X(void, BufferData, (Enum, Ptr, const void *, Enum)) \
    X(void, BufferSubData, (Enum, Ptr, Ptr, const void *)) \
    X(void, CopyBufferSubData, (Enum, Enum, Ptr, Ptr, Ptr)) \
    X(void *, MapBufferRange, (Enum, Ptr, Ptr, unsigned int)) \
    X(unsigned char, UnmapBuffer, (Enum)) \
    X(void, ClearBufferData, (Enum, Enum, Enum, Enum, const void *)) \
    X(Uint, CreateShader, (Enum)) \
    X(void, ShaderSource, (Uint, Int, const char *const *, const Int *)) \
    X(void, CompileShader, (Uint)) \
    X(void, GetShaderiv, (Uint, Enum, Int *)) \
    X(void, GetShaderInfoLog, (Uint, Int, Int *, char *)) \
    X(void, DeleteShader, (Uint)) \
    X(Uint, CreateProgram, (void)) \
    X(void, DeleteProgram, (Uint)) \
    X(void, AttachShader, (Uint, Uint)) \
    X(void, LinkProgram, (Uint)) \
    X(void, GetProgramiv, (Uint, Enum, Int *)) \
    X(void, GetProgramInfoLog, (Uint, Int, Int *, char *)) \
    X(void, UseProgram, (Uint)) \
    X(void, ProgramParameteri, (Uint, Enum, Int)) \
    X(void, GetProgramBinary, (Uint, Int, Int *, Enum *, void *)) \
    X(void, ProgramBinary, (Uint, Enum, const void *, Int)) \
    X(void, DispatchCompute, (Uint, Uint, Uint)) \
    X(void, MemoryBarrier, (unsigned int)) \
    X(void *, FenceSync, (Enum, unsigned int)) \
    X(Enum, ClientWaitSync, (void *, unsigned int, std::uint64_t)) \
    X(void, DeleteSync, (void *)) \
    X(void, Flush, (void)) \
    X(void, Finish, (void)) \
    X(void, Viewport, (Int, Int, Int, Int)) \
    X(void, ClearColor, (float, float, float, float)) \
    X(void, Clear, (unsigned int)) \
    X(void, GenVertexArrays, (Int, Uint *)) \
    X(void, BindVertexArray, (Uint)) \
    X(void, DrawArrays, (Enum, Int, Int))

#define X(result, name, args) extern result(*name) args;
PS2_GL_FUNCTIONS(X)
#undef X

inline constexpr Enum kUniform = 0x8A11, kStorage = 0x90D2, kCopyRead = 0x8F36, kCopyWrite = 0x8F37;
inline constexpr Enum kStreamDraw = 0x88E0, kStreamRead = 0x88E1, kDynamicCopy = 0x88EA;
inline constexpr unsigned kMapRead = 1, kMapWrite = 2, kMapInvalidate = 8, kStorageBarrier = 0x2000, kAfterShaders = 0x2000 | 0x200; // the latter adds GL_BUFFER_UPDATE

bool load();
// Returns 0 and logs the compiler's message on failure. Pass one compute source, or a vertex and a fragment one.
Uint program(const char *label, const char *head, const char *first, const char *fragment = nullptr);

}
