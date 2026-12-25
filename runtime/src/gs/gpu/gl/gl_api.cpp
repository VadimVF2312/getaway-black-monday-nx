#include "gl_api.hpp"

#include "ps2/gl_host.hpp"

#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <cstring>

namespace ps2 {
GlHost g_gl_host;
GlStats g_gl_stats;
}

namespace gl {

#define X(result, name, args) result(*name) args = nullptr;
PS2_GL_FUNCTIONS(X)
#undef X

bool load() {
    if (!ps2::g_gl_host.proc) return false;
#define X(result, name, args) \
    name = reinterpret_cast<result(*) args>(ps2::g_gl_host.proc("gl" #name)); \
    if (!name) { \
        std::fprintf(stderr, "[gpu] OpenGL lacks gl%s\n", #name); \
        return false; \
    }
    PS2_GL_FUNCTIONS(X)
#undef X
    Int major = 0, minor = 0, blocks = 0;
    GetIntegerv(0x821B, &major);
    GetIntegerv(0x821C, &minor);
    GetIntegerv(0x90DB, &blocks); // GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS
    std::fprintf(stderr, "[gpu] %s, OpenGL %s, %d compute storage blocks\n", GetString(0x1F01), GetString(0x1F02), blocks);
    return (major > 4 || (major == 4 && minor >= 3)) && blocks >= 7;
}

namespace {

// Built programs are kept beside shaders.txt where the driver allows it. A file is only used with the same source and driver.
std::string cache_file(const char *head, const char *first, const char *fragment) {
    static const std::string folder = [] {
        const std::string &list = ps2::g_gl_host.shader_list;
        Int formats = 0;
        GetIntegerv(0x87FE, &formats);
        if (list.empty()) return std::string();
        std::fprintf(stderr, "[gpu] program binaries: %d formats\n", formats);
        if (formats < 1) return std::string();
        const std::string path = list.substr(0, list.find_last_of("/\\") + 1) + "shader_cache";
        std::error_code error;
        std::filesystem::create_directory(path, error);
        return path + "/";
    }();
    if (folder.empty()) return {};
    std::uint64_t h = 1469598103934665603ull;
    const auto add = [&](const char *t) {
        for (; t && *t; ++t) h = (h ^ static_cast<unsigned char>(*t)) * 1099511628211ull;
    };
    add(reinterpret_cast<const char *>(GetString(0x1F01)));
    add(reinterpret_cast<const char *>(GetString(0x1F02)));
    add(head);
    add(first);
    add(fragment);
    char name[24];
    std::snprintf(name, sizeof name, "%016llx.bin", static_cast<unsigned long long>(h));
    return folder + name;
}

bool load_program(Uint p, const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    Enum format = 0;
    std::vector<unsigned char> bytes;
    if (std::fread(&format, 4, 1, f) == 1) {
        unsigned char part[16384];
        for (std::size_t n; (n = std::fread(part, 1, sizeof part, f)) > 0;) bytes.insert(bytes.end(), part, part + n);
    }
    std::fclose(f);
    if (bytes.empty()) return false;
    ProgramBinary(p, format, bytes.data(), static_cast<Int>(bytes.size()));
    while (GetError()) {}
    Int ok = 0;
    GetProgramiv(p, 0x8B82, &ok);
    return ok != 0;
}

void save_program(Uint p, const std::string &path) {
    Int size = 0;
    GetProgramiv(p, 0x8741, &size);
    if (size > 0) {
        std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
        Enum format = 0;
        GetProgramBinary(p, size, &size, &format, bytes.data());
        if (!GetError() && size > 0)
            if (std::FILE *f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(&format, 4, 1, f);
                std::fwrite(bytes.data(), 1, static_cast<std::size_t>(size), f);
                std::fclose(f);
            }
    }
    while (GetError()) {}
}

}

Uint program(const char *label, const char *head, const char *first, const char *fragment) {
    const Enum kinds[2] = {fragment ? 0x8B31u : 0x91B9u, 0x8B30u};
    const char *const bodies[2] = {first, fragment};
    const std::string cached = cache_file(head, first, fragment);
    if (!cached.empty()) {
        const Uint ready = CreateProgram();
        if (load_program(ready, cached)) return ready;
        DeleteProgram(ready);
    }
    const Uint p = CreateProgram();
    char log[2048] = "";
    Int ok = 0;
    for (int i = 0; i < (fragment ? 2 : 1); ++i) {
        const Uint s = CreateShader(kinds[i]);
        const char *const text[2] = {head, bodies[i]};
        ShaderSource(s, 2, text, nullptr);
        CompileShader(s);
        GetShaderiv(s, 0x8B81, &ok);
        if (!ok) {
            GetShaderInfoLog(s, sizeof log, nullptr, log);
            std::fprintf(stderr, "[gpu] shader %s: %s\n", label, log);
            return 0;
        }
        AttachShader(p, s);
        DeleteShader(s);
    }
    if (!cached.empty()) ProgramParameteri(p, 0x8257, 1);
    LinkProgram(p);
    GetProgramiv(p, 0x8B82, &ok);
    if (!ok) {
        GetProgramInfoLog(p, sizeof log, nullptr, log);
        std::fprintf(stderr, "[gpu] link %s: %s\n", label, log);
        return 0;
    }
    if (!cached.empty()) save_program(p, cached);
    return p;
}

}
