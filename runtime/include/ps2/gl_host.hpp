#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace ps2 {

// The host owns the OpenGL 4.3 context. It must be current on the thread that draws before init_graphics().
struct GlHost {
    void *(*proc)(const char *name) = nullptr;
    void (*swap)() = nullptr; // null when nothing is shown, as in headless runs
    void (*boost)(bool on) = nullptr; // raises the CPU clock while shaders are built
    std::string shader_list;  // file that remembers which shaders the game needs; empty keeps nothing
};
extern GlHost g_gl_host;

// Progress of the drawing thread, readable from any thread. The host logs it, so a stall can be located afterwards.
struct GlStats {
    std::atomic<const char *> stage{"idle"};
    std::atomic<std::uint32_t> frames{0}, submits{0}, dispatches{0}, submit_us{0}, wait_us{0};
};
extern GlStats g_gl_stats;

}
