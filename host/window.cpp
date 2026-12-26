#include "window.hpp"

#include "ps2/system.hpp"

#include <SDL.h>
#if !defined(__SWITCH__)
#include <SDL_syswm.h>
#endif
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <SDL_metal.h>
#include <mach/mach.h>
#endif
#ifdef __SWITCH__
#include <switch.h>
#include "settings.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __SWITCH__
#include <pthread.h>
#endif

namespace {

enum Button : std::uint16_t {
    kSelect = 1u << 0, kL3 = 1u << 1, kR3 = 1u << 2, kStart = 1u << 3,
    kUp = 1u << 4, kRight = 1u << 5, kDown = 1u << 6, kLeft = 1u << 7,
    kL2 = 1u << 8, kR2 = 1u << 9, kL1 = 1u << 10, kR1 = 1u << 11,
    kTriangle = 1u << 12, kCircle = 1u << 13, kCross = 1u << 14, kSquare = 1u << 15,
};

struct KeyBinding {
    SDL_Scancode key;
    std::uint16_t button;
};

constexpr KeyBinding kKeys[] = {
    {SDL_SCANCODE_UP, kUp},         {SDL_SCANCODE_DOWN, kDown},     {SDL_SCANCODE_LEFT, kLeft},
    {SDL_SCANCODE_RIGHT, kRight},   {SDL_SCANCODE_Z, kCross},       {SDL_SCANCODE_X, kCircle},
    {SDL_SCANCODE_A, kSquare},      {SDL_SCANCODE_S, kTriangle},    {SDL_SCANCODE_Q, kL1},
    {SDL_SCANCODE_W, kR1},          {SDL_SCANCODE_1, kL2},          {SDL_SCANCODE_2, kR2},
    {SDL_SCANCODE_RETURN, kStart},  {SDL_SCANCODE_BACKSPACE, kSelect},
};

struct PadBinding {
    SDL_GameControllerButton button;
    std::uint16_t mask;
};

constexpr PadBinding kPadButtons[] = {
    {SDL_CONTROLLER_BUTTON_A, kCross},          {SDL_CONTROLLER_BUTTON_B, kCircle},
    {SDL_CONTROLLER_BUTTON_X, kSquare},         {SDL_CONTROLLER_BUTTON_Y, kTriangle},
    {SDL_CONTROLLER_BUTTON_LEFTSHOULDER, kL1},  {SDL_CONTROLLER_BUTTON_RIGHTSHOULDER, kR1},
    {SDL_CONTROLLER_BUTTON_LEFTSTICK, kL3},     {SDL_CONTROLLER_BUTTON_RIGHTSTICK, kR3},
    {SDL_CONTROLLER_BUTTON_BACK, kSelect},      {SDL_CONTROLLER_BUTTON_START, kStart},
    {SDL_CONTROLLER_BUTTON_DPAD_UP, kUp},       {SDL_CONTROLLER_BUTTON_DPAD_DOWN, kDown},
    {SDL_CONTROLLER_BUTTON_DPAD_LEFT, kLeft},   {SDL_CONTROLLER_BUTTON_DPAD_RIGHT, kRight},
};

SDL_Window *g_window = nullptr;
SDL_Renderer *g_renderer = nullptr;
SDL_Texture *g_texture = nullptr;
SDL_AudioDeviceID g_audio = 0;
// the keyboard drives the first controller port along with the first game controller, a second one is player 2
SDL_GameController *g_pads[2] = {};
std::uint32_t g_tex_w = 0, g_tex_h = 0;
std::uint64_t g_last = 0;
std::vector<std::uint32_t> g_pixels;
bool g_gpu_present = false;

#ifdef PS2_GL
SDL_GLContext g_context = nullptr;

void want_gl() {
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
}

bool make_gl(SDL_Window *window, bool shown) {
    g_context = SDL_GL_CreateContext(window);
    if (!g_context) {
        std::fprintf(stderr, "[window] no OpenGL 4.3: %s\n", SDL_GetError());
        return false;
    }
#ifdef __SWITCH__
    SDL_GL_SetSwapInterval(1);
#else
    SDL_GL_SetSwapInterval(0);
#endif
    ps2::g_options.gl_proc = [](const char *name) -> void * { return SDL_GL_GetProcAddress(name); };
    if (shown) ps2::g_options.gl_swap = [] { SDL_GL_SwapWindow(g_window); };
    return true;
}
#endif

#ifdef __SWITCH__
// libnx starts every thread on the process default core, so each one is pinned to its own.
void use_core(int core) {
    const Result rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, core, 1u << core);
    if (R_FAILED(rc)) std::fprintf(stderr, "[switch] cannot move thread to core %d: 0x%X\n", core, rc);
}

u32 g_old_clock = 0; // the handheld configuration to go back to, if it was changed

// In handheld mode the GPU runs at 307 MHz unless a game asks for more. This is one of the system's own configurations,
// CPU 1020, GPU 460.8, memory 1600 MHz; docked mode keeps its usual 768 MHz.
void raise_handheld_clock() {
    constexpr u32 kFast = 0x92220007;
    u32 before = 0, after = 0, docked = 0;
    Result rc = apmGetPerformanceConfiguration(ApmPerformanceMode_Normal, &before);
    if (R_SUCCEEDED(rc) && g_handheld_gpu == 460 && before != kFast) {
        rc = apmSetPerformanceConfiguration(ApmPerformanceMode_Normal, kFast);
        if (R_SUCCEEDED(rc)) g_old_clock = before;
    }
    apmGetPerformanceConfiguration(ApmPerformanceMode_Normal, &after);
    apmGetPerformanceConfiguration(ApmPerformanceMode_Boost, &docked);
    std::fprintf(stderr, "[switch] %s now; clocks: handheld %08X -> %08X, docked %08X, result 0x%X\n",
                 appletGetOperationMode() == AppletOperationMode_Console ? "docked" : "handheld", before, after, docked, rc);
}
#endif

bool create_renderer() {
    g_renderer = SDL_CreateRenderer(g_window, -1, SDL_RENDERER_ACCELERATED);
    if (!g_renderer) g_renderer = SDL_CreateRenderer(g_window, -1, SDL_RENDERER_SOFTWARE);
    if (!g_renderer) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
    return true;
}

bool attach_gpu() {
#ifdef PS2_GL
    if (g_context) {
        ps2::WindowTarget target;
        int w = 0, h = 0;
        SDL_GL_GetDrawableSize(g_window, &w, &h);
        target.kind = ps2::WindowTarget::GL;
        target.width = static_cast<std::uint32_t>(w);
        target.height = static_cast<std::uint32_t>(h);
        if (ps2::attach_window(target)) return true;
        // software drawing: hand the window over to the SDL renderer
        ps2::g_options.gl_proc = nullptr;
        ps2::g_options.gl_swap = nullptr;
        SDL_GL_DeleteContext(g_context);
        g_context = nullptr;
    }
    return false;
#else
#ifdef __SWITCH__
    (void)g_window;
    return false;
#else
    if (std::getenv("PS2_SDL_RENDERER")) return false;
    SDL_SysWMinfo info;
    SDL_VERSION(&info.version);
    if (!SDL_GetWindowWMInfo(g_window, &info)) return false;
    ps2::WindowTarget target;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    target.width = static_cast<std::uint32_t>(w);
    target.height = static_cast<std::uint32_t>(h);
#ifdef __APPLE__
    if (info.subsystem == SDL_SYSWM_COCOA) {
        SDL_MetalView view = SDL_Metal_CreateView(g_window);
        if (!view) return false;
        target.kind = ps2::WindowTarget::Metal;
        target.surface = SDL_Metal_GetLayer(view);
        SDL_Metal_GetDrawableSize(g_window, &w, &h);
        target.width = static_cast<std::uint32_t>(w);
        target.height = static_cast<std::uint32_t>(h);
        return target.surface && ps2::attach_window(target);
    }
#endif
    switch (info.subsystem) {
#if defined(SDL_VIDEO_DRIVER_X11)
    case SDL_SYSWM_X11:
        target.kind = ps2::WindowTarget::X11;
        target.display = info.info.x11.display;
        target.window = static_cast<std::uint64_t>(info.info.x11.window);
        break;
#endif
#if defined(SDL_VIDEO_DRIVER_WAYLAND)
    case SDL_SYSWM_WAYLAND:
        target.kind = ps2::WindowTarget::Wayland;
        target.display = info.info.wl.display;
        target.surface = info.info.wl.surface;
        break;
#endif
    default: return false;
    }
    return ps2::attach_window(target);
#endif
#endif
}

std::uint8_t axis(SDL_GameController *pad, SDL_GameControllerAxis a) {
    const int v = SDL_GameControllerGetAxis(pad, a);
    return static_cast<std::uint8_t>(std::clamp((v + 32768) >> 8, 0, 255));
}

void rumble(int port) {
    static double last_strong[2] = {};
    static bool last_weak[2] = {};
    static Uint32 sent[2] = {};
    SDL_GameController *pad = g_pads[port];
    if (!pad) return;
    const std::uint16_t motors = ps2::pad_rumble(port);
    const double strong = (motors >> 8) < 16 ? 0.0 : std::sqrt((motors >> 8) / 255.0);
    const bool weak = motors & 1u;
    const Uint32 now = SDL_GetTicks();
    if (std::fabs(strong - last_strong[port]) <= 0.08 && weak == last_weak[port] && (!(strong > 0.0 || weak) || now - sent[port] < 100)) return;
    last_strong[port] = strong;
    last_weak[port] = weak;
    sent[port] = now;
    SDL_GameControllerRumble(pad, static_cast<Uint16>(strong * 65535.0), weak ? 0xFFFF : 0, strong > 0.0 || weak ? 200 : 0);
}

// a new controller takes the first free port, the second one plugs in player 2
void open_pad(int device) {
    const SDL_JoystickID id = SDL_JoystickGetDeviceInstanceID(device);
    for (SDL_GameController *pad : g_pads)
        if (pad && SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad)) == id) return;
    for (int port = 0; port < 2; ++port)
        if (!g_pads[port]) {
            g_pads[port] = SDL_GameControllerOpen(device);
            return;
        }
}

void poll_port(int port) {
    static bool plugged[2] = {};
    SDL_GameController *pad = g_pads[port];
    if (port > 0 && plugged[port] != (pad != nullptr)) {
        plugged[port] = pad != nullptr;
        ps2::set_pad_connected(port, plugged[port]);
    }
    std::uint16_t pressed = 0;
    std::uint8_t l2 = 0xFF, r2 = 0xFF;
    std::uint8_t lx = 0x80, ly = 0x80, rx = 0x80, ry = 0x80;
    if (port == 0) {
        const Uint8 *keys = SDL_GetKeyboardState(nullptr);
        for (const KeyBinding &b : kKeys)
            if (keys[b.key]) pressed |= b.button;
        if (keys[SDL_SCANCODE_LEFT]) lx = 0x00;
        if (keys[SDL_SCANCODE_RIGHT]) lx = 0xFF;
        if (keys[SDL_SCANCODE_UP]) ly = 0x00;
        if (keys[SDL_SCANCODE_DOWN]) ly = 0xFF;
    }
    if (pad) {
        for (const PadBinding &b : kPadButtons)
            if (SDL_GameControllerGetButton(pad, b.button)) pressed |= b.mask;
        const auto trigger = [&](SDL_GameControllerAxis a, std::uint16_t bit, std::uint8_t &pressure) {
            const int v = SDL_GameControllerGetAxis(pad, a);
            if (v <= 2000 || (pressed & bit)) return;
            pressed |= bit;
            pressure = static_cast<std::uint8_t>(std::max(1, v * 255 / 32767));
        };
        trigger(SDL_CONTROLLER_AXIS_TRIGGERLEFT, kL2, l2);
        trigger(SDL_CONTROLLER_AXIS_TRIGGERRIGHT, kR2, r2);
        if (lx == 0x80) lx = axis(pad, SDL_CONTROLLER_AXIS_LEFTX);
        if (ly == 0x80) ly = axis(pad, SDL_CONTROLLER_AXIS_LEFTY);
        rx = axis(pad, SDL_CONTROLLER_AXIS_RIGHTX);
        ry = axis(pad, SDL_CONTROLLER_AXIS_RIGHTY);
    }
    rumble(port);
    static std::uint64_t last[2] = {~0ull, ~0ull};
    const std::uint64_t state = pressed | (static_cast<std::uint64_t>(rx) << 16) | (static_cast<std::uint64_t>(ry) << 24) | (static_cast<std::uint64_t>(lx) << 32) |
                                (static_cast<std::uint64_t>(ly) << 40) | (static_cast<std::uint64_t>(l2) << 48) | (static_cast<std::uint64_t>(r2) << 56);
    if (state == last[port]) return;
    last[port] = state;
    ps2::set_pad_pressure(8, l2, port);
    ps2::set_pad_pressure(9, r2, port);
    ps2::set_pad_buttons(pressed, port);
    ps2::set_pad_axis(0, rx, port);
    ps2::set_pad_axis(1, ry, port);
    ps2::set_pad_axis(2, lx, port);
    ps2::set_pad_axis(3, ly, port);
}

void poll() {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (e.type == SDL_QUIT) ps2::halt("window closed");
        if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_F11 && !e.key.repeat) {
            const bool full = SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN;
            SDL_SetWindowFullscreen(g_window, full ? 0 : SDL_WINDOW_FULLSCREEN_DESKTOP);
            SDL_ShowCursor(full ? SDL_ENABLE : SDL_DISABLE);
        }
        if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED && g_gpu_present) {
            int w = 0, h = 0;
#ifdef __APPLE__
            SDL_Metal_GetDrawableSize(g_window, &w, &h);
#else
            SDL_GetWindowSizeInPixels(g_window, &w, &h);
#endif
            ps2::resize_window(static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h));
        }
        if (e.type == SDL_CONTROLLERDEVICEADDED) open_pad(e.cdevice.which);
        if (e.type == SDL_CONTROLLERDEVICEREMOVED)
            for (SDL_GameController *&pad : g_pads)
                if (pad && e.cdevice.which == SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad))) {
                    SDL_GameControllerClose(pad);
                    pad = nullptr;
                }
    }
    poll_port(0);
    poll_port(1);
}

void show_pixels(const std::uint32_t *rgba, std::uint32_t w, std::uint32_t h) {
    static bool first = true;
    if (first) {
        std::fprintf(stderr, "[window] first frame %ux%u\n", w, h);
        first = false;
    }
    if (w != g_tex_w || h != g_tex_h) {
        if (g_texture) SDL_DestroyTexture(g_texture);
        g_texture = SDL_CreateTexture(g_renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, static_cast<int>(w), static_cast<int>(h));
        SDL_RenderSetLogicalSize(g_renderer, static_cast<int>(w), static_cast<int>(w) * (ps2::g_options.widescreen ? 9 : 3) / (ps2::g_options.widescreen ? 16 : 4));
        g_tex_w = w;
        g_tex_h = h;
        std::fprintf(stderr, "[window] texture resize %ux%u\n", w, h);
    }
    SDL_UpdateTexture(g_texture, nullptr, rgba, static_cast<int>(w * 4));
    SDL_RenderClear(g_renderer);
    SDL_RenderCopy(g_renderer, g_texture, nullptr, nullptr);
    SDL_RenderPresent(g_renderer);
}

void present() {
    if (g_gpu_present) {
        ps2::present_frame();
        return;
    }
    std::uint32_t w = 0, h = 0;
    if (ps2::display_frame(g_pixels, w, h)) {
        show_pixels(g_pixels.data(), w, h);
    } else {
        static std::uint32_t n = 0;
        if ((++n % 300) == 1) std::fprintf(stderr, "[window] no display frame yet (%u)\n", n);
    }
}

constexpr Uint32 kAudioBytesPerMs = 48 * 4;

std::atomic<double> g_paced_ms{0.0};

struct PaceTimer {
    std::uint64_t start = SDL_GetPerformanceCounter();
    ~PaceTimer() {
        const double ms = static_cast<double>(SDL_GetPerformanceCounter() - start) * 1000.0 / static_cast<double>(SDL_GetPerformanceFrequency());
        g_paced_ms.store(g_paced_ms.load() + ms);
    }
};

void pace() {
    const PaceTimer timer;
    if (g_audio) {
        // The audio device clock paces emulation: wait while more than ~80 ms of sound is queued.
        while (SDL_GetQueuedAudioSize(g_audio) > 80 * kAudioBytesPerMs) SDL_Delay(1);
        return;
    }
    const std::uint64_t frequency = SDL_GetPerformanceFrequency();
    const std::uint64_t period = frequency / (ps2::g_options.pal ? 50 : 60);
    const std::uint64_t now = SDL_GetPerformanceCounter();
    if (g_last && now - g_last < period) {
        SDL_Delay(static_cast<Uint32>((period - (now - g_last)) * 1000 / frequency));
        g_last += period;
    } else {
        g_last = now;
    }
}

double process_cpu_seconds() {
#if defined(__APPLE__) || defined(__linux__)
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) + static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
#else
    return 0.0;
#endif
}

double resident_mb() {
#ifdef __APPLE__
    mach_task_basic_info_data_t task{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&task), &count) != KERN_SUCCESS) return 0.0;
    return static_cast<double>(task.resident_size) / (1024.0 * 1024.0);
#elif defined(__linux__)
    long pages = 0, resident = 0;
    if (std::FILE *f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
        std::fclose(f);
    }
    return static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);
#else
    return 0.0;
#endif
}

std::atomic<std::uint32_t> g_shown{0};

void show_speed() {
    g_shown.fetch_add(1, std::memory_order_relaxed);
    static std::uint64_t start = 0, frames = 0;
    static double cpu_start = 0.0, gpu_start = 0.0, emu_start = 0.0, vu_start = 0.0, gs_start = 0.0;
    static std::uint64_t interpreted_start = 0;
    const auto emu_idle = [] { return ps2::thread_waited_ms(0) + g_paced_ms.load(); };
    const std::uint64_t now = SDL_GetPerformanceCounter();
    if (!start) {
        start = now;
        cpu_start = process_cpu_seconds();
        gpu_start = ps2::gpu_busy_ms();
        emu_start = emu_idle();
        vu_start = ps2::vu_thread_idle_ms();
        gs_start = ps2::thread_waited_ms(2);
        interpreted_start = ps2::vu1_interpreted_calls();
    }
    ++frames;
    const double seconds = static_cast<double>(now - start) / static_cast<double>(SDL_GetPerformanceFrequency());
    if (seconds < 1.0) return;
    const double cpu = process_cpu_seconds(), gpu = ps2::gpu_busy_ms(), emu = emu_idle(), vu = ps2::vu_thread_idle_ms(), gs = ps2::thread_waited_ms(2);
    const std::uint64_t interpreted = ps2::vu1_interpreted_calls();
    char title[256];
    const double queued = g_audio ? SDL_GetQueuedAudioSize(g_audio) / static_cast<double>(kAudioBytesPerMs) : 0.0;
    std::snprintf(title, sizeof title, "ps2-web-recomp  %.1f fps  CPU %.0f%%  GPU %.0f%%  idle emu %.0f%% vu %.0f%% gs %.0f%%  RAM %.0f MB  audio %.0f ms",
                  static_cast<double>(frames) / seconds, (cpu - cpu_start) / seconds * 100.0, (gpu - gpu_start) / (seconds * 10.0),
                  (emu - emu_start) / (seconds * 10.0), (vu - vu_start) / (seconds * 10.0), (gs - gs_start) / (seconds * 10.0), resident_mb(), queued);
    if (interpreted > interpreted_start) {
        const std::size_t used = std::strlen(title);
        std::snprintf(title + used, sizeof title - used, "  vu1 interpreted %.0f/s", static_cast<double>(interpreted - interpreted_start) / seconds);
    }
    SDL_SetWindowTitle(g_window, title);
    start = now;
    frames = 0;
    emu_start = emu;
    vu_start = vu;
    gs_start = gs;
    interpreted_start = interpreted;
    cpu_start = cpu;
    gpu_start = gpu;
}

void on_vblank() {
    show_speed();
    poll();
    present();
    pace();
}

void queue_audio(const std::int16_t *samples, std::size_t frames) {
    if (SDL_GetQueuedAudioSize(g_audio) > 500 * kAudioBytesPerMs) return;
    SDL_QueueAudio(g_audio, samples, static_cast<Uint32>(frames * 4));
}

}

#ifdef PS2_GL
void open_headless_gl() {
    if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) return;
    want_gl();
    if (SDL_Window *hidden = SDL_CreateWindow("headless", 0, 0, 64, 64, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN)) make_gl(hidden, false);
}
#endif

bool open_window(bool fullscreen) {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER) != 0) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
#ifdef __APPLE__
    const Uint32 metal = std::getenv("PS2_SDL_RENDERER") ? 0u : SDL_WINDOW_METAL;
#else
    Uint32 metal = 0u;
#endif
#ifdef PS2_GL
    const char *backend = std::getenv("PS2_GS");
    const bool use_gl = !backend || std::strcmp(backend, "cpu") != 0;
    if (use_gl) {
        want_gl();
        metal = SDL_WINDOW_OPENGL;
    }
#endif
#ifdef __SWITCH__
    (void)fullscreen;
    const Uint32 flags = SDL_WINDOW_FULLSCREEN_DESKTOP | metal;
    g_window = SDL_CreateWindow("The Getaway: Black Monday", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280, 720, flags);
#else
    const Uint32 flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | metal | (fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0u);
    g_window = SDL_CreateWindow("ps2-web-recomp", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, ps2::g_options.widescreen ? 1280 : 960, 720, flags);
#endif
    if (!g_window) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
#ifdef PS2_GL
    if (use_gl) make_gl(g_window, true);
#endif
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
    SDL_AudioSpec want{}, have{};
    want.freq = 48000;
    want.format = AUDIO_S16SYS;
    want.channels = 2;
    want.samples = 1024;
    g_audio = SDL_OpenAudioDevice(nullptr, 0, &want, &have, 0);
    if (g_audio) {
        SDL_PauseAudioDevice(g_audio, 0);
        ps2::set_audio_sink(queue_audio);
    }
    for (int i = 0; i < SDL_NumJoysticks(); ++i)
        if (SDL_IsGameController(i)) open_pad(i);
    if (fullscreen) SDL_ShowCursor(SDL_DISABLE);
    return true;
}

#ifdef PS2_GL
// Runs apart from drawing and emulation, so it still reports when either of them is stuck.
void report_speed() {
#ifdef __SWITCH__
    use_core(2);
#endif
    std::uint32_t shown = 0;
    double last[6] = {};
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        const std::uint32_t frames = g_shown.load(std::memory_order_relaxed);
        // The emulation also waits in pace() when it is ahead: that counts as idle.
        const double now[6] = {ps2::thread_waited_ms(0) + g_paced_ms.load(), ps2::vu_thread_idle_ms(), ps2::thread_waited_ms(2), ps2::thread_part_ms(0), ps2::thread_waited_ms(1) - ps2::vu_thread_idle_ms(), ps2::thread_part_ms(1)};
        double d[6];
        for (int i = 0; i < 6; ++i) d[i] = (now[i] - last[i]) / 50.0, last[i] = now[i];
        std::fprintf(stderr, "[speed] %.1f fps, vblank %llu, idle: emulation %.0f%%, vu1 %.0f%%, drawing %.0f%%; vu1 programs %.0f%% (waiting for room %.0f%%), gs packets %.0f%%; ee pc=%08X\n", (frames - shown) / 5.0,
                     static_cast<unsigned long long>(ps2::frame_count()), d[0], d[1], d[2], d[3], d[4], d[5], ps2::ee_pc());
        shown = frames;
    }
}
#endif

int run_window(const std::function<int()> &emulate) {
#ifdef __SWITCH__
    // Building the shaders is work for the CPU alone.
    appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad);
#endif
    ps2::init_graphics();
    g_gpu_present = attach_gpu();
    std::fprintf(stderr, "[window] %s\n", g_gpu_present ? "presenting through the GPU" : "presenting through SDL");
    std::fprintf(stderr, "[window] threaded path starting\n");
    if (!g_gpu_present && !create_renderer()) return 1;
#ifdef __SWITCH__
    // On Switch, always run emulation on a dedicated pthread with a large stack.
    // The main thread stack is small (hbmenu applet) and PS2 recompiled code can recurse deeply.
    const bool split_host = std::getenv("PS2_TIME") == nullptr && ps2::g_options.frames_dir.empty();
    const bool threaded = split_host;
    const bool use_vu_thread = threaded && std::getenv("PS2_NO_VU_THREAD") == nullptr && std::getenv("PS2_ONE_THREAD") == nullptr;
#else
    const bool threaded = !std::getenv("PS2_ONE_THREAD") && !std::getenv("PS2_TIME") && ps2::g_options.frames_dir.empty();
    const bool use_vu_thread = threaded && std::getenv("PS2_NO_VU_THREAD") == nullptr;
#endif
    if (!threaded) {
        ps2::g_options.on_vblank = on_vblank;
        return emulate();
    }
    ps2::g_options.on_vblank = [] {
        static std::atomic<std::uint64_t> n{0};
        const std::uint64_t f = ++n;
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[switch] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
#ifdef __SWITCH__
    use_core(1);
    // Only software drawing gains from this: the mode raises the CPU clock and drops the GPU to its lowest.
    if (g_gpu_present) {
        std::fprintf(stderr, "[switch] drawing on the GPU, normal clocks\n");
        appletSetCpuBoostMode(ApmCpuBoostMode_Normal);
        raise_handheld_clock();
    }
    else if (const Result rc = appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad); R_FAILED(rc)) std::fprintf(stderr, "[switch] cpu boost: 0x%X\n", rc);
#endif
#ifdef PS2_GL
    if (g_gpu_present) {
#ifdef __SWITCH__
        // Not std::thread: libnx has no pthread_detach, so std::thread::detach() throws there.
        pthread_t thread;
        pthread_attr_t report_attr;
        pthread_attr_init(&report_attr);
        pthread_attr_setstacksize(&report_attr, 256u << 10);
        if (const int rc = pthread_create(&thread, &report_attr, [](void *) -> void * { report_speed(); return nullptr; }, nullptr)) std::fprintf(stderr, "[switch] no speed report: %d\n", rc);
        pthread_attr_destroy(&report_attr);
#else
        std::thread(report_speed).detach();
#endif
    }
#endif
    ps2::start_render_thread();
    if (use_vu_thread) {
        ps2::start_vu_thread();
#ifdef __SWITCH__
        pthread_t vu_thread;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 4u << 20);
        pthread_create(&vu_thread, &attr, [](void *) -> void * { use_core(2); ps2::run_vu_thread(); return nullptr; }, nullptr);
        pthread_attr_destroy(&attr);
        pthread_detach(vu_thread);
#else
        std::thread(ps2::run_vu_thread).detach();
#endif
    }
    std::atomic<bool> done{false};
    std::atomic<std::uint64_t> frame_ticks{0};
    int result = 0;
#ifdef __SWITCH__
    struct EmuCtx { const std::function<int()> *fn; std::atomic<bool> *done; std::atomic<std::uint64_t> *frame_ticks; int *result; } ctx{&emulate, &done, &frame_ticks, &result};
    // Hook vblank counter for watchdog.
    ps2::g_options.on_vblank = [&frame_ticks] {
        static std::uint64_t n = 0;
        const std::uint64_t f = ++n;
        frame_ticks.store(f, std::memory_order_relaxed);
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[switch] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
    pthread_t emu_thread;
    pthread_attr_t emu_attr;
    pthread_attr_init(&emu_attr);
    pthread_attr_setstacksize(&emu_attr, 16u << 20);
    pthread_create(&emu_thread, &emu_attr, [](void *p) -> void * {
        use_core(0);
        auto *c = static_cast<EmuCtx *>(p);
        *c->result = (*c->fn)();
        c->done->store(true);
        ps2::wake_render_thread();
        return nullptr;
    }, &ctx);
    pthread_attr_destroy(&emu_attr);
#else
    ps2::g_options.on_vblank = [&frame_ticks] {
        static std::uint64_t n = 0;
        const std::uint64_t f = ++n;
        frame_ticks.store(f, std::memory_order_relaxed);
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[emu] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
    std::thread emulation([&] {
        result = emulate();
        done.store(true);
        ps2::wake_render_thread();
    });
#endif
    const std::function<void(const std::uint32_t *, std::uint32_t, std::uint32_t)> copy = show_pixels, none;
    std::uint64_t loops = 0;
    std::uint64_t last_frames = 0;
    std::uint32_t stuck = 0;
    while (!done.load()) {
        poll();
        const auto r = ps2::render_pending(g_gpu_present, g_gpu_present ? none : copy, show_speed, 8.0);
        if (r == ps2::Rendered::idle) ps2::wait_render_work(4);
        if ((++loops % 600) == 0) {
            const std::uint64_t vf = frame_ticks.load(std::memory_order_relaxed);
            const std::uint32_t pc = ps2::ee_pc();
            std::fprintf(stderr, "[window] loop %llu presented=%d idle=%d busy=%d vblank=%llu pc=%08X\n",
                static_cast<unsigned long long>(loops),
                (r == ps2::Rendered::presented) ? 1 : 0,
                (r == ps2::Rendered::idle) ? 1 : 0,
                (r == ps2::Rendered::busy) ? 1 : 0,
                static_cast<unsigned long long>(vf),
                pc);
            if (vf == last_frames) {
                if (++stuck == 3) {
                    std::fprintf(stderr, "[watchdog] no vblank progress, dumping EE/IOP state\n");
                    ps2::dump_runtime_state();
                    stuck = 0;
                }
            } else {
                stuck = 0;
                last_frames = vf;
            }
        }
    }
#ifdef __SWITCH__
    pthread_join(emu_thread, nullptr);
    appletSetCpuBoostMode(ApmCpuBoostMode_Normal);
    if (g_old_clock) apmSetPerformanceConfiguration(ApmPerformanceMode_Normal, g_old_clock);
#else
    emulation.join();
#endif
    SDL_Quit();
    std::fflush(nullptr);
#ifdef __SWITCH__
    return result;
#else
    std::_Exit(result);
#endif
}
