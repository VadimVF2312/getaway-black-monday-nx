#include "settings.hpp"

#include "ps2/system.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

const char kDefaults[] =
    "; The Getaway: Black Monday - settings. Restart the game after a change.\n"
    "\n"
    "; Drawing resolution: 1, 1.5 or 2 times the original 640x448. Higher is sharper and slower.\n"
    "scale=1\n"
    "\n"
    "; 1 = 16:9 picture (1280x720), 0 = original 4:3\n"
    "widescreen=1\n"
    "\n"
    "; gpu:   the fastest; small differences from the PlayStation 2 picture are possible\n"
    "; exact: every pixel as the PlayStation 2 draws it, much slower\n"
    "; cpu:   very slow software renderer, always scale 1\n"
    "renderer=gpu\n"
    "\n"
    "; GPU clock of the Switch in handheld mode, MHz: 460 is faster, 307 (the usual one) saves battery\n"
    "handheld_gpu=460\n";

void set_env(const char *name, const char *value) {
    if (std::getenv(name)) return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

std::string trimmed(const std::string &s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

}

int g_handheld_gpu = 460;

void load_settings(const std::string &path) {
    std::string scale = "1", renderer = "gpu";
    bool wide = true;
    int debug = 0;
    if (std::FILE *f = std::fopen(path.c_str(), "rb")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            std::string text = line;
            text = text.substr(0, text.find_first_of(";#"));
            const std::size_t eq = text.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = trimmed(text.substr(0, eq));
            std::string value = trimmed(text.substr(eq + 1));
            for (char &ch : value) ch = ch == ',' ? '.' : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (key == "scale") {
                if (!value.empty() && value[0] == 'x') value.erase(0, 1);
                if (value == "1" || value == "1.5" || value == "2") scale = value;
                else std::fprintf(stderr, "[settings] scale=%s is not 1, 1.5 or 2, using 1\n", value.c_str());
            } else if (key == "widescreen") {
                wide = value != "0";
            } else if (key == "debug") {
                debug = std::atoi(value.c_str());
            } else if (key == "handheld_gpu") {
                g_handheld_gpu = std::atoi(value.c_str()) >= 460 ? 460 : 307;
            } else if (key == "renderer") {
                renderer = value == "cpu" || value == "exact" ? value : "gpu";
            }
        }
        std::fclose(f);
    } else if (std::FILE *out = std::fopen(path.c_str(), "wb")) {
        std::fputs(kDefaults, out);
        std::fclose(out);
    }
    set_env("PS2_SCALE", scale.c_str());
    set_env("PS2_GS", renderer == "cpu" ? "cpu" : "gpu");
    ps2::g_options.hardware = renderer != "exact";
    // For tracking down wrong pictures: 1 keeps the general shaders, 2 reads textures directly, 4 leaves
    // everything that reads the frame to compute shaders; add them up for several. All are slower.
    if (debug & 1) set_env("PS2_FAST_SHADERS", "0");
    if (debug & 2) set_env("PS2_DECODE", "0");
    if (debug & 4) set_env("PS2_NO_FEEDBACK", "1");
    ps2::g_options.widescreen = wide;
    ps2::g_options.game_wide = wide; // the whole frame fills the 16:9 screen
    ps2::g_options.shader_list = path.substr(0, path.find_last_of("/\\") + 1) + "shaders4.txt"; // earlier lists were for the compute renderer
    std::fprintf(stderr, "[settings] %s: scale=%s widescreen=%d renderer=%s debug=%d\n", path.c_str(), scale.c_str(), wide ? 1 : 0, renderer.c_str(), debug);
}
