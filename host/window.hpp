#pragma once

#include <functional>

bool open_window(bool fullscreen);
int run_window(const std::function<int()> &emulate);

#ifdef PS2_GPU_GL
// A context without a visible window, for runs that only dump frames.
void open_headless_gl();
#endif
