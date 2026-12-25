#pragma once

#include <string>

// Reads settings.ini, writing one with the defaults if there is none.
// PS2_SCALE and PS2_GS set in the environment win over the file.
void load_settings(const std::string &path);

// The GPU clock to ask for in handheld mode, MHz (Switch only).
extern int g_handheld_gpu;
