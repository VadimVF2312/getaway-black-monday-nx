#include "gpu.hpp"
#include "../pixels.hpp"
#include "ps2/system.hpp"
#include "ps2/video.hpp"

#ifdef PS2_GPU_GL
#include "gl/webgpu_gl.hpp"
#include "ps2/gl_host.hpp"
#else
#include <webgpu/webgpu.h>
#ifndef __EMSCRIPTEN__
#include <webgpu/wgpu.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

extern const char kGsShader[];
extern const char kBlitShader[];

namespace ps2::gs {
void swizzle_tables(std::vector<std::uint32_t> &out);
}

namespace ps2::gs::gpu {

namespace {

enum Pipeline { kUpload, kCopyRead, kCopyWrite, kLoadClut, kDisplay, kRaster, kResolve, kSnapshot, kDecode, kPipelines };
const char *const kEntryPoints[kPipelines] = {"upload", "copy_read", "copy_write", "load_clut", "display", "raster", "resolve", "snapshot", "decode"};

constexpr std::uint32_t kParamStride = 256;
constexpr std::uint32_t kClutSlots = 2048;
constexpr std::uint32_t kClutEntries = 512;
constexpr std::uint32_t kPrimWords = 28;
constexpr std::uint32_t kSetupWords = 28; // 25 used; a multiple of four, so a setup starts on a vec4
constexpr std::uint32_t kDecodedWords = 8u << 20;
constexpr std::uint32_t kDecodePrims = 64;

Mode g_mode = Mode::off;
std::uint64_t g_dispatches[kPipelines] = {}, g_submits = 0;

WGPUInstance g_instance = nullptr;
std::uint32_t g_surface_width = 0, g_surface_height = 0;
#ifdef PS2_GPU_GL
gl::Uint g_programs[kPipelines] = {}, g_blit_program = 0;
bool g_attached = false;
#else
WGPUAdapter g_adapter = nullptr;
WGPUSurface g_surface = nullptr;
WGPUTextureFormat g_surface_format = WGPUTextureFormat_Undefined;
WGPUPresentMode g_present_mode = WGPUPresentMode_Fifo;
WGPURenderPipeline g_blit = nullptr;
WGPUBindGroup g_blit_group = nullptr;
#endif
WGPUBuffer g_blit_params = nullptr;
std::uint32_t g_field = 0, g_last_width = 0, g_last_height = 0;
bool g_have_previous = false;
std::uint32_t g_scale = 1, g_copy_words = 1u << 20, g_field_words = 1u << 19;
bool g_halves = false; // 1.5x: laid out as scale 2, drawn with 3x3 samples per 2x2 pixels

std::uint32_t field_base(std::uint32_t field) { return g_copy_words + (field & 1u) * g_field_words; }

bool g_timestamps = false;
#ifndef PS2_GPU_GL
WGPUQuerySet g_queries = nullptr;
#endif
WGPUBuffer g_query_resolve = nullptr, g_query_read = nullptr;
bool g_query_pending = false, g_query_ready = false;
std::uint64_t g_measured_ns = 0, g_measured = 0, g_total_passes = 0;
WGPUDevice g_device = nullptr;
WGPUQueue g_queue = nullptr;
WGPUBuffer g_vram = nullptr, g_tables = nullptr, g_params = nullptr, g_data = nullptr, g_clut = nullptr, g_scratch = nullptr, g_readback = nullptr, g_decoded = nullptr;
std::uint32_t g_decoded_used = 0;
bool g_rendered[512] = {};
bool g_decode = true;
std::uint64_t g_params_size = 0, g_data_size = 0;
#ifndef PS2_GPU_GL
WGPUBindGroupLayout g_layout = nullptr;
WGPUPipelineLayout g_pipeline_layout = nullptr;
WGPUBindGroup g_group = nullptr;
WGPUComputePipeline g_pipelines[kPipelines] = {};
#endif

struct Command {
    Pipeline pipeline;
    std::uint32_t x, y;
    std::uint32_t param;
    int setups = -1, variant = -1; // OpenGL: the batch's setups in 256-byte steps, its raster program
};

struct CommandInfo {
    std::size_t index;
    std::uint32_t values[8];
};
std::vector<CommandInfo> g_command_info;
std::FILE *g_profile_out = nullptr;
std::uint64_t g_profile_from = 0, g_profile_to = 0;
#ifndef PS2_GPU_GL
WGPUQuerySet g_profile_queries = nullptr;
#endif
WGPUBuffer g_profile_resolve = nullptr, g_profile_read = nullptr;

std::vector<Command> g_commands;
std::vector<std::array<std::uint32_t, kParamStride / 4>> g_param_records;
struct Arena {
    std::unique_ptr<std::uint32_t[]> words;
    std::size_t used = 0, capacity = 0;

    std::uint32_t *grow(std::size_t count) {
        if (used + count > capacity) {
            std::size_t next = std::max<std::size_t>(capacity * 2, 1u << 20);
            while (next < used + count) next *= 2;
            auto bigger = std::make_unique_for_overwrite<std::uint32_t[]>(next);
            if (used) std::memcpy(bigger.get(), words.get(), used * 4);
            words = std::move(bigger);
            capacity = next;
        }
        std::uint32_t *at = words.get() + used;
        used += count;
        return at;
    }
    std::size_t size() const { return used; }
    bool empty() const { return !used; }
    void clear() { used = 0; }
    std::uint32_t *data() { return words.get(); }
    std::uint32_t &operator[](std::size_t i) { return words[i]; }
} g_arena;
#ifdef PS2_GPU_GL
// Draw setups go to the shader as uniforms: one 64 KB window per batch.
constexpr std::uint32_t kSetupWindow = 65536, kMaxSetups = 512;
WGPUBuffer g_setups = nullptr, g_tables_b = nullptr;
std::uint64_t g_setups_size = 0;
Arena g_setup_words;

std::uint32_t append_setups(const std::vector<std::uint32_t> &setups) {
    const std::size_t at = g_setup_words.size(), words = (setups.size() + 63) & ~std::size_t{63}; // 256-byte steps
    std::memcpy(g_setup_words.grow(words), setups.data(), setups.size() * 4);
    return static_cast<std::uint32_t>(at / 64);
}

// What all setups of a batch have in common. A raster program built for it leaves out everything else.
struct Variant {
    std::uint32_t flags_mask = 0, flags = 0, modes_mask = 0, modes = 0, fpsm = 0, zpsm = 0, tpsm = 0xFF, decoded = 2, kind = 4;
    bool operator==(const Variant &o) const { return std::memcmp(this, &o, sizeof o) == 0; }
};
static_assert(sizeof(Variant) == 36);
struct VariantProgram { Variant key; gl::Uint program = 0; std::uint32_t used = 0; bool wanted = false, failed = false; };
std::vector<VariantProgram> g_variants;
bool g_specialise = true;
std::uint32_t g_variants_built = 0;
double g_variants_ms = 0;

// Whether nothing of what a draw covers shows through: no blending, no test on a texture's alpha or the frame's, and no
// texture that the draw itself could change.
bool replaces(const Variant &v) {
    constexpr std::uint32_t kTests = 8u | 64u | 128u;
    if ((v.flags_mask & kTests) != kTests || (v.flags & kTests)) return false;
    return v.decoded == 1 || ((v.flags_mask & 2u) && !(v.flags & 2u));
}

int variant_index(const Variant &key, std::uint32_t entries) {
    std::size_t i = 0;
    while (i < g_variants.size() && !(g_variants[i].key == key)) ++i;
    if (i == g_variants.size()) {
        if (i >= 1024) return -1;
        g_variants.push_back({key});
    }
    g_variants[i].used += entries;
    return static_cast<int>(i);
}
#endif
std::uint32_t g_clut_slot = 0, g_clut_loads = 0, g_texflushes = 0;

struct Image {
    bool active = false;
    std::uint32_t dbp = 0, dbw = 0, dpsm = 0, dsax = 0, dsay = 0, rrw = 0, total = 0, done = 0, bpp = 32, lead_bits = 0, id = 0;
    std::uint64_t content = 0; // hash of the pieces queued so far
    bool known = true;         // false once a piece was not recognised
    std::vector<std::uint8_t> pending;
} g_image;
std::uint32_t g_image_ids = 0;

struct Range {
    std::uint64_t lo = ~0ull, hi = 0;
    bool overlaps(std::uint64_t a, std::uint64_t b) const { return lo < b && a < hi; }
    void add(std::uint64_t a, std::uint64_t b) {
        lo = std::min(lo, a);
        hi = std::max(hi, b);
    }
};

struct Batch {
    std::vector<std::uint32_t> prims;
    std::vector<std::uint32_t> setups;
    std::vector<std::uint32_t> boxes;
    std::uint64_t key = ~0ull;
    int minx = 1 << 30, miny = 1 << 30, maxx = -1, maxy = -1;
    std::uint32_t fbp = 0, fbw = 0, fpsm = 0, zbp = 0, zpsm = 0;
    bool zte = false, zwrite = false;
    std::uint32_t texflushes = 0;
    int rx0 = 0, ry0 = 0, rx1 = -2, ry1 = -2;
    Range fb_range, z_range;
} g_batch;

struct SetupCache {
    std::uint32_t generation = ~0u, clut = ~0u;
    std::uint64_t attr = ~0ull;
    std::uint32_t setup[kSetupWords] = {};
    std::uint32_t flags = 0;
    std::uint64_t key = 0;
    Range tex;
} g_setup_cache;

struct PreOp {
    bool clut = false;
    std::uint32_t rec[12] = {};
    Range range;
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, image = 0;
};

bool uploads_overlap(const PreOp &a, const PreOp &b) {
    if (a.image && a.image == b.image) return false;
    if (!a.range.overlaps(b.range.lo, b.range.hi)) return false;
    if (a.rec[0] != b.rec[0] || a.rec[1] != b.rec[1] || a.rec[2] != b.rec[2]) return true;
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

// Uploads and CLUT loads run before the pending primitive batch unless they touch memory it reads or writes.
std::vector<PreOp> g_pre;
std::vector<Range> g_batch_reads;

int g_tiles_per_row = 128;
std::vector<std::uint32_t> g_tile_count(128 * 128), g_tile_fill(128 * 128);
std::vector<std::uint32_t> g_touched;
std::vector<std::uint32_t> g_block_fill; // eight lists per tile of a dense run

WGPUStringView view(const char *s) { return WGPUStringView{s, WGPU_STRLEN}; }

std::uint32_t bits_per_pixel(std::uint32_t psm) {
    switch (psm) {
    case PSMCT24: case PSMZ24: return 24;
    case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: return 16;
    case PSMT8: case PSMT8H: return 8;
    case PSMT4: case PSMT4HL: case PSMT4HH: return 4;
    default: return 32;
    }
}

void page_size(std::uint32_t psm, std::uint32_t &pw, std::uint32_t &ph) {
    switch (psm) {
    case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: pw = 64; ph = 64; break;
    case PSMT8: pw = 128; ph = 64; break;
    case PSMT4: pw = 128; ph = 128; break;
    default: pw = 64; ph = 32; break;
    }
}

Range region(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, int x0, int y0, int x1, int y1) {
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    const std::uint64_t per_row = std::max<std::uint32_t>(1, bw * 64 / pw);
    const auto page = [&](int x, int y) {
        return static_cast<std::uint64_t>(bp) * 256 + (static_cast<std::uint64_t>(std::max(x, 0)) / pw + static_cast<std::uint64_t>(std::max(y, 0)) / ph * per_row) * 8192;
    };
    Range r;
    r.add(std::min(page(x0, y0), static_cast<std::uint64_t>(bp) * 256), page(x1, y1) + 8192);
    return r;
}

std::uint32_t z_max(std::uint32_t psm) {
    switch (psm) {
    case PSMZ24: return 0xFFFFFFu;
    case PSMZ16: case PSMZ16S: return 0xFFFFu;
    default: return 0xFFFFFFFFu;
    }
}

std::uint32_t f2u(float f) {
    std::uint32_t v;
    std::memcpy(&v, &f, 4);
    return v;
}

std::uint32_t push_params(const std::initializer_list<std::uint32_t> values) {
    std::array<std::uint32_t, kParamStride / 4> record{};
    std::size_t i = 0;
    for (std::uint32_t v : values) record[i++] = v;
    g_param_records.push_back(record);
    return static_cast<std::uint32_t>(g_param_records.size() - 1);
}

void dispatch_linear(Pipeline p, std::uint32_t items, std::uint32_t param) {
    const std::uint32_t groups = (items + 63) / 64;
    if (!groups) return;
    g_commands.push_back({p, std::min(groups, 1024u), (groups + 1023) / 1024, param});
}

constexpr std::uint32_t kCacheWords = 4u << 20;
constexpr std::size_t kCacheMinBytes = 256;

struct CacheEntry {
    std::uint64_t key;
    std::uint32_t offset, words;
    std::size_t bytes;
    std::uint64_t used;
    std::uint64_t id = 0;
};

WGPUBuffer g_cache = nullptr;
std::vector<std::uint32_t> g_cache_copy;
std::deque<CacheEntry> g_cache_ring;
std::unordered_multimap<std::uint64_t, CacheEntry *> g_cache_index;
std::unordered_map<std::uint64_t, std::uint32_t> g_cache_seen;
std::uint32_t g_cache_head = 0;
std::uint64_t g_serial = 1;
std::uint64_t g_cache_ids = 0, g_cache_id = 0; // the latter is the id of the entry last found or inserted

std::uint64_t content_key(const std::uint8_t *p, std::size_t n) {
    std::uint64_t h = static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](std::uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    };
    const std::size_t step = std::max<std::size_t>(8, (n / 64) & ~static_cast<std::size_t>(7));
    std::uint64_t v;
    for (std::size_t i = 0; i + 8 <= n; i += step) {
        std::memcpy(&v, p + i, 8);
        mix(v);
    }
    v = 0;
    std::memcpy(&v, p + n - std::min<std::size_t>(n, 8), std::min<std::size_t>(n, 8));
    mix(v);
    return h;
}

bool cache_find(std::uint64_t key, const std::uint8_t *bytes, std::size_t n, std::uint32_t &offset) {
    const auto [first, last] = g_cache_index.equal_range(key);
    for (auto it = first; it != last; ++it) {
        CacheEntry &e = *it->second;
        if (e.bytes != n || std::memcmp(g_cache_copy.data() + e.offset, bytes, n) != 0) continue;
        e.used = g_serial;
        g_cache_id = e.id;
        offset = e.offset;
        return true;
    }
    return false;
}

bool cache_insert(std::uint64_t key, const std::uint8_t *bytes, std::size_t n, std::uint32_t &offset) {
    const auto words = static_cast<std::uint32_t>((n + 3) / 4 + 1);
    if (words > kCacheWords / 4) return false;
    const auto evict_front = [] {
        CacheEntry &front = g_cache_ring.front();
        if (front.used == g_serial) return false;
        const auto [first, last] = g_cache_index.equal_range(front.key);
        for (auto it = first; it != last; ++it)
            if (it->second == &front) {
                g_cache_index.erase(it);
                break;
            }
        g_cache_ring.pop_front();
        return true;
    };
    if (g_cache_head + words > kCacheWords) {
        while (!g_cache_ring.empty() && g_cache_ring.front().offset >= g_cache_head)
            if (!evict_front()) return false;
        g_cache_head = 0;
    }
    while (!g_cache_ring.empty() && g_cache_ring.front().offset < g_cache_head + words)
        if (!evict_front()) return false;
    offset = g_cache_head;
    std::uint32_t *to = g_cache_copy.data() + offset;
    to[words - 1] = 0;
    to[words - 2] = 0;
    std::memcpy(to, bytes, n);
    wgpuQueueWriteBuffer(g_queue, g_cache, static_cast<std::uint64_t>(offset) * 4, to, static_cast<std::uint64_t>(words) * 4);
    g_cache_ring.push_back({key, offset, words, n, g_serial, g_cache_id = ++g_cache_ids});
    g_cache_index.emplace(key, &g_cache_ring.back());
    g_cache_head += words;
    return true;
}

std::uint32_t arena_append(const void *bytes, std::size_t size) {
    const std::uint32_t offset = static_cast<std::uint32_t>(g_arena.size());
    const std::size_t words = (size + 3) / 4 + 1;
    std::uint32_t *to = g_arena.grow(words);
    to[words - 2] = 0;
    to[words - 1] = 0;
    std::memcpy(to, bytes, size);
    return offset;
}

float u2f(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Span {
    std::int16_t ty, tx0, tx1;
};
std::vector<Span> g_spans;
std::vector<std::uint32_t> g_span_start;

std::uint32_t shown(std::uint32_t pixels) { return g_halves ? (pixels * 3 + 1) / 2 : pixels * g_scale; }

void add_spans(const std::uint32_t *rec, std::uint32_t lo, std::uint32_t hi) {
    const int tx0 = static_cast<int>(shown(lo & 0xFFFFu) / 16), ty0 = static_cast<int>(shown(lo >> 16) / 16);
    const int tx1 = static_cast<int>((shown((hi & 0xFFFFu) + 1) - 1) / 16), ty1 = static_cast<int>((shown((hi >> 16) + 1) - 1) / 16);
    const auto whole = [&] {
        for (int ty = ty0; ty <= ty1; ++ty) g_spans.push_back({static_cast<std::int16_t>(ty), static_cast<std::int16_t>(tx0), static_cast<std::int16_t>(tx1)});
    };
    if (rec[1] != 0 || tx1 - tx0 < 2) {
        whole();
        return;
    }
    const double x[3] = {u2f(rec[4]), u2f(rec[6]), u2f(rec[8])}, y[3] = {u2f(rec[5]), u2f(rec[7]), u2f(rec[9])};
    const double inv = u2f(rec[10]);
    static const int kEdges[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    double m[3], q[3];
    int kind[3];
    for (int e = 0; e < 3; ++e) {
        const int a = kEdges[e][0], b = kEdges[e][1];
        const double ca = (y[a] - y[b]) * inv, cb = (x[b] - x[a]) * inv, cc = (x[a] * y[b] - x[b] * y[a]) * inv;
        if (!std::isfinite(ca) || !std::isfinite(cb) || !std::isfinite(cc)) {
            whole();
            return;
        }
        kind[e] = ca > 0.0 ? 1 : ca < 0.0 ? -1 : 0;
        m[e] = kind[e] ? -cb / ca : cb;
        q[e] = kind[e] ? -cc / ca : cc;
    }
    const double span = 16.0 / (g_halves ? 1.5 : static_cast<double>(g_scale));
    for (int ty = ty0; ty <= ty1; ++ty) {
        const double y0 = ty * span - 1.0, y1 = (ty + 1) * span + 1.0;
        double left = -1e30, right = 1e30;
        bool empty = false;
        for (int e = 0; e < 3; ++e) {
            const double a0 = m[e] * y0, a1 = m[e] * y1;
            if (kind[e] == 0) empty = empty || std::max(a0, a1) + q[e] < 0.0;
            else if (kind[e] > 0) left = std::max(left, std::min(a0, a1) + q[e]);
            else right = std::min(right, std::max(a0, a1) + q[e]);
        }
        left -= 1.0;
        right += 1.0;
        if (empty || left > right) continue;
        const int rx0 = std::max(tx0, static_cast<int>(std::floor(std::max(left, -1.0) / span)));
        const int rx1 = std::min(tx1, static_cast<int>(std::floor(std::min(right, 4096.0) / span)));
        if (rx0 <= rx1) g_spans.push_back({static_cast<std::int16_t>(ty), static_cast<std::int16_t>(rx0), static_cast<std::int16_t>(rx1)});
    }
}

// The texels an unfiltered sprite of whole-texel steps reads over its box, or false when that is not certain.
bool sprite_texels(const std::uint32_t *rec, const std::uint32_t *setup, const int box[4], int rect[4]) {
    if (rec[1] != 1 || (setup[0] & (16u | 16384u)) != 16u) return false;
    float f[4], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    const std::uint32_t size[2] = {setup[15] & 0xFFu, setup[15] >> 8}, mode[2] = {(setup[7] >> 24) & 3u, (setup[7] >> 26) & 3u};
    for (int axis = 0; axis < 2; ++axis) {
        const float from = uv[axis] / 16.0f, span = uv[3 + axis] / 16.0f - from, wide = f[2 + axis];
        if (wide == 0.0f || std::fabs(span) < std::fabs(wide) * 0.9995f || mode[axis] > 1) return false;
        const auto texel = [&](int p) { return from + span * ((static_cast<float>(p) - f[axis]) / wide); };
        const float a = texel(box[axis]), b = texel(box[2 + axis]);
        // A little to each side, for the shader's own rounding.
        const float lo = std::floor(std::min(a, b) - 0.01f), hi = std::floor(std::max(a, b) + 0.01f);
        if (!(lo >= 0.0f) || !(hi < static_cast<float>(1u << size[axis]))) return false;
        rect[axis] = static_cast<int>(lo);
        rect[2 + axis] = static_cast<int>(hi);
    }
    return true;
}

// A sprite that takes its texels one to one from their middles: filtering it gives the very same texels.
bool filter_is_idle(const std::uint32_t *rec, const std::uint32_t *setup) {
    if (g_scale != 1 || rec[1] != 1 || (setup[0] & (2u | 16u | 16384u)) != (2u | 16u | 16384u)) return false;
    float f[4], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    for (int axis = 0; axis < 2; ++axis) {
        const float middle = uv[axis] / 16.0f - f[axis] - 0.5f;
        if (uv[3 + axis] - uv[axis] != f[2 + axis] * 16.0f || f[2 + axis] <= 0.0f || middle != std::floor(middle)) return false;
    }
    return true;
}

// For an unfiltered sprite of the same size as its piece of texture: how far its texels are from its pixels.
void note_straight(std::uint32_t *rec, const std::uint32_t *setup) {
    if (g_scale != 1 || rec[1] != 1 || (setup[0] & (2u | 16u | 16384u)) != (2u | 16u)) return;
    float f[4], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    int offset[2];
    for (int axis = 0; axis < 2; ++axis) {
        const float shift = uv[axis] / 16.0f - f[axis];
        // Just under a whole texel the shader's rounding decides, so those go the long way.
        if (uv[3 + axis] - uv[axis] != f[2 + axis] * 16.0f || f[2 + axis] <= 0.0f || !(shift - std::floor(shift) < 0.98f)) return;
        offset[axis] = static_cast<int>(std::floor(shift));
    }
    rec[8] = 1;
    rec[9] = static_cast<std::uint32_t>(offset[0]);
    rec[10] = static_cast<std::uint32_t>(offset[1]);
}

bool reads_own_word(const std::uint32_t *rec, const std::uint32_t *setup) {
    const std::uint32_t fpsm = setup[3], tpsm = setup[14];
    if (rec[1] != 1 || (setup[0] & (16u | 16384u)) != 16u || setup[12] != setup[1] || setup[13] != setup[2]) return false;
    float f[6], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    const float du = (uv[3] - uv[0]) / 16.0f, dv = (uv[4] - uv[1]) / 16.0f;
    if (f[2] == 0.0f || f[3] == 0.0f || std::fabs(du - f[2]) > 0.0005f * std::fabs(f[2]) || std::fabs(dv - f[3]) > 0.0005f * std::fabs(f[3])) return false;
    const int x0 = static_cast<int>(rec[2] & 0xFFFFu), y0 = static_cast<int>(rec[2] >> 16), x1 = static_cast<int>(rec[3] & 0xFFFFu), y1 = static_cast<int>(rec[3] >> 16);
    const auto texel = [](float a, float b, float origin, float span, int p) {
        return static_cast<int>(std::floor((a + (b - a) * ((static_cast<float>(p) - origin) / span)) / 16.0f));
    };
    for (const int y : {y0, y1})
        if (texel(uv[1], uv[4], f[1], f[3], y) != y) return false;
    const int ox = texel(uv[0], uv[3], f[0], f[2], x0) - x0;
    if (texel(uv[0], uv[3], f[0], f[2], x1) - x1 != ox) return false;
    const auto wide = [](std::uint32_t psm) { return psm == PSMCT32 || psm == PSMCT24 || psm == PSMT8H || psm == PSMT4HL || psm == PSMT4HH; };
    // A 16-bit sprite reading the other half of its word (x ^ 8, a channel shuffle) reads the copy like any other: nothing
    // makes the pixel holding that half read before this one writes, and PCSX2 too reads a draw's texture as it was before it.
    return ox == 0 && (tpsm == fpsm || (wide(fpsm) && wide(tpsm)));
}

void exact_texels(float from, float to, int &lo, int &hi) {
    lo = static_cast<int>(std::floor(std::min(from, to)));
    hi = std::max(lo, from > to ? static_cast<int>(std::floor(from)) : static_cast<int>(std::ceil(to)) - 1);
}

bool read_rect(const std::uint32_t *rec, const std::uint32_t *setup, int &u0, int &v0, int &u1, int &v1) {
    const int tw = std::max(1 << (setup[15] & 0xFFu), static_cast<int>(setup[18] >> 16) + 1), th = std::max(1 << (setup[15] >> 8), static_cast<int>(setup[19] >> 16) + 1);
    u0 = v0 = 0;
    u1 = tw - 1;
    v1 = th - 1;
    if (rec[1] != 1 || !(setup[0] & 16u)) return false;
    const int box[4] = {static_cast<int>(rec[2] & 0xFFFFu), static_cast<int>(rec[2] >> 16), static_cast<int>(rec[3] & 0xFFFFu), static_cast<int>(rec[3] >> 16)};
    if (int texels[4]; sprite_texels(rec, setup, box, texels)) {
        u0 = texels[0];
        v0 = texels[1];
        u1 = texels[2];
        v1 = texels[3];
        return true;
    }
    float uv[6];
    std::memcpy(uv, rec + 15, sizeof uv);
    int a0 = static_cast<int>(std::floor(std::min(uv[0], uv[3]) / 16.0f)) - 1, a1 = static_cast<int>(std::ceil(std::max(uv[0], uv[3]) / 16.0f)) + 1;
    int b0 = static_cast<int>(std::floor(std::min(uv[1], uv[4]) / 16.0f)) - 1, b1 = static_cast<int>(std::ceil(std::max(uv[1], uv[4]) / 16.0f)) + 1;
    if (!(setup[0] & 16384u)) {
        // Unfiltered: from the first corner's texel up to, not including, the last one's.
        exact_texels(uv[0] / 16.0f, uv[3] / 16.0f, a0, a1);
        exact_texels(uv[1] / 16.0f, uv[4] / 16.0f, b0, b1);
    }
    const auto clamped = [](std::uint32_t mode, int &lo, int &hi, int size) {
        if (lo >= 0 && hi < size) return true;
        if (mode != 1 || lo + 1 < 0 || hi - 1 >= size) return false;
        lo = std::max(lo, 0);
        hi = std::min(hi, size - 1);
        return true;
    };
    if (!clamped((setup[7] >> 24) & 3u, a0, a1, tw) || !clamped((setup[7] >> 26) & 3u, b0, b1, th)) return false;
    u0 = a0;
    v0 = b0;
    u1 = a1;
    v1 = b1;
    return true;
}

Range pages(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, int x0, int y0, int x1, int y1) {
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    const std::uint64_t per_row = std::max<std::uint32_t>(1, bw * 64 / pw);
    const auto page = [&](int x, int y) {
        return static_cast<std::uint64_t>(bp) * 256 + (static_cast<std::uint64_t>(std::max(x, 0)) / pw + static_cast<std::uint64_t>(std::max(y, 0)) / ph * per_row) * 8192;
    };
    Range r;
    r.add(page(x0, y0), page(x1, y1) + 8192);
    return r;
}

void mark_rendered(const Range &r) {
    for (std::uint64_t at = r.lo; at < r.hi; at += 8192) g_rendered[(at >> 13) & 511u] = true;
}

bool rendered(const Range &r) {
    for (std::uint64_t at = r.lo; at < r.hi; at += 8192)
        if (g_rendered[(at >> 13) & 511u]) return true;
    return false;
}

struct Decode {
    std::uint32_t setup, offset, words;
};
std::vector<Decode> g_decodes;

// What each 256-byte block of VRAM holds, as a hash of the upload that filled it. Games send the same textures again
// every frame, so equal stamps, rather than an untouched block, tell that a decoded texture is still good.
std::vector<std::uint64_t> g_stamps(kMemorySize / 256, 0);
std::vector<std::uint64_t> g_clut_stamps(static_cast<std::size_t>(kClutSlots) * 32, 0); // per 16 entries of each palette
std::uint64_t g_stamp_serial = 0;

std::uint64_t mixed(std::uint64_t h, std::uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ull;
    return h ^ (h >> 32);
}

std::uint64_t new_stamp() { return mixed(0x5bd1e995u, ++g_stamp_serial); }

// Hashing a texture's blocks and stamping whole frames for every batch is slow, so both are skipped when they change nothing.
constexpr std::uint32_t kStampBlocks = kMemorySize / 256, kStampPages = kStampBlocks / 32;
std::uint64_t g_stamp_writes = 1;
std::array<std::uint64_t, kStampPages> g_page_written{}; // g_stamp_writes when a stamp of the page last changed
struct FreshStamps { std::uint32_t lo = 0, hi = 0; };
std::array<FreshStamps, 8> g_fresh{}; // blocks with one-off stamps nobody has read yet: new ones would tell no more
std::uint32_t g_fresh_next = 0;

// Blocks lo to hi - 1 are about to be read, or written one by one.
void stamps_used(std::uint64_t lo, std::uint64_t hi) {
    for (FreshStamps &f : g_fresh)
        if (hi > kStampBlocks || (lo < f.hi && f.lo < hi)) f = {};
}

void stamp_range(const Range &r) {
    const std::uint64_t lo = r.lo >> 8, hi = (r.hi + 255) >> 8;
    if (lo >= hi) return;
    for (const FreshStamps &f : g_fresh)
        if (lo >= f.lo && hi <= f.hi) return;
    stamps_used(lo, hi);
    // Every block gets its own, or two textures inside the range would look the same.
    const std::uint64_t stamp = new_stamp();
    ++g_stamp_writes;
    if (hi <= kStampBlocks) {
        std::uint64_t *to = g_stamps.data();
        for (std::uint64_t at = lo; at < hi; ++at) to[at] = stamp + at;
        for (std::uint64_t page = lo / 32; page <= (hi - 1) / 32; ++page) g_page_written[page] = g_stamp_writes;
        g_fresh[g_fresh_next++ % g_fresh.size()] = {static_cast<std::uint32_t>(lo), static_cast<std::uint32_t>(hi)};
    } else {
        for (std::uint64_t at = lo; at < hi; ++at) g_stamps[at & (kStampBlocks - 1)] = stamp + at;
        g_page_written.fill(g_stamp_writes);
    }
}

void block_size(std::uint32_t psm, std::uint32_t &bw, std::uint32_t &bh) {
    switch (psm) {
    case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: bw = 16; bh = 8; break;
    case PSMT8: bw = 16; bh = 16; break;
    case PSMT4: bw = 32; bh = 16; break;
    default: bw = 8; bh = 8; break;
    }
}

std::uint32_t block_at(std::uint32_t psm, std::uint32_t bp, std::uint32_t bw, std::uint32_t x, std::uint32_t y) {
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    const std::uint32_t px = x & (pw - 1), py = y & (ph - 1);
    std::uint32_t at;
    switch (psm) {
    case PSMCT16: at = g_off16[py][px]; break;
    case PSMCT16S: at = g_off16s[py][px]; break;
    case PSMZ16: at = g_offz16[py][px]; break;
    case PSMZ16S: at = g_offz16s[py][px]; break;
    case PSMT8: at = g_off8[py][px]; break;
    case PSMT4: at = g_off4[py][px] / 2; break;
    case PSMZ32: case PSMZ24: at = g_offz32[py][px]; break;
    default: at = g_off32[py][px]; break;
    }
    return ((page_address(bp, bw, x, y, pw, ph) + at) >> 8) & (kMemorySize / 256 - 1);
}

// Everything the decoded texels depend on.
std::uint64_t texture_stamp(const std::uint32_t *w) {
    std::uint32_t bw, bh;
    block_size(w[14], bw, bh);
    struct Known {
        std::array<std::uint32_t, 6> key{};
        std::uint64_t hash = 0, writes = 0; // writes 0: empty
        std::array<std::uint64_t, kStampPages / 64> pages{};
    };
    static std::vector<Known> known(1024);
    const std::array<std::uint32_t, 6> key{w[12], w[13], w[14], w[15], w[20], w[0] & 32768u};
    std::uint64_t slot = 0;
    for (const std::uint32_t v : key) slot = mixed(slot, v);
    Known &k = known[slot & (known.size() - 1)];
    bool valid = k.writes && k.key == key;
    for (std::size_t i = 0; valid && i < k.pages.size(); ++i)
        for (std::uint64_t left = k.pages[i]; left; left &= left - 1)
            if (g_page_written[i * 64 + static_cast<std::size_t>(std::countr_zero(left))] > k.writes) {
                valid = false;
                break;
            }
    if (!valid) {
        std::uint64_t h = mixed(mixed(mixed(w[14] | (w[15] << 8), w[13]), w[20]), w[0] & 32768u);
        k.pages.fill(0);
        std::uint32_t lo = kStampBlocks, hi = 0;
        for (std::uint32_t y = 0; y < 1u << (w[15] >> 8); y += bh)
            for (std::uint32_t x = 0; x < 1u << (w[15] & 0xFFu); x += bw) {
                const std::uint32_t at = block_at(w[14], w[12], w[13], x, y);
                h = mixed(h, g_stamps[at]);
                k.pages[at / 32 / 64] |= 1ull << (at / 32 % 64);
                lo = std::min(lo, at);
                hi = std::max(hi, at + 1);
            }
        stamps_used(lo, hi);
        k.key = key;
        k.hash = h;
        k.writes = g_stamp_writes;
    }
    std::uint64_t h = k.hash;
    const std::uint64_t *palette = g_clut_stamps.data() + static_cast<std::size_t>(w[22]) * 32;
    if (w[14] == PSMT8 || w[14] == PSMT8H) {
        h = mixed(h, w[16]);
        for (int i = 0; i < 16; ++i) h = mixed(h, palette[i]);
    } else if (w[14] == PSMT4 || w[14] == PSMT4HL || w[14] == PSMT4HH) {
        h = mixed(mixed(h, w[16]), palette[w[17] & 15u]);
    }
    return h;
}

std::unordered_map<std::uint64_t, std::uint32_t> g_decoded_at; // texture stamp -> offset in g_decoded
std::unordered_map<std::uint64_t, std::uint32_t> g_decode_seen;
bool g_decoded_full = false;
// Textures the game draws itself are new every time; each keeps one place, or they would soon push out all the others.
struct DrawnTexture { std::uint64_t stamp; std::uint32_t at; };
std::unordered_map<std::uint64_t, DrawnTexture> g_decoded_drawn; // by address, format and size
std::unordered_map<std::uint64_t, std::uint32_t> g_clut_at; // palettes loaded since the last submit, by content
std::uint32_t g_clut_last = 0;                              // the slot last handed out

void plan_decodes(std::uint32_t prims) {
    Batch &b = g_batch;
    g_decodes.clear();
    if (!g_decode) return;
    // Commands run in order, so reusing the space is safe between batches but not within one.
    if (g_decoded_full) {
        g_decoded_at.clear();
        g_decoded_drawn.clear();
        g_decoded_used = 0;
        g_decoded_full = false;
    }
    if (g_decode_seen.size() > 65536) g_decode_seen.clear();
    const std::uint32_t setups = static_cast<std::uint32_t>(b.setups.size() / kSetupWords);
    const Range fb = region(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy), z = region(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
    for (std::uint32_t i = 0; i < setups; ++i) {
        std::uint32_t *w = b.setups.data() + i * kSetupWords;
        if (!(w[0] & 2u)) continue;
        const std::uint32_t tw = w[15] & 0xFFu, th = w[15] >> 8;
        const std::uint32_t mu = (w[7] >> 24) & 3u, mv = (w[7] >> 26) & 3u;
        const auto inside = [](std::uint32_t mode, std::uint32_t region, std::uint32_t size) { return mode < 2 || ((region & 0x3FFu) < (1u << size) && (region >> 16) < (1u << size)); };
        if (!inside(mu, w[18], tw) || !inside(mv, w[19], th)) continue;
        const Range tex = region(w[12], w[13], w[14], 0, 0, (1 << tw) - 1, (1 << th) - 1);
        if (g_scale > 1 && rendered(tex)) continue;
        const bool drawn = tex.overlaps(fb.lo, fb.hi) || (b.zwrite && tex.overlaps(z.lo, z.hi));
        if (drawn) {
            // The texture is often much larger than the part in use, and only its unused rows lie in the frame.
            bool used = prims > 256;
            for (std::uint32_t n = 0; n < prims && !used; ++n) {
                const std::uint32_t *rec = b.prims.data() + n * kPrimWords;
                if (rec[0] != i) continue;
                int u0, v0, u1, v1;
                read_rect(rec, w, u0, v0, u1, v1);
                const Range t = region(w[12], w[13], w[14], u0, v0, u1, v1);
                used = t.overlaps(fb.lo, fb.hi) || (b.zwrite && t.overlaps(z.lo, z.hi));
            }
            if (used) continue;
        }
        const std::uint64_t stamp = texture_stamp(w);
        if (const auto found = g_decoded_at.find(stamp); found != g_decoded_at.end()) {
            w[24] = found->second;
            continue;
        }
        // A small batch does not pay for decoding a whole texture unless the texture comes back.
        // One that covers a lot of the screen does: decoding costs far less than reading it raw for every pixel.
        const std::uint32_t words = 1u << (tw + th);
        if (prims <= kDecodePrims && ++g_decode_seen[stamp] < 2) {
            std::uint64_t covered = 0;
            for (std::uint32_t n = 0; n < prims; ++n) {
                if (b.prims[n * kPrimWords] != i) continue;
                const std::uint32_t lo = b.boxes[n * 2], hi = b.boxes[n * 2 + 1];
                covered += static_cast<std::uint64_t>((hi & 0xFFFFu) - (lo & 0xFFFFu) + 1) * ((hi >> 16) - (lo >> 16) + 1);
            }
            if (words > covered * (w[0] & 16384u ? 4u : 1u)) continue;
        }
        const bool paletted = w[14] == PSMT8 || w[14] == PSMT8H || w[14] == PSMT4 || w[14] == PSMT4HL || w[14] == PSMT4HH;
        const bool own_place = !paletted && rendered(tex);
        std::uint64_t place = 0;
        if (own_place) {
            for (const std::uint32_t v : {w[12], w[13], w[14], w[15], w[20], w[0] & 32768u}) place = mixed(place, v);
            if (const auto old = g_decoded_drawn.find(place); old != g_decoded_drawn.end()) {
                g_decoded_at.erase(old->second.stamp);
                old->second.stamp = stamp;
                w[24] = old->second.at;
                g_decodes.push_back({i, w[24], words});
                g_decoded_at.emplace(stamp, w[24]);
                continue;
            }
        }
        if (g_decoded_used + words > kDecodedWords) {
            g_decoded_full = true;
            continue;
        }
        w[24] = g_decoded_used;
        g_decodes.push_back({i, g_decoded_used, words});
        g_decoded_at.emplace(stamp, g_decoded_used);
        if (own_place) g_decoded_drawn[place] = {stamp, g_decoded_used};
        g_decoded_used += words;
    }
}

// Whether the texture lies in the frame's own pages, a whole number of page rows further down; that many rows, or -1.
int rows_into_frame(const std::uint32_t *setup, const Batch &b) {
    std::uint32_t pw, ph, tpw, tph;
    page_size(b.fpsm, pw, ph);
    page_size(setup[14], tpw, tph);
    if (setup[13] != b.fbw || tpw != pw || tph != ph || setup[12] < b.fbp || (setup[12] - b.fbp) % 32) return -1;
    const std::uint32_t per_row = std::max<std::uint32_t>(1, b.fbw * 64 / pw), pages = (setup[12] - b.fbp) / 32;
    return pages % per_row ? -1 : static_cast<int>(pages / per_row);
}

void forget_drawn_halves();

std::uint32_t snapshot_batch(std::uint32_t prims, std::uint32_t &lo, std::uint32_t &hi, std::uint32_t &stride, std::uint32_t &run) {
    Batch &b = g_batch;
    lo = hi = stride = run = 0;
    if (g_batch_reads.empty()) return 0;
    const Range fb = pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy);
    const Range z = pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
    const auto written = [&](const Range &t) { return t.overlaps(fb.lo, fb.hi) || (b.zwrite && t.overlaps(z.lo, z.hi)); };
    bool any = false;
    for (const Range &t : g_batch_reads) any = any || written(t);
    if (!any) return 0;
    std::uint32_t pw, ph;
    page_size(b.fpsm, pw, ph);
    const int per_row = static_cast<int>(std::max<std::uint32_t>(1, b.fbw * 64 / pw));
    const int fx0 = std::max(b.minx, 0) / static_cast<int>(pw), fy0 = std::max(b.miny, 0) / static_cast<int>(ph);
    const int fx1 = b.maxx / static_cast<int>(pw), fy1 = b.maxy / static_cast<int>(ph);
    int px0 = 1 << 30, py0 = 1 << 30, px1 = -1, py1 = -1;
    bool rect = fx1 < per_row;
    Range shared;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *rec = b.prims.data() + i * kPrimWords;
        const std::uint32_t *setup = b.setups.data() + rec[0] * kSetupWords;
        if (!(setup[0] & 2u) || reads_own_word(rec, setup)) continue;
        int u0, v0, u1, v1;
        read_rect(rec, setup, u0, v0, u1, v1);
        const Range t = region(setup[12], setup[13], setup[14], u0, v0, u1, v1);
        if (b.zwrite && t.overlaps(z.lo, z.hi)) {
            shared.add(std::max(t.lo, z.lo), std::min(t.hi, z.hi));
            rect = false;
        }
        if (!t.overlaps(fb.lo, fb.hi)) continue;
        shared.add(std::max(t.lo, fb.lo), std::min(t.hi, fb.hi));
        std::uint32_t tpw, tph;
        page_size(setup[14], tpw, tph);
        const int down = rows_into_frame(setup, b);
        if (down < 0 || tpw != pw || tph != ph || u1 / static_cast<int>(pw) >= per_row) {
            rect = false;
            continue;
        }
        const int x0 = std::max(u0 / static_cast<int>(pw), fx0), y0 = std::max(v0 / static_cast<int>(ph) + down, fy0);
        const int x1 = std::min(u1 / static_cast<int>(pw), fx1), y1 = std::min(v1 / static_cast<int>(ph) + down, fy1);
        if (x0 > x1 || y0 > y1) continue;
        px0 = std::min(px0, x0);
        py0 = std::min(py0, y0);
        px1 = std::max(px1, x1);
        py1 = std::max(py1, y1);
    }
    if (shared.lo >= shared.hi) return 0;
    if (rect && px1 >= 0) {
        const std::uint64_t base = static_cast<std::uint64_t>(b.fbp) * 256 + (static_cast<std::uint64_t>(px0) + static_cast<std::uint64_t>(py0) * per_row) * 8192;
        if (base + static_cast<std::uint64_t>(py1 - py0 + 1) * per_row * 8192 <= kMemorySize) {
            lo = static_cast<std::uint32_t>(base / 4);
            run = static_cast<std::uint32_t>(px1 - px0 + 1) * 2048u;
            stride = static_cast<std::uint32_t>(per_row) * 2048u;
            const std::uint32_t rows = static_cast<std::uint32_t>(py1 - py0 + 1);
            hi = lo + (rows - 1) * stride + run;
            const std::uint32_t words = rows * run * g_scale * g_scale;
            dispatch_linear(kSnapshot, words / 16, push_params({lo, words, stride, run}));
            return words;
        }
    }
    lo = static_cast<std::uint32_t>(std::min<std::uint64_t>(shared.lo, kMemorySize) / 4) & ~15u;
    hi = (static_cast<std::uint32_t>(std::min<std::uint64_t>(shared.hi, kMemorySize) / 4) + 15) & ~15u;
    if (hi <= lo) return 0;
    stride = run = hi - lo;
    const std::uint32_t words = (hi - lo) * g_scale * g_scale;
    dispatch_linear(kSnapshot, words / 16, push_params({lo, words, stride, run}));
    return words;
}

#ifdef PS2_GPU_GL
// PS2_GL_TRACE=<frame>: every command of that frame with its GPU time.
std::uint64_t trace_frame() {
    static const char *spec = std::getenv("PS2_GL_TRACE");
    static const std::uint64_t frame = spec ? std::strtoull(spec, nullptr, 10) : ~0ull;
    return frame;
}
std::unordered_map<std::size_t, std::string> g_trace_notes;
bool g_sample_notes = false; // the submit being collected will be the timed one
#endif

void note_raster(std::uint32_t prims, std::uint32_t tiles, std::uint32_t entries, std::uint32_t snapshot) {
    if (!g_profile_out) return;
    const Batch &b = g_batch;
    const std::uint32_t *first = b.setups.data();
    std::uint32_t textured = 0;
    for (std::uint32_t i = 0; i < prims; ++i) textured += (b.setups[b.prims[i * kPrimWords] * kSetupWords] & 2u) ? 1u : 0u;
    g_command_info.push_back({g_commands.size(), {prims, tiles, entries, snapshot, b.prims[1], first[3] | (first[14] << 8) | (first[6] << 16), first[0], textured}});
}

#ifdef PS2_GPU_GL
// The setups a run of primitives uses, and the kind of primitive it has (4: several).
Variant variant_of(const std::uint32_t *first, std::size_t words, std::uint32_t kind, std::uint32_t fpsm, std::uint32_t zpsm) {
    Variant v;
    std::uint32_t flags = 0, modes = 0;
    bool textured = false, decoded = false, raw = false, one_format = true;
    for (std::size_t i = 0; i < words; i += kSetupWords) {
        const std::uint32_t *w = first + i;
        flags |= w[0] ^ first[0];
        if (!(w[0] & 2u)) continue;
        if (!textured) v.tpsm = w[14];
        one_format = one_format && v.tpsm == w[14];
        textured = true;
        (w[24] != ~0u ? decoded : raw) = true;
    }
    for (std::size_t i = 0; i < words; i += kSetupWords) modes |= first[i + 7] ^ first[7];
    v.flags_mask = 0xFFFEu & ~flags;
    v.flags = first[0] & v.flags_mask;
    // Fields that no setup here uses would only split the variants.
    const auto off = [&](std::uint32_t flag) { return (v.flags_mask & flag) && !(v.flags & flag); };
    std::uint32_t unused = 0;
    if (off(64u)) unused |= 0x37u;
    if (off(512u)) unused |= 0x300u;
    if (off(8u)) unused |= 0xFF000u;
    if (off(2u)) unused |= 0xF300000u;
    for (const std::uint32_t field : {0x7u, 0x30u, 0x300u, 0x3000u, 0xC000u, 0x30000u, 0xC0000u, 0x300000u, 0x3000000u, 0xC000000u, 0x30000000u})
        if ((unused & field) || !(modes & field)) v.modes_mask |= field;
    v.modes = first[7] & v.modes_mask & ~unused;
    if (off(128u)) v.flags &= ~256u;                // DATM only matters to DATE
    if (off(8u)) v.flags &= ~1024u;                 // PABE only matters to blending
    if (off(2u)) v.flags &= ~(16u | 8192u | 16384u | 32768u);
    if (off(128u)) v.flags_mask |= 256u;
    if (off(8u)) v.flags_mask |= 1024u;
    if (off(2u)) v.flags_mask |= 16u | 8192u | 16384u | 32768u;
    v.fpsm = fpsm;
    v.zpsm = off(512u) ? 0x30u : zpsm;
    if (!textured) v.tpsm = 0, v.decoded = 0;
    else {
        if (!one_format) v.tpsm = 0xFF;
        v.decoded = decoded && raw ? 2u : decoded ? 1u : 0u;
    }
    v.kind = kind;
    return v;
}

// Consecutive primitives of a batch that are drawn by one program.
struct Run {
    std::uint32_t from, to, entries;
    Variant variant;
};
std::vector<Run> g_runs;
std::vector<Variant> g_setup_class;
std::vector<std::uint32_t> g_run_setups;

Variant variant_of_run(const Batch &b, std::uint32_t from, std::uint32_t to) {
    const std::size_t setups = b.setups.size() / kSetupWords;
    std::vector<bool> used(setups);
    std::uint32_t kind = b.prims[from * kPrimWords + 1];
    g_run_setups.clear();
    for (std::uint32_t i = from; i < to; ++i) {
        const std::uint32_t *rec = b.prims.data() + i * kPrimWords;
        if (rec[1] != kind) kind = 4;
        if (used[rec[0]]) continue;
        used[rec[0]] = true;
        g_run_setups.insert(g_run_setups.end(), b.setups.data() + rec[0] * kSetupWords, b.setups.data() + (rec[0] + 1) * kSetupWords);
    }
    return variant_of(g_run_setups.data(), g_run_setups.size(), kind, b.fpsm, b.zpsm);
}

// One program for a clear, the world and its lights would have to do everything any of them needs, for every pixel.
// A second dispatch costs far less than that, unless it has next to nothing to draw.
void split_batch(const Batch &b, std::uint32_t prims) {
    static const std::uint32_t kLeast = std::getenv("PS2_GL_SPLIT") ? static_cast<std::uint32_t>(std::atoi(std::getenv("PS2_GL_SPLIT"))) : 600u;
    constexpr std::size_t kMostRuns = 12;
    const std::size_t setups = b.setups.size() / kSetupWords;
    g_runs.clear();
    g_setup_class.clear();
    for (std::size_t i = 0; i < setups; ++i) g_setup_class.push_back(variant_of(b.setups.data() + i * kSetupWords, kSetupWords, 0, b.fpsm, b.zpsm));
    std::uint32_t last_setup = ~0u;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *rec = b.prims.data() + i * kPrimWords;
        std::uint32_t entries = 0;
        for (std::uint32_t k = g_span_start[i]; k < g_span_start[i + 1]; ++k) entries += static_cast<std::uint32_t>(g_spans[k].tx1 - g_spans[k].tx0 + 1);
        if (kLeast && (g_runs.empty() || (rec[0] != last_setup && !(g_setup_class[rec[0]] == g_setup_class[last_setup])))) g_runs.push_back({i, i, 0, {}});
        else if (g_runs.empty()) g_runs.push_back({i, i, 0, {}});
        last_setup = rec[0];
        g_runs.back().to = i + 1;
        g_runs.back().entries += entries;
    }
    // Two neighbours that are small together share a dispatch. A small one next to a large one stays apart: joined, it
    // would slow down all of the large one.
    while (g_runs.size() > 1) {
        std::size_t least = 0;
        const auto both = [&](std::size_t i) { return g_runs[i].entries + g_runs[i + 1].entries; };
        for (std::size_t i = 1; i + 1 < g_runs.size(); ++i)
            if (both(i) < both(least)) least = i;
        if (both(least) >= kLeast && g_runs.size() <= kMostRuns) break;
        g_runs[least].entries = both(least);
        g_runs[least].to = g_runs[least + 1].to;
        g_runs.erase(g_runs.begin() + static_cast<std::ptrdiff_t>(least) + 1);
    }
    for (Run &r : g_runs) r.variant = variant_of_run(b, r.from, r.to);
}
#endif

void flush_batch() {
    Batch &b = g_batch;
    if (b.prims.empty()) {
        b.key = ~0ull;
        return;
    }
    const std::uint32_t prims = static_cast<std::uint32_t>(b.prims.size() / kPrimWords);
    g_spans.clear();
    g_span_start.resize(prims + 1);
    for (std::uint32_t i = 0; i < prims; ++i) {
        g_span_start[i] = static_cast<std::uint32_t>(g_spans.size());
        add_spans(b.prims.data() + i * kPrimWords, b.boxes[i * 2], b.boxes[i * 2 + 1]);
    }
    g_span_start[prims] = static_cast<std::uint32_t>(g_spans.size());
    plan_decodes(prims);
    while (g_arena.size() % 4) *g_arena.grow(1) = 0; // the shader reads primitives four words at a time
    const std::uint32_t prim_offset = arena_append(b.prims.data(), b.prims.size() * 4);
#ifdef PS2_GPU_GL
    const std::uint32_t setup_offset = 0;
    const int window = static_cast<int>(append_setups(b.setups));
    const std::size_t first_decode = g_commands.size();
#else
    const std::uint32_t setup_offset = arena_append(b.setups.data(), b.setups.size() * 4);
#endif
    for (const Decode &d : g_decodes) dispatch_linear(kDecode, d.words, push_params({setup_offset + d.setup * kSetupWords, d.offset, d.words}));
#ifdef PS2_GPU_GL
    for (std::size_t i = first_decode; i < g_commands.size(); ++i) g_commands[i].setups = window;
#endif
    std::uint32_t snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run;
    const std::uint32_t snapshot = snapshot_batch(prims, snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run);
    const Range fb = region(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy), z = region(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
    const std::uint32_t shared = b.zte && fb.overlaps(z.lo, z.hi) ? 1u : 0u;
#ifdef PS2_GPU_GL
    if (g_specialise) split_batch(b, prims);
    else g_runs.assign(1, {0, prims, 0, {}});
    for (const Run &run : g_runs) {
        const std::uint32_t from = run.from, to = run.to;
#else
    for (int once = 0; once < 1; ++once) {
        const std::uint32_t from = 0, to = prims;
#endif
        g_touched.clear();
        for (std::uint32_t k = g_span_start[from]; k < g_span_start[to]; ++k) {
            const Span &sp = g_spans[k];
            std::uint32_t t = static_cast<std::uint32_t>(sp.ty * g_tiles_per_row + sp.tx0);
            for (int tx = sp.tx0; tx <= sp.tx1; ++tx, ++t)
                if (!g_tile_count[t]++) g_touched.push_back(t);
        }
        if (g_touched.empty()) continue;
        std::uint32_t total = 0;
        for (std::uint32_t t : g_touched) total += g_tile_count[t];
        const std::uint32_t tiles = static_cast<std::uint32_t>(g_touched.size());
        const std::uint32_t tile_offset = static_cast<std::uint32_t>(g_arena.size());
        // Every pixel of a tile goes through the tile's whole list. Where many small primitives share a tile, each of its
        // 8x4 blocks (the 32 pixels the Switch runs together) gets a list of its own instead.
        static const std::uint32_t kDense = std::getenv("PS2_GL_DENSE") ? static_cast<std::uint32_t>(std::atoi(std::getenv("PS2_GL_DENSE"))) : 4u;
        bool dense = kDense && total >= tiles * kDense;
        // Calls visit(primitive, its first and last block column and row, span) for each span of the run.
        const auto each_span = [&](auto &&visit) {
            for (std::uint32_t i = from; i < to; ++i) {
                const std::uint32_t lo = b.boxes[i * 2], hi = b.boxes[i * 2 + 1];
                const int bx0 = static_cast<int>(shown(lo & 0xFFFFu) / 8), by0 = static_cast<int>(shown(lo >> 16) / 4);
                const int bx1 = static_cast<int>((shown((hi & 0xFFFFu) + 1) - 1) / 8), by1 = static_cast<int>((shown((hi >> 16) + 1) - 1) / 4);
                for (std::uint32_t k = g_span_start[i]; k < g_span_start[i + 1]; ++k) {
                    const Span &sp = g_spans[k];
                    visit(i, std::max(bx0, sp.tx0 * 2), std::min(bx1, sp.tx1 * 2 + 1), std::max(by0, sp.ty * 4), std::min(by1, sp.ty * 4 + 3), sp);
                }
            }
        };
        const auto each_block = [&](auto &&visit) {
            each_span([&](std::uint32_t i, int x0, int x1, int y0, int y1, const Span &sp) {
                const std::uint32_t *slot = g_tile_fill.data() + sp.ty * g_tiles_per_row;
                for (int x = x0; x <= x1; ++x) {
                    std::uint32_t *fill = g_block_fill.data() + slot[x / 2] * 8 + (x & 1);
                    for (int y = y0; y <= y1; ++y) visit(fill[(y & 3) * 2], i);
                }
            });
        };
        std::uint32_t listed = total;
        if (dense) {
            // Large primitives fill most blocks of their tiles: the lists would grow and save next to nothing.
            std::uint32_t blocks = 0;
            each_span([&](std::uint32_t, int x0, int x1, int y0, int y1, const Span &) { blocks += static_cast<std::uint32_t>(std::max(x1 - x0 + 1, 0) * std::max(y1 - y0 + 1, 0)); });
            dense = blocks <= total * 4;
            if (dense) listed = blocks;
        }
        if (dense) {
            for (std::uint32_t i = 0; i < tiles; ++i) g_tile_fill[g_touched[i]] = i;
            g_block_fill.assign(tiles * 8, 0);
            each_block([](std::uint32_t &count, std::uint32_t) { ++count; });
        }
        const std::uint32_t head_words = dense ? tiles * 10 : tiles * 2 + 2;
        const std::uint32_t list_offset = tile_offset + head_words;
        const std::uint32_t list_words = (listed + 1) / 2;
        std::uint32_t *grown = g_arena.grow(head_words + list_words);
        if (list_words) grown[head_words + list_words - 1] = 0;
        auto *halves = reinterpret_cast<unsigned char *>(grown + head_words);
        std::uint32_t cursor = 0;
        if (dense) {
            for (std::uint32_t i = 0; i < tiles; ++i) {
                const std::uint32_t t = g_touched[i];
                std::uint32_t *tile = grown + i * 10;
                tile[0] = (t % static_cast<std::uint32_t>(g_tiles_per_row)) | ((t / static_cast<std::uint32_t>(g_tiles_per_row)) << 16);
                for (std::uint32_t n = 0; n < 8; ++n) {
                    tile[1 + n] = cursor;
                    cursor += std::exchange(g_block_fill[i * 8 + n], cursor);
                }
                tile[9] = cursor;
            }
            each_block([&](std::uint32_t &at, std::uint32_t i) {
                const auto index = static_cast<std::uint16_t>(i);
                std::memcpy(halves + 2u * at++, &index, 2);
            });
        } else {
        for (std::uint32_t i = 0; i < tiles; ++i) {
            const std::uint32_t t = g_touched[i];
            grown[i * 2] = (t % static_cast<std::uint32_t>(g_tiles_per_row)) | ((t / static_cast<std::uint32_t>(g_tiles_per_row)) << 16);
            grown[i * 2 + 1] = cursor;
            g_tile_fill[t] = cursor;
            cursor += g_tile_count[t];
        }
        grown[tiles * 2] = 0;
        grown[tiles * 2 + 1] = cursor;
        for (std::uint32_t i = from; i < to; ++i) {
            const auto index = static_cast<std::uint16_t>(i);
            for (std::uint32_t k = g_span_start[i]; k < g_span_start[i + 1]; ++k) {
                const Span &sp = g_spans[k];
                std::uint32_t t = static_cast<std::uint32_t>(sp.ty * g_tiles_per_row + sp.tx0);
                for (int tx = sp.tx0; tx <= sp.tx1; ++tx, ++t) std::memcpy(halves + 2u * g_tile_fill[t]++, &index, 2);
            }
        }
        }
        for (std::uint32_t t : g_touched) g_tile_count[t] = 0;
        const std::uint32_t param = push_params({tile_offset, prim_offset, setup_offset, tiles, list_offset, snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run,
                                                 b.fpsm, b.fbp, b.fbw, b.zpsm, b.zbp, shared, dense ? 1u : 0u});
        if (from == 0) note_raster(prims, tiles, total, snapshot);
#ifdef PS2_GPU_GL
        if (g_sample_notes || frame_count() == trace_frame()) {
            const std::uint32_t *w = b.setups.data() + b.prims[from * kPrimWords] * kSetupWords;
            variant_of_run(b, from, to); // for its list of setups
            const int own = g_specialise ? variant_index(run.variant, 0) : -1;
            char text[400];
            std::snprintf(text, sizeof text, "%s prims %u kind %u setups %u tiles %u entries %u snap %u box %d,%d-%d,%d fb %X/%u/%X z%d tex %X/%u/%X size %u,%u dec %d flags %X modes %X mask %X", own >= 0 && g_variants[static_cast<std::size_t>(own)].program ? "own" : "GENERAL", to - from, run.variant.kind,
                          static_cast<unsigned>(g_run_setups.size() / kSetupWords), tiles, total, snapshot, b.minx, b.miny, b.maxx, b.maxy, b.fbp, b.fbw, b.fpsm, b.zwrite, w[12], w[13], w[14], w[15] & 255u, w[15] >> 8, w[24] != ~0u, w[0], w[7], w[4]);
            std::string note = text;
            std::uint32_t differ = 0;
            for (std::size_t i = kSetupWords; i < g_run_setups.size(); ++i)
                if (g_run_setups[i] != g_run_setups[i % kSetupWords]) differ |= 1u << (i % kSetupWords);
            std::snprintf(text, sizeof text, " differ %X shared %u listed %u", differ, shared, listed);
            g_trace_notes[g_commands.size()] = note + text;
        }
#endif
        g_commands.push_back({kRaster, std::min(tiles, 1024u), (tiles + 1023) / 1024, param});
#ifdef PS2_GPU_GL
        g_commands.back().setups = window;
        // The program that colours only what shows needs one write mask for all, and frame and depth apart.
        bool fits = true;
        if (g_specialise && replaces(run.variant)) {
            const std::uint32_t mask = b.setups[b.prims[from * kPrimWords] * kSetupWords + 4];
            fits = !shared;
            for (std::uint32_t i = from; fits && i < to; ++i) fits = b.setups[b.prims[i * kPrimWords] * kSetupWords + 4] == mask;
        }
        if (g_specialise && fits) g_commands.back().variant = variant_index(run.variant, total);
#endif
    }
    mark_rendered(pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy));
    stamp_range(region(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy));
    if (b.zwrite) mark_rendered(pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy));
    if (b.zwrite) stamp_range(region(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy));
    b.prims.clear();
    b.setups.clear();
    b.boxes.clear();
    forget_drawn_halves();
    g_batch_reads.clear();
    b.key = ~0ull;
    b.minx = b.miny = 1 << 30;
    b.maxx = b.maxy = -1;
}

void batch_ranges() {
    Batch &b = g_batch;
    if (b.rx0 == b.minx && b.ry0 == b.miny && b.rx1 == b.maxx && b.ry1 == b.maxy) return;
    b.rx0 = b.minx;
    b.ry0 = b.miny;
    b.rx1 = b.maxx;
    b.ry1 = b.maxy;
    b.fb_range = region(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy);
    b.z_range = region(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
}

bool batch_conflict(const Range &r, bool clut) {
    Batch &b = g_batch;
    if (b.prims.empty()) return false;
    batch_ranges();
    if (b.fb_range.overlaps(r.lo, r.hi)) return true;
    if (b.zte && b.z_range.overlaps(r.lo, r.hi)) return true;
    if (!clut)
        for (const Range &t : g_batch_reads)
            if (t.overlaps(r.lo, r.hi)) return true;
    return false;
}

void emit_pre() {
    std::size_t i = 0;
    while (i < g_pre.size()) {
        const bool clut = g_pre[i].clut;
        std::size_t j = i + 1;
        // A chain of palette loads ends where one starts from a palette other than the one just loaded.
        while (j < g_pre.size() && g_pre[j].clut == clut && !(clut && g_pre[j].rec[0] != g_pre[j - 1].rec[1])) {
            bool overlap = false;
            if (!clut)
                for (std::size_t k = i; k < j && !overlap; ++k) overlap = uploads_overlap(g_pre[k], g_pre[j]);
            if (overlap) break;
            ++j;
        }
        const std::uint32_t count = static_cast<std::uint32_t>(j - i);
        const std::uint32_t stride = clut ? 44u : 12u;
        std::uint32_t *records = g_arena.grow(count * stride);
        const std::uint32_t offset = static_cast<std::uint32_t>(records - g_arena.data());
        std::uint32_t total = 0;
        for (std::size_t k = i; k < j; ++k) {
            std::memcpy(records + (k - i) * stride, g_pre[k].rec, sizeof g_pre[k].rec);
            if (!clut) {
                records[(k - i) * 12 + 11] = total;
                total += g_pre[k].rec[7];
            }
        }
        if (clut) {
            std::uint32_t writer[32];
            std::fill(std::begin(writer), std::end(writer), ~0u);
            for (std::uint32_t n = 0; n < count; ++n) {
                const std::uint32_t *rec = g_pre[i + n].rec;
                const std::uint32_t blocks = rec[6] ? 16u : 1u, from = rec[4] ? rec[5] : rec[6] ? 0u : rec[5] & 15u;
                for (std::uint32_t k = 0; k < blocks; ++k) writer[(from + k) & 31u] = n;
                std::memcpy(records + n * stride + 12, writer, sizeof writer);
            }
            g_commands.push_back({kLoadClut, count, 1, push_params({offset})});
        }
        else dispatch_linear(kUpload, total, push_params({offset, count, total}));
        i = j;
    }
    g_pre.clear();
}

void emit_all() {
    emit_pre();
    flush_batch();
}

void queue_pre(const PreOp &op) {
    if (batch_conflict(op.range, op.clut)) emit_all();
    g_pre.push_back(op);
}

#ifdef PS2_GPU_GL
void submit();
#else
void submit(WGPUTextureView present_view);
#endif

std::uint64_t queue_upload(const std::uint8_t *bytes, std::size_t size, std::uint32_t lead_bits) {
    Image &im = g_image;
    const std::uint64_t bits = static_cast<std::uint64_t>(size) * 8;
    if (bits <= lead_bits) return 0;
    const std::uint32_t pixels = static_cast<std::uint32_t>(std::min<std::uint64_t>((bits - lead_bits) / im.bpp, im.total - im.done));
    if (!pixels) return 0;
    const std::uint64_t used = lead_bits + static_cast<std::uint64_t>(pixels) * im.bpp;
    PreOp op;
    const auto n = static_cast<std::size_t>((used + 7) / 8);
    std::uint32_t offset = 0, source = 0;
    if (n >= kCacheMinBytes) {
        const std::uint64_t key = content_key(bytes, n);
        bool cached = cache_find(key, bytes, n, offset);
        if (!cached && ++g_cache_seen[key] >= 2) {
            cached = cache_insert(key, bytes, n, offset);
            // The ring cannot evict its oldest entry while the pending submit reads it. A texture drawn every frame
            // is read again before the next insert, so without a submit here the cache would take nothing new
            // once it wraps, and every upload from then on goes through the per-submit buffer.
            if (!cached && !g_cache_ring.empty() && g_cache_ring.front().used == g_serial) {
                emit_all();
                
#ifdef PS2_GPU_GL
        submit();
#else
        submit(nullptr);
#endif

                cached = cache_insert(key, bytes, n, offset);
            }
        }
        if (cached) source = 0x80000000u;
        if (cached) im.content = mixed(im.content, g_cache_id);
        else im.known = false;
        if (g_cache_seen.size() > 65536) g_cache_seen.clear();
    }
    if (n < kCacheMinBytes) {
        std::uint64_t h = n;
        for (std::size_t i = 0; i < n; i += 8) {
            std::uint64_t v = 0;
            std::memcpy(&v, bytes + i, std::min<std::size_t>(8, n - i));
            h = mixed(h, v);
        }
        im.content = mixed(im.content, h);
    }
    im.content = mixed(im.content, (static_cast<std::uint64_t>(pixels) << 32) | lead_bits);
    if (!source) offset = arena_append(bytes, n);
    const std::uint32_t rec[11] = {im.dbp, im.dbw, im.dpsm, im.dsax, im.dsay, im.rrw, im.done, pixels, offset, lead_bits, im.bpp | source};
    std::memcpy(op.rec, rec, sizeof rec);
    const std::uint32_t first = im.done / im.rrw, last = (im.done + pixels - 1) / im.rrw;
    op.range = region(im.dbp, im.dbw, im.dpsm, static_cast<int>(im.dsax), static_cast<int>(im.dsay + first), static_cast<int>(im.dsax + im.rrw - 1),
                      static_cast<int>(im.dsay + last));
    op.x0 = im.dsax;
    op.x1 = im.dsax + im.rrw - 1;
    op.y0 = im.dsay + first;
    op.y1 = im.dsay + last;
    op.image = im.id;
    queue_pre(op);
    stamp_range(op.range);
    im.done += pixels;
    return used;
}

void finish_image_if_done() {
    Image &im = g_image;
    if (im.done < im.total) return;
    im.active = false;
    im.pending.clear();
    const std::uint32_t psm = im.dpsm;
    if (psm != PSMCT32 && psm != PSMCT16 && psm != PSMCT16S && psm != PSMT8 && psm != PSMT4 && psm != PSMZ32 && psm != PSMZ16 && psm != PSMZ16S) return;
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    const std::uint32_t per_row = std::max<std::uint32_t>(1, im.dbw * 64 / pw), rows = im.rrw ? im.total / im.rrw : 0;
    if (im.known) {
        // Blocks the image fills completely; the rest keep the one-off stamp of their piece.
        std::uint32_t bw, bh;
        block_size(psm, bw, bh);
        const std::uint64_t h = mixed(mixed(im.content, psm), im.rrw | (static_cast<std::uint64_t>(im.total) << 16));
        std::uint32_t lo = kStampBlocks, hi = 0;
        ++g_stamp_writes;
        for (std::uint32_t y = (im.dsay + bh - 1) / bh * bh; y + bh <= im.dsay + rows && y + bh <= 2048; y += bh)
            for (std::uint32_t x = (im.dsax + bw - 1) / bw * bw; x + bw <= im.dsax + im.rrw && x + bw <= 2048; x += bw) {
                const std::uint32_t at = block_at(psm, im.dbp, im.dbw, x, y);
                g_stamps[at] = mixed(h, ((x - im.dsax) << 16) | (y - im.dsay));
                g_page_written[at / 32] = g_stamp_writes;
                lo = std::min(lo, at);
                hi = std::max(hi, at + 1);
            }
        stamps_used(lo, hi);
    }
    for (std::uint32_t py = (im.dsay + ph - 1) / ph; py < (im.dsay + rows) / ph; ++py)
        for (std::uint32_t px = (im.dsax + pw - 1) / pw; px < (im.dsax + im.rrw) / pw; ++px)
            g_rendered[((im.dbp * 256 + (px + py * per_row) * 8192) >> 13) & 511u] = false;
}

void flush_image() {
    Image &im = g_image;
    if (!im.active || im.pending.empty()) return;
    const std::uint64_t used = queue_upload(im.pending.data(), im.pending.size(), im.lead_bits);
    if (!used) return;
    im.pending.erase(im.pending.begin(), im.pending.begin() + static_cast<std::ptrdiff_t>(used / 8));
    im.lead_bits = static_cast<std::uint32_t>(used % 8);
    finish_image_if_done();
}

void flush_all() {
    flush_image();
    emit_all();
}

#ifndef PS2_GPU_GL
void on_error(WGPUDevice const *, WGPUErrorType type, WGPUStringView message, void *, void *) {
    std::fprintf(stderr, "[gpu] error %d: %.*s\n", static_cast<int>(type), static_cast<int>(message.length == WGPU_STRLEN ? std::strlen(message.data) : message.length), message.data);
}
#endif

void pump() {
#ifdef __EMSCRIPTEN__
    browser_yield();
    wgpuInstanceProcessEvents(g_instance);
#else
    if (g_device) wgpuDevicePoll(g_device, true, nullptr);
    else wgpuInstanceProcessEvents(g_instance);
#endif
}

void wait_until(const bool &flag) {
    while (!flag) pump();
}

WGPUBuffer make_buffer(std::uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = size;
    d.usage = usage;
    return wgpuDeviceCreateBuffer(g_device, &d);
}

#ifdef PS2_GPU_GL
constexpr bool g_group = true;
void rebuild_group() {}
void bind_buffers() {
    const WGPUBuffer buffers[7] = {g_vram, g_tables, g_data, g_clut, g_scratch, g_cache, g_decoded};
    for (gl::Uint i = 0; i < 7; ++i)
        if (i != 1) gl::BindBufferBase(gl::kStorage, i, buffers[i]->id);
    gl::BindBufferRange(gl::kUniform, 1, g_setups->id, 0, kSetupWindow);
    gl::BindBufferBase(gl::kUniform, 2, g_tables->id);
    gl::BindBufferBase(gl::kUniform, 3, g_tables_b->id);
}
#else
void rebuild_group() {
    if (g_group) wgpuBindGroupRelease(g_group);
    WGPUBindGroupEntry e[8] = {};
    WGPUBuffer buffers[8] = {g_vram, g_tables, g_params, g_data, g_clut, g_scratch, g_cache, g_decoded};
    for (int i = 0; i < 8; ++i) {
        e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[i].binding = static_cast<std::uint32_t>(i);
        e[i].buffer = buffers[i];
        e[i].size = i == 2 ? kParamStride : WGPU_WHOLE_SIZE;
    }
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = g_layout;
    d.entryCount = 8;
    d.entries = e;
    g_group = wgpuDeviceCreateBindGroup(g_device, &d);
}
#endif

void ensure_capacity() {
    bool changed = false;
    const std::uint64_t data_bytes = std::max<std::uint64_t>(g_arena.size() * 4, 16);
    if (data_bytes > g_data_size) {
        if (g_data) wgpuBufferRelease(g_data);
        g_data_size = std::max<std::uint64_t>(g_data_size * 2, (data_bytes + (4u << 20) - 1) & ~((4ull << 20) - 1));
        g_data = make_buffer(g_data_size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        changed = true;
    }
    const std::uint64_t param_bytes = std::max<std::uint64_t>(g_param_records.size(), 1) * kParamStride;
    if (param_bytes > g_params_size) {
        if (g_params) wgpuBufferRelease(g_params);
        g_params_size = std::max<std::uint64_t>(g_params_size * 2, std::max<std::uint64_t>(param_bytes, 64 * 1024));
        g_params = make_buffer(g_params_size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        changed = true;
    }
#ifdef PS2_GPU_GL
    const std::uint64_t setup_bytes = g_setup_words.size() * 4 + kSetupWindow;
    if (setup_bytes > g_setups_size) {
        if (g_setups) wgpuBufferRelease(g_setups);
        g_setups_size = std::max<std::uint64_t>(g_setups_size * 2, std::max<std::uint64_t>(setup_bytes, 512 * 1024));
        g_setups = make_buffer(g_setups_size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
#endif
    if (changed || !g_group) rebuild_group();
}

#ifndef PS2_GPU_GL
void profile_submit() {
    constexpr std::uint32_t kMax = 2048;
    if (!g_profile_queries) {
        WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        qd.type = WGPUQueryType_Timestamp;
        qd.count = kMax * 2;
        g_profile_queries = wgpuDeviceCreateQuerySet(g_device, &qd);
        g_profile_resolve = make_buffer(kMax * 16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
        g_profile_read = make_buffer(kMax * 16, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }
    ensure_capacity();
    wgpuQueueWriteBuffer(g_queue, g_data, 0, g_arena.data(), g_arena.size() * 4);
    wgpuQueueWriteBuffer(g_queue, g_params, 0, g_param_records.data(), g_param_records.size() * kParamStride);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    const std::uint32_t n = static_cast<std::uint32_t>(std::min<std::size_t>(g_commands.size(), kMax));
    for (std::uint32_t i = 0; i < g_commands.size(); ++i) {
        const Command &c = g_commands[i];
        WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
        writes.querySet = g_profile_queries;
        writes.beginningOfPassWriteIndex = i * 2;
        writes.endOfPassWriteIndex = i * 2 + 1;
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        if (i < n) cd.timestampWrites = &writes;
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(pass, g_pipelines[c.pipeline]);
        const std::uint32_t offset = c.param * kParamStride;
        wgpuComputePassEncoderSetBindGroup(pass, 0, g_group, 1, &offset);
        wgpuComputePassEncoderDispatchWorkgroups(pass, c.x, c.y, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    if (n) {
        wgpuCommandEncoderResolveQuerySet(enc, g_profile_queries, 0, n * 2, g_profile_resolve, 0);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_profile_resolve, 0, g_profile_read, 0, n * 16);
    }
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    if (n) {
        bool done = false;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus, WGPUStringView, void *flag, void *) { *static_cast<bool *>(flag) = true; };
        cb.userdata1 = &done;
        wgpuBufferMapAsync(g_profile_read, WGPUMapMode_Read, 0, n * 16, cb);
        wait_until(done);
        const auto *t = static_cast<const std::uint64_t *>(wgpuBufferGetConstMappedRange(g_profile_read, 0, n * 16));
        std::size_t info = 0;
        for (std::uint32_t i = 0; t && i < n; ++i) {
            while (info < g_command_info.size() && g_command_info[info].index < i) ++info;
            std::fprintf(g_profile_out, "%llu %u %s %llu %u %u", static_cast<unsigned long long>(frame_count()), i, kEntryPoints[g_commands[i].pipeline],
                         static_cast<unsigned long long>(t[i * 2 + 1] > t[i * 2] ? t[i * 2 + 1] - t[i * 2] : 0), g_commands[i].x, g_commands[i].y);
            if (info < g_command_info.size() && g_command_info[info].index == i)
                for (std::uint32_t v : g_command_info[info].values) std::fprintf(g_profile_out, " %u", v);
            std::fprintf(g_profile_out, "\n");
        }
        wgpuBufferUnmap(g_profile_read);
    }
    g_commands.clear();
    g_command_info.clear();
    ++g_serial;
    g_param_records.clear();
    g_arena.clear();
#ifdef PS2_GPU_GL
    g_setup_words.clear();
#endif
    g_clut_loads = 0;
    g_clut_at.clear();
}
#endif

// Browsers copy writes above about 1 MiB through a slower path, so large uploads go in pieces.
#ifdef PS2_GPU_GL
std::uint32_t micros_since(std::chrono::steady_clock::time_point from) {
    return static_cast<std::uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - from).count());
}

// Lets the GPU run at most this many submits behind.
constexpr std::size_t kInFlight = 2;
std::deque<void *> g_fences;

void limit_queue() {
    g_fences.push_back(gl::FenceSync(0x9117, 0));
    gl::Flush();
    if (g_fences.size() <= kInFlight) return;
    const auto start = std::chrono::steady_clock::now();
    g_gl_stats.stage = "waiting for the GPU";
    gl::Enum state;
    int tries = 0;
    while ((state = gl::ClientWaitSync(g_fences.front(), 1, 1000000000ull)) == 0x911B)
        if (++tries == 5) std::fprintf(stderr, "[gpu] submit %u is still running after 5 s\n", g_gl_stats.submits.load());
    if (state == 0x911D) std::fprintf(stderr, "[gpu] waiting failed, GL error 0x%X\n", gl::GetError());
    gl::DeleteSync(g_fences.front());
    g_fences.pop_front();
    g_gl_stats.wait_us += micros_since(start);
}

// PS2_GL_PROFILE=<first frame>: GPU time by kind of command, printed by stats().
struct GlProfile {
    void (*gen)(int, gl::Uint *) = nullptr;
    void (*begin)(gl::Enum, gl::Uint) = nullptr;
    void (*end)(gl::Enum) = nullptr;
    void (*result)(gl::Uint, gl::Enum, std::uint64_t *) = nullptr;
    std::uint64_t from = ~0ull, first = 0, last = 0;
    bool ready = false, open = false;
    std::chrono::steady_clock::time_point sampled{};
    double ms[kPipelines] = {};
    std::uint64_t commands[kPipelines] = {}, groups[kPipelines] = {};
    std::vector<gl::Uint> queries;
    std::vector<int> kinds;
} g_gl_profile;

void start_profile() {
    const char *from = std::getenv("PS2_GL_PROFILE");
    GlProfile &p = g_gl_profile;
    p.gen = reinterpret_cast<decltype(p.gen)>(g_gl_host.proc("glGenQueries"));
    p.begin = reinterpret_cast<decltype(p.begin)>(g_gl_host.proc("glBeginQuery"));
    p.end = reinterpret_cast<decltype(p.end)>(g_gl_host.proc("glEndQuery"));
    p.result = reinterpret_cast<decltype(p.result)>(g_gl_host.proc("glGetQueryObjectui64v"));
    p.ready = p.gen && p.begin && p.end && p.result;
    if (p.ready && from) p.from = std::strtoull(from, nullptr, 10);
}

void profile_pause() {
    if (g_gl_profile.open) g_gl_profile.end(0x88BF);
    g_gl_profile.open = false;
}

void profile_switch(int kind) {
    GlProfile &p = g_gl_profile;
    profile_pause();
    if (kind < 0) {
        std::vector<std::pair<std::uint64_t, std::size_t>> order;
        for (std::size_t i = 0; i < p.kinds.size(); ++i) {
            std::uint64_t ns = 0;
            p.result(p.queries[i], 0x8866, &ns);
            if (g_sample_notes) order.push_back({ns, i});
            else if (!g_trace_notes.empty()) std::fprintf(stderr, "[trace] %.4f %s %s\n", static_cast<double>(ns) / 1e6, kEntryPoints[p.kinds[i]], g_trace_notes[i].c_str());
            p.ms[p.kinds[i]] += static_cast<double>(ns) / 1e6;
        }
        std::sort(order.rbegin(), order.rend());
        for (std::size_t i = 0; i < std::min<std::size_t>(order.size(), 40); ++i)
            std::fprintf(stderr, "[gpu-top] %.2f %s %s\n", static_cast<double>(order[i].first) / 1e6, kEntryPoints[p.kinds[order[i].second]], g_trace_notes[order[i].second].c_str());
        p.kinds.clear();
        return;
    }
    if (p.kinds.size() == p.queries.size()) {
        p.queries.push_back(0);
        p.gen(1, &p.queries.back());
    }
    p.begin(0x88BF, p.queries[p.kinds.size()]);
    p.open = true;
    p.kinds.push_back(kind);
}

std::string shader_head(int entry) {
    return "#version 430 core\n#define PS2_SCALE " + std::to_string(g_scale) + "u\n#define PS2_HALVES " + (g_halves ? "1u" : "0u") + "\n#define ENTRY_" + kEntryPoints[entry] + "\n" + (std::getenv("PS2_GL_EMULATE") ? std::string("#define PS2_EMULATE ") + std::getenv("PS2_GL_EMULATE") + "\n" : std::string());
}

// Building a program takes the console a while, so one is built per submit, and only for draws that keep coming back.
// The list is kept in a file, so the next start builds them during the logos.
void build_variant() {
    static const std::uint32_t kWorthIt = std::getenv("PS2_GL_WORTH") ? static_cast<std::uint32_t>(std::atoi(std::getenv("PS2_GL_WORTH"))) : 100000u; // primitives times tiles
    VariantProgram *best = nullptr;
    for (VariantProgram &v : g_variants)
        if (!v.program && !v.failed && (v.wanted || v.used >= kWorthIt) && (!best || v.wanted > best->wanted || (v.wanted == best->wanted && v.used > best->used))) best = &v;
    // The opening's list goes faster with the console's CPU clock raised; its GPU has little to do meanwhile.
    static bool boosted = false;
    const bool boost = best && best->wanted;
    if (boost != boosted && g_gl_host.boost) g_gl_host.boost(boost);
    boosted = boost;
    if (!best) return;
    // During play, building may take a quarter of the time at most; the general program draws meanwhile.
    static std::chrono::steady_clock::time_point next{};
    const auto start = std::chrono::steady_clock::now();
    if (!best->wanted && start < next) return;
    const Variant &k = best->key;
    char text[600];
    std::snprintf(text, sizeof text,
                  "#define K_FLAGS_MASK %uu\n#define K_FLAGS %uu\n#define K_MODES_MASK %uu\n#define K_MODES %uu\n#define K_FPSM %uu\n#define K_ZPSM %uu\n",
                  k.flags_mask, k.flags, k.modes_mask, k.modes, k.fpsm, k.zpsm);
    std::string head = shader_head(kRaster) + text;
    if (k.tpsm != 0xFF) head += "#define K_TPSM " + std::to_string(k.tpsm) + "u\n";
    if (k.decoded < 2) head += k.decoded ? "#define K_DECODED true\n" : "#define K_DECODED false\n";
    if (k.kind < 4) head += "#define K_KIND " + std::to_string(k.kind) + "u\n";
    if (replaces(k)) head += "#define PS2_DEFER 1u\n";
    best->program = gl::program("raster variant", head.c_str(), kGsShader);
    best->failed = !best->program;
    g_variants_ms += micros_since(start) / 1000.0;
    next = std::chrono::steady_clock::now() + 3 * (std::chrono::steady_clock::now() - start);
    if (best->failed) return;
    ++g_variants_built;
    if (g_variants_built % 8 == 0) std::fprintf(stderr, "[gpu] %u raster shaders built, %.0f ms in all\n", g_variants_built, g_variants_ms);
    if (!best->wanted && !g_gl_host.shader_list.empty())
        if (std::FILE *f = std::fopen(g_gl_host.shader_list.c_str(), "a")) {
            std::fprintf(f, "%X %X %X %X %X %X %X %X %X\n", k.flags_mask, k.flags, k.modes_mask, k.modes, k.fpsm, k.zpsm, k.tpsm, k.decoded, k.kind);
            std::fclose(f);
        }
}

// Raster shaders the opening scenes are known to need: lines of a shaders.txt.
const std::uint32_t kKnownVariants[][9] = {
#include "known_shaders.inc"
};

void read_variants() {
    if (const char *on = std::getenv("PS2_GL_SPECIALISE")) g_specialise = std::atoi(on) != 0;
    if (const char *list = std::getenv("PS2_SHADER_LIST")) g_gl_host.shader_list = list;
    if (!g_specialise || g_gl_host.shader_list.empty()) return;
    for (const auto &known : kKnownVariants) {
        Variant k;
        std::memcpy(&k, known, sizeof k);
        const int i = variant_index(k, 0);
        if (i >= 0) g_variants[static_cast<std::size_t>(i)].wanted = true;
    }
    std::FILE *f = std::fopen(g_gl_host.shader_list.c_str(), "r");
    if (!f) return;
    Variant k;
    while (g_variants.size() < 128 && std::fscanf(f, "%x %x %x %x %x %x %x %x %x", &k.flags_mask, &k.flags, &k.modes_mask, &k.modes, &k.fpsm, &k.zpsm, &k.tpsm, &k.decoded, &k.kind) == 9) {
        const int i = variant_index(k, 0);
        if (i >= 0) g_variants[static_cast<std::size_t>(i)].wanted = true;
    }
    std::fclose(f);
}

void submit() {
    if (g_commands.empty()) return;
    // Shown on screen, one busy submit in five seconds is timed for the log.
    const bool sample = g_gl_profile.ready && g_sample_notes && g_commands.size() > 50 && g_commands.size() < 600;
    if (sample) {
        std::fill(std::begin(g_gl_profile.ms), std::end(g_gl_profile.ms), 0.0);
        std::fill(std::begin(g_gl_profile.commands), std::end(g_gl_profile.commands), 0u);
        std::fill(std::begin(g_gl_profile.groups), std::end(g_gl_profile.groups), 0u);
    }
    if (g_sample_notes && !sample) g_trace_notes.clear();
    const bool traced = !g_trace_notes.empty() && g_gl_profile.ready;
    const bool profiled = sample || traced || frame_count() >= g_gl_profile.from;
    if (profiled && !sample) {
        if (!g_gl_profile.first) g_gl_profile.first = frame_count();
        g_gl_profile.last = frame_count();
    }
    const auto start = std::chrono::steady_clock::now();
    g_gl_stats.stage = "sending data";
    ensure_capacity();
    gl_stream(g_data, g_arena.data(), g_arena.size() * 4);
    gl_stream(g_params, g_param_records.data(), g_param_records.size() * kParamStride);
    gl_stream(g_setups, g_setup_words.data(), g_setup_words.size() * 4);
    bind_buffers();
    g_gl_stats.stage = "building a shader";
    build_variant();
    Pipeline current = kPipelines;
    gl::Uint bound = 0;
    ++g_submits;
    g_gl_stats.stage = "sending commands";
    // One long command list can trip the Switch's GPU timeout, so it goes out in pieces.
    constexpr std::size_t kPiece = 64;
    for (std::size_t i = 0; i < g_commands.size(); ++i) {
        const Command &c = g_commands[i];
        ++g_dispatches[c.pipeline];
        if (profiled) {
            if (c.pipeline != current || traced) profile_switch(c.pipeline);
            ++g_gl_profile.commands[c.pipeline];
            g_gl_profile.groups[c.pipeline] += static_cast<std::uint64_t>(c.x) * c.y;
        }
        gl::Uint program = g_programs[c.pipeline];
        if (c.variant >= 0 && g_variants[static_cast<std::size_t>(c.variant)].program) program = g_variants[static_cast<std::size_t>(c.variant)].program;
        if (program != bound) gl::UseProgram(bound = program);
        current = c.pipeline;
        if (c.setups >= 0) gl::BindBufferRange(gl::kUniform, 1, g_setups->id, static_cast<gl::Ptr>(c.setups) * 256, kSetupWindow);
        gl::BindBufferRange(gl::kUniform, 0, g_params->id, static_cast<gl::Ptr>(c.param) * kParamStride, kParamStride);
        gl::DispatchCompute(c.x, c.y, 1);
        // Decodes only read VRAM and write apart from each other, so a run of them needs one barrier at its end.
        if (c.pipeline != kDecode || i + 1 == g_commands.size() || g_commands[i + 1].pipeline != kDecode) gl::MemoryBarrier(gl::kStorageBarrier);
        if (i % kPiece == kPiece - 1) {
            // A timer left running would count the wait between two pieces as drawing.
            if (profiled) profile_pause(), current = kPipelines;
            gl::Flush();
        }
    }
    gl::MemoryBarrier(gl::kAfterShaders);
    if (profiled) {
        g_gl_stats.stage = "reading GPU timers";
        profile_switch(-1);
        g_trace_notes.clear();
    }
    if (!sample && g_gl_profile.ready && g_gl_host.swap && std::chrono::steady_clock::now() - g_gl_profile.sampled > std::chrono::seconds(5)) g_sample_notes = true;
    if (sample) {
        g_sample_notes = false;
        const GlProfile &p = g_gl_profile;
        char line[400];
        int n = std::snprintf(line, sizeof line, "[gpu-time] one submit:");
        for (int i = 0; i < kPipelines; ++i)
            if (p.commands[i]) n += std::snprintf(line + n, sizeof line - static_cast<std::size_t>(n), " %s %.2f ms/%u/%u", kEntryPoints[i], p.ms[i], static_cast<unsigned>(p.commands[i]), static_cast<unsigned>(p.groups[i]));
        std::fprintf(stderr, "%s\n", line);
        g_gl_profile.sampled = std::chrono::steady_clock::now();
    }
    ++g_gl_stats.submits;
    g_gl_stats.dispatches += static_cast<std::uint32_t>(g_commands.size());
    g_gl_stats.submit_us += micros_since(start);
    limit_queue();
    if (const gl::Enum error = gl::GetError()) {
        static int reports = 0;
        if (reports++ < 10) std::fprintf(stderr, "[gpu] GL error 0x%X in submit %u\n", error, g_gl_stats.submits.load());
    }
    g_gl_stats.stage = "idle";
    wgpuDevicePoll(g_device, false, nullptr);
#else
void submit(WGPUTextureView present_view = nullptr) {
    if (g_commands.empty() && !present_view) return;
    if (g_profile_out && !present_view && g_timestamps && frame_count() >= g_profile_from && frame_count() < g_profile_to) {
        profile_submit();
        return;
    }
    ensure_capacity();
    wgpuQueueWriteBuffer(g_queue, g_data, 0, g_arena.data(), g_arena.size() * 4);
    wgpuQueueWriteBuffer(g_queue, g_params, 0, g_param_records.data(), g_param_records.size() * kParamStride);
    if (g_query_ready) {
        const void *mapped = wgpuBufferGetConstMappedRange(g_query_read, 0, 16);
        if (mapped) {
            std::uint64_t t[2];
            std::memcpy(t, mapped, sizeof t);
            if (t[1] > t[0]) {
                g_measured_ns += t[1] - t[0];
                ++g_measured;
            }
        }
        wgpuBufferUnmap(g_query_read);
        g_query_ready = g_query_pending = false;
    }
    const bool measure = g_timestamps && !g_query_pending;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
    writes.querySet = g_queries;
    writes.beginningOfPassWriteIndex = 0;
    writes.endOfPassWriteIndex = 1;
    WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    if (measure) cd.timestampWrites = &writes;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &cd);
    Pipeline current = kPipelines;
    ++g_submits;
    ++g_total_passes;
    for (const Command &c : g_commands) {
        ++g_dispatches[c.pipeline];
        if (c.pipeline != current) {
            wgpuComputePassEncoderSetPipeline(pass, g_pipelines[c.pipeline]);
            current = c.pipeline;
        }
        const std::uint32_t offset = c.param * kParamStride;
        wgpuComputePassEncoderSetBindGroup(pass, 0, g_group, 1, &offset);
        wgpuComputePassEncoderDispatchWorkgroups(pass, c.x, c.y, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    if (measure) {
        wgpuCommandEncoderResolveQuerySet(enc, g_queries, 0, 2, g_query_resolve, 0);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_query_resolve, 0, g_query_read, 0, 16);
    }
    if (present_view) {
        WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        color.view = present_view;
        color.loadOp = WGPULoadOp_Clear;
        color.storeOp = WGPUStoreOp_Store;
        color.clearValue = WGPUColor{0.0, 0.0, 0.0, 1.0};
        WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rd.colorAttachmentCount = 1;
        rd.colorAttachments = &color;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rd);
        const float w = static_cast<float>(g_surface_width), h = static_cast<float>(g_surface_height);
        const float aspect = g_options.widescreen ? 16.0f / 9.0f : 4.0f / 3.0f;
        const float vw = std::min(w, h * aspect), vh = vw / aspect;
        wgpuRenderPassEncoderSetViewport(rp, (w - vw) * 0.5f, (h - vh) * 0.5f, vw, vh, 0.0f, 1.0f);
        wgpuRenderPassEncoderSetPipeline(rp, g_blit);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, g_blit_group, 0, nullptr);
        wgpuRenderPassEncoderDraw(rp, 3, 1, 0, 0);
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    if (measure) {
        g_query_pending = true;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *, void *) {
            if (status == WGPUMapAsyncStatus_Success) g_query_ready = true;
            else g_query_pending = false;
        };
        wgpuBufferMapAsync(g_query_read, WGPUMapMode_Read, 0, 16, cb);
    }
#ifdef __EMSCRIPTEN__
    wgpuInstanceProcessEvents(g_instance);
#else
    wgpuDevicePoll(g_device, false, nullptr);
#endif
#endif
    g_commands.clear();
    g_command_info.clear();
    ++g_serial;
    g_param_records.clear();
    g_arena.clear();
#ifdef PS2_GPU_GL
    g_setup_words.clear();
#endif
    g_clut_loads = 0;
    g_clut_at.clear();
}

void read_back(WGPUBuffer source, std::uint64_t bytes, void *out, std::uint64_t offset = 0) {
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(enc, source, offset, g_readback, 0, bytes);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    bool done = false;
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *flag, void *) {
        if (status != WGPUMapAsyncStatus_Success) std::fprintf(stderr, "[gpu] map failed %d\n", static_cast<int>(status));
        *static_cast<bool *>(flag) = true;
    };
    cb.userdata1 = &done;
    wgpuBufferMapAsync(g_readback, WGPUMapMode_Read, 0, bytes, cb);
    wait_until(done);
    const void *mapped = wgpuBufferGetConstMappedRange(g_readback, 0, bytes);
    if (mapped) std::memcpy(out, mapped, bytes);
    wgpuBufferUnmap(g_readback);
}

std::uint32_t make_setup(const State &st, std::uint64_t attr, std::uint32_t *w) {
    const Context &c = st.ctx[(attr >> 9) & 1u];
    std::uint32_t flags = 0;
    if (attr & 0x8u) flags |= 1u;
    if (attr & 0x10u) flags |= 2u;
    if (attr & 0x20u) flags |= 4u;
    if (attr & 0x40u) flags |= 8u;
    if (attr & 0x100u) flags |= 16u;
    if ((c.zbuf >> 32) & 1u) flags |= 32u;
    // A test that always passes (also: alpha >= 0) is no test.
    const std::uint32_t atst = static_cast<std::uint32_t>(c.test >> 1) & 7u, aref = static_cast<std::uint32_t>(c.test >> 4) & 0xFFu;
    if ((c.test & 1u) && atst != 1u && !(atst == 5u && aref == 0u)) flags |= 64u;
    if ((c.test >> 14) & 1u) flags |= 128u;
    if ((c.test >> 15) & 1u) flags |= 256u;
    if ((c.test >> 16) & 1u) flags |= 512u;
    if (st.pabe & 1u) flags |= 1024u;
    if (st.colclamp & 1u) flags |= 2048u;
    if (c.fba & 1u) flags |= 4096u;
    if ((c.tex0 >> 34) & 1u) flags |= 8192u;
    if ((c.tex1 >> 5) & 1u) flags |= 16384u;
    if ((st.texa >> 15) & 1u) flags |= 32768u;
    const std::uint32_t zpsm = 0x30u | (static_cast<std::uint32_t>(c.zbuf >> 24) & 0xFu);
    w[0] = flags;
    w[1] = (static_cast<std::uint32_t>(c.frame) & 0x1FFu) * 32u;
    w[2] = static_cast<std::uint32_t>(c.frame >> 16) & 0x3Fu;
    w[3] = static_cast<std::uint32_t>(c.frame >> 24) & 0x3Fu;
    w[4] = static_cast<std::uint32_t>(c.frame >> 32);
    w[5] = (static_cast<std::uint32_t>(c.zbuf) & 0x1FFu) * 32u;
    w[6] = zpsm;
    w[7] = (static_cast<std::uint32_t>(c.test >> 1) & 7u) | ((static_cast<std::uint32_t>(c.test >> 12) & 3u) << 4) |
           ((static_cast<std::uint32_t>(c.test >> 17) & 3u) << 8) | ((static_cast<std::uint32_t>(c.alpha) & 0xFFu) << 12) |
           ((static_cast<std::uint32_t>(c.tex0 >> 35) & 3u) << 20) | ((static_cast<std::uint32_t>(c.clamp) & 0xFu) << 24) |
           ((static_cast<std::uint32_t>(st.scanmsk) & 3u) << 28);
    w[8] = static_cast<std::uint32_t>(c.test >> 4) & 0xFFu;
    w[9] = static_cast<std::uint32_t>(c.alpha >> 32) & 0xFFu;
    w[10] = (static_cast<std::uint32_t>(c.scissor) & 0x7FFu) | ((static_cast<std::uint32_t>(c.scissor >> 16) & 0x7FFu) << 16);
    w[11] = (static_cast<std::uint32_t>(c.scissor >> 32) & 0x7FFu) | ((static_cast<std::uint32_t>(c.scissor >> 48) & 0x7FFu) << 16);
    w[12] = static_cast<std::uint32_t>(c.tex0) & 0x3FFFu;
    w[13] = static_cast<std::uint32_t>(c.tex0 >> 14) & 0x3Fu;
    w[14] = static_cast<std::uint32_t>(c.tex0 >> 20) & 0x3Fu;
    w[15] = std::min<std::uint32_t>(static_cast<std::uint32_t>(c.tex0 >> 26) & 0xFu, 10u) | (std::min<std::uint32_t>(static_cast<std::uint32_t>(c.tex0 >> 30) & 0xFu, 10u) << 8);
    w[16] = static_cast<std::uint32_t>(c.tex0 >> 51) & 0xFu;
    w[17] = static_cast<std::uint32_t>(c.tex0 >> 56) & 0x1Fu;
    w[18] = (static_cast<std::uint32_t>(c.clamp >> 4) & 0x3FFu) | ((static_cast<std::uint32_t>(c.clamp >> 14) & 0x3FFu) << 16);
    w[19] = (static_cast<std::uint32_t>(c.clamp >> 24) & 0x3FFu) | ((static_cast<std::uint32_t>(c.clamp >> 34) & 0x3FFu) << 16);
    w[20] = (static_cast<std::uint32_t>(st.texa) & 0xFFu) | ((static_cast<std::uint32_t>(st.texa >> 32) & 0xFFu) << 8);
    w[21] = static_cast<std::uint32_t>(st.fogcol) & 0xFFFFFFu;
    w[22] = g_clut_slot;
    w[23] = z_max(zpsm);
    w[24] = 0xFFFFFFFFu;
    // Registers a draw does not use still change between draws; cleared, such draws share one setup.
    if (!(flags & 2u)) {
        for (int i = 12; i <= 20; ++i) w[i] = 0;
        w[22] = 0;
        w[7] &= 0x300FFFFFu; // texture function and wrap modes
    }
    return flags;
}

bool texel_rect(const std::uint32_t *setup, const Vertex *v, int count, std::uint32_t prim, bool fst, int rect[4]) {
    const int tw = 1 << (setup[15] & 0xFFu), th = 1 << (setup[15] >> 8);
    float u0 = 1e30f, v0 = 1e30f, u1 = -1e30f, v1 = -1e30f;
    for (int i = 0; i < count; ++i) {
        float u, t;
        if (fst) {
            u = static_cast<float>(v[i].u) / 16.0f;
            t = static_cast<float>(v[i].v) / 16.0f;
        } else {
            const float q = prim == 6 ? v[count - 1].q : v[i].q;
            if (!(q > 0.0f) || !(v[0].q > 0.0f) || !(v[count - 1].q > 0.0f)) return false;
            u = v[i].s / q * static_cast<float>(tw);
            t = v[i].t / q * static_cast<float>(th);
        }
        if (!std::isfinite(u) || !std::isfinite(t)) return false;
        u0 = std::min(u0, u);
        u1 = std::max(u1, u);
        v0 = std::min(v0, t);
        v1 = std::max(v1, t);
    }
    const bool exact = prim == 6 && fst && !(setup[0] & 16384u);
    const auto axis = [&](std::uint32_t mode, float lo, float hi, int size, std::uint32_t clamp, int &a, int &b) {
        a = static_cast<int>(std::floor(lo)) - (exact ? 0 : 1);
        b = exact ? std::max(a, static_cast<int>(std::floor(hi))) : static_cast<int>(std::ceil(hi)) + 1;
        switch (mode) {
        case 0:
            if (a < 0 || b >= size) {
                a = 0;
                b = size - 1;
            }
            return true;
        case 1:
            a = std::clamp(a, 0, size - 1);
            b = std::clamp(b, 0, size - 1);
            return true;
        case 2: {
            const int minv = static_cast<int>(clamp & 0x3FFu), maxv = static_cast<int>(clamp >> 16);
            a = std::clamp(a, minv, std::max(minv, maxv));
            b = std::clamp(b, minv, std::max(minv, maxv));
            return true;
        }
        default: return false;
        }
    };
    int ua, ub, va, vb;
    if (!axis((setup[7] >> 24) & 3u, u0, u1, tw, setup[18], ua, ub) || !axis((setup[7] >> 26) & 3u, v0, v1, th, setup[19], va, vb)) return false;
    rect[0] = std::max(ua, 0);
    rect[1] = std::max(va, 0);
    rect[2] = std::max(ub, 0);
    rect[3] = std::max(vb, 0);
    return true;
}

bool shares_frame(const std::uint32_t *setup, const Batch &b) {
    const auto wide = [](std::uint32_t psm) { return psm == PSMCT32 || psm == PSMCT24 || psm == PSMT8H || psm == PSMT4HL || psm == PSMT4HH; };
    return setup[12] == b.fbp && setup[13] == b.fbw && (setup[14] == b.fpsm || (wide(setup[14]) && wide(b.fpsm)));
}

bool drawn_under(const Batch &b, const int rect[4]) {
    const auto hits = [&](int x0, int y0, int x1, int y1) { return rect[0] <= x1 && x0 <= rect[2] && rect[1] <= y1 && y0 <= rect[3]; };
    const std::size_t prims = b.boxes.size() / 2;
    if (prims > 64) return hits(b.minx, b.miny, b.maxx, b.maxy);
    for (std::size_t i = 0; i < prims; ++i) {
        const std::uint32_t lo = b.boxes[i * 2], hi = b.boxes[i * 2 + 1];
        if (hits(static_cast<int>(lo & 0xFFFFu), static_cast<int>(lo >> 16), static_cast<int>(hi & 0xFFFFu), static_cast<int>(hi >> 16))) return true;
    }
    return false;
}

bool is_16bit(std::uint32_t psm) { return psm == PSMCT16 || psm == PSMCT16S || psm == PSMZ16 || psm == PSMZ16S; }

// Which halves of which 256-byte blocks a batch into a 16-bit frame has drawn over. All 16-bit formats arrange a block
// alike, its left eight pixels in the low half of each word and the others in the high half; only the blocks' order differs.
// The game moves colour channels about with strips eight pixels wide that read the frame as another 16-bit format.
struct DrawnHalves {
    std::vector<std::uint64_t> bits = std::vector<std::uint64_t>(kMemorySize / 256 * 2 / 64, 0);
    std::vector<std::uint32_t> set;
    std::size_t boxes = 0;
} g_drawn_halves;

template <class F> bool each_half(std::uint32_t psm, std::uint32_t bp, std::uint32_t bw, int x0, int y0, int x1, int y1, F &&found) {
    for (int y = y0 / 8; y <= y1 / 8; ++y)
        for (int x = x0 / 8; x <= x1 / 8; ++x)
            if (found(block_at(psm, bp, bw, static_cast<std::uint32_t>(x) * 8, static_cast<std::uint32_t>(y) * 8) * 2 + (static_cast<std::uint32_t>(x) & 1u))) return true;
    return false;
}

void forget_drawn_halves() {
    for (const std::uint32_t at : g_drawn_halves.set) g_drawn_halves.bits[at / 64] = 0;
    g_drawn_halves.set.clear();
    g_drawn_halves.boxes = 0;
}

bool halves_drawn(const Batch &b, const std::uint32_t *setup, const int rect[4]) {
    DrawnHalves &d = g_drawn_halves;
    for (; d.boxes < b.boxes.size(); d.boxes += 2) {
        const std::uint32_t lo = b.boxes[d.boxes], hi = b.boxes[d.boxes + 1];
        each_half(b.fpsm, b.fbp, b.fbw, static_cast<int>(lo & 0xFFFFu), static_cast<int>(lo >> 16), static_cast<int>(hi & 0xFFFFu), static_cast<int>(hi >> 16), [&](std::uint32_t at) {
            if (!(d.bits[at / 64] >> (at % 64) & 1u)) {
                d.bits[at / 64] |= 1ull << (at % 64);
                d.set.push_back(at);
            }
            return false;
        });
    }
    return each_half(setup[14], setup[12], setup[13], rect[0], rect[1], rect[2], rect[3], [&](std::uint32_t at) { return (d.bits[at / 64] >> (at % 64) & 1u) != 0; });
}

void attrs(std::uint32_t *rec, int n, const Vertex &v, bool fst, const Vertex *color) {
    const Vertex &c = color ? *color : v;
    rec[12 + n] = c.r | (static_cast<std::uint32_t>(c.g) << 8) | (static_cast<std::uint32_t>(c.b) << 16) | (static_cast<std::uint32_t>(c.a) << 24);
    rec[15 + n * 3] = f2u(fst ? static_cast<float>(v.u) : v.s);
    rec[16 + n * 3] = f2u(fst ? static_cast<float>(v.v) : v.t);
    rec[17 + n * 3] = f2u(fst ? 1.0f : v.q);
    rec[11] |= static_cast<std::uint32_t>(v.f) << (8 * n);
}

}

Mode mode() { return g_mode; }

bool init(Mode m) {
    if (m == Mode::off) return false;
#ifdef PS2_GPU_GL
    if (!gl::load()) return false;
    g_device = &g_mode;
#else
#ifdef __EMSCRIPTEN__
    g_instance = wgpuCreateInstance(nullptr);
#else
    WGPUInstanceExtras extras = {};
    extras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
    extras.backends = WGPUInstanceBackend_Primary;
    WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
    id.nextInChain = &extras.chain;
    g_instance = wgpuCreateInstance(&id);
#endif
    if (!g_instance) return false;
    WGPUAdapter adapter = nullptr;
    bool adapter_done = false;
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = std::getenv("PS2_GPU_LOW_POWER") ? WGPUPowerPreference_LowPower : WGPUPowerPreference_HighPerformance;
    options.forceFallbackAdapter = std::getenv("PS2_GPU_FALLBACK") != nullptr;
    WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode = WGPUCallbackMode_AllowSpontaneous;
    acb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView, void *out, void *done) {
        if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter *>(out) = a;
        *static_cast<bool *>(done) = true;
    };
    acb.userdata1 = &adapter;
    acb.userdata2 = &adapter_done;
    wgpuInstanceRequestAdapter(g_instance, &options, acb);
    while (!adapter_done) pump();
    if (!adapter) {
        std::fprintf(stderr, "[gpu] no adapter\n");
        return false;
    }
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(adapter, &info) == WGPUStatus_Success) {
        std::fprintf(stderr, "[gpu] %.*s (%.*s)\n", static_cast<int>(info.device.length), info.device.data, static_cast<int>(info.description.length), info.description.data);
        wgpuAdapterInfoFreeMembers(info);
    }
    WGPULimits supported = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(adapter, &supported);
    WGPULimits limits = WGPU_LIMITS_INIT;
    limits.maxStorageBufferBindingSize = supported.maxStorageBufferBindingSize;
    limits.maxBufferSize = supported.maxBufferSize;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.requiredLimits = &limits;
    const WGPUFeatureName timestamp_feature = WGPUFeatureName_TimestampQuery;
    g_timestamps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
    if (g_timestamps) {
        dd.requiredFeatureCount = 1;
        dd.requiredFeatures = &timestamp_feature;
    }
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    bool device_done = false;
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView message, void *out, void *done) {
        if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice *>(out) = d;
        else std::fprintf(stderr, "[gpu] device: %.*s\n", static_cast<int>(message.length), message.data);
        *static_cast<bool *>(done) = true;
    };
    dcb.userdata1 = &g_device;
    dcb.userdata2 = &device_done;
    wgpuAdapterRequestDevice(adapter, &dd, dcb);
    while (!device_done) pump();
    g_adapter = adapter;
    if (!g_device) return false;
    g_queue = wgpuDeviceGetQueue(g_device);

#endif
    if (const char *spec = std::getenv("PS2_GPU_PROFILE")) {
        char path[512] = {};
        unsigned long long a = 0, z = 0;
        if (std::sscanf(spec, "%llu,%llu,%511s", &a, &z, path) == 3) {
            g_profile_out = std::fopen(path, "w");
            g_profile_from = a;
            g_profile_to = z;
        }
    }
    if (const char *scale = std::getenv("PS2_SCALE")) {
        g_halves = std::strcmp(scale, "1.5") == 0;
        g_scale = g_halves ? 2u : std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::atoi(scale)), 1u, 3u);
    }
    g_copy_words = (1u << 20) * g_scale * g_scale;
    g_tiles_per_row = (2048 * static_cast<int>(g_scale) + 15) / 16;
    g_tile_count.assign(static_cast<std::size_t>(g_tiles_per_row) * g_tiles_per_row, 0);
    g_tile_fill.assign(static_cast<std::size_t>(g_tiles_per_row) * g_tiles_per_row, 0);
    g_field_words = (1u << 19) * g_scale * g_scale;
    g_vram = make_buffer(static_cast<std::uint64_t>(kMemorySize) * g_scale * g_scale, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    std::vector<std::uint32_t> tables;
    swizzle_tables(tables);
#ifdef PS2_GPU_GL
    // Uniform blocks hold 64 KB, so entries are packed in halves and the 4-bit table has a block of its own.
    for (std::size_t i = 0; i < tables.size(); ++i) {
        const std::uint32_t value = tables[i];
        tables[i / 2] = i & 1 ? tables[i / 2] | (value << 16) : value;
    }
    tables.resize(tables.size() / 2);
    constexpr std::size_t kTableA = 28672 / 2;
    g_tables_b = make_buffer((tables.size() - kTableA) * 4, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(g_queue, g_tables_b, 0, tables.data() + kTableA, (tables.size() - kTableA) * 4);
    tables.resize(kTableA);
#endif
    g_tables = make_buffer(tables.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(g_queue, g_tables, 0, tables.data(), tables.size() * 4);
    g_clut = make_buffer(static_cast<std::uint64_t>(kClutSlots) * kClutEntries * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    g_scratch = make_buffer((static_cast<std::uint64_t>(g_copy_words) + 2ull * g_field_words) * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    g_cache = make_buffer(static_cast<std::uint64_t>(kCacheWords) * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g_decoded = make_buffer(static_cast<std::uint64_t>(kDecodedWords) * 4, WGPUBufferUsage_Storage);
    if (const char *decode = std::getenv("PS2_DECODE")) g_decode = std::atoi(decode) != 0;
    g_cache_copy.assign(kCacheWords, 0);
    g_readback = make_buffer(static_cast<std::uint64_t>(g_copy_words) * 4, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
#ifdef PS2_GPU_GL
    for (int i = 0; i < kPipelines; ++i) {
        const std::string head = shader_head(i);
        g_programs[i] = gl::program(kEntryPoints[i], head.c_str(), kGsShader);
        if (!g_programs[i]) return false;
    }
#else
    if (g_timestamps) {
        WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        qd.type = WGPUQueryType_Timestamp;
        qd.count = 2;
        g_queries = wgpuDeviceCreateQuerySet(g_device, &qd);
        g_query_resolve = make_buffer(16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
        g_query_read = make_buffer(16, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }

    WGPUBindGroupLayoutEntry le[8] = {};
    const WGPUBufferBindingType types[8] = {WGPUBufferBindingType_Storage, WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Uniform,
                                            WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Storage, WGPUBufferBindingType_Storage,
                                            WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Storage};
    for (int i = 0; i < 8; ++i) {
        le[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        le[i].binding = static_cast<std::uint32_t>(i);
        le[i].visibility = WGPUShaderStage_Compute;
        le[i].buffer.type = types[i];
        le[i].buffer.hasDynamicOffset = i == 2;
        le[i].buffer.minBindingSize = i == 2 ? kParamStride : 0;
    }
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entryCount = 8;
    ld.entries = le;
    g_layout = wgpuDeviceCreateBindGroupLayout(g_device, &ld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &g_layout;
    g_pipeline_layout = wgpuDeviceCreatePipelineLayout(g_device, &pld);

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = view(kGsShader);
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &source.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_device, &md);
    for (int i = 0; i < kPipelines; ++i) {
        WGPUComputePipelineDescriptor cd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        cd.layout = g_pipeline_layout;
        cd.compute.module = module;
        cd.compute.entryPoint = view(kEntryPoints[i]);
        WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
        constant.key = view("SCALE");
        constant.value = static_cast<double>(g_scale);
        cd.compute.constantCount = 1;
        cd.compute.constants = &constant;
        g_pipelines[i] = wgpuDeviceCreateComputePipeline(g_device, &cd);
        if (!g_pipelines[i]) return false;
    }
    wgpuShaderModuleRelease(module);
#endif
#ifdef PS2_GPU_GL
    start_profile();
    read_variants();
#endif
    ensure_capacity();
    g_mode = m;
    return true;
}

void draw(const State &st, const Vertex *v, int count) {
    if (g_image.active && !g_image.pending.empty()) flush_image();
    std::uint64_t attr = st.prim;
    if (!(st.prmodecont & 1u)) attr = (st.prim & 7u) | (st.prmode & ~7ull);
    const std::uint32_t prim = static_cast<std::uint32_t>(st.prim) & 7u;
    const Context &c = st.ctx[(attr >> 9) & 1u];
    SetupCache &cache = g_setup_cache;
    if (cache.generation != g_setup_generation || cache.attr != attr || cache.clut != g_clut_slot) {
        cache.generation = g_setup_generation;
        cache.attr = attr;
        cache.clut = g_clut_slot;
        const std::uint32_t *w = cache.setup;
        cache.flags = make_setup(st, attr, cache.setup);
        cache.key = static_cast<std::uint64_t>(w[1]) | (static_cast<std::uint64_t>(w[2]) << 14) | (static_cast<std::uint64_t>(w[3]) << 20) |
                    (static_cast<std::uint64_t>(w[5]) << 26) | (static_cast<std::uint64_t>(w[6]) << 40);
        if (cache.flags & 2u) {
            const std::uint32_t tw = w[15] & 0xFFu, th = w[15] >> 8;
            const int tex_w = std::max(1 << tw, static_cast<int>(w[18] >> 16) + 1), tex_h = std::max(1 << th, static_cast<int>(w[19] >> 16) + 1);
            cache.tex = region(w[12], w[13], w[14], 0, 0, tex_w - 1, tex_h - 1);
        }
    }
    const std::uint32_t *setup = cache.setup;
    std::uint32_t unfiltered[kSetupWords];
    const std::uint32_t flags = cache.flags;
    const bool fst = flags & 16u, iip = flags & 1u;
    const int ofx = static_cast<int>(c.xyoffset & 0xFFFFu), ofy = static_cast<int>((c.xyoffset >> 32) & 0xFFFFu);
    const int scax0 = static_cast<int>(setup[10] & 0xFFFFu), scax1 = static_cast<int>(setup[10] >> 16);
    const int scay0 = static_cast<int>(setup[11] & 0xFFFFu), scay1 = static_cast<int>(setup[11] >> 16);
    const auto sx = [&](const Vertex &p) { return (static_cast<float>(p.x) - static_cast<float>(ofx)) / 16.0f; };
    const auto sy = [&](const Vertex &p) { return (static_cast<float>(p.y) - static_cast<float>(ofy)) / 16.0f; };
    const float samples = g_halves ? 1.5f : static_cast<float>(g_scale);
    const auto first = [&](float lo) { return static_cast<int>(std::floor(std::ceil(lo * samples) / samples)); };

    std::uint32_t rec[kPrimWords] = {};
    int minx, miny, maxx, maxy;
    switch (prim) {
    case 3: case 4: case 5: {
        if (count < 3) return;
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]), x2 = sx(v[2]), y2 = sy(v[2]);
        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (area == 0.0f) return;
        minx = std::max(scax0, first(std::min({x0, x1, x2})));
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))) - 1);
        miny = std::max(scay0, first(std::min({y0, y1, y2})));
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))) - 1);
        rec[1] = 0;
        const float xy[6] = {x0, y0, x1, y1, x2, y2};
        for (int i = 0; i < 6; ++i) rec[4 + i] = f2u(xy[i]);
        rec[10] = f2u(1.0f / area);
        const float sg = area > 0.0f ? 1.0f : -1.0f;
        const auto inclusive = [&](float ax, float ay, float bx, float by) {
            const float gx = (ay - by) * sg, gy = (bx - ax) * sg;
            return gx > 0.0f || (gx == 0.0f && gy > 0.0f);
        };
        rec[27] = (inclusive(x1, y1, x2, y2) ? 1u : 0u) | (inclusive(x2, y2, x0, y0) ? 2u : 0u) | (inclusive(x0, y0, x1, y1) ? 4u : 0u);
        for (int i = 0; i < 3; ++i) attrs(rec, i, v[i], fst, iip ? nullptr : &v[2]);
        rec[24] = v[0].z;
        rec[25] = f2u(static_cast<float>(static_cast<std::int64_t>(v[1].z) - static_cast<std::int64_t>(v[0].z)));
        rec[26] = f2u(static_cast<float>(static_cast<std::int64_t>(v[2].z) - static_cast<std::int64_t>(v[0].z)));
        break;
    }
    case 6: {
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]);
        minx = std::max(scax0, static_cast<int>(std::ceil(std::min(x0, x1))));
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max(x0, x1))) - 1);
        miny = std::max(scay0, static_cast<int>(std::ceil(std::min(y0, y1))));
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max(y0, y1))) - 1);
        rec[1] = 1;
        rec[4] = f2u(x0);
        rec[5] = f2u(y0);
        rec[6] = f2u(x1 - x0);
        rec[7] = f2u(y1 - y0);
        attrs(rec, 0, v[0], fst, nullptr);
        attrs(rec, 1, v[1], fst, nullptr);
        rec[24] = v[1].z;
        break;
    }
    case 1: case 2: {
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]);
        const int steps = static_cast<int>(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)));
        minx = std::max(scax0, static_cast<int>(std::floor(std::min(x0, x1))) - 1);
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max(x0, x1))) + 1);
        miny = std::max(scay0, static_cast<int>(std::floor(std::min(y0, y1))) - 1);
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max(y0, y1))) + 1);
        rec[1] = 2;
        rec[4] = f2u(x0);
        rec[5] = f2u(y0);
        rec[6] = f2u(x1);
        rec[7] = f2u(y1);
        rec[8] = static_cast<std::uint32_t>(steps);
        attrs(rec, 0, v[0], fst, iip ? nullptr : &v[1]);
        attrs(rec, 1, v[1], fst, nullptr);
        rec[24] = v[0].z;
        rec[25] = f2u(static_cast<float>(static_cast<std::int64_t>(v[1].z) - static_cast<std::int64_t>(v[0].z)));
        break;
    }
    case 0: {
        const int x = static_cast<int>(sx(v[0])), y = static_cast<int>(sy(v[0]));
        minx = maxx = x;
        miny = maxy = y;
        if (x < scax0 || x > scax1 || y < scay0 || y > scay1) return;
        rec[1] = 3;
        rec[4] = static_cast<std::uint32_t>(x);
        rec[5] = static_cast<std::uint32_t>(y);
        attrs(rec, 0, v[0], fst, nullptr);
        rec[24] = v[0].z;
        break;
    }
    default:
        return;
    }
    minx = std::max(minx, 0);
    miny = std::max(miny, 0);
    maxx = std::min(maxx, 2047);
    maxy = std::min(maxy, 2047);
    if (minx > maxx || miny > maxy) return;
    if (filter_is_idle(rec, setup)) {
        std::memcpy(unfiltered, setup, sizeof unfiltered);
        unfiltered[0] &= ~16384u;
        setup = unfiltered;
    }
    note_straight(rec, setup);

    Batch &b = g_batch;
    const bool zte = flags & 512u;
    const std::uint64_t key = cache.key;
    if (b.key != ~0ull && b.key != key) emit_all();
    const Range &tex = cache.tex;
    if (flags & 2u) {
        if (!b.prims.empty()) {
            batch_ranges();
            const auto written = [&](const Range &t) { return t.overlaps(b.fb_range.lo, b.fb_range.hi) || (b.zwrite && t.overlaps(b.z_range.lo, b.z_range.hi)); };
            int rect[4];
            if (written(tex)) {
                const int box[4] = {minx, miny, maxx, maxy};
                if (!sprite_texels(rec, setup, box, rect) && !texel_rect(setup, v, count, prim, fst, rect)) {
                    emit_all();
                } else {
                    const Range used = region(setup[12], setup[13], setup[14], rect[0], rect[1], rect[2], rect[3]);
                    const bool small = rect[2] - rect[0] < 64 && rect[3] - rect[1] < 64;
                    const bool cached = b.texflushes == g_texflushes && small && shares_frame(setup, b);
                    const int down = setup[14] == b.fpsm ? rows_into_frame(setup, b) : -1;
                    if (down > 0) {
                        std::uint32_t pw, ph;
                        page_size(b.fpsm, pw, ph);
                        rect[1] += down * static_cast<int>(ph);
                        rect[3] += down * static_cast<int>(ph);
                    }
                    bool frame = !cached && (down > 0 && rect[2] < static_cast<int>(b.fbw * 64) ? drawn_under(b, rect) : shares_frame(setup, b) ? drawn_under(b, rect) : used.overlaps(b.fb_range.lo, b.fb_range.hi));
                    if (frame && is_16bit(b.fpsm) && is_16bit(setup[14]) && b.boxes.size() / 2 <= 256) {
                        int texels[4];
                        if (sprite_texels(rec, setup, box, texels)) frame = halves_drawn(b, setup, texels);
                    }
                    if (frame || (b.zwrite && used.overlaps(b.z_range.lo, b.z_range.hi))) emit_all();
                }
            }
        }
    }
    if (b.prims.empty()) {
        b.texflushes = g_texflushes;
        b.key = key;
        b.fbp = setup[1];
        b.fbw = setup[2];
        b.fpsm = setup[3];
        b.zbp = setup[5];
        b.zpsm = setup[6];
        b.zte = false;
        b.zwrite = false;
        b.rx1 = -2;
    }
    b.zte = b.zte || zte;
    b.zwrite = b.zwrite || (zte && !(flags & 32u));
    const std::size_t setups = b.setups.size() / kSetupWords;
    std::uint32_t setup_index;
    // The scissor is already in the primitive's box, so draws that differ only by it can share a setup.
    std::uint32_t common[kSetupWords];
    std::memcpy(common, setup, sizeof common);
    common[10] = common[11] = 2047u << 16;
    if (!(flags & 64u)) common[8] = 0;  // alpha test off: no reference value
    if (!(flags & 8u)) common[9] = 0;   // blending off: no fixed alpha
    if (!(flags & 4u)) common[21] = 0;  // fog off: no fog colour
    // Draws often alternate between a few setups, so look a little further back than the last one.
    setup_index = static_cast<std::uint32_t>(setups);
    for (std::size_t back = 1; back <= std::min<std::size_t>(setups, 16); ++back)
        if (std::memcmp(b.setups.data() + (setups - back) * kSetupWords, common, kSetupWords * 4) == 0) {
            setup_index = static_cast<std::uint32_t>(setups - back);
            break;
        }
    if (setup_index == setups) b.setups.insert(b.setups.end(), common, common + kSetupWords);
    if (flags & 2u) {
        if (g_batch_reads.empty() || g_batch_reads.back().lo != tex.lo || g_batch_reads.back().hi != tex.hi) {
            bool known = false;
            for (const Range &t : g_batch_reads) known = known || (t.lo <= tex.lo && tex.hi <= t.hi);
            if (!known) g_batch_reads.push_back(tex);
        }
    }
    rec[0] = setup_index;
    rec[2] = static_cast<std::uint32_t>(minx) | (static_cast<std::uint32_t>(miny) << 16);
    rec[3] = static_cast<std::uint32_t>(maxx) | (static_cast<std::uint32_t>(maxy) << 16);
    b.prims.insert(b.prims.end(), rec, rec + kPrimWords);
    b.boxes.push_back(rec[2]);
    b.boxes.push_back(rec[3]);
    b.minx = std::min(b.minx, minx);
    b.miny = std::min(b.miny, miny);
    b.maxx = std::max(b.maxx, maxx);
    b.maxy = std::max(b.maxy, maxy);
    if (b.prims.size() >= kPrimWords * 65536) emit_all();
#ifdef PS2_GPU_GL
    if (b.setups.size() >= kMaxSetups * kSetupWords) emit_all();
#endif
}

void image_begin(const State &s) {
    flush_image();
    Image &im = g_image;
    const std::uint64_t buf = s.bitbltbuf, pos = s.trxpos, reg = s.trxreg;
    im = Image{};
    im.dbp = static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu;
    im.dbw = static_cast<std::uint32_t>(buf >> 48) & 0x3Fu;
    im.dpsm = static_cast<std::uint32_t>(buf >> 56) & 0x3Fu;
    im.dsax = static_cast<std::uint32_t>(pos >> 32) & 0x7FFu;
    im.dsay = static_cast<std::uint32_t>(pos >> 48) & 0x7FFu;
    im.rrw = static_cast<std::uint32_t>(reg) & 0xFFFu;
    im.total = im.rrw * (static_cast<std::uint32_t>(reg >> 32) & 0xFFFu);
    im.bpp = bits_per_pixel(im.dpsm);
    im.id = ++g_image_ids ? g_image_ids : ++g_image_ids;
    im.active = im.total != 0;
}

void image_data(const std::uint8_t *data, std::size_t bytes) {
    Image &im = g_image;
    if (!im.active) return;
    if (im.pending.empty() && !im.lead_bits) {
        const std::uint64_t used = queue_upload(data, bytes, 0);
        const std::size_t whole = static_cast<std::size_t>(used / 8);
        if (im.done < im.total && whole < bytes) im.pending.assign(data + whole, data + bytes);
        im.lead_bits = static_cast<std::uint32_t>(used % 8);
        finish_image_if_done();
        return;
    }
    im.pending.insert(im.pending.end(), data, data + bytes);
}

void local_copy(const State &s) {
    flush_all();
    const std::uint64_t buf = s.bitbltbuf, pos = s.trxpos, reg = s.trxreg;
    const std::uint32_t w = static_cast<std::uint32_t>(reg) & 0xFFFu, h = static_cast<std::uint32_t>(reg >> 32) & 0xFFFu;
    if (!w || !h) return;
    mark_rendered(pages(static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 48) & 0x3Fu, static_cast<std::uint32_t>(buf >> 56) & 0x3Fu,
                        static_cast<int>(pos >> 32) & 0x7FF, static_cast<int>(pos >> 48) & 0x7FF, (static_cast<int>(pos >> 32) & 0x7FF) + static_cast<int>(w) - 1,
                        (static_cast<int>(pos >> 48) & 0x7FF) + static_cast<int>(h) - 1));
    stamp_range(region(static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 48) & 0x3Fu, static_cast<std::uint32_t>(buf >> 56) & 0x3Fu, 0, 0, 2047,
                       (static_cast<int>(pos >> 48) & 0x7FF) + static_cast<int>(h) - 1));
    const std::uint32_t read = push_params({static_cast<std::uint32_t>(buf) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 16) & 0x3Fu, static_cast<std::uint32_t>(buf >> 24) & 0x3Fu,
                                            static_cast<std::uint32_t>(pos) & 0x7FFu, static_cast<std::uint32_t>(pos >> 16) & 0x7FFu, w, h});
    const std::uint32_t write = push_params({static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 48) & 0x3Fu, static_cast<std::uint32_t>(buf >> 56) & 0x3Fu,
                                             static_cast<std::uint32_t>(pos >> 32) & 0x7FFu, static_cast<std::uint32_t>(pos >> 48) & 0x7FFu, w, h,
                                             static_cast<std::uint32_t>(pos >> 59) & 3u});
    dispatch_linear(kCopyRead, w * h * g_scale * g_scale, read);
    dispatch_linear(kCopyWrite, w * h * g_scale * g_scale, write);
}

void load_clut(std::uint64_t tex0, std::uint64_t texclut) {
    flush_image();
    if (g_clut_loads + 2 >= kClutSlots / 2) {
        emit_all();
        submit();
    }
    const std::uint32_t psm = static_cast<std::uint32_t>(tex0 >> 20) & 0x3Fu;
    const std::uint32_t cpsm = (static_cast<std::uint32_t>(tex0 >> 51) & 0xFu) == 0 ? PSMCT32 : static_cast<std::uint32_t>(tex0 >> 51) & 0xFu;
    const std::uint32_t next = (g_clut_last + 1) % kClutSlots;
    const std::uint32_t tc = static_cast<std::uint32_t>(texclut);
    const std::uint32_t cbp = static_cast<std::uint32_t>(tex0 >> 37) & 0x3FFFu, csm = static_cast<std::uint32_t>(tex0 >> 55) & 1u;
    const std::uint32_t cbw = tc & 0x3Fu, cou = (tc >> 6) & 0x3Fu, cov = (tc >> 12) & 0x3FFu;
    PreOp op;
    op.clut = true;
    const std::uint32_t rec[10] = {g_clut_slot, next, cbp, cpsm, csm, static_cast<std::uint32_t>(tex0 >> 56) & 0x1Fu, (psm == PSMT8 || psm == PSMT8H) ? 1u : 0u, cbw, cou, cov};
    std::memcpy(op.rec, rec, sizeof rec);
    op.range = csm ? region(cbp, cbw, cpsm, static_cast<int>(cou * 16), static_cast<int>(cov), static_cast<int>(cou * 16 + 255), static_cast<int>(cov))
                   : region(cbp, 1, cpsm, 0, 0, 15, 15);
    if (batch_conflict(op.range, true)) emit_all();
    {
        std::uint64_t h = mixed(mixed(cpsm, csm), csm ? (cbw | (cou << 8) | (static_cast<std::uint64_t>(cov) << 16)) : 0u);
        stamps_used(csm ? op.range.lo >> 8 : cbp, csm ? op.range.hi >> 8 : cbp + 4u);
        if (csm) for (std::uint64_t at = op.range.lo >> 8; at < op.range.hi >> 8; ++at) h = mixed(h, g_stamps[at & (g_stamps.size() - 1)]);
        else for (std::uint32_t k = 0; k < (rec[6] ? 4u : 1u); ++k) h = mixed(h, g_stamps[(cbp + k) & (g_stamps.size() - 1)]);
        std::uint64_t *to = g_clut_stamps.data() + static_cast<std::size_t>(next) * 32;
        std::copy_n(g_clut_stamps.data() + static_cast<std::size_t>(g_clut_slot) * 32, 32, to);
        const std::uint32_t from = csm ? rec[5] : rec[6] ? 0u : rec[5] & 15u;
        for (std::uint32_t k = 0; k < (rec[6] ? 16u : 1u); ++k) to[(from + k) & 31u] = mixed(h, (k << 1) | rec[6]);
        std::uint64_t whole = 0;
        for (int k = 0; k < 32; ++k) whole = mixed(whole, to[k]);
        const auto [at, fresh] = g_clut_at.emplace(whole, next);
        if (!fresh) {
            g_clut_slot = at->second;
            return;
        }
    }
    g_pre.push_back(op);
    g_clut_last = next;
    g_clut_slot = next;
    ++g_clut_loads;
}

void texflush() { ++g_texflushes; }

void flush() {
    if (g_mode == Mode::off) return;
    flush_all();
    submit();
}

void wait_idle() {
    flush_all();
    submit();
    bool done = false;
    WGPUQueueWorkDoneCallbackInfo cb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void *flag, void *) { *static_cast<bool *>(flag) = true; };
    cb.userdata1 = &done;
    wgpuQueueOnSubmittedWorkDone(g_queue, cb);
    wait_until(done);
}

struct PendingDownload {
    WGPUBuffer buffer = nullptr;
    std::uint64_t capacity = 0;
    std::uint8_t *memory = nullptr;
    std::uint32_t offset = 0, bytes = 0, serial = 0;
    bool busy = false, ready = false;
} g_pending;

void collect_download() {
    if (!g_pending.busy || !g_pending.ready) return;
    const void *mapped = wgpuBufferGetConstMappedRange(g_pending.buffer, 0, g_pending.bytes);
    if (mapped) std::memcpy(g_pending.memory + g_pending.offset, mapped, g_pending.bytes);
    wgpuBufferUnmap(g_pending.buffer);
    g_pending.busy = g_pending.ready = false;
}

bool download_async(std::uint8_t *memory, std::uint32_t offset, std::uint32_t bytes, std::uint32_t serial) {
    collect_download();
    if (g_pending.busy) return false;
    if (g_pending.capacity < bytes) {
        if (g_pending.buffer) wgpuBufferRelease(g_pending.buffer);
        g_pending.capacity = bytes;
        g_pending.buffer = make_buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }
    flush_all();
    if (g_scale != 1) dispatch_linear(kResolve, bytes / 4, push_params({offset / 4}));
    submit();
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g_scale == 1 ? g_vram : g_scratch, offset, g_pending.buffer, 0, bytes);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    g_pending.memory = memory;
    g_pending.offset = offset;
    g_pending.bytes = bytes;
    g_pending.serial = serial;
    g_pending.busy = true;
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *, void *) {
        if (status == WGPUMapAsyncStatus_Success) g_pending.ready = true;
        else g_pending.busy = false;
    };
    wgpuBufferMapAsync(g_pending.buffer, WGPUMapMode_Read, 0, bytes, cb);
    return true;
}

bool finish_download(std::uint32_t serial) {
    if (!g_pending.busy || g_pending.serial != serial) return false;
    while (g_pending.busy && !g_pending.ready) pump();
    const bool done = g_pending.ready;
    collect_download();
    return done;
}

void download(std::uint8_t *memory, std::uint32_t offset, std::uint32_t bytes) {
    flush_all();
    if (g_scale == 1) {
        submit();
        read_back(g_vram, bytes, memory + offset, offset);
        return;
    }
    dispatch_linear(kResolve, bytes / 4, push_params({offset / 4}));
    submit();
    read_back(g_scratch, bytes, memory + offset, offset);
}

void read_state(std::vector<std::uint32_t> &vram, std::uint32_t &scale, std::vector<std::uint32_t> &clut) {
    flush_all();
    submit();
    scale = g_scale;
    vram.resize(static_cast<std::size_t>(kMemorySize / 4) * g_scale * g_scale);
    read_back(g_vram, vram.size() * 4, vram.data());
    clut.resize(kClutEntries);
    read_back(g_clut, kClutEntries * 4, clut.data(), static_cast<std::uint64_t>(g_clut_slot) * kClutEntries * 4);
}

void write_state(const std::vector<std::uint32_t> &vram, std::uint32_t scale, const std::vector<std::uint32_t> &clut) {
    wait_idle();
    const std::size_t words = kMemorySize / 4;
    const std::uint32_t from = scale * scale, to = g_scale * g_scale;
    std::fill(std::begin(g_rendered), std::end(g_rendered), from == to && to > 1);
    stamp_range({0, kMemorySize});
    for (std::uint64_t &stamp : g_clut_stamps) stamp = new_stamp();
    if (from == to && vram.size() == words * to) {
        wgpuQueueWriteBuffer(g_queue, g_vram, 0, vram.data(), vram.size() * 4);
    } else {
        std::vector<std::uint32_t> layers(words * to);
        for (std::size_t w = 0; w < words; ++w)
            for (std::uint32_t k = 0; k < to; ++k) layers[w * to + k] = vram[w * from];
        wgpuQueueWriteBuffer(g_queue, g_vram, 0, layers.data(), layers.size() * 4);
    }
    if (clut.size() >= kClutEntries) wgpuQueueWriteBuffer(g_queue, g_clut, static_cast<std::uint64_t>(g_clut_slot) * kClutEntries * 4, clut.data(), kClutEntries * 4);
    wait_idle();
}

void stats() {
#ifdef PS2_GPU_GL
    if (const GlProfile &p = g_gl_profile; p.first) {
        const double frames = static_cast<double>(p.last - p.first + 1);
        std::fprintf(stderr, "[gpu] per frame over %.0f frames:\n", frames);
        for (int i = 0; i < kPipelines; ++i)
            if (p.commands[i]) std::fprintf(stderr, "[gpu]   %-10s %7.3f ms %7.1f commands %9.0f groups\n", kEntryPoints[i], p.ms[i] / frames, p.commands[i] / frames, p.groups[i] / frames);
    }
#endif
    if (g_mode == Mode::off) return;
    std::fprintf(stderr, "[gpu] %llu submits, dispatches:", static_cast<unsigned long long>(g_submits));
    for (int i = 0; i < kPipelines; ++i) std::fprintf(stderr, " %s %llu", kEntryPoints[i], static_cast<unsigned long long>(g_dispatches[i]));
    std::fprintf(stderr, "\n");
}

#ifdef PS2_GPU_GL
bool attach_surface(const SurfaceTarget &target) {
    if (g_mode != Mode::primary || !g_gl_host.swap) return false;
    g_blit_program = gl::program("blit", "#version 430 core\n", (std::string("#define VERTEX\n") + kBlitShader).c_str(), kBlitShader);
    if (!g_blit_program) return false;
    g_blit_params = make_buffer(32, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    gl::Uint array = 0;
    gl::GenVertexArrays(1, &array);
    gl::BindVertexArray(array);
    g_surface_width = target.width;
    g_surface_height = target.height;
    return g_attached = true;
}

void resize_surface(std::uint32_t width, std::uint32_t height) {
    g_surface_width = width;
    g_surface_height = height;
}

bool has_surface() { return g_attached; }

bool present(const DisplaySource &src) {
    if (!g_attached) return false;
    flush_all();
    const std::uint32_t current = field_base(g_field), previous = field_base(g_field + 1);
    static const bool weave_off = std::getenv("PS2_NO_DEINTERLACE") != nullptr;
    const bool blend = src.halved && g_have_previous && g_last_width == src.width && g_last_height == src.height && !weave_off;
    const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u, current});
    g_commands.push_back({kDisplay, (shown(src.width) + 7) / 8, (shown(src.height) + 7) / 8, param});
    submit();
    const float sw = static_cast<float>(g_surface_width), sh = static_cast<float>(g_surface_height);
    const float aspect = g_options.widescreen ? 16.0f / 9.0f : 4.0f / 3.0f;
    const float vw = std::min(sw, sh * aspect), vh = vw / aspect;
    const std::uint32_t blit[8] = {shown(src.width), shown(src.height), current, previous, blend ? 1u : 0u, static_cast<std::uint32_t>(vw), static_cast<std::uint32_t>(vh), 0u};
    wgpuQueueWriteBuffer(g_queue, g_blit_params, 0, blit, sizeof blit);
    ++g_field;
    g_have_previous = true;
    g_last_width = src.width;
    g_last_height = src.height;
    gl::Viewport(0, 0, static_cast<int>(g_surface_width), static_cast<int>(g_surface_height));
    gl::ClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    gl::Clear(0x4000);
    gl::Viewport(static_cast<int>((sw - vw) * 0.5f), static_cast<int>((sh - vh) * 0.5f), static_cast<int>(vw), static_cast<int>(vh));
    gl::UseProgram(g_blit_program);
    gl::BindBufferBase(gl::kUniform, 0, g_blit_params->id);
    gl::BindBufferBase(gl::kStorage, 4, g_scratch->id);
    gl::DrawArrays(4, 0, 3);
    g_gl_stats.stage = "showing the frame";
    g_gl_host.swap();
    ++g_gl_stats.frames;
    g_gl_stats.stage = "idle";
    return true;
}
#else
void configure_surface() {
    WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
    config.device = g_device;
    config.format = g_surface_format;
    config.usage = WGPUTextureUsage_RenderAttachment;
    config.width = std::max(g_surface_width, 1u);
    config.height = std::max(g_surface_height, 1u);
    config.presentMode = g_present_mode;
    config.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(g_surface, &config);
}

bool attach_surface(const SurfaceTarget &target) {
    if (g_mode != Mode::primary || !g_device) return false;
    WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT;
#ifdef __EMSCRIPTEN__
    WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas = WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
    canvas.selector = view(target.selector ? target.selector : "#canvas");
    sd.nextInChain = &canvas.chain;
#else
    WGPUSurfaceSourceXlibWindow xlib = WGPU_SURFACE_SOURCE_XLIB_WINDOW_INIT;
    WGPUSurfaceSourceWaylandSurface wayland = WGPU_SURFACE_SOURCE_WAYLAND_SURFACE_INIT;
    WGPUSurfaceSourceMetalLayer metal = WGPU_SURFACE_SOURCE_METAL_LAYER_INIT;
    if (target.kind == SurfaceTarget::Metal) {
        metal.layer = target.surface;
        sd.nextInChain = &metal.chain;
    } else if (target.kind == SurfaceTarget::X11) {
        xlib.display = target.display;
        xlib.window = target.window;
        sd.nextInChain = &xlib.chain;
    } else if (target.kind == SurfaceTarget::Wayland) {
        wayland.display = target.display;
        wayland.surface = target.surface;
        sd.nextInChain = &wayland.chain;
    } else {
        return false;
    }
#endif
    g_surface = wgpuInstanceCreateSurface(g_instance, &sd);
    if (!g_surface) return false;
    WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
    if (wgpuSurfaceGetCapabilities(g_surface, g_adapter, &caps) != WGPUStatus_Success || !caps.formatCount) {
        wgpuSurfaceRelease(g_surface);
        g_surface = nullptr;
        return false;
    }
    g_surface_format = caps.formats[0];
    for (std::size_t i = 0; i < caps.formatCount; ++i)
        if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm || caps.formats[i] == WGPUTextureFormat_RGBA8Unorm) {
            g_surface_format = caps.formats[i];
            break;
        }
    g_present_mode = WGPUPresentMode_Fifo;
    for (const WGPUPresentMode wanted : {WGPUPresentMode_Immediate, WGPUPresentMode_Mailbox})
        for (std::size_t i = 0; i < caps.presentModeCount; ++i)
            if (caps.presentModes[i] == wanted) g_present_mode = wanted;
    wgpuSurfaceCapabilitiesFreeMembers(caps);
    g_surface_width = target.width;
    g_surface_height = target.height;
    configure_surface();

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = view(kBlitShader);
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &source.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_device, &md);
    WGPUBindGroupLayoutEntry le[2] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
    le[0].binding = 0;
    le[0].visibility = WGPUShaderStage_Fragment;
    le[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    le[1].binding = 1;
    le[1].visibility = WGPUShaderStage_Fragment;
    le[1].buffer.type = WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entryCount = 2;
    ld.entries = le;
    WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(g_device, &ld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &layout;
    WGPUPipelineLayout pipeline_layout = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    WGPUColorTargetState color = WGPU_COLOR_TARGET_STATE_INIT;
    color.format = g_surface_format;
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = view("fs");
    fragment.targetCount = 1;
    fragment.targets = &color;
    WGPURenderPipelineDescriptor rd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    rd.layout = pipeline_layout;
    rd.vertex.module = module;
    rd.vertex.entryPoint = view("vs");
    rd.fragment = &fragment;
    g_blit = wgpuDeviceCreateRenderPipeline(g_device, &rd);
    wgpuShaderModuleRelease(module);
    wgpuPipelineLayoutRelease(pipeline_layout);
    g_blit_params = make_buffer(32, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    WGPUBindGroupEntry be[2] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    be[0].binding = 0;
    be[0].buffer = g_scratch;
    be[0].size = WGPU_WHOLE_SIZE;
    be[1].binding = 1;
    be[1].buffer = g_blit_params;
    be[1].size = 32;
    WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bd.layout = layout;
    bd.entryCount = 2;
    bd.entries = be;
    g_blit_group = wgpuDeviceCreateBindGroup(g_device, &bd);
    wgpuBindGroupLayoutRelease(layout);
    return g_blit != nullptr;
}

void resize_surface(std::uint32_t width, std::uint32_t height) {
    if (!g_surface || (width == g_surface_width && height == g_surface_height)) return;
    g_surface_width = width;
    g_surface_height = height;
    configure_surface();
}

bool has_surface() { return g_surface != nullptr; }

bool present(const DisplaySource &src) {
    if (!g_surface) return false;
    flush_all();
    const std::uint32_t current = field_base(g_field), previous = field_base(g_field + 1);
    static const bool weave_off = std::getenv("PS2_NO_DEINTERLACE") != nullptr;
    const bool blend = src.halved && g_have_previous && g_last_width == src.width && g_last_height == src.height && !weave_off;
    const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u, current});
    g_commands.push_back({kDisplay, (shown(src.width) + 7) / 8, (shown(src.height) + 7) / 8, param});
    const float sw = static_cast<float>(g_surface_width), sh = static_cast<float>(g_surface_height);
    const float aspect = g_options.widescreen ? 16.0f / 9.0f : 4.0f / 3.0f;
    const float vw = std::min(sw, sh * aspect), vh = vw / aspect;
    const std::uint32_t blit[8] = {shown(src.width), shown(src.height), current, previous, blend ? 1u : 0u, static_cast<std::uint32_t>(vw), static_cast<std::uint32_t>(vh), ps2::video_options()};
    wgpuQueueWriteBuffer(g_queue, g_blit_params, 0, blit, sizeof blit);
    ++g_field;
    g_have_previous = true;
    g_last_width = src.width;
    g_last_height = src.height;
    WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(g_surface, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal && st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        submit();
        configure_surface();
        return true;
    }
    WGPUTextureView target = wgpuTextureCreateView(st.texture, nullptr);
    submit(target);
#ifndef __EMSCRIPTEN__
    wgpuSurfacePresent(g_surface);
#endif
    wgpuTextureViewRelease(target);
    wgpuTextureRelease(st.texture);
    return true;
}

#endif

double busy_ms() {
    if (!g_measured) return 0.0;
    return static_cast<double>(g_measured_ns) / static_cast<double>(g_measured) * static_cast<double>(g_total_passes) / 1e6;
}

struct Copy {
    WGPUBuffer buffer = nullptr;
    std::uint64_t size = 0, order = 0;
    std::uint32_t width = 0, height = 0;
    bool busy = false, ready = false;
};
Copy g_copies[3];
std::uint64_t g_copy_order = 0;

bool display_async(const DisplaySource &src, std::vector<std::uint32_t> &rgba, std::uint32_t &width, std::uint32_t &height) {
#ifdef __EMSCRIPTEN__
    wgpuInstanceProcessEvents(g_instance);
#else
    wgpuDevicePoll(g_device, false, nullptr);
#endif
    Copy *newest = nullptr;
    for (Copy &c : g_copies)
        if (c.ready && (!newest || c.order > newest->order)) newest = &c;
    if (newest) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(newest->width) * newest->height * 4;
        const void *mapped = wgpuBufferGetConstMappedRange(newest->buffer, 0, bytes);
        if (mapped) {
            rgba.resize(static_cast<std::size_t>(newest->width) * newest->height);
            std::memcpy(rgba.data(), mapped, bytes);
            width = newest->width;
            height = newest->height;
        }
        for (Copy &c : g_copies)
            if (c.ready && c.order <= newest->order) {
                wgpuBufferUnmap(c.buffer);
                c.ready = c.busy = false;
            }
        if (!mapped) newest = nullptr;
    }
    Copy *slot = nullptr;
    for (Copy &c : g_copies)
        if (!c.busy) slot = &c;
    if (slot) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(src.width) * src.height * g_scale * g_scale * 4;
        if (slot->size < bytes) {
            if (slot->buffer) wgpuBufferRelease(slot->buffer);
            slot->size = bytes;
            slot->buffer = make_buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
        }
        flush_all();
        const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u});
        g_commands.push_back({kDisplay, (shown(src.width) + 7) / 8, (shown(src.height) + 7) / 8, param});
        submit();
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_scratch, 0, slot->buffer, 0, bytes);
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuQueueSubmit(g_queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);
        slot->busy = true;
        slot->order = ++g_copy_order;
        slot->width = shown(src.width);
        slot->height = shown(src.height);
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *copy, void *) {
            Copy &c = *static_cast<Copy *>(copy);
            if (status == WGPUMapAsyncStatus_Success) c.ready = true;
            else c.busy = false;
        };
        cb.userdata1 = slot;
        wgpuBufferMapAsync(slot->buffer, WGPUMapMode_Read, 0, bytes, cb);
    }
    return newest != nullptr;
}

bool display(const DisplaySource &src, std::vector<std::uint32_t> &rgba, std::uint32_t &width, std::uint32_t &height) {
    flush_all();
    const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u});
    g_commands.push_back({kDisplay, (shown(src.width) + 7) / 8, (shown(src.height) + 7) / 8, param});
    submit();
    width = shown(src.width);
    height = shown(src.height);
    rgba.resize(static_cast<std::size_t>(width) * height);
    read_back(g_scratch, rgba.size() * 4, rgba.data());
    return true;
}

}
