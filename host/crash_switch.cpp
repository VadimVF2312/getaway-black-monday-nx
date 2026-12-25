// Writes the reason for a crash to the log (stderr) before the system closes the program.
#ifdef __SWITCH__

#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <exception>
#include <typeinfo>
#include <unistd.h>

#include <switch.h>

int main(int argc, char **argv);

extern "C" {
alignas(16) u8 __nx_exception_stack[0x8000];
u64 __nx_exception_stack_size = sizeof(__nx_exception_stack);

// Goes through write(): the crashed thread may hold the lock of stderr.
void __libnx_exception_handler(ThreadExceptionDump *ctx) {
    static char text[1536];
    int n = std::snprintf(text, sizeof text, "\n[crash] error 0x%X pc=%016lX lr=%016lX sp=%016lX far=%016lX main=%016lX\n[crash]", ctx->error_desc,
                          ctx->pc.x, ctx->lr.x, ctx->sp.x, ctx->far.x, reinterpret_cast<unsigned long>(&main));
    for (int i = 0; i < 29; ++i) n += std::snprintf(text + n, sizeof text - n, " x%d=%lX", i, ctx->cpu_gprs[i].x);
    n += std::snprintf(text + n, sizeof text - n, "\n[crash] calls:");
    // Frame records: {caller's record, return address}
    u64 fp = ctx->fp.x;
    for (int i = 0; i < 24 && fp && !(fp & 7) && fp >= ctx->sp.x && fp < ctx->sp.x + (16u << 20); ++i) {
        MemoryInfo info{};
        u32 page = 0;
        if (R_FAILED(svcQueryMemory(&info, &page, fp)) || !(info.perm & Perm_R)) break;
        const u64 *record = reinterpret_cast<const u64 *>(fp);
        n += std::snprintf(text + n, sizeof text - n, " %lX", record[1]);
        if (record[0] <= fp) break;
        fp = record[0];
    }
    n += std::snprintf(text + n, sizeof text - n, "\n");
    write(fileno(stderr), text, static_cast<size_t>(n));
    fsync(fileno(stderr));
}
}

namespace {
[[noreturn]] void on_terminate() {
    const std::type_info *type = abi::__cxa_current_exception_type();
    const char *what = "";
    try {
        if (type) throw;
    } catch (const std::exception &e) {
        what = e.what();
    } catch (...) {
    }
    std::fprintf(stderr, "[crash] C++ terminate: %s %s\n", type ? type->name() : "no exception", what);
    std::fflush(stderr);
    std::abort();
}
}

void log_crashes() { std::set_terminate(on_terminate); }

#endif
