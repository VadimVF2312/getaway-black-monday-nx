#include "ps2/vu_ops.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::uint32_t kMask = 16383u;
constexpr int kAcc = 32;

struct Program {
    std::uint64_t key;
    std::uint32_t entry;
    std::vector<std::uint8_t> code;
};

std::uint32_t word(const std::vector<std::uint8_t> &code, std::uint32_t at) {
    std::uint32_t v;
    std::memcpy(&v, code.data() + (at & kMask), 4);
    return v;
}

std::string label(std::uint32_t pc) { return std::format("L_{:04X}", pc); }

const char *const kLane = "xyzw";

bool lane(unsigned dest, int i) { return dest & (8u >> i); }

struct Upper {
    std::string pre, post;
    bool sets_flags = false;
    int target = -1;
    unsigned mask = 0;
    bool normalized = false;
    unsigned clean = 0; // the lanes of the target that come out without infinities and NaNs
    std::vector<int> shadow_reads;
};

std::string vf(unsigned i, int lane_index) {
    if (!i) return lane_index == 3 ? "0x3F800000u" : "0u";
    return std::format("f{}[{}]", i, lane_index);
}

std::string vreg(unsigned i) { return i ? std::format("f{}", i) : "v4u{0u, 0u, 0u, 0x3F800000u}"; }

std::string shadow(int reg) { return reg == kAcc ? "nacc" : std::format("n{}", reg); }
std::string raw(int reg) { return reg == kAcc ? "acc" : std::format("f{}", reg); }

// For each register (kAcc is the accumulator) the lanes that hold no infinity or NaN: they need no vfix.
using Clean = std::array<std::uint8_t, 33>;

std::string operand_of(Upper &u, const Clean *clean, unsigned reg) {
    if (!reg) return vreg(0);
    if (reg == kAcc || (clean && ((*clean)[reg] & 14u) == 14u)) return raw(static_cast<int>(reg));
    u.shadow_reads.push_back(static_cast<int>(reg));
    return shadow(static_cast<int>(reg));
}

// The fourth lane of the accumulator lives in accw, so that working on the other three does not have to carry it along.
std::string acc_put(unsigned d) {
    std::string o;
    if ((d & 14u) == 14u) o = "acc = uv; ";
    else if (d & 14u) o = std::format("acc = vput<{}>(acc, uv); ", d & 14u);
    if (d & 1u) o += "accw = uv; ";
    return o;
}

Upper upper(std::uint32_t hi, bool flags_live, const Clean *clean = nullptr) {
    Upper u;
    const unsigned dest = (hi >> 21) & 15u, ft = (hi >> 16) & 31u, fs = (hi >> 11) & 31u, fd = (hi >> 6) & 31u, bc = hi & 3u;
    const unsigned funct = hi & 63u;
    enum Kind { Nop, Add, Sub, Madd, Msub, Max, Min, Mul, Abs, Ftoi, Itof, Clip, Opmula, Opmsub } kind = Nop;
    enum Src { Vec, Bc, Q, I } src = Vec;
    int target = -1;
    bool flags = false;
    int frac = 0;
    static const int kFrac[4] = {0, 4, 12, 15};
    const auto set = [&](Kind k, Src s, int t, bool f) {
        kind = k;
        src = s;
        target = t;
        flags = f;
    };
    if (funct < 0x3C) {
        switch (funct) {
        case 0x00: case 0x01: case 0x02: case 0x03: set(Add, Bc, fd, true); break;
        case 0x04: case 0x05: case 0x06: case 0x07: set(Sub, Bc, fd, true); break;
        case 0x08: case 0x09: case 0x0A: case 0x0B: set(Madd, Bc, fd, true); break;
        case 0x0C: case 0x0D: case 0x0E: case 0x0F: set(Msub, Bc, fd, true); break;
        case 0x10: case 0x11: case 0x12: case 0x13: set(Max, Bc, fd, false); break;
        case 0x14: case 0x15: case 0x16: case 0x17: set(Min, Bc, fd, false); break;
        case 0x18: case 0x19: case 0x1A: case 0x1B: set(Mul, Bc, fd, true); break;
        case 0x1C: set(Mul, Q, fd, true); break;
        case 0x1D: set(Max, I, fd, false); break;
        case 0x1E: set(Mul, I, fd, true); break;
        case 0x1F: set(Min, I, fd, false); break;
        case 0x20: set(Add, Q, fd, true); break;
        case 0x21: set(Madd, Q, fd, true); break;
        case 0x22: set(Add, I, fd, true); break;
        case 0x23: set(Madd, I, fd, true); break;
        case 0x24: set(Sub, Q, fd, true); break;
        case 0x25: set(Msub, Q, fd, true); break;
        case 0x26: set(Sub, I, fd, true); break;
        case 0x27: set(Msub, I, fd, true); break;
        case 0x28: set(Add, Vec, fd, true); break;
        case 0x29: set(Madd, Vec, fd, true); break;
        case 0x2A: set(Mul, Vec, fd, true); break;
        case 0x2B: set(Max, Vec, fd, false); break;
        case 0x2C: set(Sub, Vec, fd, true); break;
        case 0x2D: set(Msub, Vec, fd, true); break;
        case 0x2E: set(Opmsub, Vec, fd, true); break;
        case 0x2F: set(Min, Vec, fd, false); break;
        default: break;
        }
    } else {
        const unsigned index = ((hi >> 6) & 31u) * 4u + (funct & 3u);
        switch (index) {
        case 0x00: case 0x01: case 0x02: case 0x03: set(Add, Bc, kAcc, true); break;
        case 0x04: case 0x05: case 0x06: case 0x07: set(Sub, Bc, kAcc, true); break;
        case 0x08: case 0x09: case 0x0A: case 0x0B: set(Madd, Bc, kAcc, true); break;
        case 0x0C: case 0x0D: case 0x0E: case 0x0F: set(Msub, Bc, kAcc, true); break;
        case 0x10: case 0x11: case 0x12: case 0x13: set(Itof, Vec, static_cast<int>(ft), false); frac = kFrac[index & 3u]; break;
        case 0x14: case 0x15: case 0x16: case 0x17: set(Ftoi, Vec, static_cast<int>(ft), false); frac = kFrac[index & 3u]; break;
        case 0x18: case 0x19: case 0x1A: case 0x1B: set(Mul, Bc, kAcc, true); break;
        case 0x1C: set(Mul, Q, kAcc, true); break;
        case 0x1D: set(Abs, Vec, static_cast<int>(ft), false); break;
        case 0x1E: set(Mul, I, kAcc, true); break;
        case 0x1F: set(Clip, Vec, -1, false); break;
        case 0x20: set(Add, Q, kAcc, true); break;
        case 0x21: set(Madd, Q, kAcc, true); break;
        case 0x22: set(Add, I, kAcc, true); break;
        case 0x23: set(Madd, I, kAcc, true); break;
        case 0x24: set(Sub, Q, kAcc, true); break;
        case 0x25: set(Msub, Q, kAcc, true); break;
        case 0x26: set(Sub, I, kAcc, true); break;
        case 0x27: set(Msub, I, kAcc, true); break;
        case 0x28: set(Add, Vec, kAcc, true); break;
        case 0x29: set(Madd, Vec, kAcc, true); break;
        case 0x2A: set(Mul, Vec, kAcc, true); break;
        case 0x2C: set(Sub, Vec, kAcc, true); break;
        case 0x2D: set(Msub, Vec, kAcc, true); break;
        case 0x2E: set(Opmula, Vec, kAcc, true); break;
        default: break;
        }
    }
    if (kind == Nop) return u;
    if (kind == Clip) {
        const bool sound = clean && (!fs || ((*clean)[fs] & 14u) == 14u) && (!ft || ((*clean)[ft] & 1u));
        u.pre = std::format("const std::uint32_t uclip = clip_bits{}(clip, {}, {}); ", sound ? "n" : "", vreg(fs), vf(ft, 3));
        u.post = "clip = uclip; <clip>";
        return u;
    }
    unsigned d = dest;
    if (kind == Opmula || kind == Opmsub) d = 0xE;
    if (d == 0 || (target == 0 && !(flags && flags_live))) return u;
    const std::string dst = raw(target);
    const auto is_clean = [&](unsigned reg, unsigned lanes) { return !reg || (clean && ((*clean)[reg] & lanes) == lanes); };
    const unsigned b_lanes = src == Bc ? 8u >> bc : d;
    const auto flag = [&](const std::string &value) { u.post += std::format("<flags {} {}>", d, value); };
    const bool vector = kind == Add || kind == Sub || kind == Mul || kind == Madd || kind == Msub || kind == Max || kind == Min || kind == Abs || kind == Ftoi || kind == Itof;
    const bool arithmetic = kind == Add || kind == Sub || kind == Mul || kind == Madd || kind == Msub;
    if (target != 0) {
        u.target = target;
        u.mask = d;
        u.normalized = vector && arithmetic;
        if (arithmetic || kind == Opmula || kind == Opmsub || kind == Itof) u.clean = d;
        if (kind == Abs && clean) u.clean = d & (fs ? (*clean)[fs] : 15u);
        if ((kind == Max || kind == Min) && (src == Vec || src == Bc) && is_clean(fs, d) && is_clean(ft, b_lanes)) u.clean = d;
    }
    if (arithmetic) {
        const auto operand = [&](unsigned reg, unsigned lanes) -> std::string {
            if (is_clean(reg, lanes)) return vreg(reg);
            u.shadow_reads.push_back(static_cast<int>(reg));
            return shadow(static_cast<int>(reg));
        };
        std::string nb, e;
        switch (src) {
        case Vec: nb = operand(ft, d); break;
        case Bc:
            nb = ft ? std::format("vsplat({}[{}])", operand(ft, b_lanes), bc) : std::format("vsplat({})", vf(0, static_cast<int>(bc)));
            break;
        case Q: nb = "vfix(vsplat(r.q))"; break;
        default: nb = "vfix(vsplat(r.i))"; break;
        }
        const std::string ns = operand(fs, d);
        // The accumulator itself is never clamped, only what is made of it for a vf register.
        const std::string na = d & 1u ? "<acc>" : "acc";
        const bool by_lane = src == Bc && ft && kind != Add && kind != Sub;
        if (by_lane) nb = operand(ft, b_lanes);
        const std::string mul = by_lane ? std::format("l<{}>", bc) : "r";
        switch (kind) {
        case Add: e = std::format("vaddr({}, {})", ns, nb); break;
        case Sub: e = std::format("vsubr({}, {})", ns, nb); break;
        case Mul: e = std::format("vmul{}({}, {})", mul, ns, nb); break;
        case Madd: e = std::format("vmadd{}({}, {}, {})", mul, na, ns, nb); break;
        default: e = std::format("vmsub{}({}, {}, {})", mul, na, ns, nb); break;
        }
        u.pre += std::format("const v4u uv = {}({}); ", target == kAcc ? "" : "vfix", e);
    }
    if (vector) {
        std::string vb;
        switch (src) {
        case Vec: vb = vreg(ft); break;
        case Bc: vb = std::format("vsplat({})", vf(ft, static_cast<int>(bc))); break;
        case Q: vb = "vsplat(r.q)"; break;
        default: vb = "vsplat(r.i)"; break;
        }
        const std::string vs = vreg(fs);
        std::string e;
        switch (kind) {
        case Max: e = std::format("vmax{}({}, {})", u.clean == d ? "n" : "", vs, vb); break;
        case Min: e = std::format("vmin{}({}, {})", u.clean == d ? "n" : "", vs, vb); break;
        case Abs: e = std::format("vabs({})", vs); break;
        case Ftoi: e = std::format("vftoi({}, {})", vs, frac); break;
        case Itof: e = std::format("vitof({}, {})", vs, frac); break;
        default: break;
        }
        if (!e.empty()) u.pre += std::format("const v4u uv = {}; ", e);
        u.sets_flags = target == 0 || flags;
        if (target == kAcc) u.post += acc_put(d);
        else if (target != 0) u.post += std::format("{0} = vput<{1}>({0}, uv); ", dst, d);
        if (u.sets_flags && flags_live) flag("uv");
        return u;
    }
    // The cross product: OPMULA and OPMSUB.
    const std::string vs = operand_of(u, clean, fs), vt = operand_of(u, clean, ft);
    const std::string product = std::format("v4u{{{0}[1], {0}[2], {0}[0], 0u}}, v4u{{{1}[2], {1}[0], {1}[1], 0u}}", vs, vt);
    if (kind == Opmula) u.pre += std::format("const v4u uv = vmulr({}); ", product);
    else u.pre += std::format("const v4u uv = vmsubn({}, {}); ", operand_of(u, clean, kAcc), product);
    u.normalized = target != 0;
    u.sets_flags = true;
    if (target == kAcc) u.post += acc_put(d);
    else if (target != 0) u.post += std::format("{0} = vput<{1}>({0}, uv); ", dst, d);
    if (flags_live) flag("uv");
    return u;
}

std::string lanes_copy(unsigned dest, const std::string &to, const std::string &from) { return dest ? std::format("{0} = vput<{1}>({0}, {2}); ", to, dest, from) : ""; }

std::string lanes_store(unsigned dest, const std::string &qword_expr, unsigned from) { return dest ? std::format("vset<{}>({}, {}); ", dest, qword_expr, vreg(from)) : ""; }

struct Lower {
    std::string code;
    // Runs after the upper instruction of the pair has committed its flags (FSSET)
    std::string after_upper;
    int writes = -1;
    bool reads_flags = false, reads_status = false;
    bool branch = false, jump = false;
    std::uint32_t target = 0;
    bool supported = true;
};

Lower lower(std::uint32_t w, std::uint32_t pc) {
    Lower l;
    const unsigned dest = (w >> 21) & 15u, it = (w >> 16) & 15u, is = (w >> 11) & 15u, id = (w >> 6) & 15u;
    const unsigned ft = (w >> 16) & 31u, fs = (w >> 11) & 31u;
    const std::int32_t imm11 = static_cast<std::int32_t>(w << 21) >> 21;
    std::string &c = l.code;
    if ((w >> 25) == 0x40u) {
        const unsigned funct = w & 63u;
        if (funct < 0x3C) {
            switch (funct) {
            case 0x30: c = std::format("set_vi(r, {}, r.vi[{}] + r.vi[{}]); ", id, is, it); break;
            case 0x31: c = std::format("set_vi(r, {}, r.vi[{}] - r.vi[{}]); ", id, is, it); break;
            case 0x32: c = std::format("set_vi(r, {}, r.vi[{}] + {}u); ", it, is, static_cast<std::uint32_t>(static_cast<std::int32_t>(((w >> 6) & 31u) << 27) >> 27)); break;
            case 0x34: c = std::format("set_vi(r, {}, r.vi[{}] & r.vi[{}]); ", id, is, it); break;
            case 0x35: c = std::format("set_vi(r, {}, r.vi[{}] | r.vi[{}]); ", id, is, it); break;
            default: l.supported = false; break;
            }
            return l;
        }
        const unsigned index = ((w >> 6) & 31u) * 4u + (funct & 3u);
        const unsigned fsf = (w >> 21) & 3u, ftf = (w >> 23) & 3u;
        switch (index) {
        case 0x30:
            if (ft) l.writes = static_cast<int>(ft);
            if (ft) c = lanes_copy(dest, raw(static_cast<int>(ft)), vreg(fs));
            break;
        case 0x31:
            if (ft) l.writes = static_cast<int>(ft);
            if (ft) {
                c = lanes_copy(dest, raw(static_cast<int>(ft)), std::format("vrot({})", vreg(fs)));
            }
            break;
        case 0x34:
            if (ft) l.writes = static_cast<int>(ft);
            c = std::format("{{ const std::uint8_t *q = qword(mem, r.vi[{}]); ", is);
            if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vget(q)");
            c += std::format("set_vi(r, {}, r.vi[{}] + 1u); }} ", is, is);
            break;
        case 0x35:
            c = std::format("{{ std::uint8_t *q = qword(mem, r.vi[{}]); ", it) + lanes_store(dest, "q", fs) +
                std::format("set_vi(r, {}, r.vi[{}] + 1u); }} ", it, it);
            break;
        case 0x36:
            if (ft) l.writes = static_cast<int>(ft);
            c = std::format("{{ set_vi(r, {}, r.vi[{}] - 1u); const std::uint8_t *q = qword(mem, r.vi[{}]); ", is, is, is);
            if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vget(q)");
            c += "} ";
            break;
        case 0x37:
            c = std::format("{{ set_vi(r, {}, r.vi[{}] - 1u); std::uint8_t *q = qword(mem, r.vi[{}]); ", it, it, it) +
                lanes_store(dest, "q", fs) + "} ";
            break;
        case 0x38: c = std::format("{{ const std::uint32_t qb = fl.begin_q(r); vdiv(r, {}, {}); fl.end_q(r, qb, 7u); }} ", vf(fs, static_cast<int>(fsf)), vf(ft, static_cast<int>(ftf))); break;
        case 0x39: c = std::format("{{ const std::uint32_t qb = fl.begin_q(r); vu::sqrt(r, {}); fl.end_q(r, qb, 7u); }} ", vf(ft, static_cast<int>(ftf))); break;
        case 0x3A: c = std::format("{{ const std::uint32_t qb = fl.begin_q(r); vu::rsqrt(r, {}, {}); fl.end_q(r, qb, 13u); }} ", vf(fs, static_cast<int>(fsf)), vf(ft, static_cast<int>(ftf))); break;
        case 0x3B: c = "fl.flush_q(r); "; break;
        case 0x3C: c = std::format("set_vi(r, {}, {}); ", it, vf(fs, static_cast<int>(fsf))); break;
        case 0x3D:
            if (ft) l.writes = static_cast<int>(ft);
            if (ft) {
                c = std::format("{{ const std::uint32_t v = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(r.vi[{}]))); ", is);
                c += lanes_copy(dest, raw(static_cast<int>(ft)), "vsplat(v)");
                c += "} ";
            }
            break;
        case 0x3E:
            for (int i = 0; i < 4; ++i)
                if (lane(dest, i)) {
                    c = std::format("{{ std::uint16_t v; std::memcpy(&v, qword(mem, r.vi[{}]) + {}, 2); set_vi(r, {}, v); }} ", is, i * 4, it);
                    break;
                }
            break;
        case 0x3F:
            c = std::format("{{ std::uint8_t *q = qword(mem, r.vi[{}]); const std::uint32_t v = r.vi[{}]; ", is, it);
            for (int i = 0; i < 4; ++i) if (lane(dest, i)) c += std::format("std::memcpy(q + {}, &v, 4); ", i * 4);
            c += "} ";
            break;
        case 0x40:
            if (ft) l.writes = static_cast<int>(ft);
            c = "r.r = vu::rand_next(r.r); ";
            if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vsplat(r.r | fp::kOne)");
            break;
        case 0x41:
            if (ft) l.writes = static_cast<int>(ft);
            if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vsplat((r.r & 0x7FFFFFu) | fp::kOne)");
            break;
        case 0x42: c = std::format("r.r = {} & 0x7FFFFFu; ", vf(fs, static_cast<int>(fsf))); break;
        case 0x43: c = std::format("r.r = (r.r ^ {}) & 0x7FFFFFu; ", vf(fs, static_cast<int>(fsf))); break;
        case 0x64:
            if (ft) l.writes = static_cast<int>(ft);
            if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vsplat(r.p)");
            break;
        case 0x68: c = std::format("set_vi(r, {}, vu::top(1)); ", it); break;
        case 0x69: c = std::format("set_vi(r, {}, vu::itop(1)); ", it); break;
        case 0x6C: c = std::format("vu::kick(1, r.vi[{}]); ", is); break;
        case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x78: case 0x79: case 0x7A: case 0x7C: case 0x7D: case 0x7E:
            c = (fs ? std::format("vstore(r.vf[{0}], f{0}); ", fs) : std::string()) + std::format("efu(r, {}u, {}u, {}u); ", index, fs, fsf);
            break;
        case 0x7B: break;
        default: l.supported = false; break;
        }
        return l;
    }
    const std::uint32_t imm15 = ((w >> 10) & 0x7800u) | (w & 0x7FFu);
    const std::uint32_t imm12 = ((w >> 10) & 0x800u) | (w & 0x7FFu);
    const std::uint32_t target = (pc + 8u + static_cast<std::uint32_t>(imm11) * 8u) & kMask;
    switch (w >> 25) {
    case 0x00:
        if (ft) l.writes = static_cast<int>(ft);
        c = std::format("{{ const std::uint8_t *q = qword(mem, r.vi[{}] + {}u); ", is, static_cast<std::uint32_t>(imm11));
        if (ft) c += lanes_copy(dest, raw(static_cast<int>(ft)), "vget(q)");
        c += "} ";
        break;
    case 0x01:
        c = std::format("{{ std::uint8_t *q = qword(mem, r.vi[{}] + {}u); ", it, static_cast<std::uint32_t>(imm11)) + lanes_store(dest, "q", fs) + "} ";
        break;
    case 0x04:
        for (int i = 0; i < 4; ++i)
            if (lane(dest, i)) {
                c = std::format("{{ std::uint16_t v; std::memcpy(&v, qword(mem, r.vi[{}] + {}u) + {}, 2); set_vi(r, {}, v); }} ", is, static_cast<std::uint32_t>(imm11), i * 4, it);
                break;
            }
        break;
    case 0x05:
        c = std::format("{{ std::uint8_t *q = qword(mem, r.vi[{}] + {}u); const std::uint32_t v = r.vi[{}]; ", is, static_cast<std::uint32_t>(imm11), it);
        for (int i = 0; i < 4; ++i) if (lane(dest, i)) c += std::format("std::memcpy(q + {}, &v, 4); ", i * 4);
        c += "} ";
        break;
    case 0x08: c = std::format("set_vi(r, {}, r.vi[{}] + {}u); ", it, is, imm15); break;
    case 0x09: c = std::format("set_vi(r, {}, r.vi[{}] - {}u); ", it, is, imm15); break;
    case 0x10: c = std::format("set_vi(r, 1, (<clip now> & 0xFFFFFFu) == {}u ? 1u : 0u); ", w & 0xFFFFFFu); break;
    case 0x11: c = std::format("clip = {}u; <clip early>", w & 0xFFFFFFu); break;
    case 0x12: c = std::format("set_vi(r, 1, (<clip now> & {}u) ? 1u : 0u); ", w & 0xFFFFFFu); break;
    case 0x13: c = std::format("set_vi(r, 1, ((<clip now> | {}u) & 0xFFFFFFu) == 0xFFFFFFu ? 1u : 0u); ", w & 0xFFFFFFu); break;
    case 0x14: c = std::format("set_vi(r, {}, (fl.status() & 0xFFFu) == {}u ? 1u : 0u); ", it, imm12); l.reads_flags = l.reads_status = true; break;
    case 0x15: l.after_upper = std::format("r.status = (r.status & 0x3Fu) | {}u; fl.force_mac(r.mac, r.status); ", imm12 & 0xFC0u); l.reads_flags = l.reads_status = true; break;
    case 0x16: c = std::format("set_vi(r, {}, fl.status() & {}u); ", it, imm12); l.reads_flags = l.reads_status = true; break;
    case 0x17: c = std::format("set_vi(r, {}, (fl.status() & 0xFFFu) | {}u); ", it, imm12); l.reads_flags = l.reads_status = true; break;
    case 0x18: c = std::format("set_vi(r, {}, (<mac now> & 0xFFFFu) == r.vi[{}] ? 1u : 0u); ", it, is); l.reads_flags = true; break;
    case 0x1A: c = std::format("set_vi(r, {}, <mac now> & r.vi[{}]); ", it, is); l.reads_flags = true; break;
    case 0x1B: c = std::format("set_vi(r, {}, (<mac now> & 0xFFFFu) | r.vi[{}]); ", it, is); l.reads_flags = true; break;
    case 0x1C: c = std::format("set_vi(r, {}, <clip now> & 0xFFFu); ", it); break;
    case 0x20: c = "pend = true; "; l.branch = true; l.target = target; break;
    case 0x21: c = std::format("set_vi(r, {}, {}u); pend = true; ", it, (pc + 16u) / 8u); l.branch = true; l.target = target; break;
    case 0x24: c = std::format("jpc = (static_cast<std::uint32_t>(r.vi[{}]) * 8u) & {}u; pendj = true; ", is, kMask); l.jump = true; break;
    case 0x25: c = std::format("jpc = (static_cast<std::uint32_t>(r.vi[{}]) * 8u) & {}u; set_vi(r, {}, {}u); pendj = true; ", is, kMask, it, (pc + 16u) / 8u); l.jump = true; break;
    case 0x28: c = std::format("pend = r.vi[{}] == r.vi[{}]; ", is, it); l.branch = true; l.target = target; break;
    case 0x29: c = std::format("pend = r.vi[{}] != r.vi[{}]; ", is, it); l.branch = true; l.target = target; break;
    case 0x2C: c = std::format("pend = static_cast<std::int16_t>(r.vi[{}]) < 0; ", is); l.branch = true; l.target = target; break;
    case 0x2D: c = std::format("pend = static_cast<std::int16_t>(r.vi[{}]) > 0; ", is); l.branch = true; l.target = target; break;
    case 0x2E: c = std::format("pend = static_cast<std::int16_t>(r.vi[{}]) <= 0; ", is); l.branch = true; l.target = target; break;
    case 0x2F: c = std::format("pend = static_cast<std::int16_t>(r.vi[{}]) >= 0; ", is); l.branch = true; l.target = target; break;
    default: l.supported = false; break;
    }
    return l;
}

bool upper_sets_flags(std::uint32_t hi) { return upper(hi, true).sets_flags; }

void replace_all(std::string &s, const std::string &from, const std::string &to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

// Whether the text has this name, and not only as a part of a longer one.
bool mentions(const std::string &text, const std::string &name) {
    const auto part = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for (std::size_t at = text.find(name); at != std::string::npos; at = text.find(name, at + 1))
        if ((!at || !part(text[at - 1])) && !part(text[at + name.size()])) return true;
    return false;
}

std::string local_vi(std::string o) {
    std::string declare, sync;
    replace_all(o, "set_vi(r, 0, ", "drop_vi(");
    replace_all(o, "r.vi[0]", "0u");
    for (int n = 1; n < 16; ++n) {
        const std::string set = std::format("set_vi(r, {}, ", n), get = std::format("r.vi[{}]", n);
        const bool written = o.find(set) != std::string::npos;
        if (!written && o.find(get) == std::string::npos) continue;
        replace_all(o, set, std::format("set_vi(i{}, ", n));
        replace_all(o, get, std::format("i{}", n));
        declare += std::format("    std::uint16_t i{} = r.vi[{}];\n", n, n);
        if (written) sync += std::format("r.vi[{}] = i{}; ", n, n);
    }
    const std::size_t body = o.find("    goto L_");
    o.insert(body, declare);
    if (!sync.empty()) {
        replace_all(o, "    if (resume) vu::interpret(", "    " + sync + "\n    if (resume) vu::interpret(");
    }
    return o;
}

// The integer register a lower instruction's code writes, or -1.
int vi_written(const std::string &code) {
    const std::size_t at = code.find("set_vi(r, ");
    if (at == std::string::npos) return -1;
    return std::atoi(code.c_str() + at + 10);
}

std::string generate(const Program &p, std::string &name) {
    const std::vector<std::uint32_t> pcs = ps2::vu::reachable(p.code.data(), kMask, p.entry);
    std::set<std::uint32_t> in(pcs.begin(), pcs.end());
    std::map<std::uint32_t, Lower> lowers;
    bool any_status = false, any_flags = false, any_q = false, any_clip = false;
    for (std::uint32_t pc : pcs) {
        const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
        Lower l;
        if (!(hi & 0x80000000u)) l = lower(lo, pc);
        if (ps2::vu::branch_in_delay_slot(p.code.data(), kMask, pc)) l.supported = false;
        for (const std::uint32_t latency : {7u, 13u})
            replace_all(l.code, std::format("fl.end_q(r, qb, {}u)", latency), std::format("fl.end_q(r, qb, {}u)", ps2::vu::q_delay(p.code.data(), kMask, pc, latency)));
        any_status = any_status || l.reads_status;
        any_flags = any_flags || l.reads_flags;
        any_q = any_q || l.code.find("fl.end_q(") != std::string::npos;
        any_clip = any_clip || ps2::vu::reads_clip(lo, hi);
        lowers[pc] = l;
    }
    std::map<std::uint32_t, bool> live_in;
    const auto successors = [&](std::uint32_t pc) {
        std::vector<std::int64_t> s{static_cast<std::int64_t>((pc + 8u) & kMask)};
        const std::uint32_t prev = (pc - 8u) & kMask;
        if (in.count(prev)) {
            const Lower &pl = lowers[prev];
            const std::uint32_t phi = word(p.code, prev + 4);
            if (pl.branch) s.push_back(pl.target);
            if (pl.jump || (phi & 0x40000000u)) s.push_back(-1);
        }
        return s;
    };
    for (std::uint32_t pc : pcs) live_in[pc] = false;
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = pcs.rbegin(); it != pcs.rend(); ++it) {
            const std::uint32_t pc = *it;
            bool out = false;
            for (std::int64_t s : successors(pc)) out = out || s < 0 || !in.count(static_cast<std::uint32_t>(s)) || live_in[static_cast<std::uint32_t>(s)];
            const std::uint32_t hi = word(p.code, pc + 4);
            bool reader_near = false;
            for (std::uint32_t k = 1; k <= 3; ++k) {
                const std::uint32_t q = (pc + 8u * k) & kMask;
                if (in.count(q) && (lowers[q].reads_flags || lowers[q].branch || lowers[q].jump)) reader_near = true;
            }
            const bool kills = upper_sets_flags(hi) && !reader_near;
            const bool v = lowers[pc].reads_flags || (!kills && out);
            if (v != live_in[pc]) {
                live_in[pc] = v;
                changed = true;
            }
        }
    }
    std::map<std::uint32_t, int> def;
    std::map<std::uint32_t, std::vector<std::uint32_t>> preds;
    std::set<std::uint32_t> targets;
    for (std::uint32_t pc : pcs) {
        const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
        def[pc] = (hi & 0x80000000u) || ps2::vu::branch_delay_exempt(lo) ? -1 : vi_written(lowers[pc].code);
        if (lowers[pc].branch) targets.insert(lowers[pc].target & kMask);
        for (std::int64_t s : successors(pc))
            if (s >= 0 && in.count(static_cast<std::uint32_t>(s))) preds[static_cast<std::uint32_t>(s)].push_back(pc);
    }
    // The accumulator and vf registers without infinities and NaNs before each instruction.
    std::map<std::uint32_t, Clean> clean;
    {
        Clean none{}, all;
        all.fill(15u);
        for (std::uint32_t pc : pcs) clean[pc] = pc == (p.entry & kMask) ? none : all;
        for (bool changed = true; changed;) {
            changed = false;
            for (std::uint32_t pc : pcs) {
                const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
                const Clean before = clean[pc];
                Clean after = before;
                if (!(hi & 0x80000000u) && lowers[pc].writes > 0) {
                    const int ft = lowers[pc].writes;
                    const unsigned dest = (lo >> 21) & 15u, fs = (lo >> 11) & 31u, index = ((lo >> 6) & 31u) * 4u + (lo & 3u);
                    const unsigned from = fs ? before[fs] : 15u;
                    unsigned now = 0;
                    if ((lo >> 25) == 0x40u && index == 0x30) now = from;
                    if ((lo >> 25) == 0x40u && index == 0x31) now = ((from << 1) | (from >> 3)) & 15u;
                    after[ft] = static_cast<std::uint8_t>((before[ft] & ~dest) | (now & dest));
                }
                const Upper u = upper(hi, true, &before);
                if (u.target >= 0) after[u.target] = static_cast<std::uint8_t>((after[u.target] & ~u.mask) | (u.clean & u.mask));
                for (std::int64_t next : successors(pc)) {
                    if (next < 0 || !in.count(static_cast<std::uint32_t>(next))) continue;
                    Clean &c = clean[static_cast<std::uint32_t>(next)];
                    for (std::size_t k = 0; k < c.size(); ++k) {
                        const auto met = static_cast<std::uint8_t>(c[k] & after[k]);
                        changed = changed || met != c[k];
                        c[k] = met;
                    }
                }
            }
        }
    }
    // Where all of the accumulator is in acc, the fourth lane too.
    std::map<std::uint32_t, bool> whole;
    bool split = false;
    for (std::uint32_t pc : pcs) {
        whole[pc] = true;
        const Upper u = upper(word(p.code, pc + 4), true, &clean[pc]);
        split = split || (u.target == kAcc && u.mask != 15u);
    }
    for (bool changed = split; changed;) {
        changed = false;
        for (std::uint32_t pc : pcs) {
            const Upper u = upper(word(p.code, pc + 4), true, &clean[pc]);
            const bool after = u.target == kAcc ? u.mask == 15u : whole[pc];
            if (after) continue;
            for (std::int64_t next : successors(pc)) {
                if (next < 0 || !in.count(static_cast<std::uint32_t>(next)) || !whole[static_cast<std::uint32_t>(next)]) continue;
                whole[static_cast<std::uint32_t>(next)] = false;
                changed = true;
            }
        }
    }
    // Which value a flag read sees: the flags as they are, those one certain instruction set, or it depends on the way taken.
    constexpr std::int64_t kNow = -2, kStart = -1, kUnknown = -3;
    const auto sets_clip = [&](std::uint32_t pc, bool &early) {
        const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
        const bool upper_clip = (hi & 63u) >= 0x3Cu && ((hi >> 6) & 31u) * 4u + (hi & 3u) == 0x1Fu;
        early = !upper_clip && !(hi & 0x80000000u) && (lo >> 25) == 0x11u;
        return upper_clip || early;
    };
    const auto resolve = [&](std::uint32_t reader, bool clip) -> std::int64_t {
        const auto wait = [&](std::uint32_t pc) { return clip ? ps2::vu::stall(p.code.data(), kMask, pc) : 0u; };
        std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> work;
        std::set<std::int64_t> visible, young;
        const auto back = [&](std::uint32_t pc, std::uint32_t age) {
            age = std::min(age + 1u + wait(pc), 4u);
            if (pc == (p.entry & kMask)) visible.insert(kStart);
            for (std::uint32_t q : preds[pc])
                if (seen.insert({q, age}).second) work.push_back({q, age});
        };
        back(reader, 0);
        while (!work.empty()) {
            const auto [pc, age] = work.back();
            work.pop_back();
            bool early = false;
            const bool sets = clip ? sets_clip(pc, early) : upper_sets_flags(word(p.code, pc + 4));
            if (sets && (early || age >= 4u)) {
                visible.insert(pc);
                continue;
            }
            if (sets) young.insert(pc);
            back(pc, age);
        }
        if (young.empty()) return kNow;
        if (visible.size() != 1 || young.count(*visible.begin())) return kUnknown;
        return *visible.begin();
    };
    std::map<std::uint32_t, std::int64_t> mac_from, clip_from;
    std::set<std::int64_t> keep_mac, keep_clip;
    bool track_mac = any_status, track_clip = false;
    for (std::uint32_t pc : pcs) {
        const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
        if (lowers[pc].reads_flags && !any_status) {
            const std::int64_t from = mac_from[pc] = resolve(pc, false);
            track_mac = track_mac || from == kUnknown;
            if (from >= kStart) keep_mac.insert(from);
        }
        if (ps2::vu::reads_clip(lo, hi)) {
            const std::int64_t from = clip_from[pc] = resolve(pc, true);
            track_clip = track_clip || from == kUnknown;
            if (from >= kStart) keep_clip.insert(from);
        }
        if (!(hi & 0x80000000u) && (lo >> 25) == 0x11u && (hi & 63u) >= 0x3Cu && ((hi >> 6) & 31u) * 4u + (hi & 3u) == 0x1Fu) track_clip = true;
    }
    if (track_mac) keep_mac.clear();
    if (track_clip) keep_clip.clear();
    const auto kept = [](const char *kind, std::int64_t pc) { return pc < 0 ? std::format("{}_start", kind) : std::format("{}_{:04X}", kind, pc); };
    const auto fill_flags = [&](std::string &code, std::uint32_t pc) {
        for (std::size_t at; (at = code.find("<flags ")) != std::string::npos;) {
            const std::size_t gap = code.find(' ', at + 7), end = code.find('>', gap);
            const std::string dest = code.substr(at + 7, gap - at - 7), value = code.substr(gap + 1, end - gap - 1);
            std::string text;
            if (track_mac) text = std::format("{{ Reg128 uf; vstore(uf, {}); flags(r, uf, {}u); fl.set_mac(r.mac, r.status); }} ", value, dest);
            else text = std::format("mac = mac_bits<{}>({}); macs |= mac; flagged = true; ", dest, value) + (keep_mac.count(pc) ? kept("mac", pc) + " = mac; " : "");
            code.replace(at, end - at + 1, text);
        }
        const std::string note = keep_clip.count(pc) ? kept("clip", pc) + " = clip; " : "";
        replace_all(code, "<clip>", track_clip ? "fl.set_clip(clip, fl.now()); " : note);
        replace_all(code, "<clip early>", track_clip ? "fl.set_clip(clip, fl.now() - 4u); " : note);
        if (const auto it = mac_from.find(pc); it != mac_from.end() && !track_mac) replace_all(code, "<mac now>", it->second == kNow ? "mac" : kept("mac", it->second));
        if (const auto it = clip_from.find(pc); it != clip_from.end() && !track_clip) replace_all(code, "<clip now>", it->second == kNow ? "clip" : kept("clip", it->second));
        replace_all(code, "<mac now>", "fl.mac()");
        replace_all(code, "<clip now>", "fl.clip()");
    };
    std::map<std::uint32_t, int> delay;
    std::set<std::uint32_t> keep_bk, set_bi;
    for (std::uint32_t pc : pcs) {
        if (!lowers[pc].branch) continue;
        const std::uint32_t lo = word(p.code, pc), op = lo >> 25, it = (lo >> 16) & 15u, is = (lo >> 11) & 15u;
        std::uint32_t reads = 0;
        if (op == 0x28 || op == 0x29) reads = (1u << is) | (1u << it);
        else if (op >= 0x2C && op <= 0x2F) reads = 1u << is;
        reads &= ~1u;
        bool hit = false;
        for (std::uint32_t q : preds[pc]) hit = hit || (def[q] > 0 && ((reads >> def[q]) & 1u));
        if (!hit) continue;
        const bool dynamic = pc == (p.entry & kMask) || targets.count(pc) || !in.count((pc - 8u) & kMask);
        delay[pc] = dynamic ? 2 : 1;
        for (std::uint32_t q : preds[pc]) {
            if (def[q] > 0) keep_bk.insert(q);
            if (dynamic) set_bi.insert(q);
        }
    }
    std::set<int> shadowed;
    for (std::uint32_t pc : pcs)
        for (int reg : upper(word(p.code, pc + 4), true, &clean[pc]).shadow_reads) shadowed.insert(reg);
    name = std::format("vu1_{:016X}", p.key);
    std::string o = std::format("void {}(Vu0Regs &r, std::uint8_t *mem) {{\n{}    bool pend = false, pendj = false, ending = false;\n    std::uint32_t jpc = 0;\n    (void)pend;\n    (void)pendj;\n    (void)ending;\n    (void)jpc;\n",
                                name, track_mac || track_clip ? "    FlagPipe fl;\n    fl.start(r);\n" : "    QPipe fl;\n    (void)fl;\n");
    o += "    bool resume = false, flagged = false;\n    std::uint32_t leave_pc = 0, clip = r.clip, mac = r.mac, macs = 0;\n    (void)mac;\n";
    for (std::int64_t pc : keep_mac) o += std::format("    std::uint32_t {} = r.mac;\n", kept("mac", pc));
    for (std::int64_t pc : keep_clip) o += std::format("    std::uint32_t {} = r.clip;\n", kept("clip", pc));
    o += "<registers>";
    if (!delay.empty()) o += "    std::uint16_t bk = 0, next_bk = 0;\n    unsigned bi = 0;\n    (void)bk;\n    (void)next_bk;\n    (void)bi;\n";
    for (int reg : shadowed) o += std::format("    v4u {} = vfix({});\n", shadow(reg), raw(reg));
    o += std::format("    goto {};\n", label(p.entry & kMask));
    for (std::uint32_t pc : pcs) {
        const std::uint32_t lo = word(p.code, pc), hi = word(p.code, pc + 4);
        bool out_live = false;
        for (std::int64_t s : successors(pc)) out_live = out_live || s < 0 || !in.count(static_cast<std::uint32_t>(s)) || live_in[static_cast<std::uint32_t>(s)];
        const Upper u = upper(hi, any_status ? true : (any_flags && out_live), &clean[pc]);
        const Lower &l = lowers[pc];
        std::string body;
        if (keep_bk.count(pc)) body += std::format("next_bk = r.vi[{}]; ", def[pc]);
        std::string pre = u.pre;
        replace_all(pre, "<acc>", whole[pc] ? "acc" : u.mask == 1u ? "accw" : "vput<1>(acc, accw)");
        body += pre;
        std::string lcode = l.code;
        if (const auto d = delay.find(pc); d != delay.end()) {
            for (int reg = 1; reg < 16; ++reg) {
                if (d->second == 2) replace_all(lcode, std::format("r.vi[{}]", reg), std::format("(bi == {} ? bk : r.vi[{}])", reg, reg));
                else if (reg == def[(pc - 8u) & kMask]) replace_all(lcode, std::format("r.vi[{}]", reg), "bk");
            }
        }
        if (hi & 0x80000000u) body += std::format("r.i = {}u; ", lo);
        else if (!l.supported) body += std::format("leave_pc = {}u; resume = true; goto leave; ", pc);
        else body += lcode;
        if (keep_bk.count(pc)) body += "bk = next_bk; ";
        if (set_bi.count(pc)) body += std::format("bi = {}u; ", std::max(def[pc], 0));
        body += u.post;
        if (!(hi & 0x80000000u) && l.supported) body += l.after_upper;
        fill_flags(body, pc);
        o += std::format("{}: {{ ++fl.t; ", label(pc));
        // waits count toward the clip flags only
        if (track_clip)
            if (const std::uint32_t wait = ps2::vu::stall(p.code.data(), kMask, pc)) o += std::format("fl.stalls += {}u; ", wait);
        if (any_q && ps2::vu::reads_q(hi)) {
            const ps2::vu::QRead kind = ps2::vu::q_read_kind(p.code.data(), kMask, pc);
            if (kind == ps2::vu::kQNew) o += "fl.flush_q(r); ";
            else if (kind == ps2::vu::kQDynamic) o += "fl.sync_q(r); ";
        }
        o += body;
        const int lower_write = (hi & 0x80000000u) || !l.supported ? -1 : l.writes;
        if (lower_write >= 0 && shadowed.count(lower_write)) o += std::format("{} = vfix({}); ", shadow(lower_write), raw(lower_write));
        if (u.target >= 0 && u.target != lower_write && shadowed.count(u.target)) {
            if (!u.normalized) o += std::format("{} = vfix({}); ", shadow(u.target), raw(u.target));
            else o += std::format("{0} = vput<{1}>({0}, uv); ", shadow(u.target), u.mask);
        }
        if (hi & 0x40000000u) o += "ending = true; ";
        o += "}\n";
        const std::uint32_t prev = (pc - 8u) & kMask;
        if (in.count(prev)) {
            const Lower &pl = lowers[prev];
            const std::uint32_t phi = word(p.code, prev + 4);
            if (phi & 0x40000000u) {
                const std::string after = std::format("{}u", (pc + 8u) & kMask);
                const std::string tpc = pl.branch ? std::format("pend ? {}u : {}", pl.target & kMask, after) : pl.jump ? "pendj ? jpc : " + after : after;
                o += std::format("    if (ending) {{ leave_pc = {}; goto leave; }}\n", tpc);
            }
            if (pl.branch) o += std::format("    if (pend) {{ pend = false; goto {}; }}\n", label(pl.target));
            if (pl.jump) o += "    if (pendj) { pendj = false; goto dispatch; }\n";
        }
        const std::uint32_t next = (pc + 8u) & kMask;
        if (!in.count(next)) o += std::format("    leave_pc = {}u;\n    resume = true;\n    goto leave;\n", next);
    }
    o += "dispatch:\n    leave_pc = jpc;\n    resume = true;\nleave:\n<store>    r.clip = clip;\n";
    if (!track_mac) o += "    leave_flags(r, flagged, mac, macs);\n";
    o += "    if (resume) vu::interpret(1, leave_pc);\n    else r.tpc = leave_pc;\n}\n\n";
    std::string load, store;
    for (int reg = 1; reg <= kAcc; ++reg) {
        const std::string name = raw(reg), home = reg == kAcc ? "r.acc" : std::format("r.vf[{}]", reg);
        if (reg != kAcc && !mentions(o, name)) continue;
        if (reg == kAcc) {
            load += "    v4u acc = vfix(vload(r.acc)), accw = acc;\n    (void)accw;\n";
            if (o.find("acc = ") != std::string::npos || o.find("accw = uv") != std::string::npos) store += split ? "    vstore(r.acc, vfix(vput<1>(acc, accw)));\n" : "    vstore(r.acc, vfix(acc));\n";
            continue;
        }
        load += std::format("    v4u {} = vload({});\n", name, home);
        if (o.find(name + " = vput<") != std::string::npos) store += std::format("    vstore({}, {});\n", home, name);
    }
    replace_all(o, "<registers>", load);
    replace_all(o, "<store>", store);
    if (any_q) {
        replace_all(o, "    if (resume) vu::interpret(", "    fl.flush_q(r);\n    if (resume) vu::interpret(");
    }
    return local_vi(o);
}

}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: vurecomp <recorded programs dir> <out dir>\n");
        return 1;
    }
    const fs::path in_dir = argv[1], out_dir = argv[2];
    std::vector<Program> programs;
    for (const auto &e : fs::directory_iterator(in_dir)) {
        if (e.path().extension() != ".bin") continue;
        unsigned long long key = 0;
        unsigned entry = 0;
        // <key>_<entry> was recorded while the game ran, mpg<place>_<entry> was found in its executable
        const bool found = std::sscanf(e.path().stem().string().c_str(), "mpg%*x_%x", &entry) == 1;
        if (!found && std::sscanf(e.path().stem().string().c_str(), "%llx_%x", &key, &entry) != 2) continue;
        std::ifstream f(e.path(), std::ios::binary);
        Program p{key, entry, std::vector<std::uint8_t>(kMask + 1)};
        f.read(reinterpret_cast<char *>(p.code.data()), static_cast<std::streamsize>(p.code.size()));
        const auto pcs = ps2::vu::reachable(p.code.data(), kMask, entry);
        if (found) p.key = ps2::vu::program_key(p.code.data(), pcs, entry);
        if (!found && ps2::vu::program_key(p.code.data(), pcs, entry) != key) {
            std::fprintf(stderr, "%s: key mismatch, skipped\n", e.path().filename().c_str());
            continue;
        }
        if (ps2::vu::branch_in_delay_slot(p.code.data(), kMask, entry)) continue;
        programs.push_back(std::move(p));
    }
    std::set<std::uint64_t> keys;
    std::erase_if(programs, [&](const Program &p) { return !keys.insert(p.key).second; });
    const std::size_t recorded = programs.size();
    for (std::size_t i = 0; i < recorded; ++i) {
        std::set<std::uint32_t> targets;
        for (std::uint32_t pc : ps2::vu::reachable(programs[i].code.data(), kMask, programs[i].entry)) {
            const std::uint32_t lo = word(programs[i].code, pc), hi = word(programs[i].code, pc + 4);
            if (hi & 0x80000000u) continue;
            const std::uint32_t op = lo >> 25;
            if (op == 0x21 || op == 0x25) targets.insert((pc + 16u) & kMask);
            if (op == 0x08 && ((lo >> 11) & 15u) == 0) targets.insert(((((lo >> 10) & 0x7800u) | (lo & 0x7FFu)) * 8u) & kMask);
        }
        for (std::uint32_t target : targets) {
            const std::uint64_t key = ps2::vu::program_key(programs[i].code.data(), ps2::vu::reachable(programs[i].code.data(), kMask, target), target);
            if (ps2::vu::branch_in_delay_slot(programs[i].code.data(), kMask, target)) continue;
            if (keys.insert(key).second) programs.push_back(Program{key, target, programs[i].code});
        }
    }
    std::sort(programs.begin(), programs.end(), [](const Program &a, const Program &b) { return a.key < b.key; });
    fs::create_directories(out_dir);
    for (const auto &e : fs::directory_iterator(out_dir))
        if (e.path().filename().string().rfind("vu1_", 0) == 0) fs::remove(e.path());
    const std::size_t per_file = 16;
    std::vector<std::string> names;
    for (std::size_t first = 0; first < programs.size(); first += per_file) {
        std::string text = "#include \"ps2/vu_ops.hpp\"\n\nnamespace gen {\n\nusing namespace ps2;\nusing namespace ps2::vuops;\n\n";
        for (std::size_t i = first; i < std::min(programs.size(), first + per_file); ++i) {
            std::string name;
            text += generate(programs[i], name);
            names.push_back(name);
        }
        text += "}\n";
        std::ofstream(out_dir / std::format("vu1_{:03}.cpp", first / per_file)) << text;
    }
    std::string table = "#include \"ps2/vu_ops.hpp\"\n\nnamespace gen {\n";
    for (const auto &n : names) table += std::format("void {}(ps2::Vu0Regs &r, std::uint8_t *mem);\n", n);
    table += "\nconst ps2::vu::Program kVuPrograms[] = {\n";
    for (std::size_t i = 0; i < programs.size(); ++i) table += std::format("    {{0x{:016X}ull, {}}},\n", programs[i].key, names[i]);
    if (programs.empty()) table += "    {0, nullptr},\n";
    table += std::format("}};\n\n}}\n\nvoid register_generated_vu() {{ ps2::vu::register_programs(gen::kVuPrograms, {}u); }}\n", programs.size());
    std::ofstream(out_dir / "vu1_table.cpp") << table;
    std::printf("%zu VU1 programs, %zu of them jump targets\n", programs.size(), programs.size() - recorded);
    return 0;
}
