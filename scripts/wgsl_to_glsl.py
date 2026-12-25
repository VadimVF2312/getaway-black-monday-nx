"""usage: wgsl_to_glsl.py <gs.wgsl> <out.glsl>
Translates the renderer's compute shader to GLSL 4.30. It covers the subset gs.wgsl uses, not WGSL in general.
Every entry point ends up in its own #ifdef ENTRY_<name>."""
import re, sys

BASE = {'u32': 'uint', 'i32': 'int', 'f32': 'float', 'bool': 'bool', 'vec3<u32>': 'uvec3', 'vec3<i32>': 'ivec3', 'vec4<f32>': 'vec4', 'vec4<u32>': 'uvec4'}
RENAME = {'out': 'out_v', 'sample': 'sample_tex', 'fixed': 'fixed_v', 'cache': 'cache_v', 'table': 'table_v', 'step': 'step_v', 'common': 'common_v'}
src = re.sub(r'//[^\n]*', '', open(sys.argv[1], encoding='utf-8').read())
for k, v in RENAME.items(): src = re.sub(r'\b%s\b' % k, v, src)
typ = lambda t: BASE.get(t.strip(), t.strip())

structs, funcs, scope = {}, {'clamp': None, 'min': None, 'max': None, 'abs': None, 'floor': 'float', 'round': 'float'}, {}
for m in re.finditer(r'struct (\w+) \{(.*?)\n\}', src, re.S):
    structs[m[1]] = {f[0]: typ(f[1]) for f in re.findall(r'(\w+): ([^,\n]+),', m[2])}
for m in re.finditer(r'\bfn (\w+)\(([^{]*?)\)(?: -> (\w+(?:<\w+>)?))? \{', src): funcs[m[1]] = typ(m[3]) if m[3] else 'void'
for n in ('vram', 'tables', 'data', 'clut', 'scratch', 'cache_v', 'decoded'): scope[n] = 'uint[]'
for m in re.finditer(r'^(?:const|override) (\w+): (\w+)', src, re.M): scope[m[1]] = typ(m[2])

def close(s, i):
    pair = {'(': ')', '[': ']', '{': '}'}; o, c, d = s[i], pair[s[i]], 0
    for j in range(i, len(s)):
        d += (s[j] == o) - (s[j] == c)
        if d == 0: return j
    raise ValueError(s[i:i + 60])

def infer(e, names):
    """Type of an expression: bool if it compares at the top level, else the type of its first operand."""
    e = e.strip(); d = 0; flat = ''
    for ch in e:
        if ch in '([': d += 1
        if d == 0: flat += ch
        if ch in ')]': d -= 1
    bare = flat.replace('>>', '').replace('<<', '')
    if re.search(r'==|!=|<|>|&&|\|\||!', bare): return 'bool'
    e = e.lstrip('-~ ')
    if e[0] == '(': t, i = infer(e[1:close(e, 0)], names), close(e, 0) + 1
    else:
        m = re.match(r'0x[0-9A-Fa-f]+u?|\d+\.\d+|\d+u?|\w+', e); w, i = m[0], m.end()
        if w in ('true', 'false'): return 'bool'
        if w[0].isdigit(): return 'float' if '.' in w else 'uint' if w.endswith('u') else 'int'
        if e[i:i + 1] == '(':
            j = close(e, i)
            if w in ('uint', 'int', 'float', 'uvec3', 'ivec3', 'vec4', 'uvec4') or w in structs: t = w
            elif w == 'uintBitsToFloat': t = 'float'
            else:
                t = funcs[w]
                if t is None: t = infer(e[i + 1:j].split(',')[0] if '(' not in e[i + 1:j].split(',')[0] else e[i + 1:j], names)
            i = j + 1
        else: t = names[w]
    while i < len(e):
        if e[i] == '[': t, i = t.replace('[]', ''), close(e, i) + 1
        elif e[i] == '.':
            m = re.match(r'\.(\w+)', e[i:]); i += m.end()
            t = structs[t][m[1]] if t in structs else {'uvec3': 'uint', 'ivec3': 'int', 'vec4': 'float', 'uvec4': 'uint'}[t]
        else: break
    return t

def atomics(s):
    s = re.sub(r'atomic(And|Or)\(&', r'atomic\1(', s)
    while (i := s.find('atomicLoad(&')) >= 0:
        j = close(s, i + 10); s = s[:i] + s[i + 12:j] + s[j + 1:]
    return re.sub(r'atomicStore\(&(vram\[\w+\]), (.*?)\);', r'\1 = \2;', s)

def switches(s):
    s = re.sub(r'switch ([^{]+?) \{', r'switch (\1) {', s)
    at = 0
    while m := re.compile(r'(?m)^(\s*)(case [^{:]+|default) \{').search(s, at):
        end = close(s, m.end() - 1)
        labels = 'default:' if m[2] == 'default' else ' '.join('case %s:' % c.strip() for c in m[2][5:].split(','))
        s = s[:m.start()] + m[1] + labels + ' {' + s[m.end():end].rstrip() + '\n' + m[1].lstrip('\n') + '    break;\n' + m[1].lstrip('\n') + s[end:]
        at = m.start() + len(m[1]) + len(labels)
    return s

def body(text, names):
    text = atomics(text)
    text = re.sub(r'bitcast<f32>', 'uintBitsToFloat', text)
    text = re.sub(r'vec3<u32>', 'uvec3', text); text = re.sub(r'vec3<i32>', 'ivec3', text); text = re.sub(r'vec4<f32>', 'vec4', text); text = re.sub(r'vec4<u32>', 'uvec4', text)
    text = re.sub(r'\b(u32|i32|f32)\(', lambda m: BASE[m[1]] + '(', text)
    text = text.replace('storageBarrier();', 'memoryBarrierBuffer(); barrier();')
    def declare(m):
        name, given, value = m[1], m[2], m[3]
        t = typ(given) if given else infer(value, names)
        names[name] = t
        return '%s %s%s;' % (t, name, ' = ' + value if value else '')
    text = re.sub(r'\b(?:let|var) (\w+)(?:: (\w+))?(?: = ([^;]+))?;', declare, text)
    return re.sub(r'\bround\(', 'roundEven(', switches(text))

out = ['''#ifndef PS2_DEFER
#define PS2_DEFER 0u
#endif
layout(std140, binding = 0) uniform Params { uvec4 v[16]; } params;
layout(std430, binding = 0) coherent buffer B0 { uint vram[]; };
layout(std430, binding = 1) readonly buffer B1 { uint tables[]; };
layout(std430, binding = 2) readonly buffer B2 { uint data[]; };
layout(std430, binding = 3) coherent buffer B3 { uint clut[]; };
layout(std430, binding = 4) buffer B4 { uint scratch[]; };
layout(std430, binding = 5) readonly buffer B5 { uint cache_v[]; };
layout(std430, binding = 6) buffer B6 { uint decoded[]; };
''']
protos, bodies = [], [] # GLSL wants a function declared before its first call
token = re.compile(r'(?m)^struct (?P<s>\w+) \{|^(?:const|override) (?P<c>\w+): (?P<ct>\w+) = (?P<cv>[^;]+);|^var<private> (?P<p>\w+): (?P<pt>\w+)(?: = (?P<pv>[^;]+))?;|^(?:@compute @workgroup_size\((?P<w>[^)]+)\)\n)?fn (?P<f>\w+)\(')
for m in token.finditer(src):
    if m['s']:
        if m['s'] != 'Params': out.append('struct %s {\n%s};\n' % (m['s'], ''.join('    %s %s;\n' % (t, n) for n, t in structs[m['s']].items())))
    elif m['c']:
        out.append('#define %s PS2_%s' % (m['c'], m['c']) if m[0].startswith('override') else 'const %s %s = %s;' % (typ(m['ct']), m['c'], m['cv']))
    elif m['p']:
        scope[m['p']] = typ(m['pt']); out.append('%s %s%s;' % (typ(m['pt']), m['p'], ' = ' + m['pv'] if m['pv'] else ''))
    else:
        i = m.end() - 1; j = close(src, i); k = src.index('{', j); e = close(src, k)
        names = dict(scope); args = []
        for a in re.findall(r'(?:@builtin\((\w+)\) )?(\w+): (\w+(?:<\w+>)?)', src[i:j]):
            names[a[1]] = typ(a[2]); args.append(a)
        text = body(src[k + 1:e], names)
        if m['w']:
            size = [x.strip() for x in m['w'].split(',')] + ['1', '1']
            builtin = {'global_invocation_id': 'gl_GlobalInvocationID', 'local_invocation_index': 'gl_LocalInvocationIndex', 'workgroup_id': 'gl_WorkGroupID', 'local_invocation_id': 'gl_LocalInvocationID'}
            head = ''.join('\n    %s %s = %s;' % (typ(t), n, builtin[b]) for b, n, t in args)
            bodies.append('#ifdef ENTRY_%s\nlayout(local_size_x = %s, local_size_y = %s, local_size_z = %s) in;\nvoid main() {%s%s}\n#endif\n' % (m['f'], *size[:3], head, text))
        else:
            head = '%s %s(%s)' % (funcs[m['f']], m['f'], ', '.join('%s %s' % (typ(t), n) for _, n, t in args))
            protos.append(head + ';')
            bodies.append('%s {%s}\n' % (head, text))
text = '\n'.join(out + protos + [''] + bodies)

# On the GPU, plain memory is slow to read and long programs are slow to run. So the swizzle tables and draw setups
# are read as uniforms, and whatever a batch's setups have in common (the K_ macros) becomes a constant.
def swap(a, b, n=1):
    global text
    assert text.count(a) == n, (text.count(a), a)
    text = text.replace(a, b)

swap('layout(std430, binding = 1) readonly buffer B1 { uint tables[]; };', """layout(std140, binding = 1) uniform U1 { uvec4 setup_words[4096]; };
layout(std140, binding = 2) uniform U2 { uvec4 table_a[3584]; };
layout(std140, binding = 3) uniform U3 { uvec4 table_b[2048]; };
#ifndef K_FLAGS_MASK
#define K_FLAGS_MASK 0u
#define K_FLAGS 0u
#define K_MODES_MASK 0u
#define K_MODES 0u
#endif
#ifdef K_FPSM
#define FPSM(s) K_FPSM
#define FRAME_PSM K_FPSM
#define DEPTH_PSM K_ZPSM
#else
#define FPSM(s) (s).fpsm
#define FRAME_PSM prm(9u)
#define DEPTH_PSM prm(12u)
#endif
#ifdef K_TPSM
#define TPSM(s) K_TPSM
#else
#define TPSM(s) (s).tpsm
#endif
#ifdef K_DECODED
#define DECODED(s) K_DECODED
#else
#define DECODED(s) ((s).dec != 0xFFFFFFFFu)
#endif
#ifdef K_KIND
#define KIND(v) K_KIND
#else
#define KIND(v) v
#endif""")
if 'ENTRY_raster' in text: pass
text, n = re.subn(r'tables\[([\w.]+) \+ ([^\n]*?)\](?=;| \+|\))', r'table_at(\1, \2)', text)
assert n >= 14 and 'tables[' not in text, n
swap(protos[0], """// Picks the component by comparison: the Switch's driver misreads a uniform vector indexed by a variable.
uint table_word(uvec4 v, uint c) {
#if defined(PS2_EMULATE) && PS2_EMULATE == 3
    return v.x;
#else
    return c < 2u ? (c == 0u ? v.x : v.y) : (c == 2u ? v.z : v.w);
#endif
}
uint table_at(uint base, uint i) {
    if (base == T_OFF4) return (table_word(table_b[i >> 3u], (i >> 1u) & 3u) >> ((i & 1u) * 16u)) & 0xFFFFu;
    i += base;
    return (table_word(table_a[i >> 3u], (i >> 1u) & 3u) >> ((i & 1u) * 16u)) & 0xFFFFu;
}
""" + protos[0])
i = text.index('Setup load_setup(uint at) {'); j = close(text, text.index('{', i))
load = re.sub(r'data\[at \+ (\d+)u\]', lambda m: 'setup_words[(at >> 2u) + %du][%d]' % divmod(int(m[1]), 4), text[i:j]).replace('data[at]', 'setup_words[at >> 2u][0]')
load = load.replace('    s.tf = fmt_of(', '#ifndef K_TPSM\n    s.tf = fmt_of(')
load = re.sub(r'(s\.tf = [^\n]*\n)', r'\1#endif\n', load)
text = text[:i] + '@LOAD@' + text[j:]
text = re.sub(r'\b(s|cur|look)\.fpsm\b', r'FPSM(\1)', text)
text = re.sub(r'\b(s|cur)\.tpsm\b', r'TPSM(\1)', text)
swap('fmt_of(prm(9u),', 'fmt_of(FRAME_PSM,')
swap('if (prm(9u) ==', 'if (FRAME_PSM ==')
swap('fmt_of(prm(12u),', 'fmt_of(DEPTH_PSM,')
text = text.replace('addr(s.tf,', 'addr(TEXTURE_FORMAT(s),')
swap('@LOAD@', load)
swap('uint table_at(', """#ifdef K_TPSM
#define TEXTURE_FORMAT(s) fmt_of(K_TPSM, (s).tbp, (s).tbw)
#else
#define TEXTURE_FORMAT(s) (s).tf
#endif
uint table_at(""")
swap('(s.dec != 0xFFFFFFFFu)', '(DECODED(s))')
swap('    return (s.flags & f) != 0u;', '    if ((K_FLAGS_MASK & f) != 0u) return (K_FLAGS & f) != 0u;\n    return (s.flags & f) != 0u;')
swap('    return (s.modes >> shift) & ((1u << bits) - 1u);', '    if ((K_MODES_MASK >> shift & 1u) != 0u) return (K_MODES >> shift) & ((1u << bits) - 1u);\n    return (s.modes >> shift) & ((1u << bits) - 1u);')
swap('uint kind = kind_word;', 'uint kind = KIND(kind_word);', 2)
for word in ('data[at]', 'data[at + 3u]', 'data[at + 7u]'):
    n = int(word[10] if '+' in word else 0)
    field = {0: 'flags', 3: 'fpsm', 7: 'modes'}[n]
    text, times = re.subn(r'(look\)?\.%s|FPSM\(look\)) = %s;' % (field, re.escape(word)), 'look.%s = setup_words[(at >> 2u) + %du][%d];' % (field, n // 4, n % 4), text)
    assert times == 1, (word, times)

# Rounding. PS2_EMULATE imitates the Switch's GPU on a PC: 1 without the corrections, 2 with them.
swap('    return a * b - c * d;', """#if defined(PS2_EMULATE) && PS2_EMULATE == 1
    return fma(a, b, -(c * d));
#else
    precise float r = a * b - c * d;
    return r;
#endif""")
swap('    return a / b;', """#ifdef PS2_EMULATE
    return a * uintBitsToFloat(floatBitsToUint(1.0 / b) - 1u);
#else
    return a / b;
#endif""")
swap('uin + TEXEL_SLACK', 'uin + SLACK')
swap('vin + TEXEL_SLACK', 'vin + SLACK')
swap('uint sample_', 'uint sample_') if False else None
i = text.index('uint table_at(')
text = text[:i] + """#if defined(PS2_EMULATE) && PS2_EMULATE == 1
#define SLACK 0.0
#else
#define SLACK TEXEL_SLACK
#endif
""" + text[i:]
for name in ('float w0', 'float w1', 'float c2', 'float w2', 'float dz', 'float su', 'float sv', 'vec4 t', 'vec4 c'):
    text, n = re.subn(r'(\n +)' + name + ' = ', r'\1precise ' + name + ' = ', text)
    assert n >= 1, name

# Whole vectors move several times faster than single words.
i = text.index('    for (uint n = 0u; n < 16u;'); j = close(text, text.index('{', i))
text = text[:i] + """    base >>= 2u;
    at >>= 2u;
    for (uint n = 0u; n < 4u; n++) scratch_4[at + n] = vram_4[base + n];""" + text[j + 1:]
swap('layout(std430, binding = 0) coherent buffer B0 { uint vram[]; };', """#ifdef ENTRY_snapshot
layout(std430, binding = 0) coherent buffer B0V { uvec4 vram_4[]; };
layout(std430, binding = 4) buffer B4V { uvec4 scratch_4[]; };
#endif
layout(std430, binding = 0) coherent buffer B0 { uint vram[]; };""")
swap('layout(std430, binding = 2) readonly buffer B2 { uint data[]; };', """layout(std430, binding = 2) readonly buffer B2 { uint data[]; };
#ifdef ENTRY_raster
layout(std430, binding = 2) readonly buffer B2V { uvec4 data_4[]; };
#endif""")
i = text.index('uvec4 quad(uint p, uint i) {'); j = close(text, text.index('{', i))
text = text[:i] + '''uvec4 quad(uint p, uint i) {
#ifdef ENTRY_raster
    return data_4[(p >> 2u) + i];
#else
    return uvec4(0u);
#endif
''' + text[j:]
open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(text)
