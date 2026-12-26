"""usage: vu1_programs.py <SCUS_974.08> <out dir>
Rebuilds the VU1 programs vurecomp translates from the game's own executable.
The list below holds only where each piece lies in that file and where the game uploads it in VU1 memory:
these were seen while the game ran, some on top of what an earlier program left behind. The file holds more
programs, for scenes nobody recorded; found() takes those from the upload commands in front of them."""
import hashlib, os, struct, sys

SIZE = 16384
# name: (sha256 of the finished 16 KB, [(VU1 address, file offset, bytes), ...])
PROGRAMS = {
    '05407ECAF3883BC5_0010': ('53014d178c266c5108263c5db70fd641f478b2df9b58fbd3ad1900ab2882d8c4', [(0, 3510680, 664), (664, 3641616, 48), (712, 3514832, 1336), (2048, 3516176, 1248), (3296, 3574560, 800), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    'A931857F90A43BA1_0800': ('811be2ad5c07429eb1bb725ca0d4f7a32babe87cf012852a735553ef7c6f78bc', [(0, 3514120, 2048), (2048, 3516176, 1248), (3296, 3574560, 800), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    'AAD972B6E71C47A7_0000': ('395e777baecfebadac1892357fe088992a2134816d4d9a6dcad33ea789668e13', [(0, 3583240, 2048), (2048, 3585296, 2048), (4096, 3587352, 2048), (6144, 3589408, 2048), (8192, 3591464, 2048), (10240, 3593520, 1968)]),
    'D10B0CDF7BF79AAC_0000': ('0d6a22cb02329b6e356f8129ce380bd9c3b95010b653df7f0d031c77eb5c6eec', [(0, 3640952, 712), (712, 3571968, 1336), (2048, 3573312, 2048), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    'D1C0C3E6F92C7EE8_0000': ('fa2deb9e60502caa7c1c5669cf7e90b534cbd8e089684b5423c1b10d7c1a99de', [(0, 3543672, 2048), (2048, 3545728, 2048), (4096, 3547784, 2048), (6144, 3549840, 2048), (8192, 3551896, 1112)]),
    'E10DF942A926C3F7_00B0': ('0d6a22cb02329b6e356f8129ce380bd9c3b95010b653df7f0d031c77eb5c6eec', [(0, 3640952, 712), (712, 3571968, 1336), (2048, 3573312, 2048), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    'F1F20BDE184020C7_0000': ('4c957c0646414d57912d3ea0c062a0c218b645f8e8ac665f8a18ed66c16fbdbd', [(0, 3571256, 2048), (2048, 3573312, 2048), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    'FCF2B672D32E3E16_0000': ('811be2ad5c07429eb1bb725ca0d4f7a32babe87cf012852a735553ef7c6f78bc', [(0, 3514120, 2048), (2048, 3516176, 1248), (3296, 3574560, 800), (4096, 3575368, 2048), (6144, 3577424, 2048), (8192, 3579480, 2048), (10240, 3581536, 1120)]),
    '020D62DE806C85CD_0000': ('9963f8d2f947afb85a048b3685f88992b31fd5bc90714c8e83d1bb2da8324eeb', [(8, 3541952, 1680), (1688, 3562528, 360), (2048, 3562896, 2048), (4096, 3564952, 2048), (6144, 3567008, 2048), (8192, 3569064, 2048), (10240, 3571120, 96), (10336, 3581632, 1024), (11360, 3594640, 840)]),
    '05ED579B0E6388C8_0000': ('9080f9ba928b1cee1e12dbd4a63fe7b158347a270cbb9e7d58fd935799f1bbe8', [(8, 3525680, 2040), (2048, 3527728, 2048), (4096, 3529784, 2048), (6144, 3531840, 2048), (8192, 3533896, 40), (8232, 3579520, 2008), (10240, 3581536, 1120), (11360, 3594640, 840)]),
    '4F5E9B33E0DB9AA4_0000': ('d976e2541a2c16ebfd039862fe90ce206f5f9d4dcff62d5b94f5ac96ee4df576', [(8, 3517472, 2040), (2048, 3519520, 2048), (4096, 3521576, 2048), (6144, 3523632, 2000), (8144, 3569304, 56), (8200, 3569072, 2040), (10240, 3571120, 96), (10336, 3581632, 1024), (11360, 3594640, 840)]),
    '7D060489B0FDF464_0000': ('1ac4519f11f9f68f0f1afdb36355676d3733fbe4b350a64a3be0753790362952', [(8, 3553056, 2040), (2048, 3555104, 2048), (4096, 3557160, 2048), (6144, 3559216, 1584), (7728, 3590992, 464), (8192, 3591464, 2048), (10240, 3593520, 1960)]),
    '9D5FCC16B36764BA_00E0': ('ba155fd739f841b263a7c3bad0e8093c551d700acf5ba19d4fa25bbad8d17c08', [(0, 3640952, 712), (712, 3583952, 1336), (2048, 3585296, 2048), (4096, 3587352, 2048), (6144, 3589408, 2048), (8192, 3591464, 2048), (10240, 3593520, 1960)]),
    'B797F9E824F16AE3_0000': ('7b6e75ae5ae450fa6d31d781647246535765de6a2afb0f85866b86445c34fe9a', [(8, 3582704, 496), (504, 3641456, 208), (712, 3583952, 1336), (2048, 3585296, 2048), (4096, 3587352, 2048), (6144, 3589408, 2048), (8192, 3591464, 2048), (10240, 3593520, 1960)]),
    'D4039B54D34C378E_0000': ('cff57d45f8dfac7a7bada5c969046d7b63c4f87be9ee6db04bba5e726dc9bd6a', [(8, 3560848, 2040), (2048, 3562896, 2048), (4096, 3564952, 2048), (6144, 3567008, 2048), (8192, 3569064, 2048), (10240, 3571120, 96), (10336, 3581632, 1024), (11360, 3594640, 840)]),
}


def uploads(elf):
    """(offset, VU1 address, bytes) of every MPG command followed by code"""
    at = 0
    while at + 8 <= len(elf):
        command, = struct.unpack_from('<I', elf, at)
        size, to = ((command >> 16 & 255) or 256) * 8, (command & 0xFFFF) * 8
        if command >> 24 == 0x4A and at % 8 == 4 and to + size <= SIZE and at + 4 + size <= len(elf):
            upper = [struct.unpack_from('<I', elf, at + 8 + i)[0] for i in range(0, size, 8)]
            if not any(u >> 25 & 3 for u in upper) and any(u & 0x7FFFFFF == 0x2FF for u in upper):
                yield at + 4, to, size
                at += 4 + size
                continue
        at += 4


def found(elf):
    """name, memory of every program and each place in it that a start can be at"""
    programs = []
    for at, to, size in uploads(elf):
        last = programs[-1] if programs else None
        if last and to and to == len(last[1]) and at - last[2] <= 32:
            last[1] += elf[at:at + size]
            last[2] = at + size
        elif to == 0:
            programs.append([at, bytearray(elf[at:at + size]), at + size])
    for at, code, _ in programs:
        words = [struct.unpack_from('<II', code, i) for i in range(0, len(code), 8)]
        entries = {0}
        for i in range(0, len(words), 2):  # a table of branches at the start
            if words[i][0] >> 25 != 0x20:
                break
            entries.add(i * 8)
        entries.update((i + 2) * 8 for i, w in enumerate(words) if w[1] >> 30 & 1 and i + 2 < len(words))  # MSCNT goes on after an end
        for entry in sorted(entries):
            yield 'mpg%06X_%04X' % (at, entry), bytes(code).ljust(SIZE, b'\0')


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], 'rb') as f:
        elf = f.read()
    os.makedirs(sys.argv[2], exist_ok=True)
    for name, (digest, pieces) in PROGRAMS.items():
        memory = bytearray(SIZE)
        for to, at, size in pieces:
            memory[to:to + size] = elf[at:at + size]
        if len(memory) != SIZE or hashlib.sha256(memory).hexdigest() != digest:
            sys.exit('%s does not come out right: is this really SCUS_974.08?' % name)
        with open(os.path.join(sys.argv[2], name + '.bin'), 'wb') as out:
            out.write(memory)
    more = 0
    for name, memory in found(elf):
        with open(os.path.join(sys.argv[2], name + '.bin'), 'wb') as out:
            out.write(memory)
        more += 1
    print('%d VU1 programs, %d more starts found in the file' % (len(PROGRAMS), more))


if __name__ == '__main__':
    main()
