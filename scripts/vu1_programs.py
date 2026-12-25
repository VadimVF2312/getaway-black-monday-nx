"""usage: vu1_programs.py <SCUS_974.08> <out dir>
Rebuilds the VU1 programs vurecomp translates from the game's own executable.
The list below holds only where each piece lies in that file and where the game uploads it in VU1 memory."""
import hashlib, os, sys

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
}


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
    print('%d VU1 programs' % len(PROGRAMS))


if __name__ == '__main__':
    main()
