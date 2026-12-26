# The Getaway: Black Monday — static recompilation for Nintendo Switch

A study project that translates the PlayStation 2 game **The Getaway: Black Monday** (NTSC, `SCUS_974.08`) to C++ ahead of time and runs it as a Switch homebrew NRO. A Windows build serves as the test bench.

**No game data is in this repository.** It holds source code only. The translated code (`generated/`), the captured VU programs (`games/`) and the finished NRO are made from the game and stay on your machine. You need your own copy of the disc.

## Based on

- [ps2-web-recomp](https://github.com/snuri00/ps2-web-recomp) by snuri00, the original recompiler and runtime. Its README is kept as [README.upstream.md](README.upstream.md).
- A port of True Crime: New York City made from it, whose README is kept as [README.truecrime.md](README.truecrime.md).

## State

- The PC build gets through the menus and opening into gameplay.
- On the Switch the game runs, but not at full speed yet. The opening scenes went from 20 to 32 fps with build gpu-10 to 36 to 53 with gpu-12 (handheld, scale 1; 60 is full speed), a night scene with a car runs at 31 to 36. Build gpu-12 changed two things:
  - Triangles go to the GPU's own rasterizer instead of compute shaders (taken from the port of the first The Getaway). The picture differs slightly from the exact one; `renderer=exact` in settings.ini draws every pixel as the PlayStation 2 does, slower.
  - All VU1 programs in the game's executable are translated. Before, seven of those the opening scenes use ran in an interpreter. Should one still be missing, the Switch build saves it to `/switch/getawaybm/vu1` and names it in the log.
- Build gpu-13 copies fewer finished buffers back to the console's memory: only for texels a sprite really reads, not for the whole declared texture (43% of the copies left in the opening at scale 1; less gain at 1.5, none at 2). On the console the opening scenes gained about 8%, the night scene nothing: there the processor is the limit.
- Build gpu-14 takes work off the processor. Translated VU1 programs keep registers and flags in local variables instead of memory, and the usual vertex packets have a short path of their own. On the PC both take about half the time in the night scene, with identical frames. On the console the night scene went from 32-36 to 40-43, the opening scenes stayed at about 46: there the GPU is the limit.
- Build gpu-15 goes on with that for the processor of the Switch. The VU1 accumulator is clamped once at the end of a chain of multiply-adds instead of after every step, division is done in single precision, and registers written again with the value they have no longer start a new setup. Triangles and lines that join a batch as they are take a short path. On the PC the night scene spends 31% less time in VU1 programs and 15% less in drawing, with identical frames. On the console the night scene runs at 43-61.
- Build gpu-15.1 fixes a stop at the start of the first mission (`missing code at 0x002FAE30`). The translator missed more than 2300 entry points, among them short functions only called through pointers; it now takes everything that follows the end of a function.

## How it works

- `recomp/`: `eerecomp` translates the main processor's code to C++, `vurecomp` the VU1 programs.
- `runtime/`: the rest of the console. The GS is drawn with OpenGL (`runtime/src/gs/gpu`): `hardware.inc` hands triangles and sprites to the rasterizer, compute shaders do the rest and the exact mode.
- `host/`: the Windows and Switch programs around it.

## Building the NRO

You need devkitPro and a dump of your own USA disc (`SCUS_974.08`; other releases are refused). The kit does the rest: it takes the executable from the image, translates it to C++, rebuilds the VU1 programs and compiles everything.

1. Install [devkitPro](https://devkitpro.org/wiki/Getting_Started).
2. Windows: drop the disc image on `make_nro.cmd`, or run

   ```
   .\make_nro.cmd "D:\dumps\game.iso" --install-deps --sd sdcard
   ```

   Linux (not tested yet):

   ```
   scripts/make_nro.sh game.iso --install-deps --sd sdcard
   ```

3. The result is `dist/getawaybm.nro`. With `--sd` the folder `sdcard` also holds the disc's files, ready to be copied to the root of the SD card (about 4 GB).

`--install-deps` installs the devkitPro packages that are missing; leave it out once they are there. An `.iso`, `.bin`, `.cue`, `.zip` or a folder with the disc's files will do. The first build takes 10 to 15 minutes, later ones only redo what changed.

Without `--sd`, put the files yourself: the NRO in `/switch/getawaybm/`, the disc's files in `/switch/getawaybm/disc/`.

**Please do not share the finished NRO**: it contains code translated from the game.

## Windows test build

`scripts/build_pc.cmd` (Visual Studio 2022 with clang-cl) needs the code the kit left in `generated/getaway-bm`; set `SDL2_ROOT` to an unpacked SDL2 development package to get a window. `scripts/check_pc.ps1` runs the build and compares its frames with an earlier run.

## License

MIT, see [LICENSE](LICENSE).
