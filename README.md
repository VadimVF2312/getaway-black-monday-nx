# The Getaway: Black Monday — static recompilation for Nintendo Switch

A study project that translates the PlayStation 2 game **The Getaway: Black Monday** (NTSC, `SCUS_974.08`) to C++ ahead of time and runs it as a Switch homebrew NRO. A Windows build serves as the test bench.

**No game data is in this repository.** It holds source code only. The translated code (`generated/`), the captured VU programs (`games/`) and the finished NRO are made from the game and stay on your machine. You need your own copy of the disc.

## Based on

- [ps2-web-recomp](https://github.com/snuri00/ps2-web-recomp) by snuri00, the original recompiler and runtime. Its README is kept as [README.upstream.md](README.upstream.md).
- A port of True Crime: New York City made from it, whose README is kept as [README.truecrime.md](README.truecrime.md).

## State

- The PC build gets through the menus and opening into gameplay.
- On the Switch the game runs, but gameplay was measured at 20 to 32 fps with builds gpu-8 and gpu-10. Build gpu-12 changes two things and has not been measured on a console yet:
  - Triangles go to the GPU's own rasterizer instead of compute shaders (taken from the port of the first The Getaway). The picture differs slightly from the exact one; `renderer=exact` in settings.ini draws every pixel as the PlayStation 2 does, slower.
  - All VU1 programs in the game's executable are translated. Before, seven of those the opening scenes use ran in an interpreter. Should one still be missing, the Switch build saves it to `/switch/getawaybm/vu1` and names it in the log.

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
