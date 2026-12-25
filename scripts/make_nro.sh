#!/usr/bin/env bash
# Builds getawaybm.nro from your own copy of The Getaway: Black Monday (USA, SCUS_974.08).
set -euo pipefail
readonly EXECUTABLE=SCUS_974.08
readonly SHA256=7cf110b2ca4ef9ec54a21fb713119143941eea3bd4784e06decb3c40e324b037

usage() {
  cat <<'EOF'
usage: scripts/make_nro.sh <game.iso | game.bin | game.cue | game.zip | extracted disc folder> [options]

Reads the game's executable from a disc image you own, translates its code to
C++ and builds dist/getawaybm.nro. Nothing is downloaded, unless you ask for it
with --install-deps.

options:
  --install-deps  install the missing devkitPro packages with pacman first
  --sd FOLDER     also copy the NRO and the disc's files to FOLDER, laid out as
                  for the root of the SD card (needs about 4 GB)
  --clean         translate and build everything from scratch
EOF
}

cd "$(dirname "$0")/.."
source_path=""; sd=""; install=0; clean=0
while [ $# -gt 0 ]; do
  case "$1" in
    --install-deps) install=1 ;;
    --sd) [ $# -ge 2 ] || { usage; exit 2; }; sd="$2"; shift ;;
    --clean) clean=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) [ -z "$source_path" ] || { echo "more than one disc given" >&2; exit 2; }; source_path="$1" ;;
  esac
  shift
done
[ -n "$source_path" ] || { usage; exit 2; }
if command -v cygpath > /dev/null; then
  source_path=$(cygpath -u "$source_path")
  [ -z "$sd" ] || sd=$(cygpath -u "$sd")
fi
[ -e "$source_path" ] || { echo "not found: $source_path" >&2; exit 1; }

echo "== [1/5] tools"
devkit=/opt/devkitpro
[ -d "$devkit/devkitA64" ] || devkit=/c/devkitPro
if [ "$install" = 1 ]; then
  pacman=pacman
  command -v dkp-pacman > /dev/null && pacman=dkp-pacman
  packages=(switch-dev switch-sdl2 switch-mesa switch-glad)
  # devkitPro's own shell on Windows brings the rest too; elsewhere they come from the system.
  if [ "$(uname -o 2> /dev/null)" = Msys ]; then packages+=(gcc cmake ninja python); fi
  "$pacman" -S --needed "${packages[@]}"
fi
missing=()
for tool in cmake ninja; do command -v "$tool" > /dev/null || missing+=("$tool"); done
python=$(command -v python3 || command -v python || true)
[ -n "$python" ] || missing+=(python)
[ -x "$devkit/devkitA64/bin/aarch64-none-elf-g++" ] || [ -x "$devkit/devkitA64/bin/aarch64-none-elf-g++.exe" ] || missing+=(switch-dev)
[ -f "$devkit/portlibs/switch/lib/libSDL2.a" ] || missing+=(switch-sdl2)
[ -f "$devkit/portlibs/switch/lib/libEGL.a" ] || missing+=(switch-mesa)
if [ ${#missing[@]} -gt 0 ]; then
  echo "missing: ${missing[*]}" >&2
  echo "Install devkitPro (https://devkitpro.org/wiki/Getting_Started), then run this again with --install-deps." >&2
  exit 1
fi
. scripts/cxx.sh
if [ "$clean" = 1 ]; then rm -rf build/tools build/switch generated/getaway-bm games/getaway-bm/disc games/getaway-bm/vu1; fi
cmake -S . -B build/tools -G Ninja -DCMAKE_BUILD_TYPE=Release "${cxx_flags[@]}" > /dev/null
cmake --build build/tools --target eerecomp vurecomp

echo "== [2/5] disc"
game=games/getaway-bm
mkdir -p "$game/disc" "$game/vu1" generated/getaway-bm
image=""; unpacked=""
trap '[ -z "$unpacked" ] || rm -f "$unpacked"' EXIT
elf="$game/disc/$EXECUTABLE"
if [ -d "$source_path" ]; then
  found=$(find "$source_path" -maxdepth 1 -iname "$EXECUTABLE" | head -1)
  [ -n "$found" ] || { echo "no $EXECUTABLE in $source_path" >&2; exit 1; }
  cp "$found" "$elf"
else
  image="$source_path"
  case "${source_path,,}" in
    *.zip|*.bin|*.cue|*.img)
      unpacked="$game/disc.iso.tmp"
      "$python" -I scripts/disc.py iso "$source_path" "$unpacked"
      image="$unpacked" ;;
  esac
  "$python" -I scripts/disc.py extract "$image" "$game/disc" "$EXECUTABLE"
fi
[ -f "$elf" ] || { echo "no $EXECUTABLE on this disc: only the USA release is supported" >&2; exit 1; }
[ "$(sha256sum "$elf" | cut -d' ' -f1)" = "$SHA256" ] || { echo "$EXECUTABLE is not the file this port was made for: the dump is damaged or modified" >&2; exit 1; }

echo "== [3/5] machine code to C++"
touch "$game/entries.txt"
# Translated aside and copied only where it differs, so that a second run rebuilds nothing.
fresh=generated/getaway-bm.new
rm -rf "$fresh"; mkdir -p "$fresh"
build/tools/eerecomp "$elf" --entries "$game/entries.txt" --out "$fresh" | tail -1
"$python" -I scripts/vu1_programs.py "$elf" "$game/vu1"
build/tools/vurecomp "$game/vu1" "$fresh" | tail -1
for f in "$fresh"/*; do
  to="generated/getaway-bm/${f##*/}"
  cmp -s "$f" "$to" || cp "$f" "$to"
done
for f in generated/getaway-bm/*; do [ -e "$fresh/${f##*/}" ] || rm -f "$f"; done
rm -rf "$fresh"

echo "== [4/5] NRO (the first build takes 10 to 15 minutes)"
./scripts/build_switch.sh

echo "== [5/5] SD card files"
if [ -n "$sd" ]; then
  mkdir -p "$sd/switch/getawaybm/disc"
  cp dist/getawaybm.nro "$sd/switch/getawaybm/"
  if [ -n "$image" ]; then "$python" -I scripts/disc.py extract "$image" "$sd/switch/getawaybm/disc" --limit 0
  else cp -r "$source_path"/. "$sd/switch/getawaybm/disc/"; fi
  echo "copy the contents of $sd to the root of the SD card"
else
  echo "skipped (--sd FOLDER makes them)"
fi
echo "Done: dist/getawaybm.nro"
