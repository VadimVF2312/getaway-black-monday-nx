#!/usr/bin/env bash
# Builds build/switch/ps2run.nro and copies it to dist/getawaybm.nro
set -euo pipefail
cd "$(dirname "$0")/.."
# Always spell the path the same way: CMake drops its cache and rebuilds everything when it changes.
export DEVKITPRO=/opt/devkitpro
[ -d "$DEVKITPRO/devkitA64" ] || export DEVKITPRO=/c/devkitPro
export DEVKITA64="$DEVKITPRO/devkitA64"
export PATH="$DEVKITPRO/tools/bin:$DEVKITA64/bin:$PATH"
cmake -S . -B build/switch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake" \
  -DPS2_GENERATED="$PWD/generated/getaway-bm" \
  -DPS2_SWITCH_APP_TITLE="The Getaway: Black Monday"
jobs=$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))
cmake --build build/switch -j "$jobs"
mkdir -p dist
cp build/switch/ps2run.nro dist/getawaybm.nro
ls -l dist
