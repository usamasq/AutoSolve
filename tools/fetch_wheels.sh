#!/bin/sh
# Download the exact wheels blender_manifest.toml lists (they aren't stored in git).
set -e
cd "$(dirname "$0")/.."
mkdir -p wheels
for p in win_amd64 macosx_13_0_arm64 manylinux_2_28_x86_64; do
  pip download opencv-python-headless==5.0.0.93 --no-deps --only-binary=:all: --python-version 3.13 --platform $p -d wheels
done
