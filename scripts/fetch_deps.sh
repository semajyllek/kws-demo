#!/usr/bin/env bash
# Fetch the two build dependencies into third_party/: onnxruntime 1.31.1 (MIT, Microsoft's official C release for
# this platform) and miniaudio v0.11.21 (one header, public domain or MIT-0, sha256-checked).
# usage: bash scripts/fetch_deps.sh      (from the repo root; macOS or Linux; on Windows see README.md)
set -euo pipefail
ORT_VER=1.31.1
MA_VER=0.11.21
MA_SHA=6b2029714f8634c4d7c70cc042f45074e0565766113fc064f20cd27c986be9c9
cd "$(dirname "$0")/.."
mkdir -p third_party

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) PLAT=osx-arm64 ;;
  Darwin-x86_64) PLAT=osx-x86_64 ;;
  Linux-x86_64) PLAT=linux-x64 ;;
  Linux-aarch64|Linux-arm64) PLAT=linux-aarch64 ;;
  *) echo "no onnxruntime release known for $(uname -s) $(uname -m)"; exit 1 ;;
esac
ORT=third_party/onnxruntime-$PLAT-$ORT_VER
if [ ! -d "$ORT" ]; then
  curl -sSfL "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VER/onnxruntime-$PLAT-$ORT_VER.tgz" \
    | tar xz -C third_party
fi
echo "$ORT ok"

MA=third_party/miniaudio/miniaudio.h
mkdir -p "$(dirname $MA)"
[ -f $MA ] || curl -sSfL -o $MA "https://raw.githubusercontent.com/mackron/miniaudio/$MA_VER/miniaudio.h"
got=$( (command -v sha256sum > /dev/null && sha256sum $MA || shasum -a 256 $MA) | cut -d' ' -f1)
[ "$got" = "$MA_SHA" ] || { echo "miniaudio.h sha256 $got, expected $MA_SHA"; rm -f $MA; exit 1; }
echo "$MA ok (v$MA_VER)"
echo
echo "now:  cmake -S c -B build -DORT_DIR=$ORT && cmake --build build -j"
