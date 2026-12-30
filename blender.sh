#!/usr/bin/env bash
# 녹화한 모션을 Blender에서 바로 연다. 폴더를 안 주면 가장 최근 녹화를 쓴다.
set -e
unset PYTHONPATH
cd "$(dirname "$0")"
folder="${1:-$(ls -d recordings/*/ 2>/dev/null | sort | tail -1)}"
if [ -z "$folder" ]; then echo "녹화가 없습니다. ./run.sh에서 먼저 녹화하세요."; exit 1; fi
[ -f "$folder/motion.bvh" ] || ./export.sh "$folder"
app="$(command -v blender || ls -d "$HOME"/.local/opt/blender-*/blender 2>/dev/null | sort -V | tail -1)"
if [ -z "$app" ]; then echo "Blender를 찾을 수 없습니다."; exit 1; fi
exec "$app" --python tools/open_motion.py -- "$folder/motion.bvh"
