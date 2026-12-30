#!/usr/bin/env bash
# 녹화한 모션을 Blender용 BVH로 내보낸다. 폴더를 안 주면 가장 최근 녹화를 쓴다.
set -e
unset PYTHONPATH
cd "$(dirname "$0")"
exec .venv/bin/python -m handdesk.export "$@"
