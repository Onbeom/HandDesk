#!/usr/bin/env bash
# 촬영해 둔 스캔을 다시 만든다. 예: ./scan.sh --height-mm 110
set -e
unset PYTHONPATH
cd "$(dirname "$0")"
exec .venv/bin/python -m handdesk.scan "$@"
