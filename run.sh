#!/usr/bin/env bash
# 처음 실행하면 가상환경을 만들고, 그다음부터는 바로 시작한다.
set -e
unset PYTHONPATH   # ROS 패키지가 가상환경에 섞이지 않게 한다
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import mediapipe" 2>/dev/null; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python -m handdesk.app "$@"
