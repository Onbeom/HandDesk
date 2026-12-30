#!/usr/bin/env bash
# 바탕화면과 프로그램 목록에 아이콘을 놓는다.  ./icon.sh  놓기   ./icon.sh off  치우기
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "먼저 ./run.sh 를 한 번 실행하세요."; exit 1; }
if [ "$1" = off ]; then set -- --uninstall; else set -- --install; fi
exec env -u PYTHONPATH .venv/bin/python -m handdesk.launch "$@"
