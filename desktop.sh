#!/usr/bin/env bash
# 바탕화면 조작을 뒤에서 돌린다.  ./desktop.sh  켜기   ./desktop.sh off  끄기   (뒤에 ./run.sh의 옵션을 붙일 수 있음)
cd "$(dirname "$0")"
running() { [ -f .desktop.pid ] && kill -0 "$(cat .desktop.pid)" 2>/dev/null && grep -qa handdesk.app "/proc/$(cat .desktop.pid)/cmdline"; }
if [ "$1" = off ]; then
  if running; then kill "$(cat .desktop.pid)"; echo "껐습니다."; else echo "켜져 있지 않습니다."; fi
  rm -f .desktop.pid
  exit
fi
if running; then echo "이미 켜져 있습니다. 끄려면 ./desktop.sh off"; exit; fi
setsid nohup ./run.sh --desktop "$@" > desktop.log 2>&1 < /dev/null &
echo $! > .desktop.pid
for _ in $(seq 40); do
  sleep 0.5
  if ! kill -0 "$(cat .desktop.pid)" 2> /dev/null; then echo "켜지 못했습니다:"; tail -5 desktop.log; rm -f .desktop.pid; exit 1; fi
  if grep -q "바탕화면 조작 시작" desktop.log; then echo "켰습니다. 왼쪽 위 화살표에 버튼이 있습니다. 끄려면 ./desktop.sh off"; exit; fi
done
echo "아직 켜는 중입니다. 기록은 desktop.log에 있습니다."
