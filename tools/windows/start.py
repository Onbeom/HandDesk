"""HandDesk.exe가 시작하는 자리. 앱이 자기를 `-m 모듈`로 다시 부를 때도 여기로 온다."""
import multiprocessing
import os
import runpy
import sys
import traceback

if __name__ == "__main__":
    multiprocessing.freeze_support()        # 3D 창
    if sys.stdout is None:                  # 아이콘으로 켜면 글을 쓸 곳이 없다
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if sys.argv[1:2] == ["-m"]:
        module, sys.argv = sys.argv[2], [sys.argv[2], *sys.argv[3:]]
        if module.split(".")[0] != "handdesk":
            sys.exit(f"{module}: 없는 기능")
    else:
        module = "handdesk.launch"
    code = 0
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as e:                 # 그냥 두면 까닭이 기록에 남지 않고 상자로 뜰 수 있다
        code = e.code if isinstance(e.code, int) else 1 if e.code else 0
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.exit(code)
