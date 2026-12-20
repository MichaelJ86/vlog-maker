"""더블클릭하면 VLog Maker 창이 열려요."""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
# pythonw has no console: give libraries (pip, model download progress bars) somewhere to write
if sys.stdout is None or sys.stderr is None:
    os.makedirs(os.path.join(HERE, "작업"), exist_ok=True)
    _log = open(os.path.join(HERE, "작업", "실행기록.txt"), "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log
try:
    from vlogmaker.desktop import main
    main()
except SystemExit:
    raise
except Exception:
    msg = traceback.format_exc()
    with open(os.path.join(HERE, "오류기록.txt"), "w", encoding="utf-8") as f:
        f.write(msg)
    if sys.platform == "win32":
        import ctypes
        hint = "설치.bat 을 먼저 실행했는지 확인해 주세요.\n\n" if "No module named" in msg else ""
        ctypes.windll.user32.MessageBoxW(0, hint + msg[-1200:], "VLog Maker 오류", 0x10)
    else:
        print(msg)
