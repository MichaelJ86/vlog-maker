"""Build VLogMaker.exe (Windows) with PyInstaller.

    python build_exe.py

The result is the folder dist\\VLogMaker\\ : copy that whole folder anywhere
and double-click VLogMaker.exe. Python is not needed on that PC.
"""
import importlib.util
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "VLogMaker"


def main():
    if importlib.util.find_spec("PyInstaller") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
    entry = os.path.join(HERE, "build_entry.py")
    with open(entry, "w", encoding="utf-8") as f:
        f.write("from vlogmaker.desktop import main\nmain()\n")
    args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
            "--name", NAME, "--icon", os.path.join(HERE, "icon.ico"),
            "--paths", HERE, "--collect-all", "imageio_ffmpeg",
            "--exclude-module", "tkinter", entry]
    if importlib.util.find_spec("faster_whisper") is not None:
        args[-1:-1] = ["--collect-all", "faster_whisper", "--collect-all", "ctranslate2",
                       "--collect-all", "tokenizers", "--collect-all", "onnxruntime"]
    subprocess.check_call(args, cwd=HERE)
    dist = os.path.join(HERE, "dist", NAME)
    for d in ("fonts", "styles", "bgm", "models"):
        shutil.copytree(os.path.join(HERE, d), os.path.join(dist, d), dirs_exist_ok=True)
    for f in ("icon.ico", "icon.png", "사용법.md"):
        shutil.copy2(os.path.join(HERE, f), dist)
    os.makedirs(os.path.join(dist, "결과물"), exist_ok=True)
    os.remove(entry)
    print("\n완성:", os.path.join(dist, NAME + ".exe"))


if __name__ == "__main__":
    main()
