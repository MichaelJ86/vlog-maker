"""Where the program's folders are (works both from source and as a built .exe)."""
import os
import sys

if getattr(sys, "frozen", False):
    BASE = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FONT_DIR = os.path.join(BASE, "fonts")
STYLE_DIR = os.path.join(BASE, "styles")
BGM_DIR = os.path.join(BASE, "bgm")
OUT_DIR = os.path.join(BASE, "결과물")
WORK_DIR = os.path.join(BASE, "작업")
