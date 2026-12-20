"""The '음악' folder: real songs (free-to-use tracks) sorted into category folders.

Automatic music picks from here first (by the style's taste, the season and the time of
day) and only falls back to the built-in generated music when nothing fits.
Folder names are matched by keywords, so '잔잔한', '01_잔잔한 음악' or 'Calm' all work.
"""
import os
import re
import subprocess

from . import ffm
from .paths import BASE

LIB_DIR = os.path.join(BASE, "음악")
EXT = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac"}

CATS = {
    "calm": ("잔잔", "calm", "chill", "lofi", "로파이", "편안", "relax"),
    "upbeat": ("신나", "신남", "upbeat", "happy", "funk", "밝은", "경쾌", "energetic"),
    "cute": ("귀여", "cute", "kids", "동요", "playful", "발랄"),
    "emotional": ("감성", "emotional", "sentimental", "ballad", "서정", "따뜻"),
    "acoustic": ("어쿠스틱", "acoustic", "guitar", "기타", "ukulele", "우쿨렐레", "folk"),
    "piano": ("피아노", "piano"),
    "jazz": ("재즈", "jazz", "cafe", "카페", "bossa", "보사"),
    "morning": ("아침", "morning"),
    "travel": ("여행", "travel", "summer", "여름", "drive"),
    "christmas": ("크리스마스", "christmas", "xmas", "캐롤", "carol", "겨울", "winter"),
}
LABEL = {"calm": "잔잔한", "upbeat": "신나는", "cute": "귀여운", "emotional": "감성", "acoustic": "어쿠스틱",
         "piano": "피아노", "jazz": "재즈카페", "morning": "아침", "travel": "여행", "christmas": "크리스마스"}

_cache = {"key": None, "tracks": []}
_dur = {}


def _cats_of(rel):
    low = rel.lower()
    return {c for c, words in CATS.items() if any(w in low for w in words)}


def tracks():
    """[(path, folder name, {categories})] — rescanned when the folder changes."""
    if not os.path.isdir(LIB_DIR):
        return []
    key = []
    for dp, dns, fns in os.walk(LIB_DIR):
        key.append((dp, os.path.getmtime(dp), len(fns)))
    key = tuple(key)
    if _cache["key"] != key:
        out = []
        for dp, _dns, fns in os.walk(LIB_DIR):
            rel_dir = os.path.relpath(dp, LIB_DIR)
            folder = "" if rel_dir == "." else rel_dir.split(os.sep)[0]
            for f in sorted(fns):
                if os.path.splitext(f)[1].lower() in EXT:
                    rel = os.path.join(rel_dir, f)
                    out.append((os.path.join(dp, f), folder, _cats_of(rel)))
        _cache.update(key=key, tracks=out)
    return _cache["tracks"]


def folders():
    """Category folders with how many songs each has: [(folder, count)]."""
    cnt = {}
    for _p, folder, _c in tracks():
        if folder:
            cnt[folder] = cnt.get(folder, 0) + 1
    return sorted(cnt.items())


def duration(path):
    if path not in _dur:
        try:
            r = subprocess.run([ffm.ffmpeg_bin(), "-hide_banner", "-i", path], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, creationflags=getattr(ffm, "_NOWINDOW", 0))
            m = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", r.stderr.decode("utf-8", "replace"))
            _dur[path] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
        except Exception:
            _dur[path] = 0.0
    return _dur[path]


def pick(rng, cats=None, folder=None, length=None):
    """A song for these categories (or from this folder). Prefers songs long enough
    for the video so they don't have to loop. None when nothing fits."""
    pool = [p for p, f, c in tracks()
            if (folder and f == folder) or (not folder and cats and (c & set(cats)))]
    if not pool:
        return None
    order = list(rng.permutation(len(pool)))
    if length:
        for i in order[:25]:
            if duration(pool[i]) >= length * 0.85:
                return pool[i]
    return pool[order[0]]
