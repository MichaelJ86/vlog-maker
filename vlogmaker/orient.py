"""Videos filmed sideways (the phone did not notice it was turned) -> turn them upright.

Automatic: looks for faces in a few frames at 0 / 90 / 180 / 270 degrees (OpenCV face
detector, optional). Manual: the desktop app's rotate buttons store a fix per file.
Both are remembered in 작업/방향기록.json.
"""
import json
import os
import threading

import numpy as np

from . import ffm
from .paths import BASE, WORK_DIR

_FILE = os.path.join(WORK_DIR, "방향기록.json")
_MODEL = os.path.join(BASE, "models", "face_yunet.onnx")
_lock = threading.Lock()
_db = None
_tls = threading.local()


def _key(path):
    try:
        st = os.stat(path)
        return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return os.path.abspath(path)


def _load():
    global _db
    if _db is None:
        try:
            with open(_FILE, encoding="utf-8") as f:
                _db = json.load(f)
        except Exception:
            _db = {}
    return _db


def _save():
    os.makedirs(WORK_DIR, exist_ok=True)
    tmp = _FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_db, f, ensure_ascii=False)
    os.replace(tmp, _FILE)


def get(path):
    """Extra clockwise rotation (0/90/180/270) to apply, or None if never checked."""
    with _lock:
        e = _load().get(_key(path))
    if not e:
        return None
    return e["manual"] if e.get("manual") is not None else e.get("auto")


def set_manual(path, deg):
    with _lock:
        e = _load().setdefault(_key(path), {})
        e["manual"] = int(deg) % 360
        _save()


def available():
    try:
        import cv2
        return os.path.exists(_MODEL) and hasattr(cv2, "FaceDetectorYN")
    except Exception:
        return False


class _NoFaces:
    """Stands in when the face model cannot be opened: no faces, nothing stops."""
    def setInputSize(self, size):
        pass

    def detect(self, img):
        return 0, None


def _open_detector(w, h):
    import cv2
    # OpenCV on Windows cannot open a file path with Korean letters in it (F:\브이로그메이커\...),
    # so the model is handed over as bytes; a plain path is the fallback
    try:
        with open(_MODEL, "rb") as f:
            buf = np.frombuffer(f.read(), np.uint8)
        return cv2.FaceDetectorYN.create("onnx", buf, np.zeros(0, np.uint8), (w, h), 0.75, 0.3, 50)
    except Exception:
        pass
    try:
        return cv2.FaceDetectorYN.create(_MODEL, "", (w, h), 0.75, 0.3, 50)
    except Exception:
        return _NoFaces()


def _detector(w, h):
    d = getattr(_tls, "det", None)
    if d is None:
        d = _open_detector(w, h)
        _tls.det = d
    d.setInputSize((w, h))
    return d


def _frames(clip, n=9, size=480):
    w, h = clip.width, clip.height      # as displayed (after the file's own rotation flag)
    if w >= h:
        tw, th = size, max(2, int(round(size * h / w / 2)) * 2)
    else:
        tw, th = max(2, int(round(size * w / h / 2)) * 2), size
    out = []
    for i in range(n):
        t = clip.duration * (i + 1) / (n + 1)
        try:
            raw = ffm.pipe(["-ss", f"{t:.2f}", "-i", clip.path, "-an", "-frames:v", "1", "-vf",
                            f"scale={tw}:{th},format=bgr24", "-f", "rawvideo", "-"])
        except Exception:
            continue
        if len(raw) >= tw * th * 3:
            out.append(np.frombuffer(raw[:tw * th * 3], np.uint8).reshape(th, tw, 3))
    return np.array(out) if out else np.zeros((0, th, tw, 3), np.uint8)


def detect(clip, n=9, with_faces=False):
    """Clockwise degrees that make the people in the video upright (0 when unsure).
    with_faces: also return [average number of faces, biggest face height / frame height]."""
    frames = _frames(clip, n)
    if len(frames) == 0:
        return (0, [0.0, 0.0]) if with_faces else 0
    hits = np.zeros(4)
    counts = np.zeros((4, len(frames)))
    size = np.zeros(4)
    for i, fr in enumerate(frames):
        for k in range(4):           # k quarter turns counter-clockwise
            img = np.ascontiguousarray(np.rot90(fr, k))
            h, w = img.shape[:2]
            _, faces = _detector(w, h).detect(img)
            if faces is not None and len(faces):
                good = faces[faces[:, -1] >= 0.75]
                if len(good):
                    hits[k] += 1
                    counts[k, i] = len(good)
                    size[k] = max(size[k], float(good[:, 3].max()) / h)
    best = int(np.argmax(hits))
    n = len(frames)
    second = np.sort(hits)[-2]
    need = max(2, 0.25 * n) if best != 2 else max(3, 0.5 * n)
    if best == 0 or hits[best] < need or hits[best] < 2 * hits[0] + 1 or hits[best] < 2 * second:
        best = 0
    deg = (360 - 90 * best) % 360
    if with_faces:
        return deg, [round(float(counts[best].mean()), 2), round(float(size[best]), 3)]
    return deg


def check(clip, fast=False):
    """Fill clip.fix_rot from memory, running the detector the first time."""
    deg = get(clip.path)
    with _lock:
        faces = (_load().get(_key(clip.path)) or {}).get("faces")
    if (deg is None or faces is None) and available():
        try:
            auto, faces = detect(clip, 5 if fast else 9, with_faces=True)
        except Exception:
            auto, faces = 0, None
        with _lock:
            e = _load().setdefault(_key(clip.path), {})
            e.setdefault("auto", auto)
            if faces is not None:
                e["faces"] = faces
            _save()
        deg = get(clip.path)
    apply(clip, deg or 0)
    clip.faces = faces        # [avg faces per frame, biggest face size] or None
    return deg or 0


def apply(clip, deg):
    old = getattr(clip, "fix_rot", 0)
    if (old % 180) != (deg % 180):
        clip.width, clip.height = clip.height, clip.width
    clip.fix_rot = deg % 360


def vf(clip):
    """Filter prefix that turns the frames upright ('' when nothing to do)."""
    d = getattr(clip, "fix_rot", 0)
    return {90: "transpose=1,", 270: "transpose=2,", 180: "hflip,vflip,"}.get(d, "")
