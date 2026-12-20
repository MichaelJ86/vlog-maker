"""What can be heard in each clip: laughter, screaming / shouting, cheering / clapping,
running footsteps, speech, music (Google's YAMNet sound classifier, runs on this PC).

Reactions (ㅋㅋㅋ, 앗!, punch-in zoom) and laughter captions are only used where these
sounds are really there; a loud noise alone is no longer taken for a laugh.
The model (~16 MB) is downloaded once into models/. Results: 작업/소리기록.json.
"""
import json
import os
import threading
import urllib.request

import numpy as np

from . import ffm, orient
from .paths import BASE, WORK_DIR

MODEL = os.path.join(BASE, "models", "yamnet.onnx")
URL = "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/main/yamnet.onnx"
HOP = 0.48                      # seconds per YAMNet frame
_FILE = os.path.join(WORK_DIR, "소리기록.json")
VERSION = 2
# YAMNet class indices (AudioSet ontology, yamnet_class_map.csv)
GROUPS = {
    "laugh": [13, 14, 15, 16, 17, 18],          # Laughter, Baby laughter, Giggle, Snicker, Belly laugh, Chuckle
    "scream": [11, 6, 9, 10],                   # Screaming, Shout, Yell, Children shouting
    "cheer": [61, 62],                          # Cheering, Applause
    "clap": [58, 62],                           # Clapping, Applause
    "run": [46],                                # Run (footsteps of running)
    "cry": [19, 20, 21, 22],                    # Crying, Baby cry, Whimper, Wail
    "speech": [0, 1, 2, 3],                     # Speech, Child speech, Conversation, Narration
    "music": [132],                             # Music
}
THRESH = {"laugh": 0.25, "scream": 0.35, "cry": 0.5, "cheer": 0.4, "clap": 0.4, "run": 0.3, "speech": 0.5, "music": 0.5}
_lock = threading.Lock()
_run_lock = threading.Lock()
_db = None
_sess = {}


def ensure_model(progress=None):
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 10_000_000:
        return True
    try:
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        tmp = MODEL + ".part"
        with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, MODEL)
        return True
    except Exception:
        return False


def available():
    if not os.path.exists(MODEL):
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _session():
    if "s" not in _sess:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _sess["s"] = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    return _sess["s"]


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
        json.dump(_db, f)
    os.replace(tmp, _FILE)


def check(clip):
    """Fill clip.sound = {group: [probability per 0.48 s]} (or None)."""
    clip.sound = None
    if not getattr(clip, "has_audio", True) or not available():
        return
    key = f"{orient._key(clip.path)}|v{VERSION}"
    with _lock:
        e = _load().get(key)
    if e is None:
        raw = ffm.pipe(["-i", clip.path, "-vn", "-ac", "1", "-ar", "16000", "-t", "900", "-f", "s16le", "-"])
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
        if len(x) < 16000:
            return
        with _run_lock:
            sc = _session().run(None, {_session().get_inputs()[0].name: x})[0]
        e = {g: np.round(sc[:, idx].max(1), 3).tolist() for g, idx in GROUPS.items()}
        with _lock:
            _load()[key] = e
            _save()
    clip.sound = e


def level(clip, group, s, e):
    """Highest probability of a sound group between s and e seconds of the clip."""
    snd = getattr(clip, "sound", None)
    if not snd or group not in snd:
        return 0.0
    v = snd[group]
    i0, i1 = max(0, int(s / HOP)), min(len(v), int(np.ceil(e / HOP)) + 1)
    return float(max(v[i0:i1])) if i1 > i0 else 0.0


def heard(clip, group, s, e):
    return level(clip, group, s, e) >= THRESH[group]


def peak(clip, groups, s, e):
    """(group, time in the clip) of the strongest event of these groups in [s, e], or None."""
    snd = getattr(clip, "sound", None)
    if not snd:
        return None
    best = None
    for g in groups:
        v = snd.get(g) or []
        for i in range(max(0, int(s / HOP)), min(len(v), int(e / HOP) + 1)):
            if v[i] >= THRESH[g] and (best is None or v[i] - THRESH[g] > best[0]):
                best = (v[i] - THRESH[g], g, i * HOP + HOP / 2)
    return (best[1], best[2]) if best else None
