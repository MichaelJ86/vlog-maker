"""What is happening in each clip (birthday party, meal, playground, gifts...).

A small image model (CLIP, runs on this PC, nothing is uploaded) looks at a few frames of
every clip and compares them with scene descriptions (tools/scene_prompts.py). Captions,
stickers and reaction words then follow the scene instead of being picked at random.
The model (~90 MB) is downloaded once into models/; without it everything still works,
just without scene-aware captions. Results are remembered in 작업/장면기록.json.
"""
import json
import os
import threading
import urllib.request

import numpy as np

from . import ffm, orient
from .paths import BASE, WORK_DIR

MODEL = os.path.join(BASE, "models", "clip_vision_q.onnx")
LABELS = os.path.join(BASE, "models", "scene_labels.npz")
URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx"
_FILE = os.path.join(WORK_DIR, "장면기록.json")
VERSION = 9
_lock = threading.Lock()
_run_lock = threading.Lock()
_db = None
_net = {}
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def ensure_model(progress=None):
    """Download the model the first time. True when it is ready."""
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 50_000_000:
        return True
    try:
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        tmp = MODEL + ".part"
        with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if progress and total:
                    progress(got / total)
        os.replace(tmp, MODEL)
        return True
    except Exception:
        return False


def available():
    return os.path.exists(MODEL) and os.path.exists(LABELS)


def _labels():
    if "labels" not in _net:
        z = np.load(LABELS)
        keys = [str(k) for k in z["keys"]]
        emb = z["emb"].astype(np.float32)
        names = sorted(set(keys))
        _net["labels"] = (keys, emb, names)
    return _net["labels"]


def _session():
    if "sess" not in _net:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
            s = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
            name = s.get_inputs()[0].name
            _net["sess"] = lambda x: s.run(None, {name: x})[0]
        except Exception:
            import cv2
            with open(MODEL, "rb") as f:          # bytes: OpenCV cannot open Korean paths on Windows
                n = cv2.dnn.readNetFromONNX(np.frombuffer(f.read(), np.uint8))

            def run(x):
                n.setInput(x)
                return n.forward()
            _net["sess"] = run
    return _net["sess"]


def _prep(fr):
    """BGR frame -> CLIP input (224x224, normalised, CHW)."""
    import cv2
    h, w = fr.shape[:2]
    s = 224 / min(h, w)
    img = cv2.resize(fr, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    y, x = (h - 224) // 2, (w - 224) // 2
    img = img[y:y + 224, x:x + 224, ::-1].astype(np.float32) / 255.0
    return ((img - _MEAN) / _STD).transpose(2, 0, 1)


def classify(frames):
    """[frame] -> (scene names, probabilities per frame [n, scenes])."""
    keys, emb, names = _labels()
    x = np.stack([_prep(f) for f in frames]).astype(np.float32)
    with _run_lock:
        run = _session()
        e = np.concatenate([run(x[i:i + 1]) for i in range(len(x))])
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    logits = 100.0 * e @ emb.T                      # [n, prompts]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    out = np.zeros((len(frames), len(names)), np.float32)
    idx = {n: i for i, n in enumerate(names)}
    for j, k in enumerate(keys):
        out[:, idx[k]] += p[:, j]
    return names, out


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


def check(clip, fast=False):
    """Fill clip.scene = {"names": [...], "t": [seconds], "p": [[prob per name]]} (or None)."""
    clip.scene = None
    if not available():
        return
    key = f"{orient._key(clip.path)}|{getattr(clip, 'fix_rot', 0)}|v{VERSION}"
    with _lock:
        e = _load().get(key)
    if e is None:
        n = 4 if fast else 6
        frames = orient._frames(clip, n, size=320)
        if len(frames) == 0:
            return
        k = {90: -1, 270: 1, 180: 2}.get(getattr(clip, "fix_rot", 0), 0)   # upright
        frames = [np.ascontiguousarray(np.rot90(f, k)) for f in frames]
        names, p = classify(frames)
        ts = [round(clip.duration * (i + 1) / (n + 1), 2) for i in range(len(frames))]
        e = {"names": names, "t": ts, "p": np.round(p, 3).tolist()}
        with _lock:
            _load()[key] = e
            _save()
    clip.scene = e


def probs(clip, s=None, e=None):
    """Average scene probabilities for a part of the clip (whole clip when s is None)."""
    sc = getattr(clip, "scene", None)
    if not sc:
        return {}
    t = np.array(sc["t"])
    p = np.array(sc["p"])
    if s is not None:
        mid = (s + e) / 2
        near = np.argsort(np.abs(t - mid))[:2]       # the two frames closest to this shot
        inside = (t >= s - 0.5) & (t <= e + 0.5)
        w = np.where(inside, 1.0, 0.0)
        w[near] += 0.6
        p = (p * w[:, None]).sum(0) / w.sum()
    else:
        p = p.mean(0)
    return dict(zip(sc["names"], p.tolist()))


def shot_probs(clip, s, e):
    """Scene probabilities from frames taken inside this very shot (for captions: the clip-wide
    samples can be seconds away and show something else). Cached like check()."""
    if not available():
        return {}
    key = f"{orient._key(clip.path)}|{getattr(clip, 'fix_rot', 0)}|v{VERSION}|{s:.1f}-{e:.1f}"
    with _lock:
        hit = _load().get(key)
    if hit is None:
        w, h = clip.width, clip.height
        size = 320
        tw, th = (size, max(2, int(round(size * h / w / 2)) * 2)) if w >= h else \
            (max(2, int(round(size * w / h / 2)) * 2), size)
        frames = []
        for f in (0.3, 0.7):
            t = s + (e - s) * f
            try:
                raw = ffm.pipe(["-ss", f"{t:.2f}", "-i", clip.path, "-an", "-frames:v", "1", "-vf",
                                f"scale={tw}:{th},format=bgr24", "-f", "rawvideo", "-"])
            except Exception:
                continue
            if len(raw) >= tw * th * 3:
                frames.append(np.frombuffer(raw[:tw * th * 3], np.uint8).reshape(th, tw, 3))
        if not frames:
            return {}
        k = {90: -1, 270: 1, 180: 2}.get(getattr(clip, "fix_rot", 0), 0)
        frames = [np.ascontiguousarray(np.rot90(f, k)) for f in frames]
        names, p = classify(frames)
        hit = dict(zip(names, np.round(np.asarray(p).mean(0), 3).tolist()))
        with _lock:
            _load()[key] = hit
            _save()
    m = clip.time.month
    return {k: v for k, v in hit.items() if k not in SEASONAL or m in SEASONAL[k]}


SEASONAL = {   # scenes that only make sense in these months
    "hanbok": (1, 2, 9, 10), "halloween": (10, 11), "santa_costume": (11, 12, 1), "christmas": (11, 12, 1),
    "cherry_blossom": (3, 4, 5), "autumn_leaves": (9, 10, 11, 12), "snow": (11, 12, 1, 2, 3),
    "snowman": (11, 12, 1, 2, 3), "sledding": (11, 12, 1, 2, 3), "ski": (11, 12, 1, 2, 3),
    "ice_skating": (10, 11, 12, 1, 2, 3), "sprinkler": (5, 6, 7, 8, 9), "valley": (5, 6, 7, 8, 9),
    "pool": (5, 6, 7, 8, 9), "fireworks": (1, 5, 6, 7, 8, 9, 10, 12),
}


EXPR = os.path.join(BASE, "models", "expr_labels.npz")


def _grab(clip, t, size=480):
    """One frame (BGR, upright) at t seconds, or None."""
    w, h = clip.width, clip.height
    tw, th = (size, max(2, int(round(size * h / w / 2)) * 2)) if w >= h else \
        (max(2, int(round(size * w / h / 2)) * 2), size)
    try:
        raw = ffm.pipe(["-ss", f"{max(0.0, t):.2f}", "-i", clip.path, "-an", "-frames:v", "1", "-vf",
                        f"scale={tw}:{th},format=bgr24", "-f", "rawvideo", "-"])
    except Exception:
        return None
    if len(raw) < tw * th * 3:
        return None
    fr = np.frombuffer(raw[:tw * th * 3], np.uint8).reshape(th, tw, 3)
    k = {90: -1, 270: 1, 180: 2}.get(getattr(clip, "fix_rot", 0), 0)
    return np.ascontiguousarray(np.rot90(fr, k))


def _smile_score(crop):
    z = _net.get("expr")
    if z is None:
        d = np.load(EXPR)
        z = _net["expr"] = ([str(k) for k in d["keys"]], d["emb"].astype(np.float32))
    keys, emb = z
    x = _prep(crop)[None].astype(np.float32)
    with _run_lock:
        e = _session()(x)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    lg = 100.0 * e @ emb.T
    p = np.exp(lg - lg.max())
    p /= p.sum()
    return float(sum(p[0, i] for i, k in enumerate(keys) if k == "smile"))


def visible_smile(clip, t):
    try:
        return _visible_smile(clip, t)
    except Exception:
        return False


def _visible_smile(clip, t):
    """Is a face on screen clearly laughing around t? (a laugh can be heard from behind the camera
    while the child on screen is busy with homework: then '꺄르르' would be wrong).
    Needs both: a wide mouth (face landmarks) and a laughing face (CLIP on the face crop).
    Unsure / no face / no models -> False."""
    from . import orient
    if not available() or not os.path.exists(EXPR) or not orient.available():
        return False
    key = f"{orient._key(clip.path)}|{getattr(clip, 'fix_rot', 0)}|smile1|{t:.1f}"
    with _lock:
        hit = _load().get(key)
    if hit is None:
        hit = False
        for dt in (0.0, 0.35):
            fr = _grab(clip, t + dt)
            if fr is None:
                continue
            h, w = fr.shape[:2]
            det = orient._detector(w, h)
            det.setInputSize((w, h))
            _n, faces = det.detect(fr)
            for r in (faces if faces is not None else []):
                x, y, bw, bh = r[:4]
                if bw < w * 0.08 or r[14] < 0.8:
                    continue
                eye = float(np.linalg.norm(r[6:8] - r[4:6]))
                mouth = float(np.linalg.norm(r[12:14] - r[10:12]))
                if eye < 6 or mouth / eye < 0.8:
                    continue
                cx, cy, sz = x + bw / 2, y + bh / 2, max(bw, bh) * 1.5
                crop = fr[int(max(0, cy - sz / 2)):int(min(h, cy + sz / 2)), int(max(0, cx - sz / 2)):int(min(w, cx + sz / 2))]
                if crop.size and _smile_score(crop) >= 0.85:
                    hit = True
                    break
            if hit:
                break
        with _lock:
            _load()[key] = hit
            _save()
    return bool(hit)


def label(clip, s=None, e=None, min_p=0.28, lead=1.8):
    """The scene of this clip / shot, or None when unsure: clearly likely on its own, or well
    ahead of the runner-up (with 120 scenes the votes spread out between close ones)."""
    pr = probs(clip, s, e)
    pr.pop("_none", None)
    if not pr:
        return None
    m = getattr(getattr(clip, "time", None), "month", None)
    for k, months in SEASONAL.items():     # a hanbok in July is surely something else
        if m and m not in months:
            pr.pop(k, None)
    order = sorted(pr, key=pr.get, reverse=True)
    k = order[0]
    second = pr[order[1]] if len(order) > 1 else 0.0
    if pr[k] >= min_p or (pr[k] >= 0.2 and pr[k] >= lead * second):
        return k
    return None


def embed(clip):
    """A unit vector for what the place looks like (mean CLIP image embedding of 3 frames),
    cached. Used to tell whether two clips were filmed in the same place. None if unavailable."""
    if not available():
        return None
    key = f"{orient._key(clip.path)}|{getattr(clip, 'fix_rot', 0)}|emb1"
    with _lock:
        v = _load().get(key)
    if v is None:
        frames = orient._frames(clip, 3, size=320)
        if len(frames) == 0:
            return None
        k = {90: -1, 270: 1, 180: 2}.get(getattr(clip, "fix_rot", 0), 0)
        x = np.stack([_prep(np.ascontiguousarray(np.rot90(f, k))) for f in frames]).astype(np.float32)
        with _run_lock:
            run = _session()
            e = np.concatenate([run(x[i:i + 1]) for i in range(len(x))])
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        m = e.mean(0)
        v = (m / (np.linalg.norm(m) + 1e-9)).round(4).tolist()
        with _lock:
            _load()[key] = v
            _save()
    return np.array(v, np.float32)
