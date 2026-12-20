"""Score every moment of every clip so the editor can pick the good parts.

For each 0.2 s step we measure:
  * sharpness  (variance of the Laplacian -> blurry / shaky frames score low)
  * motion     (frame difference -> some action is good, a whipping camera is bad)
  * loudness   (voices, laughter, clapping)
  * brightness (very dark frames score low)
"""
import hashlib
import os

import numpy as np

from . import ffm
from .paths import WORK_DIR

CACHE_DIR = os.path.join(WORK_DIR, "분석기록")

STEP = 0.2          # seconds per analysis sample
AW = AH = 96        # analysis frame size


def _frames(clip, fast=False):
    if fast:
        # key frames only (about one per second): ~5x quicker for big batches;
        # values are spread back onto the regular 0.2 s grid afterwards
        raw = ffm.pipe(["-skip_frame", "nokey", "-i", clip.path, "-an", "-vf",
                        f"scale={AW}:{AH},format=gray", "-vsync", "vfr", "-f", "rawvideo", "-"])
    else:
        raw = ffm.pipe(["-i", clip.path, "-an", "-vf",
                        f"fps={1/STEP:.3f},scale={AW}:{AH},format=gray",
                        "-f", "rawvideo", "-"])
    n = len(raw) // (AW * AH)
    if n == 0:
        return np.zeros((0, AH, AW), np.float32)
    return np.frombuffer(raw[: n * AW * AH], np.uint8).reshape(n, AH, AW).astype(np.float32)


def _cache_file(clip, fast):
    try:
        st = os.stat(clip.path)
    except OSError:
        return None
    key = f"{os.path.abspath(clip.path)}|{st.st_size}|{int(st.st_mtime)}|{int(fast)}|v1"
    return os.path.join(CACHE_DIR, hashlib.sha1(key.encode("utf-8")).hexdigest() + ".npz")


def _audio_rms(clip, n):
    if not clip.has_audio:
        return np.zeros(n, np.float32)
    sr = 8000
    raw = ffm.pipe(["-i", clip.path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"])
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    hop = int(sr * STEP)
    m = len(a) // hop
    if m == 0:
        return np.zeros(n, np.float32)
    rms = np.sqrt((a[: m * hop].reshape(m, hop) ** 2).mean(axis=1) + 1e-9)
    db = 20 * np.log10(rms + 1e-6)
    out = np.full(n, db.min() if len(db) else -60, np.float32)
    k = min(n, m)
    out[:k] = db[:k]
    return out


def analyze(clip, fast=False):
    """Fill clip.t and clip.metrics. Results are remembered on disk, so the
    same file is never analysed twice (makes "다른 버전 만들기" quick)."""
    cf = _cache_file(clip, fast)
    if cf and os.path.exists(cf):
        try:
            d = np.load(cf)
            clip.t = d["t"]
            clip.metrics = {k: d[k] for k in ("sharp", "motion", "bright", "loud")}
            return clip
        except Exception:
            pass
    f = _frames(clip, fast)
    n = len(f)
    if n < 2:
        clip.t = np.array([0.0, max(0.2, clip.duration)])
        z = np.zeros(2)
        clip.metrics = dict(sharp=z, motion=z, bright=z + 120, loud=z - 60)
        return clip
    lap = (-4 * f[:, 1:-1, 1:-1] + f[:, :-2, 1:-1] + f[:, 2:, 1:-1]
           + f[:, 1:-1, :-2] + f[:, 1:-1, 2:])
    sharp = np.log1p(lap.var(axis=(1, 2)))
    motion = np.zeros(n, np.float32)
    motion[1:] = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    motion[0] = motion[1]
    bright = f.mean(axis=(1, 2))
    if fast:
        # key frames are ~1 s apart: put everything on the regular grid
        src_t = np.linspace(0, max(clip.duration - STEP, STEP), n)
        grid = np.arange(0, max(clip.duration, STEP * 2), STEP)
        sharp, bright = np.interp(grid, src_t, sharp), np.interp(grid, src_t, bright)
        motion = np.interp(grid, src_t, motion) * 0.35  # 1 s apart differs more than 0.2 s
        n = len(grid)
    loud = _audio_rms(clip, n)
    clip.t = np.arange(n) * STEP
    clip.metrics = dict(sharp=sharp, motion=motion, bright=bright, loud=loud)
    if cf:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.savez_compressed(cf, t=clip.t, **clip.metrics)
        except OSError:
            pass
    return clip


def _z(x, ref):
    mu, sd = np.median(ref), np.std(ref) + 1e-6
    return (x - mu) / sd


def score_all(clips):
    """Normalise metrics across all clips, then build a per-step score."""
    ok = [c for c in clips if c.metrics]
    if not ok:
        return
    allv = {k: np.concatenate([c.metrics[k] for c in ok]) for k in ("sharp", "motion", "loud", "bright")}
    shake_lvl = np.percentile(allv["motion"], 88)
    for c in ok:
        m = c.metrics
        s = 0.45 * _z(m["sharp"], allv["sharp"])
        s += 0.30 * np.clip(_z(m["loud"], allv["loud"]), -1.5, 2.5)
        # a bit of motion is lively; a lot means the camera is swinging
        mot = m["motion"]
        s += 0.20 * np.clip(_z(mot, allv["motion"]), -1, 1)
        s -= 1.2 * np.clip((mot - shake_lvl) / (shake_lvl + 1e-6), 0, 2)
        s -= 1.0 * np.clip((45 - m["bright"]) / 45, 0, 1)   # too dark
        s -= 0.8 * np.clip((m["bright"] - 235) / 20, 0, 1)  # blown out
        # real laughter / cheering (sound.py) makes a moment worth keeping
        snd = getattr(c, "sound", None)
        if snd:
            for grp, wgt in (("laugh", 2.0), ("cheer", 1.0)):
                v = np.asarray(snd.get(grp) or [], float)
                if len(v):     # spread over ~3 s so a whole shot around the laugh gains
                    v = np.array([v[max(0, i - 3):i + 4].max() for i in range(len(v))])
                    tv = np.arange(len(v)) * 0.48 + 0.24
                    s += wgt * np.interp(c.t, tv, v, left=0, right=0)
        # the first / last half second is usually the phone being raised or lowered
        edge = np.minimum(c.t, c.duration - c.t)
        s -= 1.5 * np.clip((0.7 - edge) / 0.7, 0, 1)
        # smooth so we pick stable stretches, not single frames
        k = np.ones(5) / 5
        c.score = np.convolve(s, k, mode="same")


def window_scores(clip, length):
    """Mean score of every window of `length` seconds; returns (starts, scores)."""
    w = max(1, int(round(length / STEP)))
    s = clip.score
    if len(s) < w:
        return np.array([0.0]), np.array([s.mean() if len(s) else -9])
    cs = np.concatenate([[0], np.cumsum(s)])
    means = (cs[w:] - cs[:-w]) / w
    # penalise windows containing a really bad moment (blur / whip)
    mins = np.array([s[i:i + w].min() for i in range(len(means))])
    return clip.t[: len(means)], means + 0.35 * np.minimum(mins, 0)
