"""Optional: turn what people say into subtitles (Korean speech recognition).

Needs `pip install faster-whisper` (프로그램의 '자동 자막 설치' 버튼이나 자동자막_설치.bat 으로 설치돼요).
The model (~500 MB) is downloaded once on first use.
"""
import os

from . import ffm, text

MODEL = os.environ.get("VLOG_WHISPER_MODEL", "small")
_BAD = ("시청해주셔서", "구독", "좋아요", "MBC", "KBS", "SBS", "자막", "감사합니다.")
_model = None
HEARD = {}   # clip path -> [(start, end, text)] from the last run (used for auto captions)


def available():
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        # CPU only: on PCs with an NVIDIA card 'auto' picks CUDA and then fails on missing cuBLAS/cuDNN DLLs
        _model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    return _model


def transcribe(path, wd):
    import numpy as np
    raw = ffm.pipe(["-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    segs, _ = _get_model().transcribe(audio, language="ko", vad_filter=True, beam_size=5,
                                      condition_on_previous_text=False)
    out = []
    for s in segs:
        t = s.text.strip()
        if not t or s.no_speech_prob > 0.6 or s.avg_logprob < -1.0:
            continue
        if len(t) <= 14 and any(b in t for b in _BAD):
            continue
        out.append((s.start, s.end, t))
    return out


def _cache_file():
    from .paths import WORK_DIR
    return os.path.join(WORK_DIR, "말소리기록.json")


def heard_for(segs, progress=None):
    """What is said in each clip of the edit ({path: [(start, end, text)]}), to understand the
    moment (e.g. mom says "달려가봐~" -> "신나게 달려~"), even when subtitles are off.
    Cached in 작업/말소리기록.json. Empty when faster-whisper is not installed."""
    import json
    from . import orient
    if not available():
        return {}
    try:
        with open(_cache_file(), encoding="utf-8") as f:
            db = json.load(f)
    except Exception:
        db = {}
    paths = []
    for g in segs:
        if g.kind == "body" and g.clip.has_audio and g.clip.path not in paths:
            paths.append(g.clip.path)
    out = {}
    for i, path in enumerate(paths):
        key = orient._key(path)
        if key not in db:
            if progress:
                progress(0.3, f"말소리 알아듣는 중 {i + 1}/{len(paths)}")
            try:
                db[key] = [list(x) for x in transcribe(path, None)]
            except Exception:
                continue
            try:
                os.makedirs(os.path.dirname(_cache_file()), exist_ok=True)
                with open(_cache_file(), "w", encoding="utf-8") as f:
                    json.dump(db, f, ensure_ascii=False)
            except Exception:
                pass
        out[path] = [tuple(x) for x in db[key]]
    HEARD.update(out)
    return out


def add_auto_subtitles(segs, wd, W, H, st, progress=None):
    if not available():
        raise RuntimeError("자동 자막을 쓰려면 faster-whisper 를 설치해야 해요 (프로그램의 '자동 자막 설치' 버튼).")
    need = {}
    for g in segs:
        if g.kind in ("body", "cookie") and g.speed == 1 and g.orig_volume > 0 and g.clip.has_audio \
                and not g.caption:
            need.setdefault(g.clip.path, []).append(g)
    n = 0
    for i, (path, gs) in enumerate(need.items()):
        if progress:
            progress(0.3, f"말소리 받아쓰는 중 {i + 1}/{len(need)}")
        lines = transcribe(path, wd)
        HEARD[path] = lines
        for g in gs:
            a, b = g.start, g.start + g.src_len
            for (s, e, t) in lines:
                s2, e2 = max(s, a), min(e, b)
                if e2 - s2 < 0.6:
                    continue
                if len(t) > 40:
                    t = t[:38] + "…"
                n += 1
                png = text.caption(os.path.join(wd, f"auto_{n}.png"), W, H, st, t)
                g.overlays.append((png, s2 - a, e2 - a, True))
    return n
