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
    """[(start, end, text, avg_logprob, no_speech_prob, compression_ratio)] of what is said."""
    import numpy as np
    raw = ffm.pipe(["-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    segs, _ = _get_model().transcribe(audio, language="ko", vad_filter=True, beam_size=5,
                                      condition_on_previous_text=False, word_timestamps=True)
    out = []
    for s in segs:
        t = s.text.strip()
        if not t:
            continue
        # how sure the recogniser is of this very line: the mean word probability
        # (avg_logprob is shared by every line decoded in the same 30 s window)
        ws = [w.probability for w in (s.words or [])]
        conf = float(sum(ws) / len(ws)) if ws else 0.5
        low = float(min(ws)) if ws else 0.5
        out.append((round(s.start, 2), round(s.end, 2), t, round(s.avg_logprob, 3),
                    round(s.no_speech_prob, 3), round(s.compression_ratio, 2), round(conf, 3), round(low, 3)))
    return out


def _hangul_ratio(t):
    letters = [ch for ch in t if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "\uac00" <= ch <= "\ud7a3") / len(letters)


def plausible(line, strict=False):
    """Is this recognised line trustworthy enough to show or to act on?
    The recogniser often mishears children and noisy rooms; a wrong line is worse than none.
    strict: for picking captions from what was said (needs to be clearly heard)."""
    t = line[2]
    lp = line[3] if len(line) > 3 else -0.5
    nsp = line[4] if len(line) > 4 else 0.3
    cr = line[5] if len(line) > 5 else 1.5
    if len(line) > 6:          # word probabilities: the most direct measure
        conf, low = line[6], line[7]
        if conf < (0.75 if strict else 0.6) or low < (0.35 if strict else 0.2):
            return False
        if lp < -1.2 or nsp > 0.6 or cr > 2.4:
            return False
    elif lp < (-0.55 if strict else -0.8) or nsp > (0.4 if strict else 0.55) or cr > 2.4:
        return False
    if len(t) <= 14 and any(b in t for b in _BAD):
        return False
    syll = sum(1 for ch in t if "\uac00" <= ch <= "\ud7a3")
    if syll < 2 or _hangul_ratio(t) < 0.8:
        return False
    # the same syllable over and over (ㅋㅋ aside) is the recogniser looping
    core = [ch for ch in t if "\uac00" <= ch <= "\ud7a3"]
    if len(core) >= 6 and len(set(core)) <= 2:
        return False
    return True


def clean(lines, strict=False):
    """Keep plausible lines; drop a line repeated 3+ times in a row (recogniser loop)."""
    out, last, run = [], None, 0
    for x in lines:
        run = run + 1 if x[2] == last else 1
        last = x[2]
        if run >= 3:
            continue
        if plausible(x, strict):
            out.append(tuple(x))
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
        key = orient._key(path) + "|v3"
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
        out[path] = clean(db[key], strict=True)      # only clearly heard lines are used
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
        lines = clean(transcribe(path, wd))
        HEARD[path] = [x for x in lines if plausible(x, strict=True)]
        for g in gs:
            a, b = g.start, g.start + g.src_len
            for (s, e, t, *_rest) in lines:
                s2, e2 = max(s, a), min(e, b)
                if e2 - s2 < 0.6:
                    continue
                if len(t) > 40:
                    t = t[:38] + "…"
                n += 1
                png = text.caption(os.path.join(wd, f"auto_{n}.png"), W, H, st, t)
                g.overlays.append((png, s2 - a, e2 - a, True))
    return n
