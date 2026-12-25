"""Optional: turn what people say into subtitles (Korean speech recognition).

Needs `pip install faster-whisper` (프로그램의 '자동 자막 설치' 버튼이나 자동자막_설치.bat 으로 설치돼요).
The model (~500 MB) is downloaded once on first use.
"""
import os

from . import ffm, text

MODEL = os.environ.get("VLOG_WHISPER_MODEL", "small")
CHECK_MODEL = os.environ.get("VLOG_WHISPER_CHECK", "medium")   # a second, bigger ear for quotes
_BAD = ("시청해주셔서", "구독", "좋아요", "MBC", "KBS", "SBS", "자막", "감사합니다.")
_model = None
_check_model = None
HEARD = {}   # clip path -> [(start, end, text)] from the last run (used for auto captions)
TALK = {}    # clip path -> [(start, end)] of every heard utterance, clear or not (conversation turns)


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
    return _hear_paths(paths, db, progress)


def _hear_paths(paths, db, progress=None):
    import json
    from . import orient
    import time
    out = {}
    t0, done = time.time(), 0
    for i, path in enumerate(paths):
        key = orient._key(path) + "|v4"
        if key not in db:
            if progress:
                progress(0.1, f"말소리 알아듣는 중 {i + 1}/{len(paths)}" + _left(t0, done, len(paths) - i + done))
            done += 1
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
        TALK[path] = [(float(x[0]), float(x[1])) for x in db[key]]     # when anyone speaks at all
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
                if has_name(t):
                    continue          # names are misheard too often (시훈 -> 시윤): never on screen
                if len(t) > 40:
                    t = t[:38] + "…"
                n += 1
                png = text.caption(os.path.join(wd, f"auto_{n}.png"), W, H, st, t, st.get("quote_color"))
                g.overlays.append((png, s2 - a, e2 - a, True))
    return n


# ---- quotes: lines we are sure were said, so they can go on screen word for word ----
def _norm(t):
    return "".join(ch for ch in t if "\uac00" <= ch <= "\ud7a3" or ch.isdigit())


def sure_lines(clips, progress=None):
    """Before shots are chosen: lines we are sure were said in each clip ({path: [(s, e, text)]}),
    so the edit can be built around them instead of finding them by luck afterwards."""
    import json
    if not available():
        return {}
    try:
        with open(_cache_file(), encoding="utf-8") as f:
            db = json.load(f)
    except Exception:
        db = {}
    import time
    dur = {c.path: c.duration for c in clips}
    heard = _hear_paths([c.path for c in clips if c.has_audio], db, progress)
    out = {}
    t0, n = time.time(), len(heard)
    for i, (path, lines) in enumerate(heard.items()):
        cands = quote_candidates(lines)
        if cands:
            if progress:
                progress(0.12, f"확실히 들린 말 확인 중 {i + 1}/{n}" + _left(t0, i, n))
            # an edit shows only a few lines per clip, so check the clearest ones first and stop
            # once there are enough: every line on screen is still heard twice
            want = 3 + int(dur.get(path, 0) // 30)
            cands = sorted(cands, key=lambda x: -_conf_of(lines, x))
            out[path] = sorted(verify(path, cands, want=want, max_try=want * 2), key=lambda x: x[0])
    return out


def _conf_of(lines, cand):
    for x in lines:
        if abs(x[0] - cand[0]) < 0.01 and len(x) > 7:
            return x[6] + 0.5 * x[7]
    return 0.0


def _left(t0, i, n):
    """' (이 단계 약 N분 남음)' from how long the done items took; '' until there is enough to tell."""
    import time
    el = time.time() - t0
    if i < 2 or el < 20:
        return ""
    left = el / i * (n - i)
    return f" (이 단계 약 {int(left // 60) + 1}분 남음)" if left > 60 else " (이 단계 곧 끝나요)"


import re as _re

# common words that look like "name + 이/아/야" but are not names
_NOT_NAMES = {"고양", "호랑", "원숭", "거북", "어린", "괜찮", "어떡", "그렇", "이렇", "저렇", "어떻", "놀이",
              "하나", "다섯", "여섯", "일곱", "여덟", "아홉", "엄마", "아빠", "할미", "언니", "누나", "오빠",
              "형아", "동생", "친구", "선생", "아저", "아줌", "할아", "할머",
              "똑같", "깨끗", "따뜻", "느긋", "반듯", "가볍", "무겁", "진짜", "정말", "아니"}
_PARTICLES = "가|는|도|랑|를|의|한테|하고|에게|네|만|까지|처럼|보다|야|아|"


def _batchim(ch):
    o = ord(ch) - 0xAC00
    return 0 <= o < 11172 and o % 28 != 0


def has_name(text):
    """Does this line probably contain a person's given name? Korean names are spoken as
    '시훈이가', '시훈이한테', '시훈아', '지우야'. Unsure -> treat as a name (leave it out)."""
    words = _re.findall(r"[가-힣]+", text or "")
    for k, w in enumerate(words):
        last = k == len(words) - 1 and len(words) > 1          # '잠옷이야', '진짜야' at the end = "it is ...", not a call
        m = _re.fullmatch(r"([가-힣]{2})이(" + _PARTICLES + ")", w)
        if m and _batchim(m.group(1)[-1]) and m.group(1) not in _NOT_NAMES \
                and not (last and m.group(2) in ("야", "아", "")):
            return True
        m = _re.fullmatch(r"([가-힣]{2})(아|야)", w)
        if m and not last and m.group(1) not in _NOT_NAMES and (_batchim(m.group(1)[-1]) == (m.group(2) == "아")):
            return True
    return False


def quote_candidates(lines):
    """Short, clearly heard, complete lines (the small model is confident about every word)."""
    out = []
    for x in lines:
        s, e, t = x[0], x[1], x[2].strip()
        if len(x) <= 6:
            continue                       # no word confidence: never quote
        conf, low = x[6], x[7]
        n = len(_norm(t))
        if has_name(t):
            continue                       # a name is the word most often misheard
        if conf >= 0.8 and low >= 0.45 and 3 <= n <= 18 and 0.4 <= e - s <= 6 and plausible(x, strict=True):
            out.append((float(s), float(e), t))
    return out


def _check_ear():
    global _check_model
    if _check_model is None:
        from faster_whisper import WhisperModel
        _check_model = WhisperModel(CHECK_MODEL, device="cpu", compute_type="int8")
    return _check_model


def verify(path, cands, progress=None, want=None, max_try=None):
    """Hear each candidate again with a bigger model; keep it only when both agree.
    Two different ears agreeing on the same words = we can put them on screen."""
    import difflib
    import json
    import numpy as np
    from . import orient
    if not cands:
        return []
    cf = os.path.join(os.path.dirname(_cache_file()), "말소리확인.json")
    try:
        with open(cf, encoding="utf-8") as f:
            db = json.load(f)
    except Exception:
        db = {}
    base = orient._key(path) + "|" + CHECK_MODEL
    out, dirty, tried = [], False, 0
    for s, e, t in cands:
        if want and len(out) >= want:
            break
        k = f"{base}|{s:.2f}|{e:.2f}"
        if k not in db:
            if max_try and tried >= max_try:
                continue          # cached ones are still free to use
            tried += 1
            try:
                raw = ffm.pipe(["-ss", f"{max(0, s - 0.35):.2f}", "-t", f"{e - s + 0.7:.2f}", "-i", path,
                                "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
                audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
                segs, _ = _check_ear().transcribe(audio, language="ko", beam_size=5, vad_filter=False,
                                                  condition_on_previous_text=False)
                db[k] = " ".join(x.text.strip() for x in segs)
            except Exception:
                db[k] = ""
            dirty = True
        a, b = _norm(t), _norm(db[k])
        if a and b and difflib.SequenceMatcher(None, a, b).ratio() >= 0.86:
            out.append((s, e, t))
    if dirty:
        try:
            with open(cf, "w", encoding="utf-8") as f:
                json.dump(db, f, ensure_ascii=False)
        except Exception:
            pass
    return out


def place_quotes(segs, heard, progress=None):
    """Put double-checked spoken lines on the shots where they are said (timed to the speech).
    A shot with a quote gets no other caption: what was really said beats anything we could write."""
    by_path = {}
    for g in segs:
        if g.kind == "body" and g.layout == "single" and g.speed == 1 and g.orig_volume > 0.2:
            by_path.setdefault(g.clip.path, []).append(g)
    n = 0
    for i, (path, gs) in enumerate(by_path.items()):
        lines = (heard or {}).get(path) or []
        cands = []
        for s, e, t in quote_candidates(lines):
            # inside a shot, or close enough that the shot can slide over it
            if any(g.start - 4.5 <= s and e <= g.start + g.src_len + 4.5 for g in gs):
                cands.append((s, e, t))
        if not cands:
            continue
        if progress:
            progress(0.32, f"확실히 들린 말 확인 중 {i + 1}/{len(by_path)}")
        for s, e, t in verify(path, cands):
            _nudge(segs, gs, s, e)
            for g in gs:
                a, b = g.start, g.start + g.src_len
                if a + 0.2 <= s and e <= b - 0.1 and len(g.quotes) < 2:
                    t0 = max(0.15, s - a - 0.1)
                    t1 = min(g.out_len - 0.1, max(e - a + 0.7, t0 + 1.4))
                    if g.quotes and t0 < g.quotes[-1][1] + 0.2:
                        continue
                    if t1 - t0 >= 1.0:
                        g.quotes.append((t0, t1, t.rstrip(".")))
                        n += 1
                    break
    return n


def _nudge(segs, gs, s, e):
    """Slide a shot (at most 4 s) so a sure line falls inside it: a moment with words we
    can show is worth more than the same moment a little earlier or later."""
    if any(g.start + 0.2 <= s and e <= g.start + g.src_len - 0.1 for g in gs):
        return
    for g in gs:
        L = g.src_len
        if e - s > L - 0.5 or g.punch is not None or getattr(g, "quotes", None) or g.caption:
            continue
        k = segs.index(g)
        if k and segs[k - 1].kind == "card":
            continue            # the card plays the footage just before this shot
        new = min(max(g.start, e + 0.6 - L), s - 0.6)
        if abs(new - g.start) > 4.0 or new < 0:
            continue
        need = new + (L + g.handle) * g.speed + 0.12
        if need > g.clip.duration:
            continue
        used = [(o.start, o.start + o.src_len) for o in segs if o is not g and o.clip is g.clip]
        used += [(o.start2, o.start2 + o.src_len) for o in segs
                 if o is not g and getattr(o, "clip2", None) is g.clip]
        if any(new < b_ + 0.3 and a_ < new + L + 0.3 for a_, b_ in used):
            continue
        g.start = new
        return
