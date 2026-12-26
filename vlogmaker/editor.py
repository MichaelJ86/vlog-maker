"""The automatic editor: clips in -> finished vlog out.

Pipeline
  1. read every clip (time taken, orientation, slow-motion, ...)
  2. score every moment (sharpness, motion, voices, brightness)
  3. pick the best moments, sized to the music's beat
  4. build the story: teaser -> title -> day chapters -> ending -> bonus clip
  5. render each piece (colour grade, grain, push-in, text) and join them
  6. add background music that ducks under voices, normalise loudness
"""
import datetime as dt
import json
import os
import random
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import analyze, ffm, fx, music, orient, scene, sound, styles, text
from .paths import WORK_DIR

FPS = 30
CUT = 1.0 / FPS   # a "cut" is a one-frame cross-fade so every join uses the same machinery
WEEK_KO = ["월", "화", "수", "목", "금", "토", "일"]
WEEK_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class Seg:
    def __init__(self, clip, start, out_len, kind="body", speed=1.0):
        self.clip = clip
        self.start = float(start)
        self.out_len = float(out_len)
        self.speed = speed            # 0.5 = slow motion
        self.kind = kind              # teaser | title | body | ending | cookie
        self.overlays = []            # (png, t0, t1, fade)
        self.fade_in = None           # (color, seconds)
        self.fade_out = None
        self.orig_volume = 1.0
        self.zoom = 0.0               # push-in amount over the segment (+in / -out)
        self.trans = ("dissolve", 0.35)  # how this shot comes in: cut | dissolve | fadewhite | fadeblack
        self.handle = 0.0             # extra seconds rendered at the end for the next transition
        self.layout = "single"        # single | collage | card | split
        self.cells = []               # collage: [(clip, start)]
        self.step = 0.3               # collage: delay between cells appearing
        self.clip2 = None             # split screen: second clip
        self.start2 = 0.0
        self.card_text = ("", "")     # polaroid caption
        self.scene = None             # what is happening (scene.py), e.g. "birthday"
        self.punch = None             # seconds into the shot where a quick punch-in happens
        self.punch_kind = None        # what was heard there: laugh / scream / cheer
        self.ai_effect = None         # effect the AI editor picked (preset key) or None
        self.sfx = []                 # (name, time) little sound effects
        self.auto_caption = False
        self.split_exit = None        # split screen ends by zooming into pane 0 (top/left) or 1
        self.blend = False            # smooth slow motion for normal-speed footage
        self.chip = None              # time sticker text
        self.chapter = False
        self.caption = None
        self.quotes = []              # [(t0, t1, text)] words really said, double-checked

    @property
    def src_len(self):
        return self.out_len * self.speed

    def to_dict(self):
        return dict(kind=self.kind, clip=self.clip.name, start=round(self.start, 2),
                    length=round(self.out_len, 2), speed=self.speed, caption=self.caption,
                    chapter=self.chapter, layout=self.layout,
                    trans=list(self.trans) if self.trans else None,
                    clip2=self.clip2.name if self.clip2 else None,
                    punch=self.punch, slowmo=self.blend, scene=self.scene,
                    design=getattr(self, "card_design", None), soft_ok=getattr(self, "soft_ok", False),
                    quotes=[[round(a, 2), round(b, 2), t] for a, b, t in self.quotes],
                    caption_src=getattr(self, "caption_src", None), caption_p=getattr(self, "caption_p", None),
                    hook=getattr(self, "hook", False),
                    talk_kept=getattr(self, "talk_kept", None), talk=getattr(self, "talk", False),
                    piece=getattr(self, "talk_piece", False))


FINAL_V = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-maxrate", "12M", "-bufsize", "24M",
           "-pix_fmt", "yuv420p"]


class Cancelled(Exception):
    pass


def _log(progress, frac, msg):
    if progress:
        progress(frac, msg)
    else:
        print(f"[{frac*100:5.1f}%] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def read_captions(path):
    """`자막.txt`: one line per clip -> `파일이름 | 자막` (use *별표* to emphasise)."""
    caps = {}
    if not path or not os.path.exists(path):
        return caps
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            k, v = line.split("|", 1)
            if v.strip():
                caps[os.path.splitext(k.strip())[0]] = v.strip()
    return caps


def write_caption_template(path, clips):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 클립마다 자막을 적어주세요. 형식:  파일이름 | 자막\n")
        f.write("# *별표*로 감싼 말은 크고 예쁜 색으로 강조돼요. 비워두면 자막 없이 만들어요.\n")
        f.write("# 줄바꿈은 \\n 으로 적어요.  예) 20251225_075036 | 산타 할아버지 *다녀가셨다!*\n\n")
        for c in clips:
            f.write(f"{c.name} | \n")


# --------------------------------------------------------------------- planning

def _choose_canvas(clips, aspect):
    if aspect in ("9:16", "vertical", "세로"):
        return 1080, 1920
    if aspect in ("16:9", "horizontal", "가로"):
        return 1920, 1080
    if aspect in ("1:1", "square", "정사각"):
        return 1080, 1080
    port = sum(c.duration for c in clips if c.portrait)
    return (1080, 1920) if port >= sum(c.duration for c in clips) / 2 else (1920, 1080)


def _pick_windows(clip, length, k, used, min_score=-0.9, gap=0.8):
    starts, sc = analyze.window_scores(clip, length)
    sc = sc.copy()
    out = []
    for (a, b) in used:
        sc[(starts + length > a - gap) & (starts < b + gap)] = -99
    for _ in range(k):
        if len(sc) == 0:
            break
        i = int(np.argmax(sc))
        if sc[i] < min_score:
            break
        s = float(starts[i])
        out.append((s, sc[i]))
        sc[(starts + length > s - gap) & (starts < s + length + gap)] = -99
    return out


def _snap_quiet(clip, s, L, used, reach=0.45):
    """Nudge a shot so it starts and ends in a quieter moment (not mid-word)."""
    loud = clip.metrics.get("loud") if clip.metrics else None
    if loud is None or len(loud) < 3:
        return s
    best, best_v = s, None
    for d in np.arange(-reach, reach + 1e-6, analyze.STEP):
        s2 = s + d
        if s2 < 0.1 or s2 + L > clip.duration - 0.1:
            continue
        if any(s2 + L > a - 0.2 and s2 < b + 0.2 for a, b in used):
            continue
        i0 = int(s2 / analyze.STEP)
        i1 = min(len(loud) - 1, int((s2 + L) / analyze.STEP))
        v = loud[i0] + loud[i1] + 0.5 * abs(d)
        if best_v is None or v < best_v:
            best, best_v = s2, v
    return float(best)


def _lively(c):
    """Something we can tell happens in this clip: a line surely said, or laughter, cheering, a shout."""
    if getattr(c, "sure_lines", None):
        return True
    try:
        return any(sound.heard(c, k, t, t + 2.0) for k in ("laugh", "cheer", "scream")
                   for t in np.arange(0.0, max(0.0, c.duration - 1.0), 1.0))
    except Exception:
        return True


def _clip_character(c):
    """'talk' (people talking a lot), 'action' (lots of movement) or 'calm'."""
    m = c.metrics
    if not m or c.score is None:
        return "calm"
    loud = m["loud"]
    talk = float(np.mean(loud > np.median(loud) + 6)) if len(loud) else 0
    mot = float(np.percentile(m["motion"], 70)) if len(m["motion"]) else 0
    if mot > 9 and float(np.median(c.score)) > -0.6:
        return "action"
    if talk > 0.3 and c.has_audio:
        return "talk"
    return "calm"


def _add_slowmo(body, beat, need_reason=False):
    """Slow motion only for the few most dynamic moments (about one per minute), never on talking."""
    total = sum(g.out_len for g in body)
    budget = max(1, int(total / 60))
    cands = []
    for k, g in enumerate(body):
        c = g.clip
        if g.layout != "single" or g.caption or g.chapter or not c.metrics or g.out_len < 4 * beat - 0.01:
            continue
        if _clip_character(c) == "talk":
            continue
        mot = c.metrics["motion"]
        i0, i1 = int(g.start / analyze.STEP), int((g.start + g.out_len) / analyze.STEP)
        if i1 - i0 < 3 or i1 > len(mot):
            continue
        m = float(np.mean(mot[i0:i1]))
        if m < 7 and not c.is_slowmo_source:
            continue
        if need_reason and not c.is_slowmo_source:
            # a shaky camera is not a moment: replay only what was heard or clearly seen happening
            from .moments import _ACTIVE_SCENES, _strict_scene

            def _mom_strict(g):
                return _strict_scene(g)[0]
            s, e = g.start, g.start + g.out_len
            if not (_mom_strict(g) in _ACTIVE_SCENES or any(sound.heard(c, k, s, e) for k in ("laugh", "cheer", "run"))):
                continue
        cands.append((m + (6 if c.is_slowmo_source else 0), k))
    cands.sort(reverse=True)
    chosen = []
    for _m, k in cands:
        if len(chosen) >= budget:
            break
        if all(abs(k - j) >= 6 for j in chosen):
            chosen.append(k)
    for k in chosen:
        g = body[k]
        g.speed = 0.5 if g.clip.is_slowmo_source else 0.6
        g.blend = not g.clip.is_slowmo_source
        g.orig_volume = 0.0


def _split_crop(clip, s, e, keep):
    """Where to cut a pane out of this clip so every face stays whole: the crop offset as a
    fraction (0 = top / left, 0.5 = centre), or None when the faces cannot all fit
    (a singer's head cut off at the top of the pane is worse than no split at all).
    `keep` = the part of the frame a pane shows along the cut direction (0-1)."""
    from . import scene
    if not orient.available():
        return 0.5
    spans = []
    for f in (0.2, 0.5, 0.8):
        fr = scene._grab(clip, s + (e - s) * f, size=480)
        if fr is None:
            continue
        h, w = fr.shape[:2]
        det = orient._detector(w, h)
        det.setInputSize((w, h))
        _n, faces = det.detect(fr)
        vert = h >= w
        for r in (faces if faces is not None else []):
            x, y, bw, bh = (float(v) for v in r[:4])
            if bw < w * 0.05:
                continue
            if vert:      # head and hair above the box, chin below it
                spans.append(((y - 0.45 * bh) / h, (y + 1.2 * bh) / h))
            else:
                spans.append(((x - 0.3 * bw) / w, (x + 1.3 * bw) / w))
    if not spans:
        return 0.5
    lo = max(0.0, min(a for a, _ in spans))
    hi = min(1.0, max(b for _, b in spans))
    if hi - lo > keep:
        return None
    start = min(max((lo + hi) / 2 - keep / 2, 0.0), 1.0 - keep)      # window start, 0..1-keep
    return start / (1.0 - keep) if keep < 1 else 0.5


def _speech_spans(clip, groups=("speech",)):
    """Merged [(start, end)] of when anyone talks: every heard utterance (clear or not) plus the
    sound model's frames for these groups (a shy child's quiet answer is often not written down;
    laughing, crying or a squeal right after it belongs to the same moment)."""
    from . import subs, sound
    spans = [tuple(x) for x in subs.TALK.get(clip.path, [])]
    snd = getattr(clip, "sound", None) or {}
    for grp in groups:
        v = snd.get(grp) or []
        th = sound.THRESH.get(grp, 0.5)
        spans += [(i * sound.HOP, (i + 1) * sound.HOP) for i, p in enumerate(v) if p >= th]
    spans.sort()
    out = []
    for a, b in spans:
        if out and a <= out[-1][1] + 0.3:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _keep_answers(segs, max_add=12.0, turn_gap=6.0, min_shot=2.0, max_piece=20.0, wait=3.0):
    """A shot must not end in the middle of a conversation: a question or a remark, then the
    answer, is one piece (say it - silence - say it again - the child's reply - the reaction).
    When real words are heard at the cut, the shot runs on through the exchange (voices, laughs,
    squeals that follow within `turn_gap` s) up to max_add s more, never stopping mid-sound.
    Waits longer than `wait` s with nothing heard are cut out (jump cuts in the same scene).
    These shots are marked `talk`: the voice is lifted and the music dips under them.
    A later shot of the same clip that would overlap is moved on or dropped."""
    from . import subs
    out = []
    for g in segs:
        words = subs.TALK.get(g.clip.path) if g.kind == "body" else None
        if not words or g.layout != "single" or g.speed != 1 or g.orig_volume <= 0:
            out.append(g)
            continue
        end = g.start + g.src_len
        if not any(a < end and b > end - 1.5 for a, b in words):
            out.append(g)            # nobody is saying anything at the cut
            continue
        spans = _speech_spans(g.clip, ("speech", "laugh", "scream", "cry", "cheer"))
        pieces, p0, last, added = [], g.start, end, 0.0
        for a, b in spans:
            if b <= end - 1.5:
                continue
            if a > last + turn_gap:
                break
            np0 = p0
            if a > last + wait and a > end:            # a long wait with nothing heard: cut it out
                np0 = a - 0.5
            take = max(0.0, b - max(a, end))
            if added + take > max_add or b + 0.35 - np0 > max_piece:
                break                                  # never stop in the middle of a sound
            if np0 != p0:
                pieces.append((p0, last + 0.5))
                p0 = np0
            added += take
            last = max(last, b)
        new_end = min(last + 0.35, g.clip.duration - 0.25)
        if new_end <= end + 0.3:
            out.append(g)
            continue
        pieces.append((p0, new_end))
        pieces = [(a, min(b, new_end)) for a, b in pieces if min(b, new_end) - a >= 1.8] or [(g.start, new_end)]
        g.talk_kept = round(new_end - end, 2)
        first = True
        for a, b in pieces:
            if first:
                g.out_len = (b - g.start) / g.speed
                g.talk = True
                out.append(g)
                first = False
                continue
            h = Seg(g.clip, a, b - a, "body")
            h.trans = ("cut", CUT)
            h.orig_volume = g.orig_volume
            h.zoom = g.zoom
            h.talk_piece = True
            h.talk = True
            out.append(h)
    # later shots of the same clip must not show the same moment twice
    final = []
    for g in out:
        if g.kind != "body" or g.layout != "single" or getattr(g, "talk_piece", False):
            final.append(g)
            continue
        drop = False
        for f in final[-4:]:
            if f.kind == "body" and f.clip is g.clip and f.layout == "single" \
                    and g.start < f.start + f.src_len and g.start + g.src_len > f.start:
                cut = f.start + f.src_len - g.start
                if g.start < f.start or g.src_len - cut < max(2.0, min_shot):
                    drop = True
                    break
                g.start += cut
                g.out_len -= cut / g.speed
        if not drop:
            final.append(g)
    return final


def _trim_talk(segs, wait=0.8, pad=0.2, min_total=4.0):
    """걍밍경-style: inside a talking scene the empty pauses are cut out (jump cuts in the same
    shot), so a scene can stay on longer without dragging. Only pauses longer than `wait` s
    between heard sounds go; every word stays. Pieces under 1 s are not made (the pause stays)."""
    from . import subs
    out = []
    for g in segs:
        if g.kind != "body" or g.layout != "single" or g.speed != 1 or g.orig_volume <= 0 \
                or not subs.TALK.get(g.clip.path) or g.punch is not None:
            out.append(g)
            continue
        a0, b0 = g.start, g.start + g.src_len
        spans = [(max(a, a0), min(b, b0)) for a, b in _speech_spans(g.clip, ("speech", "laugh", "scream", "cry", "cheer"))
                 if b > a0 and a < b0]
        if len(spans) < 2:
            out.append(g)
            continue
        keep, cur = [], a0
        for (a, b), (c, d) in zip(spans, spans[1:]):
            if c - b > wait and b + pad - cur >= 1.0 and b0 - (c - pad) >= 1.0:
                keep.append((cur, b + pad))
                cur = c - pad
        keep.append((cur, b0))
        if len(keep) < 2 or sum(y - x for x, y in keep) < min_total:
            out.append(g)
            continue
        g.out_len = keep[0][1] - g.start
        out.append(g)
        for x, y in keep[1:]:
            h = Seg(g.clip, x, y - x, "body")
            h.trans = ("cut", CUT)
            h.orig_volume = g.orig_volume
            h.zoom = 0.0
            h.talk_piece = True
            h.talk = getattr(g, "talk", False)
            out.append(h)
    return out


def _make_splits(body, rng, beat, gap=4):
    """Two short clips filmed back-to-back at the same place -> one split-screen shot."""
    out, last_split, i = [], -9, 0
    while i < len(body):
        a = body[i]
        b = body[i + 1] if i + 1 < len(body) else None
        ok = (b is not None and a.layout == "single" and b.layout == "single"
              and a.clip is not b.clip and not b.chapter
              and not b.caption and a.clip.time.date() == b.clip.time.date()
              and abs((b.clip.time - a.clip.time).total_seconds()) < 30 * 60
              and a.clip.duration < 60 and b.clip.duration < 60 and len(out) - last_split >= gap
              and rng.random() < 0.8)
        if ok:
            L = min(max(a.out_len, b.out_len), b.clip.duration - b.start - 0.15,
                    a.clip.duration - a.start - 0.15)
            crops = None
            if L >= 2 * beat:
                try:
                    keep = 0.5 if a.clip.portrait else 0.6
                    crops = (_split_crop(a.clip, a.start, a.start + L, keep),
                             _split_crop(b.clip, b.start, b.start + L, keep))
                except Exception:
                    crops = (0.5, 0.5)
            if L >= 2 * beat and None not in crops:
                a.layout = "split"
                a.crop_f = crops
                a.speed, a.blend = 1.0, False
                a.clip2, a.start2 = b.clip, b.start
                a.out_len = float(L)
                a.zoom = 0.0
                out.append(a)
                # end by zooming into one pane and carry on with that video full screen
                room_b = b.clip.duration - (b.start + L) - 0.6
                room_a = a.clip.duration - (a.start + L) - 0.6
                nxt = body[i + 2] if i + 2 < len(body) else None
                if room_b >= 2 * beat or room_a < 2 * beat:
                    tgt, tclip, tstart, room = 1, b.clip, b.start + L, room_b
                else:
                    tgt, tclip, tstart, room = 0, a.clip, a.start + L, room_a
                a.split_exit = tgt
                if room >= 2 * beat and not (nxt is not None and nxt.clip is tclip and not nxt.chapter):
                    cont = Seg(tclip, tstart, min(4, int(room / beat)) * beat, "body")
                    cont.orig_volume = b.orig_volume
                    cont.zoom = 0.0
                    cont.trans = ("dissolve", 0.3)
                    cont.soft_ok = True          # coming out of a split screen
                    out.append(cont)
                last_split = len(out)
                i += 2
                continue
        out.append(a)
        i += 1
    return out


def _add_punches(body, gap=3, kinds=("laugh", "cheer")):
    """A quick punch-in where laughter / a scream / cheering is really heard (sound.py).
    A loud noise alone is not enough any more; without the sound model there are no punches."""
    from . import sound
    last = -9
    for k, g in enumerate(body):
        if g.layout != "single" or g.speed != 1 or k - last < gap or not getattr(g.clip, "sound", None):
            continue
        s, e = g.start + 0.6, g.start + g.out_len - 0.9
        if e - s < 0.5:
            continue
        hit = sound.peak(g.clip, kinds, s, e)
        if hit is None:
            continue
        kind, tm = hit
        if kind == "laugh" and sound.level(g.clip, "cry", tm - 0.5, tm + 0.5) > sound.level(g.clip, "laugh", tm - 0.5, tm + 0.5):
            continue          # crying, not laughing
        if kind == "laugh":
            from . import scene
            if not scene.visible_smile(g.clip, tm):
                continue      # heard, but nobody on screen is laughing (homework face + 꺄르르 = wrong)
        g.punch = max(0.3, tm - g.start - 0.15)
        g.punch_kind = kind
        last = k


def _add_time_chips(body, month_mode):
    """'오후 4:17' stickers when the time of day moves on (or the date, for long periods)."""
    last = None
    for g in body:
        tm = g.clip.time
        new = last is None or (tm.date() != last.date() if month_mode
                               else (tm - last).total_seconds() > 3 * 3600)
        if new:
            g.chip = f"{tm.month}월 {tm.day}일" if month_mode else fx.ampm(tm)
            last = tm


def _place_order(clips):
    """Story order: by filming time, but clips of the same day filmed in the same place
    (within 3 hours) are kept together, in the order each place was first filmed.
    Same place = phone location within 300 m, or (no location) the picture looks alike
    (CLIP similarity >= 0.83). When unsure nothing moves: plain time order stays."""
    from . import scene as _scene
    from . import places as _pl
    clips.sort(key=lambda c: (c.time, c.name))
    seq = 0
    days = {}
    for c in clips:
        days.setdefault(c.time.date(), []).append(c)
    order = []
    for d in sorted(days):
        cs = days[d]
        par = list(range(len(cs)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        emb = [None] * len(cs)
        for i, c in enumerate(cs):
            try:
                emb[i] = _scene.embed(c) if len(cs) > 1 else None
            except Exception:
                emb[i] = None
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if abs((cs[j].time - cs[i].time).total_seconds()) > 3 * 3600:
                    continue
                gi, gj = getattr(cs[i], "geo", None), getattr(cs[j], "geo", None)
                if gi and gj:
                    same = _pl.km(gi, gj) <= 0.3
                elif emb[i] is not None and emb[j] is not None:
                    same = float(emb[i] @ emb[j]) >= 0.83
                else:
                    same = False
                if same:
                    par[find(j)] = find(i)
        groups = {}
        for i, c in enumerate(cs):
            groups.setdefault(find(i), []).append(c)
        for g in sorted(groups.values(), key=lambda g: g[0].time):
            for c in g:
                c.place_grp = (d, g[0].name)      # same day, same place
            order += g
    for c in order:
        c.seq = seq
        seq += 1
    clips[:] = order


def chapter_unit(clips):
    span = (clips[-1].time - clips[0].time).days
    return "month" if span > 45 else "day"


def select_clips(clips, k, rng):
    """Pick k clips: the best-looking ones, spread evenly over the whole period."""
    q = {}
    for c in clips:
        _, sc = analyze.window_scores(c, 3.0)
        q[c.path] = float(sc.max()) + float(rng.normal(0, 0.25))  # a little variety per version
    span = (clips[-1].time - clips[0].time).days
    if span > 45:
        key = lambda c: (c.time.year, c.time.month)  # noqa: E731
    elif span > 10:
        key = lambda c: c.time.isocalendar()[:2]  # noqa: E731
    else:
        key = lambda c: c.time.date()  # noqa: E731
    groups = {}
    for c in clips:
        groups.setdefault(key(c), []).append(c)
    for g in groups.values():
        g.sort(key=lambda c: -q[c.path])
    # share the slots by sqrt(group size); every group gets one if there is room
    names = sorted(groups)
    w = np.array([np.sqrt(len(groups[n])) for n in names])
    if len(names) >= k:
        best = sorted(names, key=lambda n: -q[groups[n][0].path])[:k]
        alloc = {n: (1 if n in best else 0) for n in names}
    else:
        raw = 1 + (k - len(names)) * w / w.sum()
        alloc = {n: int(np.floor(r)) for n, r in zip(names, raw)}
        left = k - sum(alloc.values())
        for n in sorted(names, key=lambda n: -(raw[names.index(n)] % 1))[:left]:
            alloc[n] += 1
    out = []
    for n in names:
        out += groups[n][: alloc[n]]
    out.sort(key=lambda c: (getattr(c, "seq", 0), c.time, c.name))
    return out


def plan(clips, st, bpm, target, rng, captions, use_slowmo=True, time_chips=True, date_cards=True,
         include_all=False):
    beat = 60.0 / bpm
    plan.dropped = []
    segs = []
    used = {c.path: [] for c in clips}
    min_shot = float(st.get("min_shot", 0))      # no shot shorter than this (on the beat)

    def shot_len(beats):
        return max(beats, int(np.ceil(min_shot / beat - 0.05))) * beat

    dayf = st.get("day_fade") or ["fadewhite", 0.6]     # how a new day / month comes in
    day_tr = (str(dayf[0]), float(dayf[1]))
    short = target <= 25      # 10 / 20 second clips: no collage, cards, ending or cookie

    # ---- intro: highlight collage, cells pop in one by one on the beat
    teaser = []
    n_cells = 4 if len(clips) >= 2 and st.get("intro_collage", True) and not short else 0
    col_len = max(4.0, 7 * beat)
    cand = []
    for c in clips:
        for s0, sc in _pick_windows(c, col_len, 1, []):
            cand.append((sc, c, s0))
    cand.sort(key=lambda x: -x[0])
    cells, seen = [], set()
    # one cell per place first (four shots of the same claw machine is not a highlight reel),
    # then one per clip, then anything
    for rule in ("place", "clip", "any"):
        for sc, c, s0 in cand:
            if len(cells) >= n_cells:
                break
            if any(c is c0 and abs(s0 - t0) < col_len for c0, t0 in cells):
                continue
            if rule != "any" and c.path in seen:
                continue
            if rule == "place" and any(getattr(c, "place_grp", c.path) == getattr(c0, "place_grp", c0.path)
                                       for c0, _ in cells):
                continue
            seen.add(c.path)
            cells.append((c, s0))
    if n_cells and len(cells) == n_cells:
        cells.sort(key=lambda x: rng.random())
        col = Seg(cells[0][0], cells[0][1], col_len, "teaser")
        col.layout = "collage"
        col.cells = cells
        col.step = beat
        col.fade_in = ("black", 0.5)
        col.orig_volume = 0.0
        teaser.append(col)
    segs += teaser

    # ---- title shot: calm, sharp moment
    title_len = 2.6 if short else max(3.2, st["title_beats"] * beat)
    if st.get("title_sec") and not short:      # a cold open has a fixed length
        title_len = float(st["title_sec"])
    best = None
    teaser_spans = {}
    for g in teaser:
        for c0, s0 in g.cells:
            teaser_spans.setdefault(c0.path, []).append((s0 - 1.0, s0 + g.out_len + 1.0))
    for c in clips:
        if c.duration < title_len + 0.5:
            continue
        starts, sc = analyze.window_scores(c, title_len)
        sc = sc.copy()
        for a, b in teaser_spans.get(c.path, []):
            sc[(starts + title_len > a) & (starts < b)] -= 50
        mrel = np.interp(starts, c.t, c.metrics["motion"]) / (np.median(c.metrics["motion"]) + 1e-6)
        if st.get("title_pick") == "fun":     # open on the liveliest, loudest moment (a hook)
            lrel = np.interp(starts, c.t, c.metrics["loud"]) - np.median(c.metrics["loud"])
            calm = sc + 0.08 * mrel + 0.04 * lrel
            # a real laugh or cheer is the best hook there is
            try:
                joy = np.array([1.0 if (sound.heard(c, "laugh", a, a + title_len) or
                                        sound.heard(c, "cheer", a, a + title_len)) else 0.0 for a in starts])
                calm = calm + 1.5 * joy
            except Exception:
                pass
        else:
            calm = sc - 0.15 * mrel
        i = int(np.argmax(calm))
        if best is None or calm[i] > best[0]:
            best = (calm[i], c, float(starts[i]))
    title_seg = None
    if best:
        title_seg = Seg(best[1], best[2], title_len, "title")
        title_seg.orig_volume = st.get("title_orig_volume", st["teaser_orig_volume"])
        # a cold open (no collage, the title sits on a lively moment with its sound) is content
        title_seg.hook = st.get("title_pick") == "fun" and not teaser
        title_seg.zoom = st["push_in"] * 1.2
        title_seg.trans = ("dissolve", 0.6)
        if not teaser:
            title_seg.fade_in = ("black", 0.8)
        segs.append(title_seg)
        used[best[1].path].append((best[2], best[2] + title_len))

    # ---- body: budget per clip, best windows, chronological
    intro_len = sum(g.out_len for g in segs)
    body_target = max(4.0, target - intro_len - 0.8) if short else max(10.0, target - intro_len - 7.0)
    # lots of clips (a whole year...)? keep the best ones, spread over the period
    max_clips = max(3, int(body_target / max(float(st.get("min_shot", 0)), beat * 2) * 0.95))
    # include_all (automatic length, a normal number of clips): every clip the user added is used
    pool = select_clips(clips, max_clips, rng) if len(clips) > max_clips and not include_all else clips
    weights = np.array([c.duration ** 0.6 for c in pool])
    budgets = body_target * weights / weights.sum()
    share = float(st.get("clip_share_max", 0) or 0)     # one long clip must not take over the video
    cap = share * body_target if share else 1e9
    if share:
        budgets = np.minimum(budgets, cap)
    # a clip where nothing can be shown to happen (no sure words, no laugh, cheer or shout)
    # gets half the room: watching the same quiet moment for 15 s is the dull part of a video
    clip_cap = {c.path: cap for c in pool}
    if share:
        for i, c in enumerate(pool):
            if not _lively(c):
                clip_cap[c.path] = cap * 0.5
                budgets[i] = min(budgets[i], cap * 0.5)
    body = []
    for c, budget in zip(pool, budgets):
        got = 0.0
        tries = 0
        kind = _clip_character(c)
        # first the moments with words we are sure were said: they become captions later
        for qs, qe, _t in sorted(getattr(c, "sure_lines", None) or [], key=lambda x: x[0]):
            if got >= budget * 0.85:
                break
            L = shot_len(int(rng.choice(st["cut_beats"])))
            L = max(L, min(qe - qs + 1.6, shot_len(10)))
            if L > c.duration - 0.4:
                L = c.duration - 0.4
            if qe - qs > L - 1.0:
                continue
            s0 = min(max(0.0, qs - 0.8), c.duration - 0.4 - L)
            if s0 > qs - 0.3 or any(s0 < b + 0.3 and s0 + L > a - 0.3 for a, b in used[c.path]):
                continue
            g = Seg(c, s0, L, "body")
            g.orig_volume = st["orig_volume"]
            g.zoom = st["push_in"] * (1 if len(body) % 2 == 0 else -1)
            used[c.path].append((s0, s0 + L))
            body.append(g)
            got += L
        while got < budget * 0.85 and tries < 12:
            tries += 1
            # talking -> let it breathe; lots of action -> quick cuts
            choices = {"talk": [6, 8, 8, 10], "action": [4, 6, 6, 8]}.get(kind, st["cut_beats"])
            beats = int(rng.choice(choices))
            L = shot_len(beats)
            factor, blend = 1.0, False   # slow motion is added sparingly afterwards
            src_L = L * factor
            if src_L > c.duration - 0.4:
                L = max(beat * 2, (c.duration - 0.4) / factor)
                src_L = L * factor
            if src_L <= 0.6:
                break
            # every clip gets at least one shot (she filmed it for a reason);
            # extra shots must be decent
            w = _pick_windows(c, src_L, 1, used[c.path],
                              min_score=-4 if got == 0 else -0.6)
            if not w:
                break
            s, sc = w[0]
            s = _snap_quiet(c, s, src_L, used[c.path])
            g = Seg(c, s, L, "body", speed=factor)
            g.blend = blend
            g.orig_volume = 0.0 if factor < 1 else st["orig_volume"]
            g.zoom = st["push_in"] * (1 if len(body) % 2 == 0 else -1)
            used[c.path].append((s, s + src_L))
            body.append(g)
            got += L
    # still short of the target? add the best leftover moments anywhere
    missing = body_target - sum(g.out_len for g in body)
    guard = 0
    while missing > beat * 3 and guard < 40:
        guard += 1
        beats = int(rng.choice(st["cut_beats"]))
        L = shot_len(beats)
        best = None
        for c in pool:
            if L > c.duration - 0.4:
                continue
            if sum(g.out_len for g in body if g.clip is c) + L > max(clip_cap.get(c.path, cap), 0) + 0.5:
                continue
            w = _pick_windows(c, L, 1, used[c.path], min_score=-1.0)
            if w and (best is None or w[0][1] > best[0]):
                best = (w[0][1], c, w[0][0])
        if not best:
            break
        _, c, s0 = best
        s0 = _snap_quiet(c, s0, L, used[c.path])
        g = Seg(c, s0, L, "body")
        g.orig_volume = st["orig_volume"]
        g.zoom = st["push_in"] * (1 if len(body) % 2 == 0 else -1)
        used[c.path].append((s0, s0 + L))
        body.append(g)
        missing -= L
    # every clip in the pool gets a body shot, even a short or shaky one (it was filmed for a reason)
    have = {g.clip.path for g in body}
    for c in pool:
        if c.path in have or c.duration < 0.8:
            continue
        L = min(shot_len(4), max(1.0, c.duration - 0.2))
        w = _pick_windows(c, L, 1, used[c.path], min_score=-99) or _pick_windows(c, L, 1, [], min_score=-99)
        s0 = w[0][0] if w else max(0.0, (c.duration - L) / 2)
        g = Seg(c, s0, L, "body")
        g.orig_volume = st["orig_volume"]
        g.zoom = st["push_in"] * (1 if len(body) % 2 == 0 else -1)
        used[c.path].append((s0, s0 + L))
        body.append(g)
        have.add(c.path)
    plan.dropped = [(c.name, "길이에 맞추려고 좋은 장면 위주로 고르면서 빠짐") for c in clips if c not in pool] + \
                   [(c.name, "너무 짧음 (1초 미만)") for c in pool if c.path not in have]
    if target <= 25:      # short reels: stay close to the length asked for
        while len(body) > 2 and sum(g.out_len for g in body) > body_target + 0.6:
            cnt = {}
            for g in body:
                cnt[g.clip.path] = cnt.get(g.clip.path, 0) + 1
            multi = [g for g in body if cnt[g.clip.path] > 1]
            if not multi:      # never drop a clip's only shot just to hit the length
                break
            body.remove(max(multi, key=lambda g: g.out_len))
    body.sort(key=lambda g: (getattr(g.clip, "seq", 0), g.clip.time, g.clip.name, g.start))

    # chapters (a new day, or a new month for long periods) and captions
    month_mode = chapter_unit(clips) == "month"
    last_day, seen_clip = None, set()
    for g in body:
        day = (g.clip.time.year, g.clip.time.month) if month_mode else g.clip.time.date()
        if day != last_day:
            g.chapter = True
            if last_day is not None:
                g.trans = day_tr
            last_day = day
        if g.clip.name not in seen_clip:
            seen_clip.add(g.clip.name)
            g.caption = captions.get(g.clip.name)
    tlist = st.get("transitions")
    leak_gap = float(st.get("leak_gap_min", 0))     # a light leak when hours pass within a day
    last_leak = last_fancy = -9
    for k, g in enumerate(body):
        if (leak_gap and k and g.trans[0] == "dissolve" and body[k - 1].clip is not g.clip and k - last_leak >= 3
                and body[k - 1].clip.time.date() == g.clip.time.date()
                and (g.clip.time - body[k - 1].clip.time).total_seconds() >= leak_gap * 60):
            g.trans = ("leak", 0.8)
            last_leak = k
            continue
        if g.trans[0] == "dissolve":
            g.trans = ("dissolve", float(st.get("dissolve", 0.35)))
            new_clip = k and body[k - 1].clip is not g.clip
            gap = (g.clip.time - body[k - 1].clip.time).total_seconds() if new_clip else 0
            # pro editors cut between clips; the next clip's sound comes in a moment early (J-cut)
            # so the cut never jolts. A dissolve is kept for time passing (and jumps inside a clip).
            jcut = st.get("jcut_gap_min")
            if jcut is not None and ((new_clip and gap < float(jcut) * 60)
                                     or (k and not new_clip and st.get("jcut_same_clip"))):
                g.trans = ("jcut", float(st.get("jcut_len", 0.3)))
            elif new_clip and jcut is not None:
                g.soft_ok = True                 # time has passed: a dissolve says so
            if tlist and new_clip:
                every = int(st.get("transition_every", 1))
                fancy_since = k - last_fancy
                if fancy_since >= every:
                    kind = str(rng.choice(tlist))
                    if kind != "fade":
                        g.trans = (kind, 0.32)
                        last_fancy = k
    # zoom: keep one direction through consecutive shots of the same clip
    for a, b in zip(body, body[1:]):
        if a.clip is b.clip and a.zoom:
            b.zoom = a.zoom
    if use_slowmo and st.get("slowmo"):
        _add_slowmo(body, beat, need_reason=bool(st.get("slowmo_evidence")))
    body = _make_splits(body, rng, beat, int(st.get("split_gap", 4)))
    _add_punches(body, st.get("punch_gap", 3), tuple(st.get("punch_sounds", ["laugh", "cheer"])))
    if time_chips:
        _add_time_chips(body, month_mode)
    # a polaroid "photo" freezes the first moment of every new day / month
    out_body = []
    from . import cards as _cards
    n_ch = sum(1 for g in body if g.chapter)
    card_designs = _cards.plan(n_ch, st, rng)
    cmax = int(st.get("card_max", 99))
    if target < 75:          # a short video has room for one card at most
        cmax = min(cmax, 1)
    # pro vlogs use few full-screen cards: the first day, then evenly spaced; the rest a small label
    keep_cards = ({int(round(j * (n_ch - 1) / max(1, cmax - 1))) for j in range(cmax)} if n_ch > cmax
                  else set(range(n_ch)))
    ch_i = -1
    for g in body:
        if g.chapter:
            ch_i += 1
            if ch_i not in keep_cards and date_cards and not short:
                d0 = g.clip.time.date()
                g.chip = f"{d0.month}월" if month_mode else f"{d0.month}월 {d0.day}일 ({WEEK_KO[d0.weekday()]})"
                g.chapter = False
                out_body.append(g)
                continue
        if g.chapter and date_cards and not short:
            card = Seg(g.clip, g.start, 1.8 if target < 75 else max(2.2, 4 * beat), "card")
            card.layout = "card"
            card.card_text = (_month_texts if month_mode else _date_texts)(g.clip.time.date())
            card.card_design = card_designs.pop(0) if card_designs else "polaroid"
            card.card_month = month_mode
            card.trans = ((day_tr[0], day_tr[1] if day_tr[0] == "leak" else min(day_tr[1], 0.5))
                          if (out_body or segs) else ("cut", CUT))
            card.orig_volume = 0.0
            card.zoom = st["push_in"]
            card.live = None
            can_live = card.card_design in _cards.LIVE and g.layout == "single" and g.speed == 1
            if can_live and g.punch is None and g.start >= card.out_len + 0.1:
                # footage from just before the shot plays under the card, then the shot follows on
                card.start = g.start - card.out_len
                card.live = _cards.LIVE[card.card_design]
                card.orig_volume = g.orig_volume * 0.85
                card.zoom = 0.0
            elif can_live and g.start + card.out_len + g.out_len + 0.6 <= g.clip.duration:
                # the footage plays on under the card and the shot simply continues after it
                card.live = _cards.LIVE[card.card_design]
                card.orig_volume = g.orig_volume * 0.85
                card.zoom = 0.0
                g.start += card.out_len
                if g.punch is not None:
                    g.punch -= card.out_len
                    if g.punch < 0.4:
                        g.punch, g.punch_kind = None, None
            out_body.append(card)
            if g.chip and any(ch.isdigit() for ch in g.chip) and "일" in g.chip:
                g.chip = None         # the card already says the date: no second '10월 10일' on top
            g.chapter = False
            g.trans = ("dissolve", 0.45)
        out_body.append(g)
    body = out_body
    if short:     # too short for day labels and white flashes
        for g in body:
            g.chapter = False
            if g.trans[0] in ("fadewhite", "fadeblack"):
                g.trans = ("dissolve", float(st.get("dissolve", 0.35)))
    segs += body

    if short:
        if segs:
            segs[-1].fade_out = ("black", 0.6)
        return segs
    # ---- ending: a recap collage of moments from the whole video, fade to black
    end_len = max(5.0, st["ending_beats"] * beat)
    singles = [g for g in body if g.kind == "body" and g.layout == "single" and g.speed == 1
               and g.clip.duration >= end_len + 0.3]
    if len(singles) >= 4:
        idx = np.linspace(0, len(singles) - 1, 4).round().astype(int)
        cells = []
        for i in idx:
            g = singles[i]
            cells.append((g.clip, min(g.start, max(0.0, g.clip.duration - end_len - 0.15))))
        e = Seg(cells[0][0], cells[0][1], end_len, "ending")
        e.layout = "collage"
        e.cells = cells
        e.step = 0.25
        e.orig_volume = 0.0
        e.fade_out = ("black", 1.4)
        e.trans = ("dissolve", 0.8)
        segs.append(e)
    else:
        last_day_clips = [c for c in clips if c.time.date() == clips[-1].time.date()] or clips
        best = None
        for c in last_day_clips:
            w = _pick_windows(c, end_len, 1, used[c.path], min_score=-5)
            if w and (best is None or w[0][1] > best[0]):
                best = (w[0][1], c, w[0][0])
        if best:
            _, c, s0 = best
            e = Seg(c, s0, end_len, "ending")
            e.orig_volume = 0.25
            e.zoom = -st["push_in"]
            e.fade_out = ("black", 1.2)
            e.trans = ("dissolve", 0.8)
            used[c.path].append((s0, s0 + end_len))
            segs.append(e)

    # ---- bonus ("쿠키") clip: loudest leftover moment (laughs, cheering)
    if st.get("cookie"):
        best = None
        L = 3.0
        for c in clips:
            if not c.has_audio or c.duration < L + 1:
                continue
            starts, sc = analyze.window_scores(c, L)
            loud = np.array([c.metrics["loud"][int(s / analyze.STEP): int((s + L) / analyze.STEP)].mean()
                             for s in starts])
            for (a, b) in used[c.path]:
                loud[(starts + L > a) & (starts < b)] = -99
            loud += 2.0 * np.minimum(sc, 0)
            i = int(np.argmax(loud))
            if best is None or loud[i] > best[0]:
                best = (loud[i], c, float(starts[i]))
        if best and best[0] > -60:
            k = Seg(best[1], best[2], L, "cookie")
            k.orig_volume = 1.0
            k.trans = ("fadeblack", 0.6)
            k.fade_out = ("black", 0.4)
            segs.append(k)
    return segs


# --------------------------------------------------------------------- rendering

def _exposure_filter(clip):
    b = float(np.median(clip.metrics["bright"])) if clip.metrics else 120
    if b >= 100:
        return ""
    g = min(1.4, max(1.0, (112 / max(b, 30)) ** 0.55))
    return f"eq=gamma={g:.3f}:brightness={min(0.05, (100 - b) / 1500):.3f},"


def _look(st, clip):
    look = (_exposure_filter(clip) if clip is not None else "") + st["grade"]
    if st.get("vignette"):
        look += ",vignette=angle=PI/5"
    if st.get("grain"):
        look += f",noise=alls={int(st['grain'])}:allf=t"
    return look


def _cover(W, H, f=0.5):
    """Scale to cover W x H and crop; f = where the crop sits (0 top/left, 0.5 centre, 1 bottom/right)."""
    if abs(f - 0.5) < 1e-3:
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    return (f"scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H}:x='(iw-{W})*{f:.3f}':y='(ih-{H})*{f:.3f}'")


def _fit_source(clip, W, H, speed_f="", pad=1.0):
    """Video chain: one clip -> exactly W x H (blurred fill if orientation differs)."""
    tp = f"tpad=stop_mode=clone:stop_duration={pad:.2f}"
    if (clip.portrait and W > H * 1.2) or ((not clip.portrait) and H > W * 1.2):
        return (f"{speed_f}fps={FPS}:start_time=0,{tp},split=2[a__][b__];"
                f"[a__]{_cover(W, H)},boxblur=40:2,eq=brightness=-0.06:saturation=0.8[bg__];"
                f"[b__]scale={W}:{H}:force_original_aspect_ratio=decrease[fg__];"
                f"[bg__][fg__]overlay=(W-w)/2:(H-h)/2")
    return f"{speed_f}fps={FPS}:start_time=0,{tp},{_cover(W, H)}"


def _render_seg(g, idx, W, H, st, wd, stamp_png):
    out = os.path.join(wd, f"seg_{idx:03d}.mkv")
    shot = g.out_len
    D = shot + g.handle          # rendered length (extra tail is eaten by the next transition)
    inputs, fc = [], []
    audio_src = None             # (input index, volume, start offset)
    if g.layout == "single":
        inputs += ["-ss", f"{g.start:.3f}", "-t", f"{D * g.speed + 0.05:.3f}", "-i", g.clip.path]
        sp = ""
        if g.speed != 1:
            sp = f"setpts={1 / g.speed:.4f}*PTS,"
            if g.blend:
                sp += f"framerate=fps={FPS}:interp_start=32:interp_end=224,"
        chain = _fit_source(g.clip, W, H, sp, g.handle + 0.6).replace("__", "0")
        fc.append(f"[0:v]{orient.vf(g.clip)}{chain},{_look(st, g.clip)}[base]")
        if g.clip.has_audio and g.orig_volume > 0 and g.speed == 1:
            audio_src = [(0, g.orig_volume)]
    elif g.layout == "split":
        inputs += ["-ss", f"{g.start:.3f}", "-t", f"{D + 0.05:.3f}", "-i", g.clip.path,
                   "-ss", f"{g.start2:.3f}", "-t", f"{D + 0.05:.3f}", "-i", g.clip2.path]
        gap = max(8, int(min(W, H) * 0.012))
        if H >= W:   # stacked top / bottom
            pw, ph = W, (H - gap) // 2
            pos2 = f"x=0:y='{ph + gap}+{H}*pow(max(0,1-t/0.4),2)'"
        else:        # side by side
            pw, ph = (W - gap) // 2, H
            pos2 = f"x='{pw + gap}+{W}*pow(max(0,1-t/0.4),2)':y=0"
        pw -= pw % 2
        ph -= ph % 2
        fc.append(f"color=c=0xf6efe6:s={W}x{H}:r={FPS}:d={D:.3f}[bgc]")
        for k, c in ((0, g.clip), (1, g.clip2)):
            fc.append(f"[{k}:v]{orient.vf(c)}fps={FPS}:start_time=0,tpad=stop_mode=clone:stop_duration={g.handle + 0.6:.2f},"
                      f"{_cover(pw, ph, getattr(g, 'crop_f', (0.5, 0.5))[k])},{_exposure_filter(c)}{st['grade']}[p{k}]")
        fc.append(f"[bgc][p0]overlay=0:0[s0];[s0][p1]overlay={pos2}:eval=frame[s1]")
        look = ""
        if st.get("vignette"):
            look += "vignette=angle=PI/5,"
        if st.get("grain"):
            look += f"noise=alls={int(st['grain'])}:allf=t,"
        fc.append(f"[s1]{look}null[base]")
        srcs = []
        if g.clip.has_audio:
            srcs.append((0, g.orig_volume))
        if g.clip2.has_audio:
            srcs.append((1, g.orig_volume * 0.6))
        audio_src = srcs or None
    elif g.layout == "collage":
        n = len(g.cells)
        gap = max(8, int(min(W, H) * 0.012))
        cw, ch = (W - gap * 3) // 2, (H - gap * 3) // 2
        cw -= cw % 2
        ch -= ch % 2
        bgk = len(g.cells)
        if st.get("collage_bg") == "blur":     # the first moment, blurred and dimmed: no empty paper
            c, s0 = g.cells[0]
            fc.append(f"[{bgk}:v]{orient.vf(c)}fps={FPS},trim=duration={D:.3f},setpts=PTS-STARTPTS,"
                      f"tpad=stop_mode=clone:stop_duration={D:.2f},{_cover(W, H)},scale={max(16, W // 4)}:{max(16, H // 4)},"
                      f"boxblur=12:2,scale={W}:{H},{st['grade']},eq=brightness=-0.12:saturation=0.8,format=yuv420p[c_bg]")
        else:
            fc.append(f"color=c=0xf6efe6:s={W}x{H}:r={FPS}:d={D:.3f}[c_bg]")
        last = "c_bg"
        for k, (c, s0) in enumerate(g.cells):
            inputs += ["-ss", f"{s0:.3f}", "-t", f"{D + 0.05:.3f}", "-i", c.path]
            x = gap + (k % 2) * (cw + gap)
            y = gap + (k // 2) * (ch + gap)
            t0 = k * g.step
            fc.append(f"[{k}:v]{orient.vf(c)}fps={FPS}:start_time=0,tpad=stop_mode=clone:stop_duration={D:.2f},{_cover(cw, ch)},"
                      f"{_exposure_filter(c)}{st['grade']},format=yuva420p,"
                      f"fade=t=in:st={t0:.3f}:d=0.18:alpha=1,setpts=PTS-STARTPTS[c{k}]")
            fc.append(f"[{last}][c{k}]overlay={x}:{y}:enable='gte(t,{t0:.3f})'[cc{k}]")
            last = f"cc{k}"
        extra = ",vignette=angle=PI/5" if st.get("vignette") else ""
        fc.append(f"[{last}]format=yuv420p{extra}[base]")
        if st.get("collage_bg") == "blur":
            c, s0 = g.cells[0]
            inputs += ["-ss", f"{s0:.3f}", "-t", f"{D + 0.05:.3f}", "-i", c.path]
        sfx = fx.sfx_track(os.path.join(wd, f"sfx_{idx}.wav"), D,
                           [("pop", k * g.step) for k in range(n)])
        inputs += ["-i", sfx]
        audio_src = [(len(g.cells) + (1 if st.get("collage_bg") == "blur" else 0), 1.0)]
    elif g.layout == "card":
        from . import cards as _cards
        bg, photo = _cards.make(getattr(g, "card_design", "polaroid"), g.clip, g.start + 0.3, W, H, st,
                                g.clip.time.date(), getattr(g, "card_month", False), wd, idx)
        live = getattr(g, "live", None)
        if live:
            blur, dim = live
            inputs += ["-ss", f"{g.start:.3f}", "-t", f"{D + 0.05:.3f}", "-i", g.clip.path]
            chain = _fit_source(g.clip, W, H, "", g.handle + 0.6).replace("__", "0")
            soft = ""
            if blur:
                r = max(2, int(blur * min(W, H) / 1080 / 4))
                soft = f",scale={max(16, W // 4)}:{max(16, H // 4)},boxblur={r}:2,scale={W}:{H}"
            fc.append(f"[0:v]{orient.vf(g.clip)}{chain}{soft},{_look(st, g.clip)},"
                      f"eq=brightness={(dim - 1) * 0.45:.3f}:saturation={0.75 + 0.25 * dim:.3f}[cb]")
        else:
            inputs += ["-threads", "1", "-loop", "1", "-t", f"{D:.3f}", "-i", bg]
            fc.append(f"[0:v]fps={FPS},format=yuv420p,{st['grade']}[cb]")
        inputs += ["-threads", "1", "-loop", "1", "-t", f"{D:.3f}", "-i", photo]
        yexp, snd = _cards.enter(getattr(g, "card_design", "polaroid"), H)
        fc.append(f"[1:v]fps={FPS},format=rgba,fade=t=in:st=0.05:d=0.25:alpha=1[cp]")
        fc.append(f"[cb][cp]overlay=x=0:y='{yexp}':eval=frame[base]")
        sfx = fx.sfx_track(os.path.join(wd, f"sfx_{idx}.wav"), D, [(snd, 0.08)] if snd else [])
        inputs += ["-i", sfx]
        audio_src = [(2, 1.0)]
        if live and g.clip.has_audio and g.orig_volume > 0:
            audio_src = [(0, g.orig_volume), (2, 1.0)]
    if g.sfx:
        k_sfx = _count_inputs(inputs)
        inputs += ["-i", fx.sfx_track(os.path.join(wd, f"fx_{idx}.wav"), D, g.sfx)]
        audio_src = list(audio_src or []) + [(k_sfx, 1.0)]
    n_in = _count_inputs(inputs)

    # ---- common tail: fades, text overlays, zoom
    overlays = list(g.overlays)
    if stamp_png and g.kind in ("body", "cookie"):
        overlays.append((stamp_png, 0.3, max(0.8, min(D - 0.1, 3.8)), True))
    # only the drawn part of each picture goes in (not a full transparent frame), and still
    # pictures are read once: dozens of full-frame overlays used to run ffmpeg out of memory
    placed = []
    for png, t0, t1, fade in overlays:
        if isinstance(fade, str) and fade.startswith("anim"):      # a little looping animation
            pat, ox, oy = _crop_anim(png)
            if pat is None:
                continue
            inputs += ["-threads", "1", "-framerate", fade[4:], "-loop", "1", "-t", f"{max(0.1, t1 - t0):.3f}",
                       "-i", pat]
            placed.append((t0, t1, fade, ox, oy))
            continue
        cp, ox, oy = _crop_png(png)
        if cp is None:
            continue
        if fade:
            inputs += ["-threads", "1", "-loop", "1", "-framerate", str(FPS), "-t", f"{min(D, t1 + 0.1):.3f}", "-i", cp]
        else:
            inputs += ["-threads", "1", "-i", cp]
        placed.append((t0, t1, fade, ox, oy))
    tail = "[base]setsar=1,format=yuv420p"
    if g.fade_in:
        col, d = g.fade_in
        tail += f",fade=t=in:st=0:d={d}:color={col}"
    if g.fade_out:
        col, d = g.fade_out
        tail += f",fade=t=out:st={max(0, D - d):.3f}:d={d}:color={col}"
    fc.append(tail + "[v0]")
    last = "v0"
    for i, (t0, t1, fade, ox, oy) in enumerate(placed):
        k = n_in + i
        chain = f"[{k}:v]format=rgba"
        if isinstance(fade, str) and fade.startswith("anim"):
            chain += f",setpts=PTS-STARTPTS+{t0:.3f}/TB"
        elif fade == "out":
            chain += f",fade=t=out:st={max(t0, t1 - 0.3):.3f}:d=0.3:alpha=1"
        elif fade == "in":
            chain += f",fade=t=in:st={t0:.2f}:d=0.35:alpha=1"
        elif fade == "rise":      # titles: drift up softly into place
            chain += (f",fade=t=in:st={t0:.2f}:d=0.6:alpha=1,"
                      f"fade=t=out:st={max(t0, t1 - 0.4):.2f}:d=0.4:alpha=1")
        elif fade:
            chain += (f",fade=t=in:st={t0:.2f}:d=0.35:alpha=1,"
                      f"fade=t=out:st={max(t0, t1 - 0.35):.2f}:d=0.35:alpha=1")
        fc.append(f"{chain}[o{i}]")
        oyx = (f"'{oy}+{int(min(W, H) * 0.035)}*pow(1-clip((t-{t0:.3f})/0.9,0,1),3)'"
               if fade == "rise" else f"{oy}")
        fc.append(f"[{last}][o{i}]overlay={ox}:{oyx}:eof_action=repeat:enable='gte(t,{t0:.3f})*lt(t,{t1:.3f})'[w{i}]")
        last = f"w{i}"
    # the push-in / punch-in goes last: ffmpeg filters placed after a per-frame
    # resize can crash, so nothing but pixel-format conversion follows it
    z = g.zoom
    if g.punch is not None:
        zexpr = f"(1+0.13*clip((t-{g.punch:.3f})/0.16,0,1))"
    elif z > 0:
        zexpr = f"(1+{z:.4f}*t/{D:.3f})"
    elif z < 0:
        zexpr = f"(1+{-z:.4f}*(1-t/{D:.3f}))"
    else:
        zexpr = None
    # zooming = scale every frame, then lay it centred on a fixed canvas (crop can't follow
    # a changing frame size: it would drift to the top-left corner)
    zx, zy = "(W-w)/2", "(H-h)/2"
    if g.layout == "split" and g.split_exit is not None:
        # zoom into the pane whose video carries on, finishing as the next shot fades in
        gap = max(8, int(min(W, H) * 0.012))
        t1 = max(0.3, D - g.handle)
        t0 = max(0.0, t1 - 0.55)
        sm = f"pow(sin(PI/2*clip((t-{t0:.3f})/{t1 - t0:.3f},0,1)),2)"
        if H >= W:
            ph = (H - gap) // 2
            zmax = H / ph
            cx, cy = W / 2, (ph / 2 if g.split_exit == 0 else ph + gap + ph / 2)
        else:
            pw = (W - gap) // 2
            zmax = W / pw
            cx, cy = (pw / 2 if g.split_exit == 0 else pw + gap + pw / 2), H / 2
        zexpr = f"(1+{zmax - 1:.4f}*{sm})"
        zx = f"clip({W / 2:.1f}-{cx / W:.5f}*w,W-w,0)"
        zy = f"clip({H / 2:.1f}-{cy / H:.5f}*h,H-h,0)"
    if zexpr:
        fc.append(f"color=c=black:s={W}x{H}:r={FPS}:d={D + 0.5:.3f}[zbg]")
        fc.append(f"[{last}]scale=w='trunc({W}*{zexpr}/2)*2':h='trunc({H}*{zexpr}/2)*2':eval=frame[zsc]")
        fc.append(f"[zbg][zsc]overlay=x='{zx}':y='{zy}':eval=frame:shortest=1,setsar=1,format=yuv420p[vz]")
        last = "vz"

    # ---- audio: gentle dips at both ends so sound never jumps
    fin = 0.06 if g.trans[0] == "cut" else min(0.35, shot / 4)
    fout = 0.06 if g.handle <= CUT + 1e-6 else min(0.6, D / 3)
    if audio_src:
        parts = []
        for j, (k, vol) in enumerate(audio_src):
            fc.append(f"[{k}:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,volume={vol:.2f},"
                      f"apad,atrim=0:{D:.3f}[ar{j}]")
            parts.append(f"[ar{j}]")
        mix = (f"{''.join(parts)}amix=inputs={len(parts)}:normalize=0," if len(parts) > 1 else
               f"{parts[0]}anull,")
        if getattr(g, "talk", False):     # a quiet child's answer: lift soft voices, keep peaks
            mix += "dynaudnorm=f=150:g=9:p=0.9:m=5,alimiter=limit=0.7:level=false,"
        fc.append(f"{mix}afade=t=in:d={fin:.2f}:curve=qsin,"
                  f"afade=t=out:st={max(0, D - fout):.3f}:d={fout:.2f}:curve=qsin[aout]")
    else:
        fc.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{D:.3f}[aout]")
    args = inputs + ["-filter_complex", ";".join(fc), "-map", f"[{last}]", "-map", "[aout]",
                     "-t", f"{D:.3f}", "-r", str(FPS),
                     "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-pix_fmt", "yuv420p",
                     "-c:a", "pcm_s16le", out]
    ffm.run(args)
    return out


def _no_freeze(segs):
    """Make sure every shot has real footage for its whole length *including* the transition
    tail, so a cross-fade never runs over a frozen last frame (that reads as stutter)."""
    for i, g in enumerate(segs):
        D = g.out_len + g.handle
        if g.layout == "single" and g.kind != "card":
            need = D * g.speed + 0.12
            room = g.clip.duration - g.start
            if need > room:
                new = max(0.0, g.clip.duration - need)
                if g.punch is not None:
                    g.punch += g.start - new
                g.start = new
                room = g.clip.duration - g.start
                if need > room and i + 1 < len(segs):     # clip simply too short: shorten the blend
                    h = max(CUT, (room - 0.12) / g.speed - g.out_len)
                    g.handle = min(g.handle, h)
                    nxt = segs[i + 1]
                    nxt.trans = (nxt.trans[0], g.handle)
        elif g.layout == "split":
            for attr, c in (("start", g.clip), ("start2", g.clip2)):
                st0 = getattr(g, attr)
                if st0 + D + 0.12 > c.duration:
                    setattr(g, attr, max(0.0, c.duration - D - 0.12))
        elif g.layout == "collage":
            g.cells = [(c, min(s0, max(0.0, c.duration - D - 0.12))) for c, s0 in g.cells]


_crops = {}
ANIM = {}       # first frame path -> all frame paths (see _anim)


def _anim(g, frames, t0, t1, fps=15, sound=None):
    """A looping animation (frames cycle at fps) shown from t0 to t1."""
    if t1 - t0 < 0.2 or not frames:
        return
    ANIM[frames[0]] = list(frames)
    g.overlays.append((frames[0], t0, t1, f"anim{int(fps)}"))
    if sound:
        g.sfx.append((sound, t0))


def _crop_anim(first):
    """Cut all frames of an animation to the same drawn area -> (ffmpeg %d pattern, x, y)."""
    key = ("anim", first)
    if key not in _crops:
        from PIL import Image
        frames = [Image.open(f).convert("RGBA") for f in ANIM.get(first, [first])]
        bb = None
        for im in frames:
            b = im.getchannel("A").getbbox()
            if b:
                bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
        if not bb:
            _crops[key] = (None, 0, 0)
        else:
            W0, H0 = frames[0].size
            x0, y0 = max(0, bb[0] - 2) // 2 * 2, max(0, bb[1] - 2) // 2 * 2
            x1, y1 = min(W0, bb[2] + 2), min(H0, bb[3] + 2)
            base = first[:-4] + "_anim"
            for k, im in enumerate(frames):
                im.crop((x0, y0, x1, y1)).save(f"{base}{k}.png")
            _crops[key] = (base + "%d.png", x0, y0)
    return _crops[key]


def _crop_png(png):
    """(cropped png, x, y): the picture cut down to what is actually drawn on it."""
    if png not in _crops:
        from PIL import Image
        im = Image.open(png)
        im.load()
        bb = im.getchannel("A").getbbox() if im.mode == "RGBA" else (0, 0) + im.size
        if not bb:
            _crops[png] = (None, 0, 0)
        else:
            x0, y0 = max(0, bb[0] - 2) // 2 * 2, max(0, bb[1] - 2) // 2 * 2
            x1, y1 = min(im.width, bb[2] + 2), min(im.height, bb[3] + 2)
            if (x0, y0, x1, y1) == (0, 0, im.width, im.height):
                _crops[png] = (png, 0, 0)
            else:
                out = png[:-4] + "_c.png"
                im.crop((x0, y0, x1, y1)).save(out)
                _crops[png] = (out, x0, y0)
    return _crops[png]


# ------------------------------------------------------------------ expressions (fun styles)
_FOOD = {"meal", "restaurant", "pizza", "chicken", "noodles", "bbq", "sushi", "fruit", "bakery", "breakfast",
         "snack_street", "dessert", "ice_cream", "juice", "cafe", "cooking", "picnic", "cake"}
_ACTIVE = {"sports", "soccer", "basketball", "taekwondo", "trampoline", "bed_jumping", "climbing", "bike",
           "playground", "kids_cafe", "amusement", "sledding", "ski", "dance", "sports_day", "park", "kite",
           "swing", "slide", "outdoor_gym"}
_WATER = {"pool", "beach", "valley", "sprinkler", "bath", "bubbles_play", "swimming_lesson", "brushing"}
_FOCUS = {"drawing", "book", "homework", "letter", "puzzle", "clay", "blocks", "music", "toys", "train_toy",
          "performance"}
_PARTY = {"birthday", "graduation", "hanbok", "wedding", "santa_costume", "halloween", "christmas"}
_WANT = {"toy_store", "store", "shopping"}
_GAME = {"arcade", "fishing", "racing_game"}
_CLAW = {"claw_machine"}
_THINK = {"food": ["(뭐부터 먹지..?)", "(한 입만 더..)", "(맛있다..♥)"],
          "focus": ["(집중 중..)", "(음.. 어렵다)", "(거의 다 했어!)"],
          "want": ["(갖고 싶다..)", "(이거 살래..)"],
          "game": ["(조금만 더..)", "(이번엔 꼭..!)"],
          "claw": ["(제발 뽑혀라..)", "(조금만 더..)", "(이번엔 꼭..!)"],
          "sad": ["(토닥토닥..)", "(속상했구나..)"],
          "any": ["(무슨 생각 할까?)", "(헤헤..)", "(오늘 최고야!)", "(또 하고 싶다..)"]}
_SFX = {"food": ["냠냠", "꿀맛!", "한 입!", "오물오물"], "active": ["슝~", "점프!", "영차!", "씽씽~"],
        "water": ["첨벙!", "보글보글", "촤악~"], "focus": ["열공!", "쓱쓱", "꼼지락"], "want": ["두근두근"], "game": ["가즈아~!", "두근두근"],
        "claw": ["제발~!", "두근두근"],
        "party": ["짠!", "축하해!", "빠밤!"], "any": ["뿅!", "짠!", "헤헷"]}


def _xgroup(sc):
    if sc in ("crying", "hospital"):
        return "sad"
    if sc in ("sleeping", "nap"):
        return "sleep"
    for name, grp in (("food", _FOOD), ("party", _PARTY), ("active", _ACTIVE), ("water", _WATER),
                      ("focus", _FOCUS), ("want", _WANT), ("claw", _CLAW), ("game", _GAME)):
        if sc in grp:
            return name
    if sc in ("hug", "kiss", "baby"):
        return "love"
    if sc == "gifts":
        return "gifts"
    return "any"


def _motion(g):
    m = g.clip.metrics.get("motion") if g.clip.metrics else None
    if m is None or not len(m):
        return 0.0
    i0 = int(g.start / analyze.STEP)
    w = m[i0:max(i0 + 1, int((g.start + g.src_len) / analyze.STEP))]
    return float(np.mean(w)) if len(w) else 0.0


def _motion_hi(clips):
    """A shot moves 'a lot' above the 85th percentile of the motion in all the clips."""
    allm = [c.metrics["motion"] for c in clips if c.metrics and len(c.metrics.get("motion", []))]
    return float(np.percentile(np.concatenate(allm), 85)) if allm else 1e9


_RIDE = {"playground", "swing", "slide", "amusement", "sledding", "ski", "bike"}


def _auto_move(g, fc, big, grp, state):
    """(move, time in the shot) backed by real evidence, or (None, 0): nothing happens here.
    Heard: laughter -> ㅋㅋㅋ, a scream -> 앗!/멈춰!, cheering -> 짝짝짝. Seen: running -> 쌩~,
    sleeping -> zzz, crying (seen and heard) -> tears. (A crown could land on the wrong head: picked only.)"""
    from . import sound
    from .moments import NO_LAUGH
    used = state["used"]
    k = g.punch_kind
    if k == "laugh" and g.scene not in NO_LAUGH:
        return "react:laugh", g.punch
    if k == "scream" and g.scene not in NO_LAUGH:
        return ("react:stop" if grp == "active" else "react:shock"), g.punch
    if k == "cheer":
        return "react:cheer", g.punch
    s, e = g.start, g.start + g.src_len
    # running: the child must really move across the frame (face followed over several
    # frames), so the speed lines and the word can trail behind in the right direction
    from .moments import _ACTIVE_SCENES
    running = sound.heard(g.clip, "run", s, e) or g.scene in _ACTIVE_SCENES   # a moving face alone is not running
    if (running and g.speed == 1 and g.out_len >= 2.5 and used.get("dash", 0) < 2
            and grp in ("active", "any")):
        from . import expr
        W_, H_ = state["size"]
        r = expr.run_direction(g.clip, s + 0.2, min(e, s + 3.2), W_, H_)
        if r:
            state["dash_dir"], state["dash_fc"] = r[1], r[2]
            return "dash", max(0.2, r[0])
    # a ride (swing, slide, sled): the whole picture rushes -> a little 휭~ in a corner
    if g.scene in _RIDE and g.speed == 1 and used.get("wind", 0) < 1 and _motion(g) > state.get("motion_hi", 1e9):
        return "wind", 0.4
    if g.scene in ("sleeping", "nap") and used.get("zzz", 0) < 1:
        return "zzz", 0.6
    if g.scene == "crying" and fc and sound.heard(g.clip, "cry", s, e) and used.get("tears", 0) < 1:
        return "tears", 0.6
    return None, 0.0


def _express(g, i, W, H, st, wd, rng, state):
    """At most ONE expression per shot, and only where something really happens (see
    _auto_move) or where the user picked an effect for this clip. Most shots get nothing:
    an effect only works when it is rare and fits the moment."""
    from . import expr, sound
    L = g.out_len
    preset = getattr(g.clip, "effect", None) or "auto"
    if preset == "auto" and g.ai_effect:     # the AI editor decided (the user's own pick wins)
        preset = g.ai_effect
    if preset == "none" or L < 1.5:
        return
    picked = preset in expr.PRESETS and preset != "auto"
    if not picked and g.punch_kind is None and i - state["last"] < state["gap"]:
        return                  # breathing room between effects (a real laugh / scream may still react)
    fc = expr.face(g.clip, g.start + min(1.0, L * 0.3) * g.speed, W, H)
    big = fc is not None and fc[3] > H * 0.07
    grp = _xgroup(g.scene)
    face_moves = {"crown", "blush", "sweat", "sparkle_eyes", "tears", "react:marks"}
    if picked:
        cand = [m for m in expr.PRESETS[preset][1] if fc or m not in face_moves]
        if not cand:
            return
        mv = cand[int(rng.integers(len(cand)))]
        if mv.startswith("react:"):
            if g.punch is None:
                g.punch = max(0.3, min(L * 0.35, L - 1.0))
            tm = g.punch
        else:
            tm = g.punch if g.punch is not None else 0.45
    else:
        mv, tm = _auto_move(g, fc, big, grp, state)
        if not mv:
            return
    if tm is None or tm + 0.6 > L:
        return
    P = lambda name: os.path.join(wd, f"x{i}_{name}.png")  # noqa: E731
    pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
    head = (fc[0] + fc[2] / 2, fc[1] - fc[3] * 0.9) if fc else None
    end = L - 0.12
    r_end = min(L - 0.05, tm + 1.6)
    name, _, arg = mv.partition(":")
    sfx_words = dict(_SFX, laugh=["꺄르르", "푸하하"], shock=["헉!", "앗!"], silly=["엥?", "뭐지?", "어라?"],
                     shy=["부끄", "히잉", "몰라~"], angry=["흥!", "칫!", "삐짐"], winter=["호호~", "차가워!", "추워~"],
                     dizzy=["어질어질", "빙글빙글"])
    think = dict(_THINK, sleepy=["(졸려..)", "(5분만 더..)"])
    if name == "react":
        tp = tm + 0.04
        if arg == "laugh":
            _pop_in(g, fx.sticker(P("lol"), W, H, st, "lol", rng), tp, r_end, "boing")
        elif arg in ("shock", "stop"):
            word = "멈춰!" if arg == "stop" else pick(["앗!", "헉!"])
            bw = expr.burst(P("burst"), W, H, st, rng, word,
                            (head[0], max(H * 0.15, head[1])) if head else (W * 0.5, H * 0.2))
            _anim(g, expr.shake_frames(bw, 4, int(10 * min(W, H) / 1080)), tp, r_end, 20, "pop")
        elif arg == "cheer":
            clap = sound.heard(g.clip, "clap", g.start + tm - 0.5, g.start + tm + 0.8)
            _pop_in(g, expr.sfx_word(P("cheer"), W, H, st, rng, "짝짝짝!" if clap else "와아-!",
                                     (W * 0.5, H * 0.2), size=0.9), tp, r_end, "pop")
        elif arg == "marks" and fc:
            _pop_in(g, expr.surprise_marks(P("marks"), W, H, fc), tp, r_end, "boing")
    elif name == "dash":
        d = state.pop("dash_dir", None)
        dfc = state.pop("dash_fc", None) or fc
        frames = expr.dash_frames(wd, str(i), W, H, st, rng, pick(["쌩~", "슝~"]), dfc,
                                  left=(d == "left") if d else None)
        _anim(g, frames, tm, min(end, tm + 1.4), 12, "zing")
    elif name == "wind":
        _pop_in(g, expr.wind(P("wind"), W, H, st, rng, pick(["휭~", "씽~", "휘잉~"]), fc), tm,
                min(end, tm + 2.0), "zing")
    elif name == "crown":
        _pop_in(g, expr.crown(P("crown"), W, H, (fc[0], fc[1] - fc[3] * 0.2, fc[2], fc[3])), tm, end, "sparkle")
    elif name == "blush":
        g.overlays.append((expr.blush(P("blush"), W, H, fc), tm, end, "out"))
    elif name == "hearts":
        _anim(g, expr.heart_frames(wd, f"{i}h", W, H, rng, fc), tm, min(end, tm + 3.0), 15, "sparkle")
    elif name == "sweat":
        _pop_in(g, expr.sweat(P("sweat"), W, H, fc), tm, end, "pop")
    elif name == "thought":
        words = think.get(arg or (grp if grp in think else "any"), think["any"])
        _pop_in(g, expr.thought(P("think"), W, H, st, pick(words), fc), tm, end, "pop")
    elif name == "stamp":
        ts = max(tm, L - 1.8)
        lines = pick([("참", "잘했어요"), ("최고",), ("멋져요",), ("BEST",), ("100점",)])
        _pop_in(g, expr.stamp(P("stamp"), W, H, st, rng, lines, (W * 0.74, H * 0.32)), ts, end, "pop")
    elif name == "zzz":
        _pop_in(g, expr.zzz(P("zzz"), W, H, st, fc), tm, end)
    elif name == "gloom":
        g.overlays.append((expr.gloom(P("gloom"), W, H), 0.2, end, True))
    elif name == "tears":
        g.overlays.append((expr.tears(P("tears"), W, H, fc), tm, end, True))
    elif name == "tada":
        _pop_in(g, expr.burst(P("tada"), W, H, st, rng, pick(["짠!", "빠밤!", "우와!"]),
                              head or (W * 0.5, H * 0.22), fill=(255, 255, 255, 255), size=0.8),
                tm, min(end, tm + 1.8), "sparkle")
    elif name == "dudung":
        _anim(g, [expr.focus_lines(P(f"fl{k}"), W, H, np.random.default_rng(k + i), None, 0.42, fc)
                  for k in range(2)], 0.05, 0.75, 12, "dun")
        _pop_in(g, expr.sfx_word(P("dd"), W, H, st, rng, "두둥!", (W * 0.5, H * 0.18)), 0.1, min(end, 1.6))
    elif name == "spotlight":
        g.overlays.append((expr.spotlight(P("spot"), W, H, fc), 0.0, min(end, 2.4), "out"))
    elif name == "question":
        _pop_in(g, expr.question(P("q"), W, H, st, rng, fc), tm, end, "boing")
    elif name == "vein":
        _pop_in(g, expr.vein(P("vein"), W, H, fc), tm, end, "pop")
    elif name == "dizzy":
        _anim(g, expr.dizzy_frames(wd, f"{i}", W, H, fc), tm, end, 15)
    elif name == "sparkle_eyes":
        _pop_in(g, expr.sparkle_eyes(P("eyes"), W, H, fc), tm, min(end, tm + 1.6), "sparkle")
    elif name == "sfx":
        words = sfx_words.get(arg or grp, _SFX["any"])
        near = (head[0] + rng.uniform(-0.2, 0.2) * W, head[1]) if head else None
        _pop_in(g, expr.sfx_word(P("sfx"), W, H, st, rng, pick(words), near), tm, min(end, tm + 2.2), "pop")
    elif name == "sticker":
        if arg:
            kind, word = arg, None
        else:
            kind, word = _sticker_for(g, rng, ["hearts", "sparkles"])
        _pop_in(g, fx.sticker(P("stk"), W, H, st, kind, rng, word=word), tm, end,
                "sparkle" if kind in ("sparkles", "bubble") else None)
    else:
        return
    state["last"] = i
    state["used"][name if name != "react" else mv] = state["used"].get(name if name != "react" else mv, 0) + 1


def _sticker_for(g, rng, default):
    """(sticker kind, speech-bubble word or None) that suits what is happening in the shot."""
    from .moments import SCENE_STICKERS
    kinds, words = SCENE_STICKERS.get(getattr(g, "scene", None), (None, None))
    if not kinds:
        return str(rng.choice(default)), None
    kind = str(rng.choice(kinds))
    return kind, (str(rng.choice(words)) if kind == "bubble" and words else None)


def _pop_in(g, png, t0, t1, sound=None):
    """Overlay that bounces in (a few scaled frames) and fades out, with an optional sound."""
    if t1 - t0 < 0.5:
        return
    frames = fx.pop_frames(png)
    for k, fp in enumerate(frames[:-1]):
        g.overlays.append((fp, t0 + 0.05 * k, t0 + 0.05 * (k + 1), False))
    g.overlays.append((frames[-1], t0 + 0.05 * (len(frames) - 1), t1, "out"))
    if sound:
        g.sfx.append((sound, t0))


def _count_inputs(args):
    return sum(1 for a in args if a == "-i")


XF = {"cut": "fade", "dissolve": "fade", "fadewhite": "fadewhite", "fadeblack": "fadeblack", "flash": "fadewhite",
      "leak": "fade", "whip": "slideleft", "whipr": "slideright", "jcut": "fade"}


def _leak_png(path, W, H, seed=0):
    """A warm film light-leak strip (2W x H, glows on black) that slides across a transition."""
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(seed)
    w, h = max(8, W // 4), max(8, H // 4)
    yy, xx = np.mgrid[0:h, 0:2 * w].astype(np.float32)
    inten = np.zeros((h, 2 * w), np.float32)
    warm = np.zeros((h, 2 * w), np.float32)          # 0 = deep orange, 1 = soft gold
    for k in range(6):
        cx, cy = rng.uniform(0, 2 * w), rng.uniform(-0.1 * h, 1.1 * h)
        r = rng.uniform(0.3, 0.7) * max(w, h)
        g = np.exp(-((xx - cx) ** 2 + ((yy - cy) * 0.55) ** 2) / (2 * r * r))
        inten = np.maximum(inten, g * rng.uniform(0.6, 1.0))
        warm += g * rng.uniform(0, 1)
    warm = np.clip(warm / (warm.max() + 1e-6), 0, 1)
    inten = np.clip(inten, 0, 1) ** 1.3 * 0.5        # never washes the picture out to white
    orange, gold = np.array([255, 105, 40], np.float32), np.array([255, 178, 92], np.float32)
    col = orange * (1 - warm[..., None]) + gold * warm[..., None]
    img = np.clip(col * inten[..., None], 0, 255).astype(np.uint8)
    from PIL import Image as _Im
    _Im.fromarray(img).resize((2 * W, H), _Im.BILINEAR).save(path)
    return path


_PIECE = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-pix_fmt", "yuv420p", "-r", str(FPS),
          "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", "-threads", "2"]


def _vpart(k, a, b):
    """video frames a..b-1 of input k (extra frames cloned at the end so it is never short)."""
    return (f"[{k}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={FPS},tpad=stop_mode=clone:stop=3,"
            f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS")


def _apart(k, a, b):
    return (f"[{k}:a]asetpts=PTS-STARTPTS,aresample=48000,apad,"
            f"atrim=start={a / FPS:.6f}:end={b / FPS:.6f},asetpts=PTS-STARTPTS")


def _join(files, lens, trans, out, workers=2, check=None, size=None):
    """Join rendered pieces with cross-fades, a little at a time so memory stays small:
    every shot's middle is cut out as is, every transition is made from just the two short
    overlapping ends, then all the pieces are glued together without re-encoding.
    (One big xfade chain kept every later shot waiting in memory -> out of memory on PCs.)"""
    F = FPS
    n = len(files)
    nf = [max(2, int(round(L * F))) for L in lens]
    k_in = [0] * n
    for j in range(1, n):
        kind, d = trans[j]
        k = max(1, int(round(d * F)))
        k = min(k, nf[j - 1] // 2, nf[j] // 2)
        k_in[j] = max(1, k)
    k_out = k_in[1:] + [0]
    wd = os.path.dirname(os.path.abspath(out))
    base = os.path.splitext(os.path.basename(out))[0]
    jobs = []      # (order, path, args)
    for i in range(n):
        a, b = k_in[i], nf[i] - k_out[i]
        if b > a:
            p = os.path.join(wd, f"{base}_b{i:04d}.mkv")
            jobs.append((2 * i, p, ["-i", files[i], "-filter_complex",
                                    f"{_vpart(0, a, b)}[v];{_apart(0, a, b)}[a]",
                                    "-map", "[v]", "-map", "[a]", *_PIECE, p]))
        if i + 1 < n:
            k = k_in[i + 1]
            kind = trans[i + 1][0]
            p = os.path.join(wd, f"{base}_t{i:04d}.mkv")
            a0 = nf[i] - k
            fc = (f"{_vpart(0, a0, nf[i])}[va];{_vpart(1, 0, k)}[vb];"
                  f"{_apart(0, a0, nf[i])}[aa];{_apart(1, 0, k)}[ab];")
            extra = []
            if k >= 2 and kind == "leak" and size:
                # dissolve with a warm light leak sweeping across (screen blend)
                Wd, Hd = size
                lp = _leak_png(os.path.join(wd, f"{base}_leak{i % 3}.png"), Wd, Hd, seed=i % 3)
                extra = ["-loop", "1", "-t", f"{k / F + 0.2:.3f}", "-i", lp]
                d_ = k / F
                fc += (f"[va][vb]xfade=transition=fade:duration={d_:.6f}:offset=0,format=gbrp[xv];"
                       f"[2:v]fps={F},crop={Wd}:{Hd}:x='{Wd}*t/{d_:.4f}':y=0,"
                       f"fade=t=in:st=0:d={d_ * 0.45:.4f},fade=t=out:st={d_ * 0.55:.4f}:d={d_ * 0.45:.4f},"
                       f"format=gbrp,trim=end_frame={k},setpts=PTS-STARTPTS[lk];"
                       f"[xv][lk]blend=all_mode=screen:shortest=1,format=yuv420p[v];"
                       f"[aa][ab]acrossfade=d={d_:.6f}:c1=qsin:c2=qsin[a]")
            elif k >= 2 and kind == "jcut":
                # J-cut: the picture cuts cleanly at the end, the next shot's sound fades in under it
                d_ = k / F
                fc += (f"[va]null[v];[vb]nullsink;"
                       f"[aa][ab]acrossfade=d={d_:.6f}:c1=qsin:c2=qsin[a]")
            elif k >= 2 and kind in ("whip", "whipr") and size:
                # quick slide with a horizontal motion blur in the middle (a camera whip)
                d_ = k / F
                bl = max(2, min(1000, int(size[0] * 0.06)))
                fc += (f"[va][vb]xfade=transition={XF[kind]}:duration={d_:.6f}:offset=0,"
                       f"avgblur=sizeX={bl}:sizeY=1:enable='between(t,{d_ * 0.15:.4f},{d_ * 0.85:.4f})'[v];"
                       f"[aa][ab]acrossfade=d={d_:.6f}:c1=qsin:c2=qsin[a]")
            elif k >= 2:
                fc += (f"[va][vb]xfade=transition={XF.get(kind, kind)}:duration={k / F:.6f}:offset=0[v];"
                       f"[aa][ab]acrossfade=d={k / F:.6f}:c1=qsin:c2=qsin[a]")
            else:      # one-frame cut: just the incoming frame, sound from the outgoing shot
                fc += "[vb]null[v];[aa]anull[a];[va]nullsink;[ab]anullsink"
            simple = (f"{_vpart(1, 0, k)}[v];{_apart(0, a0, nf[i])}[a]")
            jobs.append((2 * i + 1, p, (["-i", files[i], "-i", files[i + 1], *extra, "-filter_complex", fc,
                                         "-map", "[v]", "-map", "[a]", *_PIECE, p],
                                        ["-i", files[i], "-i", files[i + 1], "-filter_complex", simple,
                                         "-map", "[v]", "-map", "[a]", *_PIECE, p])))

    def run(job):
        if check:
            check()
        _o, p, args = job
        if isinstance(args, tuple):        # a transition: fall back to a plain cut if it fails
            try:
                ffm.run(args[0])
            except Exception:
                ffm.run(args[1])
        else:
            ffm.run(args)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(run, jobs))
    lst = os.path.join(wd, f"{base}_list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for _o, p, _a in sorted(jobs, key=lambda x: x[0]):
            f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
    ffm.run(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
    for _o, p, _a in jobs:
        try:
            os.remove(p)
        except OSError:
            pass
    return (sum(nf) - sum(k_in)) / F


def _month_texts(d):
    return (f"{d.month}월", f"{['January','February','March','April','May','June','July','August','September','October','November','December'][d.month - 1]} {d.year}")


def _date_texts(d):
    return (f"{d.month}월 {d.day}일 ({WEEK_KO[d.weekday()]})",
            f"{MONTH_EN[d.month - 1]} {d.day}, {WEEK_EN[d.weekday()]}")


LIB_POOLS = {   # which song folders suit which moment, per style taste
    "family": {"christmas": ["christmas"], "summer": ["travel", "acoustic", "upbeat"],
               "night": ["calm", "emotional", "piano", "jazz"], "morning": ["morning", "acoustic", "piano", "calm"],
               "day": ["calm", "acoustic", "emotional", "jazz", "piano", "morning"]},
    "variety": {"christmas": ["christmas", "upbeat", "fun"], "summer": ["upbeat", "fun", "travel"],
                "night": ["fun", "upbeat"], "morning": ["upbeat", "fun"], "day": ["fun", "upbeat", "comedy", "cute"]},
    "son": {"christmas": ["christmas", "cute"], "summer": ["upbeat", "cute", "travel"],
            "night": ["cute", "calm"], "morning": ["cute", "upbeat", "morning"],
            "day": ["cute", "upbeat", "acoustic"]},
}


def _auto_music(clips, st, seed, length=None):
    """Pick music that suits the footage (season, time of day), varied by seed:
    a song from the 음악 folder when one fits, otherwise a generated mood."""
    m = st.get("music", "auto")
    if m != "auto":
        return m
    rng = np.random.default_rng([seed, 31])
    months = [c.time.month for c in clips]
    hours = [c.time.hour for c in clips]
    night = sum(1 for h in hours if h >= 19 or h < 5) > len(hours) / 2
    morning = sum(1 for h in hours if 6 <= h < 11) > len(hours) / 2
    month = max(set(months), key=months.count)
    xmas = month == 12 and rng.random() < 0.6
    key = ("christmas" if xmas else "summer" if month in (6, 7, 8) else
           "night" if night else "morning" if morning else "day")
    lp = st.get("library_pools") or LIB_POOLS.get(st.get("moments_tone", "family"), LIB_POOLS["family"])
    try:
        from . import musiclib
        song = musiclib.pick(np.random.default_rng([seed, 47]), cats=lp.get(key) or lp.get("day"),
                             length=length)
        if song:
            return song
    except Exception:
        pass
    pools = st.get("music_pools", {})
    if xmas:
        return "christmas"
    if month in (6, 7, 8):
        pool = pools.get("summer", ["bossa", "ukulele", "citypop", "bright"])
    elif night:
        pool = pools.get("night", ["cozy", "jazzcafe", "rainy", "dreamy", "piano"])
    elif morning:
        pool = pools.get("morning", ["morning", "bright", "ukulele", "piano"])
    else:
        pool = pools.get("day", ["cozy", "bright", "ukulele", "morning", "citypop", "jazzcafe", "bossa"])
    if month in (12, 1, 2):
        pool = list(pool) + ["musicbox", "cozy"]
    return str(rng.choice(pool))


def make_vlog(inputs, out_path, title=None, subtitle=None, style="엄마취향", music_choice="auto",
              aspect="auto", length=None, seed=None, captions_file=None, auto_subs=False,
              date_stamp=None, time_chips=None, date_cards=None, moments_on=None, slowmo=True, cookie=None, ending_text=None, progress=None,
              keep_work=False, cancel=None, effects=None, ai_editor=False, mosaic=None):
    """Make the vlog. `cancel` is an optional function; return True to stop."""
    t_start = time.time()

    def _chk():
        if cancel and cancel():
            raise Cancelled("멈췄어요.")

    st = styles.load(style)
    if cookie is not None:
        st["cookie"] = cookie
    if date_stamp is None:
        date_stamp = st.get("date_stamp", False)
    if moments_on is None:
        moments_on = st.get("moments", True)
    if time_chips is None:
        time_chips = st.get("time_chips", True)
    if date_cards is None:
        date_cards = st.get("date_cards", True)
    seed = int(seed if seed is not None else random.randint(0, 99999))
    rng = np.random.default_rng(seed)

    files = ffm.collect_inputs(inputs)
    if not files:
        raise ValueError("영상 파일을 찾지 못했어요.")
    if mosaic:      # faces the user did not keep are pixelated in copies of the clips
        from . import faces
        swap = faces.blur_copies(files, mosaic.get("keep"), mosaic.get("drop"), progress, cancel)
        _chk()
        files = [swap.get(f, f) for f in files]
    _log(progress, 0.01, f"영상 {len(files)}개 확인 중")
    clips = []
    unreadable = []
    for i, f in enumerate(files):
        if i % 20 == 0:
            _chk()
            if i:
                _log(progress, 0.01, f"영상 정보 읽는 중 {i}/{len(files)}")
        try:
            clips.append(ffm.probe(f))
        except Exception as e:  # skip unreadable files, keep going
            _log(progress, 0.01, f"건너뜀: {os.path.basename(f)} ({e})")
            unreadable.append((os.path.basename(f), "읽을 수 없는 파일"))
    clips.sort(key=lambda c: (c.time, c.name))
    for c in clips:      # effects the user picked per clip ({file name or path: preset key})
        c.effect = (effects or {}).get(c.path) or (effects or {}).get(c.name)
    if not clips:
        raise ValueError("읽을 수 있는 영상이 없어요.")

    adone = [0]
    total_src = sum(c.duration for c in clips)
    fast = len(clips) > 60 or total_src > 20 * 60   # big batch: quicker key-frame analysis

    def _an(c):
        if cancel and cancel():
            return
        try:
            orient.check(c, fast)  # sideways footage -> upright
        except Exception:
            pass
        analyze.analyze(c, fast=fast)
        try:
            scene.check(c, fast)        # what is happening (birthday, meal, playground...)
        except Exception:
            c.scene = None
        try:
            sound.check(c)              # what can be heard (laughter, screams, cheering, running)
        except Exception:
            c.sound = None
        adone[0] += 1
        _log(progress, 0.02 + 0.25 * adone[0] / len(clips), f"좋은 장면 찾는 중 {adone[0]}/{len(clips)}")

    if not scene.available():
        _log(progress, 0.02, "장면 인식 모델 받는 중 (처음 한 번, 약 90MB)")
        scene.ensure_model(lambda f: _log(progress, 0.02, f"장면 인식 모델 받는 중 {int(f * 100)}%"))
    if not sound.available():
        _log(progress, 0.02, "소리 인식 모델 받는 중 (처음 한 번, 약 16MB)")
        sound.ensure_model()
    _log(progress, 0.02, "좋은 장면 찾는 중")
    with ThreadPoolExecutor(max(1, min(3, (os.cpu_count() or 2) // 2))) as ex:
        list(ex.map(_an, clips))
    _chk()
    analyze.score_all(clips)
    if st.get("group_places", True):
        try:
            _place_order(clips)
        except Exception:
            pass

    if aspect in (None, "auto") and st.get("aspect"):
        aspect = st["aspect"]
    W, H = _choose_canvas(clips, aspect)
    total = sum(c.duration for c in clips)
    everything = str(length).lower() in ("all", "전부")      # '전부': every clip goes in, whatever the count
    if everything:
        length = None
    if length:
        target = float(length)
    else:
        max_len = st["max_length"] if len(clips) <= 40 else st.get("max_length_many", 300)
        target = np.clip(total * st["target_ratio"], st["min_length"], max_len)
    target = float(min(target, total * 0.9 + 12))
    # automatic length with a normal number of clips: make it long enough for every clip
    include_all = everything or (not length and len(clips) <= 40)
    if include_all:
        per = max(float(st.get("min_shot", 4.0)), 4.0) + 0.6
        target = max(target, min(len(clips) * per + (8 if target <= 25 else 14), total * 0.9 + 12))

    mchoice = _auto_music(clips, st, seed, target) if music_choice in (None, "", "auto") else music_choice
    if isinstance(mchoice, str) and mchoice.startswith("lib:"):     # a song folder chosen in the app
        from . import musiclib
        mchoice = musiclib.pick(np.random.default_rng([seed, 47]), folder=mchoice[4:], length=target) \
            or _auto_music(clips, st, seed, target)
    bgm_dir = styles.BGM_DIR
    if mchoice in music.MOODS:
        bpm = music.tempo(mchoice, seed)
    elif mchoice == "none":
        bpm = 90.0
    else:
        p = mchoice if os.path.isabs(mchoice) else os.path.join(bgm_dir, mchoice)
        bpm = music.estimate_bpm(p)
    # keep cuts a comfortable length whatever the tempo
    while 60 / bpm * 4 < 2.0:
        bpm /= 2
    while 60 / bpm * 4 > 4.0:
        bpm *= 2

    captions = read_captions(captions_file)
    if moments_on and st.get("quotes", True) and not auto_subs:
        try:      # hear the clips first, so shots can be built around what was surely said
            from . import subs as _subs0
            _log(progress, 0.12, "말소리 먼저 듣는 중")
            sure = _subs0.sure_lines(clips, progress)
            for c in clips:
                c.sure_lines = sure.get(c.path, [])
        except Exception:
            pass
    segs = plan(clips, st, bpm, target, rng, captions, use_slowmo=slowmo,
                    time_chips=time_chips, date_cards=date_cards, include_all=include_all)
    if st.get("keep_answers", True):
        # a short reel has no room for a long exchange: only a quick reply is kept there
        segs = _keep_answers(segs, max_add=12.0 if include_all else min(10.0, target * 0.12),
                             max_piece=20.0 if include_all else min(20.0, max(7.0, target * 0.2)),
                             min_shot=float(st.get("min_shot", 0) or 0))
    if st.get("talk_trim"):
        segs = _trim_talk(segs, wait=float(st["talk_trim"]), min_total=float(st.get("min_shot", 0) or 0))
    from . import moments as _mom
    for g in segs:
        if g.kind == "body":
            g.scene = _mom.scene_of(g, _mom.holiday(g.clip.time.date()))
    if segs:
        segs[0].trans = ("cut", CUT)
    for a, b in zip(segs, segs[1:]):
        a.handle = b.trans[1]
    _no_freeze(segs)
    total_len = sum(g.out_len for g in segs)
    if st.get("place_labels", True):
        try:      # '강릉' when the place changes (from the phone's saved location, looked up on this PC)
            from . import places
            plabel = places.place_labels(clips)
            last_place = None
            for g in segs:
                if g.kind != "body":
                    continue
                pl = plabel.get(g.clip.path)
                if pl and pl != last_place:
                    g.place = pl
                    g.chip = f"{g.chip}, {pl}" if g.chip else pl
                last_place = pl
        except Exception:
            pass

    wd = tempfile.mkdtemp(prefix="vlog_")
    try:
        subs_note = None
        if auto_subs:
            from . import subs
            _log(progress, 0.3, "말소리를 자막으로 바꾸는 중 (처음엔 모델 다운로드로 오래 걸려요)")
            try:
                n_sub = subs.add_auto_subtitles(segs, wd, W, H, st, progress)
                subs_note = f"자동 자막 {n_sub}줄"
            except Exception as e:  # never lose the whole vlog because of subtitles
                for g in segs:
                    g.overlays = [o for o in g.overlays if not os.path.basename(o[0]).startswith("auto_")]
                subs_note = f"자동 자막 실패: {e}"
                os.makedirs(WORK_DIR, exist_ok=True)
                with open(os.path.join(WORK_DIR, "자동자막_오류.txt"), "w", encoding="utf-8") as f:
                    import traceback
                    f.write(traceback.format_exc())
                _log(progress, 0.3, "자동 자막은 건너뛰고 계속 만들어요")
        if moments_on:
            from . import moments, subs as _subs
            heard = dict(_subs.HEARD) if auto_subs else {}
            try:      # understand what is said even when subtitles are off
                for k, v in _subs.heard_for(segs, progress).items():
                    heard.setdefault(k, v)
            except Exception:
                pass
            if st.get("quotes", True) and not auto_subs:
                try:      # words we are sure were said: heard by two different models
                    _log(progress, 0.32, "확실히 들린 말 골라내는 중")
                    _subs.place_quotes(segs, heard, progress)
                except Exception:
                    pass
            moments.add(segs, rng, analyze.STEP, heard, every=float(st.get("moments_every", 16)),
                        tone=st.get("moments_tone", "family"), birth_year=st.get("child_birth_year"))
        if ai_editor:
            from . import ai_editor as _ai, moments as _m2, subs as _subs2
            try:
                if not moments_on:
                    heard = dict(_subs2.HEARD)
                    try:
                        for k, v in _subs2.heard_for(segs, progress).items():
                            heard.setdefault(k, v)
                    except Exception:
                        pass
                if not _ai.available():
                    raise RuntimeError("AI 키가 없거나 anthropic 패키지가 설치되지 않았어요")
                note = _ai.direct(segs, st, heard, _m2.holiday, progress)
                subs_note = (subs_note + " / " if subs_note else "") + note
            except Exception as e:     # never lose the vlog: the PC rules stay in place
                subs_note = (subs_note + " / " if subs_note else "") + f"AI 편집자 건너뜀: {e}"[:200]
                _log(progress, 0.33, "AI 편집자는 건너뛰고 계속 만들어요")
        # ---- text overlays
        first_day = clips[0].time.date()
        last_day = clips[-1].time.date()
        if not title:
            title = st.get("default_title", "우리의 하루")
        if subtitle is None and st.get("title_date") is False:
            subtitle = ""          # the date cards already say when
        if subtitle is None:
            subtitle = (f"{first_day:%Y. %m. %d}" if first_day == last_day
                        else f"{first_day:%Y. %m. %d} - {last_day:%m. %d}")
        stamp_png = None
        day_stamps = {}
        fun = bool(st.get("fun"))
        fun_rng = np.random.default_rng(seed + 7)
        emph_left = max(1, int(round(total_len / 60 * 2))) if st.get("emphasis") else 0
        emph_used = set()
        xstate = {"last": -9, "gap": int(st.get("expr_gap", 2)), "used": {}, "size": (W, H),
                  "motion_hi": _motion_hi(clips)}
        sit_state = {}
        for i, g in enumerate(segs):
            if g.kind == "title":
                tdz = str(np.random.default_rng(seed + 11).choice(text.title_designs(st)))
                p = text.title_card(os.path.join(wd, "title.png"), W, H, st, title, subtitle, tdz)
                if fun:
                    _pop_in(g, p, 0.3, g.out_len - 0.1, "sparkle")
                else:
                    g.overlays.append((p, 0.5, g.out_len - 0.15, "rise"))
            if g.kind == "body" and g.chapter:
                a, b = (_month_texts if chapter_unit(clips) == "month" else _date_texts)(g.clip.time.date())
                p = text.chapter_label(os.path.join(wd, f"chap_{i}.png"), W, H, st, a, b)
                g.overlays.append((p, 0.3, min(g.out_len, 3.2), True))
            for qi, (q0, q1, qt) in enumerate(g.quotes):
                p = text.caption(os.path.join(wd, f"quote_{i}_{qi}.png"), W, H, st, qt, st.get("quote_color"))
                g.overlays.append((p, q0, q1, True))
            if g.caption:
                p = text.caption(os.path.join(wd, f"cap_{i}.png"), W, H, st, g.caption)
                # a conversation kept whole can run long: the line stays only as long as a normal shot
                cap_end = min(g.out_len - 0.1, 5.5) if getattr(g, "talk", False) else g.out_len - 0.1
                if fun:
                    _pop_in(g, p, 0.2, cap_end, "pop")
                else:
                    nxt = segs[i + 1] if i + 1 < len(segs) else None
                    if (st.get("caption_carry") and nxt is not None and g.out_len < 2.8 and nxt.kind == "body"
                            and nxt.layout == "single" and not nxt.caption and not nxt.chapter
                            and nxt.clip.time.date() == g.clip.time.date() and nxt.trans[0] in ("dissolve", "jcut")):
                        # like the reference vlogs: the caption stays on across the cut
                        g.overlays.append((p, 0.25, g.out_len + g.handle, "in"))
                        nxt.overlays.append((p, 0.0, max(0.6, min(nxt.out_len - 0.2, 3.8 - g.out_len)), "out"))
                    else:
                        g.overlays.append((p, 0.25, cap_end - 0.1, True))
            if g.kind == "body" and g.layout == "single" and (
                    fun or getattr(g.clip, "effect", None) not in (None, "auto", "none")
                    or g.ai_effect not in (None, "none")):
                _express(g, i, W, H, st, wd, fun_rng, xstate)
            if fun and g.kind == "title" and st.get("title_deco"):      # hearts around the title (off: too busy)
                for j, kind in enumerate(("hearts", "sparkles")):
                    near = (W * (0.24 if j == 0 else 0.76), H * (0.3 if j == 0 else 0.68))
                    sp = fx.sticker(os.path.join(wd, f"deco_{i}_{j}.png"), W, H, st, kind, fun_rng, near=near)
                    _pop_in(g, sp, 0.55 + 0.25 * j, g.out_len - 0.15)
            from .moments import NO_LAUGH
            if (not fun and emph_left and g.punch_kind in ("laugh", "cheer") and g.scene not in NO_LAUGH
                    and g.punch + 0.8 < g.out_len
                    and not any(os.path.basename(o[0]).startswith("auto_") for o in g.overlays)):
                # only on a laugh / cheer that is really heard
                from .moments import EMPH, SCENE_EMPH
                tone = st.get("moments_tone", "family")
                if g.punch_kind == "laugh":
                    base_words = EMPH["laugh_" + tone] if "laugh_" + tone in EMPH else EMPH["laugh_family"]
                else:
                    base_words = SCENE_EMPH.get(g.scene) or EMPH["cheer"]
                words = [x for x in base_words if x not in emph_used] or base_words
                wtxt = str(fun_rng.choice(words))
                emph_used.add(wtxt)
                ep = text.emphasis(os.path.join(wd, f"emph_{i}.png"), W, H, st, wtxt, fun_rng)
                _pop_in(g, ep, g.punch + 0.05, min(g.out_len - 0.05, g.punch + 1.35), "pop")
                emph_left -= 1
            if g.kind == "ending":
                long_ = chapter_unit(clips) == "month"
                l1 = ending_text or (st.get("ending_text_long", "함께라서 행복했던 시간들") if long_
                                     else st.get("ending_text", ""))
                p = text.ending_card(os.path.join(wd, "end.png"), W, H, st, l1, st.get("ending_sub", ""))
                g.overlays.append((p, 0.6, g.out_len, True))
            if st.get("situation_tags") and g.kind == "body":
                # 예능 상황 자막: the day (first shot of a day), then what is clearly going on.
                # Never the clock alone ('오후 녹화 시작' read as filler).
                from .moments import holiday as _hol, VAR_SITU
                tm = g.clip.time
                label = None
                if tm.date() != sit_state.get("day"):
                    hl = _hol(tm.date())
                    if not (g.kind == "body" and g.chapter):     # the chapter label already shows the date
                        label = f"{tm.month}월 {tm.day}일" + (f" {hl}" if hl else "")
                    elif hl:
                        label = hl
                    sit_state["day"] = tm.date()
                sk = getattr(g, "scene", None)
                if sk in VAR_SITU and sk != sit_state.get("scene") and not (
                        getattr(g, "late_arrival", False) and any(w in VAR_SITU[sk] for w in ("도착", "출발", "입성", "접수"))):
                    label = (label + ", " if label else "") + VAR_SITU[sk]
                    sit_state["scene"] = sk
                if label and getattr(g, "place", None):
                    label += f", {g.place}"
                if label:
                    p = text.situation(os.path.join(wd, f"chip_{i}.png"), W, H, st, label)
                    g.overlays.append((p, 0.2, min(g.out_len - 0.1, 3.6), True))
            elif g.chip and not st.get("situation_tags"):
                p = fx.time_chip(os.path.join(wd, f"chip_{i}.png"), W, H, st, g.chip)
                g.overlays.append((p, 0.35, min(g.out_len - 0.1, 3.2), True))
            if g.kind == "cookie":
                p = text.corner_label(os.path.join(wd, "cookie.png"), W, H, st, st.get("cookie_label", "쿠키 영상"))
                g.overlays.append((p, 0.2, g.out_len, False))
        stamp_at = set()   # the date shows briefly on the first shot of each day only
        seen_days = set()
        for i, g in enumerate(segs):
            if g.kind in ("body", "cookie") and g.clip.time.date() not in seen_days:
                seen_days.add(g.clip.time.date())
                stamp_at.add(i)
        if date_stamp:
            for g in segs:
                d = g.clip.time.date()
                if d not in day_stamps:
                    day_stamps[d] = text.date_stamp(os.path.join(wd, f"stamp_{d}.png"), W, H, st,
                                                    g.clip.time.strftime(st.get("stamp_format", "%Y. %m. %d")))

        # ---- render pieces
        outs = [None] * len(segs)
        done = [0]

        def job(i):
            if cancel and cancel():
                return
            g = segs[i]
            sp = day_stamps.get(g.clip.time.date()) if (date_stamp and i in stamp_at) else None
            try:
                outs[i] = _render_seg(g, i, W, H, st, wd, sp)
            except Exception as e1:
                # never stop the whole vlog for one scene: retry lighter, then plain
                _log(progress, 0.32 + 0.55 * done[0] / len(segs), f"장면 {i + 1} 다시 만드는 중 (가볍게)")
                full = list(g.overlays)
                g.overlays = [o for o in full if "_pop" not in os.path.basename(o[0])
                              and not os.path.basename(o[0]).startswith(("stk", "deco", "lol", "emph"))]
                try:
                    outs[i] = _render_seg(g, i, W, H, st, wd, None)
                except Exception:
                    g.overlays, g.zoom, g.punch, g.blend = [], 0, None, False
                    try:
                        outs[i] = _render_seg(g, i, W, H, st, wd, None)
                    except Exception:
                        raise e1
            done[0] += 1
            _log(progress, 0.32 + 0.55 * done[0] / len(segs), f"장면 편집 중 {done[0]}/{len(segs)}")

        workers = max(1, min(3, (os.cpu_count() or 2) // 2))
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(job, range(len(segs))))
        _chk()

        _log(progress, 0.88, "장면 사이를 부드럽게 잇는 중")
        lens = [g.out_len + g.handle for g in segs]
        trans = [g.trans for g in segs]
        body = os.path.join(wd, "body.mkv")
        _join(outs, lens, trans, body, workers=2, check=_chk, size=(W, H))

        # ---- music + final mix
        _log(progress, 0.9, "배경음악 만드는 중")
        mplay = mchoice
        if st.get("song_change") and total_len > 100 and isinstance(mchoice, str) and os.path.isabs(mchoice):
            try:      # long video + a song from the 음악 folder: change song every minute or so, at a cut
                from . import musiclib
                folder = next((f for p_, f, _c in musiclib.tracks() if p_ == mchoice), None)
                if folder:
                    items = musiclib.playlist(np.random.default_rng([seed, 53]), mchoice, folder=folder,
                                              length=total_len)
                    cuts = np.cumsum([g.out_len for g in segs])
                    t, snapped = 0.0, []
                    for k, (p_, secs) in enumerate(items):
                        if k < len(items) - 1:
                            end = float(cuts[np.argmin(np.abs(cuts - (t + secs)))])
                            secs = max(20.0, end - t)
                        snapped.append((p_, secs))
                        t += secs
                    mplay = snapped
            except Exception as e:
                _log(progress, 0.9, f"곡 바꾸기 건너뜀 ({e})")
        bgm, bpm2, mlabel = music.prepare(mplay, total_len, wd, seed=seed, bgm_dir=bgm_dir)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        _log(progress, 0.95, "소리 섞고 마무리하는 중")
        mv = st["music_volume"]
        # the music dips under kept conversations (question -> answer), so the answer is heard
        dips, t_ = [], 0.0
        for g in segs:
            if getattr(g, "talk", False):
                dips.append((t_, t_ + g.out_len))
            t_ += g.out_len
        if dips:
            expr = "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in dips[:60])
            mv = f"'{mv}*(1-0.6*min(1,{expr}))':eval=frame"
        lufs = float(st.get("loudness", -14))
        if bgm:
            # how a mixing engineer would do it: phone wind rumble cut, the music ducks only for
            # the voice band (not for bumps or wind), leaves a little room where voices sit, and
            # a gentle glue compressor before loudness normalising
            fc = ("[0:a]aresample=48000,highpass=f=70,asplit=2[orig][sc0];"
                  "[sc0]highpass=f=180,lowpass=f=3800[sc];"
                  f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={mv},"
                  "equalizer=f=2600:t=o:w=1.4:g=-2.5[m];"
                  f"[m][sc]sidechaincompress=threshold={st['duck_threshold']}:ratio=6:attack=60:release=900:knee=4:makeup=1[md];"
                  "[orig][md]amix=inputs=2:normalize=0:duration=first,"
                  "acompressor=threshold=0.18:ratio=2:attack=25:release=300:makeup=1,"
                  f"loudnorm=I={lufs}:TP=-1.5:LRA=11,aresample=192000,alimiter=limit=0.66:level=false:attack=3:release=60,aresample=48000[a]")
            ffm.run(["-i", body, "-i", bgm, "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
                     *FINAL_V, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out_path])
        else:
            ffm.run(["-i", body, "-map", "0:v", "-map", "0:a", "-af", f"highpass=f=70,loudnorm=I={lufs}:TP=-1.5,aresample=192000,alimiter=limit=0.66:level=false,aresample=48000",
                     *FINAL_V, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out_path])

        info = dict(subs_note=subs_note, output=os.path.abspath(out_path), style=st["name"], title=title, subtitle=subtitle,
                    seed=seed, music=mlabel, bpm=round(bpm, 1), size=f"{W}x{H}",
                    length_sec=round(total_len, 1), source_clips=len(clips),
                    length_mode="all" if everything else ("auto" if not length else "fixed"),
                    used_clips=len({g.clip.path for g in segs if g.kind == "body"} |
                                   {g.clip2.path for g in segs if g.kind == "body" and g.clip2}),
                    dropped=unreadable + list(getattr(plan, "dropped", [])),
                    source_sec=round(total, 1), render_sec=round(time.time() - t_start, 1),
                    segments=[g.to_dict() for g in segs])
        try:      # self-check against the reference numbers (instant, from the edit info only)
            from . import qc
            rules = qc.check_plan(info, st)
            info["quality"] = dict(score=qc.score(rules), summary=qc.summary(rules), rules=rules)
        except Exception as e:
            info["quality"] = dict(error=str(e))
        with open(os.path.splitext(out_path)[0] + "_편집정보.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        _log(progress, 1.0, "완성!")
        return info
    finally:
        if keep_work:
            print("작업 폴더:", wd)
        else:
            shutil.rmtree(wd, ignore_errors=True)
