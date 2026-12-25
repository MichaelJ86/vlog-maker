"""Quality check of a finished video, against numbers measured on popular Korean family vlogs.

Two levels:
  check_plan(info)         - instant, from the edit info only (runs after every render in the app)
  check_video(path, info)  - also decodes the result: frozen picture, black gaps, loudness, peaks,
                             sound/picture length (used by tools/quality_gate.py before a release)

Each rule gives a score 0..1 and a short Korean note when it fails. The total is out of 100.
Reference numbers (12 reference vlogs, measured on the user's PC, 2026-12-23):
  ~97% hard cuts, median shot 2.5 s (our floor is 4 s by the user's rule), captions on screen
  most of the time, almost no full-screen title cards, about -19..-14 LUFS.
"""
import json
import os
import re
import subprocess

from . import ffm

BODY = ("body",)


def _body(info):
    return [s for s in info.get("segments", []) if s.get("kind") in BODY]


def _band(x, lo, hi, soft):
    """1 inside [lo, hi], falling to 0 at `soft` beyond either edge."""
    if lo <= x <= hi:
        return 1.0
    d = lo - x if x < lo else x - hi
    return max(0.0, 1 - d / soft)


def check_plan(info, st=None):
    st = st or {}
    segs = info.get("segments", [])
    body = _body(info)
    total = max(1e-6, float(info.get("length_sec") or sum(s["length"] for s in segs)))
    out = []

    def rule(key, score, note, value):
        out.append(dict(key=key, score=round(float(score), 3), value=value, note=None if score >= 0.999 else note))

    if body:
        soft_kinds = ("dissolve", "fadewhite", "fadeblack")
        # joins between two body shots only (into a card / after a card a soft blend is right)
        inside = [b for a, b in zip(segs, segs[1:]) if a.get("kind") in BODY and b.get("kind") in BODY
                  and not b.get("chapter") and not b.get("soft_ok")]
        diss = sum(1 for s in inside if s["trans"] and s["trans"][0] in soft_kinds and s["layout"] == "single")
        share = diss / max(1, len(inside))
        rule("cuts", _band(share, 0, 0.25, 0.5), f"겹쳐 흐려지는 전환이 많아요 ({share:.0%}, 기준 25% 이하)",
             round(share, 3))
        # jump cuts inside one talking scene (pauses cut out) are one scene, not several shots
        scenes = []
        for x in body:
            if x.get("piece") and scenes:
                scenes[-1] = dict(scenes[-1], length=scenes[-1]["length"] + x["length"])
            else:
                scenes.append(dict(x))
        lens = sorted(x["length"] for x in scenes if not x.get("talk")) or sorted(x["length"] for x in scenes)
        med = lens[len(lens) // 2]
        rule("shot_len", _band(med, 3.5, 6.5, 3), f"장면 길이 중간값 {med:.1f}초 (기준 3.5~6.5초)", med)
        # a conversation kept whole (question -> answer) may run longer on purpose
        long_ = sum(1 for x in scenes if x["length"] > 9 and not x.get("talk")) / len(lens)
        rule("long_shots", _band(long_, 0, 0.12, 0.3), f"9초 넘게 늘어지는 장면이 {long_:.0%}", round(long_, 3))
        cap = sum(s["length"] if s.get("caption") else sum(q[1] - q[0] for q in s.get("quotes") or [])
                  for s in body) / max(1e-6, sum(s["length"] for s in body))
        # restraint rule: never invent captions, so only a soft floor
        rule("captions", _band(cap, 0.12, 1, 0.12), f"자막이 거의 없어요 (본편의 {cap:.0%})", round(cap, 3))
        # captions must come from evidence: never from the clock alone, never a weak scene guess
        try:
            from . import moments as _m
            clock = set()
            for bank in (_m.TIME, _m.SON_TIME, _m.VAR_TIME, getattr(_m, "SEASON", {})):
                for v in bank.values():
                    clock |= set(v)
            clock |= set(_m.WEEKEND) | {x for v in _m.WEEKDAY.values() for x in v}
        except Exception:
            clock = set()
        bad = [s["caption"] for s in body if s.get("caption") in clock]
        weak = [s["caption"] for s in body if s.get("caption_src") == "scene" and (s.get("caption_p") or 0) < 0.4]
        nbad = len(bad) + len(weak)
        rule("caption_evidence", 1.0 if not nbad else 0.0,
             f"근거 없는 자막 {nbad}개: " + ", ".join((bad + weak)[:3]), nbad)
        n_split = sum(1 for s in body if s["layout"] == "split")
        splits = n_split / (total / 60)
        rule("splits", 1.0 if n_split <= 1 else _band(splits, 0, 1.0, 1.5), f"분할 화면이 많아요 (분당 {splits:.1f}번)", round(splits, 2))
    cards = sum(s["length"] for s in segs if s.get("kind") == "card") / total
    rule("cards", _band(cards, 0, 0.06, 0.08), f"전체 화면 날짜 카드가 길어요 (전체의 {cards:.0%}, 기준 6% 이하)",
         round(cards, 3))
    opening = 0.0
    for s in segs:
        if s.get("kind") in ("body", "teaser") or s.get("hook"):
            break
        opening += s["length"]
    rule("opening", _band(opening, 0, 4.0, 5), f"본 영상이 시작되기까지 {opening:.1f}초 (기준 4초 이하)",
         round(opening, 1))
    used, src = info.get("used_clips"), info.get("source_clips")
    if used is not None and src and info.get("length_mode", "auto") in ("auto", "all"):
        rule("coverage", used / src,
             f"올린 영상 {src}개 중 {used}개만 쓰였어요", f"{used}/{src}")
    return out


def _probe_durations(path):
    exe = ffm.ffmpeg_bin()
    probe = os.path.join(os.path.dirname(exe), os.path.basename(exe).replace("ffmpeg", "ffprobe"))
    if not os.path.exists(probe):
        import shutil
        probe = shutil.which("ffprobe")
    if not probe:
        return {}
    r = subprocess.run([probe, "-v", "error",
                        "-show_entries", "stream=codec_type,duration", "-of", "json", path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(ffm, "_NOWINDOW", 0))
    try:
        st = json.loads(r.stdout.decode("utf-8", "replace"))["streams"]
        return {s["codec_type"]: float(s.get("duration", 0)) for s in st}
    except Exception:
        return {}


def _filter_log(path, vf=None, af=None, small=True):
    args = [ffm.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", path]
    if vf:
        args += ["-vf", ("scale=320:-2," if small else "") + vf, "-an"]
    if af:
        args += ["-af", af, "-vn"]
    args += ["-f", "null", "-"]
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=getattr(ffm, "_NOWINDOW", 0))
    return r.stderr.decode("utf-8", "replace")


def check_video(path, info, st=None):
    out = check_plan(info, st)

    def rule(key, score, note, value):
        out.append(dict(key=key, score=round(float(score), 3), value=value, note=None if score >= 0.999 else note))

    total = float(info.get("length_sec") or 0)
    # frozen picture outside cards / ending (static footage of a still room can also trip this, so 1.5 s)
    log = _filter_log(path, vf="freezedetect=n=0.002:d=1.5")
    frozen = sum(float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", log))
    rule("frozen", _band(frozen, 0, 2.0, 6), f"화면이 멈춘 구간이 {frozen:.1f}초", round(frozen, 2))
    log = _filter_log(path, vf="blackdetect=d=0.4:pix_th=0.06")
    blacks = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log)]
    inner = sum(b - a for a, b in blacks if a > 0.3 and b < total - 1.5)
    rule("black", _band(inner, 0, 0.6, 2), f"중간에 검은 화면이 {inner:.1f}초", round(inner, 2))
    log = _filter_log(path, af="ebur128=peak=true")
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    pk = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", log)
    if m:
        lufs = float(m[-1])
        rule("loudness", _band(lufs, -18, -13, 4), f"소리 크기 {lufs:.1f} LUFS (기준 -18~-13)", lufs)
    if pk:
        peak = float(pk[-1])
        rule("peak", _band(peak, -60, -0.8, 1.5), f"소리가 찢어질 만큼 커요 (최고 {peak:.1f} dB)", peak)
    d = _probe_durations(path)
    if "video" in d and "audio" in d:
        gap = abs(d["video"] - d["audio"])
        rule("av_len", _band(gap, 0, 0.12, 0.5), f"소리와 화면 길이가 {gap:.2f}초 달라요", round(gap, 3))
    return out


def score(rules):
    if not rules:
        return 0
    w = {"caption_evidence": 3, "frozen": 3, "av_len": 3, "black": 2, "cuts": 2, "peak": 2, "cards": 1.5, "opening": 1.5}
    tot = sum(w.get(r["key"], 1) for r in rules)
    return round(100 * sum(r["score"] * w.get(r["key"], 1) for r in rules) / tot, 1)


def summary(rules):
    bad = [r["note"] for r in rules if r["note"]]
    return f"품질 점수 {score(rules)}점" + (" · 아쉬운 점: " + " / ".join(bad) if bad else " · 기준 모두 통과")
