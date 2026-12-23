"""Place names from the location phones save in videos, looked up on this PC only.

- Coordinates never leave the PC: the names come from a small map of Korea's 시·군·구
  (assets/places/sigungu.json, KOSTAT 2013 boundaries, free to share).
- Home is never shown: every clip's spot is remembered (작업/장소기록.json, rounded to ~1 km),
  the spot seen on the most different days is taken as home, and nothing within HOME_KM of it
  gets a label. Until a spot has been seen on 3+ days, the spot with the most days in this batch
  stands in for home, so a batch filmed in one place shows no place at all (empty > wrong).
- 작업/집위치.json (kept on the PC only, never in the repository; updates never touch 작업):
  {"places": [{"lat": .., "lon": .., "km": 0.3}, ...]} - no label within km of any of these
  (edit the number to widen or narrow); add "hide_area": true to hide the whole 시·군·구 too.
- Abroad / at sea / no location saved: no label.
"""
import json
import math
import os

from .paths import WORK_DIR

HOME_KM = 15.0
_AREAS = None
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_METRO = {"서울", "부산", "대구", "인천", "광주", "대전", "울산"}


def _areas():
    global _AREAS
    if _AREAS is None:
        try:
            with open(os.path.join(_HERE, "assets", "places", "sigungu.json"), encoding="utf-8") as f:
                _AREAS = json.load(f)["areas"]
        except Exception:
            _AREAS = []
        for a in _AREAS:
            xs = [p[0] for r in a["r"] for p in r]
            ys = [p[1] for r in a["r"] for p in r]
            a["bb"] = (min(xs), min(ys), max(xs), max(ys))
    return _AREAS


def _inside(x, y, ring):
    hit = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            hit = not hit
        j = i
    return hit


def area_of(lat, lon):
    for a in _areas():
        x0, y0, x1, y1 = a["bb"]
        if x0 <= lon <= x1 and y0 <= lat <= y1 and any(_inside(lon, lat, r) for r in a["r"]):
            return a
    return None


def label(a):
    """'부산 해운대', '제주 서귀포', '강릉', '가평' - how people say it."""
    n = a["n"]
    short = n[:-1] if len(n) >= 3 and n[-1] in "시군구" else n
    if a["p"] in _METRO or a["p"] in ("제주", "세종"):
        if a["p"] == "세종":
            return "세종"
        return f"{a['p']} {short}"
    if n.endswith("구"):                 # a 구 inside a big city (e.g. 수원시장안구): use the city
        for city in ("시",):
            k = n.find(city)
            if 0 < k < len(n) - 1:
                return n[:k]
    return short


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def _hist_file():
    return os.path.join(WORK_DIR, "장소기록.json")


def _cell(geo):
    return f"{round(geo[0], 2):.2f},{round(geo[1], 2):.2f}"


def home(clips):
    """The spot seen on the most different days (saved history + this batch)."""
    try:
        with open(_hist_file(), encoding="utf-8") as f:
            hist = json.load(f)
    except Exception:
        hist = {}
    for c in clips:
        if getattr(c, "geo", None):
            days = set(hist.get(_cell(c.geo), []))
            days.add(c.time.date().isoformat())
            hist[_cell(c.geo)] = sorted(days)
    try:
        os.makedirs(WORK_DIR, exist_ok=True)
        with open(_hist_file(), "w", encoding="utf-8") as f:
            json.dump(hist, f)
    except Exception:
        pass
    if not hist:
        return None
    # group cells within HOME_KM so a home spread over a few cells counts together
    cells = [(tuple(map(float, k.split(","))), set(v)) for k, v in hist.items()]
    scored = []
    for g, _d in cells:
        days = set()
        for g2, d2 in cells:
            if km(g, g2) <= 3:
                days |= d2
        scored.append((len(days), g))
    scored.sort(key=lambda x: -x[0])
    best_days, best = scored[0]
    rivals = [g for n, g in scored[1:] if n == best_days and km(g, best) > HOME_KM]
    if best_days < 3 and rivals:
        return "unknown"          # can't tell home yet: show no places at all
    return best


def private_spots():
    """[(lat, lon, km)] the family never wants named (from 작업/집위치.json on this PC)."""
    try:
        with open(os.path.join(WORK_DIR, "집위치.json"), encoding="utf-8") as f:
            d = json.load(f)
        return [(float(p["lat"]), float(p["lon"]), float(p.get("km", HOME_KM)), bool(p.get("hide_area")))
                for p in d.get("places", [])]
    except Exception:
        return []


def place_labels(clips):
    """{clip path: '강릉'} for clips filmed away from home in Korea."""
    geo = [c for c in clips if getattr(c, "geo", None)]
    if not geo:
        return {}
    spots = private_spots()
    hidden = {a["c"] for a in (area_of(la, lo) for la, lo, _r, ha in spots if ha) if a}   # whole 구/시 if asked
    h = home(clips)
    if spots:
        h = None          # the family said exactly what to hide: only that, nothing guessed
    if h == "unknown":
        return {}
    out = {}
    for c in geo:
        if any(km(c.geo, (la, lo)) <= r for la, lo, r, _h in spots):
            continue
        if h not in (None, "unknown") and km(c.geo, h) <= HOME_KM:
            continue
        a = area_of(*c.geo)
        if a and a["c"] not in hidden:
            out[c.path] = label(a)
    return out
