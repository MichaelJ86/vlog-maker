"""Date cards: the little 'new day' moment between days. Several designs so a video doesn't
repeat the same polaroid every time. Each design returns (background png, overlay png) at W x H.

엄마취향 (family) and 아들자랑 (son) have their own designs, never mixed."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import fx, text

WEEK_KO_FULL = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
WEEK_EN_FULL = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_EN_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                 "October", "November", "December"]
MONTH_EN = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

FAMILY = ["polaroid", "film", "note", "bigdate", "calendar", "postcard", "minimal"]
SON = ["camstamp", "glass", "bignum"]
VARIETY = ["tvband", "slate"]
NAMES = {"polaroid": "폴라로이드", "film": "필름", "note": "메모지", "bigdate": "큰 날짜", "calendar": "달력",
         "postcard": "엽서", "minimal": "깔끔한 한 줄", "badge": "동글 배지", "burst": "만화 펑!",
         "calendar_pop": "알록달록 달력", "tvband": "예능 띠", "slate": "슬레이트", "camstamp": "디카 날짜",
         "glass": "유리 패널", "bignum": "큰 숫자"}


def designs(st):
    """Designs this style may use (style key card_designs, else by tone)."""
    own = st.get("card_designs")
    if own:
        return [d for d in own if d in NAMES] or ["polaroid"]
    tone = st.get("moments_tone")
    return list(SON if tone == "son" else VARIETY if tone == "variety" else FAMILY)


def plan(n, st, rng):
    """n chapter cards -> a design each: all designs used before any repeats, never twice in a row."""
    pool = designs(st)
    out = []
    while len(out) < n:
        bag = list(pool)
        rng.shuffle(bag)
        if out and len(bag) > 1 and bag[0] == out[-1]:
            bag[0], bag[-1] = bag[-1], bag[0]
        out += bag
    return out[:n]


# ------------------------------------------------------------------ helpers
def _rgb(hexs, default=(255, 111, 156)):
    try:
        h = hexs.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def _frame(clip, t, W, H, wd, idx, k=0):
    p = fx.still(clip, min(max(0.0, t), max(0.0, clip.duration - 0.1)), W, H,
                 os.path.join(wd, f"card_{idx}_{k}.png"))
    return Image.open(p).convert("RGB")


def _blur_bg(im, s, dim=0.72, radius=28):
    small = im.resize((max(1, im.width // 4), max(1, im.height // 4)), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(max(1, int(radius * s / 4))))
    bg = small.resize(im.size, Image.BILINEAR)
    return Image.eval(bg, lambda v: int(v * dim))


def _shadow(layer, piece, x, y, s, alpha=110, blur=18, off=(10, 16)):
    sh = Image.new("RGBA", piece.size, (0, 0, 0, 0))
    sh.paste((0, 0, 0, alpha), (0, 0), piece.split()[3])
    sh = sh.filter(ImageFilter.GaussianBlur(max(1, int(blur * s))))
    layer.alpha_composite(sh, (int(x + off[0] * s), int(y + off[1] * s)))
    layer.alpha_composite(piece, (int(x), int(y)))


def _crop(im, w, h, cy=0.45):
    """A w x h piece from the middle of the frame (cover)."""
    sc = max(w / im.width, h / im.height)
    r = im.resize((max(w, int(im.width * sc + 0.5)), max(h, int(im.height * sc + 0.5))), Image.BICUBIC)
    x = (r.width - w) // 2
    y = int(min(max(0, r.height * cy - h / 2), r.height - h))
    return r.crop((x, y, x + w, y + h))


def _save(wd, idx, bg, layer):
    b = os.path.join(wd, f"card_bg_{idx}.png")
    o = os.path.join(wd, f"card_ov_{idx}.png")
    bg.save(b)
    layer.save(o)
    return b, o


def _heart(d, cx, cy, r, fill):
    d.ellipse((cx - r, cy - r * 0.9, cx, cy + r * 0.1), fill=fill)
    d.ellipse((cx, cy - r * 0.9, cx + r, cy + r * 0.1), fill=fill)
    d.polygon([(cx - r * 0.97, cy - r * 0.25), (cx + r * 0.97, cy - r * 0.25), (cx, cy + r * 0.95)], fill=fill)


def _star(d, cx, cy, r, fill, points=5, inner=0.45, rot=-90):
    pts = []
    for i in range(points * 2):
        a = math.radians(rot + i * 180 / points)
        rr = r if i % 2 == 0 else r * inner
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def _texts(d, month_mode):
    """(big, small, number, unit) for the card."""
    if month_mode:
        return (f"{d.month}월", f"{MONTH_EN_FULL[d.month - 1]} {d.year}", f"{d.month:02d}", MONTH_EN[d.month - 1])
    return (f"{d.month}월 {d.day}일 ({'월화수목금토일'[d.weekday()]})",
            f"{MONTH_EN_FULL[d.month - 1]} {d.day}, {WEEK_EN_FULL[d.weekday()]}", f"{d.day}", MONTH_EN[d.month - 1])


# ------------------------------------------------------------------ family designs
def _film(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = _blur_bg(im, s, 0.62)
    vertical = H >= W
    n = 3
    if vertical:
        fw = int(W * 0.58)
        fh = int(fw * 0.68)
    else:
        fh = int(H * 0.40)
        fw = int(fh * 1.3)
    gap, edge = int(16 * s), int(46 * s)
    frames = [_crop(_frame(clip, t + k * 0.9, W, H, wd, idx, k), fw, fh) for k in range(n)]
    if vertical:
        sw, sh_ = fw + 2 * edge, n * fh + (n + 1) * gap
    else:
        sw, sh_ = n * fw + (n + 1) * gap, fh + 2 * edge
    strip = Image.new("RGBA", (sw, sh_), (24, 22, 22, 255))
    dr = ImageDraw.Draw(strip)
    hole_w, hole_h = int(22 * s), int(30 * s)
    for k, f in enumerate(frames):
        if vertical:
            strip.paste(f, (edge, gap + k * (fh + gap)))
        else:
            strip.paste(f, (gap + k * (fw + gap), edge))
    step = int(58 * s)
    if vertical:
        for y in range(int(12 * s), sh_ - hole_h, step):
            for x in (int(12 * s), sw - int(12 * s) - hole_w):
                dr.rounded_rectangle((x, y, x + hole_w, y + hole_h), radius=int(4 * s), fill=(236, 230, 220, 255))
    else:
        for x in range(int(12 * s), sw - hole_h, step):
            for y in (int(10 * s), sh_ - int(10 * s) - hole_w):
                dr.rounded_rectangle((x, y, x + hole_h, y + hole_w), radius=int(4 * s), fill=(236, 230, 220, 255))
    strip = strip.rotate(-4 if idx % 2 else 4, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if vertical:
        x, y = (W - strip.width) // 2, int(H * 0.40) - strip.height // 2
    else:
        x, y = (W - strip.width) // 2, int(H * 0.40) - strip.height // 2
    _shadow(layer, strip, x, y, s)
    big, small, _n, _u = _texts(d, month_mode)
    dl = ImageDraw.Draw(layer)
    ty = min(H - int(150 * s), y + strip.height + int(70 * s))
    dl.text((W // 2, ty), big, font=text.font(st["font_hand"], int(76 * s)), fill=(255, 250, 240, 255), anchor="mm")
    dl.text((W // 2, ty + int(62 * s)), small, font=text.font(st["font_body"], int(30 * s)),
            fill=(225, 215, 200, 255), anchor="mm")
    return _save(wd, idx, bg, layer)


def _note(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = _blur_bg(im, s, 0.85, 22)
    nw = int(min(W, H) * 0.78)
    nh = int(nw * 0.62)
    note = Image.new("RGBA", (nw, nh + int(30 * s)), (0, 0, 0, 0))
    dn = ImageDraw.Draw(note)
    rng = np.random.default_rng(idx)
    pts = [(0, 0), (nw, 0), (nw, nh)]
    x = nw
    while x > 0:                                  # torn bottom edge
        x -= int(rng.integers(int(14 * s), int(30 * s)))
        pts.append((max(0, x), nh + int(rng.integers(-int(10 * s), int(14 * s)))))
    pts.append((0, nh))
    dn.polygon(pts, fill=(253, 249, 236, 255))
    line_c = (214, 226, 238, 255)
    for k in range(1, 6):                          # ruled lines
        yy = int(nh * k / 6)
        dn.line((int(24 * s), yy, nw - int(24 * s), yy), fill=line_c, width=max(1, int(2 * s)))
    dn.line((int(70 * s), 0, int(70 * s), nh), fill=(240, 190, 190, 255), width=max(1, int(2 * s)))
    big, small, _n, _u = _texts(d, month_mode)
    brown = (88, 66, 54, 255)
    dn.text((nw // 2 + int(20 * s), int(nh * 0.42)), big, font=text.font(st["font_hand"], int(84 * s)), fill=brown,
            anchor="mm")
    dn.text((nw // 2 + int(20 * s), int(nh * 0.70)), small, font=text.font(st["font_body"], int(30 * s)),
            fill=(150, 128, 112, 255), anchor="mm")
    _heart(dn, nw - int(80 * s), int(nh * 0.70), int(16 * s), (236, 120, 140, 255))
    note = note.rotate(float(rng.choice([-3, -2, 2, 3])), expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    x, y = (W - note.width) // 2, int(H * 0.46) - note.height // 2
    _shadow(layer, note, x, y, s, alpha=80, blur=12, off=(6, 10))
    for tx, ang in ((x + int(note.width * 0.12), -32), (x + int(note.width * 0.70), 28)):   # masking tape
        tape = Image.new("RGBA", (int(170 * s), int(48 * s)), (246, 226, 160, 175))
        tape = tape.rotate(ang, expand=True, resample=Image.BICUBIC)
        layer.alpha_composite(tape, (tx, y - int(14 * s)))
    return _save(wd, idx, bg, layer)


def _bigdate(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.6))
    grad = Image.linear_gradient("L").resize((W, H))            # darker towards the bottom
    bg = Image.composite(Image.eval(bg, lambda v: int(v * 0.6)), bg, grad)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    num = f"{d.month:02d}" if month_mode else f"{d.month:02d}.{d.day:02d}"
    sub = f"{d.year}" if month_mode else WEEK_EN_FULL[d.weekday()]
    ko = f"{d.month}월" if month_mode else f"{d.month}월 {d.day}일 {WEEK_KO_FULL[d.weekday()]}"
    cy = int(H * 0.47)
    dl.text((W // 2, cy), num, font=text.font(st["font_title"], int(190 * s)), fill=(255, 255, 255, 245), anchor="mm")
    lw = int(W * 0.22)
    dl.line((W // 2 - lw, cy + int(130 * s), W // 2 + lw, cy + int(130 * s)), fill=(255, 255, 255, 200),
            width=max(1, int(3 * s)))
    dl.text((W // 2, cy + int(180 * s)), " ".join(sub.upper()), font=text.font(st["font_body"], int(34 * s)),
            fill=(255, 255, 255, 230), anchor="mm")
    dl.text((W // 2, cy - int(150 * s)), ko, font=text.font(st["font_hand"], int(44 * s)),
            fill=(255, 240, 225, 235), anchor="mm")
    return _save(wd, idx, bg, layer)


def _calendar(clip, t, W, H, st, d, month_mode, wd, idx, pop=False):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = _blur_bg(im, s, 0.8 if pop else 0.66)
    cw = int(min(W, H) * (0.62 if pop else 0.58))
    ch = int(cw * 1.1)
    head = int(ch * 0.26)
    page = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    dp = ImageDraw.Draw(page)
    r = int(26 * s)
    top_c = _rgb(st.get("accent", "#ff6f9c")) if pop else (196, 84, 74)
    dp.rounded_rectangle((0, 0, cw, ch), radius=r, fill=(255, 253, 248, 255))
    dp.rounded_rectangle((0, 0, cw, head), radius=r, fill=top_c + (255,))
    dp.rectangle((0, head - r, cw, head), fill=top_c + (255,))
    for hx in (cw * 0.3, cw * 0.7):                                     # rings
        dp.ellipse((hx - 14 * s, -18 * s, hx + 14 * s, 22 * s), fill=(70, 64, 60, 255))
    _n, _u = (f"{d.month}", f"{d.year}") if month_mode else (f"{d.day}", f"{MONTH_EN[d.month - 1]} {d.year}")
    f_big = text.font(st["font_title"] if not pop else st["font_body"], int(ch * 0.42))
    dp.text((cw // 2, head // 2 + int(6 * s)), _u, font=text.font(st["font_body"], int(head * 0.38)),
            fill=(255, 255, 255, 255), anchor="mm")
    dp.text((cw // 2, head + int((ch - head) * 0.44)), _n, font=f_big, fill=(58, 50, 46, 255), anchor="mm")
    wk = f"{d.month}월" if month_mode else WEEK_KO_FULL[d.weekday()]
    wc = (214, 70, 70, 255) if (not month_mode and d.weekday() == 6) else (120, 108, 100, 255)
    dp.text((cw // 2, ch - int(ch * 0.11)), wk, font=text.font(st["font_hand"], int(ch * 0.09)), fill=wc, anchor="mm")
    if pop:
        for (sx, sy, rr, c) in ((0.1, 0.35, 22, (255, 210, 80)), (0.9, 0.8, 18, (120, 200, 255)),
                                (0.88, 0.38, 14, (255, 150, 190))):
            _star(dp, cw * sx, ch * sy, rr * s, c + (255,))
    page = page.rotate(-3 if idx % 2 else 3, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    _shadow(layer, page, (W - page.width) // 2, int(H * 0.46) - page.height // 2, s)
    return _save(wd, idx, bg, layer)


def _postcard(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = _blur_bg(im, s, 0.64)
    cw = int(min(W, H) * 0.9) if H >= W else int(H * 1.05)
    chh = int(cw * 0.64)
    card = Image.new("RGBA", (cw, chh), (250, 245, 232, 255))
    dc = ImageDraw.Draw(card)
    m = int(22 * s)
    pw = int(cw * 0.54)
    card.paste(_crop(im, pw - m, chh - 2 * m), (m, m))
    rx = pw + int(18 * s)
    for k in range(3):                                                   # address lines
        yy = int(chh * (0.62 + k * 0.12))
        dc.line((rx, yy, cw - m, yy), fill=(196, 182, 160, 255), width=max(1, int(2 * s)))
    sx0, sy0 = cw - m - int(96 * s), m + int(4 * s)                      # stamp
    dc.rectangle((sx0, sy0, sx0 + int(90 * s), sy0 + int(110 * s)), fill=(255, 255, 255, 255))
    card.paste(_crop(im, int(74 * s), int(94 * s), 0.3), (sx0 + int(8 * s), sy0 + int(8 * s)))
    pc = (rx + int(95 * s), int(chh * 0.30))                             # postmark
    rr = int(78 * s)
    ink = (120, 86, 150, 210)
    dc.ellipse((pc[0] - rr, pc[1] - rr, pc[0] + rr, pc[1] + rr), outline=ink, width=max(2, int(4 * s)))
    dc.ellipse((pc[0] - rr + 10 * s, pc[1] - rr + 10 * s, pc[0] + rr - 10 * s, pc[1] + rr - 10 * s), outline=ink,
               width=max(1, int(2 * s)))
    top = f"{d.year}" if not month_mode else "MONTH"
    mid = f"{d.month}.{d.day}" if not month_mode else f"{d.month}월"
    dc.text((pc[0], pc[1] - int(32 * s)), top, font=text.font(st["font_body"], int(24 * s)), fill=ink, anchor="mm")
    dc.text((pc[0], pc[1] + int(8 * s)), mid, font=text.font(st["font_title"], int(42 * s)), fill=ink, anchor="mm")
    for k in range(4):                                                    # wavy cancel lines
        yy = pc[1] - int(30 * s) + k * int(20 * s)
        pts = [(pc[0] + rr + int(8 * s) + j * 6 * s, yy + math.sin(j / 2.2) * 5 * s) for j in range(14)]
        dc.line(pts, fill=ink, width=max(1, int(2 * s)))
    big, small, _n, _u = _texts(d, month_mode)
    dc.text((rx + (cw - m - rx) // 2, int(chh * 0.56)), big, font=text.font(st["font_hand"], int(46 * s)),
            fill=(80, 62, 52, 255), anchor="mm")
    card = card.rotate(2 if idx % 2 else -2, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    _shadow(layer, card, (W - card.width) // 2, int(H * 0.46) - card.height // 2, s)
    return _save(wd, idx, bg, layer)


def _minimal(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.82))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    bar = int(H * 0.09) if H > W else int(H * 0.11)                      # cinema bars
    dl.rectangle((0, 0, W, bar), fill=(12, 12, 12, 255))
    dl.rectangle((0, H - bar, W, H), fill=(12, 12, 12, 255))
    big, small, _n, _u = _texts(d, month_mode)
    x = int(W * 0.08)
    y = H - bar - int(150 * s)
    soft = Image.new("RGBA", (W, H), (0, 0, 0, 0))                       # soft shade behind the words
    ImageDraw.Draw(soft).rectangle((0, y - int(70 * s), int(W * 0.8), y + int(110 * s)), fill=(0, 0, 0, 90))
    layer.alpha_composite(soft.filter(ImageFilter.GaussianBlur(int(40 * s))))
    dl = ImageDraw.Draw(layer)
    dl.text((x, y), big, font=text.font(st["font_title"], int(64 * s)), fill=(255, 255, 255, 250), anchor="ls")
    dl.line((x, y + int(22 * s), x + int(70 * s), y + int(22 * s)), fill=(255, 255, 255, 220), width=max(1, int(3 * s)))
    dl.text((x, y + int(70 * s)), small, font=text.font(st["font_body"], int(30 * s)), fill=(235, 235, 235, 235),
            anchor="ls")
    return _save(wd, idx, bg, layer)


# ------------------------------------------------------------------ son designs (bright, bubbly)
def _badge(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    acc = _rgb(st.get("accent", "#ff6f9c"))
    top = np.array([255, 236, 245]) if idx % 2 == 0 else np.array([228, 244, 255])
    bot = np.array(acc) * 0.55 + 255 * 0.45
    yy = np.linspace(0, 1, H)[:, None, None]
    bg = Image.fromarray((top * (1 - yy) + bot * yy).repeat(W, axis=1).astype(np.uint8))
    db = ImageDraw.Draw(bg)
    rng = np.random.default_rng(idx)
    for _ in range(26):                                                  # confetti dots
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(6, 16) * s
        col = tuple(int(v) for v in rng.choice([[255, 200, 80], [120, 200, 255], [255, 150, 190], [160, 230, 160]]))
        db.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    D = int(min(W, H) * 0.62)
    ring = int(22 * s)
    circ = Image.new("RGBA", (D + 2 * ring, D + 2 * ring), (0, 0, 0, 0))
    ImageDraw.Draw(circ).ellipse((0, 0, circ.width - 1, circ.height - 1), fill=(255, 255, 255, 255))
    ph = _crop(im, D, D, 0.4)
    mask = Image.new("L", (D, D), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, D - 1, D - 1), fill=255)
    circ.paste(ph, (ring, ring), mask)
    cx, cy = W // 2, int(H * 0.40)
    _shadow(layer, circ, cx - circ.width // 2, cy - circ.height // 2, s, alpha=70, blur=14, off=(0, 12))
    big, small, _n, _u = _texts(d, month_mode)
    f = text.font(st["font_title"], int(64 * s))
    tw = int(ImageDraw.Draw(layer).textlength(big, font=f)) + int(80 * s)
    pill_h = int(104 * s)
    py = cy + circ.height // 2 + int(40 * s)
    pill = Image.new("RGBA", (tw, pill_h), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle((0, 0, tw - 1, pill_h - 1), radius=pill_h // 2, fill=acc + (255,))
    ImageDraw.Draw(pill).text((tw // 2, pill_h // 2), big, font=f, fill=(255, 255, 255, 255), anchor="mm")
    _shadow(layer, pill, (W - tw) // 2, py, s, alpha=60, blur=8, off=(0, 8))
    dl = ImageDraw.Draw(layer)
    for (ox, oy, rr, c) in ((-0.42, -0.36, 34, (255, 205, 70)), (0.40, -0.30, 26, (255, 140, 180)),
                            (0.44, 0.30, 30, (120, 200, 255))):
        _star(dl, cx + ox * D * 1.05, cy + oy * D * 1.05, rr * s, c + (255,))
    _heart(dl, cx - int(D * 0.46), cy + int(D * 0.30), int(26 * s), (255, 110, 150, 255))
    return _save(wd, idx, bg, layer)


def _burst(clip, t, W, H, st, d, month_mode, wd, idx):
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.78))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    db = ImageDraw.Draw(layer, "RGBA")
    cx, cy = W // 2, int(H * 0.45)
    R = int(math.hypot(W, H))
    for k in range(36):                                                  # comic rays
        if k % 2:
            continue
        a0, a1 = math.radians(k * 10), math.radians(k * 10 + 10)
        db.polygon([(cx, cy), (cx + R * math.cos(a0), cy + R * math.sin(a0)),
                    (cx + R * math.cos(a1), cy + R * math.sin(a1))], fill=(255, 255, 255, 46))
    r = int(min(W, H) * 0.40)
    burst = Image.new("RGBA", (2 * r + 20, 2 * r + 20), (0, 0, 0, 0))
    dbu = ImageDraw.Draw(burst)
    c0 = r + 10
    pts_o, pts_i = [], []
    for i in range(28):
        a = math.radians(i * 360 / 28)
        rr = r if i % 2 == 0 else r * 0.80
        pts_o.append((c0 + (rr + 10) * math.cos(a), c0 + (rr + 10) * math.sin(a)))
        pts_i.append((c0 + rr * math.cos(a), c0 + rr * math.sin(a)))
    dbu.polygon(pts_o, fill=(40, 30, 30, 255))
    dbu.polygon(pts_i, fill=(255, 214, 64, 255))
    big, small, _n, _u = _texts(d, month_mode)
    lines = [f"{d.month}월", ""] if month_mode else [f"{d.month}월 {d.day}일", f"{WEEK_KO_FULL[d.weekday()]}!"]
    f1 = text.font(st["font_title"], int(r * 0.34))
    f2 = text.font(st["font_title"], int(r * 0.20))
    for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4)):
        dbu.text((c0 + dx * s, c0 - r * 0.10 + dy * s), lines[0], font=f1, fill=(255, 255, 255, 255), anchor="mm")
    dbu.text((c0, c0 - r * 0.10), lines[0], font=f1, fill=(230, 60, 90, 255), anchor="mm")
    if lines[1]:
        dbu.text((c0, c0 + r * 0.28), lines[1], font=f2, fill=(60, 40, 40, 255), anchor="mm")
    burst = burst.rotate(-6 if idx % 2 else 6, expand=True, resample=Image.BICUBIC)
    _shadow(layer, burst, cx - burst.width // 2, cy - burst.height // 2, s, alpha=90, blur=10, off=(8, 12))
    return _save(wd, idx, bg, layer)


# ------------------------------------------------------------------ 예능 designs
def _tvband(clip, t, W, H, st, d, month_mode, wd, idx):
    """A slanted yellow band across the playing footage with the date, like a show's corner title."""
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.8))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    big, small, _n, _u = _texts(d, month_mode)
    f = text.font("Pretendard-ExtraBold.otf", int(80 * s))
    bh = int(170 * s)
    band = Image.new("RGBA", (int(math.hypot(W, H)) + 200, bh), (0, 0, 0, 0))
    db = ImageDraw.Draw(band)
    db.rectangle((0, 0, band.width, bh), fill=(22, 24, 48, 238))
    db.rectangle((0, 0, band.width, int(10 * s)), fill=(255, 210, 40, 255))
    db.rectangle((0, bh - int(10 * s), band.width, bh), fill=(255, 210, 40, 255))
    db.text((band.width // 2, bh // 2 - int(14 * s)), big, font=f, fill=(255, 255, 255, 255), anchor="mm")
    db.text((band.width // 2, bh // 2 + int(48 * s)), small, font=text.font("Pretendard-Medium.otf", int(28 * s)),
            fill=(255, 210, 40, 255), anchor="mm")
    band = band.rotate(-5, expand=True, resample=Image.BICUBIC)
    _shadow(layer, band, (W - band.width) // 2, int(H * 0.45) - band.height // 2, s, alpha=90, blur=10, off=(0, 12))
    return _save(wd, idx, bg, layer)


def _slate(clip, t, W, H, st, d, month_mode, wd, idx):
    """A film-set clapperboard with the date chalked on it."""
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = _blur_bg(im, s, 0.6)
    cw = int(min(W, H) * 0.78)
    ch = int(cw * 0.72)
    top = int(ch * 0.2)
    board = Image.new("RGBA", (cw, ch + top), (0, 0, 0, 0))
    dbd = ImageDraw.Draw(board)
    dbd.rounded_rectangle((0, top, cw, ch + top), radius=int(14 * s), fill=(30, 30, 34, 255))
    stripe = Image.new("RGBA", (cw, top), (240, 240, 240, 255))
    ds = ImageDraw.Draw(stripe)
    step = int(cw / 7)
    for k in range(-1, 9):
        ds.polygon([(k * step, 0), (k * step + step // 2, 0), (k * step + step // 2 - top, top), (k * step - top, top)],
                   fill=(30, 30, 34, 255))
    stripe = stripe.rotate(8, expand=True, resample=Image.BICUBIC, center=(0, top))
    board.alpha_composite(stripe.crop((0, 0, cw, top + 10)), (0, -6))
    chalk = (238, 236, 228, 255)
    for k in (1, 2):
        yy = top + int(ch * k / 3)
        dbd.line((int(20 * s), yy, cw - int(20 * s), yy), fill=(110, 110, 118, 255), width=max(1, int(3 * s)))
    big, small, _n, _u = _texts(d, month_mode)
    dbd.text((int(36 * s), top + int(ch / 6)), "SCENE", font=text.font(st["font_body"], int(28 * s)), fill=chalk,
             anchor="lm")
    dbd.text((cw // 2, top + int(ch / 6)), f"{d.month:02d}{'' if month_mode else f'{d.day:02d}'}",
             font=text.font(st["font_title"], int(56 * s)), fill=chalk, anchor="mm")
    dbd.text((cw // 2, top + int(ch / 2)), big, font=text.font(st["font_title"], int(70 * s)), fill=(255, 214, 40, 255),
             anchor="mm")
    dbd.text((cw // 2, top + int(ch * 5 / 6)), small, font=text.font(st["font_body"], int(30 * s)), fill=chalk,
             anchor="mm")
    board = board.rotate(-3, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    _shadow(layer, board, (W - board.width) // 2, int(H * 0.46) - board.height // 2, s)
    return _save(wd, idx, bg, layer)


# ------------------------------------------------------------------ 아들자랑: clean, modern reels look
PF = {"light": "Pretendard-Light.otf", "medium": "Pretendard-Medium.otf", "bold": "Pretendard-Bold.otf",
      "xbold": "Pretendard-ExtraBold.otf"}


def _pf(w, size):
    return text.font(PF[w], size)


def _spaced(dr, xy, txt, f, fill, gap, anchor="mm"):
    """Letter-spaced text (centred on xy)."""
    widths = [dr.textlength(ch, font=f) for ch in txt]
    total = sum(widths) + gap * (len(txt) - 1)
    x = xy[0] - total / 2 if anchor == "mm" else xy[0]
    for ch, cw in zip(txt, widths):
        dr.text((x, xy[1]), ch, font=f, fill=fill, anchor="lm")
        x += cw + gap


def _camstamp(clip, t, W, H, st, d, month_mode, wd, idx):
    """Retro digicam look: viewfinder corners, REC, battery, and the orange date stamp."""
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.92))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    m, L, lw = int(60 * s), int(70 * s), max(2, int(4 * s))
    wht = (255, 255, 255, 230)
    for (x, y, dx, dy) in ((m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)):
        dl.line((x, y, x + dx * L, y), fill=wht, width=lw)
        dl.line((x, y, x, y + dy * L), fill=wht, width=lw)
    r = int(13 * s)
    dl.ellipse((m + int(30 * s) - r, m + int(52 * s) - r, m + int(30 * s) + r, m + int(52 * s) + r), fill=(255, 60, 60, 255))
    dl.text((m + int(56 * s), m + int(52 * s)), "REC", font=_pf("bold", int(34 * s)), fill=wht, anchor="lm")
    bx, by = W - m - int(110 * s), m + int(36 * s)                        # battery
    dl.rounded_rectangle((bx, by, bx + int(70 * s), by + int(32 * s)), radius=int(5 * s), outline=wht, width=lw)
    dl.rectangle((bx + int(70 * s), by + int(10 * s), bx + int(78 * s), by + int(22 * s)), fill=wht)
    for k in range(3):
        dl.rectangle((bx + int((8 + k * 20) * s), by + int(7 * s), bx + int((22 + k * 20) * s), by + int(25 * s)), fill=wht)
    stamp = (f"'{d.year % 100:02d}  {d.month:02d}" if month_mode else f"'{d.year % 100:02d}  {d.month:02d}  {d.day:02d}")
    f = _pf("bold", int(66 * s))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pos = (W - m - int(20 * s), H - m - int(60 * s))
    ImageDraw.Draw(glow).text(pos, stamp, font=f, fill=(255, 120, 30, 200), anchor="rs")
    layer.alpha_composite(glow.filter(ImageFilter.GaussianBlur(int(8 * s))))
    dl = ImageDraw.Draw(layer)
    dl.text(pos, stamp, font=f, fill=(255, 168, 70, 255), anchor="rs")
    sub = f"{d.month}월" if month_mode else f"{d.month}월 {d.day}일 {WEEK_KO_FULL[d.weekday()]}"
    dl.text((m + int(20 * s), H - m - int(60 * s)), sub, font=_pf("medium", int(40 * s)), fill=wht, anchor="ls")
    return _save(wd, idx, bg, layer)


def _glass(clip, t, W, H, st, d, month_mode, wd, idx):
    """A frosted-glass panel over the footage with a clean, bold date."""
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.86))
    pw, ph = int(min(W, H) * 0.66), int(min(W, H) * 0.5)
    x0, y0 = (W - pw) // 2, int(H * 0.45) - ph // 2
    patch = _blur_bg(im, s, 1.0, 40).crop((x0, y0, x0 + pw, y0 + ph)).convert("RGBA")
    patch = Image.alpha_composite(patch, Image.new("RGBA", patch.size, (255, 255, 255, 56)))
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, pw - 1, ph - 1), radius=int(44 * s), fill=255)
    panel = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    panel.paste(patch, (0, 0), mask)
    dp = ImageDraw.Draw(panel)
    dp.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=int(44 * s), outline=(255, 255, 255, 120), width=max(1, int(2 * s)))
    big = f"{d.month:02d}" if month_mode else f"{d.month}.{d.day}"
    dp.text((pw // 2, int(ph * 0.42)), big, font=_pf("xbold", int(ph * 0.42)), fill=(255, 255, 255, 255), anchor="mm")
    sub = MONTH_EN_FULL[d.month - 1].upper() if month_mode else WEEK_EN_FULL[d.weekday()].upper()
    _spaced(dp, (pw // 2, int(ph * 0.78)), sub, _pf("medium", int(ph * 0.085)), (255, 255, 255, 235), int(10 * s))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    _shadow(layer, panel, x0, y0, s, alpha=70, blur=26, off=(0, 18))
    return _save(wd, idx, bg, layer)


def _bignum(clip, t, W, H, st, d, month_mode, wd, idx):
    """A huge outlined day number over the footage, with the month and weekday set small inside it."""
    s = min(W, H) / 1080.0
    im = _frame(clip, t, W, H, wd, idx)
    bg = Image.eval(im, lambda v: int(v * 0.7))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    num = f"{d.month:02d}" if month_mode else f"{d.day:02d}"
    cy = int(H * 0.44)
    dl.text((W // 2, cy), num, font=_pf("xbold", int(min(W, H) * 0.62)), fill=(0, 0, 0, 0), anchor="mm",
            stroke_width=max(2, int(5 * s)), stroke_fill=(255, 255, 255, 240))
    top = f"{d.year}" if month_mode else f"{MONTH_EN[d.month - 1]}  {d.year}"
    _spaced(dl, (W // 2, cy - int(min(W, H) * 0.40)), top, _pf("medium", int(36 * s)), (255, 255, 255, 235), int(8 * s))
    low = f"{d.month}월" if month_mode else f"{d.month}월 {d.day}일 {WEEK_KO_FULL[d.weekday()]}"
    dl.text((W // 2, cy + int(min(W, H) * 0.40)), low, font=_pf("bold", int(44 * s)), fill=(255, 255, 255, 255),
            anchor="mm")
    return _save(wd, idx, bg, layer)


def _polaroid(clip, t, W, H, st, d, month_mode, wd, idx):
    big, small, _n, _u = _texts(d, month_mode)
    return fx.polaroid(clip, t, W, H, st, big, small, wd, idx)


_DRAW = {"polaroid": _polaroid, "film": _film, "note": _note, "bigdate": _bigdate, "calendar": _calendar,
         "postcard": _postcard, "minimal": _minimal, "badge": _badge, "burst": _burst,
         "calendar_pop": lambda *a: _calendar(*a, pop=True), "tvband": _tvband, "slate": _slate,
         "camstamp": _camstamp, "glass": _glass, "bignum": _bignum}


# how each card comes in: (overlay y expression of t, H; sound)
_ENTER = {
    "polaroid": ("{H}*0.10*pow(1-clip((t-0.10)/0.55,0,1),3)", "shutter"),
    "film": ("{H}*0.22*pow(1-clip((t-0.05)/0.7,0,1),3)", "whoosh"),
    "note": ("-{H}*0.16*pow(1-clip((t-0.05)/0.5,0,1),3)", "pop"),
    "bigdate": ("{H}*0.025*pow(1-clip((t-0.05)/1.2,0,1),2)", "whoosh"),
    "calendar": ("-{H}*0.5*pow(1-clip((t-0.05)/0.45,0,1),2)", "pop"),
    "postcard": ("{H}*0.14*pow(1-clip((t-0.05)/0.6,0,1),3)", "shutter"),
    "minimal": ("0", None),
    "badge": ("-{H}*0.30*exp(-6*t)*cos(13*t)", "boing"),
    "burst": ("-{H}*0.22*exp(-7*t)*cos(15*t)", "boing"),
    "calendar_pop": ("-{H}*0.45*exp(-6*t)*cos(12*t)", "boing"),
    "camstamp": ("0", "shutter"),
    "glass": ("{H}*0.06*pow(1-clip((t-0.05)/0.7,0,1),3)", "whoosh"),
    "bignum": ("{H}*0.03*pow(1-clip((t-0.05)/1.0,0,1),2)", "whoosh"),
    "tvband": ("{H}*0.6*pow(1-clip((t-0.02)/0.28,0,1),2)", "dun"),
    "slate": ("-{H}*0.5*pow(1-clip((t-0.02)/0.35,0,1),2)", "shutter"),
}


# designs whose background is the clip itself, playing (blur radius at 1080p, brightness 0..1).
# The footage keeps moving under the card and simply carries on into the shot after it.
LIVE = {"polaroid": (26, 0.72), "film": (26, 0.62), "note": (22, 0.85), "calendar": (26, 0.66),
        "calendar_pop": (22, 0.8), "postcard": (26, 0.64), "bigdate": (0, 0.6), "minimal": (0, 0.82),
        "burst": (0, 0.8), "tvband": (0, 0.8), "slate": (24, 0.6), "camstamp": (0, 0.92), "glass": (0, 0.86),
        "bignum": (0, 0.7)}


def enter(design, H):
    y, snd = _ENTER.get(design, _ENTER["polaroid"])
    return y.replace("{H}", str(H)), snd


def make(design, clip, t, W, H, st, d, month_mode, wd, idx):
    """(background png, overlay png) for one date card; falls back to the polaroid on any trouble."""
    try:
        return _DRAW.get(design, _polaroid)(clip, t, W, H, st, d, month_mode, wd, idx)
    except Exception:
        return _polaroid(clip, t, W, H, st, d, month_mode, wd, idx)
