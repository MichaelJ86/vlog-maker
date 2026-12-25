"""Render titles, chapter labels, captions and stamps as transparent PNGs.

Drawing text with Pillow (instead of ffmpeg drawtext) means it works with
any ffmpeg build and lets us use nicer typography (soft shadows, mixed
colours, emphasis).
"""
import os
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .paths import FONT_DIR

_cache = {}


def font(name, size):
    key = (name, size)
    if key not in _cache:
        path = name if os.path.isabs(name) else os.path.join(FONT_DIR, name)
        try:
            _cache[key] = ImageFont.truetype(path, size)
        except OSError:
            # fall back to a Korean system font on Windows / macOS
            for alt in ("C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
                if os.path.exists(alt):
                    _cache[key] = ImageFont.truetype(alt, size)
                    break
            else:
                _cache[key] = ImageFont.load_default()
    return _cache[key]


def _rgba(c, a=255):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.blur = None       # shadow softness in px (None = default)

    def text(self, xy, s, fnt, fill, anchor="mm", shadow=0.55, stroke=0, stroke_fill="#000000",
             spacing=0):
        d = ImageDraw.Draw(self.img)
        ds = ImageDraw.Draw(self.shadow)
        if shadow:
            ds.text((xy[0], xy[1] + max(2, fnt.size // 22)), s, font=fnt,
                    fill=(0, 0, 0, int(255 * shadow)), anchor=anchor,
                    stroke_width=max(2, fnt.size // 14), stroke_fill=(0, 0, 0, int(255 * shadow)))
        d.text(xy, s, font=fnt, fill=_rgba(fill), anchor=anchor,
               stroke_width=stroke, stroke_fill=_rgba(stroke_fill))

    def line(self, xy, fill, width=2):
        ImageDraw.Draw(self.img).line(xy, fill=_rgba(fill), width=width)

    def save(self, path):
        sh = self.shadow.filter(ImageFilter.GaussianBlur(self.blur or max(3, self.w // 240)))
        out = Image.alpha_composite(sh, self.img)
        out.save(path)
        return path


def _scale(w, h):
    return min(w, h) / 1080.0


TITLE_FAMILY = ["classic", "letter", "magazine", "emblem"]
TITLE_SON = ["clean", "rec", "editorial"]
TITLE_VARIETY = ["slab", "broadcast"]


def title_designs(st):
    own = st.get("title_designs")
    if own:
        return list(own)
    tone = st.get("moments_tone")
    return list(TITLE_SON if tone == "son" else TITLE_VARIETY if tone == "variety" else TITLE_FAMILY)


def title_card(path, w, h, st, title, subtitle, design="classic"):
    fn = {"letter": _t_letter, "magazine": _t_magazine, "emblem": _t_emblem, "sticker": _t_sticker,
          "rainbow": _t_rainbow, "variety": _t_variety, "slab": _t_slab, "clean": _t_clean, "rec": _t_rec,
          "editorial": _t_editorial, "broadcast": _t_broadcast}.get(design)
    if fn:
        try:
            return fn(path, w, h, st, title or "", subtitle or "")
        except Exception:
            pass
    return _t_classic(path, w, h, st, title, subtitle)


def _lines(title):
    return [x for x in (title or "").split("\\n") if x] or [""]


def _t_letter(path, w, h, st, title, subtitle):
    """Hand-written title low on the left, like a diary page laid over the film."""
    s = _scale(w, h)
    c = Canvas(w, h)
    x = int(w * 0.08)
    lines = _lines(title)
    tf = font(st["font_hand"], int(st.get("title_size", 92) * s * 1.05))
    y = int(h * 0.74) - (len(lines) - 1) * int(tf.size * 1.1)
    c.text((x, y - int(tf.size * 0.95)), (st.get("title_kicker") or "our day").lower(),
           font(st["font_title"], int(34 * s)), st["title_color"], anchor="ls", shadow=0.45)
    for i, ln in enumerate(lines):
        c.text((x, y + i * int(tf.size * 1.1)), ln, tf, st["title_color"], anchor="ls", shadow=0.5)
    yb = y + (len(lines) - 1) * int(tf.size * 1.1) + int(30 * s)
    c.line([(x, yb), (x + int(90 * s), yb)], st["title_color"], max(2, int(3 * s)))
    if subtitle:
        c.text((x, yb + int(50 * s)), subtitle, font(st["font_body"], int(34 * s)), st["title_color"], anchor="ls",
               shadow=0.5)
    return c.save(path)


def _t_magazine(path, w, h, st, title, subtitle):
    """Magazine cover: a big thin date number, a hairline, then the serif title and spaced date."""
    s = _scale(w, h)
    c = Canvas(w, h)
    m = re.findall(r"\d+", subtitle or "")
    # one day -> "12.25"; a range of days -> the year
    big = ".".join(m[1:3]) if len(m) == 3 else (m[0] if m else "")
    cy = int(h * 0.40)
    if big:
        c.text((w // 2, cy - int(60 * s)), big, font(st["font_title"], int(230 * s)), st["title_color"], shadow=0.35)
    y = cy + int(90 * s)
    c.line([(w // 2 - int(150 * s), y), (w // 2 + int(150 * s), y)], st["title_color"], max(1, int(2 * s)))
    tf = font(st["font_title"], int(st.get("title_size", 92) * s * 0.75))
    lines = _lines(title)
    for i, ln in enumerate(lines):
        c.text((w // 2, y + int(tf.size * 1.0) + i * int(tf.size * 1.2)), ln, tf, st["title_color"], shadow=0.5)
    if m:
        small = " ".join(m[0]) if len(m) == 3 else (subtitle or "")
        c.text((w // 2, y + int(tf.size * 1.0) + len(lines) * int(tf.size * 1.2) + int(10 * s)),
               small, font(st["font_body"], int(28 * s)), st["title_color"], shadow=0.5)
    return c.save(path)


def _t_emblem(path, w, h, st, title, subtitle):
    """A round emblem: double ring, kicker on top, title in the middle, date below."""
    s = _scale(w, h)
    c = Canvas(w, h)
    cx, cy = w // 2, int(h * 0.45)
    R = int(min(w, h) * 0.34)
    col = _rgba(st["title_color"])
    for img, a in ((c.shadow, 120), (c.img, 255)):
        d = ImageDraw.Draw(img)
        fill = (0, 0, 0, a) if img is c.shadow else col
        off = int(3 * s) if img is c.shadow else 0
        d.ellipse((cx - R, cy - R + off, cx + R, cy + R + off), outline=fill, width=max(2, int(4 * s)))
        r2 = R - int(16 * s)
        d.ellipse((cx - r2, cy - r2 + off, cx + r2, cy + r2 + off), outline=fill, width=max(1, int(2 * s)))
    ImageDraw.Draw(c.img).ellipse((cx - R + int(22 * s), cy - R + int(22 * s), cx + R - int(22 * s),
                                   cy + R - int(22 * s)), fill=(0, 0, 0, 60))
    c.text((cx, cy - int(R * 0.52)), (st.get("title_kicker") or "vlog").upper(), font(st["font_body"], int(30 * s)),
           st["title_color"], shadow=0.3)
    lines = _lines(title)
    tf = font(st["font_title"], int(min(st.get("title_size", 92), 84) * s))
    y0 = cy - (len(lines) - 1) * int(tf.size * 0.6)
    for i, ln in enumerate(lines):
        c.text((cx, y0 + i * int(tf.size * 1.2)), ln, tf, st["title_color"], shadow=0.4)
    if subtitle:
        c.text((cx, cy + int(R * 0.55)), subtitle, font(st["font_body"], int(28 * s)), st["title_color"], shadow=0.3)
    for k in (-1, 1):
        ImageDraw.Draw(c.img).text((cx + k * int(R * 0.62), cy - int(R * 0.52)), "·",
                                   font=font(st["font_body"], int(40 * s)), fill=col, anchor="mm")
    return c.save(path)


def _t_sticker(path, w, h, st, title, subtitle):
    """아들자랑: the title on a tilted, rounded colour sticker with a date pill."""
    s = _scale(w, h)
    lines = _lines(title)
    tf = font(st["font_title"], int(st.get("title_size", 104) * s))
    d0 = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    tw = max(int(d0.textlength(ln, font=tf)) for ln in lines) + int(110 * s)
    th = len(lines) * int(tf.size * 1.2) + int(80 * s)
    acc = _rgba(st.get("accent", "#ff6f9c"))
    card = Image.new("RGBA", (tw + 40, th + 40), (0, 0, 0, 0))
    dc = ImageDraw.Draw(card)
    dc.rounded_rectangle((20, 20, 20 + tw, 20 + th), radius=int(40 * s), fill=(255, 255, 255, 255))
    dc.rounded_rectangle((20 + int(12 * s), 20 + int(12 * s), 20 + tw - int(12 * s), 20 + th - int(12 * s)),
                         radius=int(30 * s), fill=acc)
    for i, ln in enumerate(lines):
        dc.text((20 + tw // 2, 20 + int(40 * s) + int(tf.size * 0.6) + i * int(tf.size * 1.2)), ln, font=tf,
                fill=(255, 255, 255, 255), anchor="mm")
    card = card.rotate(-4, expand=True, resample=Image.BICUBIC)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("RGBA", card.size, (0, 0, 0, 0))
    sh.paste((0, 0, 0, 90), (0, 0), card.split()[3])
    sh = sh.filter(ImageFilter.GaussianBlur(int(12 * s)))
    x, y = (w - card.width) // 2, int(h * 0.42) - card.height // 2
    out.alpha_composite(sh, (x + int(8 * s), y + int(14 * s)))
    out.alpha_composite(card, (x, y))
    if subtitle:
        sf = font(st["font_body"], int(40 * s))
        pw = int(d0.textlength(subtitle, font=sf)) + int(60 * s)
        ph = int(70 * s)
        py = y + card.height + int(24 * s)
        d = ImageDraw.Draw(out)
        d.rounded_rectangle(((w - pw) // 2, py, (w + pw) // 2, py + ph), radius=ph // 2, fill=(255, 255, 255, 240))
        d.text((w // 2, py + ph // 2), subtitle, font=sf, fill=acc, anchor="mm")
    out.save(path)
    return path


def _t_rainbow(path, w, h, st, title, subtitle):
    """아들자랑: chunky letters, each in its own bright colour with a thick white outline."""
    s = _scale(w, h)
    c = Canvas(w, h)
    cols = ["#ff6f9c", "#ffb340", "#5cc8ff", "#7ed957", "#b98cff"]
    tf = font(st["font_title"], int(st.get("title_size", 104) * s * 1.1))
    lines = _lines(title)
    d = ImageDraw.Draw(c.img)
    cy = int(h * 0.42) - (len(lines) - 1) * int(tf.size * 0.6)
    k = 0
    for i, ln in enumerate(lines):
        total = d.textlength(ln, font=tf)
        x = w / 2 - total / 2
        y = cy + i * int(tf.size * 1.25)
        for ch in ln:
            cw = d.textlength(ch, font=tf)
            if ch.strip():
                c.text((x + cw / 2, y), ch, tf, cols[k % len(cols)], stroke=max(4, int(tf.size * 0.09)),
                       stroke_fill="#ffffff", shadow=0.35)
                k += 1
            x += cw
    if subtitle:
        c.text((w // 2, cy + len(lines) * int(tf.size * 1.25) + int(10 * s)), subtitle,
               font(st["font_body"], int(42 * s)), "#ffffff", stroke=max(3, int(5 * s)), stroke_fill="#ff6f9c",
               shadow=0.3)
    return c.save(path)


def _t_variety(path, w, h, st, title, subtitle):
    """예능: chunky yellow title with a thick dark outline on a red explosion, a small 'episode' tag."""
    import math
    s = _scale(w, h)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    cx, cy = w // 2, int(h * 0.42)
    R = int(min(w, h) * 0.36)
    pts = []
    for i in range(32):
        a = math.radians(i * 360 / 32 - 90)
        rr = R * (1.0 if i % 2 == 0 else 0.74) * (1.0 + 0.08 * math.sin(i * 1.7))
        pts.append((cx + rr * math.cos(a) * 1.25, cy + rr * math.sin(a) * 0.82))
    d.polygon([(x + 10 * s, y + 14 * s) for x, y in pts], fill=(0, 0, 0, 90))
    d.polygon(pts, fill=(235, 52, 70, 255), outline=(30, 20, 40, 255))
    lines = _lines(title)
    tf = font(st["font_title"], int(st.get("title_size", 110) * s))
    while max(d.textlength(ln, font=tf) for ln in lines) > R * 2.3 and tf.size > 40:
        tf = font(st["font_title"], int(tf.size * 0.9))
    y0 = cy - (len(lines) - 1) * int(tf.size * 0.55)
    for i, ln in enumerate(lines):
        d.text((cx + 6 * s, y0 + i * int(tf.size * 1.1) + 8 * s), ln, font=tf, fill=(20, 16, 40, 255), anchor="mm",
               stroke_width=max(6, int(12 * s)), stroke_fill=(20, 16, 40, 255))
        d.text((cx, y0 + i * int(tf.size * 1.1)), ln, font=tf, fill=_rgba(st.get("caption_color", "#ffe14d")),
               anchor="mm", stroke_width=max(6, int(12 * s)), stroke_fill=(20, 16, 40, 255))
    tag = st.get("title_kicker") or "우리집 예능"
    tf2 = font(st["font_body"], int(40 * s))
    tw = int(d.textlength(tag, font=tf2)) + int(50 * s)
    ty = cy - int(R * 0.82) - int(40 * s)
    d.rounded_rectangle((cx - tw // 2, ty - int(32 * s), cx + tw // 2, ty + int(32 * s)), radius=int(12 * s),
                        fill=(20, 16, 40, 255))
    d.text((cx, ty), tag, font=tf2, fill=(255, 255, 255, 255), anchor="mm")
    if subtitle:
        d.text((cx, cy + int(R * 0.82) + int(50 * s)), subtitle, font=font(st["font_body"], int(40 * s)),
               fill=(255, 255, 255, 255), anchor="mm", stroke_width=max(3, int(6 * s)), stroke_fill=(20, 16, 40, 255))
    out.save(path)
    return path


def _t_slab(path, w, h, st, title, subtitle):
    """예능: the title on a slanted colour slab across the screen, like a show's corner title."""
    s = _scale(w, h)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    lines = _lines(title)
    tf = font(_PF["xbold"], int(96 * s))
    d0 = ImageDraw.Draw(out)
    bh = len(lines) * int(tf.size * 1.15) + int(70 * s)
    band = Image.new("RGBA", (int(w * 1.4), bh), (0, 0, 0, 0))
    db = ImageDraw.Draw(band)
    db.rectangle((0, 0, band.width, bh), fill=(22, 24, 48, 240))
    db.rectangle((0, 0, band.width, int(10 * s)), fill=(255, 210, 40, 255))
    db.rectangle((0, bh - int(10 * s), band.width, bh), fill=(255, 210, 40, 255))
    for i, ln in enumerate(lines):
        db.text((band.width // 2, int(35 * s) + int(tf.size * 0.6) + i * int(tf.size * 1.15)), ln, font=tf,
                fill=(255, 255, 255, 255), anchor="mm")
    band = band.rotate(5, expand=True, resample=Image.BICUBIC)
    out.alpha_composite(band, ((w - band.width) // 2, int(h * 0.42) - band.height // 2))
    tag = st.get("title_kicker") or "우리집 예능"
    tf2 = font(_PF["bold"], int(36 * s))
    tw = int(d0.textlength(tag, font=tf2)) + int(50 * s)
    x0, y0 = int(w * 0.08), int(h * 0.42) - band.height // 2 - int(40 * s)
    d0.rounded_rectangle((x0, y0 - int(34 * s), x0 + tw, y0 + int(34 * s)), radius=int(10 * s), fill=(255, 210, 40, 255))
    d0.text((x0 + tw // 2, y0), tag, font=tf2, fill=(22, 24, 48, 255), anchor="mm")
    if subtitle:
        d0.text((w // 2, int(h * 0.42) + band.height // 2 + int(40 * s)), subtitle,
                font=font(st["font_body"], int(40 * s)), fill=(255, 255, 255, 255), anchor="mm",
                stroke_width=max(3, int(6 * s)), stroke_fill=(20, 16, 40, 255))
    out.save(path)
    return path


_PF = {"light": "Pretendard-Light.otf", "medium": "Pretendard-Medium.otf", "bold": "Pretendard-Bold.otf",
       "xbold": "Pretendard-ExtraBold.otf"}


def _spaced(c, xy, txt, f, fill, gap, shadow=0.4):
    d = ImageDraw.Draw(c.img)
    widths = [d.textlength(ch, font=f) for ch in txt]
    x = xy[0] - (sum(widths) + gap * (len(txt) - 1)) / 2
    for ch, cw in zip(txt, widths):
        c.text((x, xy[1]), ch, f, fill, anchor="lm", shadow=shadow)
        x += cw + gap


def _t_clean(path, w, h, st, title, subtitle):
    """아들자랑: bold modern sans, left-aligned low, a short accent bar and a spaced date."""
    s = _scale(w, h)
    c = Canvas(w, h)
    x = int(w * 0.08)
    lines = _lines(title)
    tf = font(_PF["xbold"], int(96 * s))
    y = int(h * 0.72) - (len(lines) - 1) * int(tf.size * 1.12)
    ImageDraw.Draw(c.img).rectangle((x, y - int(tf.size * 1.05), x + int(64 * s), y - int(tf.size * 1.05) + int(8 * s)),
                                    fill=_rgba(st.get("accent", "#ff6f9c")))
    for i, ln in enumerate(lines):
        c.text((x, y + i * int(tf.size * 1.12)), ln, tf, "#ffffff", anchor="ls", shadow=0.45)
    if subtitle:
        c.text((x, y + (len(lines) - 1) * int(tf.size * 1.12) + int(64 * s)), " ".join(subtitle.replace(" ", "")),
               font(_PF["medium"], int(30 * s)), "#ffffff", anchor="ls", shadow=0.45)
    return c.save(path)


def _t_rec(path, w, h, st, title, subtitle):
    """아들자랑: camcorder viewfinder with REC, the title centred and an orange date stamp."""
    s = _scale(w, h)
    c = Canvas(w, h)
    d = ImageDraw.Draw(c.img)
    m, L, lw = int(60 * s), int(70 * s), max(2, int(4 * s))
    for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
        d.line((x, y, x + dx * L, y), fill=(255, 255, 255, 230), width=lw)
        d.line((x, y, x, y + dy * L), fill=(255, 255, 255, 230), width=lw)
    r = int(13 * s)
    d.ellipse((m + int(30 * s) - r, m + int(52 * s) - r, m + int(30 * s) + r, m + int(52 * s) + r), fill=(255, 60, 60, 255))
    c.text((m + int(56 * s), m + int(52 * s)), "REC", font(_PF["bold"], int(34 * s)), "#ffffff", anchor="lm", shadow=0.3)
    lines = _lines(title)
    tf = font(_PF["xbold"], int(92 * s))
    cy = int(h * 0.46) - (len(lines) - 1) * int(tf.size * 0.56)
    for i, ln in enumerate(lines):
        c.text((w // 2, cy + i * int(tf.size * 1.12)), ln, tf, "#ffffff", shadow=0.5)
    if subtitle:
        m2 = re.findall(r"\d+", subtitle)
        # one date like a camcorder stamp; a date range would stamp only its first day on a shot
        # from another day, so then no stamp at all
        stamp = f"'{m2[0][-2:]}  {m2[1]}  {m2[2]}" if len(m2) == 3 else None
        if stamp:
            c.text((w - m - int(20 * s), h - m - int(60 * s)), stamp, font(_PF["bold"], int(58 * s)), "#ffa846",
                   anchor="rs", shadow=0.25)
    return c.save(path)


def _t_editorial(path, w, h, st, title, subtitle):
    """아들자랑: a light, airy lockup: small spaced kicker, big light-weight title, hairlines."""
    s = _scale(w, h)
    c = Canvas(w, h)
    cy = int(h * 0.44)
    kick = (st.get("title_kicker") or "MY BOY").upper()
    _spaced(c, (w // 2, cy - int(120 * s)), kick, font(_PF["medium"], int(28 * s)), "#ffffff", int(10 * s))
    lines = _lines(title)
    tf = font(_PF["light"], int(104 * s))
    for i, ln in enumerate(lines):
        c.text((w // 2, cy + i * int(tf.size * 1.15)), ln, tf, "#ffffff", shadow=0.45)
    yb = cy + (len(lines) - 1) * int(tf.size * 1.15) + int(tf.size * 0.85)
    c.line([(w // 2 - int(110 * s), yb), (w // 2 + int(110 * s), yb)], "#ffffff", max(1, int(2 * s)))
    if subtitle:
        _spaced(c, (w // 2, yb + int(46 * s)), subtitle.replace(" ", ""), font(_PF["medium"], int(26 * s)), "#ffffff",
                int(4 * s))
    return c.save(path)


def _t_broadcast(path, w, h, st, title, subtitle):
    """예능: a broadcast lower-third: navy plate, yellow edge, white title, small program tag."""
    s = _scale(w, h)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    lines = _lines(title)
    tf = font(_PF["xbold"], int(84 * s))
    tw = max(d.textlength(ln, font=tf) for ln in lines)
    x0, y1 = int(w * 0.06), int(h * 0.80)
    bh = len(lines) * int(tf.size * 1.2) + int(50 * s)
    y0 = y1 - bh
    d.rectangle((x0 + 8 * s, y0 + 10 * s, x0 + tw + int(90 * s) + 8 * s, y1 + 10 * s), fill=(0, 0, 0, 90))
    d.rectangle((x0, y0, x0 + tw + int(90 * s), y1), fill=(22, 24, 48, 240))
    d.rectangle((x0, y0, x0 + int(14 * s), y1), fill=(255, 210, 40, 255))
    for i, ln in enumerate(lines):
        d.text((x0 + int(50 * s), y0 + int(25 * s) + int(tf.size * 0.55) + i * int(tf.size * 1.2)), ln, font=tf,
               fill=(255, 255, 255, 255), anchor="lm")
    tag = st.get("title_kicker") or "우리집 예능"
    f2 = font(_PF["bold"], int(34 * s))
    t2 = d.textlength(tag, font=f2) + int(40 * s)
    d.rectangle((x0, y0 - int(60 * s), x0 + t2, y0), fill=(255, 210, 40, 255))
    d.text((x0 + int(20 * s), y0 - int(30 * s)), tag, font=f2, fill=(22, 24, 48, 255), anchor="lm")
    if subtitle:
        d.text((x0 + int(4 * s), y1 + int(44 * s)), subtitle, font=font(_PF["medium"], int(32 * s)),
               fill=(255, 255, 255, 255), anchor="lm", stroke_width=max(2, int(3 * s)), stroke_fill=(22, 24, 48, 200))
    out.save(path)
    return path


def situation(path, w, h, st, label):
    """예능 situation tag, top left: a dark box with a yellow bar, e.g. '12월 25일 크리스마스 아침'."""
    s = _scale(w, h)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    f = font(_PF["bold"], int(36 * s))
    tw = int(d.textlength(label, font=f))
    x0, y0 = int(40 * s), int(h * 0.06)
    bh = int(64 * s)
    d.rectangle((x0 + 6 * s, y0 + 6 * s, x0 + tw + int(52 * s) + 6 * s, y0 + bh + 6 * s), fill=(0, 0, 0, 80))
    d.rectangle((x0, y0, x0 + tw + int(52 * s), y0 + bh), fill=(20, 16, 40, 235))
    d.rectangle((x0, y0, x0 + int(12 * s), y0 + bh), fill=(255, 214, 40, 255))
    d.text((x0 + int(32 * s), y0 + bh // 2), label, font=f, fill=(255, 255, 255, 255), anchor="lm")
    out.save(path)
    return path


def _t_classic(path, w, h, st, title, subtitle):
    s = _scale(w, h)
    c = Canvas(w, h)
    tf = font(st["font_title"], int(st.get("title_size", 92) * s))
    sf = font(st["font_body"], int(40 * s))
    cy = int(h * st.get("title_y", 0.46))
    small = st.get("title_kicker", "vlog")
    if small:
        c.text((w // 2, cy - int(110 * s)), small, font(st["font_title"], int(38 * s)),
               st["title_color"], shadow=0.4)
    lines = title.split("\\n") if title else [""]
    for i, ln in enumerate(lines):
        c.text((w // 2, cy + i * int(tf.size * 1.25)), ln, tf, st["title_color"])
    yb = cy + (len(lines) - 1) * int(tf.size * 1.25) + int(tf.size * 0.85)
    c.line([(w // 2 - int(60 * s), yb), (w // 2 + int(60 * s), yb)], st["title_color"], max(2, int(3 * s)))
    if subtitle:
        c.text((w // 2, yb + int(48 * s)), subtitle, sf, st["title_color"], shadow=0.5)
    return c.save(path)


def chapter_label(path, w, h, st, main, sub):
    s = _scale(w, h)
    c = Canvas(w, h)
    mf = font(st["font_hand"], int(st.get("chapter_size", 76) * s))
    sf = font(st["font_body"], int(32 * s))
    x = int(70 * s)
    y = int(h * 0.11)
    c.text((x, y), main, mf, st["accent"], anchor="lm", shadow=0.5)
    if sub:
        c.text((x + int(4 * s), y + int(mf.size * 0.85)), sub, sf, "#ffffff", anchor="lm", shadow=0.6)
    return c.save(path)


def date_stamp(path, w, h, st, s_text):
    s = _scale(w, h)
    c = Canvas(w, h)
    f = font(st["font_stamp"], int(st.get("stamp_size", 40) * s))
    margin = int(60 * s)
    bottom = int(h * (0.06 if h > w else 0.07))
    c.text((w - margin, h - bottom), s_text, f, st["stamp_color"], anchor="rs", shadow=0.35)
    return c.save(path)


_EMPH = re.compile(r"\*([^*]+)\*")


def caption(path, w, h, st, text, color=None):
    """Bottom caption. Words wrapped in *stars* are drawn bigger in the accent colour."""
    s = _scale(w, h)
    c = Canvas(w, h)
    base = font(st["font_caption"], int(st.get("caption_size", 54) * s))
    big = font(st.get("font_caption_em") or st["font_caption"],
               int(st.get("caption_size", 54) * s * float(st.get("caption_em_scale", 1.3))))
    if st.get("caption_shadow_blur"):
        c.blur = max(2, int(st["caption_shadow_blur"] * s))
    max_w = int(w * 0.84)
    # split into (text, emphasised) runs, then wrap by characters
    runs = []
    pos = 0
    for m in _EMPH.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False))
        runs.append((m.group(1), True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False))
    d = ImageDraw.Draw(c.img)
    lines, cur, cur_w = [], [], 0
    for seg, em in runs:
        for part in re.split(r"(\s+|\\n)", seg):
            if part == "\\n":
                lines.append(cur)
                cur, cur_w = [], 0
                continue
            if not part:
                continue
            f = big if em else base
            pw = d.textlength(part, font=f)
            if cur_w + pw > max_w and cur and part.strip():
                lines.append(cur)
                cur, cur_w = [], 0
                if not part.strip():
                    continue
            cur.append((part, em))
            cur_w += pw
    if cur:
        lines.append(cur)
    lh = int(big.size * 1.25)
    y0 = h - int(h * st.get("caption_bottom", 0.13)) - (len(lines) - 1) * lh
    box = st.get("caption_box")
    if box:      # sticker-like rounded box behind the words
        widest = max(sum(d.textlength(p, font=big if e else base) for p, e in ln) for ln in lines)
        pad_x, pad_y = int(34 * s), int(20 * s)
        top = y0 - big.size - pad_y + int(big.size * 0.12)
        bot = y0 + (len(lines) - 1) * lh + pad_y + int(big.size * 0.18)
        rect = [w / 2 - widest / 2 - pad_x, top, w / 2 + widest / 2 + pad_x, bot]
        ImageDraw.Draw(c.shadow).rounded_rectangle([rect[0] + 4 * s, rect[1] + 8 * s, rect[2] + 4 * s, rect[3] + 8 * s],
                                                   radius=int(30 * s), fill=(0, 0, 0, 70))
        ImageDraw.Draw(c.img).rounded_rectangle(rect, radius=int(st.get("caption_box_radius", 30) * s),
                                                fill=_rgba(box, int(st.get("caption_box_alpha", 240))),
                                                outline=_rgba(st["caption_box_line"]) if st.get("caption_box_line") else None,
                                                width=max(2, int(5 * s)) if st.get("caption_box_line") else 0)
    for i, ln in enumerate(lines):
        total = sum(d.textlength(p, font=big if e else base) for p, e in ln)
        x = (w - total) / 2
        for p, e in ln:
            f = big if e else base
            c.text((x, y0 + i * lh), p, f, st.get("caption_accent") or st["accent"] if e else (color or st["caption_color"]),
                   anchor="ls", shadow=0 if box else float(st.get("caption_shadow", 0.75)),
                   stroke=max(1, int(st.get("caption_stroke", 2) * s)) if st.get("caption_outline") else 0,
                   stroke_fill=st.get("caption_stroke_color", "#000000"))
            x += d.textlength(p, font=f)
    return c.save(path)


def emphasis(path, w, h, st, text, rng=None):
    """Big reaction word (ㅋㅋㅋ, 대박...) in white with a thick black outline, a little tilted."""
    s = _scale(w, h)
    f = font(st.get("font_emph", "Jua-Regular.ttf"), int(st.get("emph_size", 110) * s))
    c = Canvas(w, h)
    d = ImageDraw.Draw(c.img)
    tw = d.textlength(text, font=f)
    while tw > w * 0.8 and f.size > 30:
        f = font(st.get("font_emph", "Jua-Regular.ttf"), int(f.size * 0.9))
        tw = d.textlength(text, font=f)
    x = w / 2 + (float(rng.uniform(-0.12, 0.12)) * w if rng is not None else 0)
    x = min(max(x, tw / 2 + 0.06 * w), w - tw / 2 - 0.06 * w)
    y = h * st.get("emph_y", 0.58)
    c.text((x, y), text, f, st.get("emph_color", "#ffffff"), shadow=0.5,
           stroke=max(4, int(9 * s)), stroke_fill="#111111")
    img = c.img
    if rng is not None:       # a slight tilt makes it feel hand-placed
        ang = float(rng.uniform(-6, 6))
        c.img = img.rotate(ang, resample=Image.BICUBIC, center=(x, y))
        c.shadow = c.shadow.rotate(ang, resample=Image.BICUBIC, center=(x, y))
    return c.save(path)


def corner_label(path, w, h, st, text):
    s = _scale(w, h)
    c = Canvas(w, h)
    f = font(st["font_hand"], int(56 * s))
    c.text((w - int(60 * s), int(h * 0.1)), text, f, st["accent"], anchor="rm", shadow=0.5)
    return c.save(path)


def ending_card(path, w, h, st, line1, line2):
    s = _scale(w, h)
    c = Canvas(w, h)
    f1 = font(st["font_hand"], int(84 * s))
    f2 = font(st["font_title"], int(36 * s))
    c.text((w // 2, int(h * 0.47)), line1, f1, "#ffffff")
    if line2:
        c.text((w // 2, int(h * 0.47) + int(95 * s)), line2, f2, "#ffffff", shadow=0.5)
    return c.save(path)
