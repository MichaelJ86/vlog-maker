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
        sh = self.shadow.filter(ImageFilter.GaussianBlur(max(3, self.w // 240)))
        out = Image.alpha_composite(sh, self.img)
        out.save(path)
        return path


def _scale(w, h):
    return min(w, h) / 1080.0


TITLE_FAMILY = ["classic", "letter", "magazine", "emblem"]
TITLE_SON = ["pop", "sticker", "rainbow"]


def title_designs(st):
    own = st.get("title_designs")
    if own:
        return list(own)
    return list(TITLE_SON if st.get("moments_tone") == "son" else TITLE_FAMILY)


def title_card(path, w, h, st, title, subtitle, design="classic"):
    fn = {"letter": _t_letter, "magazine": _t_magazine, "emblem": _t_emblem, "sticker": _t_sticker,
          "rainbow": _t_rainbow}.get(design)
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


def caption(path, w, h, st, text):
    """Bottom caption. Words wrapped in *stars* are drawn bigger in the accent colour."""
    s = _scale(w, h)
    c = Canvas(w, h)
    base = font(st["font_caption"], int(st.get("caption_size", 54) * s))
    big = font(st["font_caption"], int(st.get("caption_size", 54) * s * 1.3))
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
        ImageDraw.Draw(c.img).rounded_rectangle(rect, radius=int(30 * s), fill=_rgba(box, 240),
                                                outline=_rgba(st.get("caption_box_line", box)),
                                                width=max(2, int(5 * s)))
    for i, ln in enumerate(lines):
        total = sum(d.textlength(p, font=big if e else base) for p, e in ln)
        x = (w - total) / 2
        for p, e in ln:
            f = big if e else base
            c.text((x, y0 + i * lh), p, f, st["accent"] if e else st["caption_color"],
                   anchor="ls", shadow=0 if box else 0.75, stroke=max(1, int(2 * s)) if st.get("caption_outline") else 0)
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
