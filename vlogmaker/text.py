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


def title_card(path, w, h, st, title, subtitle):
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
