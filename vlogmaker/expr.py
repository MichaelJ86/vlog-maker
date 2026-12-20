"""Manga-style expressions for the fun styles (아들자랑): focus lines (집중선), spiky shock
bubbles, sweat drops, surprise marks, gloom lines, zzz, crowns, thought clouds, praise stamps,
onomatopoeia (두둥, 짠!, 냠냠), floating hearts, blush... placed on the child's face when we can
find it (OpenCV face detector), animated with a few frames, and picked by what is happening.

All pictures are drawn here with Pillow (no image files needed). Each function writes a
full-frame transparent PNG; the editor crops it to what is drawn before using it.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import ffm, orient, text

WHITE = (255, 255, 255, 255)
BLACK = (25, 20, 20, 255)
PINK = (255, 111, 156, 255)
YELLOW = (255, 224, 74, 255)
SKY = (120, 190, 255, 255)
RED = (235, 60, 60, 255)


# ------------------------------------------------------------------ face finding
def face(clip, t, W, H):
    """Biggest face at time t of the clip, in canvas coordinates (x, y, w, h), or None."""
    if not orient.available():
        return None
    try:
        w0, h0 = clip.width, clip.height          # upright size (orient.apply swapped it)
        s = 480 / max(w0, h0)
        tw, th = max(2, int(w0 * s) // 2 * 2), max(2, int(h0 * s) // 2 * 2)
        raw = ffm.pipe(["-ss", f"{max(0.0, t):.2f}", "-i", clip.path, "-an", "-frames:v", "1", "-vf",
                        f"{orient.vf(clip)}scale={tw}:{th},format=bgr24", "-f", "rawvideo", "-"])
        if len(raw) < tw * th * 3:
            return None
        img = np.frombuffer(raw[:tw * th * 3], np.uint8).reshape(th, tw, 3).copy()
        _, faces = orient._detector(tw, th).detect(img)
        if faces is None or not len(faces):
            return None
        faces = faces[faces[:, -1] >= 0.6]
        if not len(faces):
            return None
        fx_, fy, fw, fh = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))][:4]
    except Exception:
        return None
    # the same fit as editor._fit_source: cover, or fit inside when orientation differs
    portrait = h0 > w0
    fit = (portrait and W > H * 1.2) or ((not portrait) and H > W * 1.2)
    sc = (min if fit else max)(W / tw, H / th)
    ox, oy = (W - tw * sc) / 2, (H - th * sc) / 2
    return (ox + fx_ * sc, oy + fy * sc, fw * sc, fh * sc)


# ------------------------------------------------------------------ drawing helpers
class _Pic:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.s = min(W, H) / 1080.0
        self.img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.ds = ImageDraw.Draw(self.sh)

    def save(self, path, blur=True):
        sh = self.sh.filter(ImageFilter.GaussianBlur(max(2, int(5 * self.s)))) if blur else self.sh
        Image.alpha_composite(sh, self.img).save(path)
        return path


def _font(st, size):
    return text.font(st.get("font_sticker", st.get("font_caption", "Jua-Regular.ttf")), int(size))


def _word(p, st, xy, word, size, fill, stroke=WHITE, sw=None, angle=0.0, shadow=True):
    """Bold word with a thick outline (and a dark 3D shadow), optionally tilted."""
    s = p.s
    f = _font(st, size * s)
    sw = int((sw or 10) * s)
    tmp = Image.new("RGBA", (int(f.size * (len(word) + 2)), int(f.size * 2.2)), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    cx, cy = tmp.width / 2, tmp.height / 2
    if shadow:
        td.text((cx + 6 * s, cy + 8 * s), word, font=f, anchor="mm", fill=(60, 30, 40, 200),
                stroke_width=sw, stroke_fill=(60, 30, 40, 200))
    td.text((cx, cy), word, font=f, anchor="mm", fill=fill, stroke_width=sw, stroke_fill=stroke)
    if angle:
        tmp = tmp.rotate(angle, expand=True, resample=Image.BICUBIC)
    p.img.alpha_composite(tmp, (int(xy[0] - tmp.width / 2), int(xy[1] - tmp.height / 2)))


def _clamp(p, x, y, mx=0.12, my_top=0.08, my_bot=0.3):
    """Keep things on screen and out of the caption area at the bottom."""
    return (min(max(x, p.W * mx), p.W * (1 - mx)), min(max(y, p.H * my_top), p.H * (1 - my_bot)))


# ------------------------------------------------------------------ the expressions
def focus_lines(path, W, H, rng, center=None, inner=0.36, fc=None):
    """집중선: black speed lines from the edges towards the subject (manga shock).
    With a face, the lines centre on it and always stay clear of it."""
    p = _Pic(W, H)
    cx, cy = center or (W / 2, H * 0.42)
    r0 = min(W, H) * inner
    if fc:
        cx, cy = fc[0] + fc[2] / 2, fc[1] + fc[3] * 0.45
        r0 = max(r0, 0.9 * float(np.hypot(fc[2], fc[3])))
    R = float(np.hypot(W, H))
    n = 90
    for k in range(n):
        a = 2 * np.pi * (k + rng.uniform(-0.4, 0.4)) / n
        r_in = r0 * rng.uniform(1.0, 1.6)
        wdt = rng.uniform(0.004, 0.012) * np.pi
        pts = [(cx + r_in * np.cos(a), cy + r_in * np.sin(a)),
               (cx + R * np.cos(a - wdt), cy + R * np.sin(a - wdt)),
               (cx + R * np.cos(a + wdt), cy + R * np.sin(a + wdt))]
        p.d.polygon(pts, fill=(20, 15, 15, 215))
    return p.save(path, blur=False)


def burst(path, W, H, st, rng, word, near=None, fill=YELLOW, ink=BLACK, size=1.0):
    """Spiky shock bubble (뜨악! 헉! 대박!)."""
    p = _Pic(W, H)
    s = p.s * size
    cx, cy = _clamp(p, *(near or (W / 2, H * 0.3)))
    n = 16
    pts = []
    for k in range(n * 2):
        a = np.pi * k / n + rng.uniform(-0.05, 0.05)
        r = (190 if k % 2 == 0 else 125) * s * rng.uniform(0.9, 1.1)
        pts.append((cx + r * 1.25 * np.cos(a), cy + r * np.sin(a)))
    p.ds.polygon([(x + 8 * s, y + 10 * s) for x, y in pts], fill=(0, 0, 0, 90))
    p.d.polygon(pts, fill=fill, outline=ink, width=max(4, int(9 * s)))
    _word(p, st, (cx, cy), word, 92 * size, RED if fill == YELLOW else BLACK, WHITE, 9, rng.uniform(-8, 8), False)
    return p.save(path)


def sfx_word(path, W, H, st, rng, word, near=None, color=None, size=1.0):
    """Comic sound word (두둥, 짠!, 뿅, 냠냠) with a thick outline and a 3D shadow."""
    p = _Pic(W, H)
    x, y = _clamp(p, *(near or (W * rng.uniform(0.3, 0.7), H * 0.25)))
    col = color or [PINK, YELLOW, SKY, (255, 150, 60, 255)][int(rng.integers(4))]
    _word(p, st, (x, y), word, 150 * size, col, WHITE, 13, rng.uniform(-14, 14))
    return p.save(path, blur=False)


def sweat(path, W, H, fc):
    """Sweat drop next to the forehead (당황 / 긴장)."""
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    r = max(18 * p.s, fw * 0.11)
    cx, cy = fx_ + fw * 1.02, fy + fh * 0.08
    pts = [(cx, cy - r * 2.1)]
    for a in np.linspace(np.radians(-35), np.radians(215), 30):      # y grows downwards
        pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    p.ds.polygon([(x + 4, y + 6) for x, y in pts], fill=(0, 0, 0, 80))
    p.d.polygon(pts, fill=(150, 210, 255, 255), outline=(40, 90, 170, 255), width=max(3, int(5 * p.s)))
    p.d.ellipse([cx - r * 0.45, cy - r * 0.2, cx - r * 0.1, cy + r * 0.25], fill=WHITE)
    return p.save(path)


def surprise_marks(path, W, H, fc):
    """Three short lines popping out above the head (깜짝)."""
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    cx, cy = fx_ + fw / 2, fy - fh * 0.15
    L = fh * 0.38
    for a in (-60, -90, -120):
        r = np.radians(a)
        x0, y0 = cx + fw * 0.45 * np.cos(r), cy + fh * 0.45 * np.sin(r)
        x1, y1 = x0 + L * np.cos(r), y0 + L * np.sin(r)
        p.d.line([(x0, y0), (x1, y1)], fill=WHITE, width=max(8, int(fw * 0.09)))
        p.d.line([(x0, y0), (x1, y1)], fill=BLACK, width=max(4, int(fw * 0.05)))
    return p.save(path)


def gloom(path, W, H):
    """Gloomy vertical lines over the top of the frame (시무룩)."""
    p = _Pic(W, H)
    for y in range(int(H * 0.45)):
        a = int(110 * (1 - y / (H * 0.45)))
        p.d.line([(0, y), (W, y)], fill=(40, 30, 90, a))
    rng = np.random.default_rng(3)
    for k in range(26):
        x = W * (k + 0.5) / 26 + rng.uniform(-8, 8)
        L = H * rng.uniform(0.12, 0.3)
        p.d.line([(x, 0), (x, L)], fill=(90, 80, 160, 170), width=max(2, int(4 * p.s)))
    return p.save(path, blur=False)


def zzz(path, W, H, st, fc=None):
    p = _Pic(W, H)
    if fc:
        x, y = fc[0] + fc[2] * 1.1, fc[1] - fc[3] * 0.1
    else:
        x, y = W * 0.68, H * 0.22
    for k, sz in enumerate((70, 95, 125)):
        _word(p, st, (x + k * 60 * p.s, y - k * 85 * p.s), "Z", sz, (150, 200, 255, 255), WHITE, 9, -12, False)
    return p.save(path)


def crown(path, W, H, fc):
    """A gold crown on the head (오늘의 주인공)."""
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    w = fw * 0.9
    cx, base = fx_ + fw / 2, fy - fh * 0.12
    h = w * 0.55
    pts = [(cx - w / 2, base), (cx - w / 2, base - h * 0.6), (cx - w / 4, base - h * 0.25), (cx, base - h),
           (cx + w / 4, base - h * 0.25), (cx + w / 2, base - h * 0.6), (cx + w / 2, base)]
    p.ds.polygon([(x + 5, y + 8) for x, y in pts], fill=(0, 0, 0, 90))
    p.d.polygon(pts, fill=(255, 205, 60, 255), outline=(180, 120, 20, 255), width=max(3, int(w * 0.03)))
    for x, y in [(cx - w / 2, base - h * 0.6), (cx, base - h), (cx + w / 2, base - h * 0.6)]:
        r = w * 0.06
        p.d.ellipse([x - r, y - r, x + r, y + r], fill=PINK, outline=WHITE, width=max(2, int(r * 0.3)))
    p.d.rectangle([cx - w / 2, base - h * 0.12, cx + w / 2, base], fill=(240, 175, 40, 255))
    return p.save(path)


def blush(path, W, H, fc):
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    for k in (-1, 1):
        cx, cy = fx_ + fw / 2 + k * fw * 0.3, fy + fh * 0.66
        rw, rh = fw * 0.16, fh * 0.07
        p.d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=(255, 110, 140, 120))
        for j in range(3):
            x0 = cx - rw * 0.5 + j * rw * 0.45
            p.d.line([(x0 + rw * 0.15, cy - rh * 0.6), (x0 - rw * 0.15, cy + rh * 0.6)],
                     fill=(255, 255, 255, 200), width=max(2, int(fw * 0.015)))
    return p.save(path, blur=False)


def thought(path, W, H, st, word, fc=None):
    """Thought cloud with little circles leading to the head."""
    p = _Pic(W, H)
    s = p.s
    f = _font(st, 58 * s)
    tw = p.d.textlength(word, font=f)
    if fc:
        hx, hy = fc[0] + fc[2] * 0.9, fc[1]
        cx, cy = _clamp(p, hx + tw * 0.35, hy - 190 * s, mx=0.2)
    else:
        hx, hy = W * 0.5, H * 0.4
        cx, cy = W * 0.6, H * 0.2
    bw, bh = tw / 2 + 60 * s, 80 * s
    rng = np.random.default_rng(len(word))
    blobs = [(cx + bw * np.cos(a) * 0.85, cy + bh * np.sin(a) * 0.8, bh * rng.uniform(0.55, 0.75))
             for a in np.linspace(0, 2 * np.pi, 11)[:-1]]
    for x, y, r in blobs:
        p.ds.ellipse([x - r + 4, y - r + 8, x + r + 4, y + r + 8], fill=(0, 0, 0, 60))
    for x, y, r in blobs:
        p.d.ellipse([x - r - 5 * s, y - r - 5 * s, x + r + 5 * s, y + r + 5 * s], fill=(120, 110, 140, 255))
    for x, y, r in blobs:
        p.d.ellipse([x - r, y - r, x + r, y + r], fill=WHITE)
    p.d.ellipse([cx - bw, cy - bh, cx + bw, cy + bh], fill=WHITE)
    for k, r in enumerate((22, 15, 9)):
        t = (k + 1) / 4
        x, y = cx + (hx - cx) * t, cy + bh + (hy - cy - bh) * t
        r *= s
        p.d.ellipse([x - r - 4, y - r - 4, x + r + 4, y + r + 4], fill=(120, 110, 140, 255))
        p.d.ellipse([x - r, y - r, x + r, y + r], fill=WHITE)
    p.d.text((cx, cy), word, font=f, anchor="mm", fill=(90, 70, 90, 255))
    return p.save(path)


def stamp(path, W, H, st, rng, lines=("참 잘했어요",), near=None):
    """Red round praise stamp (칭찬 도장)."""
    p = _Pic(W, H)
    s = p.s
    R = 150 * s
    size = int(R * 2.6)
    tmp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    c = size / 2
    col = (225, 50, 60, 235)
    td.ellipse([c - R, c - R, c + R, c + R], outline=col, width=int(12 * s))
    td.ellipse([c - R * 0.84, c - R * 0.84, c + R * 0.84, c + R * 0.84], outline=col, width=int(5 * s))
    f = _font(st, (64 if len(lines) == 1 else 52) * s)
    for k, ln in enumerate(lines):
        y = c + (k - (len(lines) - 1) / 2) * f.size * 1.15
        td.text((c, y), ln, font=f, anchor="mm", fill=col)
    for _ in range(int(140 * s)):         # a little worn ink
        x, y = rng.uniform(c - R, c + R), rng.uniform(c - R, c + R)
        td.point((x, y), fill=(0, 0, 0, 0))
    tmp = tmp.rotate(rng.uniform(-18, -8), expand=False, resample=Image.BICUBIC)
    x, y = _clamp(p, *(near or (W * 0.72, H * 0.3)), mx=0.2)
    p.img.alpha_composite(tmp, (int(x - c), int(y - c)))
    return p.save(path, blur=False)


def heart_frames(wd, tag, W, H, rng, fc=None, n=8):
    """Hearts floating up from the head: n frames for a little animation."""
    if fc:
        bx, by = fc[0] + fc[2] / 2, fc[1]
    else:
        bx, by = W * rng.uniform(0.3, 0.7), H * 0.42
    hearts = [(rng.uniform(-0.45, 0.45) * (fc[2] if fc else W * 0.3), rng.uniform(0, 1), rng.uniform(26, 46))
              for _ in range(6)]
    out = []
    for k in range(n):
        p = _Pic(W, H)
        for dx, ph, r in hearts:
            t = (k / n + ph) % 1.0
            x = bx + dx + 18 * p.s * np.sin(6.28 * (t + ph))
            y = by - t * H * 0.22
            a = int(255 * min(1.0, (1 - t) * 2.2))
            rr = r * p.s * (0.6 + 0.6 * t)
            _heart(p.d, x, y, rr + 4 * p.s, (255, 255, 255, a))
            _heart(p.d, x, y, rr, (255, 111, 156, a))
        out.append(p.save(os.path.join(wd, f"hup_{tag}_{k}.png"), blur=False))
    return out


def shake_frames(png, n=4, amp=10):
    """Copies of an overlay nudged around (for a shaking shock word)."""
    im = Image.open(png)
    out = []
    offs = [(0, 0), (amp, -amp // 2), (-amp, amp // 2), (amp // 2, amp)][:n]
    for k, (dx, dy) in enumerate(offs):
        c = Image.new("RGBA", im.size, (0, 0, 0, 0))
        c.paste(im, (dx, dy), im)
        fp = png[:-4] + f"_sh{k}.png"
        c.save(fp)
        out.append(fp)
    return out


def _heart(d, cx, cy, r, fill):
    pts = []
    for k in range(48):
        a = 2 * np.pi * k / 48
        x = 16 * np.sin(a) ** 3
        y = 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
        pts.append((cx + x * r / 16, cy - y * r / 16))
    d.polygon(pts, fill=fill)


def question(path, W, H, st, rng, fc=None):
    """??? above the head (갸우뚱 / 엥?)."""
    p = _Pic(W, H)
    x, y = (fc[0] + fc[2] * 0.95, fc[1] - fc[3] * 0.35) if fc else (W * 0.65, H * 0.25)
    x, y = _clamp(p, x, y)
    for k, (sz, ang) in enumerate(((120, -12), (90, 10), (70, -5))):
        _word(p, st, (x + k * 70 * p.s, y - k * 60 * p.s), "?", sz, (255, 200, 60, 255), BLACK, 8, ang, False)
    return p.save(path)


def vein(path, W, H, fc=None):
    """빠직: the red cross-shaped anger mark (cute angry)."""
    p = _Pic(W, H)
    if fc:
        cx, cy, r = fc[0] + fc[2] * 0.95, fc[1] - fc[3] * 0.05, max(40 * p.s, fc[2] * 0.2)
    else:
        cx, cy, r = W * 0.7, H * 0.25, 70 * p.s
    wdt = max(6, int(r * 0.22))
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2
        ox, oy = cx + r * 0.55 * np.cos(a), cy + r * 0.55 * np.sin(a)
        box = [ox - r * 0.5, oy - r * 0.5, ox + r * 0.5, oy + r * 0.5]
        start = np.degrees(a) + 180 - 50
        p.d.arc(box, start, start + 100, fill=WHITE, width=wdt + int(8 * p.s))
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2
        ox, oy = cx + r * 0.55 * np.cos(a), cy + r * 0.55 * np.sin(a)
        box = [ox - r * 0.5, oy - r * 0.5, ox + r * 0.5, oy + r * 0.5]
        start = np.degrees(a) + 180 - 50
        p.d.arc(box, start, start + 100, fill=RED, width=wdt)
    return p.save(path)


def dizzy_frames(wd, tag, W, H, fc=None, n=8):
    """Little stars circling over the head (어질어질)."""
    if fc:
        cx, cy, rx = fc[0] + fc[2] / 2, fc[1] - fc[3] * 0.25, fc[2] * 0.6
    else:
        cx, cy, rx = W / 2, H * 0.28, W * 0.18
    out = []
    for k in range(n):
        p = _Pic(W, H)
        for j in range(4):
            a = 2 * np.pi * (j / 4 + k / n)
            x, y = cx + rx * np.cos(a), cy + rx * 0.28 * np.sin(a)
            r = 26 * p.s * (0.8 + 0.3 * np.sin(a))
            _star5(p.d, x, y, r + 6 * p.s, WHITE)
            _star5(p.d, x, y, r, YELLOW)
        out.append(p.save(os.path.join(wd, f"dz_{tag}_{k}.png"), blur=False))
    return out


def sparkle_eyes(path, W, H, fc):
    """Sparkles on the eyes (초롱초롱 / 반짝)."""
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    for k in (-1, 1):
        cx, cy = fx_ + fw / 2 + k * fw * 0.22, fy + fh * 0.38
        for j, (dx, dy, r) in enumerate(((0, 0, fw * 0.13), (fw * 0.1, -fh * 0.1, fw * 0.06))):
            _star4(p.d, cx + dx * k, cy + dy, r + 4 * p.s, WHITE)
            _star4(p.d, cx + dx * k, cy + dy, r, (255, 240, 150, 255))
    return p.save(path)


def spotlight(path, W, H, fc=None):
    """Dark all around, light on the child (주인공 등장)."""
    if fc:
        cx, cy, r = fc[0] + fc[2] / 2, fc[1] + fc[3], max(fc[2] * 2.2, W * 0.3)
    else:
        cx, cy, r = W / 2, H * 0.45, W * 0.38
    y, x = np.mgrid[0:H, 0:W]
    d = np.sqrt(((x - cx) / r) ** 2 + ((y - cy) / (r * 1.5)) ** 2)
    a = np.clip((d - 0.8) / 0.5, 0, 1) * 170
    img = np.zeros((H, W, 4), np.uint8)
    img[..., 3] = a.astype(np.uint8)
    Image.fromarray(img, "RGBA").save(path)
    return path


def tears(path, W, H, fc):
    """Two little streams of tears (훌쩍)."""
    p = _Pic(W, H)
    fx_, fy, fw, fh = fc
    for k in (-1, 1):
        x, y = fx_ + fw / 2 + k * fw * 0.22, fy + fh * 0.48
        wdt = fw * 0.07
        p.d.rounded_rectangle([x - wdt, y, x + wdt, y + fh * 0.55], radius=int(wdt), fill=(130, 200, 255, 220),
                              outline=WHITE, width=max(2, int(3 * p.s)))
        r = wdt * 1.3
        p.d.ellipse([x - r, y + fh * 0.55, x + r, y + fh * 0.55 + r * 2], fill=(130, 200, 255, 230), outline=WHITE)
    return p.save(path)


def _star4(d, cx, cy, r, fill):
    pts = []
    for k in range(8):
        a = np.pi * k / 4 - np.pi / 2
        rr = r if k % 2 == 0 else r * 0.36
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    d.polygon(pts, fill=fill)


def _star5(d, cx, cy, r, fill):
    pts = []
    for k in range(10):
        a = np.pi * k / 5 - np.pi / 2
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    d.polygon(pts, fill=fill)


# situations / emotions the user can pick per clip: key -> (button label, moves, extra)
# moves are drawn 2 at a time; "react:<kind>" also triggers a punch-in zoom with the reaction

def run_direction(clip, s, e, W, H, n=7):
    """Is the child really running across the frame between s and e (clip seconds)?
    Follows the face over n frames: it must move sideways steadily (>= 18% of the width, the
    same way all along) without just growing (running at the camera) or jumping around.
    Returns (t_start_in_shot, "left"/"right", face box) or None."""
    pts = []
    for k in range(n):
        t = s + (e - s) * k / (n - 1)
        fc = face(clip, t, W, H)
        if fc is not None:
            pts.append((t, fc[0] + fc[2] / 2, fc[3], fc))
    if len(pts) < 4:
        return None
    xs = np.array([p[1] for p in pts])
    hs = np.array([p[2] for p in pts])
    dx = np.diff(xs)
    total = xs[-1] - xs[0]
    if abs(total) < W * 0.18 or hs.max() > hs.min() * 1.7:
        return None
    same = np.sum(np.sign(dx) == np.sign(total)) / len(dx)
    if same < 0.75 or np.abs(dx).max() > W * 0.45:      # back and forth, or a face-detector jump
        return None
    k0 = int(np.argmax(np.sign(dx) == np.sign(total)))
    return pts[k0][0] - s, ("right" if total > 0 else "left"), pts[k0][3]


def wind(path, W, H, st, rng, word="휭~", fc=None):
    """휭~ / 씽~: a few curly wind strokes and a word in a top corner, away from the faces
    (a swing, a slide, a sled ride: the whole picture rushes, nobody runs across)."""
    p = _Pic(W, H)
    right = fc is None or (fc[0] + fc[2] / 2) < W / 2          # the side without the face
    x = W * (0.74 if right else 0.26)
    y = H * 0.12
    if fc is not None and fc[1] < H * 0.25 and abs(fc[0] + fc[2] / 2 - x) < W * 0.25:
        y = H * 0.5
    x, y = _clamp(p, x, y)
    sgn = 1 if right else -1
    for k in range(3):        # swooshes trailing the word
        cx = x - sgn * (W * 0.18 + k * 30 * p.s)
        cy = y + (k - 1) * 70 * p.s
        r = (60 + 15 * k) * p.s
        box = [cx - r * 2, cy - r, cx + r * 2, cy + r]
        a0, a1 = (200, 340) if right else (200, 340)
        p.d.arc(box, a0, a1, fill=(60, 70, 95, 120), width=int(14 * p.s))
        p.d.arc(box, a0, a1, fill=(255, 255, 255, 240), width=int(8 * p.s))
        tip = (cx + sgn * r * 2 * 0.94, cy - r * 0.35)
        p.d.ellipse([tip[0] - 9 * p.s, tip[1] - 9 * p.s, tip[0] + 9 * p.s, tip[1] + 9 * p.s],
                    fill=(255, 255, 255, 240))
    _word(p, st, (x, y), word, 160, SKY, WHITE, 13, -6 * sgn)
    return p.save(path, blur=False)


def dash_frames(wd, tag, W, H, st, rng, word="쌩~", fc=None, n=4, left=None):
    """쌩~: horizontal speed lines streaming past the running child and a stretched word
    trailing behind (manga dash). n frames with the lines sliding, for a little animation."""
    trail = left is not None and fc is not None    # direction known: lines trail behind the child
    if left is None:
        left = bool(rng.random() < 0.5)          # which way the child runs (word trails behind)
    cy = (fc[1] + fc[3] * 1.4) if fc else H * 0.45     # around the body, not just the face
    band = H * 0.42
    fx_ = (fc[0] + fc[2] / 2) if fc else W / 2
    half = max(W * 0.12, fc[2] * 0.9) if fc else W * 0.36      # no face found: edges only
    clear = (fx_ - half, fx_ + half)
    lines = []
    for _ in range(34 if not trail else 22):
        y = cy + rng.uniform(-band / 2, band / 2)
        ln = W * rng.uniform(0.16, 0.34)
        th = min(W, H) / 1080 * rng.uniform(5, 14)
        if trail:        # right behind the child
            gap = W * rng.uniform(0.02, 0.4)
            x = clear[1] + gap if left else clear[0] - gap - ln
        else:
            x = rng.uniform(-0.12, 0.24) * W if rng.random() < 0.5 else rng.uniform(0.76, 1.0) * W - ln
        lines.append((y, ln, th, x))
    out = []
    for k in range(n):
        p = _Pic(W, H)
        sh = (1 if left else -1) * k * W * 0.05      # lines streaming backwards
        for y, ln, th, x in lines:
            x0, x1 = x + sh, x + sh + ln
            if trail:        # lines only behind the child (it runs away from them)
                if left:
                    x0 = max(x0, clear[1])
                else:
                    x1 = min(x1, clear[0])
            elif x0 < clear[1] and x1 > clear[0]:        # never across the child
                if x0 < clear[0]:
                    x1 = clear[0]
                else:
                    x0 = clear[1]
            if x1 - x0 < W * 0.05:
                continue
            box = [x0, y - th / 2, x1, y + th / 2]
            p.d.rounded_rectangle([box[0] - 2 * p.s, box[1] - 2 * p.s, box[2] + 2 * p.s, box[3] + 2 * p.s],
                                  radius=th / 2 + 2 * p.s, fill=(60, 70, 95, 120))
            p.d.rounded_rectangle(box, radius=th / 2, fill=(255, 255, 255, 235))
        wx = (clear[1] + W * 0.16 if left else clear[0] - W * 0.16) if trail else W * (0.72 if left else 0.28)
        wy = max(H * 0.14, cy - band * 0.62)
        x, y = _clamp(p, wx, wy)
        _word(p, st, (x, y), word, 175, SKY, WHITE, 14, -8 if left else 8)
        out.append(p.save(os.path.join(wd, f"x{tag}_dash{k}.png"), blur=False))
    return out


PRESETS = {
    "auto": ("자동", [], "소리와 장면을 보고 꼭 맞을 때만 하나 붙여요. 근거가 없으면 안 붙여요."),
    "none": ("연출 없음", [], "이 영상에는 아무 연출도 안 붙여요."),
    "laugh": ("웃음 빵", ["react:laugh", "sfx:laugh", "hearts"], "웃는 순간: ㅋㅋㅋ, 푸하하 글자, 하트 중 하나."),
    "shock": ("깜짝 놀람", ["react:shock", "react:marks", "sfx:shock"], "놀라는 순간: '헉!' 뾰족 말풍선, 머리 위 깜짝 표시, '앗!' 글자 중 하나."),
    "heart": ("심쿵", ["blush", "hearts", "sparkle_eyes"], "귀여운 순간: 볼 발그레, 하트 뿅뿅, 눈 반짝 중 하나."),
    "food": ("먹방", ["sfx:food", "hearts", "blush", "thought:food"], "먹는 장면: 냠냠 글자, 하트, 볼 발그레, '(맛있다..♥)' 생각 풍선 중 하나."),
    "sleepy": ("졸려요", ["zzz", "thought:sleepy", "blush"], "졸린 장면: Zzz, '(5분만 더..)' 생각 풍선, 볼 발그레 중 하나."),
    "sad": ("속상해", ["gloom", "tears", "thought:sad"], "속상한 장면: 시무룩 그늘, 눈물, '(속상했구나..)' 생각 풍선 중 하나."),
    "excited": ("신남 폭발", ["sfx:active", "sticker:notes"], "신나는 장면: 슝~ 점프! 같은 글자나 음표 중 하나."),
    "wind": ("휭~ 바람", ["wind"], "그네, 미끄럼틀, 썰매처럼 화면 전체가 휙 움직일 때: 구석에 '휭~' 바람 글자."),
    "run": ("쌩~ 달리기", ["dash"], "달려가는 장면: 옆으로 지나가는 속도선과 '쌩~' 글자."),
    "focus": ("집중", ["thought:focus", "sparkle_eyes", "stamp"], "집중하는 장면: '(집중 중..)' 생각 풍선, 눈 반짝, 칭찬 도장 중 하나."),
    "want": ("갖고 싶어", ["sweat", "thought:want", "sparkle_eyes"], "갖고 싶어하는 장면: 땀방울, '(갖고 싶다..)' 생각 풍선, 눈 반짝 중 하나."),
    "birthday": ("생일 축하", ["crown", "tada", "sticker:balloons", "hearts"], "생일: 머리 위 왕관, '짠!' 말풍선, 풍선, 하트 중 하나."),
    "gift": ("선물 개봉", ["tada", "sparkle_eyes", "sfx:party"], "선물 여는 장면: '우와!' 말풍선, 눈 반짝, '짠!' 글자 중 하나."),
    "praise": ("칭찬해요", ["stamp", "crown", "sticker:sparkles"], "잘했을 때: 칭찬 도장, 왕관, 반짝이 중 하나."),
    "star": ("주인공 등장", ["spotlight", "dudung", "crown"], "주인공 등장: 주변을 어둡게 하는 조명, '두둥!' 집중선, 왕관 중 하나."),
    "silly": ("엉뚱 황당", ["question", "sweat", "sfx:silly"], "엉뚱한 순간: 머리 위 ???, 땀방울, '엥?' 글자 중 하나."),
    "shy": ("부끄부끄", ["blush", "sfx:shy", "hearts"], "부끄러울 때: 볼 발그레, '부끄' 글자, 하트 중 하나."),
    "angry": ("귀여운 화남", ["vein", "sfx:angry", "gloom"], "귀엽게 화났을 때: 빠직 표시, '흥!' 글자, 시무룩 그늘 중 하나."),
    "love": ("사랑해", ["hearts", "blush", "sticker:hearts"], "사랑스러운 순간: 하트 뿅뿅, 볼 발그레, 하트 스티커 중 하나."),
    "water": ("물놀이", ["sfx:water", "sticker:bubbles"], "물놀이: '첨벙!' 글자나 물방울 스티커 중 하나."),
    "winter": ("겨울", ["sticker:snow", "sfx:winter"], "겨울·눈: 눈송이 스티커나 '추워~' 글자 중 하나."),
    "dizzy": ("어질어질", ["dizzy", "question", "sfx:dizzy"], "어지러울 때: 머리 위 도는 별, ???, '어질어질' 글자 중 하나."),
}
