"""Extra direction: polaroid freeze cards, little sound effects, time stickers."""
import os
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import ffm, orient, text

SR = 48000


# ------------------------------------------------------------------ sound effects
def _shutter():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    rng = np.random.default_rng(3)
    for off, g in ((0.0, 1.0), (0.07, 0.7)):
        i = int(off * SR)
        m = int(0.012 * SR)
        burst = rng.normal(0, 1, m) * np.exp(-np.arange(m) / (0.002 * SR))
        x[i:i + m] += g * burst
        x[i:i + int(0.05 * SR)] += 0.4 * g * np.sin(2 * np.pi * 180 * t[:int(0.05 * SR)]) * \
            np.exp(-t[:int(0.05 * SR)] * 60)
    # soften the very top
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X *= 1 / np.sqrt(1 + (f / 7000) ** 4)
    x = np.fft.irfft(X, n)
    return 0.35 * x / (np.abs(x).max() + 1e-9)


def _pop():
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f = 700 + 500 * np.exp(-t * 40)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 35)
    x[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return 0.18 * x


def _boing():
    n = int(0.42 * SR)
    t = np.arange(n) / SR
    f = 180 + 260 * np.exp(-t * 7) * (1 + 0.35 * np.sin(2 * np.pi * 13 * t))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7.5)
    x[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return 0.22 * x


def _sparkle():
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for k, fr in enumerate((2093, 2637, 3136, 4186)):       # quick bright arpeggio
        i = int(k * 0.045 * SR)
        tt = t[: n - i]
        x[i:] += np.sin(2 * np.pi * fr * tt) * np.exp(-tt * 14) * 0.5
    x[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return 0.07 * x


def _whoosh():
    n = int(0.35 * SR)
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X *= np.exp(-((np.log(f + 1) - np.log(1800)) ** 2) / 0.6)
    x = np.fft.irfft(X, n)
    env = np.sin(np.linspace(0, np.pi, n)) ** 2
    x = x * env
    return 0.16 * x / (np.abs(x).max() + 1e-9)


def _dun():
    """두둥: two low thumps."""
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for t0 in (0.0, 0.32):
        i = int(t0 * SR)
        tt = t[: n - i]
        f = 70 + 60 * np.exp(-tt * 18)
        x[i:] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 6) * (1.0 if t0 == 0 else 1.2)
    return 0.45 * x


def _zing():
    """Shock: a fast rising swish with a bright edge."""
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 1, n)
    env = np.minimum(1, t / 0.25) * np.exp(-np.maximum(0, t - 0.25) * 20)
    f = 300 + 2400 * (t / 0.45) ** 2
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR)
    k = 30
    sm = np.convolve(noise, np.ones(k) / k, mode="same")
    return 0.16 * env * (0.6 * tone + 0.8 * (noise - sm))


_LIB = None


def sfx_track(path, length, events):
    """Write a stereo wav of `length` seconds with (name, time) events:
    shutter, pop, boing, sparkle, whoosh."""
    global _LIB
    n = int(length * SR) + 1
    out = np.zeros(n)
    if _LIB is None:
        _LIB = dict(shutter=_shutter(), pop=_pop(), boing=_boing(), sparkle=_sparkle(), whoosh=_whoosh(),
                    dun=_dun(), zing=_zing())
    lib = _LIB
    for name, t in events:
        s = lib[name]
        i = int(t * SR)
        if 0 <= i < n:
            k = min(len(s), n - i)
            out[i:i + k] += s[:k]
    pcm = (np.clip(np.stack([out, out], 1), -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


# ------------------------------------------------------------------ polaroid card
def still(clip, t, W, H, path):
    ffm.run(["-ss", f"{max(0.0, t):.3f}", "-i", clip.path, "-frames:v", "1",
             "-vf", f"{orient.vf(clip)}scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}", path])
    return path


def polaroid(clip, t, W, H, st, line1, line2, wd, idx):
    """Returns (background png, polaroid png) for a freeze-frame 'photo' moment."""
    raw = still(clip, t, W, H, os.path.join(wd, f"still_{idx}.png"))
    im = Image.open(raw).convert("RGB")
    s = min(W, H) / 1080.0
    bg = im.filter(ImageFilter.GaussianBlur(int(28 * s)))
    bg = Image.eval(bg, lambda v: int(v * 0.72))
    bg_path = os.path.join(wd, f"pol_bg_{idx}.png")
    bg.save(bg_path)

    pw = int(min(W, H) * 0.74)               # photo width
    ph = int(pw * 1.2)                        # 5:6 photo
    if ph > H * 0.62:
        ph = int(H * 0.62)
        pw = int(ph / 1.2)
    # crop photo from the frame centre
    cx, cy = W // 2, int(H * 0.45)
    box = (cx - pw // 2, max(0, cy - ph // 2), cx + pw // 2, max(0, cy - ph // 2) + ph)
    photo = im.crop(box)
    border = int(pw * 0.05)
    bottom = int(pw * 0.26)
    card = Image.new("RGBA", (pw + border * 2, ph + border + bottom), (252, 250, 245, 255))
    card.paste(photo, (border, border))
    d = ImageDraw.Draw(card)
    f1 = text.font(st["font_hand"], int(62 * s))
    f2 = text.font(st["font_body"], int(26 * s))
    if line2:      # two lines that never touch: the date, then the English line well below it
        ty = ph + border + int(bottom * 0.40)
        d.text((card.width // 2, ty), line1, font=f1, fill=(74, 62, 54, 255), anchor="mm")
        d.text((card.width // 2, ph + border + int(bottom * 0.80)), line2, font=f2, fill=(150, 134, 122, 255),
               anchor="mm")
    else:
        d.text((card.width // 2, ph + border + bottom // 2), line1, font=f1, fill=(74, 62, 54, 255), anchor="mm")
    ang = float(np.random.default_rng(idx).choice([-3.5, -2.5, 2.5, 3.5]))
    rc = card.rotate(ang, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", rc.size, (0, 0, 0, 0))
    sh.paste((0, 0, 0, 110), (0, 0), rc.split()[3])
    sh = sh.filter(ImageFilter.GaussianBlur(int(18 * s)))
    x, y = (W - rc.width) // 2, int(H * 0.47) - rc.height // 2
    layer.alpha_composite(sh, (x + int(10 * s), y + int(16 * s)))
    layer.alpha_composite(rc, (x, y))
    ph_path = os.path.join(wd, f"pol_{idx}.png")
    layer.save(ph_path)
    return bg_path, ph_path


def time_chip(path, W, H, st, label):
    """Small rounded sticker like '오후 4:17' in the top-right corner."""
    s = min(W, H) / 1080.0
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = text.font(st["font_hand"], int(48 * s))
    tw = d.textlength(label, font=f)
    padx, pady = int(26 * s), int(12 * s)
    x1 = W - int(56 * s)
    x0 = x1 - tw - padx * 2
    y0 = int(H * 0.09)
    y1 = y0 + f.size + pady * 2
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((x0, y0 + 4 * s, x1, y1 + 4 * s), radius=(y1 - y0) // 2,
                                         fill=(0, 0, 0, 70))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) // 2, fill=(255, 250, 242, 235))
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), label, font=f, fill=(170, 98, 60, 255), anchor="mm")
    im.save(path)
    return path


def ampm(tm):
    h = tm.hour
    return f"{'오전' if h < 12 else '오후'} {h % 12 or 12}:{tm.minute:02d}"


# ------------------------------------------------------------------ cute stickers (아들자랑)
def _heart(d, cx, cy, r, fill):
    pts = []
    for k in range(64):
        a = 2 * np.pi * k / 64
        x = 16 * np.sin(a) ** 3
        y = 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
        pts.append((cx + x * r / 16, cy - y * r / 16))
    d.polygon(pts, fill=fill)


def _star(d, cx, cy, r, fill, points=4, inner=0.38):
    pts = []
    for k in range(points * 2):
        a = np.pi * k / points - np.pi / 2
        rr = r if k % 2 == 0 else r * inner
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    d.polygon(pts, fill=fill)


def sticker(path, W, H, st, kind, rng, near=None, word=None):
    """Full-frame transparent PNG with a little hand-made sticker.
    kind: hearts | sparkles | notes | flowers | bubble | lol (ㅋㅋㅋ) | wow (!!) | blush"""
    s = min(W, H) / 1080.0
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(img), ImageDraw.Draw(sh)
    pink, yellow, white = (255, 128, 170, 255), (255, 214, 92, 255), (255, 255, 255, 255)
    if near is None:
        side = rng.choice([-1, 1])
        near = (W / 2 + side * W * rng.uniform(0.22, 0.32), H * rng.uniform(0.18, 0.3))
    cx, cy = near
    if kind == "hearts":
        for k in range(3):
            r = (42 - k * 10) * s
            x, y = cx + (k - 1) * 70 * s, cy - abs(k - 1) * 40 * s + k * 10 * s
            _heart(ds, x + 3 * s, y + 5 * s, r, (0, 0, 0, 90))
            _heart(d, x, y, r + 5 * s, white)
            _heart(d, x, y, r, pink)
    elif kind == "sparkles":
        for k in range(3):
            r = (46 - k * 12) * s
            x, y = cx + rng.uniform(-80, 80) * s, cy + rng.uniform(-60, 60) * s
            _star(ds, x + 3 * s, y + 5 * s, r, (0, 0, 0, 80))
            _star(d, x, y, r, yellow if k % 2 == 0 else white)
    elif kind == "blush":
        for k in (-1, 1):
            d.ellipse([cx + k * 60 * s - 34 * s, cy - 16 * s, cx + k * 60 * s + 34 * s, cy + 16 * s],
                      fill=(255, 120, 150, 150))
            for j in range(3):
                x0 = cx + k * 60 * s - 20 * s + j * 16 * s
                d.line([(x0, cy - 8 * s), (x0 - 8 * s, cy + 8 * s)], fill=(255, 255, 255, 200), width=max(2, int(4 * s)))
    elif kind == "notes":            # bouncing music notes
        for k in range(2):
            x, y = cx + (k - 0.5) * 90 * s, cy + (k * -36 + 18) * s
            col = pink if k == 0 else yellow
            for dd, c in ((ds, (0, 0, 0, 80)), (d, None)):
                o = 3 * s if dd is ds else 0
                for wpad, cc in (((6 * s), white), (0, col)):
                    if dd is ds and wpad == 0:
                        continue
                    fill = c if dd is ds else cc
                    dd.ellipse([x - 24 * s - wpad + o, y - 17 * s - wpad + o, x + 24 * s + wpad + o, y + 17 * s + wpad + o], fill=fill)
                    dd.rectangle([x + 16 * s - wpad + o, y - 86 * s - wpad + o, x + 25 * s + wpad + o, y + o], fill=fill)
                    dd.polygon([(x + 16 * s + o, y - 86 * s - wpad + o), (x + 58 * s + wpad + o, y - 56 * s + o),
                                (x + 52 * s + wpad + o, y - 44 * s + wpad + o), (x + 25 * s + o, y - 62 * s + o)], fill=fill)
    elif kind == "flowers":
        for k in range(3):
            r = (30 - k * 7) * s
            x, y = cx + (k - 1) * 78 * s, cy + rng.uniform(-30, 30) * s
            petal = [(255, 160, 190, 255), (255, 214, 92, 255), (170, 210, 255, 255)][k]
            for j in range(5):
                a = 2 * np.pi * j / 5 + k
                px, py = x + r * 1.05 * np.cos(a), y + r * 1.05 * np.sin(a)
                ds.ellipse([px - r + 3 * s, py - r + 5 * s, px + r + 3 * s, py + r + 5 * s], fill=(0, 0, 0, 60))
                d.ellipse([px - r - 4 * s, py - r - 4 * s, px + r + 4 * s, py + r + 4 * s], fill=white)
            for j in range(5):
                a = 2 * np.pi * j / 5 + k
                px, py = x + r * 1.05 * np.cos(a), y + r * 1.05 * np.sin(a)
                d.ellipse([px - r, py - r, px + r, py + r], fill=petal)
            d.ellipse([x - r * 0.7, y - r * 0.7, x + r * 0.7, y + r * 0.7], fill=(255, 236, 150, 255))
    elif kind == "balloons":
        cols = [(255, 128, 170, 255), (255, 214, 92, 255), (140, 200, 255, 255)]
        for k in range(3):
            r = 40 * s
            x, y = cx + (k - 1) * 66 * s, cy - (k % 2) * 46 * s
            ds.line([(x + 3 * s, y + r * 1.2 + 5 * s), (x - 8 * s + 3 * s, y + r * 3.2 + 5 * s)], fill=(0, 0, 0, 70), width=max(2, int(4 * s)))
            d.line([(x, y + r * 1.2), (x - 8 * s, y + r * 3.2)], fill=white, width=max(2, int(4 * s)))
            ds.ellipse([x - r + 3 * s, y - r * 1.2 + 5 * s, x + r + 3 * s, y + r * 1.2 + 5 * s], fill=(0, 0, 0, 80))
            d.ellipse([x - r - 4 * s, y - r * 1.2 - 4 * s, x + r + 4 * s, y + r * 1.2 + 4 * s], fill=white)
            d.ellipse([x - r, y - r * 1.2, x + r, y + r * 1.2], fill=cols[k])
            d.polygon([(x - 8 * s, y + r * 1.25 + 8 * s), (x + 8 * s, y + r * 1.25 + 8 * s), (x, y + r * 1.15)], fill=cols[k])
            d.ellipse([x - r * 0.55, y - r * 0.8, x - r * 0.2, y - r * 0.3], fill=(255, 255, 255, 170))
    elif kind == "confetti":
        cols = [(255, 128, 170, 255), (255, 214, 92, 255), (140, 200, 255, 255), (170, 230, 160, 255), white]
        for k in range(22):
            x, y = cx + rng.uniform(-170, 170) * s, cy + rng.uniform(-110, 110) * s
            c = cols[k % len(cols)]
            r = rng.uniform(7, 13) * s
            if k % 3 == 0:
                d.ellipse([x - r, y - r, x + r, y + r], fill=c)
            else:
                a = rng.uniform(0, np.pi)
                dx, dy = np.cos(a) * r * 1.4, np.sin(a) * r * 1.4
                ds.line([(x - dx + 2 * s, y - dy + 4 * s), (x + dx + 2 * s, y + dy + 4 * s)], fill=(0, 0, 0, 60), width=max(3, int(8 * s)))
                d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=c, width=max(3, int(8 * s)))
    elif kind == "snow":
        for k in range(5):
            r = rng.uniform(18, 34) * s
            x, y = cx + rng.uniform(-150, 150) * s, cy + rng.uniform(-90, 90) * s
            for j in range(3):
                a = np.pi * j / 3
                dx, dy = np.cos(a) * r, np.sin(a) * r
                ds.line([(x - dx + 2 * s, y - dy + 4 * s), (x + dx + 2 * s, y + dy + 4 * s)], fill=(0, 0, 0, 70), width=max(2, int(6 * s)))
                d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=white, width=max(2, int(6 * s)))
            d.ellipse([x - r * 0.25, y - r * 0.25, x + r * 0.25, y + r * 0.25], fill=white)
    elif kind == "bubbles":          # soap bubbles
        for k in range(5):
            r = rng.uniform(20, 46) * s
            x, y = cx + rng.uniform(-140, 140) * s, cy + rng.uniform(-90, 90) * s
            d.ellipse([x - r, y - r, x + r, y + r], fill=(200, 235, 255, 70), outline=(255, 255, 255, 230),
                      width=max(2, int(4 * s)))
            d.ellipse([x - r * 0.55, y - r * 0.6, x - r * 0.15, y - r * 0.25], fill=(255, 255, 255, 200))
    elif kind == "bubble":           # little speech bubble: 귀요미 / 히히 / 짱!
        word = word or str(rng.choice(["귀요미", "히히", "짱!", "최고!", "헤헤", "뿌잉", "사랑해"]))
        f = text.font(st.get("font_sticker", st["font_caption"]), int(64 * s))
        tw = d.textlength(word, font=f)
        bw, bh = tw + 70 * s, 110 * s
        x0, y0 = cx - bw / 2, cy - bh / 2
        tail_x = cx + (-1 if cx > W / 2 else 1) * bw * 0.25
        tail = [(tail_x - 18 * s, y0 + bh - 6 * s), (tail_x + 18 * s, y0 + bh - 6 * s), (tail_x - (cx - W / 2) * 0.06, y0 + bh + 40 * s)]
        ds.rounded_rectangle([x0 + 4 * s, y0 + 8 * s, x0 + bw + 4 * s, y0 + bh + 8 * s], radius=int(bh / 2), fill=(0, 0, 0, 80))
        d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=int(bh / 2), fill=white,
                            outline=pink, width=max(3, int(6 * s)))
        d.polygon(tail, fill=white)
        d.line([tail[0], tail[2], tail[1]], fill=pink, width=max(3, int(6 * s)))
        d.text((cx, cy + 2 * s), word, font=f, anchor="mm", fill=(255, 111, 156, 255))
    else:
        word = "ㅋㅋㅋ" if kind == "lol" else "!!"
        f = text.font(st.get("font_sticker", st["font_caption"]), int((96 if kind == "lol" else 120) * s))
        ang = rng.uniform(-12, 12)
        tmp = Image.new("RGBA", (int(520 * s), int(260 * s)), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.text((tmp.width / 2, tmp.height / 2), word, font=f, anchor="mm",
                fill=yellow if kind == "lol" else pink, stroke_width=max(3, int(9 * s)), stroke_fill=white)
        tmp = tmp.rotate(ang, expand=True, resample=Image.BICUBIC)
        sh.paste((0, 0, 0, 90), (int(cx - tmp.width / 2 + 4 * s), int(cy - tmp.height / 2 + 6 * s)), tmp)
        img.alpha_composite(tmp, (int(cx - tmp.width / 2), int(cy - tmp.height / 2)))
    sh = sh.filter(ImageFilter.GaussianBlur(max(2, int(4 * s))))
    out = Image.alpha_composite(sh, img)
    out.save(path)
    return path


def pop_frames(png, cx=None, cy=None):
    """Scaled copies of a full-frame overlay for a bouncy 'pop-in' (0.6 -> 1.12 -> 0.96 -> 1)."""
    im = Image.open(png).convert("RGBA")
    bb = im.getbbox()
    if not bb:
        return [png]
    if cx is None:
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    part = im.crop(bb)
    out = []
    for k, z in enumerate((0.55, 1.13, 0.95)):
        w, h = max(1, int(part.width * z)), max(1, int(part.height * z))
        p = part.resize((w, h), Image.BICUBIC)
        canvas = Image.new("RGBA", im.size, (0, 0, 0, 0))
        x = int(cx - (cx - bb[0]) * z)
        y = int(cy - (cy - bb[1]) * z)
        canvas.paste(p, (x, y), p)
        fp = png[:-4] + f"_pop{k}.png"
        canvas.save(fp)
        out.append(fp)
    return out + [png]
