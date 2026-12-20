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


def sfx_track(path, length, events):
    """Write a stereo wav of `length` seconds with ('shutter'|'pop', time) events."""
    n = int(length * SR) + 1
    out = np.zeros(n)
    lib = dict(shutter=_shutter(), pop=_pop())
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
    f1 = text.font(st["font_hand"], int(70 * s))
    f2 = text.font(st["font_body"], int(30 * s))
    ty = ph + border + bottom // 2 - int(14 * s)
    d.text((card.width // 2, ty), line1, font=f1, fill=(74, 62, 54, 255), anchor="mm")
    if line2:
        d.text((card.width // 2, ty + int(52 * s)), line2, font=f2, fill=(140, 124, 112, 255), anchor="mm")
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
