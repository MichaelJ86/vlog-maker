"""Colour looks as 3D LUTs (.cube), made here in code so nothing big has to be downloaded.

A LUT does in one step what a colourist does by hand: a film-like tone curve (soft blacks,
gentle highlight roll-off), skin tones kept natural, loud colours tamed, and a light
split-tone (cool shadows, warm highlights). Each style names its look with the "lut" key.
"""
import os

import numpy as np

from .paths import WORK_DIR

VERSION = 1
N = 33


def _hsv(rgb):
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.zeros_like(mx)
    m = d > 1e-6
    rc = np.where(m, (mx - r) / np.maximum(d, 1e-6), 0)
    gc = np.where(m, (mx - g) / np.maximum(d, 1e-6), 0)
    bc = np.where(m, (mx - b) / np.maximum(d, 1e-6), 0)
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2 + rc - bc, 4 + gc - rc))
    h = np.where(m, (h / 6) % 1, 0)
    return h, s, mx


def _rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    out = np.stack([np.choose(i, [v, q, p, p, t, v]), np.choose(i, [t, v, v, q, p, p]),
                    np.choose(i, [p, p, t, v, v, q])], -1)
    return out


def _curve(x, contrast, lift, shoulder):
    """Filmic S-curve: contrast around the middle, lifted blacks, soft highlight roll-off."""
    y = 0.5 + (x - 0.5) * contrast
    y = np.clip(y, 0, None)
    # soft shoulder: compress everything above 0.8 towards `shoulder`
    hi = y > 0.78
    y = np.where(hi, 0.78 + (shoulder - 0.78) * np.tanh((y - 0.78) / max(1e-3, shoulder - 0.78)), y)
    return lift + (1 - lift) * np.clip(y, 0, 1)


LOOKS = {
    # 엄마취향: soft warm film, pastel, low contrast, creamy skin
    "soft_film": dict(contrast=0.94, lift=0.035, shoulder=0.965, sat=0.88, vib=0.10, warm=0.035,
                      split=(0.012, 0.018), green_to_olive=0.035, skin_keep=0.6, exposure=1.03),
    # 엄마취향 (걍밍경 feel): warm, softer contrast, lower saturation, like a film photo,
    # but kept brighter than the reference so a child's face never goes dark
    "warm_film": dict(contrast=0.92, lift=0.045, shoulder=0.955, sat=0.82, vib=0.06, warm=0.05,
                      split=(0.018, 0.024), green_to_olive=0.05, skin_keep=0.65, exposure=1.02),
    # 아들자랑: clean and bright, lively but natural colour
    "clean_bright": dict(contrast=1.04, lift=0.012, shoulder=0.985, sat=0.97, vib=0.16, warm=0.0,
                         split=(0.004, 0.008), green_to_olive=0.0, skin_keep=0.7, exposure=1.04),
    # 예능: punchy broadcast colour
    "punchy": dict(contrast=1.10, lift=0.01, shoulder=0.99, sat=1.08, vib=0.25, warm=0.008,
                   split=(0.0, 0.0), green_to_olive=0.0, skin_keep=0.7, exposure=1.03),
}


def build(name):
    p = LOOKS[name]
    g = np.linspace(0, 1, N, dtype=np.float64)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")          # .cube order: red changes fastest
    rgb = np.stack([r, gg, b], -1)
    rgb = np.clip(rgb * p["exposure"], 0, 1)
    rgb[..., 0] *= 1 + p["warm"]
    rgb[..., 2] *= 1 - p["warm"]
    rgb = np.clip(rgb, 0, 1)
    h, s, v = _hsv(rgb)
    skin = np.exp(-((((h - 0.07 + 0.5) % 1) - 0.5) / 0.05) ** 2)     # orange-ish hues
    # saturation: overall amount, vibrance lifts quiet colours, loud colours are tamed, skin kept
    s2 = s * p["sat"]
    s2 = s2 + p["vib"] * s * (1 - s) ** 2
    s2 = np.where(s2 > 0.7, 0.7 + (s2 - 0.7) * 0.6, s2)
    s2 = s2 * (1 - p["skin_keep"] * skin) + np.minimum(s, s2 * 1.02) * p["skin_keep"] * skin
    green = np.exp(-((((h - 0.30 + 0.5) % 1) - 0.5) / 0.07) ** 2)
    h2 = (h - p["green_to_olive"] * green) % 1
    rgb = _rgb(h2, np.clip(s2, 0, 1), v)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    tl = _curve(lum, p["contrast"], p["lift"], p["shoulder"])
    rgb = rgb * (tl / np.maximum(lum, 1e-4))[..., None]
    rgb = np.where(lum[..., None] < 1e-4, tl[..., None], rgb)
    sh, hi = p["split"]
    w_s = (1 - tl) ** 2
    w_h = tl ** 2
    rgb[..., 0] += -sh * w_s + hi * w_h
    rgb[..., 1] += 0.004 * sh * w_s
    rgb[..., 2] += sh * w_s - hi * w_h
    return np.clip(rgb, 0, 1)


def cube_path(name):
    d = os.path.join(WORK_DIR, "색감")
    p = os.path.join(d, f"{name}_v{VERSION}.cube")
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        lut = build(name).reshape(-1, 3)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="ascii") as f:
            f.write(f'TITLE "{name}"\nLUT_3D_SIZE {N}\n')
            f.write("\n".join(f"{a:.5f} {b:.5f} {c:.5f}" for a, b, c in lut))
            f.write("\n")
        os.replace(tmp, p)
    return p


def filter_for(name):
    """ffmpeg filter text for a look (path escaped for Windows drive letters)."""
    p = os.path.abspath(cube_path(name)).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return f"lut3d=file='{p}':interp=tetrahedral"
