"""Draw the little preview pictures of every effect preset (assets/fx/<key>_<n>.jpg) that the
app shows when you point at an effect button. A drawn cartoon child is used (no real photos).
Run again after changing expr.PRESETS or the drawings:  python tools/make_fx_previews.py"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlogmaker import editor, expr, styles  # noqa: E402

W, H = 540, 960
FC = (200, 400, 140, 140)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fx")


def kid():
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    for y in range(H):      # soft room background
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(250 - 30 * t), int(236 - 20 * t), int(222 - 10 * t)))
    d.rectangle([0, int(H * 0.78), W, H], fill=(214, 190, 160))
    cx0 = FC[0] + FC[2] / 2
    d.rounded_rectangle([cx0 - 100, FC[1] + FC[3] + 10, cx0 + 100, FC[1] + FC[3] + 330], 60, fill=(140, 190, 235))  # body
    cx, cy, r = FC[0] + FC[2] / 2, FC[1] + FC[3] / 2, FC[2] / 2 + 8
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 222, 196))            # face
    d.chord([cx - r - 6, cy - r - 14, cx + r + 6, cy + r * 0.5], 180, 360, fill=(70, 50, 40))  # hair
    for ex in (-42, 42):
        d.ellipse([cx + ex * 0.65 - 8, cy + 4, cx + ex * 0.65 + 8, cy + 22], fill=(40, 30, 30))
    d.arc([cx - 24, cy + 18, cx + 24, cy + 52], 20, 160, fill=(150, 60, 60), width=5)
    return im


def render(move, st, wd):
    expr.PRESETS["_pv"] = ("", [move], None)
    clip = SimpleNamespace(effect="_pv", path="preview", name="preview", sound=None, metrics=None)
    g = SimpleNamespace(clip=clip, out_len=4.0, start=0.0, speed=1, punch=None, punch_kind=None,
                        scene=None, overlays=[], sfx=[], src_len=4.0)
    state = {"last": -9, "gap": 0, "used": {}, "size": (W, H), "dash_dir": "right", "dash_fc": FC}
    editor._express(g, 1, W, H, st, wd, np.random.default_rng(4), state)
    im = kid().convert("RGBA")
    for png, t0, t1, tag in g.overlays:
        if t1 - t0 < 0.06:
            continue          # the in-between frames of a pop-in
        if isinstance(tag, str) and tag.startswith("anim"):
            png = editor.ANIM.get(png, [png])[-1]
        ov = Image.open(png).convert("RGBA")
        if ov.size != (W, H):
            ov = ov.resize((W, H))
        im = Image.alpha_composite(im, ov)
    # the part around the head, where the effects are
    return im.convert("RGB").crop((20, 110, 480, 650)).resize((230, 270), Image.LANCZOS)


def main():
    st = styles.load("아들자랑")
    expr.face = lambda *a, **k: FC
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    with tempfile.TemporaryDirectory() as wd:
        for key, (label, moves, _) in list(expr.PRESETS.items()):
            if key in ("auto", "none", "_pv"):
                continue
            for n, mv in enumerate(moves):
                render(mv, st, wd).save(os.path.join(OUT, f"{key}_{n}.jpg"), quality=85)
            print(key, label, len(moves))
    expr.PRESETS.pop("_pv", None)


if __name__ == "__main__":
    main()
