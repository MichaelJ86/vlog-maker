"""Style presets live as JSON files in the `styles` folder.

Copy `엄마취향.json`, rename it and change the numbers to make a new style;
it shows up in the app automatically.
"""
import json
import os

from .paths import BGM_DIR, STYLE_DIR  # noqa: F401

DEFAULTS = dict(
    name="기본", description="",
    grade="eq=saturation=1.0", grain=0, vignette=False, push_in=0.04,
    music="cozy", music_fallback="cozy", music_volume=0.6, duck_threshold=0.04,
    orig_volume=1.0, teaser_orig_volume=0.25, dissolve=0.4,
    intro_cuts=5, intro_cut_beats=2, title_beats=6, ending_beats=6, cut_beats=[4, 6, 8],
    target_ratio=0.4, min_length=40, max_length=240, max_length_many=300, slowmo=True, cookie=True,
    date_stamp=True, stamp_format="%Y. %m. %d",
    font_title="GowunBatang-Bold.ttf", font_body="GowunDodum-Regular.ttf",
    font_caption="GowunDodum-Regular.ttf", font_hand="Gaegu-Bold.ttf", font_stamp="GowunDodum-Regular.ttf",
    title_color="#ffffff", caption_color="#ffffff", accent="#ffd6a5", stamp_color="#ffb26b",
    default_title="우리의 하루", ending_text="오늘도 고마웠던 하루", ending_sub="thanks for watching",
    cookie_label="쿠키 영상",
)


ALIASES = {"주영취향": "엄마취향"}   # old names keep working


def list_styles():
    if not os.path.isdir(STYLE_DIR):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(STYLE_DIR)
                  if f.endswith(".json") and os.path.splitext(f)[0] not in ALIASES)


def load(name):
    name = ALIASES.get(name, name)
    path = name if name.endswith(".json") and os.path.exists(name) else os.path.join(STYLE_DIR, name + ".json")
    st = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            st.update({k: v for k, v in json.load(f).items() if not k.startswith("_")})
    else:
        raise FileNotFoundError(f"스타일을 찾을 수 없어요: {name} (있는 스타일: {', '.join(list_styles())})")
    if st.get("lut"):      # a film-like colour look (vlogmaker/look.py) replaces the simple grade
        try:
            from . import look
            st["grade"] = look.filter_for(st["lut"]) + (("," + st["grade_extra"]) if st.get("grade_extra") else "")
        except Exception:
            pass
    return st
