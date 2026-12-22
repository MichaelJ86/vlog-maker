"""AI 편집자: Claude looks at every shot (a picture from the middle of it), what is said there,
what is heard (laughter, cheering...), the date / holiday and the shots around it, and writes
the captions (and, for 아들자랑, picks at most one effect) like a human editor would.

Every decision is logged with its reason in 작업/AI편집기록/ so the PC-only rules can later be
taught from them. Needs `pip install anthropic` and an API key (the app's 'AI 키' button saves it
in 작업/AI_키.txt, or set ANTHROPIC_API_KEY). Any failure -> the normal PC rules are used.
"""
import base64
import datetime as dt
import json
import os

from . import ffm, orient
from .paths import WORK_DIR

MODEL = "claude-opus-5-5"
KEY_FILE = os.path.join(WORK_DIR, "AI_키.txt")
LOG_DIR = os.path.join(WORK_DIR, "AI편집기록")


def get_key():
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if k:
        return k
    try:
        with open(KEY_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def save_key(key):
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(key.strip())


def available():
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(get_key())


def _frame_jpeg(clip, t, size=384):
    """One upright JPEG picture of the clip at t seconds (base64)."""
    w, h = clip.width, clip.height
    s = size / max(w, h)
    tw, th = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)
    raw = ffm.pipe(["-ss", f"{max(0.0, t):.2f}", "-i", clip.path, "-an", "-frames:v", "1", "-vf",
                    f"{orient.vf(clip)}scale={tw}:{th}", "-q:v", "5", "-f", "image2pipe",
                    "-vcodec", "mjpeg", "-"])
    return base64.standard_b64encode(raw).decode("ascii") if raw else None


_STYLE_GUIDE = {
    "family": """스타일: 엄마취향 (엄마가 아이를 바라보며 남기는 따뜻한 가족 브이로그).
- 자막은 엄마의 목소리예요. 아이에게 건네는 말("잘 자, 울 아들♥", "그렇게 좋아?ㅎㅎ", "신나게 달려~")이나
  괄호 속 엄마의 속마음("(표정만 봐도 알겠다..)")으로 써요.
- 날짜와 명절을 꼭 반영해요. 크리스마스 아침에 선물을 뜯는 아이면 "메리 크리스마스~♥", "산타 할아버지가 다녀가셨네~",
  "그렇게 좋니?ㅎㅎ" 같은 말이 맞아요. 이브 밤에 자는 아이면 "잘 자 울 아들, 산타 할아버지 오실 거야♥".
- 효과(effect)는 쓰지 않아요. 항상 "none".""",
    "son": """스타일: 아들자랑 (아들 인스타 릴스. 귀엽고 발랄하고 웃기게, 부모가 자랑하는 말투).
- 자막은 짧고 재치 있게. 상황과 정확히 맞을 때만.
- 효과는 장면에 딱 맞고 임팩트가 있을 때만, 한 장면에 하나만, 전체에서 3~4장면에 하나 정도까지만 써요.
  웃음소리가 실제로 들린 곳에만 웃음 효과, 정말 놀란 순간에만 놀람 효과, 옆으로 달려갈 때만 run, 그네·미끄럼틀처럼
  화면 전체가 휙 움직일 때만 wind.""",
    "variety": """스타일: 예능 (가족 일상을 한국 예능 프로그램처럼. 굵은 노란 자막, 상황 자막, 리액션).
- 자막은 예능 PD의 말투로 짧고 재치 있게: "(현장 초토화)", "웃음 참기 실패", "전원 집합", "오늘의 미션: 선물 개봉".
  실제로 보이고 들린 것에서만 소재를 찾아요. 출연자 이름이나 화면에 없는 사람은 지어내지 않아요.
- 효과는 웃음·놀람·환호가 실제로 있을 때만, 한 장면에 하나만.""",
}

_RULES = """당신은 한국 가족 브이로그의 전문 편집자예요. 아래 장면들(시간 순서, 각 장면 가운데 사진 1장)에 붙일 자막을 정해요.

반드시 지킬 것:
1. 화면에 실제로 보이는 것, 실제로 들린 말, 실제 날짜·시간에서만 근거를 찾아요. 확실하지 않으면 자막을 비워요("").
   자막이 없는 장면이 대부분이어도 괜찮아요. 억지로 붙인 자막은 없는 것보다 나빠요.
2. 말한 사람의 의도를 따라가요. 엄마가 "신나게 달려가봐~" 하고 아이가 뛰어가면 "신나게 달려~!"가 맞고,
   "잠깐 쉬어가기~"처럼 반대 분위기의 말은 틀려요.
3. 일반적인 좋은 말("평범한 하루가 제일 좋아", "선물보다 더 좋은 우리", "오늘 하루도 수고했어")을 상황과 상관없이 쓰지 않아요.
4. 보이지 않는 물건이나 장소를 지어내지 않아요(주차장을 "공원 산책"이라 하거나, 책 위를 걷는 아이를 "레고 장인"이라 하지 않기).
   장면 추정(scene)은 틀릴 수 있는 참고 정보일 뿐이고, 사진과 말이 우선이에요.
5. 시간대를 맞춰요. 오후 5시는 아직 '저녁'이라 하지 않아요. 밤 9시 이후 노는 아이에게 '하루 마무리' 말을 붙이지 않아요.
6. 앞뒤 장면의 흐름을 보고 같은 말을 반복하지 않아요. 한 날의 첫 장면에는 그날을 여는 말이 어울려요.
7. 자막은 15자 안팎, 핵심 단어 하나를 *별표*로 감싸요 (예: "신나게 *달려*~!").
8. 말소리는 기계 받아쓰기라 틀릴 수 있어요(특히 아이 말). 앞뒤 말과 화면에 비춰 말이 안 되면 무시하고, 그런 말로 자막을 만들지 않아요.
9. reason에는 왜 그렇게 정했는지(무엇을 보고/듣고) 한국어로 짧게 적어요. 자막을 비웠으면 왜 비웠는지 적어요.
"""

_EFFECTS = {
    "none": "효과 없음",
    "laugh": "웃음이 실제로 들림: ㅋㅋㅋ 등",
    "shock": "정말 놀란 순간: '헉!', '앗!'",
    "heart": "심쿵하게 귀여운 표정 클로즈업: 볼 발그레, 하트",
    "food": "먹는 장면: 냠냠",
    "sleepy": "졸리거나 자는 장면: Zzz",
    "sad": "속상하거나 우는 장면",
    "run": "아이가 화면을 가로질러 옆으로 달림: 쌩~ 속도선",
    "wind": "그네·미끄럼틀·썰매처럼 화면 전체가 휙 움직임: 휭~",
    "focus": "무언가에 집중: (집중 중..)",
    "want": "무언가 갖고 싶어함",
    "birthday": "생일 주인공",
    "gift": "선물 여는 순간: 짠!/우와!",
    "praise": "무언가 해냈을 때 칭찬",
    "silly": "엉뚱한 행동: ???",
    "shy": "부끄러워함",
    "love": "가족과 안거나 뽀뽀",
    "water": "물놀이",
    "winter": "눈·겨울 바깥",
}


def direct(segs, st, heard, holiday_fn, progress=None):
    """Ask Claude for each body shot's caption (and effect for 아들자랑). Sets g.caption /
    g.auto_caption / g.ai_effect. Returns a short note; raises on failure (caller falls back)."""
    import anthropic
    from . import scene, sound

    tone = st.get("moments_tone") if st.get("moments_tone") in ("son", "variety") else "family"
    shots = [(i, g) for i, g in enumerate(segs) if g.kind == "body" and g.layout in ("single", "split")]
    if not shots:
        return "장면 없음"
    content = [{"type": "text", "text": _RULES + "\n" + _STYLE_GUIDE[tone] +
                ("\n\n효과 목록 (effect 값):\n" + "\n".join(f"- {k}: {v}" for k, v in _EFFECTS.items())
                 if tone != "family" else "") + "\n\n장면 목록:"}]
    log_in = []
    for n, (i, g) in enumerate(shots):
        if progress:
            progress(0.3, f"AI 편집자가 볼 장면 준비 중 {n + 1}/{len(shots)}")
        c = g.clip
        a, b = g.start, g.start + g.src_len
        tm = c.time + dt.timedelta(seconds=a)
        hol = holiday_fn(tm.date())
        said = [x[2] for x in (heard or {}).get(c.path, []) if x[1] > a - 6 and x[0] < b + 3]
        said_in = [x[2] for x in (heard or {}).get(c.path, []) if x[1] > a and x[0] < b]
        try:
            pr = scene.shot_probs(c, a, b)
        except Exception:
            pr = {}
        top = sorted(((k, v) for k, v in pr.items() if not k.startswith("_")), key=lambda kv: -kv[1])[:3]
        snd = [name for name in ("laugh", "scream", "cheer", "clap", "cry")
               if sound.heard(c, name, a, b)]
        info = {"shot": n, "date": f"{tm:%Y-%m-%d (%a) %H:%M}", "holiday": hol or "",
                "length_sec": round(g.out_len, 1), "same_clip_as_previous": n > 0 and shots[n - 1][1].clip is c,
                "scene_guess": [f"{k} {v:.2f}" for k, v in top],
                "sounds_heard": snd, "speech_in_shot": said_in, "speech_around": said,
                "current_auto_caption": g.caption or ""}
        log_in.append(dict(info, clip=c.name, start=round(a, 2)))
        content.append({"type": "text", "text": json.dumps(info, ensure_ascii=False)})
        try:
            jpg = _frame_jpeg(c, (a + b) / 2)
        except Exception:
            jpg = None
        if jpg:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpg}})
    content.append({"type": "text", "text": "모든 장면(shot 번호)마다 하나씩 답해 주세요. current_auto_caption은 "
                    "기계가 붙인 자막이라 틀릴 수 있어요. 맞으면 그대로, 틀리면 고치거나 비우세요."})
    schema = {
        "type": "object",
        "properties": {"shots": {"type": "array", "items": {
            "type": "object",
            "properties": {"shot": {"type": "integer"}, "caption": {"type": "string"},
                           "effect": {"type": "string", "enum": list(_EFFECTS)},
                           "reason": {"type": "string"}},
            "required": ["shot", "caption", "effect", "reason"], "additionalProperties": False}}},
        "required": ["shots"], "additionalProperties": False}
    if progress:
        progress(0.32, "AI 편집자가 장면을 보고 자막을 고르는 중")
    client = anthropic.Anthropic(api_key=get_key())
    resp = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": content}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("AI 편집자가 이 요청을 거절했어요")
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)["shots"]
    by = {o["shot"]: o for o in out}
    used = 0
    for n, (i, g) in enumerate(shots):
        o = by.get(n)
        if not o:
            continue
        cap = (o.get("caption") or "").strip()
        g.caption = cap or None
        g.auto_caption = bool(cap)
        g.ai_effect = o.get("effect") if tone != "family" else "none"
        used += bool(cap)
    # the log: inputs, decisions and reasons -> later taught to the PC rules
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        rec = {"time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", "style": st.get("name", tone), "tone": tone,
               "model": MODEL, "shots": [dict(x, decision=by.get(x["shot"])) for x in log_in],
               "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}}
        with open(os.path.join(LOG_DIR, f"{dt.datetime.now():%Y%m%d_%H%M%S}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
    except Exception:
        pass
    return f"AI 편집자 자막 {used}개"


READY_VIDEOS, READY_SHOTS = 20, 300      # enough examples to teach the PC rules


def log_stats():
    """(videos, shots) logged so far by the AI editor."""
    try:
        files = [f for f in os.listdir(LOG_DIR) if f.endswith(".json")]
    except OSError:
        return 0, 0
    shots = 0
    for f in files:
        try:
            with open(os.path.join(LOG_DIR, f), encoding="utf-8") as fh:
                shots += len(json.load(fh).get("shots", []))
        except Exception:
            pass
    return len(files), shots


def ready_to_learn():
    v, s = log_stats()
    return v >= READY_VIDEOS and s >= READY_SHOTS
