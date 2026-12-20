"""Warm, vlog-style captions written automatically ("오늘은 *인형뽑기* 도전" style).

Nothing is sent anywhere: lines come from a phrase bank, picked from what the footage
tells us -- date (weekday, season, holidays), time of day, laughter, movement, how many
faces / how close, and (when auto subtitles ran) words people said.
`*word*` is drawn bigger in the accent colour.
"""
import datetime as dt
import os

import numpy as np

# lunar holidays (설날 / 추석 main day)
_LUNAR = {
    dt.date(2024, 2, 10): "설날", dt.date(2025, 1, 29): "설날", dt.date(2026, 2, 17): "설날",
    dt.date(2027, 2, 7): "설날", dt.date(2028, 1, 27): "설날", dt.date(2029, 2, 13): "설날",
    dt.date(2024, 9, 17): "추석", dt.date(2025, 10, 6): "추석", dt.date(2026, 9, 25): "추석",
    dt.date(2027, 9, 15): "추석", dt.date(2028, 10, 3): "추석", dt.date(2029, 9, 22): "추석",
}
_FIXED = {(1, 1): "새해", (2, 14): "발렌타인", (5, 5): "어린이날", (5, 8): "어버이날",
          (10, 31): "할로윈", (12, 24): "이브", (12, 25): "크리스마스", (12, 31): "연말"}

HOLIDAY = {
    "크리스마스": ["메리 *크리스마스*", "기다리고 기다리던 *크리스마스*", "올해도 *산타*가 다녀간 날",
               "반짝반짝 *크리스마스*", "선물보다 더 좋은 *우리*"],
    "이브": ["두근두근 *크리스마스 이브*", "산타 오기 *전날 밤*", "설레는 *이브*"],
    "연말": ["올해의 *마지막 날*", "고마웠어, *올해*", "한 해를 *마무리*하며"],
    "새해": ["새해 복 *많이* 받아요", "*새해* 첫날", "올해도 *잘 부탁해*"],
    "설날": ["오랜만에 다 모인 *설날*", "세배하고 *떡국* 먹는 날", "새해 복 *많이* 받으세요"],
    "추석": ["한가위만 *같아라*", "보름달처럼 *넉넉한* 하루", "온 가족이 모인 *추석*"],
    "어린이날": ["오늘은 *어린이날*!", "오늘만큼은 *네가 주인공*", "마음껏 *뛰어노는* 날"],
    "어버이날": ["감사한 마음 *가득*", "사랑해요 *엄마 아빠*"],
    "할로윈": ["*해피 할로윈*", "사탕 안 주면 *장난칠 거야*"],
    "발렌타인": ["달콤한 *하루*", "*사랑*이 가득한 날"],
}

TIME = {   # opening line of a day, by time of day
    "dawn": ["*새벽* 공기", "조용한 *새벽*"],
    "morning": ["좋은 *아침*", "햇살 가득한 *아침*", "일어나자마자 *신난* 아침", "느긋한 *아침* 시간"],
    "noon": ["한낮의 *기록*", "나른한 *오후*", "오후의 *소소한* 행복"],
    "evening": ["노을 지는 *저녁*", "하루를 *마무리*하는 저녁", "저녁 먹고 *한숨 돌리기*"],
    "night": ["오늘 밤도 *포근하게*", "잠들기 전 *마지막 놀이*", "깊어가는 *밤*"],
}
WEEKEND = ["기다리던 *주말*", "늦잠 자도 되는 *주말*", "주말은 *가족*이랑"]
WEEKDAY = {0: ["월요일도 *힘내자*"], 4: ["불금엔 *우리끼리*"]}
SEASON = {
    "spring": ["따뜻한 *봄날*", "봄바람 *살랑*"],
    "summer": ["뜨거운 *여름날*", "여름엔 역시 *신나게*"],
    "autumn": ["선선한 *가을*", "가을 냄새 *솔솔*"],
    "winter": ["추워도 *마음은 따뜻*", "포근한 *겨울날*"],
}
MOOD = {
    "laugh": ["웃음이 *끊이지 않던* 순간", "이 웃음 *평생 간직*할래", "빵 터진 *우리*", "웃음소리 *가득*",
              "이 표정 *못 잃어*"],
    "action": ["에너지 *폭발*", "잠시도 *가만히* 있질 않아", "오늘도 *전력질주*", "신나서 *어쩔 줄 몰라*",
               "체력은 *무한대*"],
    "crowd": ["*다 같이* 모인 시간", "북적북적 *우리 가족*", "모두 함께라 *더 좋아*", "북적북적 *즐거운* 시간"],
    "closeup": ["오늘의 *주인공*", "이 얼굴 *기억해*", "*심쿵* 주의", "언제 이렇게 *컸지*"],
    "calm": ["*소소하지만* 확실한 행복", "아무것도 아닌데 *좋은* 날", "*평범한* 하루가 제일 좋아",
             "이런 시간이 *오래* 기억에 남겠지", "천천히, *우리답게*", "오늘도 *별일 없이* 행복"],
    "night_calm": ["오늘 하루도 *수고했어*", "*포근한* 밤", "꿈나라 가기 *직전*"],
}
# inner-monologue lines, the way the reference vlogs talk to themselves ("..", "~", "♥", (속마음))
_MONO = {
    "laugh": ["(웃음 참기 *실패*)", "이게 왜 이렇게 *웃기지*..ㅋㅋ", "아 진짜 *못 살아*~", "(배꼽 *빠짐 주의*)",
              "다들 *빵 터진* 순간..", "이 소리 *너무 좋아*♥", "웃음 소리에 *행복* 충전 완료~"],
    "action": ["(체력이 *어디서 나오는 거야*..)", "잠깐만, *같이 가*~", "쉴 틈이 *없다 없어*..",
               "신났다 *신났어*~", "(엄마는 이미 *방전*..)", "오늘 *에너지* 무슨 일이야.."],
    "crowd": ["다 같이 있으니까 *시끌벅적*~", "이렇게 모이는 게 *얼마 만이야*..", "(사람 냄새 *가득*♥)",
              "북적북적한 게 *좋다*..", "역시 *가족*이 최고야♥"],
    "closeup": ["(이 표정 *저장*..)", "언제 이렇게 *다 컸어*..", "보고 또 봐도 *좋아*♥", "이 얼굴 *너무 귀엽잖아*..",
                "(카메라 *의식 중*ㅋㅋ)", "눈에 *꼭꼭* 담아둘래.."],
    "calm": ["(이런 게 *행복*이지..)", "별거 아닌데 *괜히 좋다*~", "오늘 공기가 *참 좋다*..", "잠깐 *쉬어가기*~",
             "천천히 *흘러가는* 시간..", "(마음이 *몽글몽글*♥)", "이 순간이 *오래* 기억나겠지..",
             "아무 생각 없이 *멍*~", "소소하게, *우리답게*♥"],
    "night_calm": ["(오늘도 *무사히* 끝..)", "하루가 *벌써* 다 갔네..", "포근하게 *꿈나라*로~", "(오늘도 *고마워*♥)"],
}
for _k, _v in _MONO.items():
    MOOD[_k] = MOOD[_k] + _v
TIME["morning"] += ["(아침부터 *분주분주*..)", "오늘도 *좋은 하루* 시작~"]
TIME["noon"] += ["점심 먹고 *나른나른*..", "(오후엔 *뭐 하지*~)"]
TIME["evening"] += ["(벌써 *저녁*이라니..)", "하늘 색이 *너무 예뻐*♥"]
TIME["night"] += ["(오늘의 *마지막* 기록..)", "밤이 *깊어가는* 중~"]
TIME["dawn"] += ["(다들 *자는 시간*..)"]

# big reaction words that pop in at a laugh / cheer (1-3 a minute, like the reference vlogs)
EMPH = {"family": ["ㅋㅋㅋㅋㅋ", "빵-!", "대박", "꺄르르", "ㅋㅋㅋ 아 진짜", "와아-!", "심쿵", "(빵 터짐)"],
        "son": ["ㅋㅋㅋㅋㅋ", "꺄르르", "빵-!", "귀여워!!", "와아-!"]}


# 아들자랑: cute / funny / proud-parent tone
SON_MOOD = {
    "laugh": ["웃음 *자동재생* 중", "이 웃음 *실화*냐", "우리 집 *개그맨*", "빵 터짐 *주의*", "웃음소리 *1등*"],
    "action": ["에너지 *200%*", "*출동*!", "멈추지 않는 *귀요미*", "오늘도 *풀파워*", "체력 *무한 충전*"],
    "closeup": ["귀여움 *주의*", "*심쿵* 3초 전", "이 볼살 *실화*?", "표정 *부자*", "*킹*받게 귀여워",
                "얼굴에 *귀여움* 묻었어"],
    "crowd": ["*인기* 폭발", "모두의 *아이돌*", "가족들 *시선 집중*"],
    "calm": ["오늘도 *귀여움* 업데이트", "우리 집 *보물* 1호", "*존재*가 귀여움", "보고만 있어도 *흐뭇*",
             "사랑 *듬뿍* 받는 중", "이 구역 *귀요미*", "오늘의 *주인공*"],
    "night_calm": ["꿈나라 *출발* 3초 전", "졸려도 *귀여움*", "자기 싫은 *밤*"],
}
SON_TIME = {
    "dawn": ["벌써 *기상*?!"],
    "morning": ["*기상*! 오늘도 귀여움 출근", "굿모닝 *귀요미*", "아침부터 *신남*"],
    "noon": ["오후의 *개구쟁이*", "낮잠은 *거부*합니다"],
    "evening": ["저녁에도 *쌩쌩*", "저녁 먹고 *2차 놀이*"],
    "night": ["자기 싫은 *밤*", "밤에도 *귀여움* 풀가동"],
}

WORDS = [   # (words heard, line)
    (("맛있", "냠냠", "먹자", "먹어"), ["한 입 먹고 *감탄*", "*먹방* 타임", "맛있는 건 *같이* 먹어야 제맛"]),
    (("선물", "열어"), ["두근두근 *선물* 개봉", "뭐가 들었을까 *두근두근*"]),
    (("생일", "축하"), ["*축하*해!", "생일 *축하*해, 사랑해"]),
    (("케이크", "촛불"), ["*후~* 소원 빌기", "달콤한 *케이크* 타임"]),
    (("눈사람", "눈 온다", "눈이 와", "눈싸움"), ["하얀 *눈*이 왔어요"]),
    (("뽑", "인형"), ["오늘은 *인형뽑기* 도전", "한 번만 *더*!"]),
    (("사랑해",), ["*사랑해*, 오늘도"]),
    (("멋있", "멋지", "대박", "우와"), ["*우와* 소리가 절로", "이건 *대박*이야"]),
    (("고마워", "감사"), ["*고마운* 마음 가득"]),
]


def holiday(d):
    if d in _LUNAR:
        return _LUNAR[d]
    for k in (-1, 1):            # the days around 설날 / 추석 too
        if d + dt.timedelta(days=k) in _LUNAR:
            return _LUNAR[d + dt.timedelta(days=k)]
    return _FIXED.get((d.month, d.day))


def _tod(h):
    return ("dawn" if h < 6 else "morning" if h < 11 else "noon" if h < 17 else
            "evening" if h < 20 else "night")


def _season(m):
    return "spring" if m in (3, 4, 5) else "summer" if m in (6, 7, 8) else \
        "autumn" if m in (9, 10, 11) else "winter"


def _window(c, key, s, e, step):
    m = c.metrics.get(key) if c.metrics else None
    if m is None or not len(m):
        return None
    i0, i1 = int(s / step), max(int(s / step) + 1, int(e / step))
    return m[i0:i1] if i0 < len(m) else None


def add(segs, rng, step, heard=None, every=16.0, tone="family"):
    """Give some body shots a caption. `heard`: {clip path: [(start, end, text)]}."""
    mood_bank = SON_MOOD if tone == "son" else MOOD
    time_bank = SON_TIME if tone == "son" else TIME
    used_lines = set()
    out = 0

    def pick(cands):
        free = [x for x in cands if x not in used_lines]
        if not free:
            return None
        x = free[int(rng.integers(len(free)))]
        used_lines.add(x)
        return x

    body = [g for g in segs if g.kind == "body"]
    total = sum(g.out_len for g in body)
    want = max(2, int(total / every))
    if tone == "son":         # reels: the very first shot gets a line too
        every = max(3.0, every)
    last_t, t = -99.0, 0.0
    seen_day = set()
    for g in segs:
        t0 = t
        t += g.out_len
        if g.kind != "body" or g.caption or g.layout not in ("single", "split"):
            if g.kind == "body":
                seen_day.add(g.clip.time.date())
            continue
        if g.out_len < 1.8 or out >= want * 1.3:
            continue
        c = g.clip
        d = c.time.date()
        if any(os.path.basename(o[0]).startswith("auto_") for o in g.overlays):
            continue          # people are talking here: their words are already on screen
        line = None
        new_day = d not in seen_day
        seen_day.add(d)
        if new_day:
            hol = holiday(d)
            if hol and hol in HOLIDAY:
                line = pick(HOLIDAY[hol])
            elif d.weekday() >= 5 and rng.random() < 0.5:
                line = pick(WEEKEND)
            elif d.weekday() in WEEKDAY and rng.random() < 0.4:
                line = pick(WEEKDAY[d.weekday()])
            if not line:
                line = pick(time_bank[_tod(c.time.hour)] +
                            ([] if tone == "son" else SEASON[_season(c.time.month)]))
        elif t0 - last_t >= every * 0.8:
            said = " ".join(x[2] for x in (heard or {}).get(c.path, [])
                            if x[1] > g.start and x[0] < g.start + g.src_len)
            for words, lines in WORDS:
                if said and any(w in said for w in words):
                    line = pick(lines)
                    if line:
                        break
            if not line:
                loud = _window(c, "loud", g.start, g.start + g.src_len, step)
                mot = _window(c, "motion", g.start, g.start + g.src_len, step)
                base = float(np.median(c.metrics["loud"])) if c.metrics and len(c.metrics.get("loud", [])) else 0
                faces = c.faces or [0, 0]
                night = c.time.hour >= 20 or c.time.hour < 5
                if loud is not None and len(loud) and float(loud.max()) > base + 12:
                    kind = "laugh"
                elif mot is not None and len(mot) and float(np.mean(mot)) > 9:
                    kind = "action"
                elif faces[0] >= 2.5:
                    kind = "crowd"
                elif faces[1] >= 0.22:
                    kind = "closeup"
                else:
                    kind = "night_calm" if night else "calm"
                line = pick(mood_bank[kind]) or pick(mood_bank["calm"])
        if line:
            g.caption = line
            g.auto_caption = True
            last_t = t0
            out += 1
    return out
