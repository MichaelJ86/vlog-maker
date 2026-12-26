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
               "반짝반짝 *크리스마스*"],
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
    "morning": ["좋은 *아침*", "느긋한 *아침* 시간"],
    "noon": ["한낮의 *기록*", "나른한 *오후*", "오후의 *소소한* 행복"],
    "evening": ["하루를 *마무리*하는 저녁", "오늘의 *저녁* 기록"],
    "night": ["오늘 밤도 *포근하게*", "깊어가는 *밤*"],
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
               "신났다 *신났어*~", "오늘 *에너지* 무슨 일이야.."],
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
TIME["evening"] += ["(벌써 *저녁*이라니..)"]
TIME["night"] += ["(오늘의 *마지막* 기록..)", "밤이 *깊어가는* 중~"]
TIME["dawn"] += ["(다들 *자는 시간*..)"]

# big reaction words that pop in at a laugh / cheer (1-3 a minute, like the reference vlogs)
# only used where laughter / cheering is really heard (sound.py)
EMPH = {"laugh_family": ["ㅋㅋㅋㅋㅋ", "꺄르르", "ㅋㅋㅋ 아 진짜", "(빵 터짐)"],
        "laugh_son": ["ㅋㅋㅋㅋㅋ", "꺄르르"],
        "cheer": ["와아-!", "짝짝짝"]}


# 엄마취향: what mom would say about / to her child in that moment (not general sayings).
# Used before SCENE for the family tone; a question is the safe form when we are less sure.
MOM_SCENE = {
    "sleeping": ["잘 자, 울 아들♥", "(오늘도 고마워, *잘 자*..)", "새근새근.. *꿈나라*로~"],
    "nap": ["(낮잠 *꿀잠* 중..)", "잘 자고 *일어나*~"],
    "gifts": ["그렇게 *좋아*?ㅎㅎ", "(표정만 봐도 *알겠다*..)", "뭐가 들었을까~?"],
    "christmas": ["*메리 크리스마스*~♥"],
    "toys": ["뭐 하고 *노는 거야*~?", "(혼자서도 *잘 노네*..)"],
    "park": ["바깥 공기 *좋다*~", "(같이 걸으니까 *좋다*..)"],
    "meal": ["맛있어~?", "*냠냠* 잘 먹네~", "(잘 먹는 모습 *제일 예뻐*..)"],
    "dessert": ["맛있어~?", "(한 입만 *줄래*..?)"],
    "book": ["(집중하는 얼굴 *너무 귀여워*..)", "뭐 읽어~?"],
    "drawing": ["뭘 *그리는* 거야~?", "(오늘의 *작품*..♥)"],
    "tv": ["(완전 *집중* 모드..)"],
    "car": ["어디 *가볼까*~?"],
    "bath": ["목욕하고 *뽀송뽀송*~"],
    "crying": ["(괜찮아, *토닥토닥*..)", "많이 *속상했구나*.."],
    "cake": ["케이크 앞에 *모두 모여*~"],
}
# holiday x scene: the day changes what mom would say
MOM_HOLIDAY_SCENE = {
    ("이브", "sleeping"): ["잘 자 울 아들, *산타 할아버지* 오실 거야♥", "(내일 아침이 *기다려지네*..)"],
    ("크리스마스", "gifts"): ["*메리 크리스마스*~♥", "*산타 할아버지*가 다녀가셨네~", "그렇게 *좋니*?ㅎㅎ"],
    ("크리스마스", "sleeping"): ["메리 크리스마스, *잘 자*♥"],
    ("크리스마스", "christmas"): ["*메리 크리스마스*~♥"],
    ("크리스마스", "cake"): ["*메리 크리스마스*~♥", "케이크 앞에 *모두 모여*~"],
    ("이브", "christmas"): ["내일은 *크리스마스*~♥"],
    ("새해", "sleeping"): ["새해에도 *건강하게* 자라렴♥"],
}
MOM_HOLIDAY = {   # day opener on a holiday, mom's voice
    "크리스마스": ["*메리 크리스마스*~♥", "기다리던 *크리스마스* 아침"],
    "이브": ["*크리스마스 이브*♥", "내일은 *크리스마스*~"],
    "연말": ["올해도 *고마웠어*♥"],
    "새해": ["새해 복 *많이* 받자♥"],
    "설날": ["오랜만에 다 모인 *설날*"],
    "추석": ["온 가족이 모인 *추석*"],
    "어린이날": ["오늘은 *네가 주인공*♥"],
}
# what mom (or someone) says on the clip -> a line that follows what was said
SAID = [   # checked in this order; taken from a real editor's choices on the owner's videos
    (("멈춰", "멈춰라", "스톱"), ["(앗, *멈춰*!)"]),
    (("달려봐", "달려가", "달려라", "뛰어가", "뛰어봐", "뛰어라"), ["신나게 *달려*~!"]),
    (("치는 척", "하는 척"), ["멋지게 *하는 척*!"]),
    (("축하합니다", "축하합니당"), ["다 같이 *축하* 노래~"]),
    (("착한 일",), ["*착한 일* 많이 했나 봐~"]),
    (("최고",), ["*최고*!"]),
    (("이게 뭔데", "이게 뭐야", "뭐지"), ["(이번엔 *뭘까*?)"]),
    (("슬퍼", "속상", "서운"), ["(조금 *서운*했구나..)"]),
    (("힘이 약", "약해"), ["(힘이 *약해*..)"]),
    (("조심",), ["*조심조심*~"]),
    (("잘 자", "잘자", "자자"), ["잘 자, 울 아들♥"]),
    (("메리", "크리스마스"), ["*메리 크리스마스*~♥"]),
    (("좋아?", "좋겠다", "좋아", "신나"), ["그렇게 *좋아*?ㅎㅎ"]),
    (("맛있", "냠냠"), ["맛있어~?", "*냠냠*~"]),
    (("사랑해",), ["*사랑해*♥"]),
    (("생일",), ["생일 *축하*해♥"]),
    (("선물",), ["무슨 *선물*일까~?"]),
    (("인형뽑기", "뽑혀", "뽑았", "뽑아줘", "뽑을래"), ["오늘은 *인형뽑기* 도전"]),
    (("우와", "대박", "멋있", "멋지"), ["*우와*~!"]),
    (("고마워",), ["*고마워*♥"]),
]


# what is happening in the shot (vlogmaker/scene.py) -> lines that fit it
SCENE = {
    "birthday": ["생일 *축하*해♥", "오늘의 주인공은 *너*야", "(소원은 *비밀*..)", "태어나줘서 *고마워*♥",
                 "한 살 더 *먹었네*~"],
    "cake": ["달콤한 *케이크* 타임", "케이크 앞에 *모두 모여*"],
    "christmas": ["산타 할아버지 *다녀가셨나*?", "크리스마스 *분위기* 가득~"],
    "gifts": ["두근두근 *선물* 개봉", "뭐가 들었을까 *두근두근*", "선물 받고 *신난* 얼굴",
              "언박싱 *타임*~"],
    "meal": ["오늘의 *메뉴*는~", "한 입 먹고 *감탄*", "(잘 먹는 모습 *제일 예뻐*..)", "냠냠 *맛있게* 먹자",
             ],
    "restaurant": ["오늘은 *외식* 하는 날", "맛집 *도착*~", "(배부르게 *먹자*..)"],
    "cafe": ["달달한 *카페* 타임", "디저트는 *못 참지*~"],
    "dessert": ["달콤한 *간식* 타임", "간식 앞에선 *눈이 반짝*", "(한 입만 *줄래*..?)"],
    "cooking": ["꼬마 *셰프* 등장", "(주방이 *난리*지만 행복..)", "오늘은 *요리* 시간~"],
    "playground": ["놀이터 *접수* 완료", "오늘도 *신나게* 놀자~"],
    "kids_cafe": ["키즈카페 *출동*!", "(오늘 체력 *다 쓰고 가자*..)", "땀 *뻘뻘* 놀이 시간"],
    "park": ["공원 *산책*~", "(바람이 *참 좋다*..)", "초록초록 *힐링*", "뛰어노는 게 *제일 좋아*"],
    "beach": ["바다 *도착*!", "(파도 소리 *힐링*..)"],
    "pool": ["물놀이 *최고*!", "첨벙첨벙 *신난다*~", "(물 만난 *물고기*..)"],
    "snow": ["하얀 *눈*이 왔어요", "(손 시려도 *행복*..)"],
    "car": ["어디 가는 *길*~", "(차 타면 *꿀잠* 예약..)", "드라이브 *출발*!"],
    "bath": ["목욕 *시간*~", "(뽀송뽀송 *해지는 중*..)"],
    "sleeping": ["(천사가 *따로 없네*..)", "꿈나라 *여행* 중", "쌔근쌔근 *꿀잠*♥", "(자는 모습 *제일 예뻐*..)"],
    "arcade": ["오락실 *출동*!", "(집중력 *최고치*..)"],
    "toy_store": ["장난감 가게 *입성*", "(눈이 *휘둥그레*..)", "고르는 데 *한참*~", "뭐 *살까* 고민 중"],
    "toys": ["장난감 *삼매경*", "(혼자서도 *잘 놀아요*..)", "오늘의 *놀이*는~"],
    "drawing": ["꼬마 *화가* 등장", "(뭘 그리는 *걸까*..?)", "오늘의 *작품*~"],
    "book": ["책 읽는 *시간*", "(집중하는 얼굴 *너무 귀여워*..)", "오늘도 *한 뼘* 자라는 중"],
    "zoo": ["동물 *친구들* 만나러~", "(눈을 *못 떼네*..)", "우와 *신기하다*!"],
    "amusement": ["놀이공원 *출동*!", "(심장이 *두근두근*..)", "꺄~ *신난다*"],
    "bike": ["씽씽 *달려라*~", "(어느새 *혼자서도* 잘 타네..)", "바람을 *가르며*"],
    "dance": ["흥 *폭발* 댄스타임", "(이 춤 *저장*..ㅋㅋ)", "리듬 타는 *중*~"],
    "sports": ["에너지 *발산* 중", "(운동 신경 *누구 닮았지*..?)", "열정 *가득*~"],
    "music": ["꼬마 *연주자*", "(오늘의 *공연*..♥)"],
    "tv": ["(완전 *집중* 모드..)", "잠깐 *쉬어가기*~"],
    "hiking": ["숲 *산책*~", "(공기가 *너무 좋다*..)", "한 걸음씩 *영차영차*"],
    "travel": ["여행 *출발*!", "(설레는 *여행길*..)", "새로운 곳 *도착*~"],
    "shopping": ["오늘은 *쇼핑* 데이", "(장바구니 *가득*..)"],
    "school": ["꼬마 *학생* 등장", "(친구들이랑 *즐거운 시간*..)"],
    "night_view": ["반짝이는 *밤*", "(야경이 *너무 예쁘다*..)"],
}
# a day's opening line when the whole day is clearly about one thing
SCENE_DAY = {"birthday": ["오늘은 *생일 파티*!", "기다리고 기다리던 *생일*", "세상에서 제일 *특별한 날*♥"],
             "beach": ["오늘은 *바다*로!"], "pool": ["오늘은 *물놀이* 하는 날"], "amusement": ["오늘은 *놀이공원* 가는 날"],
             "zoo": ["오늘은 *동물원* 나들이"], "travel": ["*여행* 첫날"], "kids_cafe": ["오늘은 *키즈카페* 가는 날"],
             "snow": ["*눈* 오는 날"], "hiking": ["오늘은 *숲* 나들이"]}
# stickers and speech-bubble words that suit the scene (아들자랑)
SCENE_STICKERS = {
    "birthday": (["balloons", "confetti", "hearts", "bubble"], ["축하해!", "생일 축하♥", "후~", "짝짝짝"]),
    "cake": (["confetti", "sparkles", "bubble"], ["후~", "짝짝짝", "달콤해"]),
    "christmas": (["snow", "sparkles", "bubble"], ["메리 크리스마스", "산타 짱!", "반짝반짝"]),
    "gifts": (["sparkles", "confetti", "bubble"], ["두근두근", "우와!", "뭐지 뭐지?"]),
    "meal": (["hearts", "bubble"], ["냠냠", "맛있다!", "한 입 더!"]),
    "restaurant": (["hearts", "bubble"], ["냠냠", "맛있다!"]),
    "cafe": (["hearts", "bubble"], ["달달해", "냠냠"]),
    "dessert": (["hearts", "sparkles", "bubble"], ["냠냠", "달콤해", "한 입만!"]),
    "cooking": (["sparkles", "bubble"], ["요리왕!", "조물조물"]),
    "sleeping": (["sparkles", "bubble"], ["쿨쿨", "zzz", "새근새근"]),
    "bath": (["bubbles", "bubble"], ["첨벙!", "뽀송뽀송"]),
    "pool": (["bubbles", "bubble"], ["첨벙!", "시원해!"]),
    "beach": (["bubbles", "notes", "bubble"], ["바다다!", "시원해!"]),
    "snow": (["snow", "bubble"], ["차가워!", "눈이다!"]),
    "playground": (["notes", "flowers", "bubble"], ["슝~", "신난다!"]),
    "kids_cafe": (["notes", "sparkles", "bubble"], ["출동!", "신난다!"]),
    "park": (["flowers", "notes", "bubble"], ["룰루~", "신난다!"]),
    "bike": (["notes", "bubble"], ["씽씽~", "출발!"]),
    "sports": (["sparkles", "bubble"], ["슛!", "영차!", "파이팅!"]),
    "amusement": (["notes", "confetti", "bubble"], ["꺄~", "신난다!"]),
    "zoo": (["flowers", "bubble"], ["우와!", "안녕~"]),
    "dance": (["notes", "sparkles"], None),
    "music": (["notes"], None),
    "arcade": (["sparkles", "bubble"], ["제발~", "두근두근", "할 수 있어!"]),
    "toy_store": (["sparkles", "bubble"], ["갖고 싶다!", "우와!", "이거 살래!"]),
    "toys": (["sparkles", "notes", "bubble"], ["놀이 중", "집중!"]),
    "drawing": (["flowers", "bubble"], ["작품 완성!", "쓱쓱"]),
    "book": (["sparkles", "bubble"], ["집중!", "음~"]),
    "car": (["notes", "bubble"], ["부릉부릉", "출발!"]),
    "travel": (["notes", "sparkles", "bubble"], ["출발!", "설렌다~"]),
}
# big reaction words by scene (엄마취향)
SCENE_EMPH = {"birthday": ["축하해!!", "생일 축하♥", "짝짝짝"], "cake": ["짝짝짝", "후~!"],
              "meal": ["냠냠", "꿀맛"], "dessert": ["냠냠", "꿀맛"], "gifts": ["우와-!", "대박"],
              "arcade": ["앗!", "우와!"], "claw_machine": ["제발..!", "아깝다!"], "pool": ["첨벙!"], "snow": ["차가워!"],
              "playground": ["슝-!"], "amusement": ["꺄-!"], "dance": ["흥 폭발", "춤신춤왕"]}


GROUP_STICKERS = {
    "party": SCENE_STICKERS["birthday"], "food": SCENE_STICKERS["meal"], "sweet": SCENE_STICKERS["dessert"],
    "water": SCENE_STICKERS["pool"], "snow": SCENE_STICKERS["snow"], "outdoor": SCENE_STICKERS["park"],
    "active": SCENE_STICKERS["sports"], "calm": (["sparkles", "flowers"], None), "sleep": SCENE_STICKERS["sleeping"],
    "animal": (["hearts", "flowers", "bubble"], ["안녕~", "귀여워!", "우와!"]), "ride": SCENE_STICKERS["car"],
    "sparkle": (["sparkles", "hearts"], None), "music": SCENE_STICKERS["music"], "sad": (["hearts"], ["토닥토닥", "괜찮아"]),
}
from .scene_more import MORE as _MORE  # noqa: E402
for _k, (_prompts, _lines, _grp) in _MORE.items():
    SCENE.setdefault(_k, _lines)
    SCENE_STICKERS.setdefault(_k, GROUP_STICKERS.get(_grp, GROUP_STICKERS["sparkle"]))
SCENE_EMPH.update({"pizza": ["냠냠", "꿀맛"], "chicken": ["냠냠", "꿀맛"], "noodles": ["후루룩", "꿀맛"],
                   "ice_cream": ["냠냠", "달콤♥"], "fireworks": ["펑-!", "우와-!"], "sprinkler": ["첨벙!", "꺄-!"],
                   "trampoline": ["점프-!", "슝-!"], "bed_jumping": ["점프-!", "꺄르르"], "soccer": ["슛-!", "골인!"],
                   "dog": ["멍멍!", "귀여워!"], "cat": ["냥!", "심쿵"], "sledding": ["슝-!", "꺄-!"],
                   "kiss": ["쪽♥"], "hug": ["꼬옥♥"], "graduation": ["축하해!!", "짝짝짝"], "wedding": ["축하해요!!"]})
NO_LAUGH = {"crying", "hospital", "sleeping", "nap"}     # never pop "ㅋㅋㅋ" here
_ACTIVE_SCENES = {"sports", "soccer", "basketball", "taekwondo", "trampoline", "bed_jumping", "climbing", "bike",
                  "playground", "kids_cafe", "amusement", "sledding", "ski", "dance", "sports_day", "park", "kite",
                  "swing", "slide", "outdoor_gym"}


def scene_of(g, holiday_name=None):
    """Scene key for a shot (None when unsure); birthday-cake shots on a holiday become 'cake'."""
    try:
        from . import scene
        lab = scene.label(g.clip, g.start, g.start + g.src_len)
    except Exception:
        return None
    # stickers and effects follow this too: only a scene the picture clearly shows
    if lab not in ("cake", "birthday") and _strict_scene(g)[0] != lab:
        return None
    if lab == "birthday" and (holiday_name in ("크리스마스", "이브", "설날", "추석", "새해", "연말")
                              or not _birthday_heard(g)):
        lab = "cake"
    return lab


# 아들자랑: cute / funny / proud-parent tone
SON_MOOD = {   # each kind is only used with evidence (see add())
    "laugh": ["웃음 *자동재생* 중", "빵 터짐 *주의*", "꺄르르 *웃음 폭탄*"],
    "action": ["오늘도 *전력질주*", "에너지 *200%*", "멈추지 않는 *귀요미*"],
    "closeup": ["귀여움 *주의*", "*심쿵* 3초 전", "이 볼살 *실화*?", "얼굴에 *귀여움* 묻었어"],
    "crowd": ["가족들 *시선 집중*", "모두의 *아이돌*"],
}
SON_TIME = {
    "dawn": ["벌써 *기상*?!"],
    "morning": ["굿모닝 *귀요미*", "오늘도 *귀여움* 출근"],
    "noon": ["오후의 *기록*", "오늘 오후는 *뭐 하지*?"],
    "evening": ["오늘의 *저녁* 기록"],
    "night": ["오늘의 *밤* 기록"],
}

# 예능: variety-show subtitle voice (evidence only, like 아들자랑)
VAR_MOOD = {
    "laugh": ["(현장 *초토화*)", "웃음 *참기 실패*", "(빵 *터짐*)"],
    "action": ["*전력질주* 시작", "(에너지 *폭발*)", "멈출 생각 *1도 없음*"],
    "closeup": ["*클로즈업* 들어갑니다", "(이 표정 *무엇*?)"],
    "crowd": ["*전원 집합*", "(오늘의 *출연진*)"],
}
# 예능 상황 자막: what is clearly going on (only for scenes the picture clearly shows)
VAR_SITU = {
    "claw_machine": "인형뽑기 미션", "air_hockey": "에어하키 대결", "arcade": "오락실 입성",
    "arcade_basketball": "농구 슛 대결", "racing_game": "레이싱 대결", "kiddie_ride": "놀이기구 타기", "bowling": "볼링 대결",
    "birthday": "생일 파티 현장", "cake": "케이크 타임", "gifts": "선물 개봉식", "christmas": "크리스마스 현장",
    "meal": "식사 시간", "restaurant": "맛집 탐방", "bbq": "고기 파티", "pizza": "피자 파티",
    "noodles": "면치기 타임", "ice_cream": "아이스크림 타임", "dessert": "디저트 타임", "cooking": "요리 대결",
    "playground": "놀이터 접수", "slide": "미끄럼틀 레이스", "swing": "그네 타기", "trampoline": "점프 대결",
    "kids_cafe": "키즈카페 접수", "fountain": "분수 구경", "pool": "물놀이 현장", "beach": "바닷가 도착", "snow": "눈밭 현장",
    "sledding": "눈썰매 레이스", "ski": "스키장 도착", "zoo": "동물원 탐방", "aquarium": "아쿠아리움 탐방",
    "amusement": "놀이공원 입성", "camping": "캠핑장 도착", "hiking": "등산 미션", "bike": "자전거 레이스",
    "soccer": "축구 한판", "taekwondo": "태권도 시범", "performance": "무대 공개", "dance": "댄스 타임",
    "toy_store": "장난감 가게 습격", "shopping": "쇼핑 미션", "airplane": "비행기 탑승", "train": "기차 탑승",
    "hotel": "호텔 체크인", "bath": "목욕 시간", "sleeping": "취침 시간",
}
VAR_TIME = {
    "dawn": ["*새벽* 촬영 시작"],
    "morning": ["*오프닝* 시작합니다", "오늘의 *첫 촬영*"],
    "noon": ["*오후 녹화* 시작"],
    "evening": ["*저녁* 녹화 중"],
    "night": ["*야간* 촬영 돌입"],
}

WORDS = [   # (words heard, line)
    (("맛있", "냠냠", "먹자", "먹어"), ["한 입 먹고 *감탄*", "*먹방* 타임", "맛있는 건 *같이* 먹어야 제맛"]),
    (("선물", "열어"), ["두근두근 *선물* 개봉", "뭐가 들었을까 *두근두근*"]),
    (("생일",), ["*축하*해!", "생일 *축하*해, 사랑해"]),
    (("크리스마스 축하", "메리"), ["*메리 크리스마스*!"]),
    (("케이크", "촛불"), ["*후~* 소원 빌기", "달콤한 *케이크* 타임"]),
    (("눈사람", "눈 온다", "눈이 와", "눈싸움"), ["하얀 *눈*이 왔어요"]),
    (("인형뽑기", "뽑혀", "뽑았", "뽑아줘", "뽑을래"), ["오늘은 *인형뽑기* 도전", "한 번만 *더*!"]),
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
    return ("dawn" if h < 6 else "morning" if h < 11 else "noon" if h < 18 else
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


_CLOTHES = {"hanbok", "santa_costume", "halloween"}


def _birthday_heard(g, said=None):
    """A cake is not a birthday: only call it one when '생일' was heard in this clip."""
    if said and "생일" in said:
        return True
    try:
        from . import subs
        return any("생일" in x[2] for x in subs.HEARD.get(g.clip.path, []))
    except Exception:
        return False


def _strict_scene(g):
    """Scene key only when the picture clearly shows it (captions must never guess)."""
    try:
        from . import scene as _scene
        pr = _scene.shot_probs(g.clip, g.start, g.start + g.src_len)
    except Exception:
        return None, 0.0
    if not pr:
        return None, 0.0
    ks = sorted((k for k in pr if not k.startswith("_")), key=lambda k: -pr[k])
    if not ks:
        return None, 0.0
    k, p = ks[0], pr[ks[0]]
    p2 = pr[ks[1]] if len(ks) > 1 else 0.0
    if k in _CLOTHES and p < 0.75:
        return None, p        # a fluffy jacket read as a hanbok: clothes need a very clear picture
    if p >= 0.55 or (p >= 0.4 and p >= 3.0 * p2):
        return k, p
    return None, p


def school_label(d, birth_year):
    """'1학년' for a child born in birth_year on date d (Korean school year starts in March); None outside 1-6."""
    if not birth_year:
        return None
    grade = d.year - int(birth_year) - (6 if d.month >= 3 else 7)
    return f"{grade}학년" if 1 <= grade <= 6 else None


# mom-vlog 'record' lines: the child's school year makes the day a keepsake ("1학년의 크리스마스")
MOM_RECORD = {
    "크리스마스": ["*{g}*의 크리스마스♥", "{g} 겨울, *메리 크리스마스*♥"],
    "이브": ["*{g}*의 크리스마스 이브"],
    "새해": ["*{g}*, 새해 복 많이 받자♥"],
    "어린이날": ["*{g}*의 어린이날♥"],
    None: ["*{g}* 우리 아들의 하루", "(*{g}*의 오늘을 기록해..)"],
}


def _mom_line(g, c, new_day, hol, said, pick, grade=None, first=False):
    """엄마취향: one line that follows what is said, what is clearly seen and what day it is,
    in mom's voice. None when there is nothing sure to say (no filler)."""
    from . import sound
    sc, p = _strict_scene(g)
    if getattr(g, "scene", None) and sc is None and g.scene in ("cake", "birthday"):
        sc = g.scene                              # birthday cake lines were checked already
    if hol == "이브" and c.time.hour < 5:
        hol = None
    if sc == "birthday" and hol in ("크리스마스", "이브", "설날", "추석", "새해", "연말"):
        sc = "cake"                               # a holiday cake, not a birthday
    if sc == "birthday" and not _birthday_heard(g, said):
        sc = "cake"
    # 1. what was said
    for words, lines in SAID:
        if said and any(w in said for w in words):
            line = pick(lines)
            if line:
                return line
    # 2. what is clearly seen, on this day
    if sc:
        for key in ((hol, sc), (holiday_alias(hol), sc)):
            if key in MOM_HOLIDAY_SCENE:
                line = pick(MOM_HOLIDAY_SCENE[key])
                if line:
                    return line
        if sc in MOM_SCENE:
            line = pick(MOM_SCENE[sc])
            if line:
                return line
        if sc in SCENE and p >= 0.5 and sc not in ("toys", "park", "tv", "cake", "playground"):
            line = pick(SCENE[sc])
            if line:
                return line
    # 3. the day itself (a keepsake line with the school year on a holiday or the very first day)
    if new_day and grade and (hol in MOM_RECORD or first):
        line = pick([x.format(g=grade) for x in MOM_RECORD.get(hol if hol in MOM_RECORD else None)])
        if line:
            return line
    if new_day and hol in MOM_HOLIDAY:
        line = pick(MOM_HOLIDAY[hol])
        if line:
            return line
    # 4. a laugh really heard
    if sound.heard(c, "laugh", g.start, g.start + g.src_len) and getattr(g, "punch", None) is None:
        return pick(MOOD["laugh"][:5])
    return None


def holiday_alias(h):
    return "크리스마스" if h == "연말" else h


ARRIVE_WORDS = ("도착", "출발", "입성", "접수")


def mark_late_arrivals(body):
    """g.late_arrival: the place this shot shows was already on screen earlier that day, so an
    arrival line ('바다 도착!') would come after the fact. Looser than a caption check on purpose:
    if the earlier shot even probably showed the place, arriving now reads wrong."""
    try:
        from . import scene as _scene
    except Exception:
        return
    shown = []      # (date, probs, place group) of earlier shots
    for g in body:
        d = g.clip.time.date()
        sc, _p = _strict_scene(g)
        try:
            pr = _scene.shot_probs(g.clip, g.start, g.start + g.src_len) or {}
        except Exception:
            pr = {}
        grp = getattr(g.clip, "place_grp", None)
        g.late_arrival = False
        for d0, pr0, grp0 in shown:
            if d0 != d:
                continue
            if (sc and pr0.get(sc, 0) >= 0.2) or (grp is not None and grp == grp0):
                g.late_arrival = True
                break
        shown.append((d, pr, grp))


def add(segs, rng, step, heard=None, every=16.0, tone="family", birth_year=None):
    """Give some body shots a caption. `heard`: {clip path: [(start, end, text)]}."""
    mood_bank = VAR_MOOD if tone == "variety" else SON_MOOD if tone == "son" else MOOD
    time_bank = VAR_TIME if tone == "variety" else SON_TIME if tone == "son" else TIME
    used_lines = set()
    kind_used = {}
    out = 0

    late = {"on": False}

    recent = _recent_load()

    def pick(cands):
        free = [x for x in cands if x not in used_lines]
        if tone == "variety":     # mom's inner voice "(빗소리 좋다..)" does not fit a variety show
            free = [x for x in free if not x.startswith("(") and not x.rstrip("~").endswith("..")]
        if len(free) > 1 and recent:      # the same line video after video gets old: least recent first
            age = {x: (recent.index(x) if x in recent else -1) for x in free}
            fresh = [x for x in free if age[x] < 0]
            free = fresh or [min(free, key=lambda x: -age[x])]
        if late["on"]:      # the place was already on screen: no "we've arrived" lines
            free = [x for x in free if not any(w in x for w in ARRIVE_WORDS)]
        if not free:
            return None
        x = free[int(rng.integers(len(free)))]
        used_lines.add(x)
        return x

    body = [g for g in segs if g.kind == "body"]
    total = sum(g.out_len for g in body)
    want = max(2, int(total / every))
    if tone in ("son", "variety"):         # reels: the very first shot gets a line too
        every = max(3.0, every)
    last_t, t = -99.0, 0.0
    seen_day = set()
    seen_first = False
    # the day's theme: a scene that clearly dominates that day's clips (e.g. a birthday party)
    day_theme = {}
    try:
        from . import scene as _scene
        per_day = {}
        for g in body:
            pr = _scene.probs(g.clip)
            if pr:
                per_day.setdefault(g.clip.time.date(), []).append(pr)
        for d, lst in per_day.items():
            best = None
            for k in SCENE_DAY:
                v = max(p.get(k, 0) for p in lst)
                if v >= 0.5 and (best is None or v > best[1]):
                    best = (k, v)
            if best:
                day_theme[d] = best[0]
    except Exception:
        pass
    for g in body:
        g.scene = scene_of(g, holiday(g.clip.time.date()))
    mark_late_arrivals(body)
    for g in segs:
        t0 = t
        t += g.out_len
        if g.kind != "body" or g.caption or g.layout not in ("single", "split") or getattr(g, "quotes", None):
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
        late["on"] = bool(getattr(g, "late_arrival", False))
        new_day = d not in seen_day
        seen_day.add(d)
        if tone not in ("son", "variety"):
            if new_day or t0 - last_t >= every * 0.8:
                said = " ".join(x[2] for x in (heard or {}).get(c.path, [])
                                if x[1] > g.start and x[0] < g.start + g.src_len)
                line = _mom_line(g, c, new_day, holiday(d), said, pick, school_label(d, birth_year),
                                 first=not seen_first)
                seen_first = True
            if line:
                g.caption = line
                g.caption_src = "mom"
                g.auto_caption = True
                last_t = t0
                out += 1
            continue
        # same judgement as 엄마취향 (said > clearly seen > the day > laugh / run really heard),
        # only the voice differs. Never a line from the clock alone, never a guess.
        src = None
        hol = holiday(d)
        theme = day_theme.get(d)
        said = " ".join(x[2] for x in (heard or {}).get(c.path, [])
                        if x[1] > g.start and x[0] < g.start + g.src_len)
        if new_day or t0 - last_t >= every * 0.8:
            for words, lines in WORDS:
                if said and any(w in said for w in words):
                    line = pick(lines)
                    if line:
                        src = "said"
                        break
            sc = getattr(g, "scene", None)
            sure, p_ = _strict_scene(g)          # a scene caption names things: only when clearly seen
            g.caption_p = round(float(p_), 3)
            if not line and sure in SCENE and (sure in NO_LAUGH or rng.random() < 0.9):
                line = pick(SCENE[sure])
                src = "scene" if line else None
            if not line and new_day:
                if hol and hol in HOLIDAY:
                    line = pick(HOLIDAY[hol])
                    src = "holiday" if line else None
                elif theme and not (theme == "birthday" and (hol or not _birthday_heard(g))):
                    line = pick(SCENE_DAY[theme])
                    src = "day" if line else None
            if not line and getattr(g, "punch", None) is None:
                from . import sound
                s_, e_ = g.start, g.start + g.src_len
                mot = _window(c, "motion", s_, e_, step)
                kind = None
                if sound.heard(c, "laugh", s_, e_) and sc not in NO_LAUGH and _laugh_seen(c, s_, e_):
                    kind = "laugh"
                elif sound.heard(c, "run", s_, e_) and mot is not None and len(mot) and float(np.mean(mot)) > 9:
                    kind = "action"
                if kind and kind_used.get(kind, 0) >= 2:
                    kind = None
                if kind:
                    kind_used[kind] = kind_used.get(kind, 0) + 1
                    line = pick(mood_bank[kind])
                    src = kind if line else None
        if line:
            g.caption_src = src
        if line:
            g.caption = line
            g.auto_caption = True
            last_t = t0
            out += 1
    _recent_save(recent, used_lines)
    return out


_RECENT_MAX = 120


def _recent_file():
    from .paths import WORK_DIR
    return os.path.join(WORK_DIR, "최근자막.json")


def _recent_load():
    """Lines used in earlier videos, newest first."""
    import json
    try:
        with open(_recent_file(), encoding="utf-8") as f:
            return list(json.load(f))[:_RECENT_MAX]
    except Exception:
        return []


def _recent_save(recent, used):
    import json
    new = list(used) + [x for x in recent if x not in used]
    try:
        os.makedirs(os.path.dirname(_recent_file()), exist_ok=True)
        with open(_recent_file(), "w", encoding="utf-8") as f:
            json.dump(new[:_RECENT_MAX], f, ensure_ascii=False)
    except Exception:
        pass


def _laugh_seen(c, s, e):
    """Laughter is heard AND a face on screen is clearly laughing at that moment."""
    try:
        from . import scene, sound
        hit = sound.peak(c, ("laugh",), s, e)
        return bool(hit) and scene.visible_smile(c, hit[1])
    except Exception:
        return False
