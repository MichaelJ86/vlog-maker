"""명령줄로 브이로그 만들기.

예)  python make_vlog.py 영상폴더 -t "메리 크리스마스"
     python make_vlog.py a.mp4 b.mp4 -m bright --aspect 16:9 --length 120
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlogmaker import editor, music, styles  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="영상을 넣으면 자동으로 브이로그를 만들어요")
    ap.add_argument("inputs", nargs="+", help="영상 파일들 또는 폴더")
    ap.add_argument("-o", "--out", default=None, help="결과 파일 (기본: 결과물/브이로그_날짜.mp4)")
    ap.add_argument("-t", "--title", default=None, help="제목 (줄바꿈은 \\n)")
    ap.add_argument("--subtitle", default=None, help="제목 아래 작은 글씨 (기본: 촬영 날짜)")
    ap.add_argument("-s", "--style", default="주영취향", help="스타일: " + ", ".join(styles.list_styles()))
    ap.add_argument("-m", "--music", default="auto",
                    help="배경음악: auto, none, " + ", ".join(music.MOODS) + " 또는 음악 파일 경로")
    ap.add_argument("--aspect", default="auto", help="auto / 9:16 / 16:9 / 1:1")
    ap.add_argument("--length", type=float, default=None, help="원하는 길이(초)")
    ap.add_argument("--seed", type=int, default=None, help="같은 숫자면 같은 편집, 바꾸면 다른 편집")
    ap.add_argument("--captions", default=None, help="자막 파일 (파일이름 | 자막)")
    ap.add_argument("--make-captions", action="store_true", help="자막 파일 양식만 만들고 끝내기")
    ap.add_argument("--auto-subs", action="store_true", help="말소리를 자동 자막으로 (faster-whisper 필요)")
    ap.add_argument("--no-stamp", action="store_true", help="날짜 도장 끄기")
    ap.add_argument("--stamp", action="store_true", help="날짜 도장 켜기 (하루 첫 장면에 잠깐)")
    ap.add_argument("--no-moments", action="store_true", help="감성 자막 자동 끄기")
    ap.add_argument("--no-chips", action="store_true", help="시간 스티커 끄기")
    ap.add_argument("--no-cards", action="store_true", help="날짜 카드(폴라로이드) 끄기")
    ap.add_argument("--no-slowmo", action="store_true", help="슬로모션 끄기")
    ap.add_argument("--no-cookie", action="store_true", help="쿠키 영상 끄기")
    ap.add_argument("--ending", default=None, help="마지막 문구")
    a = ap.parse_args()

    if a.make_captions:
        from vlogmaker import ffm
        clips = sorted((ffm.probe(f) for f in ffm.collect_inputs(a.inputs)), key=lambda c: c.time)
        path = a.captions or "자막.txt"
        editor.write_caption_template(path, clips)
        print("자막 양식을 만들었어요:", os.path.abspath(path))
        return
    out = a.out
    if not out:
        import datetime
        here = os.path.dirname(os.path.abspath(__file__))
        out = os.path.join(here, "결과물", f"브이로그_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4")
    info = editor.make_vlog(a.inputs, out, title=a.title, subtitle=a.subtitle, style=a.style,
                            music_choice=a.music, aspect=a.aspect, length=a.length, seed=a.seed,
                            captions_file=a.captions, auto_subs=a.auto_subs,
                            date_stamp=False if a.no_stamp else (True if a.stamp else None),
                            time_chips=False if a.no_chips else None,
                            moments_on=False if a.no_moments else None,
                            date_cards=False if a.no_cards else None, slowmo=not a.no_slowmo,
                            cookie=False if a.no_cookie else None, ending_text=a.ending)
    print(f"\n완성! {info['output']}  ({info['length_sec']}초, 음악: {info['music']}, 편집번호 {info['seed']})")


if __name__ == "__main__":
    main()
