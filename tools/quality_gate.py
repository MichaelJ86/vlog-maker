"""Release gate: make test videos in every style, check them, and compare with the last release.

    python tools/quality_gate.py <folder of test clips> [--styles 엄마취향,아들자랑,예능] [--save]

For each style it renders the clips twice (auto length and a short fixed length), runs the full
quality check (frozen picture, black gaps, sound/picture length, loudness, peaks, cuts, cards,
opening, shot lengths, captions), and prints a table. It fails (exit code 1) when
  - a hard rule fails (frozen picture, black gap, sound/picture length, clipping), or
  - a style's score drops more than 2 points below the saved baseline.
--save stores today's scores as the new baseline (작업/품질기준.json; scores only, no footage).
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlogmaker import editor, qc, styles  # noqa: E402
from vlogmaker.paths import WORK_DIR  # noqa: E402

HARD = ("frozen", "black", "av_len", "peak")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--styles", default="엄마취향,아들자랑,예능")
    ap.add_argument("--lengths", default="auto,30")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.folder, "*")) if f.lower().endswith(VIDEO_EXT))
    if not files:
        sys.exit("테스트 영상이 없어요: " + a.folder)
    out_dir = os.path.join(WORK_DIR, "품질검사")
    os.makedirs(out_dir, exist_ok=True)
    base_p = os.path.join(WORK_DIR, "품질기준.json")
    base = json.load(open(base_p, encoding="utf-8")) if os.path.exists(base_p) else {}
    now, failed = {}, False
    for style in a.styles.split(","):
        for L in a.lengths.split(","):
            key = f"{style}/{L}"
            out = os.path.join(out_dir, f"{style}_{L}.mp4")
            t0 = time.time()
            info = editor.make_vlog(files, out, style=style, seed=a.seed,
                                    length=None if L == "auto" else L, progress=lambda f, m: None)
            rules = qc.check_video(out, info, styles.load(style))
            sc = qc.score(rules)
            now[key] = sc
            hard = [r for r in rules if r["key"] in HARD and r["score"] < 0.999]
            drop = key in base and sc < base[key] - 2
            failed |= bool(hard) or drop
            mark = "실패" if hard or drop else "통과"
            print(f"[{mark}] {key:14s} {sc:5.1f}점 (이전 {base.get(key, '-')}) {time.time() - t0:5.0f}초")
            for r in rules:
                if r["note"]:
                    print("       -", r["note"])
    if a.save and not failed:
        base.update(now)
        with open(base_p, "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=1)
        print("기준 점수를 저장했어요:", base_p)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
