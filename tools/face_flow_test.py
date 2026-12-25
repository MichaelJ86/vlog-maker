"""PC test of the real mosaic flow (nothing is uploaded; everything stays in 작업/모자이크시험2).
  step 1: python tools/face_flow_test.py scan  <video> ...   -> 얼굴목록.jpg (numbered groups) + 그룹.npz
  step 2: python tools/face_flow_test.py blur  <keep ids, e.g. 0,1,3> <video> ...
          -> <name>_비교.mp4 (left original, right result) for every video
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlogmaker import faces, ffm  # noqa: E402
from vlogmaker.paths import WORK_DIR  # noqa: E402

OUT = os.path.join(WORK_DIR, "모자이크시험2")


def sheet(groups, path):
    import cv2
    tiles = []
    for g in groups:
        with open(g["thumb"], "rb") as f:
            im = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (140, 140))
        cv2.putText(im, f"{g['id']} n{g['n']}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(im)
    while len(tiles) % 8:
        tiles.append(np.zeros((140, 140, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    faces._imwrite(path, np.vstack(rows))


def main():
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == "scan":
        vids = sys.argv[2:]
        groups = faces.scan(vids, lambda f, m: print(m, flush=True))
        sheet(groups, os.path.join(OUT, "얼굴목록.jpg"))
        np.savez(os.path.join(OUT, "그룹.npz"), ids=np.array([g["id"] for g in groups]),
                 n=np.array([g["n"] for g in groups]),
                 embs=np.array([g["embs"] for g in groups], dtype=object), allow_pickle=True)
        print("groups:", [(g["id"], g["n"]) for g in groups])
        return
    # ids may come as "0,1,3" or (PowerShell splits commas) as separate words: take every number
    args = sys.argv[2:]
    keep_ids, vids = set(), []
    for x in args:
        parts = [p for p in x.replace(",", " ").split() if p]
        if parts and all(p.isdigit() for p in parts):
            keep_ids |= {int(p) for p in parts}
        else:
            vids.append(x)
    z = np.load(os.path.join(OUT, "그룹.npz"), allow_pickle=True)
    num = [int(str(i).lstrip("g")) for i in z["ids"]]        # ids are g0, g1, ... (the sheet shows them)
    keep = [e for i, e in zip(num, z["embs"]) if i in keep_ids]
    drop = [e for i, e in zip(num, z["embs"]) if i not in keep_ids]
    keep = np.concatenate(keep) if keep else np.zeros((0, 128), np.float32)
    drop = np.concatenate(drop) if drop else np.zeros((0, 128), np.float32)
    res = faces.blur_copies(vids, keep, drop, lambda f, m: print(m, flush=True))
    for v in vids:
        b = res.get(v, v)
        out = os.path.join(OUT, os.path.splitext(os.path.basename(v))[0] + "_비교.mp4")
        subprocess.run([ffm.ffmpeg_bin(), "-v", "error", "-y", "-i", v, "-i", b, "-filter_complex",
                        "[0:v]scale=-2:720[a];[1:v]scale=-2:720[b];[a][b]hstack[v]", "-map", "[v]", "-an",
                        "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", out], check=False)
        print(out, "(가린 곳 없음)" if v not in res else "")


if __name__ == "__main__":
    main()
