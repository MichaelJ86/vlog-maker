"""TEST ONLY (not used by the app): blur every face except family, to measure accuracy.

python face_blur_test.py --family-dirs <home video folder> --tests a.mp4 b.mp4 ... --out <result folder>

1. Family gallery: faces seen in the family folder are grouped by person; a person seen on
   3 or more different days counts as family (the protagonist and the people at home).
2. Each test video: faces are followed through the shot; a face is kept when any clear frontal
   frame matches family (cosine >= 0.40), otherwise it is pixelated. Faces never seen clearly
   are pixelated when small (background), kept when large (the person being filmed).
3. Writes side-by-side videos (left original, right blurred) and face sheets
   (kept / blurred, one crop per face track) for checking by eye. Nothing is uploaded.
"""
import argparse, glob, json, os, random, subprocess, sys, urllib.request
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
YU = os.path.join(MODELS, "face_yunet.onnx")
SF = os.path.join(MODELS, "face_sface.onnx")
SF_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
          "face_recognition_sface/face_recognition_sface_2021dec.onnx")


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def frames(path, fps, ss=0.0, dur=None, width=720):
    cap = cv2.VideoCapture(path)            # OpenCV applies the phone rotation itself
    ok, im = cap.read()
    if not ok:
        return
    h, w = im.shape[:2]
    W = width if w < h else int(width * 16 / 9)
    W -= W % 2
    H = int(round(h * W / w / 2)) * 2
    cap.release()
    args = [ffmpeg(), "-v", "error", "-ss", str(ss)] + (["-t", str(dur)] if dur else []) + \
           ["-i", path, "-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(args, stdout=subprocess.PIPE)
    i = 0
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield i / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
        i += 1


class Faces:
    def __init__(self):
        if not os.path.exists(SF):
            print("downloading SFace model...")
            urllib.request.urlretrieve(SF_URL, SF)
        self.rec = cv2.FaceRecognizerSF.create(SF, "")
        self.det = None

    def detect(self, img, thr=0.6):
        h, w = img.shape[:2]
        if self.det is None or self.det.getInputSize() != (w, h):
            self.det = cv2.FaceDetectorYN.create(YU, "", (w, h), thr, 0.3, 500)
        self.det.setScoreThreshold(thr)
        _, f = self.det.detect(img)
        return [] if f is None else [x for x in f if x[2] >= 14]

    def emb(self, img, f):
        e = self.rec.feature(self.rec.alignCrop(img, f))[0]
        return e / np.linalg.norm(e)


def build_family(F, dirs, max_videos=80):
    vids = []
    for d in dirs:
        vids += [p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
                 if p.lower().endswith((".mp4", ".mov"))]
    random.Random(1).shuffle(vids)
    vids = vids[:max_videos]
    faces = []
    for k, p in enumerate(vids):
        day = os.path.basename(p)[:8]
        print(f"family scan {k + 1}/{len(vids)}", flush=True)
        for t, img in frames(p, 0.5):
            for f in F.detect(img, 0.85):
                if f[2] >= 48:
                    faces.append((day, F.emb(img, f), cv2.resize(F.rec.alignCrop(img, f), (96, 96))))
    cl = []
    for day, e, crop in faces:
        best = None
        for c in cl:
            s = float(e @ c["cent"])
            if s > 0.45 and (best is None or s > best[0]):
                best = (s, c)
        if best:
            c = best[1]
            c["e"].append(e); c["days"].add(day); c["crops"].append(crop)
            v = np.mean(c["e"], 0); c["cent"] = v / np.linalg.norm(v)
        else:
            cl.append(dict(cent=e, e=[e], days={day}, crops=[crop]))
    fam = [c for c in cl if len(c["days"]) >= 3]
    gallery = np.stack([e for c in fam for e in c["e"]]) if fam else np.zeros((0, 128), np.float32)
    return gallery, fam, len(vids)


def sheet(crops, path, cols=10):
    if not crops:
        return
    rows = []
    for i in range(0, len(crops), cols):
        r = crops[i:i + cols] + [np.full((96, 96, 3), 255, np.uint8)] * (cols - len(crops[i:i + cols]))
        rows.append(np.hstack(r))
    cv2.imwrite(path, np.vstack(rows))


def iou(a, b):
    ax, ay, aw, ah = a[:4]; bx, by, bw, bh = b[:4]
    x1, y1, x2, y2 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-6)


def blur_video(F, gallery, src, out_dir, ss=0.0, dur=20.0, fps=30):
    name = os.path.splitext(os.path.basename(src))[0]
    imgs = [im for _t, im in frames(src, fps, ss, dur)]
    if not imgs:
        return None
    H, W = imgs[0].shape[:2]
    dets = {i: F.detect(imgs[i], 0.6) for i in range(0, len(imgs), 3)}
    tracks = []
    for i in sorted(dets):
        for f in dets[i]:
            best = None
            for tr in tracks:
                li, lf = tr["f"][-1]
                if 0 < i - li <= 9 and iou(lf, f) > 0.2 and (best is None or iou(lf, f) > best[0]):
                    best = (iou(lf, f), tr)
            if best:
                best[1]["f"].append((i, f))
            else:
                tracks.append(dict(f=[(i, f)]))
    for tr in tracks:
        sims = []
        for i, f in tr["f"]:
            if f[14] >= 0.8 and f[2] >= 36 and len(gallery):
                sims.append(float((gallery @ F.emb(imgs[i], f)).max()))
        tr["sim"] = max(sims) if sims else None
        best_score = max(f[14] for _i, f in tr["f"])
        size = float(np.median([f[2] for _i, f in tr["f"]])) / W
        if len(tr["f"]) < 4 or best_score < 0.7:
            tr["blur"] = False          # flicker: hands, toys, patterns
            tr["kind"] = "ignored"
        elif tr["sim"] is not None:
            tr["blur"] = tr["sim"] < 0.40
            tr["kind"] = "family" if not tr["blur"] else "stranger"
        else:
            tr["blur"] = size < 0.12
            tr["kind"] = "unclear-small" if tr["blur"] else "unclear-large"
        i, f = max(tr["f"], key=lambda x: x[1][14])
        x, y, w, h = [int(v) for v in f[:4]]
        m = int(w * 0.3)
        crop = imgs[i][max(0, y - m):y + h + m, max(0, x - m):x + w + m]
        tr["crop"] = cv2.resize(crop, (96, 96)) if crop.size else np.zeros((96, 96, 3), np.uint8)
    out = os.path.join(out_dir, f"{name}_비교.mp4")
    enc = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * 2}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k, im0 in enumerate(imgs):
        im = im0.copy()
        for tr in tracks:
            if not tr["blur"]:
                continue
            fs = tr["f"]
            if k < fs[0][0] - 2 or k > fs[-1][0] + 2:
                continue
            prev = max([x for x in fs if x[0] <= k] or [fs[0]], key=lambda x: x[0])
            nxt = min([x for x in fs if x[0] >= k] or [fs[-1]], key=lambda x: x[0])
            a = 0 if nxt[0] == prev[0] else (k - prev[0]) / (nxt[0] - prev[0])
            x, y, w, h = [(1 - a) * p + a * q for p, q in zip(prev[1][:4], nxt[1][:4])]
            x0, y0 = int(max(0, x - w * 0.35)), int(max(0, y - h * 0.35))
            x1, y1 = int(min(W, x + w * 1.35)), int(min(H, y + h * 1.35))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            b = max(3, (x1 - x0) // 10)
            roi = cv2.resize(im[y0:y1, x0:x1], (max(1, (x1 - x0) // b), max(1, (y1 - y0) // b)))
            im[y0:y1, x0:x1] = cv2.resize(roi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        enc.stdin.write(np.hstack([im0, im]).tobytes())
    enc.stdin.close(); enc.wait()
    real = [t for t in tracks if t["kind"] != "ignored"]
    sheet([t["crop"] for t in real if not t["blur"]], os.path.join(out_dir, f"{name}_안가린얼굴.jpg"))
    sheet([t["crop"] for t in real if t["blur"]], os.path.join(out_dir, f"{name}_가린얼굴.jpg"))
    return dict(video=name, tracks=len(real), kept=sum(not t["blur"] for t in real),
                blurred=sum(t["blur"] for t in real),
                kinds={k: sum(t["kind"] == k for t in real) for k in ("family", "stranger", "unclear-small", "unclear-large")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family-dirs", nargs="+", required=True)
    ap.add_argument("--tests", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dur", type=float, default=20.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F = Faces()
    gallery, fam, nv = build_family(F, a.family_dirs)
    sheet([c["crops"][len(c["crops"]) // 2] for c in fam], os.path.join(a.out, "가족으로_본_사람들.jpg"))
    print(f"family: {len(fam)} people from {nv} videos, {len(gallery)} face samples", flush=True)
    res = []
    for p in a.tests:
        print("test", p, flush=True)
        r = blur_video(F, gallery, p, a.out, dur=a.dur)
        if r:
            res.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(a.out, "결과.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
