"""Face mosaic: hide everyone except the people the user chose to keep.

Flow (desktop app):
  1. scan(paths)  -> face groups found in these videos (one group ~ one person; the same person
                     can be split into a few groups: side face, mask...)
  2. the user picks which groups to keep (remembered faces are kept without asking)
  3. blur_copies(paths, keep) -> pixelated copies of the videos, used for the edit

Face data stays on this PC (작업/얼굴기억.npz). Models: YuNet (finding faces, already used for
rotation) + SFace (comparing faces, OpenCV Zoo, downloaded on first use).
"""
import hashlib
import json
import os
import subprocess
import threading
import urllib.request

import numpy as np

from . import ffm, orient
from .paths import BASE, WORK_DIR

YU = os.path.join(BASE, "models", "face_yunet.onnx")
SF = os.path.join(BASE, "models", "face_sface.onnx")
SF_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
          "face_recognition_sface/face_recognition_sface_2021dec.onnx")
SF_SHA = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
MEMORY = os.path.join(WORK_DIR, "얼굴기억.npz")
OUT_DIR = os.path.join(WORK_DIR, "모자이크")
THUMBS = os.path.join(WORK_DIR, "얼굴사진")
MERGE = 0.52
REMEMBER = 0.55   # remembered faces: look-alike children sat at 0.47-0.50, family fronts at 0.70+
SAME = 0.40          # SFace cosine: same person at or above this (OpenCV's own threshold is 0.363)
_lock = threading.Lock()


def ensure_model(progress=None):
    if os.path.exists(SF):
        return True
    try:
        if progress:
            progress(0.02, "얼굴 비교 부품 받는 중 (처음 한 번, 37MB)")
        tmp = SF + ".part"
        urllib.request.urlretrieve(SF_URL, tmp)
        with open(tmp, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != SF_SHA:
                os.remove(tmp)
                return False
        os.replace(tmp, SF)
        return True
    except Exception:
        return False


def available():
    try:
        import cv2
        return os.path.exists(YU) and hasattr(cv2, "FaceRecognizerSF")
    except Exception:
        return False


def _bytes(path):
    with open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8)


def _imwrite(path, img):
    """cv2.imwrite fails on Korean paths on Windows: encode, then write with Python."""
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    return ok


class _Eye:
    def __init__(self):
        import cv2
        self.cv2 = cv2
        # model files are handed over as bytes: OpenCV cannot open Korean paths on Windows
        self.rec = cv2.FaceRecognizerSF.create("onnx", _bytes(SF), np.zeros(0, np.uint8))
        self.yu = _bytes(YU)
        self.det = None

    def detect(self, img, thr=0.6):
        h, w = img.shape[:2]
        if self.det is None or self.det.getInputSize() != (w, h):
            self.det = self.cv2.FaceDetectorYN.create("onnx", self.yu, np.zeros(0, np.uint8), (w, h), thr, 0.3, 500)
        self.det.setScoreThreshold(thr)
        _, f = self.det.detect(img)
        return [] if f is None else [x for x in f if x[2] >= 14]

    def emb(self, img, f):
        e = self.rec.feature(self.rec.alignCrop(img, f))[0]
        return e / (np.linalg.norm(e) + 1e-9)

    def thumb(self, img, f, size=112):
        x, y, w, h = [int(v) for v in f[:4]]
        m = int(w * 0.35)
        H, W = img.shape[:2]
        crop = img[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
        return self.cv2.resize(crop, (size, size)) if crop.size else np.zeros((size, size, 3), np.uint8)


def _frames(path, fps, width=720):
    """Upright frames (rotation applied) at `fps`, scaled to `width` on the short side."""
    import cv2
    cap = cv2.VideoCapture(path)
    ok, im = cap.read()
    cap.release()
    if not ok:
        return
    h, w = im.shape[:2]
    W = width if w <= h else int(round(width * w / h / 2)) * 2
    H = int(round(h * W / w / 2)) * 2
    p = subprocess.Popen([ffm.ffmpeg_bin(), "-v", "error", "-i", path, "-vf", f"fps={fps},scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    i = 0
    try:
        while True:
            b = p.stdout.read(W * H * 3)
            if len(b) < W * H * 3:
                break
            yield i / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            i += 1
    finally:
        p.stdout.close()
        p.wait()


def _iou(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    x1, y1, x2, y2 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-6)


def _tracks(dets, gap):
    """Follow faces through the frames: [{'f': [(frame index, face)]}]."""
    tracks = []
    for i in sorted(dets):
        for f in dets[i]:
            best = None
            for tr in tracks:
                li, lf = tr["f"][-1]
                if 0 < i - li <= gap and _iou(lf, f) > 0.2 and (best is None or _iou(lf, f) > best[0]):
                    best = (_iou(lf, f), tr)
            if best:
                best[1]["f"].append((i, f))
            else:
                tracks.append(dict(f=[(i, f)]))
    return tracks


# ---------------------------------------------------------------- memory (this PC only)
def load_memory():
    """[(id, embeddings array, thumbnail path)] of faces the user asked to remember."""
    try:
        d = np.load(MEMORY, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        return [(m["id"], d[m["id"]], m["thumb"]) for m in meta]
    except Exception:
        return []


def save_memory(items):
    os.makedirs(WORK_DIR, exist_ok=True)
    arrays = {i: np.asarray(e, np.float32) for i, e, _t in items}
    meta = json.dumps([dict(id=i, thumb=t) for i, _e, t in items], ensure_ascii=False)
    with _lock:
        np.savez(MEMORY, meta=np.array(meta), **arrays)


def remember(groups):
    items = load_memory()
    for g in groups:
        gid = "p" + hashlib.md5(g["emb"].tobytes()).hexdigest()[:10]
        embs = np.asarray(g["embs"], np.float32)
        extra = np.asarray(g.get("extra", np.zeros((0, embs.shape[1]))), np.float32).reshape(-1, embs.shape[1])
        side = extra[:12]                             # side views folded in from small boxes
        main = embs[:len(embs) - len(extra)]
        thumb = os.path.join(THUMBS, "기억", gid + ".jpg")   # own copy: scan thumbs get overwritten
        try:
            os.makedirs(os.path.dirname(thumb), exist_ok=True)
            with open(g["thumb"], "rb") as src, open(thumb, "wb") as dst:
                dst.write(src.read())
        except OSError:
            thumb = g["thumb"]
        items.append((gid, np.concatenate([main[:40 - len(side)], side]), thumb))
    save_memory(items)


def forget(face_id):
    items = [x for x in load_memory() if x[0] != face_id]
    try:
        os.remove(os.path.join(THUMBS, "기억", face_id + ".jpg"))
    except OSError:
        pass
    save_memory(items)
    return items


def _remembered_sim(e, memory):
    return max([float((m @ e).max()) for _i, m, _t in memory] or [0.0])


# ---------------------------------------------------------------- 1. scan
def scan(paths, progress=None, cancel=None):
    """Face groups in these videos: [{'id', 'thumb' (jpg path), 'n' (how often seen),
    'emb' (mean), 'embs', 'remembered' (bool)}], most seen first."""
    import cv2
    if not ensure_model(progress):
        raise RuntimeError("얼굴 비교 부품을 받지 못했어요. 인터넷 연결을 확인해 주세요.")
    eye = _Eye()
    os.makedirs(THUMBS, exist_ok=True)
    faces = []           # (embedding, thumbnail, clarity)
    for k, p in enumerate(paths):
        if cancel and cancel():
            return []
        if progress:
            progress(0.05 + 0.9 * k / max(1, len(paths)), f"얼굴 찾는 중 {k + 1}/{len(paths)}")
        dets, info = {}, {}       # info[(i, j)] = (embedding or None, thumbnail or None)
        for i, (_t, img) in enumerate(_frames(p, 2)):
            dets[i] = eye.detect(img, 0.6)
            for j, f in enumerate(dets[i]):
                clear = f[14] >= 0.8 and f[2] >= 36
                info[(i, j)] = (eye.emb(img, f) if clear else None, eye.thumb(img, f) if clear else None)
        index = {(i, id(f)): j for i, d in dets.items() for j, f in enumerate(d)}
        for tr in _tracks(dets, 2):
            if len(tr["f"]) < 2 or max(f[14] for _i, f in tr["f"]) < 0.75:
                continue          # a flicker (hand, toy, pattern)
            got = [(f, info[(i, index[(i, id(f))])]) for i, f in tr["f"]]
            got = [(f, e, th) for f, (e, th) in got if e is not None]
            if not got:
                continue          # never seen clearly: decided by size when blurring
            # a track can jump from one person to another (two kids side by side): keep the views
            # that agree with the track's own centre, the rest become their own entries
            E = np.array([e for _f, e, _th in got])
            med = E[int(np.argmax((E @ E.T).sum(1)))]
            sims = E @ med
            parts = [[x for x, s_ in zip(got, sims) if s_ >= 0.5], [x for x, s_ in zip(got, sims) if s_ < 0.5]]
            for part in parts:
                if not part:
                    continue
                es = [e for _f, e, _th in part]
                m = np.mean(es, 0)
                m = m / (np.linalg.norm(m) + 1e-9)
                # the picture shown for this face: the clearest view that looks most like the rest
                best = max(part, key=lambda x: float(x[1] @ m) * 2 + x[0][14] + min(1.0, x[0][2] / 120))
                faces.append((m, best[2], es, best[1], k))
    groups = []
    for e, th, es, the, vid in faces:
        best = None
        for g in groups:
            s = float(g["emb"] @ e)
            if s > 0.5 and (best is None or s > best[0]):
                best = (s, g)
        if best:
            g = best[1]
            g["embs"] += es
            g["n"] += 1
            g["views"].append((th, the))
            g["vids"].add(vid)
            v = np.mean(g["embs"], 0)
            g["emb"] = v / (np.linalg.norm(v) + 1e-9)
        else:
            groups.append(dict(emb=e, embs=list(es), n=1, th=th, views=[(th, the)], vids={vid}, extra=[]))
    # side views and half-hidden faces split off as small boxes: fold a small box into a bigger
    # one when some of its views look clearly like that person (fewer boxes to tick, none missed)
    groups.sort(key=lambda g: -g["n"])
    gone = set()
    for small in [g for g in groups if g["n"] <= 2]:
        best = None
        for big in groups:
            if big is small or id(big) in gone or big["n"] <= small["n"]:
                continue
            if not (small["vids"] & big["vids"]):
                continue          # only within the same video: across videos look-alikes get mixed
            sim = float(np.max(np.array(small["embs"]) @ np.array(big["embs"]).T))
            if sim >= MERGE and (best is None or sim > best[0]):
                best = (sim, big)
        if best:
            big = best[1]
            big["extra"] += small["embs"]      # side views of this person: kept as they are
            big["n"] += small["n"]
            big["views"] += small["views"]
            gone.add(id(small))
    groups = [g for g in groups if id(g) not in gone]
    for g in groups:
        # only views that really look like the group stand for it (no stray classmate in the son's box)
        E = np.array(g["embs"])
        g["embs"] = ([x for x in g["embs"] if float(x @ g["emb"]) >= 0.45] or g["embs"]) + g["extra"]
        g["th"] = max(g["views"], key=lambda v: float(v[1] @ g["emb"]))[0]
    memory = load_memory()
    out = []
    for k, g in enumerate(sorted(groups, key=lambda g: -g["n"])):
        path = os.path.join(THUMBS, f"g{k}.jpg")
        _imwrite(path, g["th"])
        out.append(dict(id=f"g{k}", thumb=path, n=g["n"], emb=g["emb"], embs=np.array(g["embs"], np.float32),
                        extra=np.array(g["extra"], np.float32).reshape(-1, len(g["emb"])),
                        remembered=_remembered_sim(g["emb"], memory) >= REMEMBER))
    return out


# ---------------------------------------------------------------- 3. blur
def _face_like(f):
    x, y, w, h = f[:4]
    le, re_, no, ml, mr = f[4:6], f[6:8], f[8:10], f[10:12], f[12:14]
    eye = float(np.hypot(*(re_ - le)))
    if not (0.25 * w <= eye <= 0.8 * w):
        return False
    ey, my = (le[1] + re_[1]) / 2, (ml[1] + mr[1]) / 2
    if not (ey < no[1] < my) or my - ey < 0.2 * h:
        return False
    return 0.6 <= h / max(1.0, w) <= 1.8


def _kept(es, keep, drop):
    """Keep a face only when it looks like a kept person again and again, not in one lucky frame:
    at least half of its clear views must be closer to a kept face than to anyone hidden."""
    if not len(keep):
        return False
    sk = np.array([float((keep @ e).max()) for e in es])
    sd = np.array([float((drop @ e).max()) if len(drop) else 0.0 for e in es])
    good = (sk >= SAME + 0.1) & (sk >= sd + 0.05)
    need = 1 if len(es) == 1 else max(2, int(np.ceil(len(es) * 0.5)))
    return bool(good.sum() >= need and np.median(sk) >= SAME - 0.04)


def _unsure(es, keep, drop):
    """Too little to tell who it is: few clear views, none close to anybody hidden."""
    if not len(keep) or len(es) > 3:
        return False
    sd = max([float((drop @ e).max()) for e in es] if len(drop) else [0.0])
    sk = max(float((keep @ e).max()) for e in es)
    return sd < SAME + 0.05 and sk >= SAME - 0.15


def _linked_verdict(tr, tracks, verdict, gap, big_gap=0, W=0):
    """Verdict of a clearly judged track that this one continues (or that continues this one).
    A big face (close to the camera) may bridge a longer gap: a child looking down or hiding
    behind a hand for a few seconds is still the same child at the same spot."""
    fs, fe = tr["f"][0], tr["f"][-1]
    big = W and max(f[2] for _i, f in tr["f"]) >= 0.14 * W
    best = None
    for k, o in enumerate(tracks):
        if o is tr or verdict.get(k) is None:
            continue
        for (ia, fa), (ib, fb) in ((o["f"][-1], fs), (fe, o["f"][0])):
            lim, far = (gap, 1.5)
            if big and fa[2] >= 0.14 * W and fb[2] >= 0.14 * W and 0.6 <= fa[2] / fb[2] <= 1.7:
                lim, far = (max(gap, big_gap), 2.2)
            if 0 < ib - ia <= lim:
                ca = (fa[0] + fa[2] / 2, fa[1] + fa[3] / 2)
                cb = (fb[0] + fb[2] / 2, fb[1] + fb[3] / 2)
                d = np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / max(fa[2], fb[2])
                if d <= far and (best is None or (ib - ia, d) < best[0]):
                    best = ((ib - ia, d), verdict[k])
    return best[1] if best else None


def blur_copies(paths, keep_embs, drop_embs, progress=None, cancel=None):
    """Pixelated copies (same file names, in 작업/모자이크/<key>/) of the videos where somebody
    must be hidden; {original path: copy path}. Kept: faces like `keep_embs` (the chosen and the
    remembered). Hidden: everybody else; a face never seen clearly is hidden when small."""
    import cv2
    ensure_model(progress)
    eye = _Eye()
    keep = np.asarray(keep_embs, np.float32).reshape(-1, 128)
    drop = np.asarray(drop_embs, np.float32).reshape(-1, 128)
    key = hashlib.md5(keep.round(2).tobytes() + drop.round(2).tobytes()).hexdigest()[:10]
    out_dir = os.path.join(OUT_DIR, key)
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for k, p in enumerate(paths):
        if cancel and cancel():
            break
        dst = os.path.join(out_dir, os.path.basename(p))
        if os.path.exists(dst):
            result[p] = dst
            continue
        if progress:
            progress(0.02 + 0.08 * k / max(1, len(paths)), f"얼굴 가리는 중 {k + 1}/{len(paths)}")
        c = ffm.probe(p)
        fps = min(30.0, c.fps or 30.0)
        step = max(1, int(round(fps / 10)))
        # pass 1: find and follow faces (10 per second), compare the clear ones
        dets, embs, W, H, nfr = {}, {}, 0, 0, 0
        for n, (_t, img) in enumerate(_frames(p, fps, width=1080)):
            H, W = img.shape[:2]
            nfr = n + 1
            if n % step:
                continue
            dets[n] = eye.detect(img, 0.6)
            for f in dets[n]:
                if f[14] >= 0.8 and f[2] >= 36:
                    embs[(n, id(f))] = eye.emb(img, f)
        if not nfr:
            continue
        hide = []
        # every face counts, even one seen for a moment; but it must look like a face
        # (eyes level and apart, nose below them, mouth below that): no wheels, spoons or trees
        # a face followed for a while is a face (side views included); a brief one must also have
        # a face's shape (eyes level and apart, nose, mouth below): no wheels, buttons or trees
        tracks = [tr for tr in _tracks(dets, step * 10)
                  if (len(tr["f"]) >= 3 and max(f[14] for _i, f in tr["f"]) >= 0.7)
                  or any(f[14] >= 0.75 and _face_like(f) for _i, f in tr["f"])]
        verdict = {}
        for k2, tr in enumerate(tracks):
            es = [embs[(i, id(f))] for i, f in tr["f"] if (i, id(f)) in embs]
            if not es:
                verdict[k2] = None
            else:
                verdict[k2] = _kept(es, keep, drop)
                if not verdict[k2] and _unsure(es, keep, drop):
                    verdict[k2] = None          # two blurry looks are not proof of a stranger
        # a face seen only unclearly (far away, turned, looking down) takes the verdict of a
        # clearly seen face it continues from (same spot; up to 3 s for a big close face);
        # chains of unclear pieces are followed; anything still unknown is hidden: privacy first
        unknown = [k2 for k2 in verdict if verdict[k2] is None]
        for _round in range(4):
            got = {}
            for k2 in unknown:
                v = _linked_verdict(tracks[k2], tracks, verdict, step * 12, step * 30, W)
                if v is not None:
                    got[k2] = v
            if not got:
                break
            verdict.update(got)
            unknown = [k2 for k2 in unknown if k2 not in got]
        for k2, tr in enumerate(tracks):
            if not verdict[k2]:
                hide.append(tr)
        if not hide:
            continue                     # nobody to hide: the original is used
        # pass 2: pixelate them
        tmp = dst + ".part.mp4"
        enc = subprocess.Popen([ffm.ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-i", p,
                                "-map", "0:v", "-map", "1:a?", "-map_metadata", "1", "-c:v", "libx264",
                                "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                                "-shortest", tmp], stdin=subprocess.PIPE)
        for n, (_t, im0) in enumerate(_frames(p, fps, width=1080)):
            im = im0.copy()
            for tr in hide:
                fs = tr["f"]
                if n < fs[0][0] - step * 3 or n > fs[-1][0] + step * 3:
                    continue          # held a little before and after, so the cover does not flicker off
                prev = max([x for x in fs if x[0] <= n] or [fs[0]], key=lambda x: x[0])
                nxt = min([x for x in fs if x[0] >= n] or [fs[-1]], key=lambda x: x[0])
                a = 0 if nxt[0] == prev[0] else (n - prev[0]) / (nxt[0] - prev[0])
                x, y, w, h = [(1 - a) * u + a * v for u, v in zip(prev[1][:4], nxt[1][:4])]
                x0, y0 = int(max(0, x - w * 0.15)), int(max(0, y - h * 0.25))      # snug: not over a neighbour
                x1, y1 = int(min(W, x + w * 1.15)), int(min(H, y + h * 1.15))
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                b = max(4, (x1 - x0) // 9)
                roi = cv2.resize(im[y0:y1, x0:x1], (max(1, (x1 - x0) // b), max(1, (y1 - y0) // b)),
                                 interpolation=cv2.INTER_AREA)
                im[y0:y1, x0:x1] = cv2.resize(roi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            enc.stdin.write(im.tobytes())
        enc.stdin.close()
        enc.wait()
        if enc.returncode == 0:
            os.replace(tmp, dst)
            result[p] = dst
    return result
