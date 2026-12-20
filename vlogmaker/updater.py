"""'최신 버전 받기': download the newest program files and put them in place.

update.json (next to the program) says where to look:
  {"version_url": ".../version.txt", "zip_url": ".../main.zip"}
The user's own things are never touched: 작업 (analysis memory), 결과물 (videos),
bgm (their music: new built-in files are added, nothing is overwritten).
"""
import json
import os
import shutil
import urllib.request
import zipfile

from .paths import BASE, WORK_DIR

KEEP = {"작업", "결과물", "음악", ".git", "dist", "build", "오류기록.txt", "update.json"}
ADD_ONLY = {"bgm"}


def _cfg():
    try:
        with open(os.path.join(BASE, "update.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def configured():
    c = _cfg()
    return bool(c.get("version_url") and c.get("zip_url"))


def local_version():
    try:
        with open(os.path.join(BASE, "version.txt"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "0"


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "vlogmaker-updater", "Cache-Control": "no-cache"})
    return urllib.request.urlopen(req, timeout=timeout)


def _vkey(v):
    return [int(x) if x.isdigit() else 0 for x in v.replace("-", ".").split(".")]


def remote_version():
    with _get(_cfg()["version_url"] + "?nocache=1") as r:
        return r.read().decode("utf-8").strip()


def check():
    """(newer available?, local, remote)"""
    loc, rem = local_version(), remote_version()
    return _vkey(rem) > _vkey(loc), loc, rem


def _req():
    try:
        with open(os.path.join(BASE, "requirements.txt"), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def apply(progress=None):
    """Download and install. Returns True when requirements.txt changed (pip needed)."""
    os.makedirs(WORK_DIR, exist_ok=True)
    zpath = os.path.join(WORK_DIR, "업데이트.zip")
    tmp = os.path.join(WORK_DIR, "업데이트_풀기")
    with _get(_cfg()["zip_url"], timeout=120) as r, open(zpath, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(1 << 16)
            if not b:
                break
            f.write(b)
            got += len(b)
            if progress:
                progress(got, total)
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)
    # the program folder inside the zip = the one that holds vlogmaker/
    root = None
    for dp, dns, _ in os.walk(tmp):
        if "vlogmaker" in dns:
            root = dp
            break
    if root is None:
        raise RuntimeError("받은 파일에 프로그램이 없어요.")
    old_req = _req()
    for name in os.listdir(root):
        if name in KEEP:
            continue
        src, dst = os.path.join(root, name), os.path.join(BASE, name)
        if os.path.isdir(src):
            for dp, _dns, fns in os.walk(src):
                if "__pycache__" in dp:
                    continue
                rel = os.path.relpath(dp, root)
                os.makedirs(os.path.join(BASE, rel), exist_ok=True)
                for fn in fns:
                    d = os.path.join(BASE, rel, fn)
                    if name in ADD_ONLY and os.path.exists(d):
                        continue
                    shutil.copy2(os.path.join(dp, fn), d)
        else:
            shutil.copy2(src, dst)
    cleanup()
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        os.remove(zpath)
    except OSError:
        pass
    return _req() != old_req


def cleanup():
    """Delete files the current version no longer has (listed in removed.txt).
    Runs after an update and at every start, so an older updater's leftovers go too."""
    try:
        with open(os.path.join(BASE, "removed.txt"), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return
    for ln in lines:
        rel = ln.strip().replace("\\", "/")
        if not rel or rel.startswith("/") or ".." in rel.split("/") or ":" in rel:
            continue
        fp = os.path.join(BASE, *rel.split("/"))
        try:
            if os.path.isfile(fp):
                os.remove(fp)
        except OSError:
            pass
