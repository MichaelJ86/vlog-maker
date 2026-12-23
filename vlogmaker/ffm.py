"""ffmpeg helpers: find the binary, probe clips, run commands."""
import datetime as _dt
import os
import re
import shutil
import subprocess
import sys

_FFMPEG = None


def ffmpeg_bin():
    """Return a usable ffmpeg path (system ffmpeg first, then imageio-ffmpeg)."""
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    env = os.environ.get("VLOG_FFMPEG")
    if env and os.path.exists(env):
        _FFMPEG = env
        return env
    p = shutil.which("ffmpeg")
    if p:
        _FFMPEG = p
        return p
    try:
        import imageio_ffmpeg
        _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        return _FFMPEG
    except Exception:
        pass
    raise RuntimeError(
        "ffmpeg 을 찾을 수 없어요. '설치.bat' 을 먼저 실행하거나 "
        "'pip install imageio-ffmpeg' 를 해주세요.")


_NOWINDOW = 0x08000000 if sys.platform == "win32" else 0


def run(args, quiet=True):
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y"] + [str(a) for a in args]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=_NOWINDOW)
    if r.returncode != 0:
        tail = r.stderr.decode("utf-8", "replace")[-3000:]
        raise RuntimeError("ffmpeg 실패:\n" + " ".join(cmd) + "\n" + tail)
    return r


_VFR = None


def vfr():
    """Options for 'keep only real frames': -fps_mode on new ffmpeg (7+ dropped -vsync), -vsync on old."""
    global _VFR
    if _VFR is None:
        try:
            r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                "color=c=black:s=16x16:d=0.1", "-fps_mode", "vfr", "-f", "null", "-"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NOWINDOW, timeout=30)
            _VFR = ["-fps_mode", "vfr"] if r.returncode == 0 else ["-vsync", "vfr"]
        except Exception:
            _VFR = ["-vsync", "vfr"]
    return list(_VFR)


def pipe(args):
    """Run ffmpeg and return stdout bytes (for raw frame / audio decoding)."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error"] + [str(a) for a in args]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=_NOWINDOW)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg 실패: " + r.stderr.decode("utf-8", "replace")[-2000:])
    return r.stdout


VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".3gp", ".mts", ".webm"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}

_FNAME_TIME = re.compile(r"(20\d{2})(\d{2})(\d{2})[_\-]?(\d{2})(\d{2})(\d{2})")


class Clip:
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.duration = 0.0
        self.width = 0
        self.height = 0
        self.fps = 30.0
        self.rotation = 0
        self.faces = None     # from orient.py: [avg faces, biggest face]
        self.fix_rot = 0      # extra clockwise turn for footage filmed sideways (see orient.py)
        self.has_audio = False
        self.geo = None       # (lat, lon) the phone saved, if any (see places.py)
        self.time = None  # local datetime
        # analysis results
        self.t = None
        self.score = None
        self.metrics = {}

    @property
    def portrait(self):
        return self.height > self.width

    @property
    def is_slowmo_source(self):
        return self.fps >= 100

    def __repr__(self):
        return f"<Clip {self.name} {self.duration:.1f}s {self.width}x{self.height} {self.fps:.0f}fps {self.time}>"


def probe(path):
    c = Clip(path)
    r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-i", path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=_NOWINDOW)
    info = r.stderr.decode("utf-8", "replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", info)
    if m:
        c.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    vm = re.search(r"Stream #.*?Video:.*?(\d{2,5})x(\d{2,5})", info)
    if vm:
        c.width, c.height = int(vm.group(1)), int(vm.group(2))
    fm = re.search(r"(\d+(?:\.\d+)?) fps", info)
    if fm:
        c.fps = float(fm.group(1))
    rm = re.search(r"rotation of (-?\d+(?:\.\d+)?) degrees", info) or \
        re.search(r"rotate\s*:\s*(-?\d+)", info)
    if rm:
        c.rotation = int(round(float(rm.group(1)))) % 360
    if c.rotation in (90, 270):  # ffmpeg auto-rotates on decode
        c.width, c.height = c.height, c.width
    c.has_audio = bool(re.search(r"Stream #.*?Audio:", info))
    gm = re.search(r"(?:location(?:-\w+)?|ISO6709)\s*:\s*([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", info)
    if gm:
        lat, lon = float(gm.group(1)), float(gm.group(2))
        if abs(lat) > 0.01 or abs(lon) > 0.01:
            c.geo = (lat, lon)
    # capture time: file name (phone local time) > creation_time tag > mtime
    fm2 = _FNAME_TIME.search(c.name)
    if fm2:
        try:
            c.time = _dt.datetime(*[int(x) for x in fm2.groups()])
        except ValueError:
            c.time = None
    if c.time is None:
        cm = re.search(r"creation_time\s*:\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", info)
        if cm:
            utc = _dt.datetime.strptime(cm.group(1), "%Y-%m-%dT%H:%M:%S").replace(
                tzinfo=_dt.timezone.utc)
            c.time = utc.astimezone().replace(tzinfo=None)
    if c.time is None:
        c.time = _dt.datetime.fromtimestamp(os.path.getmtime(path))
    if c.duration <= 0 or c.width == 0:
        raise ValueError(f"영상을 읽을 수 없어요: {path}")
    return c


def collect_inputs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                    files.append(os.path.join(p, f))
        elif os.path.isfile(p):
            files.append(p)
    seen, out = set(), []
    for f in files:
        k = os.path.abspath(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out
