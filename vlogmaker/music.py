"""Background music.

* Built-in moods are composed from scratch every time (royalty-free).
  Each "편집 번호" (seed) gives a different key, tempo, chord progressions,
  instruments, drum groove, melody and song structure, so the same mood
  never sounds exactly the same twice.
* Any mp3/wav/m4a dropped into the `bgm` folder (or chosen in the app) can be
  used instead; it is looped/trimmed to the video length and its tempo is
  estimated so cuts can land on the beat.
"""
import json
import os

import numpy as np

from . import ffm

SR = 44100

# ----------------------------------------------------------------- harmony
QUAL = {
    "maj": [0, 4, 7], "min": [0, 3, 7], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "7": [0, 4, 7, 10], "add9": [0, 4, 7, 14], "maj9": [0, 4, 11, 14], "m9": [0, 3, 10, 14],
    "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "sus4": [0, 5, 7, 10], "9": [0, 4, 10, 14],
}

# progressions in C (root semitone, quality); one chord per bar
P = {
    "pop1": [(0, "add9"), (7, "maj"), (9, "min"), (5, "maj7")],
    "pop2": [(9, "m7"), (5, "maj7"), (0, "add9"), (7, "sus4")],
    "pop3": [(0, "maj"), (9, "m7"), (5, "maj7"), (7, "7")],
    "pop4": [(5, "maj7"), (7, "6"), (4, "m7"), (9, "m7")],
    "pop5": [(0, "maj7"), (4, "m7"), (5, "maj7"), (7, "sus4")],
    "lofi1": [(5, "maj7"), (4, "m7"), (2, "m7"), (0, "maj7")],
    "lofi2": [(2, "m9"), (7, "9"), (0, "maj9"), (0, "maj9")],
    "lofi3": [(9, "m9"), (2, "m7"), (7, "9"), (0, "maj7")],
    "lofi4": [(5, "maj9"), (4, "m7"), (9, "m9"), (9, "m7")],
    "jazz1": [(2, "m9"), (7, "9"), (0, "maj9"), (9, "7")],
    "jazz2": [(4, "m7"), (9, "7"), (2, "m7"), (7, "7")],
    "jazz3": [(0, "maj7"), (9, "m7"), (2, "m9"), (7, "9")],
    "bossa1": [(0, "maj7"), (2, "9"), (2, "m7"), (7, "9")],
    "bossa2": [(0, "6"), (9, "m7"), (2, "m9"), (7, "7")],
    "bossa3": [(5, "maj7"), (5, "m6"), (0, "maj7"), (9, "7")],
    "dream1": [(0, "maj9"), (9, "m9"), (5, "maj9"), (7, "6")],
    "dream2": [(5, "maj9"), (0, "add9"), (7, "sus4"), (9, "m9")],
    "minor1": [(9, "m9"), (5, "maj7"), (0, "add9"), (7, "sus4")],
    "minor2": [(9, "m7"), (2, "m7"), (4, "m7"), (9, "m7")],
    "xmas1": [(0, "maj"), (9, "m7"), (5, "maj"), (7, "7")],
    "xmas2": [(0, "maj7"), (9, "7"), (2, "m7"), (7, "7")],
    "xmas3": [(5, "maj"), (7, "7"), (0, "maj"), (9, "min")],
}

MOODS = {
    "cozy": dict(label="포근한 로파이 (따뜻한 일상)", bpm=(72, 84), swing=(0.08, 0.16),
                 progs=["lofi1", "lofi2", "lofi3", "lofi4", "pop4"], comp=["ep", "ep", "piano"],
                 lead=["ep", "vibes", "piano"], bass="root", drums=["lofi", "lofi2"],
                 extras=[], lowpass=(4200, 6000)),
    "rainy": dict(label="비 오는 날 감성 (잔잔, 저녁)", bpm=(62, 72), swing=(0.05, 0.12),
                  progs=["minor1", "minor2", "lofi3", "lofi4"], comp=["ep", "piano"],
                  lead=["piano", "vibes"], bass="soft", drums=["lofi_soft", "none"],
                  extras=["rain"], lowpass=(3800, 5200)),
    "bright": dict(label="산뜻한 어쿠스틱 (나들이, 카페)", bpm=(98, 110), swing=(0.0, 0.05),
                   progs=["pop1", "pop3", "pop5", "pop4"], comp=["strum", "pluck"],
                   lead=["glock", "whistle", "bell"], bass="octave", drums=["acoustic", "acoustic2"],
                   extras=[], lowpass=(8000, 11000)),
    "ukulele": dict(label="발랄한 우쿨렐레 (아이, 놀이)", bpm=(112, 126), swing=(0.12, 0.2),
                    progs=["pop1", "pop3", "xmas1", "pop5"], comp=["uke"],
                    lead=["glock", "whistle"], bass="bouncy", drums=["claps", "claps2"],
                    extras=[], lowpass=(10000, 13000)),
    "jazzcafe": dict(label="재즈 카페 (브런치, 데이트)", bpm=(104, 124), swing=(0.28, 0.34),
                     progs=["jazz1", "jazz2", "jazz3", "lofi2"], comp=["ep_stab", "piano_stab"],
                     lead=["vibes", "piano"], bass="walking", drums=["jazz"],
                     extras=[], lowpass=(7000, 9000)),
    "bossa": dict(label="보사노바 (여행, 여름)", bpm=(104, 116), swing=(0.0, 0.03),
                  progs=["bossa1", "bossa2", "bossa3"], comp=["nylon"],
                  lead=["flute", "vibes"], bass="bossa", drums=["bossa"],
                  extras=[], lowpass=(8000, 10000)),
    "citypop": dict(label="시티팝 (신나는 드라이브)", bpm=(108, 118), swing=(0.0, 0.04),
                    progs=["pop4", "jazz3", "pop2", "lofi1"], comp=["ep_stab"],
                    lead=["synth", "bell"], bass="funky", drums=["pop", "pop2"],
                    extras=[], lowpass=(11000, 14000)),
    "piano": dict(label="잔잔한 피아노 (감동, 가족)", bpm=(64, 76), swing=(0.0, 0.0),
                  progs=["pop1", "pop2", "pop4", "dream2"], comp=["piano_arp"],
                  lead=["piano"], bass="none", drums=["none"],
                  extras=[], lowpass=(9000, 12000)),
    "dreamy": dict(label="몽글몽글 드림팝 (감성, 밤)", bpm=(66, 76), swing=(0.0, 0.0),
                   progs=["dream1", "dream2", "minor1"], comp=["pad"],
                   lead=["bell", "glock"], bass="soft", drums=["soft", "none"],
                   extras=[], lowpass=(6000, 8000)),
    "musicbox": dict(label="오르골 왈츠 (아기, 추억)", bpm=(84, 98), swing=(0.0, 0.0), meter=3,
                     progs=["pop1", "pop3", "dream2", "xmas1"], comp=["musicbox_arp"],
                     lead=["musicbox"], bass="none", drums=["none"],
                     extras=["pad_bed"], lowpass=(10000, 13000)),
    "morning": dict(label="아침 햇살 (산책, 소풍)", bpm=(88, 98), swing=(0.0, 0.08),
                    progs=["pop1", "pop5", "pop3", "pop4"], comp=["piano_arp", "pluck"],
                    lead=["whistle", "flute", "glock"], bass="root", drums=["brush", "soft"],
                    extras=[], lowpass=(9000, 12000)),
    "christmas": dict(label="크리스마스 종소리 (연말, 겨울)", bpm=(92, 104), swing=(0.1, 0.2),
                      progs=["xmas1", "xmas2", "xmas3"], comp=["ep", "pluck", "piano"],
                      lead=["bell", "glock", "piano", "ep"], bass="root", drums=["sleigh", "brush"],
                      extras=[], lowpass=(6500, 8500)),
}


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def variant(mood, seed):
    """Everything that makes this seed's version different. Deterministic."""
    cfg = MOODS[mood]
    r = np.random.default_rng([int(seed), 7919])
    progs = list(cfg["progs"])
    r.shuffle(progs)
    return dict(
        bpm=float(r.uniform(*cfg["bpm"])),
        swing=float(r.uniform(*cfg["swing"])),
        transpose=int(r.integers(-4, 5)),
        prog_a=progs[0], prog_b=progs[1 % len(progs)],
        comp=str(r.choice(cfg["comp"])), lead=str(r.choice(cfg["lead"])),
        drums=str(r.choice(cfg["drums"])),
        density=float(r.uniform(0.35, 0.65)),
        lowpass=float(r.uniform(*cfg["lowpass"])),
        meter=cfg.get("meter", 4),
    )


def tempo(mood, seed):
    return variant(mood, seed)["bpm"]


# ----------------------------------------------------------------- instruments
def _env(n, a=0.005, r=0.08, dec=None):
    t = np.arange(n) / SR
    e = np.ones(n)
    na = max(1, min(n, int(a * SR)))
    e[:na] = np.linspace(0, 1, na)
    if dec:
        e *= np.exp(-t / dec)
    nr = min(n, int(r * SR))
    if nr > 0:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def _t(n):
    return np.arange(n) / SR


def ep(f, dur, rng):
    n = int((dur + 0.6) * SR)
    t = _t(n)
    idx = 1.8 * np.exp(-t * 4) + 0.25
    x = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    x += 0.25 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 6)
    x *= 1 + 0.08 * np.sin(2 * np.pi * 4.5 * t)
    return x * _env(n, 0.004, 0.25, dec=1.4)


def piano(f, dur, rng):
    n = int((dur + 1.0) * SR)
    t = _t(n)
    x = np.zeros(n)
    B = 0.0004
    for k in range(1, 9):
        fk = f * k * np.sqrt(1 + B * k * k)
        if fk > 12000:
            break
        x += (0.7 ** (k - 1)) * np.sin(2 * np.pi * fk * t) * np.exp(-t * (1.1 + 0.9 * k) * (f / 400) ** 0.3)
    x *= _env(n, 0.003, 0.3)
    m = min(n, 300)
    x[:m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / 40) * 0.05
    return 0.8 * x


def bell(f, dur, rng):
    n = int((dur + 1.2) * SR)
    t = _t(n)
    idx = 3.0 * np.exp(-t * 5) + 0.4
    x = np.sin(2 * np.pi * f * t + 0.6 * idx * np.sin(2 * np.pi * 3.5 * f * t))
    x += 0.3 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t * 3)
    return x * _env(n, 0.002, 0.3, dec=0.9)


def glock(f, dur, rng):
    n = int((dur + 0.9) * SR)
    t = _t(n)
    x = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t * 8) \
        + 0.2 * np.sin(2 * np.pi * 5.4 * f * t) * np.exp(-t * 14)
    return 0.8 * x * _env(n, 0.001, 0.2, dec=0.6)


def musicbox(f, dur, rng):
    n = int((dur + 1.0) * SR)
    t = _t(n)
    x = np.sin(2 * np.pi * f * t + 0.8 * np.exp(-t * 10) * np.sin(2 * np.pi * 4 * f * t))
    x += 0.25 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-t * 6)
    return 0.8 * x * _env(n, 0.001, 0.2, dec=0.7)


def vibes(f, dur, rng):
    n = int((dur + 1.0) * SR)
    t = _t(n)
    x = np.sin(2 * np.pi * f * t) + 0.15 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 10)
    x *= 1 + 0.25 * np.sin(2 * np.pi * 5.5 * t)
    return x * _env(n, 0.002, 0.3, dec=1.1)


def flute(f, dur, rng):
    n = int((dur + 0.15) * SR)
    t = _t(n)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5 * t) * np.clip(t * 3, 0, 1)
    ph = 2 * np.pi * f * np.cumsum(vib) / SR
    x = np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph)
    return 0.6 * (x + rng.normal(0, 1, n) * 0.03) * _env(n, 0.06, 0.12)


def whistle(f, dur, rng):
    n = int((dur + 0.1) * SR)
    t = _t(n)
    vib = 1 + 0.01 * np.sin(2 * np.pi * 6 * t) * np.clip(t * 4, 0, 1)
    ph = 2 * np.pi * f * np.cumsum(vib) / SR
    return 0.5 * np.sin(ph) * _env(n, 0.03, 0.08)


def synth(f, dur, rng):
    n = int((dur + 0.2) * SR)
    t = _t(n)
    x = np.zeros(n)
    for k in range(1, 9):
        x += np.sin(2 * np.pi * f * k * t * (1 + 0.002 * (k % 2))) / k * np.exp(-t * k * 0.6)
    return 0.4 * x * _env(n, 0.015, 0.12)


def _ks(f, dur, rng, smooth=1, decay=0.997):
    n = int((dur + 0.8) * SR)
    N = max(2, int(SR / f))
    y = np.zeros(n + N)
    seed = rng.uniform(-1, 1, N)
    for _ in range(smooth):
        seed = np.convolve(seed, [0.5, 0.5], mode="same")
    y[:N] = seed
    for s in range(N, n + N, N):
        prev = y[s - N:s]
        nxt = 0.5 * (prev + np.concatenate([prev[1:], prev[-1:]])) * decay
        k = min(N, n + N - s)
        y[s:s + k] = nxt[:k]
    return y[:n] * _env(n, 0.003, 0.2)


def pluck(f, dur, rng):
    return _ks(f, dur, rng, 1, 0.997)


def nylon(f, dur, rng):
    return 1.2 * _ks(f, dur, rng, 3, 0.996)


def uke(f, dur, rng):
    return _ks(f, min(dur, 0.6), rng, 1, 0.993)


def pad(f, dur, rng):
    n = int((dur + 1.0) * SR)
    t = _t(n)
    x = np.zeros(n)
    for det in (-0.004, 0.0, 0.005):
        ff = f * (1 + det)
        for h in range(1, 7):
            x += np.sin(2 * np.pi * ff * h * t + rng.uniform(0, 6.28)) / (h ** 1.6)
    return 0.35 * x * _env(n, 0.7, 0.9)


def bass_tone(f, dur, rng, pluck_=False):
    n = int((dur + 0.1) * SR)
    t = _t(n)
    x = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 5)
    if pluck_:
        x += 0.25 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 12)
    return 0.8 * x * _env(n, 0.008, 0.06, dec=1.0 if pluck_ else 1.4)


LEADS = dict(ep=ep, piano=piano, bell=bell, glock=glock, musicbox=musicbox, vibes=vibes,
             flute=flute, whistle=whistle, synth=synth)
LEAD_OCT = dict(ep=0, piano=12, bell=12, glock=24, musicbox=24, vibes=12, flute=12, whistle=24, synth=12)
LEAD_GAIN = dict(ep=0.2, piano=0.2, bell=0.09, glock=0.075, musicbox=0.12, vibes=0.15,
                 flute=0.18, whistle=0.11, synth=0.12)


# ----------------------------------------------------------------- drums
def _band(x, lo, hi):
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    X[(fr < lo) | (fr > hi)] = 0
    return np.fft.irfft(X, len(x))


def _noise_hit(rng, dur, lo, hi, dec):
    n = int(dur * SR)
    nz = _band(rng.normal(0, 1, n), lo, hi)
    nz /= np.abs(nz).max() + 1e-9
    return nz * np.exp(-_t(n) * dec)


def kick(rng, soft=1.0):
    n = int(0.45 * SR)
    t = _t(n)
    f = 45 + 80 * np.exp(-t * 28)
    return 0.45 * soft * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def snare(rng, brush=False):
    n = int((0.35 if brush else 0.25) * SR)
    t = _t(n)
    nz = _noise_hit(rng, n / SR, 1500 if brush else 900, 9000, 9 if brush else 18)
    body = 0 if brush else 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return (nz + body) * (0.5 if brush else 0.8)


def hat(rng, open_=False):
    return 0.35 * _noise_hit(rng, 0.25 if open_ else 0.06, 6000, 16000, 14 if open_ else 60)


def ride(rng):
    n = int(0.7 * SR)
    t = _t(n)
    x = _noise_hit(rng, 0.7, 4000, 14000, 5) * 0.5
    for fr in (3150, 4720, 6370):
        x += 0.2 * np.sin(2 * np.pi * fr * t) * np.exp(-t * 4)
    return 0.22 * x


def rim(rng):
    n = int(0.06 * SR)
    t = _t(n)
    return 0.35 * (np.sin(2 * np.pi * 1700 * t) * np.exp(-t * 90) + 0.4 * _noise_hit(rng, 0.06, 2000, 6000, 80))


def shaker(rng):
    n = int(0.09 * SR)
    e = np.sin(np.pi * np.arange(n) / n) ** 2
    nz = _band(rng.normal(0, 1, n), 5000, 14000)
    return 0.18 * nz / (np.abs(nz).max() + 1e-9) * e


def sleigh(rng):
    n = int(0.22 * SR)
    t = _t(n)
    x = np.zeros(n)
    for _ in range(6):
        fr = rng.uniform(3500, 7500)
        off = int(rng.uniform(0, 0.03) * SR)
        x[off:] += np.sin(2 * np.pi * fr * t[: n - off]) * np.exp(-t[: n - off] * 30)
    x += 0.4 * _noise_hit(rng, 0.22, 7000, 15000, 0)
    return 0.18 * x * np.exp(-t * 12)


def clap(rng):
    n = int(0.2 * SR)
    t = _t(n)
    nz = _band(rng.normal(0, 1, n), 1000, 6000)
    nz /= np.abs(nz).max() + 1e-9
    e = np.exp(-t * 30)
    for d in (0.008, 0.016):
        k = int(d * SR)
        e[k:] += 0.6 * np.exp(-t[: n - k] * 30)
    return 0.5 * nz * e


def _groove(name, e8, steps, rng):
    """Drum hits on one eighth-note step: list of (instrument, gain, pan)."""
    hits = []
    last = steps - 1
    if name in ("lofi", "lofi2", "lofi_soft"):
        soft = 0.6 if name == "lofi_soft" else 1.0
        if e8 in ((0, 5) if name != "lofi2" else (0, 3, 5)):
            hits.append(("kick", 0.9 * soft, 0))
        if e8 in (2, 6):
            hits.append(("brush", 0.35 * soft, 0.1))
        hits.append(("hat", (0.25 if e8 % 2 else 0.4) * soft, 0.35))
    elif name in ("acoustic", "acoustic2"):
        if e8 in ((0, 3, 4) if name == "acoustic" else (0, 4, 5)):
            hits.append(("kick", 0.9, 0))
        if e8 in (2, 6):
            hits.append(("clap" if name == "acoustic" else "snare", 0.35, 0.05))
        hits.append(("hat_open" if e8 == last else "hat", 0.3, -0.3))
    elif name in ("claps", "claps2"):
        if e8 in (0, 4) or (name == "claps2" and e8 == 7):
            hits.append(("kick", 0.8, 0))
        if e8 in (2, 6):
            hits.append(("clap", 0.4, 0.1))
        hits.append(("shaker", 0.8 if e8 % 2 else 1.0, 0.4))
    elif name == "jazz":
        if e8 in (0, 2, 3, 4, 6, 7) and not (e8 in (3, 7) and rng.random() < 0.5):
            hits.append(("ride", 0.9, 0.3))
        if e8 in (2, 6):
            hits.append(("hat", 0.3, -0.2))
        if e8 == 0 and rng.random() < 0.5:
            hits.append(("kick", 0.5, 0))
        if rng.random() < 0.12:
            hits.append(("brush", 0.18, 0.1))
    elif name == "bossa":
        if e8 in (0, 3, 4, 7):
            hits.append(("kick", 0.55, 0))
        if e8 in (0, 3, 6) or (e8 == 2 and rng.random() < 0.5):
            hits.append(("rim", 0.5, -0.2))
        hits.append(("shaker", 0.8, 0.4))
    elif name in ("pop", "pop2"):
        if e8 in (0, 4) or (name == "pop2" and e8 in (3, 7)):
            hits.append(("kick", 1.0, 0))
        if e8 in (2, 6):
            hits.append(("snare", 0.4, 0.05))
        hits.append(("hat_open" if e8 % 2 else "hat", 0.25, -0.3))
    elif name == "soft":
        if e8 == 0:
            hits.append(("kick", 0.6, 0))
        if e8 == 4:
            hits.append(("brush", 0.2, 0))
    elif name == "brush":
        if e8 in (0, 4):
            hits.append(("kick", 0.5, 0))
        if e8 in (2, 6):
            hits.append(("brush", 0.28, 0.1))
        hits.append(("shaker", 0.6, 0.4))
    elif name == "sleigh":
        if e8 in (0, 4):
            hits.append(("kick", 0.75, 0))
        if e8 in (2, 6):
            hits.append(("brush", 0.3, 0))
        if e8 % 2 == 0:                       # quarter notes only, and quiet
            hits.append(("sleigh", 0.4, 0.45))
    return hits


DRUMS = dict(kick=kick, brush=lambda r: snare(r, True), snare=snare, hat=hat,
             hat_open=lambda r: hat(r, True), clap=clap, ride=ride, rim=rim,
             shaker=shaker, sleigh=sleigh)


# ----------------------------------------------------------------- mixing
class Mixer:
    def __init__(self, n):
        self.L = np.zeros(n)
        self.R = np.zeros(n)
        self.sendL = np.zeros(n)
        self.sendR = np.zeros(n)

    def add(self, x, t, gain=1.0, pan=0.0, rev=0.2):
        i = int(t * SR)
        if i >= len(self.L) or i < 0:
            return
        x = x[: len(self.L) - i] * gain
        gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        self.L[i:i + len(x)] += x * gl
        self.R[i:i + len(x)] += x * gr
        if rev:
            self.sendL[i:i + len(x)] += x * gl * rev
            self.sendR[i:i + len(x)] += x * gr * rev


def _conv(x, ir, block=1 << 17):
    nfft = 1
    while nfft < block + len(ir):
        nfft <<= 1
    H = np.fft.rfft(ir, nfft)
    out = np.zeros(len(x) + len(ir))
    for s in range(0, len(x), block):
        seg = x[s:s + block]
        y = np.fft.irfft(np.fft.rfft(seg, nfft) * H, nfft)[: len(seg) + len(ir)]
        out[s:s + len(y)] += y
    return out[: len(x)]


def _lowpass(x, cutoff):
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / np.sqrt(1 + (fr / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def _voice(prog, transpose):
    """Chord list -> MIDI voicings kept in a comfortable middle range."""
    out = []
    for root, q in prog:
        r = 48 + (root + transpose) % 12
        notes = []
        for iv in QUAL[q]:
            p = r + iv
            while p < 55:
                p += 12
            while p > 74:
                p -= 12
            notes.append(p)
        out.append(dict(root=r - 12 if r > 50 else r, notes=sorted(set(notes)),
                        pcs={(r + i) % 12 for i in QUAL[q]}))
    return out


def _structure(nbars):
    """Song form sized to the video: intro, A, B, A', break, B', ..., outro."""
    if nbars <= 10:
        return ["intro"] + ["A"] * max(1, nbars - 2) + ["outro"]
    secs = ["intro", "intro"]
    order = ["A", "B", "A2", "break", "B2", "A2", "B"]
    i = 0
    while len(secs) < nbars - 2:
        name = order[i % len(order)]
        size = 2 if name == "break" else 8
        secs += [name] * min(size, nbars - 2 - len(secs))
        i += 1
    return secs + ["outro", "outro"]


def generate(mood, duration, seed=0):
    """Compose `duration` seconds of music. Returns (stereo float32 array, bpm)."""
    cfg = MOODS[mood]
    v = variant(mood, seed)
    rng = np.random.default_rng([int(seed), 104729])
    bpm, meter = v["bpm"], v["meter"]
    beat = 60.0 / bpm
    bar = meter * beat
    steps = meter * 2
    nbars = int(np.ceil(duration / bar)) + 1
    n = int((nbars * bar + 3) * SR)
    mx = Mixer(n)
    tr = v["transpose"]
    key = 60 + tr
    scale = [0, 2, 4, 5, 7, 9, 11]
    sw = v["swing"]
    chords_a = _voice(P[v["prog_a"]], tr)
    chords_b = _voice(P[v["prog_b"]], tr)
    form = _structure(nbars)

    def eighth(k):
        b, half = divmod(k, 2)
        return b * beat + half * beat * (0.5 + sw)

    def make_motif(chs):
        notes, last = [], key + 7
        for barno, ch in enumerate(chs[:2]):
            for e8 in range(steps):
                strong = e8 % 2 == 0
                if rng.random() < (v["density"] + 0.15 if strong else v["density"] - 0.15):
                    if strong and rng.random() < 0.7:
                        cand = [key + 12 * o + ((pc - key) % 12) for o in (0, 1) for pc in ch["pcs"]]
                    else:
                        cand = [key + 12 * o + s for o in (0, 1) for s in scale]
                    cand = [c for c in cand if key - 1 <= c <= key + 16]
                    cand.sort(key=lambda c: abs(c - last) + rng.uniform(0, 3))
                    p = cand[0] if rng.random() < 0.75 else cand[min(2, len(cand) - 1)]
                    last = p
                    notes.append((barno * steps + e8, p, 1 if rng.random() < 0.6 else 2))
        return notes

    motifs = {}
    lead_fn = LEADS[v["lead"]]
    comp = v["comp"]
    for b in range(nbars):
        t0 = b * bar
        sec = form[b] if b < len(form) else "outro"
        prog = chords_b if sec.startswith("B") else chords_a
        ch = prog[b % len(prog)]
        drums_on = sec not in ("intro", "outro", "break") and v["drums"] != "none"
        phrase_end = (b + 1 < len(form) and form[b + 1] != sec) or b % 8 == 7

        # ---- accompaniment
        if comp in ("ep", "piano"):
            fn = ep if comp == "ep" else piano
            hits = [0, 2.5] if sec not in ("intro", "break") and meter == 4 else [0]
            for hit in hits:
                for i, p in enumerate(ch["notes"]):
                    mx.add(fn(mtof(p + (12 if comp == "ep" else 0)), beat * 2, rng),
                           t0 + hit * beat + i * 0.012, 0.12, pan=-0.2 + 0.13 * i, rev=0.35)
        elif comp in ("ep_stab", "piano_stab"):
            fn = ep if comp == "ep_stab" else piano
            pat = [0, 3, 5] if rng.random() < 0.5 else [1, 3, 6]
            for e8 in pat:
                for i, p in enumerate(ch["notes"]):
                    mx.add(fn(mtof(p + 12), beat * 0.6, rng), t0 + eighth(e8) + i * 0.006,
                           0.1, pan=-0.25 + 0.15 * i, rev=0.3)
        elif comp == "nylon":   # bossa: syncopated chord stabs
            for e8 in ((0, 3, 5, 6) if b % 2 == 0 else (0, 2, 5)):
                for i, p in enumerate(ch["notes"][1:]):
                    mx.add(nylon(mtof(p), beat * 0.6, rng), t0 + eighth(e8) + i * 0.008, 0.18,
                           pan=0.2, rev=0.25)
        elif comp in ("pluck", "musicbox_arp", "piano_arp"):
            fn = dict(pluck=pluck, musicbox_arp=musicbox, piano_arp=piano)[comp]
            up = ch["notes"] + [ch["notes"][0] + 12]
            pats = [[0, 1, 2, 3, 4, 3, 2, 1], [0, 2, 1, 3, 2, 4, 3, 2], [0, 2, 4, 2, 3, 1, 2, 4]]
            pat = pats[(b // 4 + int(seed)) % len(pats)][:steps]
            oct_ = dict(pluck=12, musicbox_arp=24, piano_arp=0)[comp]
            g = dict(pluck=0.3, musicbox_arp=0.12, piano_arp=0.17)[comp]
            for e8, k in enumerate(pat):
                mx.add(fn(mtof(up[k % len(up)] + oct_), beat, rng), t0 + eighth(e8), g,
                       pan=0.3 if e8 % 2 else -0.3, rev=0.35)
            if comp == "piano_arp":
                mx.add(piano(mtof(ch["root"]), bar, rng), t0, 0.2, rev=0.3)
        elif comp in ("strum", "uke"):
            fn = pluck if comp == "strum" else uke
            notes = ch["notes"] if comp == "strum" else [p + 12 for p in ch["notes"]]
            pat = [(0, 1), (2, 1), (3, -1), (5, -1), (6, 1), (7, -1)]
            pat = [(e, d) for e, d in pat if e < steps]
            if sec in ("intro", "break"):
                pat = [(0, 1)]
            for e8, d in pat:
                order = notes if d > 0 else notes[::-1]
                for i, p in enumerate(order):
                    mx.add(fn(mtof(p), beat, rng), t0 + eighth(e8) + i * 0.014,
                           0.13 if d > 0 else 0.09, pan=-0.25 + 0.15 * i, rev=0.2)
        elif comp == "pad":
            for i, p in enumerate(ch["notes"]):
                mx.add(pad(mtof(p + 12), bar, rng), t0, 0.07, pan=-0.5 + 0.33 * i, rev=0.5)
            for e8 in range(steps):
                if rng.random() < 0.5:
                    p = ch["notes"][rng.integers(len(ch["notes"]))] + 24
                    mx.add(bell(mtof(p), beat, rng), t0 + eighth(e8), 0.028,
                           pan=rng.uniform(-0.6, 0.6), rev=0.6)
        if "pad_bed" in cfg["extras"]:
            for i, p in enumerate(ch["notes"]):
                mx.add(pad(mtof(p), bar, rng), t0, 0.035, pan=-0.4 + 0.27 * i, rev=0.5)

        # ---- bass
        bs = cfg["bass"]
        root = ch["root"]
        fifth = root + 7
        low5 = fifth - 12 if fifth - 12 > 30 else fifth
        if sec != "intro" and bs != "none":
            if bs == "root":
                for bt, ln in ([(0, 1.5), (2.5, 1.0)] if meter == 4 else [(0, 2.5)]):
                    mx.add(bass_tone(mtof(root), ln * beat, rng), t0 + bt * beat, 0.22, rev=0.05)
            elif bs == "soft":
                mx.add(bass_tone(mtof(root), bar * 0.9, rng), t0, 0.18, rev=0.05)
            elif bs == "octave":
                for e8 in (0, 3, 4, 6):
                    mx.add(bass_tone(mtof(root + (12 if e8 == 6 else 0)), beat * 0.8, rng, True),
                           t0 + eighth(e8), 0.2, rev=0.05)
            elif bs == "bouncy":
                for bt in range(meter):
                    mx.add(bass_tone(mtof(root if bt % 2 == 0 else fifth), beat * 0.45, rng, True),
                           t0 + bt * beat, 0.2, rev=0.05)
            elif bs == "walking":
                nxt = prog[(b + 1) % len(prog)]["root"]
                line = [root, root + (3 if (root + 3) % 12 in ch["pcs"] else 4), fifth,
                        nxt + (1 if rng.random() < 0.5 else -1)]
                for bt, p in enumerate(line[:meter]):
                    mx.add(bass_tone(mtof(p), beat * 0.9, rng, True), t0 + bt * beat, 0.22, rev=0.05)
            elif bs == "bossa":
                for bt, p, ln in ((0, root, 1.4), (1.5, low5, 0.5), (2, low5, 1.4), (3.5, root, 0.5)):
                    mx.add(bass_tone(mtof(p), ln * beat, rng, True), t0 + bt * beat, 0.2, rev=0.05)
            elif bs == "funky":
                for e8 in range(steps):
                    if e8 in (0, 2, 3, 5, 6) or rng.random() < 0.2:
                        mx.add(bass_tone(mtof(root + (12 if e8 in (3, 7) else 0)), beat * 0.35, rng, True),
                               t0 + eighth(e8), 0.2, rev=0.03)

        # ---- drums, with a small fill at the end of each phrase
        if drums_on and b != nbars - 1:
            for e8 in range(steps):
                for name, g, pan in _groove(v["drums"], e8, steps, rng):
                    mx.add(DRUMS[name](rng), t0 + eighth(e8), g, pan=pan, rev=0.12)
            if phrase_end and v["drums"] != "soft":
                brushy = v["drums"] in ("lofi", "lofi2", "lofi_soft", "jazz", "brush", "bossa")
                for e8 in (steps - 2, steps - 1):
                    for k in (0, 0.5):
                        mx.add(snare(rng, brush=brushy), t0 + eighth(e8) + k * beat * 0.5,
                               0.15 + 0.05 * k, pan=-0.1, rev=0.2)

        # ---- melody: a motif per section, varied on repeats, rests now and then
        if sec in ("A", "B", "A2", "B2"):
            mk = sec[0]
            name = mk + ("2" if sec.endswith("2") else "")
            if mk not in motifs:
                motifs[mk] = make_motif(prog)
            if name not in motifs:
                motifs[name] = [(s, p + (int(rng.choice([-2, 0, 0, 2])) if rng.random() < 0.35 else 0), d)
                                for s, p, d in motifs[mk]]
            m = motifs[name]
            half = b % 2
            if not ((b % 8) in (6, 7) and rng.random() < 0.5):
                for s, p, d in m:
                    if s // steps != half or rng.random() < 0.08:
                        continue
                    if phrase_end and s % steps >= steps - 2:   # land on a chord tone
                        p = min([key + ((pc - key) % 12) + 12 * o for pc in ch["pcs"] for o in (0, 1)],
                                key=lambda c: abs(c - p))
                    mx.add(lead_fn(mtof(p + LEAD_OCT[v["lead"]]), beat * 0.5 * d + 0.1, rng),
                           t0 + eighth(s % steps), LEAD_GAIN[v["lead"]], pan=0.15, rev=0.45)

    # ---- ambience, reverb, tone, master
    tir = _t(int(2.2 * SR))
    irs = []
    for _ in range(2):
        ir = rng.normal(0, 1, len(tir)) * np.exp(-tir / 0.45)
        ir[: int(0.02 * SR)] = 0
        irs.append(ir / np.sqrt((ir ** 2).sum()))
    L = mx.L + 0.6 * _conv(mx.sendL, irs[0])
    R = mx.R + 0.6 * _conv(mx.sendR, irs[1])
    if "crackle" in cfg["extras"]:
        cr = np.zeros(n)
        idx = rng.integers(0, n, int(n / SR * 25))
        cr[idx] = rng.uniform(-1, 1, len(idx))
        cr = np.convolve(cr, np.exp(-np.arange(40) / 6), mode="same") * 0.03
        hiss = _band(rng.normal(0, 1, n), 2000, 12000) * 0.004
        L += cr + hiss
        R += np.roll(cr, 37) + hiss
    if "rain" in cfg["extras"]:
        peak = max(np.abs(L).max(), np.abs(R).max()) + 1e-9
        for arr in (L, R):
            rain = _band(rng.normal(0, 1, n), 300, 2500)
            rain *= 1 + 0.3 * np.sin(2 * np.pi * 0.07 * _t(n) + rng.uniform(0, 6))
            arr += rain / (np.abs(rain).max() + 1e-9) * peak * 0.05
    L = _lowpass(L, v["lowpass"])
    R = _lowpass(R, v["lowpass"])
    st = np.stack([L, R], 1)
    st /= np.abs(st).max() + 1e-9
    st = np.tanh(st * 1.6) / np.tanh(1.6)
    st = st[: int((duration + 0.5) * SR)]
    fi = min(len(st), int(0.05 * SR))
    st[:fi] *= np.linspace(0, 1, fi)[:, None]
    fo = min(len(st), int(3.0 * SR))
    st[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
    return (st * 0.85).astype(np.float32), bpm


LEAD_KO = dict(ep="일렉 피아노", piano="피아노", bell="벨", glock="글로켄슈필", musicbox="오르골",
               vibes="비브라폰", flute="플루트", whistle="휘파람", synth="신스")


def describe(mood, seed):
    v = variant(mood, seed)
    return f"{MOODS[mood]['label']} · {round(v['bpm'])}bpm · 멜로디 {LEAD_KO.get(v['lead'], v['lead'])}"


def write_wav(path, st):
    import wave
    pcm = (np.clip(st, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def estimate_bpm(path):
    """Rough tempo estimate for a user's music file (onset autocorrelation)."""
    try:
        raw = ffm.pipe(["-i", path, "-t", "60", "-vn", "-ac", "1", "-ar", "11025", "-f", "s16le", "-"])
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        hop = 256
        m = len(a) // hop
        e = np.sqrt((a[: m * hop].reshape(m, hop) ** 2).mean(1))
        on = np.maximum(np.diff(np.log1p(e * 100)), 0)
        on -= on.mean()
        ac = np.correlate(on, on, "full")[len(on) - 1:]
        lags = np.arange(len(ac)) / (11025 / hop)
        valid = (lags > 60 / 160) & (lags < 60 / 65)
        return float(60 / lags[valid][np.argmax(ac[valid])])
    except Exception:
        return 90.0


def prepare(choice, duration, workdir, seed=0, bgm_dir=None):
    """Return (audio_path, bpm, label) for a mood name, a music file, or "none"."""
    if not choice or choice == "none":
        return None, 90.0, "배경음악 없음"
    if isinstance(choice, (list, tuple)):       # several songs, one after another
        return prepare_playlist(choice, duration, workdir)
    if choice in MOODS:
        out = os.path.join(workdir, f"bgm_{choice}_{seed}.wav")
        st, bpm = generate(choice, duration, seed=seed)
        write_wav(out, st)
        return out, bpm, describe(choice, seed)
    path = choice
    if not os.path.isabs(path) and bgm_dir and os.path.exists(os.path.join(bgm_dir, path)):
        path = os.path.join(bgm_dir, path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"배경음악 파일이 없어요: {choice}")
    bpm = estimate_bpm(path)
    out = os.path.join(workdir, "bgm_user.wav")
    ffm.run(["-stream_loop", "-1", "-i", path, "-t", f"{duration + 0.5:.2f}",
             "-af", f"afade=t=in:d=0.5,afade=t=out:st={max(0, duration - 3):.2f}:d=3",
             "-ar", str(SR), "-ac", "2", out])
    return out, bpm, os.path.basename(path)


def prepare_playlist(items, duration, workdir, xf=2.5):
    """[(path, seconds)] -> one track; each song fades into the next over `xf` seconds."""
    if len(items) == 1:
        return prepare(items[0][0], duration, workdir)
    parts = []
    for k, (path, secs) in enumerate(items):
        last = k == len(items) - 1
        L = max(4.0, duration + 0.5 - sum(s for _p, s in items[:-1])) if last else secs + xf
        out = os.path.join(workdir, f"bgm_part{k}.wav")
        fade = f"afade=t=out:st={max(0, L - 3):.2f}:d=3" if last else f"afade=t=out:st={L - xf:.2f}:d={xf}"
        ffm.run(["-stream_loop", "-1", "-i", path, "-t", f"{L:.2f}", "-af",
                 ("afade=t=in:d=0.5," if k == 0 else "") + fade, "-ar", str(SR), "-ac", "2", out])
        parts.append(out)
    args = []
    for f in parts:
        args += ["-i", f]
    fc, cur = [], "0:a"
    for j in range(1, len(parts)):
        fc.append(f"[{cur}][{j}:a]acrossfade=d={xf}:c1=tri:c2=tri[m{j}]")
        cur = f"m{j}"
    out = os.path.join(workdir, "bgm_user.wav")
    ffm.run(args + ["-filter_complex", ";".join(fc), "-map", f"[{cur}]", "-t", f"{duration + 0.5:.2f}", out])
    bpm = estimate_bpm(items[0][0])
    names = " → ".join(os.path.splitext(os.path.basename(p))[0] for p, _s in items)
    return out, bpm, names


def list_user_music(bgm_dir):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return []
    return sorted(f for f in os.listdir(bgm_dir)
                  if os.path.splitext(f)[1].lower() in ffm.AUDIO_EXT)


if __name__ == "__main__":
    import sys
    mood = sys.argv[1] if len(sys.argv) > 1 else "cozy"
    sd = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    st, bpm = generate(mood, float(sys.argv[2]) if len(sys.argv) > 2 else 30, seed=sd)
    write_wav(f"demo_{mood}_{sd}.wav", st)
    print(json.dumps(dict(mood=mood, bpm=bpm, seconds=len(st) / SR, desc=describe(mood, sd)),
                     ensure_ascii=False))
