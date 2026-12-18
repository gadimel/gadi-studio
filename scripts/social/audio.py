"""Original audio for Gadimel reels: synthesised music bed, sound effects and voice helpers.

The music bed is generated from scratch with numpy. Sound effects use the curated Kenney CC0
bank in scripts/social/sfx/ (public domain, nothing to get claimed); every effect falls back
to its synthesized version if the bank is missing.
"""
import os
import wave
import zlib

import numpy as np
from scipy.signal import butter, lfilter

SR = 44100


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def _bp(x, lo, hi, order=2):
    b, a = butter(order, [lo / (SR / 2), min(hi / (SR / 2), 0.99)], btype="band")
    return lfilter(b, a, x)


def _hp(x, f, order=2):
    b, a = butter(order, f / (SR / 2), btype="high")
    return lfilter(b, a, x)


def _lp(x, f, order=2):
    b, a = butter(order, min(f / (SR / 2), 0.99), btype="low")
    return lfilter(b, a, x)


def add(buf, sig, at, gain=1.0):
    i = int(at * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    if i < 0:
        sig, i = sig[-i:], 0
    n = min(len(sig), len(buf) - i)
    buf[i:i + n] += gain * sig[:n]


rng = np.random.default_rng(7)

# ------------------------------------------------------------------ drums & synths


def kick(dur=0.32):
    t = _t(dur)
    f = 45 + 95 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 9) + 0.25 * np.exp(-t * 200) * rng.standard_normal(len(t)) * 0.3


def clap(dur=0.22):
    t = _t(dur)
    n = rng.standard_normal(len(t))
    env = np.exp(-t * 22)
    for k in (0.0, 0.011, 0.022):
        env += 0.6 * np.exp(-np.clip(t - k, 0, None) * 120) * (t >= k)
    return _bp(n, 900, 3200) * env * 0.7


def hat(dur=0.05, open_=False):
    t = _t(0.18 if open_ else dur)
    return _hp(rng.standard_normal(len(t)), 7000) * np.exp(-t * (18 if open_ else 90)) * 0.35


def saw(freq, t, harmonics=8):
    out = np.zeros_like(t)
    for h in range(1, harmonics + 1):
        out += np.sin(2 * np.pi * freq * h * t) / h
    return out * 0.6


def pluck(freq, dur=0.28):
    t = _t(dur)
    sq = np.sign(np.sin(2 * np.pi * freq * t)) * 0.5 + 0.5 * np.sin(2 * np.pi * freq * 2 * t)
    return _lp(sq, 2600) * np.exp(-t * 11) * 0.5


NOTE = {"A2": 110.0, "F2": 87.31, "C3": 130.81, "G2": 98.0, "E3": 164.81, "D3": 146.83}
CHORDS = [  # Am - F - C - G (bass root, arp tones)
    (110.0, [440.0, 523.25, 659.25, 523.25]),
    (87.31, [349.23, 440.0, 523.25, 440.0]),
    (130.81, [392.0, 523.25, 659.25, 523.25]),
    (98.0, [392.0, 493.88, 587.33, 493.88]),
]


PROGRESSIONS = [
    CHORDS,                                                              # Am - F - C - G
    [CHORDS[2], CHORDS[3], CHORDS[0], CHORDS[1]],                        # C - G - Am - F
    [CHORDS[1], CHORDS[2], CHORDS[3], CHORDS[0]],                        # F - C - G - Am
    [CHORDS[0], CHORDS[3], CHORDS[1], CHORDS[2]],                        # Am - G - F - C
]


def music(total, bpm=112, intensity=None, progression=0, semitones=0):
    """Upbeat electronic bed. intensity(t)->0..1 controls drum density (sections).
    progression (0-3) and semitones (-3..+3) give each video its own key and chord loop."""
    k = 2 ** (float(semitones) / 12)
    CHORDS = [(r * k, [a * k for a in arp]) for r, arp in PROGRESSIONS[int(progression) % len(PROGRESSIONS)]]
    beat = 60 / bpm
    buf = np.zeros(int(total * SR) + SR)
    nbeats = int(total / beat) + 1
    for b in range(nbeats):
        at = b * beat
        lvl = 1.0 if intensity is None else intensity(at)
        bar = (b // 4) % 4
        root, arp = CHORDS[bar]
        if lvl > 0.2:
            add(buf, kick(), at, 0.7 * lvl)
        if lvl > 0.5 and b % 2 == 1:
            add(buf, clap(), at, 0.55 * lvl)
        for e in (0, 0.5):
            if lvl > 0.35:
                add(buf, hat(open_=(e == 0.5 and b % 4 == 3)), at + e * beat, 0.6 * lvl * (1 if e == 0 else 0.75))
        # bass: 8th-note pulses
        for e in (0, 0.5):
            t = _t(beat * 0.45)
            env = np.minimum(1, t * 200) * np.exp(-t * 6)
            add(buf, _lp(saw(root, t, 6), 700) * env, at + e * beat, 0.42 * max(lvl, 0.4))
        # arp: 16ths
        for s in range(4):
            add(buf, pluck(arp[s] * (2 if (b + s) % 8 == 7 else 1)), at + s * beat / 4, 0.16 * max(lvl, 0.5))
    # soft pad underneath
    t = np.arange(len(buf)) / SR
    pad = np.zeros_like(t)
    bar_len = 4 * beat
    for i, (root, arp) in enumerate(CHORDS * (int(total / bar_len / 4) + 2)):
        a, b_ = i * bar_len, (i + 1) * bar_len
        m = (t >= a) & (t < b_)
        if not m.any():
            break
        tt = t[m] - a
        env = np.minimum(1, tt / 0.3) * np.minimum(1, (bar_len - tt) / 0.3)
        for f in arp[:3]:
            pad[m] += np.sin(2 * np.pi * f / 2 * t[m]) * env * 0.05
    buf += _lp(pad, 1800)
    return buf[: int(total * SR)]


# ------------------------------------------------------------------ sample bank (Kenney CC0)

SFX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sfx")
_bank = {}
_pick = np.random.default_rng(1)


def seed_sfx(key):
    """Seed variant choice per video so each video differs but re-renders are identical."""
    global _pick
    _pick = np.random.default_rng(zlib.crc32(str(key).encode()))


def _load(role):
    if role not in _bank:
        out = []
        d = os.path.join(SFX_DIR, role)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".wav"):
                    with wave.open(os.path.join(d, f)) as w:
                        if w.getframerate() != SR or w.getnchannels() != 1:
                            continue
                        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32767
                    out.append(x)
        _bank[role] = out
    return _bank[role]


def sfx(role, gain=1.0, pitch=0.0):
    """One variant of a real sound effect; pitch in semitones (tiny random detune keeps repeats natural).
    Returns None when the role is not in the bank."""
    v = _load(role)
    if not v:
        return None
    x = v[int(_pick.integers(len(v)))]
    st = pitch + float(_pick.uniform(-0.4, 0.4))
    if abs(st) > 0.05:
        r = 2 ** (st / 12)
        idx = np.arange(0, len(x) - 1, r)
        x = np.interp(idx, np.arange(len(x)), x)
    return x * gain


def has_sfx(role):
    return bool(_load(role))


# ------------------------------------------------------------------ sound effects


def whoosh(dur=0.45, up=True):
    t = _t(dur)
    n = rng.standard_normal(len(t))
    out = np.zeros_like(t)
    steps = 12
    seg = len(t) // steps
    for k in range(steps):
        fr = k / steps if up else 1 - k / steps
        c = 400 + 4200 * fr
        s = slice(k * seg, (k + 1) * seg + 400)
        out[s] += _bp(n[s], c * 0.7, c * 1.4)[: len(out[s])]
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    return out * env * 0.9


def pop(f0=700, f1=1500, dur=0.08):
    real = sfx("pop", 0.8, pitch=3.0 if f1 > 1300 else 0.0)
    if real is not None:
        return real
    t = _t(dur)
    f = f0 + (f1 - f0) * (t / dur)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 40) * 0.7


def click():
    real = sfx("click", 0.5)
    if real is not None:
        return real
    t = _t(0.025)
    return _hp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 300) * 0.35


def ding(base=1318.5, dur=0.9, real=True):
    r = sfx("ding", 0.75) if real else None
    if r is not None:
        return r
    t = _t(dur)
    return (np.sin(2 * np.pi * base * t) + 0.5 * np.sin(2 * np.pi * base * 1.5 * t)
            + 0.25 * np.sin(2 * np.pi * base * 2.0 * t)) * np.exp(-t * 5) * 0.35


def buzz(dur=0.22):
    real = sfx("buzz", 0.7)
    if real is not None:
        return real
    t = _t(dur)
    return np.sign(np.sin(2 * np.pi * 110 * t)) * _lp(np.ones_like(t), 300) * np.exp(-t * 8) * 0.25


def impact(dur=0.9):
    punch = sfx("punch", 0.9, pitch=-2.0)
    if punch is not None:                       # real punch + sub boom (+ short synth tail for weight)
        boom = sfx("boom", 0.8 if dur > 0.7 else 0.5)
        n = max(len(punch), len(boom) if boom is not None else 0)
        out = np.zeros(n)
        add(out, punch, 0.0)
        if boom is not None:
            add(out, boom, 0.0)
        return out
    t = _t(dur)
    sub = np.sin(2 * np.pi * np.cumsum(30 + 70 * np.exp(-t * 12)) / SR) * np.exp(-t * 4)
    noise = _lp(rng.standard_normal(len(t)), 1200) * np.exp(-t * 10) * 0.6
    return (sub + noise) * 0.9


def riser(dur=0.8):
    t = _t(dur)
    n = rng.standard_normal(len(t))
    out = _hp(n, 2000) * (t / dur) ** 2 * 0.5
    out += np.sin(2 * np.pi * np.cumsum(200 + 900 * (t / dur) ** 2) / SR) * (t / dur) ** 2 * 0.2
    return out


def shimmer(dur=1.4):
    out = np.zeros(int(dur * SR))
    for k, f in enumerate([1046.5, 1318.5, 1568.0, 2093.0]):
        add(out, ding(f, dur - k * 0.07, real=False) * 0.6, k * 0.07)
    sp = sfx("sparkle", 0.5)
    if sp is not None:
        add(out, sp, 0.0)
    return out


def gadi_move(role, gain=1.0):
    """Real Foley for Gadi's body moves (land, hop, tap, zip, swell, tag, toggle); silent if missing."""
    x = sfx(role, gain)
    return x if x is not None else np.zeros(1)


# ------------------------------------------------------------------ helpers


def envelope(x, fps, smooth=0.04):
    """Per-video-frame RMS envelope 0..1 (used for lip sync and ducking)."""
    hop = SR / fps
    n = int(len(x) / hop) + 1
    env = np.zeros(n)
    for i in range(n):
        a, b = int(i * hop), int((i + 1) * hop)
        seg = x[a:b]
        env[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    if env.max() > 0:
        env /= np.percentile(env[env > 0], 95) + 1e-9
    return np.clip(env, 0, 1)


def sample_env(x, win=0.08):
    a = np.abs(x)
    k = int(win * SR)
    if k < 2:
        return a
    c = np.convolve(a, np.ones(k) / k, mode="same")
    return c / (c.max() + 1e-9)


def resample(x, sr_in):
    if sr_in == SR:
        return x
    n = int(len(x) * SR / sr_in)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def trim(x, thr=0.02):
    a = np.abs(x)
    idx = np.where(a > thr * a.max())[0]
    if not len(idx):
        return x
    return x[max(0, idx[0] - 600): idx[-1] + 1200]


def master(x, peak=0.95, target_db=-14.5):
    """Loudness-normalise for social apps (about -14 dB RMS), then soft-limit peaks."""
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    x = x * (10 ** (target_db / 20) / rms)
    x = np.tanh(x / peak) * peak
    return x


# ------------------------------------------------------------------ voice character

EMOTIONS = {
    # speed, pitch (semitones), gain, gap after (s)
    # Emotion comes mainly from wording/punctuation (Kokoro's own prosody); DSP changes stay
    # small so the voice sounds like the same person throughout. QA flags jumps > 2 st / 3 dB.
    "neutral":   (1.04, 0.0, 1.00, 0.18),
    "excited":   (1.09, 0.0, 1.04, 0.14),
    "surprised": (1.02, 0.0, 1.06, 0.22),
    "firm":      (0.98, 0.0, 1.03, 0.20),
    "warm":      (1.00, 0.0, 0.98, 0.22),
    "playful":   (1.06, 0.0, 1.00, 0.16),
    "whisper":   (0.98, 0.0, 0.88, 0.20),
    "thinking":  (0.96, 0.0, 0.96, 0.30),
}


def pitch_shift(x, steps):
    if abs(steps) < 0.05:
        return x
    try:
        import librosa
        return librosa.effects.pitch_shift(x.astype(np.float32), sr=SR, n_steps=steps).astype(np.float64)
    except Exception as e:  # keep rendering, but make it visible in the logs
        print("pitch_shift skipped:", e)
        return x


def robotize(x, amount=0.12):
    """Subtle, constant synthetic sheen: a short metallic comb only. (Ring modulation was removed:
    its effect depends on the pitch of each word, so the voice sounded robotic on some words only.)"""
    d = int(0.0045 * SR)
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.35
    comb = lfilter([1.0], a, x) * (1 - 0.35)
    return _hp((1 - amount) * x + amount * comb, 80)


def polish_voice(x, tint=0.0):
    """Clean, present voice for a natural engine: low cut, gentle presence lift, light compression.
    tint > 0 adds a faint version of Gadi's metallic sheen (robotize)."""
    y = _hp(x, 85)
    pres = _bp(y, 2500, 6000)
    y = y + 0.18 * pres
    env = sample_env(y, 0.03)
    thr = np.percentile(env[env > 1e-4], 70) if (env > 1e-4).any() else 1.0
    gain = np.where(env > thr, (thr / (env + 1e-9)) ** 0.35, 1.0)   # ~1.5:1 above the knee
    y = y * gain
    return robotize(y, tint) if tint > 0 else y


def whisperize(x):
    n = _hp(rng.standard_normal(len(x)), 3500) * sample_env(x, 0.03) * 0.012
    return _hp(x, 110) + n


# Target pitch offset (semitones vs the voice's own median) per emotion: small, so it stays one person.
PITCH_BAND = {"neutral": 0.0, "excited": 0.8, "surprised": 1.2, "firm": -0.6, "warm": 0.2,
              "playful": 0.5, "whisper": -0.3, "thinking": -0.4}


def median_f0(x):
    try:
        import librosa
        y = librosa.resample(x.astype(np.float32), orig_sr=SR, target_sr=16000)
        f0, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=16000, frame_length=1024, hop_length=160)
        f = f0[v] if v is not None and v.any() else []
        return float(np.median(f)) if len(f) > 5 else None
    except Exception as e:
        print("median_f0 skipped:", e)
        return None


def fade(x, ms=12):
    n = int(SR * ms / 1000)
    if len(x) > 2 * n:
        x = x.copy()
        x[:n] *= np.linspace(0, 1, n)
        x[-n:] *= np.linspace(1, 0, n)
    return x


def speech_level(x, target_db=-20.0):
    """Normalise active-speech RMS so every segment starts from the same loudness."""
    a = np.abs(x)
    k = int(0.02 * SR)
    env = np.sqrt(np.convolve(x ** 2, np.ones(k) / k, mode="same"))
    act = env > env.max() * 0.1
    rms = np.sqrt(np.mean(x[act] ** 2)) if act.any() else np.sqrt(np.mean(x ** 2))
    return x * (10 ** (target_db / 20) / (rms + 1e-9))


def chirp():
    """Gadi's signature 'bee-doo' greeting sound."""
    out = np.zeros(int(0.32 * SR))
    for k, (f0, f1, at) in enumerate(((880, 1320, 0.0), (1320, 990, 0.14))):
        t = _t(0.13)
        f = f0 + (f1 - f0) * (t / 0.13)
        add(out, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / 0.13) * 0.5, at)
    return out
