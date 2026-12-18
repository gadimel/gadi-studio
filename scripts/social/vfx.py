"""Motion effects for Gadimel reels: particle bursts, landing dust, flashes and shakes.

Everything is deterministic (seeded per event) so a re-render gives the identical video.
Effects are timed from the same event list the audio uses, so every sound has a matching visual.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CONFETTI = [(255, 209, 64), (46, 214, 255), (255, 92, 122), (120, 230, 140), (255, 255, 255)]


class Events:
    """Collects timed visual events: kind in {confetti, sparkle, dust, flash, shake}."""

    def __init__(self):
        self.items = []

    def add(self, kind, t, x=0.0, y=0.0, strength=1.0):
        self.items.append({"kind": kind, "t": float(t), "x": float(x), "y": float(y), "s": float(strength),
                           "seed": len(self.items) * 7919 + 13})

    def active(self, t, kinds, life):
        return [e for e in self.items if e["kind"] in kinds and 0 <= t - e["t"] <= life]


def _particles(e, n, speed, spread, up):
    r = np.random.default_rng(e["seed"])
    ang = r.uniform(-spread / 2, spread / 2, n) + (-math.pi / 2 if up else math.pi / 2)
    sp = r.uniform(0.45, 1.0, n) * speed * e["s"]
    return r, np.cos(ang) * sp, np.sin(ang) * sp


def draw_particles(lay, ev, t, W, H):
    """Draw confetti / sparkle / dust onto an RGBA layer."""
    d = ImageDraw.Draw(lay)
    # confetti: a short celebratory rain from the top edge (position-independent, never covers text for long)
    for e in ev.active(t, {"confetti"}, 1.6):
        age = t - e["t"]
        r = np.random.default_rng(e["seed"])
        n = 46
        xs = r.uniform(40, W - 40, n)
        vy = r.uniform(700, 1150, n)
        sway = r.uniform(20, 60, n)
        ph = r.uniform(0, 6.28, n)
        sz = r.uniform(14, 26, n)
        col = r.integers(0, len(CONFETTI), n)
        delay = r.uniform(0, 0.25, n)
        fade = max(0.0, min(1.0, (1.6 - age) / 0.4))
        for i in range(n):
            a = age - delay[i]
            if a < 0:
                continue
            x = xs[i] + math.sin(ph[i] + a * 7) * sway[i]
            y = -30 + vy[i] * a
            if y > H * 0.62:
                continue
            w = sz[i] * abs(math.cos(ph[i] + a * 9)) + 3          # tumbling flake
            c = CONFETTI[col[i]] + (int(235 * fade),)
            d.rectangle((x - w / 2, y - sz[i] * 0.3, x + w / 2, y + sz[i] * 0.3), fill=c)
    # sparkles: radial star burst (name tag, stamp word)
    for e in ev.active(t, {"sparkle"}, 0.7):
        age = t - e["t"]
        r, vx, vy = _particles(e, 16, 900, 2 * math.pi, True)
        k = 1 - age / 0.7
        for i in range(16):
            x = e["x"] + vx[i] * age * (1 - age * 0.6)
            y = e["y"] + vy[i] * age * (1 - age * 0.6)
            s = 20 * k + 4
            c = (255, 240, 170, int(255 * k))
            d.line((x - s, y, x + s, y), fill=c, width=6)
            d.line((x, y - s, x, y + s), fill=c, width=6)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 255, 255, int(255 * k)))
    # dust: soft puffs either side of a landing point
    for e in ev.active(t, {"dust"}, 0.55):
        age = t - e["t"]
        k = 1 - age / 0.55
        for side in (-1, 1):
            for j in range(4):
                dx = side * (60 + j * 55) * (0.4 + age * 1.6) * e["s"]
                dy = -age * (40 + j * 18)
                rad = (26 + j * 8) * (0.6 + age * 1.2) * e["s"]
                cx, cy = e["x"] + dx, e["y"] + dy
                d.ellipse((cx - rad, cy - rad * 0.6, cx + rad, cy + rad * 0.6),
                          fill=(200, 215, 240, int(90 * k * (1 - j * 0.18))))


def flash_alpha(ev, t):
    """White flash strength 0..1 (decays over 0.12 s)."""
    a = 0.0
    for e in ev.active(t, {"flash"}, 0.12):
        a = max(a, e["s"] * (1 - (t - e["t"]) / 0.12))
    return a


def shake_offset(ev, t, fps):
    """Decaying camera shake (x, y) in pixels."""
    sx = sy = 0.0
    for e in ev.active(t, {"shake"}, 0.4):
        age = t - e["t"]
        k = (1 - age / 0.4) ** 2 * 16 * e["s"]
        sx += math.sin(age * 95 + e["seed"]) * k
        sy += math.cos(age * 77 + e["seed"]) * k * 0.6
    return int(sx), int(sy)


def apply_frame(img, ev, t, fps):
    """Flash + shake on the final RGB frame."""
    fa = flash_alpha(ev, t)
    if fa > 0.01:
        img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), min(0.35, fa * 0.35))
    sx, sy = shake_offset(ev, t, fps)
    if sx or sy:
        img = img.transform(img.size, Image.AFFINE, (1, 0, sx, 0, 1, sy))
    return img


def ghost(img, alpha):
    """Fade an RGBA sprite for a motion trail copy."""
    a = img.getchannel("A").point(lambda v: int(v * alpha))
    out = img.copy()
    out.putalpha(a)
    return out
