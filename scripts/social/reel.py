#!/usr/bin/env python3
"""Gadimel reel renderer: voice-over + burned-in captions + mascot + original music & SFX.

  python3 scripts/social/reel.py spec.json OUT_DIR

Voice: Kokoro TTS (open weights, Apache-2.0) when KOKORO_MODEL / KOKORO_VOICES are set
(the GitHub Actions workflow downloads them). Without them a silent timing placeholder is
used, which is only for checking the visuals locally.

spec = {
  "slug": "...", "voice": "af_heart", "speed": 1.05,
  "scenes": [
    {"kind": "hook", "say": "...", "headline": ["STOP", "asking AI", "vague questions"],
     "stamp": "STOP", "bubbles": [{"who": "you", "text": "fix my resume", "verdict": "bad", "at": 0.55}]},
    {"kind": "tip", "n": "01", "title": "Give it a role", "say": "...",
     "bubbles": [{"who":"you","text":"check my resume","verdict":"bad","at":0.15},
                 {"who":"you","text":"Act as a hiring manager...","verdict":"good","at":0.45}]},
    {"kind": "outro", "say": "...", "title": "Follow for daily tech habits", "button": "Save this"}
  ]
}
"""
import json, math, os, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audio as A  # noqa: E402
import vfx as V  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gadi"))
from gadi import Gadi, shadow  # noqa: E402
import re
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
W, H, FPS = 1080, 1920, 30
PAD = 80
BLUE = (40, 92, 232)
CYAN = (86, 214, 255)
NAVY = (6, 12, 26)
CREAM = (255, 248, 236)
YELLOW = (255, 216, 77)
RED = (255, 77, 94)
GREEN = (52, 211, 153)
_fonts = {}


def font(w, size):
    key = (w, size)
    if key not in _fonts:
        names = {"black": "Inter-Black.otf", "xbold": "Inter-ExtraBold.otf", "bold": "Inter-Bold.otf",
                 "semi": "Inter-SemiBold.otf", "med": "Inter-Medium.otf"}
        for d in (os.path.join(ROOT, "scripts/fonts"), "/usr/share/fonts/opentype/inter"):
            p = os.path.join(d, names[w])
            if os.path.exists(p):
                _fonts[key] = ImageFont.truetype(p, size)
                break
        else:
            _fonts[key] = ImageFont.load_default()
    return _fonts[key]


def ease_out(t):
    t = min(1, max(0, t))
    return 1 - (1 - t) ** 3


def back_out(t, s=1.9):
    t = min(1, max(0, t)) - 1
    return t * t * ((s + 1) * t + s) + 1


SAFE_W = W - 2 * PAD          # every text line must fit inside this width (frame safe area)


def _split_long(d, word, f, width):
    """Break a single word that is wider than the line into pieces that fit."""
    out, cur = [], ""
    for ch in word:
        if cur and d.textlength(cur + ch, font=f) > width:
            out.append(cur)
            cur = ch
        else:
            cur += ch
    return out + [cur] if cur else out


def wrap(d, text, f, width):
    out, cur = [], ""
    for w in text.split():
        if d.textlength(w, font=f) > width:
            if cur:
                out.append(cur)
                cur = ""
            pieces = _split_long(d, w, f, width)
            out += pieces[:-1]
            cur = pieces[-1]
            continue
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            if cur:
                out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def fit_line(d, text, weight, size, width, min_size=26, stroke=0):
    """Largest font (<= size) at which one line of text fits the width."""
    while size > min_size and d.textlength(text, font=font(weight, size)) + 2 * stroke > width:
        size -= 2
    return font(weight, size)


def fit_block(d, text, weight, size, width, max_lines, min_size=26):
    """Largest font (<= size) at which the text wraps into max_lines lines without breaking words."""
    while size > min_size:
        f = font(weight, size)
        if all(d.textlength(w, font=f) <= width for w in text.split()) and len(wrap(d, text, f, width)) <= max_lines:
            return f, wrap(d, text, f, width)
        size -= 2
    f = font(weight, min_size)
    return f, wrap(d, text, f, width)


# ------------------------------------------------------------------ voice

class Voice:
    """Gadi's voice. Settings come only from gadi/character.json so it never changes between videos.
    Text may mark emphasis with *word* (or *two words*)."""

    def __init__(self, char, override=None):
        v = dict(char["voice"])
        v.update(override or {})
        self.cfg = v
        self.voice, self.speed, self.k = v["voice"], v.get("base_speed", 1.0), None
        self.lex = v.get("lexicon_ipa", {})
        self.tok = None
        self.pro = None
        self.plans = []
        self.cache, self.engine_log = {}, {}
        # Engine: "chatterbox" (expressive, Gadi's timbre cloned from gadi/voice-ref.wav, runs in its own
        # Python env given by CHATTERBOX_PY) or "kokoro". Any chatterbox problem falls back to Kokoro.
        cb = v.get("chatterbox") or {}
        ref = os.path.join(HERE, "gadi", cb.get("reference", "voice-ref.wav"))
        py = os.environ.get("CHATTERBOX_PY")
        self.mode = "kokoro"
        if v.get("engine") == "chatterbox" and os.environ.get("GADI_ENGINE", "") != "kokoro":
            if py and os.path.exists(py) and os.path.exists(ref):
                self.mode, self.cb, self.cb_ref = "chatterbox", cb, ref
            else:
                self.engine_log["fallback"] = "chatterbox env or reference missing: Kokoro used"
        if self.mode == "kokoro":
            self._init_kokoro()

    def _init_kokoro(self):
        v = self.cfg
        self.mode = "kokoro"
        self.voice = v["voice"]
        m, vv = os.environ.get("KOKORO_MODEL"), os.environ.get("KOKORO_VOICES")
        if m and vv and os.path.exists(m):
            from kokoro_onnx import Kokoro
            self.k = Kokoro(m, vv)
            if isinstance(self.voice, dict):   # Gadi's own voice = a fixed blend of base voices
                tot = sum(self.voice.values())
                self.voice = sum(self.k.get_voice_style(n) * (w / tot) for n, w in self.voice.items())
        else:
            self.mode = "silent"
        if self.k is not None and os.environ.get("GADI_PROSODY", "1") == "1":
            import prosody
            vocab = getattr(self._tok(), "vocab", None)
            self.pro = prosody.get(self.lex, vocab=list(vocab.keys()) if isinstance(vocab, dict) else None)

    def prepare(self, texts):
        """Chatterbox: synthesise every take of the video in one batch (the model loads once)."""
        if self.mode != "chatterbox":
            return
        import hashlib, subprocess, tempfile
        work = tempfile.mkdtemp(prefix="gadi-cb-")
        ids = {t: "t" + hashlib.sha1(t.encode()).hexdigest()[:12] for t in dict.fromkeys(texts)}
        job = {"out": work, "ref": self.cb_ref, "model": self.cb.get("model", "turbo"), "params": self.cb.get("params", {}),
               "respell": self.cb.get("respell", {}), "aliases": self.cfg.get("asr_aliases", {}), "items": [{"id": i, "text": t} for t, i in ids.items()]}
        jp = os.path.join(work, "batch.json")
        json.dump(job, open(jp, "w"))
        try:
            subprocess.run([os.environ["CHATTERBOX_PY"], os.path.join(HERE, "tts_chatterbox.py"), jp], check=True, timeout=1800)
            res = json.load(open(os.path.join(work, "batch-result.json")))
            import soundfile as sf
            for t, i in ids.items():
                y, sr = sf.read(os.path.join(work, i + ".wav"), dtype="float64")
                y = y if y.ndim == 1 else y.mean(1)
                self.cache[t] = self._pace(A.trim(A.resample(y, sr)), t)
            self.engine_log = {"engine": "chatterbox-" + job["model"], "takes": res}
        except Exception as e:  # noqa: BLE001 - never lose a video over the voice engine
            print("chatterbox failed, Kokoro used:", repr(e))
            self.engine_log = {"engine": "kokoro", "fallback": repr(e)[:300]}
            self.cache = {}
            self._init_kokoro()

    def _pace(self, x, text):
        """Keep Chatterbox inside Gadi's pace window with a gentle tempo change (ffmpeg atempo, pitch kept)."""
        pace = self.cfg.get("pace_words_per_sec", {"target": 3.1, "min": 2.9, "max": 3.3})
        n = len(text.split())
        import librosa
        # speaking time only (pauses inside the line left out), the same way QA measures pace
        iv = librosa.effects.split(x.astype(np.float32), top_db=32, frame_length=1024, hop_length=256)
        dur = float(sum(b - a for a, b in iv)) / A.SR if len(iv) else len(x) / A.SR
        if n < 3 or dur < 0.5:
            return x
        wps = n / dur
        if pace["min"] - 0.1 <= wps <= pace["max"]:
            return x
        # Turbo often says short punchy lines at 4+ words/s: allow a deeper (still pitch-kept) slow-down
        f = float(np.clip(pace["target"] / wps, 0.78, 1.2))
        import subprocess, tempfile
        import soundfile as sf
        a, b = tempfile.mktemp(suffix=".wav"), tempfile.mktemp(suffix=".wav")
        sf.write(a, x.astype(np.float32), A.SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, "-filter:a", f"atempo={f:.3f}", b], check=True)
        y, _ = sf.read(b, dtype="float64")
        return y

    def _tok(self):
        if self.tok is None:
            tok = getattr(self.k, "tokenizer", None)
            if tok is None:
                from kokoro_onnx.tokenizer import Tokenizer
                tok = Tokenizer()
            self.tok = tok
        return self.tok

    @staticmethod
    def _emphasise(p):
        """Stronger stress on one word: make its main stress primary (no vowel changes, so the word stays intact)."""
        if "ˈ" in p:
            return p
        if "ˌ" in p:
            return p.replace("ˌ", "ˈ", 1)
        vowels = "aeiouɑæɐɒɔəɛɜɪʊʌɝɚ"
        i = next((j for j, ch in enumerate(p) if ch in vowels), 0)
        return p[:i] + "ˈ" + p[i:]

    def _clause(self, clause):
        """Phonemize one clause in context (natural stress), then fix lexicon + emphasis words."""
        words = clause.split()
        plain = " ".join(w.replace("*", "") for w in words)
        tok = self._tok()
        ph = tok.phonemize(plain, "en-us").strip()
        toks = ph.split()
        emph, inside = [], False
        for w in words:
            st, en = w.startswith("*"), w.rstrip(".,!?;:").endswith("*")
            emph.append(inside or st)
            inside = (inside or st) and not en
        if len(toks) == len(words):
            out = []
            for w, tk, e in zip(words, toks, emph):
                core = re.sub(r"[^A-Za-z'-]", "", w)
                tail = "".join(ch for ch in tk if ch in ".,!?;:")
                if core in self.lex:
                    tk = self.lex[core] + tail
                if e:
                    tk = self._emphasise(tk)
                out.append(tk)
            return " ".join(out)
        print("clause token mismatch (lexicon by substring):", plain, "|", ph)
        for word, ipa in self.lex.items():
            if word in plain:
                auto = tok.phonemize(word, "en-us").strip()
                if auto and auto in ph:
                    ph = ph.replace(auto, ipa)
        return ph

    def phonemes(self, text):
        if self.pro is not None:              # speaking rules: misaki G2P + CMU stress + spaCy pauses
            p = self.pro.plan(text)
            if p is not None:
                self.plans.append({"text": text, **{k: p[k] for k in ("phonemes", "pauses", "question", "changes")}})
                return p["phonemes"]
        parts = re.findall(r"[^.,!?;:]+[.,!?;:]*", text)
        return " ".join(self._clause(p.strip()) for p in parts if p.strip())

    def say(self, text, speed=None):
        speed = float(speed or self.speed)
        if self.mode == "chatterbox" and text in self.cache:
            return self.cache[text]
        if self.mode == "chatterbox":     # a take that was not prepared: fall back for the whole video
            self.engine_log["fallback"] = "take not prepared: Kokoro used"
            self._init_kokoro()
        if self.k is None:  # silent placeholder for local visual checks
            dur = 0.30 * len(text.split()) / speed + 0.2
            t = np.arange(int(dur * A.SR)) / A.SR
            return (np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t)) * 0.001)
        try:
            ph = self.phonemes(text)
            samples, sr = self.k.create(ph, voice=self.voice, speed=speed, lang="en-us", is_phonemes=True)
        except Exception as e:
            print("phoneme path failed, plain text:", repr(e))
            samples, sr = self.k.create(text.replace("*", ""), voice=self.voice, speed=speed, lang="en-us")
        return A.trim(A.resample(np.asarray(samples, dtype=np.float64), sr))


def word_times(text, start, dur):
    words = text.split()
    wts = np.array([len(w.strip(".,!?'\"*")) + 2.2 + (2.5 if w[-1] in ".,!?" else 0) for w in words], float)
    edges = np.concatenate([[0], np.cumsum(wts)]) / wts.sum() * dur
    return [(w, start + edges[i], start + edges[i + 1]) for i, w in enumerate(words)]


def chunks(wt, max_chars=16, max_words=3):
    out, cur = [], []
    for item in wt:
        txt = " ".join(x[0] for x in cur + [item])
        if cur and (len(txt) > max_chars or len(cur) >= max_words or cur[-1][0][-1] in ".,!?"):
            out.append(cur)
            cur = []
        cur.append(item)
    if cur:
        out.append(cur)
    return out


# ------------------------------------------------------------------ mascot "Gadi"

GADI = Gadi()
CHAR = GADI.c
INTRO_STYLES = ["flyin", "drop", "slide", "pop", "peek", "zoom"]


def _day_index(spec):
    """Stable per-day number (from a YYYY-MM-DD slug prefix) so consecutive days get different intros."""
    import datetime
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", spec.get("slug", ""))
    if m:
        return (datetime.date(*map(int, m.groups())) - datetime.date(2026, 1, 1)).days
    return sum(map(ord, spec.get("slug", "")))


def paste(dst, src, x, y):
    """alpha_composite with clipping at the frame edges."""
    x, y = int(x), int(y)
    l, t = max(0, -x), max(0, -y)
    r, b = min(src.width, dst.width - x), min(src.height, dst.height - y)
    if r > l and b > t:
        dst.alpha_composite(src.crop((l, t, r, b)), (x + l, y + t))


def place_gadi(lay, cx, ground, size, t, **kw):
    img, (ax, ay) = GADI.render(t, size=size, **kw)
    sh = shadow(max(20, int(img.width * 0.42)))
    paste(lay, sh, cx - sh.width / 2, ground + 18 * size)
    paste(lay, img, cx - ax, ground - ay)


# ------------------------------------------------------------------ backdrop

THEMES = {   # backdrop colours + motion motif; accent = buttons/badges, accent2 = highlighted words
    "blue":    dict(top=(10, 22, 48), bot=(3, 6, 14), tint=(30, 80, 220), accent=(40, 92, 232), accent2=(86, 214, 255), motif="code"),
    "violet":  dict(top=(30, 12, 56), bot=(8, 4, 20), tint=(130, 60, 230), accent=(124, 58, 237), accent2=(240, 140, 255), motif="bokeh"),
    "teal":    dict(top=(4, 38, 44), bot=(2, 10, 14), tint=(20, 170, 160), accent=(13, 140, 130), accent2=(110, 240, 220), motif="grid"),
    "sunset":  dict(top=(56, 18, 26), bot=(16, 5, 12), tint=(240, 90, 60), accent=(226, 80, 24), accent2=(255, 196, 120), motif="waves"),
    "emerald": dict(top=(6, 38, 24), bot=(2, 10, 8), tint=(30, 200, 120), accent=(6, 140, 98), accent2=(120, 240, 190), motif="rings"),
    "night":   dict(top=(16, 16, 24), bot=(4, 4, 7), tint=(90, 110, 170), accent=(52, 110, 240), accent2=(255, 214, 70), motif="spotlight"),
}
THEME_ORDER = ["blue", "violet", "teal", "sunset", "emerald", "night"]


class Backdrop:
    """Animated background. motif: code (falling pixel columns), bokeh, grid, waves, rings, spotlight."""

    def __init__(self, seed=3, theme=None):
        th = theme or THEMES["blue"]
        self.th, self.motif = th, th.get("motif", "code")
        r = np.random.default_rng(seed)
        y = np.linspace(0, 1, H)[:, None]
        top, bot = np.array(th["top"]), np.array(th["bot"])
        g = (top + (bot - top) * y)[:, None, :].repeat(W, 1).reshape(H, W, 3)
        self.base = Image.fromarray(g.astype(np.uint8))
        self.cols = [(r.uniform(0, W), r.uniform(0, H * 1.5), r.uniform(60, 260), r.integers(6, 22),
                      r.uniform(0.15, 0.7), r.integers(0, 3)) for _ in range(70)]
        self.dots = [(r.uniform(0, W), r.uniform(0, H), r.uniform(30, 140), r.uniform(-30, 30), r.uniform(-40, -10),
                      r.uniform(0.06, 0.22), r.integers(0, 2), r.uniform(0, 6.28)) for _ in range(26)]
        glow = Image.new("L", (W, H), 0)
        ImageDraw.Draw(glow).ellipse((-200, 300, W + 200, 1500), fill=120)
        self.glow = glow.filter(ImageFilter.GaussianBlur(220))
        self.cols3 = [th["accent2"], th["accent"], tuple(min(255, c + 80) for c in th["accent"])]

    def frame(self, t, pulse, speed=1.0):
        im = self.base.copy()
        tint = Image.new("RGB", (W, H), self.th["tint"])
        im = Image.composite(tint, im, self.glow.point(lambda v: int(v * (0.45 + 0.35 * pulse))))
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        m, c3 = self.motif, self.cols3
        if m == "code":
            for x, y0, v, sz, a, c in self.cols:
                y = (y0 + t * v * speed) % (H * 1.5) - H * 0.25
                col = c3[c]
                for k in range(4):
                    yy = y - k * sz * 2.2
                    d.rounded_rectangle((x, yy, x + sz, yy + sz * 1.4), radius=2, fill=col + (int(255 * a * (1 - k * 0.22)),))
        elif m == "bokeh":
            for x0, y0, rad, vx, vy, a, c, ph in self.dots:
                x = (x0 + vx * t * speed) % (W + 300) - 150
                y = (y0 + vy * t * speed) % (H + 300) - 150
                rr = rad * (1 + 0.08 * math.sin(t * 1.5 + ph))
                d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=c3[c] + (int(255 * a * (0.8 + 0.4 * pulse)),))
            lay = lay.filter(ImageFilter.GaussianBlur(10))
            d = ImageDraw.Draw(lay)
        elif m == "grid":
            hor, cx = 760, W / 2
            for i in range(-12, 13):                       # lines to the vanishing point
                d.line((cx + i * 40, hor, cx + i * 420, H), fill=c3[0] + (60,), width=2)
            off = (t * 0.9 * speed) % 1.0
            for k in range(14):                            # horizontal lines rushing toward the viewer
                z = (k + off) / 14
                y = hor + (H - hor) * z ** 2.2
                d.line((0, y, W, y), fill=c3[0] + (int(25 + 90 * z),), width=2 if z < 0.6 else 3)
        elif m == "waves":
            for k in range(7):
                pts = []
                base = 380 + k * 210
                for x in range(-20, W + 40, 40):
                    pts.append((x, base + math.sin(x / 170 + t * (0.9 + k * 0.13) * speed + k) * (40 + 14 * k)))
                d.line(pts, fill=c3[k % 3] + (int(50 + 30 * pulse),), width=5, joint="curve")
        elif m == "rings":
            cx, cy = W / 2, 980
            for k in range(6):
                rr = ((t * 160 * speed + k * 240) % 1440)
                a = max(0, 1 - rr / 1440)
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=c3[k % 2] + (int(110 * a),), width=6)
        elif m == "spotlight":
            sx = W / 2 + math.sin(t * 0.7) * 300
            d.polygon([(sx - 60, -10), (sx + 60, -10), (sx + 520, H), (sx - 520, H)], fill=(255, 255, 255, 16))
            for x0, y0, rad, vx, vy, a, c, ph in self.dots[:18]:
                x = (x0 + math.sin(t + ph) * 30) % W
                y = (y0 - t * 30 * speed) % H
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 255, 255, int(120 * a * 4)))
            lay = lay.filter(ImageFilter.GaussianBlur(2))
        im = im.convert("RGBA")
        im.alpha_composite(lay)
        return im


# ------------------------------------------------------------------ real footage (licensed clips, screenshots)

class MediaClip:
    """A resolved media item (scripts/social/media.py) drawn into a box at time `local` of its scene.
    video: decoded once with ffmpeg (cover-cropped to the box, looped if shorter than the scene).
    image: slow zoom (photo), scroll (mobile screenshot) or browser window (desktop screenshot)."""

    def __init__(self, res, box_w, box_h, seconds, start=0.0):
        self.res, self.w, self.h, self.typ = res, int(box_w), int(box_h), res["type"]
        self.screen = res.get("screen")
        if self.typ == "video":
            n = max(1, int(math.ceil(seconds * FPS)) + 2)
            vf = (f"scale={self.w}:{self.h}:force_original_aspect_ratio=increase,crop={self.w}:{self.h},fps={FPS},format=rgb24")
            raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-i", res["path"], "-an", "-vf", vf,
                                  "-frames:v", str(n), "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            fs = self.w * self.h * 3
            self.frames = [raw[i:i + fs] for i in range(0, len(raw) - fs + 1, fs)]
            if not self.frames:
                raise ValueError("no frames decoded")
        else:
            self.img = Image.open(res["path"]).convert("RGB")

    def frame(self, local, dur):
        if self.typ == "video":
            i = int(local * FPS)
            n = len(self.frames)
            i = i % (2 * n - 2) if n > 2 else 0           # ping-pong loop: no jump cut when a clip is short
            i = i if i < n else 2 * n - 2 - i
            return Image.frombytes("RGB", (self.w, self.h), self.frames[i])
        u = min(1.0, max(0.0, local / max(0.5, dur)))
        e = u * u * (3 - 2 * u)
        im = self.img
        if self.screen == "mobile":                       # scroll down the real page, like a thumb would
            sc = self.w / im.width
            tall = im.resize((self.w, max(self.h, int(im.height * sc))), Image.LANCZOS) if abs(sc - 1) > 0.01 else im
            travel = max(0, min(tall.height - self.h, int(self.h * 1.6)))
            y = int(travel * max(0.0, (e - 0.12) / 0.88))
            return tall.crop((0, y, self.w, y + self.h))
        if self.screen == "desktop":                      # top of the page, slow push-in
            z = 1.0 + 0.10 * e
            vh = im.width * self.h / self.w
            cw, ch = im.width / z, vh / z
            x0 = (im.width - cw) * 0.5
            return im.crop((int(x0), 0, int(x0 + cw), int(ch))).resize((self.w, self.h), Image.LANCZOS)
        # photo: cover crop + Ken Burns
        r = max(self.w / im.width, self.h / im.height)
        z = r * (1.04 + 0.10 * e)
        cw, ch = self.w / z, self.h / z
        x0 = (im.width - cw) * (0.35 + 0.3 * e)
        y0 = (im.height - ch) * 0.5
        return im.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((self.w, self.h), Image.LANCZOS)


def _cover_still(spec, media, timeline):
    """A full-size still from the video's real footage or screen for the cover (None if it has none).
    cover.bg_scene = index into spec["scenes"]; default: the first scene with media."""
    if not media:
        return None
    want = (spec.get("cover") or {}).get("bg_scene")
    k = min(media)
    if isinstance(want, int) and 0 <= want < len(spec["scenes"]):
        k = next((j for j in media if timeline[j]["sc"] is spec["scenes"][want]), k)
    mc = media[k][0]
    try:
        if mc.typ == "video":
            start = float((timeline[k]["sc"].get("media") or {}).get("start", 0))
            raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(start + 1.0), "-i", mc.res["path"], "-frames:v", "1",
                                  "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
            import io
            return Image.open(io.BytesIO(raw)).convert("RGB")
        return mc.img.copy()
    except Exception:  # noqa: BLE001
        return None


def _rounded(img, radius):
    mk = Image.new("L", img.size, 0)
    ImageDraw.Draw(mk).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=radius, fill=255)
    out = img.convert("RGBA")
    out.putalpha(mk)
    return out


def draw_media_box(lay, mc, local, dur, x, y, w, h, appear=1.0):
    """Media inside a rounded card: phone frame (mobile screen), browser window (desktop screen) or plain card."""
    if appear <= 0:
        return
    d = ImageDraw.Draw(lay)
    a = int(255 * min(1, appear))
    yy = y + int(50 * (1 - min(1, appear)))
    if mc.screen == "desktop":
        bar = 54
        d.rounded_rectangle((x, yy, x + w, yy + h), radius=26, fill=(236, 239, 245, a))
        for i, c in enumerate(((255, 95, 87), (255, 189, 46), (40, 200, 64))):
            d.ellipse((x + 24 + i * 34, yy + 18, x + 44 + i * 34, yy + 38), fill=c + (a,))
        host = re.sub(r"^www\.", "", (mc.res.get("credit", {}).get("page_url") or "").split("/")[2] if "//" in (mc.res.get("credit", {}).get("page_url") or "") else "")
        d.rounded_rectangle((x + 140, yy + 12, x + w - 24, yy + 44), radius=16, fill=(255, 255, 255, a))
        if host:
            d.text((x + 164, yy + 28), host, font=font("semi", 24), fill=(60, 70, 90, a), anchor="lm")
        img = _rounded(mc.frame(local, dur).resize((w - 16, h - bar - 8)), 18)
        if a < 255:
            img.putalpha(img.getchannel("A").point(lambda v: v * a // 255))
        paste(lay, img, x + 8, yy + bar)
        return
    if mc.screen == "mobile":                              # phone mockup
        ph_w = int(min(w, h * 0.5))
        px = x + (w - ph_w) // 2
        d.rounded_rectangle((px - 14, yy - 14, px + ph_w + 14, yy + h + 14), radius=64, fill=(20, 22, 28, a), outline=(90, 96, 110, a), width=4)
        inner = mc.frame(local, dur) if mc.w == ph_w else mc.frame(local, dur).resize((ph_w, h))
        img = _rounded(inner, 52)
        if a < 255:
            img.putalpha(img.getchannel("A").point(lambda v: v * a // 255))
        paste(lay, img, px, yy)
        d.rounded_rectangle((px + ph_w / 2 - 70, yy + 14, px + ph_w / 2 + 70, yy + 44), radius=15, fill=(10, 10, 12, a))
        return
    img = _rounded(mc.frame(local, dur), 34)
    if a < 255:
        img.putalpha(img.getchannel("A").point(lambda v: v * a // 255))
    paste(lay, img, x, yy)
    d.rounded_rectangle((x, yy, x + w, yy + h), radius=34, outline=(255, 255, 255, int(a * 0.5)), width=3)


def credit_line(d, text, x, y, alpha=220, anchor="la", size=28):
    if text:
        f = fit_line(d, text, "semi", size, SAFE_W - 40, min_size=18)
        d.text((x, y), text, font=f, fill=(255, 255, 255, alpha), anchor=anchor, stroke_width=3, stroke_fill=(0, 0, 0, alpha))


# ------------------------------------------------------------------ scene drawing

def caption(d, chunk, t, y, width=None, cx=None):
    width = width or SAFE_W
    cx = W / 2 if cx is None else cx
    words = [w.replace("*", "") for w, _, _ in chunk]
    emph = ["*" in w for w, _, _ in chunk]
    size = 74
    while True:
        f = font("black", size)
        sp = d.textlength(" ", font=f)
        widths = [d.textlength(w.upper(), font=f) for w in words]
        total = sum(widths) + sp * (len(words) - 1)
        if total + 40 <= width or size <= 34:
            break
        size -= 2
    x = cx - total / 2
    for (w0, a, b), w, em, wd in zip(chunk, words, emph, widths):
        active = a <= t < b + 0.05
        if active:
            # the word being said pops (quick overshoot), so the eye follows Gadi's voice word by word
            k = (t - a) / 0.16
            pop = 1 + 0.16 * math.sin(math.pi * min(1.0, k)) if k < 1 else 1.0
            fa = font("black", int(size * pop)) if pop > 1.005 else f
            wa = d.textlength(w.upper(), font=fa)
            cxw, cyw = x + wd / 2, y + size / 2
            d.rounded_rectangle((cxw - wa / 2 - 14, cyw - size * pop / 2 - 10, cxw + wa / 2 + 14, cyw + size * pop / 2 + 14),
                                radius=18, fill=BLUE + (255,))
            d.text((cxw - wa / 2, cyw - size * pop / 2), w.upper(), font=fa, fill=YELLOW + (255,))
        else:
            spoken = t >= b + 0.05
            col = (CYAN if em else (255, 255, 255)) if spoken or em else (235, 238, 245)
            d.text((x, y), w.upper(), font=f, fill=col + (255,), stroke_width=6, stroke_fill=(0, 0, 0, 255))
        x += wd + sp


def bubble(lay, b, local, y, width=880):
    """Chat bubble that types out, then gets a ✓ or ✗ verdict."""
    d = ImageDraw.Draw(lay)
    app = ease_out(local / 0.25)
    if app <= 0:
        return y
    f = font("semi", 46)
    full = b["text"]
    nchar = int(len(full) * min(1, max(0, (local - 0.1) / max(0.5, len(full) * 0.035))))
    txt = full[:nchar] + ("|" if nchar < len(full) and int(local * 6) % 2 == 0 else "")
    lines = wrap(d, full, f, width - 150)
    shown = wrap(d, txt, f, width - 150) if txt else [""]
    bh = 70 + len(lines) * 60
    x = PAD + int(60 * (1 - app))
    alpha = int(255 * app)
    verdict_t = local - (0.1 + len(full) * 0.035 + 0.25)
    good = b.get("verdict") == "good"
    border = (GREEN if good else RED) if verdict_t > 0 and b.get("verdict") else (70, 90, 130)
    d.rounded_rectangle((x, y, x + width, y + bh), radius=34, fill=(16, 26, 46, int(235 * app)), outline=border + (alpha,), width=4)
    d.text((x + 34, y + 18), "YOU" if b.get("who", "you") == "you" else "AI", font=font("bold", 26), fill=(130, 150, 190, alpha))
    yy = y + 52
    for ln in shown:
        d.text((x + 34, yy), ln, font=f, fill=(255, 255, 255, alpha))
        yy += 60
    if verdict_t > 0 and b.get("verdict"):
        sc = back_out(verdict_t / 0.3)
        r = 46 * sc
        cx, cy = x + width - 20, y + 10
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(GREEN if good else RED) + (255,))
        if sc > 0.3:
            d.text((cx, cy + 2), "✓" if good else "✕", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(52 * sc)) if os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") else font("black", int(52 * sc)), fill=(255, 255, 255, 255), anchor="mm")
        if not good:
            d.line((x + 30, y + 52 + 30, x + 30 + min(width - 120, d.textlength(lines[0], font=f)) * min(1, verdict_t / 0.25), y + 52 + 30), fill=RED + (255,), width=6)
    return y + bh + 34


SCENE_KINDS = {"intro", "hook", "text", "tip", "count", "myth", "stat", "compare", "quiz", "talk", "media", "outro"}
LAST_INFO = {}


def validate(spec):
    """Warnings (not errors) about a spec, so the posting step can see what to fix."""
    w = []
    kinds = [sc.get("kind") for sc in spec.get("scenes", [])]
    for i, sc in enumerate(spec.get("scenes", [])):
        k = sc.get("kind")
        if k not in SCENE_KINDS:
            w.append(f"scene {i}: unknown kind {k!r} (drawn as 'text')")
        if not sc.get("say"):
            w.append(f"scene {i}: no 'say'")
        need = {"myth": ("myth", "fact"), "stat": ("value",), "compare": ("left", "right"), "quiz": ("question", "options"),
                "count": ("n",), "media": ("media",)}.get(k, ())
        for f in need:
            if not sc.get(f):
                w.append(f"scene {i} ({k}): missing '{f}'")
    words = sum(len((sg["t"] if isinstance(sg, dict) else sg).split())
                for sc in spec.get("scenes", []) for sg in (sc.get("say") if isinstance(sc.get("say"), list) else [sc.get("say") or ""]))
    if spec.get("platform") == "tiktok":
        if not 25 <= words <= 75:
            w.append(f"tiktok: {words} spoken words (aim for 30-65)")
    elif not 55 <= words <= 110:
        w.append(f"reel: {words} spoken words (aim for 70-100)")
    if len(kinds) >= 4 and len(set(kinds)) <= 2:
        w.append("only one or two scene kinds: vary the structure")
    return w


def _card_for(res, sc):
    """Card (x, y, w, h) the media is drawn in. Full frame (0, 0, W, H) = full-bleed footage."""
    full = sc.get("kind") == "media"
    if res.get("screen") == "mobile":
        return (PAD, 330, SAFE_W, 900) if full else (PAD, 600, SAFE_W, 560)
    if res.get("screen") == "desktop":
        return (PAD, 520, SAFE_W, 640) if full else (PAD, 600, SAFE_W, 560)
    return (0, 0, W, H) if full else (PAD, 600, SAFE_W, 560)


def _clip_dims(res, card):
    x, y, w, h = card
    if res.get("screen") == "mobile":
        return int(min(w, h * 0.5)), h
    if res.get("screen") == "desktop":
        return w - 16, h - 62
    return w, h


def render(spec, out_dir):
    voice = Voice(CHAR, spec.get("voice_override"))
    platform = spec.get("platform", "instagram")
    tiktok = platform == "tiktok"
    scenes = [dict(sc) for sc in spec["scenes"]]
    day = _day_index(spec)
    seed = zlib.crc32(spec.get("slug", "").encode())
    theme_name = spec.get("theme") if spec.get("theme") in THEMES else THEME_ORDER[(day + (3 if tiktok else 0)) % len(THEME_ORDER)]
    theme = THEMES[theme_name]
    global BLUE, CYAN
    BLUE, CYAN = theme["accent"], theme["accent2"]
    mspec = spec.get("music") or {}
    music_cfg = dict(bpm=int(mspec.get("bpm") or (120 + seed % 9 if tiktok else 100 + (seed % 5) * 5)),
                     progression=int(mspec.get("progression", seed % 4)), semitones=int(mspec.get("semitones", (seed // 7) % 7 - 3)))
    warnings = validate(spec)
    intro_style = spec.get("intro_style") or INTRO_STYLES[day % len(INTRO_STYLES)]
    if tiktok:
        spec = dict(spec, intro=False)          # TikTok: cold open, Gadi pops in during the first line
    if spec.get("intro", True) is not False and scenes[0]["kind"] != "intro":
        custom = spec.get("intro") if isinstance(spec.get("intro"), list) else None
        pool = CHAR["intros"]
        say = custom or pool[(day * 7) % len(pool)]
        scenes = [{"kind": "intro", "say": say}] + scenes
    # --- timeline from voice durations
    t0, vtrack_parts, timeline = 0.0, [], []
    spec_segments = [sc["say"] if isinstance(sc["say"], list) else [{"t": sc["say"], "emo": "neutral"}] for sc in scenes]

    def takes(segs):
        """Sentence groups said in one breath; a segment with "pause_after" ends a take (a real pause)."""
        out, cur = [], []
        for sg in segs:
            cur.append(sg)
            if sg.get("pause_after"):
                out.append((cur, float(sg["pause_after"])))
                cur = []
        if cur:
            out.append((cur, 0.0))
        return out

    def utterances(text):
        """The expressive voice drops the pitch of a yes/no question that runs straight on into the next
        sentence ("...old phone? Don't delete..."): say such a question as its own utterance, so it ends
        like a question (and the intonation shaper can find its end)."""
        if voice.mode != "chatterbox":
            return [text]
        import prosody
        out, cur = [], []
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            cur.append(sent)
            if prosody.question_kind(sent) == "yn":
                out.append(" ".join(cur))
                cur = []
        if cur:
            out.append(" ".join(cur))
        return out or [text]

    def say_take(text, spd):
        us = utterances(text)
        if len(us) == 1:
            return voice.say(text, speed=spd)
        gap = np.zeros(int(0.14 * A.SR))
        pieces = []
        for u in us:
            pieces += [voice.say(u, speed=spd), gap]
        return np.concatenate(pieces[:-1])

    def synth_scene(i, mult=1.0):
        parts, words_rel, segs_rel, pos = [], [], [], 0.0
        for group, pause in takes(spec_segments[i]):
            text = " ".join(sg["t"] for sg in group)
            tts = text   # keep "!" and "?": exclamations must sound like exclamations
            emos = [sg.get("emo", "neutral") for sg in group]
            spd = float(np.mean([A.EMOTIONS.get(e, A.EMOTIONS["neutral"])[0] for e in emos])) * spec.get("speed", 1.0) * voice.speed * mult
            clip = A.fade(A.speech_level(say_take(tts, spd)))
            dur = len(clip) / A.SR
            parts.append((pos, clip))
            ws = None
            if voice.mode != "silent" and os.environ.get("GADI_ALIGN", "1") == "1":
                try:   # captions follow the real audio, not a guess from word length
                    import align
                    al, _wer = align.align(clip, A.SR, text, aliases=voice.cfg.get("asr_aliases"))
                    if al and len(al) == len(text.split()):
                        ws = [(w, pos + a_, pos + b_) for w, a_, b_ in al]
                except Exception as e:  # noqa: BLE001
                    print("caption alignment skipped:", repr(e))
            if ws is None:
                ws = word_times(text, pos, dur)
            words_rel += ws
            k = 0
            for sg in group:
                n = len(sg["t"].split())
                if ws[k:k + n]:
                    segs_rel.append((ws[k][1], ws[k + n - 1][2], sg.get("emo", "neutral")))
                k += n
            pos += dur + pause
        total_len = max(0.3, pos)
        buf = np.zeros(int(total_len * A.SR) + 10)
        for at, cl in parts:
            A.add(buf, cl, at)
        speech = sum(len(cl) for _, cl in parts) / A.SR
        return dict(text=" ".join(sg["t"] for sg in spec_segments[i]), clip=buf, words=words_rel, segs=segs_rel,
                    wps=len(words_rel) / max(0.3, speech), mult=mult)

    voice.prepare([u for segs in spec_segments for group, _ in takes(segs)
                   for u in utterances(" ".join(sg["t"] for sg in group))])
    clips = [synth_scene(i) for i in range(len(scenes))]
    if voice.mode == "kokoro":  # normal conversational pace in every scene (re-synthesise, never time-stretch)
        pace = voice.cfg.get("pace_words_per_sec", {"target": 3.1, "min": 2.9, "max": 3.3})
        for _ in range(2):
            for i, c in enumerate(clips):
                if not pace["min"] <= c["wps"] <= pace["max"]:
                    clips[i] = synth_scene(i, float(np.clip(c["mult"] * pace["target"] / c["wps"], 0.8, 1.3)))
    shaper = None
    natural = voice.mode == "chatterbox"
    if (voice.pro is not None or natural) and os.environ.get("GADI_INTONATION", "1") == "1":
        import intonation
        import prosody
        shaper = intonation.get()
    for i, c in enumerate(clips):   # questions rise, *emphasis* stands out (pitch only, timbre kept)
        if shaper is None:
            break
        ws, em = prosody.split_words(c["text"])
        yn = [(a, b) for a, b in prosody.sentences(ws) if prosody.question_kind(" ".join(ws[a:b + 1])) == "yn"]
        if natural:   # the expressive voice stresses words itself; only a yes/no question that ends flat is lifted
            if not yn:
                continue
            em = [False] * len(ws)
        try:
            c["clip"] = shaper.shape(c["clip"], A.SR, [{"words": ws, "emph": em, "yn_last": yn}], keep_rise=natural)
        except Exception as e:  # noqa: BLE001 - never lose a video over intonation
            print("intonation shaping failed:", repr(e))
    if shaper is not None:
        voice.plans.append({"intonation": shaper.log})
        print("intonation:", json.dumps(shaper.log)[:1500])
    for i, sc in enumerate(scenes):
        if tiktok:   # fast cuts: almost no air between lines
            lead = 0.12 if i == 0 else 0.16
            tail = 0.45 if i == len(scenes) - 1 else 0.08
        else:
            lead = 0.5 if sc["kind"] == "intro" else 0.35
            tail = 0.9 if sc["kind"] == "outro" else 0.25
        if sc.get("kind") == "media" or sc.get("hold"):
            tail += float(sc.get("hold", 0.4 if not tiktok else 0.2))   # let the footage breathe
        clip = clips[i]["clip"]
        d = len(clip) / A.SR
        start = t0 + lead
        vtrack_parts.append((start, clip))
        words = [(w, start + a_, start + b_) for (w, a_, b_) in clips[i]["words"]]
        segtl = [(start + a_, start + b_, e) for (a_, b_, e) in clips[i]["segs"]]
        length = lead + d + tail
        sc["say"] = clips[i]["text"]
        timeline.append(dict(sc=sc, start=t0, vstart=start, vdur=d, end=t0 + length, words=words, segs=segtl))
        t0 += length
    total = t0
    # --- real footage (resolved now so a failure only drops the footage, never the video)
    credits, media = [], {}
    for k, tl in enumerate(timeline):
        sc = tl["sc"]
        if not sc.get("media"):
            continue
        import media as MEDIA
        res = MEDIA.resolve(sc["media"])
        if "error" in res:
            warnings.append(f"scene {k} ({sc['kind']}): media skipped: {res['error']}")
            continue
        try:
            card = _card_for(res, sc)
            cw, ch = _clip_dims(res, card)
            mc = MediaClip(res, cw, ch, tl["end"] - tl["start"] + 0.5, float(sc["media"].get("start", 0)))
            media[k] = (mc, card)
            cr = dict(res["credit"], scene=k)
            credits.append(cr)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"scene {k}: media unreadable: {e!r}"[:200])
    # --- audio
    voice_buf = np.zeros(int(total * A.SR) + A.SR)
    for at, clip in vtrack_parts:
        A.add(voice_buf, clip, at)
    voice_buf = voice_buf[: int(total * A.SR)]
    if voice.mode == "kokoro" and abs(voice.cfg.get("pitch_semitones", 0)) > 0.05:   # one constant shift for the whole video
        voice_buf = A.pitch_shift(voice_buf, voice.cfg["pitch_semitones"])
    if voice.mode == "chatterbox":   # cloned timbre already carries Gadi's pitch; only a whisper of sheen
        voice_buf = A.polish_voice(voice_buf, tint=(voice.cfg.get("chatterbox") or {}).get("robot_tint", 0.0))
    else:
        voice_buf = A.robotize(voice_buf, voice.cfg.get("robot_tint", 0.2))
    qa_dir = os.environ.get("SOCIAL_QA_DIR")
    if qa_dir:
        os.makedirs(qa_dir, exist_ok=True)
        stem = (voice_buf / (np.abs(voice_buf).max() + 1e-9) * 0.9 * 32767).astype("<i2")
        with wave.open(os.path.join(qa_dir, spec["slug"] + "-voice.wav"), "wb") as wv:
            wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(A.SR); wv.writeframes(stem.tobytes())
        segs_out = []
        for tl in timeline:
            for (a, b, e) in tl["segs"]:
                segs_out.append({"start": round(a, 3), "end": round(b, 3), "emo": e})
        texts = [sg["t"] for sc0 in spec_segments for sg in sc0]
        for so, tx in zip(segs_out, texts):
            so["text"] = tx
        json.dump({"slug": spec["slug"], "segments": segs_out}, open(os.path.join(qa_dir, spec["slug"] + "-timeline.json"), "w"), indent=1)
        json.dump({"engine": "misaki+cmu+spacy" if voice.pro is not None else "espeak", "takes": voice.plans},
                  open(os.path.join(qa_dir, spec["slug"] + "-prosody.json"), "w"), indent=1)
    venv_frames = A.envelope(voice_buf, FPS)
    duck = A.sample_env(voice_buf, 0.25)
    intro_end = timeline[0]["end"] if timeline[0]["sc"]["kind"] == "intro" else 0
    hook_end = next((tl["end"] for tl in timeline if tl["sc"]["kind"] == "hook"), intro_end)
    outro_start = timeline[-1]["start"] if timeline[-1]["sc"]["kind"] == "outro" else total
    if tiktok:
        intensity = lambda at: 0.85 if at < hook_end else (0.6 if at >= outro_start and outro_start > 0 else 1.0)  # noqa: E731
    else:
        intensity = lambda at: 0.35 if at < intro_end else 0.7 if at < hook_end else (0.45 if at >= outro_start else 1.0)  # noqa: E731
    mus = A.music(total, intensity=intensity, **music_cfg)
    mus = mus * (0.30 - 0.24 * np.clip(duck[: len(mus)] * 2.5, 0, 1))
    fx = np.zeros_like(voice_buf)
    A.seed_sfx(spec["slug"])
    ev = V.Events()                                   # visual events, timed with the sound effects
    if intro_end:
        A.add(fx, A.whoosh(0.5), 0.0, 0.7)
        A.add(fx, A.chirp(), 0.42, 0.6)
        # Foley that matches each intro style's motion (timings follow the intro animation curves)
        foley = {
            "drop":  [("land", 0.27, 0.9), ("hop", 0.55, 0.6)],
            "slide": [("tap", 0.58, 0.7)],
            "pop":   [("hop", 0.12, 0.7), ("toggle", 0.5, 0.5)],
            "peek":  [("tap", 0.28, 0.5), ("hop", 0.55, 0.6), ("land", 0.88, 0.5)],
            "zoom":  [("swell", 0.0, 0.55), ("toggle", 0.45, 0.5)],
            "flyin": [("zip", 0.05, 0.45), ("hop", 0.6, 0.5)],
        }.get(intro_style, [])
        for role, at, g in foley:
            A.add(fx, A.gadi_move(role), at, g)
            if role in ("land", "hop") and at > 0.2:
                ev.add("dust", at, W / 2, 1905, 1.0 if role == "land" else 0.7)
        A.add(fx, A.gadi_move("tag"), 0.66, 0.55)       # GADI name tag pops in
        ev.add("sparkle", 0.72, W / 2, 315)
    for k, tl in enumerate(timeline):
        sc = tl["sc"]
        if k > 0:
            A.add(fx, A.whoosh(), tl["start"] - 0.15, 0.5)
            if sc["kind"] == "tip":
                A.add(fx, A.pop(500, 1200, 0.1), tl["start"] + 0.12, 0.6)
        for b in sc.get("bubbles", []):
            bt = tl["vstart"] + b.get("at", 0.3) * tl["vdur"]
            A.add(fx, A.pop(), bt, 0.45)
            n = len(b["text"])
            for c in range(0, n, 2):
                A.add(fx, A.click(), bt + 0.1 + c * 0.035, 0.35)
            vt = bt + 0.1 + n * 0.035 + 0.25
            if b.get("verdict") == "good":
                A.add(fx, A.ding(), vt, 0.5)
                A.add(fx, A.gadi_move("toggle"), vt + 0.12, 0.35)   # Gadi's thumbs-up
                ev.add("confetti", vt)
            elif b.get("verdict") == "bad":
                A.add(fx, A.buzz(), vt, 0.5)
                A.add(fx, A.gadi_move("hop"), vt + 0.15, 0.35)      # Gadi's shrug
        if sc["kind"] == "hook":
            A.add(fx, A.impact(), tl["start"], 0.8)
            ev.add("flash", tl["start"], strength=0.8)
            for w, a, b_ in tl["words"]:
                if w.strip(".,!?*").upper() == sc.get("stamp", "").upper():
                    A.add(fx, A.impact(0.6), a, 0.6)
                    A.add(fx, A.gadi_move("bell"), a, 0.3)
                    ev.add("flash", a, strength=0.6)
                    ev.add("shake", a, strength=0.8)
                    ev.add("sparkle", a + 0.05, W * 0.3, 420)
        rv = tl["vstart"] + float(sc.get("at", 0.45)) * tl["vdur"]     # reveal moment of myth/compare/quiz
        tl["reveal"] = rv
        if sc["kind"] == "myth":
            A.add(fx, A.buzz(), rv, 0.5)
            ev.add("shake", rv, strength=0.5)
            A.add(fx, A.ding(), rv + 0.45, 0.45)
            ev.add("sparkle", rv + 0.5, W * 0.75, 1000)
        elif sc["kind"] == "compare":
            A.add(fx, A.whoosh(), rv - 0.1, 0.45)
            A.add(fx, A.ding(), rv + 0.25, 0.4)
        elif sc["kind"] == "quiz":
            for j in range(len(sc.get("options", []))):
                A.add(fx, A.pop(600 + 120 * j, 1300, 0.08), tl["vstart"] + 0.15 + j * 0.22, 0.4)
            A.add(fx, A.ding(), rv, 0.55)
            ev.add("confetti", rv)
        elif sc["kind"] in ("count", "stat"):
            A.add(fx, A.impact(0.6), tl["start"] + 0.05, 0.55)
            ev.add("flash", tl["start"] + 0.05, strength=0.4)
            if sc["kind"] == "stat":
                ev.add("sparkle", tl["start"] + 0.7, W / 2, 560)
        elif sc["kind"] == "media":
            A.add(fx, A.whoosh(0.35), tl["start"], 0.4)
        if tiktok and k > 0 and sc["kind"] not in ("hook",):
            ev.add("flash", tl["start"], strength=0.25)
        if tiktok and k == 0:
            A.add(fx, A.gadi_move("hop"), 0.12, 0.5)
        if sc["kind"] == "outro":
            A.add(fx, A.shimmer(), tl["start"] + 0.2, 0.55)
    voice_buf = voice_buf / (np.abs(voice_buf).max() + 1e-9) * 0.9
    bed = mus + fx * 0.45
    mix = bed + voice_buf
    if qa_dir:
        for name, sig in (("voice-rel", voice_buf), ("bed-rel", bed)):
            pcm = (np.clip(sig / (np.abs(mix).max() + 1e-9), -1, 1) * 32767).astype("<i2")
            with wave.open(os.path.join(qa_dir, f"{spec['slug']}-{name}.wav"), "wb") as wv:
                wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(A.SR); wv.writeframes(pcm.tobytes())
    mix = A.master(mix)
    # stereo: slight width on music/fx
    left = mix
    right = np.concatenate([mix[:0], mix])
    stereo = np.stack([left, right], 1)
    wav_path = os.path.join(out_dir, spec["slug"] + ".wav")
    with wave.open(wav_path, "wb") as wv:
        wv.setnchannels(2); wv.setsampwidth(2); wv.setframerate(A.SR)
        wv.writeframes((stereo * 32767).astype("<i2").tobytes())

    # --- video
    bd = Backdrop(seed=seed % 1000, theme=theme)
    beat = 60 / music_cfg["bpm"]
    GRAD = Image.new("RGBA", (W, H), (0, 0, 0, 0))          # darkens full-bleed footage behind text
    gy = np.linspace(0, 1, H)
    ga = np.clip(np.maximum((0.26 - gy) / 0.26 * 190, (gy - 0.58) / 0.42 * 215), 0, 215).astype(np.uint8)
    GRAD.putalpha(Image.fromarray(np.repeat(ga[:, None], W, 1)))
    symf = (lambda sz: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
            if os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") else font("black", sz))
    cap_w = SAFE_W - 140 if tiktok else SAFE_W         # TikTok's like/comment rail covers the right edge
    cap_cx = W / 2 - 50 if tiktok else W / 2

    def card(d, x, y, w, lines, f, label, col, alpha=255, fill=(16, 26, 46)):
        """Rounded card with a coloured label pill; returns its bottom y."""
        h = 70 + len(lines) * int(f.size * 1.16) + 20
        d.rounded_rectangle((x, y, x + w, y + h), radius=36, fill=fill + (int(235 * alpha / 255),), outline=col + (alpha,), width=5)
        lf = font("black", 40)
        lw = d.textlength(label, font=lf) + 52
        d.rounded_rectangle((x + 30, y - 30, x + 30 + lw, y + 30), radius=30, fill=col + (alpha,))
        d.text((x + 30 + lw / 2, y), label, font=lf, fill=(255, 255, 255, alpha), anchor="mm")
        yy = y + 58
        for ln in lines:
            d.text((x + 40, yy), ln, font=f, fill=(255, 255, 255, alpha))
            yy += int(f.size * 1.16)
        return y + h

    def media_then_bubbles(lay, k, tl, sc, t, local, by):
        """Real footage (if this scene has it) under the title, then any chat bubbles; returns the next free y."""
        if k in media:
            mc, (cx0, cy0, cw0, ch0) = media[k]
            y0 = min(max(by, 480), 1190 - ch0)
            draw_media_box(lay, mc, local, tl["end"] - tl["start"], cx0, y0, cw0, ch0, appear=ease_out((local - 0.1) / 0.3))
            cr = mc.res.get("credit", {}).get("text")
            credit_line(ImageDraw.Draw(lay), cr, cx0 + 6, y0 + ch0 + 10, alpha=200)
            by = y0 + ch0 + 50
        for b in sc.get("bubbles", []):
            bt = tl["vstart"] + b.get("at", 0.3) * tl["vdur"]
            if t >= bt:
                by = bubble(lay, b, t - bt, by)
        return by
    icon = Image.open(os.path.join(ASSETS, "g-dark.png")).convert("RGB")
    n_frames = int(total * FPS)
    out_mp4 = os.path.join(out_dir, spec["slug"] + ".mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", wav_path, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_mp4],
                          stdin=subprocess.PIPE)
    small_icon = icon.resize((64, 64), Image.LANCZOS)
    big_icon = icon.resize((520, 520), Image.LANCZOS)
    import cover as COVER
    cover_bg = _cover_still(spec, media, timeline)
    cover_layout, cover_palette = COVER.choose(spec, has_bg=cover_bg is not None)
    try:
        cover_img = COVER.make(spec, GADI, bg=cover_bg).convert("RGB")
    except Exception as e:  # noqa: BLE001  a cover problem must never cost the video
        warnings.append(f"cover {cover_layout}/{cover_palette} failed, used classic: {e!r}"[:200])
        cover_layout, cover_palette = "classic", "navy"
        cover_img = COVER.make(dict(spec, cover=dict(spec.get("cover") or {}, layout="classic", palette="navy")), GADI).convert("RGB")
    thumb_frame = None
    for fi in range(n_frames):
        if fi < 3:   # first frames = designed cover (used as the post thumbnail: offset 0)
            ff.stdin.write(cover_img.tobytes())
            continue
        t = fi / FPS
        k = max(j for j, tl in enumerate(timeline) if tl["start"] <= t)
        tl = timeline[k]
        sc = tl["sc"]
        local = t - tl["start"]
        pulse = max(0.0, 1 - ((t % beat) / beat) * 3)
        trans = 1 - ease_out(local / 0.3) if k > 0 else 0
        frame = bd.frame(t, pulse, speed=1 + 4 * trans)
        gpop = back_out(min(1.0, (t - 0.1) / 0.35)) if (tiktok and k == 0) else 1.0   # TikTok: Gadi pops in

        def pg(lay_, cx_, ground_, size_, t_, **kw):
            if gpop > 0.08:
                place_gadi(lay_, cx_, ground_, size_ * gpop, t_, **kw)
        gx_side = {"left": 250, "right": W - 250, "center": W * 0.5}.get(sc.get("gadi"))
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        # header
        lay.paste(small_icon, (PAD, 110))
        d.text((PAD + 82, 142), "GADIMEL", font=font("black", 36), fill=(255, 255, 255, 255), anchor="lm")
        if spec.get("label"):
            lf = font("black", 64)
            lw = d.textlength(spec["label"], font=lf) + 60
            d.rounded_rectangle((W - PAD - lw, 100, W - PAD, 190), radius=45, fill=YELLOW + (255,))
            d.text((W - PAD - lw / 2, 146), spec["label"], font=lf, fill=(10, 16, 30, 255), anchor="mm")
        emo_now = next((e for a, b, e in tl["segs"] if a - 0.1 <= t <= b + 0.15), None)
        emo_start = next((a for a, b, e in tl["segs"] if a - 0.1 <= t <= b + 0.15), None)
        dflt = CHAR["emotion_defaults"].get(emo_now or "neutral", {"face": "talk", "move": "idle"})
        face_now, move_now = dflt["face"], dflt["move"]
        mt = (t - emo_start) if emo_start is not None else 9.0
        eage = mt
        mouth = float(venv_frames[min(fi, len(venv_frames) - 1)]) if tl["vstart"] <= t <= tl["vstart"] + tl["vdur"] else 0.0
        if sc["kind"] == "intro":
            def intro_pose(lc):
                e = ease_out(lc / 0.6)
                close = (W / 2, 1890, 1.75)          # every style ends in the same close-up
                st = intro_style
                if st == "drop":                      # falls from above, bounces on landing
                    bounce = abs(math.sin(min(1, lc / 0.6) * math.pi * 2.2)) * (1 - e) * 120
                    cx, ground, size = W / 2, -200 + (close[1] + 200) * e - bounce, 1.75
                    mv, face = ("jolt", "wow") if lc < 0.8 else ("wave", "happy")
                elif st == "slide":                   # whooshes in from the left
                    cx, ground, size = -500 + (W / 2 + 500) * e, close[1], 1.0 + 0.75 * e
                    mv, face = ("lean", "wink") if lc < 0.9 else ("wave", "happy")
                elif st == "pop":                     # pops up from the bottom edge
                    cx, ground, size = W / 2, H + 900 - (H + 900 - close[1]) * back_out(min(1, lc / 0.5)), 1.75
                    mv, face = ("celebrate", "wow") if lc < 1.0 else ("wave", "happy")
                elif st == "peek":                    # peeks in from the right edge, then hops in
                    if lc < 0.5:
                        cx, ground, size = W + 120 - 260 * ease_out(lc / 0.3), close[1], 1.75
                    else:
                        cx, ground, size = W + 120 - 260 - (W / 2 + 120 - 260) * ease_out((lc - 0.5) / 0.4), close[1], 1.75
                    mv, face = ("think", "wink") if lc < 0.5 else ("wave", "happy")
                elif st == "zoom":                    # straight in from far away
                    cx, ground, size = W / 2, 980 + (close[1] - 980) * e, 0.12 + 1.63 * e
                    mv, face = ("thumbs", "happy") if lc > 0.4 else ("idle", "wow")
                else:                                 # flyin: far away, spinning, from the right
                    cx, ground, size = W / 2 + 260 * (1 - e), 980 + (close[1] - 980) * e, 0.12 + 1.63 * e
                    mv, face = ("spin", "wow") if lc < 0.5 else ("wave", "happy")
                if lc > tl["end"] - tl["start"] - 0.3:
                    mv = "idle"
                return cx, ground, size, mv, face

            close = (W / 2, 1890, 1.75)
            done = local >= 0.6
            cx, ground, size, mv, face = intro_pose(local)
            if 0.02 < local < 0.62:                 # motion trail: two fading ghosts on the path just travelled
                for lag, ga in ((0.08, 0.16), (0.04, 0.3)):
                    gx, gg, gs, gmv, gface = intro_pose(max(0.0, local - lag))
                    if abs(gx - cx) + abs(gg - ground) + abs(gs - size) * 400 > 18:
                        gimg, (gax, gay) = GADI.render(t - lag, size=gs, face=gface, move=gmv, move_t=max(0.0, local - lag))
                        paste(lay, V.ghost(gimg, ga), gx - gax, gg - gay)
            place_gadi(lay, cx, ground, size, t, mouth=mouth, face=face, move=mv,
                       move_t=local if local < 0.5 else local - 0.5, emote=emo_now if done else None, emote_age=eage)
            pa = back_out((local - 0.65) / 0.3)
            if pa > 0:
                tag = font("black", int(96 * min(1.2, pa)))
                tw = d.textlength("GADI", font=tag) + 90
                d.rounded_rectangle((W / 2 - tw / 2, 250, W / 2 + tw / 2, 250 + 130 * min(1.2, pa)), radius=60, fill=BLUE + (255,))
                d.text((W / 2, 250 + 66 * min(1.2, pa)), "GADI", font=tag, fill=(255, 255, 255, 255), anchor="mm")
                d.text((W / 2, 420), "your smart-habit buddy", font=font("bold", 44), fill=CYAN + (int(255 * min(1, pa)),), anchor="mm")
            cap_y = 560
        elif sc["kind"] in ("hook", "text") or sc["kind"] not in SCENE_KINDS:
            # headline words slam in
            y = 300
            lines = sc.get("headline") or sc.get("lines") or ([sc["title"]] if sc.get("title") else [])
            n = len(lines)
            for li, line in enumerate(lines):
                appear = tl["vstart"] + (li / n) * tl["vdur"] * 0.62
                p = (t - appear)
                if p < 0:
                    continue
                sc_ = back_out(p / 0.22)
                is_stamp = line.upper() == sc.get("stamp", "").upper()
                col = RED if is_stamp else (255, 255, 255)
                txt = line.upper() if is_stamp else line
                base = fit_line(d, txt, "black", 200 if is_stamp else 112, SAFE_W - (100 if is_stamp else 10), stroke=4).size
                fs = int(base * (0.6 + 0.4 * min(1.0, sc_)))
                f = font("black", fs)
                if is_stamp:
                    tw = d.textlength(txt, font=f)
                    stamp = Image.new("RGBA", (int(tw + 80), fs + 70), (0, 0, 0, 0))
                    sd = ImageDraw.Draw(stamp)
                    sd.rounded_rectangle((4, 4, stamp.width - 4, stamp.height - 4), radius=24, outline=RED + (255,), width=12)
                    sd.text((40, 18), txt, font=f, fill=RED + (255,))
                    stamp = stamp.rotate(-6, expand=True, resample=Image.BICUBIC)
                    lay.alpha_composite(stamp, (int(PAD - 10), int(y - 20)))
                    y += stamp.height + 10
                else:
                    # long headline lines wrap onto two lines before they shrink; never wider than the safe area
                    hf, hlines = fit_block(d, txt, "black", 112, SAFE_W - 10, 2, min_size=40)
                    f = font("black", max(20, int(hf.size * (0.6 + 0.4 * min(1.0, sc_)))))
                    for hl in hlines:
                        d.text((PAD, y), hl, font=f, fill=col + (255,), stroke_width=4, stroke_fill=(0, 0, 0, 255))
                        y += int(f.size * 1.12)
            by = media_then_bubbles(lay, k, tl, sc, t, local, y + 40)
            pg(lay, gx_side or W * 0.5, 1730, 0.6, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=math.sin(t))
            cap_y = min(max(1180, by + 10), 1330)   # never on top of the chat bubble
        elif sc["kind"] == "tip":
            p = back_out(local / 0.35)
            r = int(78 * p)
            cx, cy = PAD + 78, 300
            if r > 0:
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BLUE + (255,))
                d.text((cx, cy + 2), str(sc.get("n", "")), font=font("black", int(72 * p) + 1), fill=(255, 255, 255, 255), anchor="mm")
            ta = ease_out((local - 0.15) / 0.35)
            f, tlines = fit_block(d, sc.get("title", ""), "black", 88, SAFE_W, 3)
            yy = 410 + int(40 * (1 - ta))
            for ln in tlines:
                d.text((PAD, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)))
                yy += int(f.size * 1.14)
            by = media_then_bubbles(lay, k, tl, sc, t, local, max(yy + 40, 560))
            # reacts to the verdict on the chat bubble: thumbs-up for good, shrug for bad
            for b in sc.get("bubbles", []):
                vt = tl["vstart"] + b.get("at", 0.3) * tl["vdur"] + 0.1 + len(b["text"]) * 0.035 + 0.25
                if 0 <= t - vt < 1.3 and b.get("verdict"):
                    face_now, move_now, mt = ("happy", "thumbs", t - vt) if b["verdict"] == "good" else ("serious", "shrug", t - vt)
            pg(lay, gx_side or 250, 1720, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=0.6 if (gx_side or 250) < W / 2 else -0.6)
            cap_y = 1300 if by < 1250 else by + 10
            cap_y = min(cap_y, 1330)
            # place captions to the right of the mascot area: center over full width but above it
            cap_y = min(max(by + 10, 1150), 1260)
        elif sc["kind"] == "count":                  # countdown: giant number, then the point
            p = back_out(local / 0.4)
            ntxt = str(sc.get("n", ""))
            if p > 0.02:
                nf = fit_line(d, ntxt, "black", 400, 560)
                fs = max(12, int(nf.size * (0.35 + 0.65 * min(1.08, p))))
                d.text((PAD - 6, 200), ntxt, font=font("black", fs), fill=CYAN + (255,), stroke_width=10, stroke_fill=(0, 0, 0, 255))
            ta = ease_out((local - 0.2) / 0.35)
            f, tlines = fit_block(d, sc.get("title", ""), "black", 92, SAFE_W, 3)
            yy = 660 + int(40 * (1 - ta))
            for ln in tlines:
                d.text((PAD, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)), stroke_width=4, stroke_fill=(0, 0, 0, int(255 * ta)))
                yy += int(f.size * 1.14)
            by = media_then_bubbles(lay, k, tl, sc, t, local, yy + 40)
            pg(lay, gx_side or W - 260, 1720, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=-0.6)
            cap_y = min(max(by + 10, 1150), 1260)
        elif sc["kind"] == "myth":                   # myth gets struck out, the fact slides in
            rv = tl["reveal"]
            a1 = ease_out(local / 0.3)
            f1, ml = fit_block(d, sc.get("myth", ""), "black", 72, SAFE_W - 80, 3, min_size=34)
            y1 = 330
            bot1 = card(d, PAD, y1, SAFE_W, ml, f1, "MYTH", RED, alpha=int(255 * a1 * (0.6 if t > rv + 0.4 else 1)), fill=(46, 14, 24))
            if t >= rv:
                sp = min(1.0, (t - rv) / 0.3)
                yy = y1 + 58
                for ln in ml:
                    lw = d.textlength(ln, font=f1) * sp
                    d.line((PAD + 36, yy + f1.size * 0.55, PAD + 44 + lw, yy + f1.size * 0.55), fill=RED + (255,), width=8)
                    yy += int(f1.size * 1.16)
                xs = back_out((t - rv) / 0.25)
                if xs > 0:
                    r = 62 * min(1.1, xs)
                    cx_, cy_ = W - PAD - 40, y1 + 10
                    d.ellipse((cx_ - r, cy_ - r, cx_ + r, cy_ + r), fill=RED + (255,))
                    d.text((cx_, cy_ + 2), "✕", font=symf(int(70 * min(1.1, xs)) + 1), fill=(255, 255, 255, 255), anchor="mm")
            bot = bot1
            if t >= rv + 0.35:
                e2 = ease_out((t - rv - 0.35) / 0.35)
                f2, fl = fit_block(d, sc.get("fact", ""), "black", 72, SAFE_W - 80, 3, min_size=34)
                tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                bot = card(ImageDraw.Draw(tmp), PAD, bot1 + 80, SAFE_W, fl, f2, "FACT", GREEN, fill=(10, 44, 32))
                paste(lay, tmp, int((1 - e2) * W * 0.9), 0)
                if 0 <= t - rv - 0.35 < 1.3:
                    face_now, move_now, mt = "happy", "thumbs", t - rv - 0.35
            elif t >= rv:
                face_now, move_now, mt = "serious", "shrug", t - rv
            pg(lay, gx_side or W * 0.5, 1740, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=math.sin(t))
            cap_y = min(max(bot + 40, 1150), 1300)
        elif sc["kind"] == "stat":                   # one big number that counts up
            val = str(sc.get("value", ""))
            mm = re.match(r"^([^0-9]*)([0-9][0-9,]*(?:\.[0-9]+)?)(.*)$", val)
            pr = ease_out((local - 0.1) / 1.0)
            shown = val
            if mm:
                raw = mm.group(2)
                num = float(raw.replace(",", ""))
                dec = len(raw.split(".")[1]) if "." in raw else 0
                cur_v = num * pr
                shown = mm.group(1) + (f"{cur_v:,.{dec}f}" if "," in raw else f"{cur_v:.{dec}f}") + mm.group(3)
            p = back_out(local / 0.35)
            vf = fit_line(d, val, "black", 300, SAFE_W, stroke=8)
            if p > 0.02:
                d.text((W / 2, 520), shown, font=font("black", max(12, int(vf.size * (0.5 + 0.5 * min(1.05, p))))),
                       fill=CYAN + (255,), anchor="mm", stroke_width=8, stroke_fill=(0, 0, 0, 255))
            ta = ease_out((local - 0.3) / 0.4)
            f, llines = fit_block(d, sc.get("label", ""), "black", 70, SAFE_W, 3)
            yy = 720 + int(30 * (1 - ta))
            for ln in llines:
                d.text((W / 2, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)), anchor="ma", stroke_width=4, stroke_fill=(0, 0, 0, int(255 * ta)))
                yy += int(f.size * 1.16)
            if sc.get("source"):
                credit_line(d, "Source: " + sc["source"], W / 2, yy + 20, alpha=int(200 * ta), anchor="ma", size=34)
                yy += 60
            by = media_then_bubbles(lay, k, tl, sc, t, local, yy + 30)
            pg(lay, gx_side or W * 0.5, 1740, 0.56, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=math.sin(t))
            cap_y = min(max(by + 10, 1180), 1300)
        elif sc["kind"] == "compare":                # before / after, or this vs that, stacked
            rv = tl["reveal"]
            L, R = sc.get("left") or {}, sc.get("right") or {}
            L = L if isinstance(L, dict) else {"text": str(L)}
            R = R if isinstance(R, dict) else {"text": str(R)}
            a1 = ease_out(local / 0.3)
            f1, l1 = fit_block(d, L.get("text", ""), "black", 64, SAFE_W - 80, 3, min_size=32)
            bot = card(d, PAD, 330 + int(30 * (1 - a1)), SAFE_W, l1, f1, L.get("label", "BEFORE").upper(), RED,
                       alpha=int(255 * a1 * (0.55 if t > rv + 0.3 else 1)), fill=(46, 14, 24))
            if t >= rv:
                e2 = ease_out((t - rv) / 0.35)
                f2, l2 = fit_block(d, R.get("text", ""), "black", 64, SAFE_W - 80, 3, min_size=32)
                bot = card(d, PAD, bot + 80 + int(80 * (1 - e2)), SAFE_W, l2, f2, R.get("label", "AFTER").upper(), GREEN,
                           alpha=int(255 * e2), fill=(10, 44, 32))
                if 0 <= t - rv - 0.2 < 1.3:
                    face_now, move_now, mt = "happy", "thumbs", t - rv - 0.2
            by = media_then_bubbles(lay, k, tl, sc, t, local, bot + 40)
            pg(lay, gx_side or W - 250, 1730, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=-0.6)
            cap_y = min(max(by + 10, 1150), 1300)
        elif sc["kind"] == "quiz":                   # question + 2-3 options, the answer lights up
            rv = tl["reveal"]
            ta = ease_out(local / 0.3)
            f, ql = fit_block(d, sc.get("question", ""), "black", 80, SAFE_W, 3, min_size=36)
            yy = 290
            for ln in ql:
                d.text((PAD, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)), stroke_width=4, stroke_fill=(0, 0, 0, int(255 * ta)))
                yy += int(f.size * 1.14)
            yy += 40
            ans = int(sc.get("answer", 0))
            for j, opt in enumerate(sc.get("options", [])[:3]):
                oa = back_out((t - tl["vstart"] - 0.15 - j * 0.22) / 0.25)
                if oa <= 0:
                    yy += 150
                    continue
                done = t >= rv
                right = j == ans
                col = GREEN if (done and right) else ((70, 80, 100) if done else BLUE)
                alpha = 255 if (not done or right) else 140
                x0 = PAD + int(60 * (1 - min(1, oa)))
                d.rounded_rectangle((x0, yy, x0 + SAFE_W, yy + 120), radius=60, fill=(16, 26, 46, int(alpha * 0.92)), outline=col + (alpha,), width=5)
                d.ellipse((x0 + 14, yy + 14, x0 + 106, yy + 106), fill=col + (alpha,))
                d.text((x0 + 60, yy + 61), "ABC"[j], font=font("black", 52), fill=(255, 255, 255, alpha), anchor="mm")
                of = fit_line(d, str(opt), "bold", 54, SAFE_W - 220)
                d.text((x0 + 130, yy + 60), str(opt), font=of, fill=(255, 255, 255, alpha), anchor="lm")
                if done and right:
                    d.text((x0 + SAFE_W - 60, yy + 60), "✓", font=symf(64), fill=GREEN + (255,), anchor="mm")
                yy += 150
            if t < rv:
                face_now, move_now = "think", "think"
            elif t - rv < 1.4:
                face_now, move_now, mt = "happy", "celebrate", t - rv
            pg(lay, gx_side or W * 0.5, 1760, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=math.sin(t))
            cap_y = min(max(yy + 10, 1150), 1300)
        elif sc["kind"] == "talk":                   # Gadi up close, telling it like a story (POV, mini story)
            yy = 250
            if sc.get("title"):
                ta = ease_out(local / 0.3)
                f, bl = fit_block(d, sc["title"], "black", 64, SAFE_W - 70, 2, min_size=34)
                bh = 50 + len(bl) * int(f.size * 1.15)
                d.rounded_rectangle((PAD, yy, W - PAD, yy + bh), radius=34, fill=(10, 16, 30, int(220 * ta)), outline=CYAN + (int(255 * ta),), width=4)
                y2 = yy + 25
                for ln in bl:
                    d.text((PAD + 35, y2), ln, font=f, fill=(255, 255, 255, int(255 * ta)))
                    y2 += int(f.size * 1.15)
                yy += bh + 40
            if k in media:
                by = media_then_bubbles(lay, k, tl, sc, t, local, yy)
                pg(lay, gx_side or 230, 1760, 0.5, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
                   emote=emo_now, emote_age=eage, look=0.6)
                cap_y = min(max(by + 10, 1180), 1300)
            else:
                by = media_then_bubbles(lay, k, tl, sc, t, local, yy)
                pg(lay, gx_side or W * 0.5, 1900, 1.05, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
                   emote=emo_now, emote_age=eage, look=math.sin(t * 0.8) * 0.6)
                cap_y = max(by + 10, 640)
        elif sc["kind"] == "media":                  # real footage: full-bleed clip/photo, or a product's real screen
            dur_s = tl["end"] - tl["start"]
            cr = None
            if k in media:
                mc, (cx0, cy0, cw0, ch0) = media[k]
                cr = mc.res.get("credit", {}).get("text")
                if mc.screen:
                    draw_media_box(lay, mc, local, dur_s, cx0, cy0, cw0, ch0, appear=ease_out(local / 0.3))
                    by = cy0 + ch0 + 20
                else:
                    frame = mc.frame(local, dur_s).convert("RGBA")
                    frame.alpha_composite(GRAD)
                    by = 1160
            else:
                by = 700
            if sc.get("title"):
                ta = ease_out((local - 0.1) / 0.3)
                f, tl_lines = fit_block(d, sc["title"], "black", 66, SAFE_W, 2, min_size=34)
                yy = 205 if (k in media and media[k][0].screen == "mobile") else 230
                for ln in tl_lines:
                    d.text((PAD, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)), stroke_width=5, stroke_fill=(0, 0, 0, int(255 * ta)))
                    yy += int(f.size * 1.1)
            if cr:
                credit_line(d, cr, PAD, min(by, 1250), alpha=210)
            pg(lay, gx_side or 190, 1800, 0.4, t, mouth=mouth, face=face_now, move=move_now, move_t=mt,
               emote=emo_now, emote_age=eage, look=0.6)
            cap_y = 1310 if (k in media and media[k][0].screen) else 1250
        else:  # outro
            minimal = tiktok or sc.get("style") == "minimal"   # TikTok: no logo card, straight to the last line
            p = back_out(local / 0.5)
            sz = int(420 * p) if not minimal else 0
            if sz > 10:
                ic = big_icon.resize((sz, sz), Image.LANCZOS)
                frame_rgb = frame.convert("RGB")
                region = frame_rgb.crop(((W - sz) // 2, 300, (W - sz) // 2 + sz, 300 + sz))
                from PIL import ImageChops
                mk = Image.new("L", (sz, sz), 0)
                ImageDraw.Draw(mk).ellipse((sz * 0.06, sz * 0.06, sz * 0.94, sz * 0.94), fill=255)
                mk = mk.filter(ImageFilter.GaussianBlur(sz * 0.06))
                frame_rgb.paste(ImageChops.lighter(region, ic), ((W - sz) // 2, 300), mk)
                frame = frame_rgb.convert("RGBA")
            ta = ease_out((local - 0.35) / 0.4)
            f, olines = fit_block(d, sc.get("title", ""), "black", 80, SAFE_W, 3)
            yy = (430 if minimal else 770) + int(30 * (1 - ta))
            for ln in olines:
                d.text((W / 2, yy), ln, font=f, fill=(255, 255, 255, int(255 * ta)), anchor="ma")
                yy += int(f.size * 1.17)
            btn = sc.get("button")
            if btn and ta > 0:
                bs = 1 + 0.05 * math.sin(t * 8)
                bf = fit_line(d, btn, "black", int(50 * bs), SAFE_W - 120)
                bw = d.textlength(btn, font=bf) + 110
                d.rounded_rectangle((W / 2 - bw / 2, yy + 30, W / 2 + bw / 2, yy + 30 + 110 * bs), radius=60, fill=BLUE + (int(255 * ta),))
                d.text((W / 2, yy + 30 + 55 * bs), btn, font=bf, fill=(255, 255, 255, int(255 * ta)), anchor="mm")
            pg(lay, W * 0.5, 1760, 0.56 if not minimal else 0.7, t, mouth=mouth, face=face_now if mouth > 0.1 else "happy",
               move="wave" if local > tl["vdur"] else move_now, move_t=mt if local <= tl["vdur"] else local - tl["vdur"],
               emote=emo_now, emote_age=eage)
            cap_y = 1220 if not minimal else 1060
        # captions (always on: accessibility)
        cur = None
        for ch in chunks(tl["words"]):
            if ch[0][1] - 0.05 <= t <= ch[-1][2] + 0.25:
                cur = ch
        if cur:
            caption(d, cur, t, min(cap_y, 1440) if not tiktok else min(cap_y, 1330), width=cap_w, cx=cap_cx)
        if not tiktok:   # progress bar (TikTok draws its own)
            d.rounded_rectangle((PAD, H - 120, W - PAD, H - 112), radius=4, fill=(255, 255, 255, 50))
            d.rounded_rectangle((PAD, H - 120, PAD + int((W - 2 * PAD) * t / total), H - 112), radius=4, fill=CYAN + (255,))
        if ev.active(t, {"confetti", "sparkle", "dust"}, 1.6):   # particles sit behind text so it stays readable
            pl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            V.draw_particles(pl, ev, t, W, H)
            frame.alpha_composite(pl)
        frame.alpha_composite(lay)
        img = frame.convert("RGB")
        # punch-zoom on scene change + shake on hook stamp
        z = 1 + 0.08 * trans
        if sc["kind"] == "hook" and local < 0.35:
            z = 1 + 0.06 * (1 - local / 0.35)
        if tiktok and k > 0 and k % 2 == 1 and local < 0.18:      # TikTok: alternate whip-pans with punch-zooms
            e = ease_out(local / 0.18)
            sh_ = Image.new("RGB", (W, H))
            sh_.paste(img, (int((1 - e) * W * 0.45), 0))
            img = sh_.filter(ImageFilter.GaussianBlur(int(14 * (1 - e)))) if e < 0.9 else sh_
            z = 1.0
        elif tiktok and k > 0:
            z = 1 + 0.12 * (1 - ease_out(local / 0.22)) if local < 0.22 else 1.0
        if z > 1.001:
            zw, zh = int(W * z), int(H * z)
            img = img.resize((zw, zh), Image.BILINEAR).crop(((zw - W) // 2, (zh - H) // 2, (zw - W) // 2 + W, (zh - H) // 2 + H))
        if sc["kind"] == "hook" and local < 0.5:
            sx = int(math.sin(t * 90) * 14 * (1 - local / 0.5))
            img = img.transform(img.size, Image.AFFINE, (1, 0, sx, 0, 1, 0))
        img = V.apply_frame(img, ev, t, FPS)
        if sc["kind"] == "hook" and abs(local - 1.3) < 1 / FPS:
            thumb_frame = img.copy()
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    os.remove(wav_path)
    thumb = os.path.join(out_dir, spec["slug"] + "-cover.jpg")
    cover_img.save(thumb, quality=92)
    LAST_INFO.clear()
    LAST_INFO.update(voice_engine=voice.engine_log or {"engine": voice.mode}, platform=platform, theme=theme_name, music=music_cfg, seconds=round(total, 2),
                     scene_kinds=[tl["sc"]["kind"] for tl in timeline], credits=credits, warnings=warnings,
                     cover={"layout": cover_layout, "palette": cover_palette})
    return [out_mp4, thumb]


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    os.makedirs(sys.argv[2], exist_ok=True)
    print("\n".join(render(spec, sys.argv[2])))
