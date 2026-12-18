"""Intonation shaping for Gadi's voice (Kokoro cannot be told to rise or stress a word).

Experiment (Dec 2026): with Gadi's voice, yes/no questions FALL 3-5 semitones at the end whatever
phoneme tricks are used (?, ??, ↗ arrows, stress marks), and *emphasis* stress marks barely change
pitch or loudness. So the shaping is done on the audio itself, locally:

  - yes/no question: the last word glides up (from ~25% into the word) so it ends ~2.5 st above the
    sentence's median pitch;
  - *emphasis* word: a smooth pitch peak (+2.5 st, Hann-shaped) and +2 dB.

Only the pitch (f0) is changed, with the WORLD vocoder: the spectral envelope (timbre) and timing
are kept, so the voice stays the same voice. Only a short window around each target word is
resynthesised and cross-faded back into the original take; everything else is untouched.
Word positions come from faster-whisper word timestamps aligned to the script.
If pyworld or faster-whisper is missing, shape() returns the audio unchanged.
"""
import re

import numpy as np

SR_WORK = 16000


def _norm(s):
    s = re.sub(r"[^a-z0-9' ]", " ", s.lower())
    return s.split()


def _align(script_words, heard):
    """script_words: list of str; heard: list of (word, start, end). Returns {script_index: (start, end)}."""
    st, meta = [], []
    for i, w in enumerate(script_words):
        for t in _norm(w):
            st.append(t); meta.append(i)
    ht, hm = [], []
    for w, a, b in heard:
        for t in _norm(w):
            ht.append(t); hm.append((a, b))
    D = np.zeros((len(st) + 1, len(ht) + 1), int)
    D[:, 0] = range(len(st) + 1); D[0, :] = range(len(ht) + 1)
    for i in range(1, len(st) + 1):
        for j in range(1, len(ht) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (st[i - 1] != ht[j - 1]))
    out, i, j = {}, len(st), len(ht)
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (st[i - 1] != ht[j - 1]):
            if st[i - 1] == ht[j - 1]:
                a, b = hm[j - 1]
                k = meta[i - 1]
                s0, e0 = out.get(k, (a, b))
                out[k] = (min(s0, a), max(e0, b))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


class Shaper:
    def __init__(self):
        import pyworld  # noqa: F401
        from faster_whisper import WhisperModel
        self.pw = pyworld
        self.wm = WhisperModel("base.en", device="cpu", compute_type="int8")
        self.log = []

    def _words(self, y, sr):
        import librosa
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR_WORK)
        segs, _ = self.wm.transcribe(y16, word_timestamps=True, language="en", beam_size=5)
        return [(w.word, w.start, w.end) for s in segs for w in s.words]

    def _world_patch(self, y, sr, a, b, cents_fn, gain_fn, target_fn=None):
        """Resynthesise y[a-pad : b+pad] with f0 scaled by cents_fn(t) (t in s, absolute) and mix back.
        target_fn(t, f0_orig_array_times) -> desired f0 in Hz (or None to keep) replaces the scaling."""
        pad = 0.12
        i0, i1 = max(0, int((a - pad) * sr)), min(len(y), int((b + pad) * sr))
        seg = y[i0:i1].astype(np.float64)
        if len(seg) < int(0.08 * sr):
            return y
        f0, tt = self.pw.harvest(seg, sr, f0_floor=70, f0_ceil=600, frame_period=5.0)
        sp = self.pw.cheaptrick(seg, f0, tt, sr)
        ap = self.pw.d4c(seg, f0, tt, sr)
        abs_t = tt + i0 / sr
        if target_fn is not None:
            tgt = target_fn(abs_t, f0)
            f0n = np.where((f0 > 0) & np.isfinite(tgt), tgt, f0)
        else:
            f0n = f0 * 2 ** (np.array([cents_fn(x) for x in abs_t]) / 1200.0)
        out = self.pw.synthesize(f0n, sp, ap, sr, frame_period=5.0)[: len(seg)]
        if len(out) < len(seg):
            out = np.pad(out, (0, len(seg) - len(out)))
        # level-match the vocoded patch to the original, then apply the requested gain curve
        rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9
        out *= rms(seg) / rms(out)
        ts = (np.arange(len(seg)) + i0) / sr
        out *= 10 ** (np.array([gain_fn(x) for x in ts]) / 20.0) if gain_fn else 1.0
        # cross-fade: 0 -> 1 over the first pad, 1 -> 0 over the last pad (target word fully vocoded)
        n = len(seg)
        w = np.ones(n)
        r = min(int(pad * sr), n // 2)
        w[:r] = np.linspace(0, 1, r) ** 0.5
        w[n - r:] = np.linspace(1, 0, r) ** 0.5
        y = y.copy()
        y[i0:i1] = seg * (1 - w) + out * w
        return y

    def shape(self, y, sr, plans, keep_rise=False):
        """y: voice take (float, sr). plans: list of dicts {"words": [...], "emph": [bool], "yn_last": [idx...]}
        covering the take's words in order. Returns the shaped audio."""
        import librosa
        words, emph, yn_last, yn_start = [], [], [], {}
        for p in plans:
            base = len(words)
            words += p["words"]; emph += p["emph"]
            for q in p["yn_last"]:                       # int (last word) or (first, last)
                a_, b_ = q if isinstance(q, (tuple, list)) else (0, q)
                yn_last.append(base + b_)
                yn_start[base + b_] = base + a_
        if not any(emph) and not yn_last:
            return y
        heard = self._words(y, sr)
        span = _align(words, heard)
        f0, vo, _ = librosa.pyin(librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR_WORK),
                                 fmin=70, fmax=500, sr=SR_WORK, frame_length=1024, hop_length=160)
        tf = np.arange(len(f0)) * 160 / SR_WORK
        med = np.nanmedian(f0[vo]) if vo.any() else None
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR_WORK)
        rdb = 20 * np.log10(librosa.feature.rms(y=y16, frame_length=1024, hop_length=160)[0] + 1e-6)
        quiet = rdb < rdb.max() - 30

        def true_end(a, b):
            """Whisper stretches a word's end into the following pause: cut at the first >=60 ms silence."""
            i0, i1 = int((a + 0.08) * SR_WORK / 160), min(len(quiet), int((b + 0.3) * SR_WORK / 160))
            run = 0
            for k in range(i0, i1):
                run = run + 1 if quiet[k] else 0
                if run >= 6:
                    return min(b, (k - 5) * 160 / SR_WORK)
            return b
        for i, w in enumerate(words):
            if i not in span:
                continue
            a, b = span[i]
            b = true_end(a, b)
            if b - a < 0.08:
                continue
            if i in yn_last and med:
                # the end of the question (last 70% of its last word) must sit ~3 st above the body of the
                # same sentence (first word .. start of last word): measure both, glide up, then hold
                s0 = next((span[j][0] for j in range(yn_start.get(i, i), i) if j in span), None)
                mb = ((tf >= s0) & (tf <= a) & vo) if s0 is not None else np.zeros_like(vo)
                body = np.nanmedian(f0[mb]) if mb.sum() >= 5 else med
                m = (tf >= a + (b - a) * 0.3) & (tf <= b) & vo
                end = np.nanmedian(f0[m]) if m.sum() >= 3 else body
                # keep a natural rise only if it also rises the way QA hears it: the end of the last word
                # versus the low point of the last two words (otherwise a falling "...phone?" was kept)
                pa = span.get(i - 1, (a, b))[0]
                ml = (tf >= pa) & (tf <= b) & vo
                low = np.nanpercentile(f0[ml], 10) if ml.sum() >= 4 else None
                if (keep_rise and end and body and low and 12 * np.log2(end / body) >= 2.5
                        and 12 * np.log2(end / low) >= 2.5):
                    self.log.append({"word": w, "kind": "question_rise", "cents": 0, "natural_rise_st": round(float(12 * np.log2(end / body)), 2)})
                    continue
                # target contour: from the pitch where the glide starts, rise steadily (ease-in) to
                # +3.5 st above the sentence body at the end of the word (and at least +2 st above the start)
                g0 = a + (b - a) * 0.15
                ms = (tf >= g0 - 0.03) & (tf <= g0 + 0.04) & vo
                start_hz = float(np.nanmedian(f0[ms])) if ms.sum() >= 2 else float(body)
                end_hz = max(float(body) * 2 ** (3.5 / 12), start_hz * 2 ** (2.0 / 12))
                end_hz = min(end_hz, start_hz * 2 ** (9.0 / 12))

                def target(ts, f0o, g0=g0, b=b, s_=start_hz, e_=end_hz):
                    u = np.clip((ts - g0) / max(0.05, b - g0), 0, 1)
                    out = s_ * (e_ / s_) ** (u ** 1.4)
                    return np.where(ts < g0, np.nan, out)
                y = self._world_patch(y, sr, a, b, None, None, target_fn=target)
                need = 1200 * np.log2(end_hz / end) if end else 0
                ee_ = None
                yy16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR_WORK)
                ff, vv, _ = librosa.pyin(yy16, fmin=70, fmax=600, sr=SR_WORK, frame_length=1024, hop_length=160)
                me_ = (tf[: len(ff)] >= a) & (tf[: len(ff)] <= b) & vv
                fv_ = ff[me_]
                ee_ = np.nanmedian(fv_[int(len(fv_) * 0.7):]) if len(fv_) >= 4 else None
                ee, bb, extra = ee_, body, 0.0
                self.log.append({"word": w, "kind": "question_rise", "cents": round(need + extra),
                                 "before_st": round(float(12 * np.log2(end / body)), 2),
                                 "after_st": round(float(12 * np.log2(ee / bb)), 2) if ee else None})
            elif emph[i]:
                peak = 250.0
                cents = lambda t, a=a, b=b: peak * np.sin(np.pi * np.clip((t - a) / (b - a), 0, 1)) ** 2
                gain = lambda t, a=a, b=b: 2.0 * np.sin(np.pi * np.clip((t - a) / (b - a), 0, 1)) ** 2
                y = self._world_patch(y, sr, a, b, cents, gain)
                self.log.append({"word": w, "kind": "emphasis", "cents": peak, "db": 2.0})
        return y


_shared = None


def get():
    global _shared
    if _shared is None:
        try:
            _shared = Shaper()
        except Exception as e:  # noqa: BLE001
            print("intonation shaping unavailable:", repr(e))
            _shared = False
    return _shared or None
