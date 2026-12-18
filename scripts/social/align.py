"""Word timings from the real audio (faster-whisper), mapped onto the script's own words.

Captions used to guess each word's time from its length, so the highlighted word drifted away from what
Gadi was saying. align() listens to the take and returns one (word, start, end) per script word, plus the
word error rate of the take (used to catch a bad take and synthesise it again).
"""
import re
import numpy as np

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _MODEL


def norm(w):
    w = w.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9']", "", w)


NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
       "8": "eight", "9": "nine", "10": "ten", "30": "thirty", "20": "twenty", "100": "hundred"}


def _eq(a, b):
    return a == b or NUM.get(a) == b or NUM.get(b) == a or (len(a) > 3 and len(b) > 3 and (a.startswith(b[:4]) or b.startswith(a[:4])))


def resample16(x, sr):
    if sr == 16000:
        return np.asarray(x, np.float32)
    import librosa
    return librosa.resample(np.asarray(x, np.float32), orig_sr=sr, target_sr=16000)


def align(audio, sr, text, aliases=None):
    """audio: mono float array; text: the script line (may contain *emphasis*).
    Returns (words, wer): words = [(script_word, start_s, end_s)], wer = word error rate of the take."""
    y = resample16(audio, sr)
    segs, _ = _model().transcribe(y, language="en", beam_size=5, word_timestamps=True,
                                  initial_prompt=" ".join((aliases or {}).keys()) or None)
    heard = [(norm(w.word), float(w.start), float(w.end)) for s in segs for w in (s.words or [])]
    heard = [h for h in heard if h[0]]
    for k, v in (aliases or {}).items():           # e.g. "gaddy mel" -> gadimel
        heard = [(k.lower() if h[0] in v else h[0], h[1], h[2]) for h in heard]
    script = text.split()
    sn = [norm(w.replace("*", "")) for w in script]
    n, m = len(sn), len(heard)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = range(n + 1)
    D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (not _eq(sn[i - 1], heard[j - 1][0])))
    wer = D[n, m] / max(1, n)
    times = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (not _eq(sn[i - 1], heard[j - 1][0])):
            times[i - 1] = heard[j - 1][1:]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    dur = len(y) / 16000
    known = [k for k, t in enumerate(times) if t]
    if not known:
        return None, wer
    for k in range(n):                              # words whisper missed: share the gap between neighbours
        if times[k]:
            continue
        a = max([q for q in known if q < k], default=None)
        b = min([q for q in known if q > k], default=None)
        lo = times[a][1] if a is not None else 0.0
        hi = times[b][0] if b is not None else dur
        cnt = (b if b is not None else n) - (a if a is not None else -1) - 1
        pos = k - (a if a is not None else -1)
        step = (hi - lo) / max(1, cnt)
        times[k] = (lo + step * (pos - 1), lo + step * pos)
    out = []
    for k, w in enumerate(script):                  # keep words in order, never overlapping
        s, e = times[k]
        if out and s < out[-1][2]:
            s = out[-1][2]
        out.append((w, s, max(e, s + 0.06)))
    return out, wer
