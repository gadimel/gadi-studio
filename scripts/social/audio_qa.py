#!/usr/bin/env python3
"""Listen to a rendered reel for Claude: transcript check, per-segment voice metrics, jump flags.

  python3 scripts/social/audio_qa.py QA_DIR SLUG VIDEO.mp4 OUT_DIR

Writes OUT_DIR/SLUG-qa.json (numbers + flags) and OUT_DIR/SLUG-qa.png (spectrogram, pitch, loudness).
"""
import json, os, re, subprocess, sys
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

qa_dir, slug, video, out_dir = sys.argv[1:5]
tl = json.load(open(os.path.join(qa_dir, slug + "-timeline.json")))["segments"]
voice, sr = librosa.load(os.path.join(qa_dir, slug + "-voice.wav"), sr=16000)
mix_wav = os.path.join(qa_dir, slug + "-mix.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-ac", "1", "-ar", "16000", mix_wav], check=True)
mix, _ = librosa.load(mix_wav, sr=16000)

# --- pitch & loudness of the voice stem
f0, voiced, _ = librosa.pyin(voice, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=160)
times = librosa.times_like(f0, sr=sr, hop_length=160)
rms = librosa.feature.rms(y=voice, frame_length=1024, hop_length=160)[0]
rms_db = 20 * np.log10(rms + 1e-6)


try:
    _ALIASES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gadi", "character.json")))["voice"].get("asr_aliases", {})
except Exception:
    _ALIASES = {}
# how the speech recogniser may write Gadi's names; longest first so "gadi mel" wins over "gadi"
_ALIAS_RE = [(re.compile(rf"\b{re.escape(a.lower())}\b"), k.lower())
             for k, al in _ALIASES.items() for a in sorted(al, key=len, reverse=True)]
_ALIAS_RE.sort(key=lambda x: -len(x[0].pattern))


def norm_words(s):
    s = re.sub(r"[^a-z0-9' ]", " ", s.lower())
    for rx, k in _ALIAS_RE:
        s = rx.sub(k, s)
    s = re.sub(r" +", " ", s)
    s = re.sub(r"\b(gah ?-? ?dee ?-? ?mel|gaa?di ?mel|gaa?dimel|gadi mal|gadimal|gotham el|gaddy ?mel|gottie ?mel|gotti ?mel|gaddi ?mel|godi ?mel|god ?e ?-?mail|god ?ee ?mel|gotta ?mel|guddy ?mel|gaudy ?mel|goody ?mel)\b", "gadimel", s.lower())
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


mfcc = librosa.feature.mfcc(y=voice, sr=sr, n_mfcc=20, hop_length=160)[1:]
flat = librosa.feature.spectral_flatness(y=voice, hop_length=160)[0]
spk = rms_db > rms_db.max() - 25
g_mfcc = mfcc[:, spk[: mfcc.shape[1]]].mean(1)
segs = []
for sg in tl:
    m = (times >= sg["start"]) & (times <= sg["end"])
    f = f0[m & voiced] if (m & voiced).any() else np.array([np.nan])
    loud = rms_db[m][rms_db[m] > rms_db[m].max() - 25] if m.any() else np.array([np.nan])
    dur = sg["end"] - sg["start"]
    mm = m[: mfcc.shape[1]] & spk[: mfcc.shape[1]]
    timbre = float(np.linalg.norm(mfcc[:, mm].mean(1) - g_mfcc) / (np.linalg.norm(g_mfcc) + 1e-9)) if mm.any() else None
    segs.append(dict(sg, timbre_shift=round(timbre, 3) if timbre is not None else None,
                     flatness=round(float(np.median(flat[mm])), 4) if mm.any() else None, f0_median_hz=round(float(np.nanmedian(f)), 1),
                     f0_range_st=round(float(12 * np.log2(np.nanpercentile(f, 90) / np.nanpercentile(f, 10))), 2) if np.isfinite(f).sum() > 5 else None,
                     loud_db=round(float(np.nanmedian(loud)), 1), words_per_sec=round(len(norm_words(sg["text"])) / max(dur, 0.1), 2)))

flags = []
tv = [x["timbre_shift"] for x in segs if x["timbre_shift"] is not None]
t_med = float(np.median(tv)) if tv else 0
for x in segs:
    if x["timbre_shift"] is not None and x["timbre_shift"] > max(0.12, 2.0 * t_med):
        flags.append({"at": x["start"], "text": x["text"][:50], "timbre_shift": x["timbre_shift"]})
for a, b in zip(segs, segs[1:]):
    dst = 12 * np.log2(b["f0_median_hz"] / a["f0_median_hz"]) if a["f0_median_hz"] and b["f0_median_hz"] else 0
    ddb = b["loud_db"] - a["loud_db"]
    dws = b["words_per_sec"] - a["words_per_sec"]
    b["jump_from_prev"] = {"pitch_st": round(float(dst), 2), "loud_db": round(float(ddb), 1), "rate_wps": round(float(dws), 2)}
    if abs(dst) > 2.0 or abs(ddb) > 3.0 or abs(dws) > 1.0:
        flags.append({"at": b["start"], "text": b["text"][:50], "pitch_st": round(float(dst), 2), "loud_db": round(float(ddb), 1), "rate_wps": round(float(dws), 2)})

# --- intelligibility: transcribe the FINAL mix (voice + music + sfx) and compare to the script
from faster_whisper import WhisperModel
model = WhisperModel("base.en", device="cpu", compute_type="int8")
res, _ = model.transcribe(mix.astype(np.float32), word_timestamps=True, beam_size=5, language="en")
words = [w for s in res for w in s.words]
heard = norm_words(" ".join(w.word for w in words))
report_pron = {w: (w in heard) for w in ("gadimel",)}
script = norm_words(" ".join(s["text"] for s in tl))
# word error rate
d = np.zeros((len(script) + 1, len(heard) + 1), int)
d[:, 0] = range(len(script) + 1); d[0, :] = range(len(heard) + 1)
for i in range(1, len(script) + 1):
    for j in range(1, len(heard) + 1):
        d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (script[i - 1] != heard[j - 1]))
wer = d[-1, -1] / max(1, len(script))

# speech vs music balance: voice-stem energy vs (mix - voice) during speech
voiced_frames = rms_db > rms_db.max() - 30
mix_rms = librosa.feature.rms(y=mix[: len(voice)], frame_length=1024, hop_length=160)[0]
n_ = min(len(mix_rms), len(rms))
mix_rms, rms_c, voiced_frames = mix_rms[:n_], rms[:n_], voiced_frames[:n_]
vr, _ = librosa.load(os.path.join(qa_dir, slug + "-voice-rel.wav"), sr=16000)
br, _ = librosa.load(os.path.join(qa_dir, slug + "-bed-rel.wav"), sr=16000)
v_r = librosa.feature.rms(y=vr, frame_length=1024, hop_length=160)[0]
b_r = librosa.feature.rms(y=br, frame_length=1024, hop_length=160)[0]
k_ = min(len(v_r), len(b_r))
sp = 20 * np.log10(v_r[:k_] + 1e-6)
sel = sp > sp.max() - 30
voice_over_bed = float(np.median(20 * np.log10((v_r[:k_][sel] + 1e-6) / (b_r[:k_][sel] + 1e-6))))
# --- speaking rules: are the planned pauses, emphasis and question intonation actually heard?
prosody_report = None
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import prosody as PR
    lex = {}
    try:
        lex = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gadi", "character.json")))["voice"].get("lexicon_ipa", {})
    except Exception:
        pass
    pro = PR.get(lex)
    # script tokens with (segment, whitespace-word) metadata, aligned to whisper words
    meta, stoks = [], []
    for si, sg in enumerate(tl):
        ws, _ = PR.split_words(sg["text"])
        for wi, w in enumerate(ws):
            for t_ in norm_words(w):
                stoks.append(t_); meta.append((si, wi))
    htoks, htimes = [], []
    for w in words:
        for t_ in norm_words(w.word):
            htoks.append(t_); htimes.append((w.start, w.end))
    D = np.zeros((len(stoks) + 1, len(htoks) + 1), int)
    D[:, 0] = range(len(stoks) + 1); D[0, :] = range(len(htoks) + 1)
    for i in range(1, len(stoks) + 1):
        for j in range(1, len(htoks) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (stoks[i - 1] != htoks[j - 1]))
    span = {}                                   # (seg, word) -> [start, end] in seconds
    i, j = len(stoks), len(htoks)
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (stoks[i - 1] != htoks[j - 1]):
            if stoks[i - 1] == htoks[j - 1]:
                a, b = htimes[j - 1]
                k = meta[i - 1]
                s0, e0 = span.get(k, (a, b))
                span[k] = (min(s0, a), max(e0, b))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    quiet = rms_db < rms_db.max() - 32

    def silence_between(t0, t1):
        """Longest run of near-silence (s) in the voice stem around the boundary t0..t1."""
        lo, hi = min(t0, t1) - 0.12, max(t0, t1) + 0.12
        m = quiet[(times >= lo) & (times <= hi)]
        best = cur = 0
        for q in m:
            cur = cur + 1 if q else 0
            best = max(best, cur)
        return best * 160 / sr

    def f0_st(t0, t1):
        m = (times >= t0) & (times <= t1) & voiced
        return float(12 * np.log2(np.nanmedian(f0[m]) / 100.0)) if m.sum() >= 3 else None

    def loud(t0, t1):
        m = (times >= t0) & (times <= t1)
        return float(np.median(rms_db[m])) if m.any() else None

    pz = {"planned": 0, "heard": 0, "missed": []}
    unexpected, emph_rows, q_rows = [], [], []
    for si, sg in enumerate(tl):
        ws, em = PR.split_words(sg["text"])
        plan = pro.pauses(ws) if pro else []
        for wi in range(len(ws) - 1):
            a, b = span.get((si, wi)), span.get((si, wi + 1))
            if not a or not b:
                continue
            gap = silence_between(a[1], b[0])
            if wi in plan:
                pz["planned"] += 1
                if gap >= 0.07:
                    pz["heard"] += 1
                else:
                    pz["missed"].append({"after": ws[wi], "text": sg["text"][:60], "silence_s": round(gap, 2)})
            elif ws[wi][-1:] not in ".,!?;:" and gap > 0.35:
                unexpected.append({"after": ws[wi], "text": sg["text"][:60], "silence_s": round(gap, 2)})
        # emphasis: a marked word should stand out from its neighbours (±2 words): pitch peak + loudness
        def pk(t0, t1):
            m = (times >= t0) & (times <= t1) & voiced
            return float(12 * np.log2(np.nanmax(f0[m]) / 100.0)) if m.sum() >= 3 else None

        def lp(t0, t1):
            m = (times >= t0) & (times <= t1)
            return float(np.percentile(rms_db[m], 90)) if m.any() else None
        for wi in range(len(ws)):
            if not em[wi] or (si, wi) not in span:
                continue
            a_, b_ = span[(si, wi)]
            sa, sb = next((x for x in PR.sentences(ws) if x[0] <= wi <= x[1]), (0, len(ws) - 1))
            nb = [span[(si, j)] for j in (wi - 2, wi - 1, wi + 1, wi + 2)
                  if sa <= j <= sb and (si, j) in span and not em[j]]   # neighbours in the same sentence
            p0, l0 = pk(a_, b_), lp(a_, b_)
            pn = [x for x in (pk(*q) for q in nb) if x is not None]
            ln = [x for x in (lp(*q) for q in nb) if x is not None]
            if p0 is None or l0 is None or not pn or not ln:
                continue
            prom = (p0 - float(np.mean(pn))) + (l0 - float(np.mean(ln))) / 2
            emph_rows.append({"word": ws[wi], "prominence": round(prom, 2), "ok": bool(prom > 0)})
        for a0, b0 in PR.sentences(ws):
            sent = " ".join(ws[a0:b0 + 1])
            got = [j for j in range(a0, b0 + 1) if (si, j) in span]
            if PR.question_kind(sent) != "yn" or (si, b0) not in span or len(got) < 2:
                continue
            first, last = span[(si, got[0])], span[(si, b0)]
            # whisper stretches the last word into the pause: cut it at the first >=60 ms silence
            k0, k1 = int((last[0] + 0.08) * sr / 160), min(len(quiet), int((last[1] + 0.3) * sr / 160))
            run = 0
            for kk in range(k0, k1):
                run = run + 1 if quiet[kk] else 0
                if run >= 6:
                    last = (last[0], min(last[1], (kk - 5) * 160 / sr))
                    break
            # terminal rise (what the ear hears as a question): the END of the last word (last 30% of its
            # voiced frames) versus the LOW point of the last two words (10th percentile)
            prev = span.get((si, b0 - 1), last)
            mv = (times >= last[0]) & (times <= last[1]) & voiced
            fv = f0[mv]
            ml = (times >= prev[0]) & (times <= last[1]) & voiced
            end = float(12 * np.log2(np.nanmedian(fv[int(len(fv) * 0.7):]) / 100.0)) if len(fv) >= 4 else None
            low = float(12 * np.log2(np.nanpercentile(f0[ml], 10) / 100.0)) if ml.sum() >= 4 else None
            if low is not None and end is not None:
                q_rows.append({"text": sent[:60], "rise_st": round(end - low, 2), "ok": bool(end - low >= 2.0)})
    prosody_report = {
        "pauses_planned": pz["planned"], "pauses_heard": pz["heard"], "pauses_missed": pz["missed"],
        "unexpected_pauses": unexpected,
        "emphasis_checked": len(emph_rows), "emphasis_ok": sum(r["ok"] for r in emph_rows), "emphasis": emph_rows,
        "yn_questions": len(q_rows), "yn_rising": sum(r["ok"] for r in q_rows), "questions": q_rows,
        "words_aligned": len(span),
    }
except Exception as e:  # noqa: BLE001 - QA must never crash the render
    prosody_report = {"error": repr(e)}

report = {
    "prosody": prosody_report,
    "voice_over_music_db": round(voice_over_bed, 1),
    "slug": slug,
    "transcript_heard": " ".join(heard),
    "word_error_rate": round(float(wer), 3),
    "brand_heard_correctly": report_pron,
    "clipping_samples": int((np.abs(mix) > 0.99).sum()),
    "segments": segs,
    "noticeable_jumps": flags,
}
json.dump(report, open(os.path.join(out_dir, slug + "-qa.json"), "w"), indent=1)

fig, ax = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
S = librosa.amplitude_to_db(np.abs(librosa.stft(mix, n_fft=1024, hop_length=256)), ref=np.max)
librosa.display.specshow(S, sr=sr, hop_length=256, x_axis="time", y_axis="log", ax=ax[0]) if hasattr(librosa, "display") else ax[0].imshow(S, aspect="auto", origin="lower")
ax[0].set_title(f"{slug} | WER {wer:.2f} | flags {len(flags)}")
ax[1].plot(times, f0, lw=1.2); ax[1].set_ylabel("pitch Hz")
ax[2].plot(times, rms_db, lw=0.8); ax[2].set_ylabel("voice dB")
for sg in segs:
    for a_ in ax:
        a_.axvline(sg["start"], color="r", lw=0.6, alpha=0.5)
    ax[1].text(sg["start"], np.nanmax(f0) if np.isfinite(f0).any() else 300, sg["emo"], fontsize=8, color="r")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, slug + "-qa.png"), dpi=80)
print(json.dumps({k: report[k] for k in ("word_error_rate", "voice_over_music_db", "clipping_samples", "noticeable_jumps")}, indent=1))
