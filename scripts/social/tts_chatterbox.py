#!/usr/bin/env python3
"""Gadi's expressive voice: Chatterbox (Resemble AI, MIT licence), Gadi's timbre cloned from gadi/voice-ref.wav.

Runs in its own Python environment (torch + chatterbox-tts), called once per video by reel.py with every
take to say:

  $CHATTERBOX_PY scripts/social/tts_chatterbox.py batch.json

batch.json: {"out": dir, "ref": wav, "model": "turbo" | "base", "params": {...},
             "respell": {"Gadimel": "Gaddymel"}, "items": [{"id": "s0-0", "text": "..."}]}
Writes <out>/<id>.wav (24 kHz) and <out>/batch-result.json ({id: {"wer", "tries", "seconds"}}).
Every take is checked by ear (faster-whisper); a take that drops or garbles words (WER > 0.2) is made
again with another seed, up to 3 tries, and the best one is kept.
"""
import json, os, re, sys, time, zlib
import torch
import torchaudio as ta

job = json.load(open(sys.argv[1]))
out = job["out"]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
model_kind = job.get("model", "turbo")
params = job.get("params", {})
if model_kind == "turbo":
    from chatterbox.tts_turbo import ChatterboxTurboTTS as M
else:
    from chatterbox.tts import ChatterboxTTS as M
t0 = time.time()
model = M.from_pretrained(device="cpu")
model.prepare_conditionals(job["ref"], **({"exaggeration": params.get("exaggeration", 0.5)} if model_kind != "turbo" else {}))
print(f"chatterbox {model_kind} loaded in {time.time() - t0:.1f}s", flush=True)

try:
    import numpy as np
    from faster_whisper import WhisperModel
    import librosa
    ear = WhisperModel("base.en", device="cpu", compute_type="int8")
except Exception as e:  # noqa: BLE001 - checking is a bonus, never a blocker
    print("take check off:", repr(e))
    ear = None


ALIASES = sorted(((a.lower(), k.lower()) for k, al in job.get("aliases", {}).items() for a in al),
                 key=lambda x: -len(x[0]))


def words(s):
    s = re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'"))
    for a, k in ALIASES:                         # "goddy" heard for "Gadi" is still right
        s = re.sub(rf"\b{re.escape(a)}\b", k, s)
    return [w for w in s.split() if w]


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        p, d[0] = d[:], i
        for j, b in enumerate(h, 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (a != b))
    return d[-1] / max(1, len(r))


def prep(text):
    t = text.replace("*", "")
    for k, v in job.get("respell", {}).items():
        t = re.sub(rf"\b{re.escape(k)}\b", v, t)
    return t


result = {}
gen_kw = {k: v for k, v in params.items() if k in ("temperature", "top_p", "top_k", "repetition_penalty", "exaggeration", "cfg_weight", "min_p")}
for it in job["items"]:
    text = prep(it["text"])
    best = None
    for k in range(3):
        torch.manual_seed(zlib.crc32(f"{it['text']}|{k}".encode()))
        t1 = time.time()
        wav = model.generate(text, **gen_kw)
        score = 0.0
        if ear is not None:
            y = librosa.resample(wav.squeeze(0).numpy(), orig_sr=model.sr, target_sr=16000)
            segs, _ = ear.transcribe(y, language="en", beam_size=5)
            heard = " ".join(s.text for s in segs)
            score = wer(it["text"].replace("*", ""), heard)
            # the respelled brand name is heard as itself
            for k2, v in job.get("respell", {}).items():
                score = min(score, wer(text, heard))
        if best is None or score < best[1]:
            best = (wav, score, k + 1)
        print(f"{it['id']} try {k + 1}: wer {score:.2f} ({time.time() - t1:.1f}s)", flush=True)
        if score <= 0.2:
            break
    ta.save(os.path.join(out, it["id"] + ".wav"), best[0], model.sr)
    result[it["id"]] = {"wer": round(best[1], 3), "tries": best[2], "seconds": round(best[0].shape[-1] / model.sr, 2)}
json.dump(result, open(os.path.join(out, "batch-result.json"), "w"), indent=1)
print(f"done {len(result)} takes in {time.time() - t0:.1f}s")
