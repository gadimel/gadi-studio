"""Adds sound to the silent AI clips and writes the finished files.

usage: python add_sound.py KAGGLE_OUTPUT_DIR DEST_DIR

Finds manifest.json from the Kaggle run, and for each clip mixes Gadi Studio's own audio (the
synthesised music bed and the Kenney CC0 effects from scripts/social/audio.py, so nothing can be
claimed), then muxes it with ffmpeg into DEST_DIR/<name>.mp4 and writes DEST_DIR/manifest.json.

A clip's "sound" in the prompts file, all optional:
  {"music": {"bpm": 112, "gain": 0.6, "progression": 1, "semitones": 0} | false,
   "sfx": [{"type": "whoosh"|"riser"|"impact"|"shimmer"|"pop"|"ding"|"click"|<bank role>, "at": 0.5,
            "gain": 1.0}]}
Without "sound", a clip gets a soft music bed and a whoosh at the start.
"""
import json
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "social"))
import audio as A  # noqa: E402

DEFAULT = {"music": {"bpm": 104, "gain": 0.55}, "sfx": [{"type": "whoosh", "at": 0.0, "gain": 0.8}]}
SYNTH = {"whoosh": A.whoosh, "riser": A.riser, "impact": A.impact, "shimmer": A.shimmer, "pop": A.pop,
         "ding": A.ding, "click": A.click, "buzz": A.buzz}


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


def mix(spec, total, key):
    A.seed_sfx(key)
    buf = np.zeros(int(total * A.SR) + A.SR)
    m = spec.get("music", DEFAULT["music"])
    if m:
        bed = A.music(total, bpm=int(m.get("bpm", 104)), progression=int(m.get("progression", 0)),
                      semitones=int(m.get("semitones", 0)))
        n = len(bed)
        fade = np.minimum(1, np.minimum(np.arange(n) / (0.25 * A.SR), (n - np.arange(n)) / (0.6 * A.SR)))
        A.add(buf, bed * fade, 0.0, float(m.get("gain", 0.55)))
    for ev in spec.get("sfx", []):
        kind, at, gain = ev.get("type", ""), float(ev.get("at", 0)), float(ev.get("gain", 1.0))
        if kind in SYNTH:
            sig = SYNTH[kind]()
        elif A.has_sfx(kind):
            sig = A.sfx(kind)
        else:
            print(f"  unknown sound {kind!r}, skipped")
            continue
        A.add(buf, sig, max(0.0, min(at, total - 0.05)), gain)
    return A.master(buf[: int(total * A.SR)], target_db=-16.0)


def write_wav(path, x):
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(A.SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def find_manifest(root):
    for d, _, files in os.walk(root):
        if "manifest.json" in files:
            return os.path.join(d, "manifest.json")
    raise SystemExit(f"no manifest.json under {root}")


def main(src, dest):
    mpath = find_manifest(src)
    with open(mpath) as f:
        manifest = json.load(f)
    os.makedirs(dest, exist_ok=True)
    tmp = os.path.join(dest, ".tmp.wav")
    for clip in manifest["clips"]:
        if clip.get("error") or not clip.get("file"):
            print(f"{clip['name']}: no video ({clip.get('error')})")
            continue
        video = os.path.join(os.path.dirname(mpath), clip["file"])
        total = duration(video)
        spec = clip.get("sound") or DEFAULT
        write_wav(tmp, mix(spec, total, clip["name"]))
        out = os.path.join(dest, clip["file"])
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", tmp, "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out], check=True)
        clip["seconds"] = round(duration(out), 2)
        print(f"{clip['name']}: {clip['seconds']} s with sound")
    if os.path.exists(tmp):
        os.remove(tmp)
    log = os.path.join(src, "kaggle-log.txt")
    if os.path.exists(log):
        shutil.copy(log, os.path.join(dest, "kaggle-log.txt"))
    with open(os.path.join(dest, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
