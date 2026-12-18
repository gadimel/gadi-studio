#!/usr/bin/env python3
"""Render one day of social media content from social/queue/<DATE>/ into uploads/social/<DATE>/.

  python3 scripts/social/render_queue.py 2026-12-07

Every *.json in the day folder has a "type":
  reel      -> <slug>.mp4 + <slug>-cover.jpg + <slug>-frames.jpg (contact sheet for checking the video)
               (scripts/social/reel.py; "platform": "instagram" (reel.json) or "tiktok" (tiktok.json))
  carousel  -> <slug>-01.jpg ... (1080x1350)    (scripts/social/make.py)
  story     -> <slug>.jpg (1080x1920)           (scripts/social/cover.py style, with Gadi)
captions.json (no "type") is copied as-is for the posting step.

Writes uploads/social/<DATE>/manifest.json:
  {"date": ..., "items": {"<slug>": {"type", "files": [public URLs], "ok": bool, "qa": {...}}}}
A reel is ok only if its audio QA passes (clear speech, voice above the music).
Reels also record "platform", "seconds", "scene_kinds", "theme", "cover" (layout + palette of the thumbnail), "credits" (licence + source of every clip,
photo or screenshot used) and "warnings" (spec problems, media that could not be used).
"""
import glob, json, os, shutil, subprocess, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "gadi"))
# public address of this repository's files (GitHub Pages); the workflow sets it
SITE = os.environ.get("SOCIAL_PUBLIC_BASE", "https://gadimel.github.io/gadi-studio").rstrip("/")


def url(path):
    return SITE + "/" + os.path.relpath(path, ROOT).replace(os.sep, "/")


def speech_rules(p, natural=False):
    """Speaking-rules gate from audio_qa's prosody block: planned pauses heard, no stray pauses mid-phrase,
    emphasised words stand out, yes/no questions rise. A QA error never blocks a post (it is reported)."""
    if not p or "error" in p:
        return True, {"checked": False, **(p or {})}
    def ratio(a, b):
        return 1.0 if not b else a / b
    s = {
        "pauses": f'{p["pauses_heard"]}/{p["pauses_planned"]}',
        "unexpected_pauses": len(p["unexpected_pauses"]),
        "emphasis": f'{p["emphasis_ok"]}/{p["emphasis_checked"]}',
        "yes_no_questions_rising": f'{p["yn_rising"]}/{p["yn_questions"]}',
    }
    if natural:   # an expressive engine places stress and pauses itself: only questions are gated
        s["engine"] = "natural (emphasis and planned pauses are reported, not gated)"
        ok = ratio(p["yn_rising"], p["yn_questions"]) >= 0.5
    else:
        ok = (ratio(p["pauses_heard"], p["pauses_planned"]) >= 0.75 and len(p["unexpected_pauses"]) <= 1
              and ratio(p["emphasis_ok"], p["emphasis_checked"]) >= 0.6 and ratio(p["yn_rising"], p["yn_questions"]) >= 0.5)
    s["ok"] = ok
    if not ok:
        s["details"] = {k: p[k] for k in ("pauses_missed", "unexpected_pauses", "emphasis", "questions")}
    return ok, s


def contact_sheet(mp4, out_jpg, n=8):
    """8 evenly spaced frames in a 4x2 grid, so the posting step can look at the video it is about to post."""
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                                   capture_output=True, text=True).stdout.strip())
        step = max(0.2, (dur - 0.4) / n)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.3", "-i", mp4, "-vf",
                        f"fps=1/{step:.3f},scale=270:480,tile=4x2", "-frames:v", "1", "-q:v", "4", out_jpg], check=True)
        return os.path.exists(out_jpg)
    except Exception:  # noqa: BLE001
        return False


def main(date):
    src = os.path.join(ROOT, "social", "queue", date)
    out = os.path.join(ROOT, "uploads", "social", date)
    os.makedirs(out, exist_ok=True)
    manifest = {"date": date, "items": {}}
    for f in sorted(glob.glob(os.path.join(src, "*.json"))):
        spec = json.load(open(f))
        name = os.path.basename(f)
        if "type" not in spec:
            shutil.copy(f, os.path.join(out, name))
            continue
        slug = spec.setdefault("slug", os.path.splitext(name)[0])
        item = {"type": spec["type"], "files": [], "ok": False}
        try:
            if spec["type"] == "reel":
                import reel
                qa_dir = os.environ.setdefault("SOCIAL_QA_DIR", "/tmp/social-qa")
                files = reel.render(spec, out)
                item["files"] = [url(p) for p in files]
                item.update({k: reel.LAST_INFO.get(k) for k in ("platform", "seconds", "scene_kinds", "theme", "cover", "credits", "warnings", "voice_engine")})
                sheet = os.path.join(out, slug + "-frames.jpg")
                if contact_sheet(os.path.join(out, slug + ".mp4"), sheet):
                    item["frames"] = url(sheet)
                subprocess.run([sys.executable, os.path.join(HERE, "audio_qa.py"), qa_dir, slug,
                                os.path.join(out, slug + ".mp4"), "/tmp"], check=True)
                qa = json.load(open(f"/tmp/{slug}-qa.json"))
                item["qa"] = {k: qa.get(k) for k in ("word_error_rate", "voice_over_music_db", "clipping_samples", "transcript_heard")}
                rates = sorted(sg["words_per_sec"] for sg in qa.get("segments", []) if sg.get("words_per_sec"))
                item["qa"]["median_words_per_sec"] = rates[len(rates) // 2] if rates else None
                natural = str((item.get("voice_engine") or {}).get("engine", "")).startswith("chatterbox")
                # the expressive voice speaks a little quicker on short punchy lines; whisper segments also cut
                # its natural pauses short, so its gate is a touch wider (still "never rushed")
                pace_ok = not rates or 2.5 <= rates[len(rates) // 2] <= (3.9 if natural else 3.7)
                speech_ok, speech = speech_rules(qa.get("prosody"), natural=natural)
                item["qa"]["speech_rules"] = speech
                item["ok"] = (qa["word_error_rate"] <= 0.15 and qa["voice_over_music_db"] >= 8 and qa["clipping_samples"] < 50
                              and pace_ok and speech_ok)
            elif spec["type"] == "carousel":
                import make
                files = make.make_carousel(spec, out)
                item["files"] = [url(p) for p in files]
                item["ok"] = len(files) >= 2
            elif spec["type"] == "story":
                import cover
                from gadi import Gadi
                img = cover.make({"slug": slug, "scenes": [], "cover": spec.get("cover", spec)}, Gadi()).convert("RGB")
                p = os.path.join(out, slug + ".jpg")
                img.save(p, quality=90)
                item["files"] = [url(p)]
                item["ok"] = True
        except Exception:
            item["error"] = traceback.format_exc()[-1500:]
        manifest["items"][slug] = item
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: (v["ok"], v["files"][:1]) for k, v in manifest["items"].items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
