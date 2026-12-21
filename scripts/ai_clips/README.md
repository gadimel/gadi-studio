# AI clips (Kaggle, free GPU)

Short AI video clips for Gadimel's videos: B-roll, intros, before/after effects. Gadi himself and his
voice stay in the social renderer (`scripts/social/`); these clips are scenery around him.

## How it works

1. A prompts file (`scripts/ai_clips/prompts/*.json`, or a new file in `ai-clips/queue/`) lists the clips.
2. `.github/workflows/ai-clips.yml` builds a Kaggle notebook from it (`build_notebook.py`), pushes it to
   the owner's Kaggle account and starts it on the free **GPU T4 x2** (`kaggle_run.py`), then waits.
3. The notebook (`notebook_code.py`) renders each clip with **Wan 2.2 TI2V-5B** and saves silent MP4s.
4. Back on GitHub, `add_sound.py` mixes Gadi Studio's own sound for each clip (the synthesised music bed
   and the Kenney CC0 effects from `scripts/social/audio.py`) and commits the finished clips to
   `uploads/ai-clips/<prompts file name>/` with a `manifest.json`. GitHub Pages serves them at
   `https://gadimel.github.io/gadi-studio/uploads/ai-clips/<name>/<clip>.mp4`.

Run it from **Actions → AI clips → Run workflow** (prompts file defaults to `prompts/test.json`), or push
a JSON file to `ai-clips/queue/`.

## Prompts file

```json
{"jobs": [
  {"name": "intro-phone-glow", "prompt": "Cinematic close-up of ...", "seed": 11,
   "width": 480, "height": 832, "frames": 81, "steps": 30, "guidance": 5.0, "fps": 24,
   "sound": {"music": {"bpm": 118, "gain": 0.5},
             "sfx": [{"type": "whoosh", "at": 0.0}, {"type": "impact", "at": 2.6}]}}
]}
```

- `name`: a-z, 0-9 and `-`. `prompt`: English works best; describe the camera move and light. Ask for
  no text: AI letters come out garbled, so captions come from the social renderer.
- Size must be a multiple of 32; frames are 4k+1 (81 ≈ 3.4 s, 121 ≈ 5 s). Defaults: 480x832, 81, 30 steps.
- `sound.sfx` types: `whoosh`, `riser`, `impact`, `shimmer`, `pop`, `ding`, `click`, `buzz`, or any role in
  `scripts/social/sfx/` (`swell`, `sparkle`, `zip`, ...). `"music": false` turns the music bed off.
- At most 12 clips per file. Expect a few minutes per clip on the T4 (the first run also downloads the
  model, about 30 GB, which takes a while). Kaggle gives about 30 free GPU hours a week.

## Why Wan 2.2 5B and not LTX-2

- **LTX-2 / LTX-2.5** (Lightricks) makes sound with the video, but it is a 19–22B model whose Gemma 12B
  text encoder alone needs about 24–27 GB; it is gated on Hugging Face and its low-memory routes need
  bf16/fp8 on newer GPUs. Kaggle's only free GPU is now the T4 (Turing, 15 GB per card, no bf16/fp8),
  so it does not fit.
- **Wan 2.2 TI2V-5B** is Apache-2.0 (commercial use allowed), not gated, and documented to run on a free
  T4 at 480p. It has no audio, so the sound comes from Gadi Studio's own CC0/synthesised library. Open
  video-to-audio models were left out: MMAudio's weights are non-commercial.

## Secrets

`KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` (a token from kaggle.com/settings → API → Generate New Token).
The legacy `KAGGLE_KEY` from a `kaggle.json` file also works in place of the token. The Kaggle notebook
is private; only its rendered clips and log are committed here.

---

## Elcan üçün: bir dəfəlik quraşdırma (təxminən 5 dəqiqə)

1. **Kaggle hesabı aç:** https://www.kaggle.com → **Register** (Google hesabınla da olar).
2. **Telefonu təsdiqlə:** https://www.kaggle.com/settings → **Phone verification** → nömrəni yaz, gələn kodu
   daxil et. Bu olmasa Kaggle nə GPU, nə də internet verir.
3. **API tokeni yarat:** eyni səhifədə **API** bölməsi → **Generate New Token** → çıxan tokeni kopyala
   (bir dəfə göstərilir).
4. **İstifadəçi adını tap:** sağ yuxarıda profil şəklinə bas → **Your Profile**. Ünvan
   `kaggle.com/<ad>` olur, o `<ad>` sənin istifadəçi adındır.
5. **GitHub-a iki secret əlavə et:** https://github.com/gadimel/gadi-studio/settings/secrets/actions →
   **New repository secret**:
   - Name: `KAGGLE_USERNAME`, Secret: 4-cü addımdakı ad
   - Name: `KAGGLE_API_TOKEN`, Secret: 3-cü addımdakı token
6. Bitirəndə Claude-a "Kaggle hazırdır" yaz. Claude sınaq klipləri işə salıb nəticəni göstərəcək.
