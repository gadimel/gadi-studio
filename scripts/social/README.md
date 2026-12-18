# Gadimel social media pipeline

Daily flow (run by the "Gadimel social media" scheduled task):

1. The task writes one day of content to `social/queue/<YYYY-MM-DD>/` and pushes to main.
2. `.github/workflows/social-queue.yml` renders it with `render_queue.py` into
   `uploads/social/<YYYY-MM-DD>/` (+ `manifest.json` with public URLs and QA results) and pushes.
3. Cloudflare Pages deploys; the files are then public at `https://gadimel.com/uploads/social/<date>/…`.
4. The task schedules the posts in Buffer with those URLs.

Gadi (look, voice, pronunciations, moves, intros, rules) lives only in `gadi/character.json` and
`gadi/gadi.py`. Never override his voice or look in a spec.

## Files in a day folder

### `reel.json` — Instagram Reel, vertical video 1080x1920, 25–40 s

```json
{
  "type": "reel",
  "slug": "2026-12-07-ai-prompts",
  "cover": {"title": "Stop asking AI *vague* questions", "face": "wow", "move": "point",
            "emote": "surprised", "badge": "3 FIXES"},
  "scenes": [
    {"kind": "hook", "headline": ["STOP", "asking AI", "vague questions"], "stamp": "STOP",
     "say": [{"t": "Stop asking AI *vague* questions.", "emo": "firm"},
             {"t": "Do these *three* things instead.", "emo": "playful"}],
     "bubbles": [{"who": "you", "text": "fix my resume", "verdict": "bad", "at": 0.35}]},
    {"kind": "tip", "n": "01", "title": "Give it a role",
     "say": [{"t": "Number one. Give it a *role*.", "emo": "excited"}],
     "bubbles": [{"who": "you", "text": "Act as a hiring manager...", "verdict": "good", "at": 0.3}]},
    {"kind": "outro", "title": "One smart habit every day", "button": "Follow @gadimel.co",
     "say": [{"t": "Save this for your next chat. See you tomorrow!", "emo": "warm"}]}
  ]
}
```

- The intro is added automatically: Gadi arrives at the camera (6 entrances: flyin, drop, slide, pop,
  peek, zoom) and greets the viewer with one of 20 greetings from character.json; both rotate by the date
  in the slug (slug must start with YYYY-MM-DD), so consecutive days never get the same intro.
  Optional: write a topic-themed greeting instead, as `"intro": [{"t": "Hey, over here!", "emo": "playful",
  "pause_after": 0.4}, {"t": "It's me, *Gadi*!", "emo": "excited"}]` — always a greeting,
  a real pause (`pause_after` 0.3–0.5 s), then his name. Optional `"intro_style"` picks the entrance.
- `pause_after` (seconds) on any `say` segment ends the take there and inserts a real pause.
- Scene kinds: `hook` (1, first), `tip` (2–4, numbered `n`), `outro` (1, last).
- `headline`: 2–4 short lines that slam in; `stamp` (optional) = the one word shown as a red stamp.
- `say`: what Gadi says, split into sentence groups with an emotion:
  `neutral | excited | surprised | firm | warm | playful | whisper | thinking`.
  Mark 1–2 key words per scene with `*asterisks*` (stress + highlighted captions).
- `bubbles` (optional): chat messages that type out; `verdict` `good` (✓, Gadi thumbs-up) or `bad`
  (✕, Gadi shrugs); `at` = 0–1 position within the scene's speech.
- Spoken English: short sentences, everyday words. Gadi speaks at a normal conversational pace,
  about 3 words per second (the renderer keeps every scene between 2.9 and 3.3): never sluggish,
  never rushed. Total speech 70–100 words.
- Interjections: use ONLY those in character.json `voice.interjections_allowed` (Oh, Oh no, Hey, Oops,
  Boom, Yay, Yes, Yep, Nope, Okay, Wait, Wow, Aha, Bye-bye). Never Shh, Psst, Hmm, Ooh, Uh-oh, Phew,
  Whoa, Ta-da, Yikes: the voice mispronounces them.
- `cover`: designed first frame / thumbnail. `face`: talk, happy, wow, serious, wink, think.
  `move`: idle, wave, point, shrug, think, celebrate, thumbs, lean, jolt, spin.
  `layout` (optional): `classic` (dark rays, big Gadi), `bold` (solid colour + one huge `kicker`
  word or number), `photo` (full-bleed still of the video's footage or screen), `split` (footage on
  top, colour panel with the title below), `minimal` (light paper, dark title). `palette` (optional):
  navy, yellow, coral, mint, violet, cream. `kicker` (bold only): 1 word or number, default the
  *highlighted* word. `bg_scene` (photo/split): index in `scenes` of the media scene to use, default
  the first one with media. Missing layout/palette rotate by date and platform; photo/split without
  footage fall back to bold. The manifest records the `cover` used.

### `tiktok.json` — TikTok's own video (same format as `reel.json`, plus `"platform": "tiktok"`)

TikTok gets its own shorter, faster video every day; never post the Instagram reel there.
`"platform": "tiktok"` changes the render: no greeting intro (cold open on the hook, Gadi pops in during
the first line), almost no air between lines, alternating whip-pans and punch-zooms on every cut, no
progress bar, captions kept clear of TikTok's right-hand button rail, and a minimal outro (no logo card).
Write 30–65 spoken words (12–25 s) in 3–5 short scenes; open on a curiosity gap or a surprise in the very
first line, put one payoff per scene, and end on a line that loops back to the opening.

### Scene kinds (both platforms) — vary the structure every video

| kind | fields | what it looks like |
|---|---|---|
| `hook` / `text` | `headline` (2–4 lines), `stamp`, `bubbles` | headline lines slam in (hook adds an impact) |
| `tip` | `n`, `title`, `bubbles` | numbered point with chat bubbles |
| `count` | `n` ("3"), `title` | countdown: giant number, then the point |
| `myth` | `myth`, `fact`, `at` | MYTH card is struck out, FACT card slides in at `at` (0–1 of the speech) |
| `stat` | `value` ("47%"), `label`, `source` | one big number that counts up, with its source |
| `compare` | `left`/`right` = {`label`, `text`}, `at` | before/after or this-vs-that, stacked |
| `quiz` | `question`, `options` (2–3), `answer` (index), `at` | options pop in, the answer lights up at `at` |
| `talk` | `title` (optional banner, e.g. "POV: …") | Gadi up close telling a mini story |
| `media` | `media`, `title` | real footage full-frame, or a product's real screen in a phone/browser frame |
| `outro` | `title`, `button`, `style` ("minimal") | closing card (optional: a video may end on any scene) |

`hook` no longer has to be first, `outro` is optional and `"intro": false` gives a cold open.
Optional per scene: `"gadi": "left" | "right" | "center"`, `"hold": 0.6` (extra seconds after the line).
Optional per video: `"theme"` (blue, violet, teal, sunset, emerald, night; rotates by date if omitted)
and `"music": {"bpm": 96-128, "progression": 0-3, "semitones": -3..3}` (varies by slug if omitted).

### `media` — licensed clips, photos and real product screens (`scripts/social/media.py`)

Any scene may carry `"media"`; a `media` scene shows it full-frame, other kinds show it in a card.

```json
{"source": "stock", "query": "person typing on laptop close up", "kind": "video"}
{"source": "commons", "file": "File:Example.webm"}
{"source": "pexels", "id": 3195394, "kind": "video", "start": 2}
{"source": "screen", "url": "https://www.notion.com/product/ai", "device": "mobile", "label": "notion.com"}
{"source": "repo", "path": "uploads/news/some-image.jpg"}
```

- `stock` searches Pexels (needs the `PEXELS_API_KEY` repo secret), Pixabay (`PIXABAY_API_KEY`), then
  Wikimedia Commons (no key). Only licences confirmed by the library's own API are used: Pexels License,
  Pixabay Content License, or Commons files under CC0 / public domain / CC BY (never BY-SA, NC, ND or
  files with extra restrictions). Anything else is skipped.
- `screen` captures the product's public page (no sign-in) with headless Chromium; mobile pages scroll,
  desktop pages show in a browser frame. Use it only for the product the video is talking about.
- Every used item is listed in the manifest under `credits` (library, author, licence, page URL,
  `attribution_required`, and a ready `text`), and its credit line is shown on screen. When
  `attribution_required` is true, put the credit text in the post caption too.
- If an item cannot be found or its licence cannot be confirmed, the scene renders without it and the
  manifest lists a `warnings` entry. Check `frames` (a contact sheet JPG) before posting.

### `carousel.json` — Instagram carousel, 1080x1350 slides (5–8)

```json
{"type": "carousel", "slug": "2026-12-07-week-in-tech",
 "slides": [
   {"kind": "cover", "eyebrow": "This week", "title": "4 tech stories worth 60 seconds", "body": "…", "image": "uploads/news/x.jpg"},
   {"kind": "story", "eyebrow": "Security", "title": "…", "body": "…", "image": "uploads/news/y.jpg"},
   {"kind": "tip", "n": "01", "title": "…", "body": "…"},
   {"kind": "cta", "title": "Get the full stories, free", "body": "…", "button": "Link in bio"}]}
```

`image` paths must exist in the repo (e.g. `uploads/news/…`, `uploads/articles/…`).

### `story.json` — Instagram story image, 1080x1920

```json
{"type": "story", "slug": "2026-12-07-story", "title": "New video *tonight* at 8 PM", "face": "happy", "move": "wave", "badge": "NEW"}
```

### `captions.json` — texts for the posting step (no "type")

Free-form, written by the task; copied to the output folder.

## Layout

No text ever leaves the frame: every line is fitted to the safe area (1080 px minus 80 px margins).
Long headline lines wrap onto two lines, then shrink; titles, captions and buttons shrink to fit; a single
over-long word is broken. Still keep headlines short (2–4 words per line) so they stay big.

## Gadi's voice (v3)

`character.json` `voice.engine` is `chatterbox`: every line is spoken by Chatterbox Turbo (Resemble AI,
MIT licence), cloned from `gadi/voice-ref.wav` (Gadi's own earlier voice, 8.9 s). It is expressive by
itself: it rises on questions, leans on new words and sounds like a person talking, so the WORLD pitch
edits, the global pitch shift and the robot tint are not used with it.

- `tts_chatterbox.py` runs in its own Python (`$CHATTERBOX_PY`, set up by the workflow, cached). The
  renderer sends every line of a video in one batch; each line gets up to 3 takes and keeps the one whose
  Whisper transcript matches best.
- Respellings in `voice.chatterbox.respell` ("Gadimel" → "Gahdeemel") are applied only to what the voice
  reads; captions keep the real spelling. `voice.asr_aliases` lets QA accept those words.
- Pace is nudged into range with a light time-stretch (0.9–1.2×) only when a line is clearly too slow
  or fast.
- If the engine is missing or fails, the renderer falls back to Kokoro (the v2 chain below) and writes
  `voice_engine: {"engine": "kokoro", "fallback": "<reason>"}` in the manifest. `GADI_ENGINE=kokoro`
  forces the old voice.
- Write lines for it as `craft/gadi-voice/SKILL.md` says: short sentences, real "!" and "?", no ALL
  CAPS, no "..." or dashes, no sound tags like [laugh] (they made words go missing in tests).

Captions: the words are timed from the audio itself (`align.py`: Whisper word timestamps aligned to
the script), so each caption word lights up when Gadi says it. `GADI_ALIGN=0` turns this off.

The Kokoro sections below describe the fallback voice.

## Speaking rules (`prosody.py`)

Gadi's pronunciation, word stress and pauses are handled automatically; write the script so they work:

- Pronunciation: misaki (Kokoro's own dictionary, POS-aware) picks the right reading of homographs
  ("read", "record", "live", "close") from the sentence, so write normal grammatical sentences.
  Brand words come from `character.json` `voice.lexicon_ipa` — add a new name there, never respell it.
- Word stress: words misaki has to guess are checked against the CMU Pronouncing Dictionary and the
  stress is moved to the right syllable.
- Sentence stress: `*word*` puts the stress where you mark it. Mark content words (the new or contrasting
  idea: nouns, verbs, numbers), not "the / your / to / is" — those are never stressed unless marked.
- Pauses: punctuation is a pause (comma short, full stop longer, `pause_after` for a deliberate beat).
  The renderer also adds a short breath before clause joiners (but, so, because, when, if…), after a
  fronted phrase ("Before Monday, …") and after a long subject; never two breaks within 3 words.
  Captions are not changed.
- Questions: every question must end with "?". Questions that do not start with what/why/how/when/
  where/who/which ("Does your phone…?", "Phone in your hand?") rise at the end; wh-questions fall.
- Intonation (`intonation.py`): Gadi's voice model cannot be told to rise or stress a word (tested: "?",
  "??", ↗ arrows and stress marks all still fall), so after synthesis the pitch of only two kinds of
  words is reshaped with the WORLD vocoder (timbre and timing untouched, short cross-faded window):
  the last word of a rising question follows a drawn rising contour (~+3.5 st above the sentence at the
  end), and each `*emphasis*` word gets a small pitch peak (+2.5 st) and +2 dB.

## Quality gates

`manifest.json` marks a reel `ok: false` when speech is unclear (word error rate > 15%), the voice is
less than 8 dB above the music, the audio clips, the pace is outside 2.5–3.7 words/s, or the speaking
rules fail (`qa.speech_rules`): fewer than 75% of planned pauses heard, more than one stray pause in the
middle of a phrase, fewer than 60% of `*emphasis*` words standing out from their neighbours, or fewer
than half of the rising questions ending at least 2 semitones above the low point of their last two words.
With the Chatterbox voice only the clarity, loudness, clipping, pace and yes/no-question checks apply
(its stress and pauses are natural, not drawn). Never post an item that is not `ok`.
