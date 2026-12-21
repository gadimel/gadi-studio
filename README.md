# Gadi Studio

The renderer behind Gadimel's short videos on TikTok and Instagram, hosted by Gadi.

- `scripts/social/` renders a day of posts: script to voice (Chatterbox Turbo, Kokoro as fallback),
  captions, music bed, sound effects, scenes, covers and stories. See `scripts/social/README.md`.
- `social/queue/<date>/` holds each day's specs, written by Gadimel's daily social routine.
- `.github/workflows/social-queue.yml` renders a day when its queue folder is pushed and commits the
  results to `uploads/social/<date>/`, which GitHub Pages serves at
  `https://gadimel.github.io/gadi-studio/uploads/social/<date>/` for scheduling.
- `.github/workflows/ai-images.yml` makes AI cover images for gadimel.com news and articles from image
  prompts only (never article text) into `ai-images/`, which the site build picks up from GitHub Pages.
- `.github/workflows/ai-clips.yml` makes short AI video clips (B-roll, intros, before/after) with sound on
  Kaggle's free GPU into `uploads/ai-clips/`. See `scripts/ai_clips/README.md`.
- `.github/workflows/indexnow.yml` tells IndexNow search engines about new gadimel.com pages.
- Gadimel's own site images are fetched from https://gadimel.com when a spec uses them.

## Rights

This repository is public so its renders can run in the open. It is **not** open source: no licence
is granted. Gadi (name, look, character art and voice), the Gadimel name, logos and wordmarks, and
the scripts and videos are © Gadimel Corporation, all rights reserved. Third-party parts keep their
own licences: fonts (SIL OFL / Inter licence, in `scripts/fonts/`), Kenney sound effects (CC0, in
`scripts/social/sfx/`), and stock clips credited in each manifest.
