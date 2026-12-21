#!/usr/bin/env python3
"""Generate AI cover images for gadimel.com news and articles with Cloudflare Workers AI (FLUX.1 [schnell]).

Only image prompts come here: short scene descriptions written for the picture, never the news or
article text. gadimel.com's site build sends the prompts of images it is still waiting for
(repository_dispatch "ai-images"), this script saves each one as ai-images/<kind>/<id>.jpg, and
GitHub Pages serves it at https://gadimel.github.io/gadi-studio/ai-images/<kind>/<id>.jpg, where the
site build picks it up. Prompts are not printed in the logs.

Input (env JOBS, JSON): [{"kind": "news" | "articles", "id": "<slug or slug__part>", "prompt": "..."}]
Env: CF_ACCOUNT_ID, CF_API_TOKEN (Workers AI permission only), optional CF_IMAGE_MODEL.
"""
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'ai-images'
MODEL = os.environ.get('CF_IMAGE_MODEL', '@cf/black-forest-labs/flux-1-schnell')
W, H = 1200, 675
MAX_PER_RUN = 20
FAILED = OUT / 'failed.json'  # attempts per image that failed; an image is given up after 3
SAFE_ID = re.compile(r'^[a-z0-9][a-z0-9_-]{0,150}$')

# Added to every prompt: keeps images clean and safe to publish (same rule as the site's own script).
GUARD = ('No text, letters, words, captions, watermarks, logos or brand marks anywhere in the image. '
         'No real or recognisable people, no celebrities, no trademarked characters. '
         'Wide 16:9 composition with the main subject centred and clear space around it, high detail, professional quality.')


def generate(prompt):
    account, token = os.environ['CF_ACCOUNT_ID'], os.environ['CF_API_TOKEN']
    url = f'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}'
    body = json.dumps({'prompt': f'{prompt.strip()} {GUARD}'[:2048], 'steps': 8}).encode()
    req = urllib.request.Request(url, data=body, method='POST',
                                 headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw, ctype = r.read(), r.headers.get('content-type', '')
    if ctype.startswith('image/'):
        return raw
    data = json.loads(raw)
    if not data.get('success', True):
        raise RuntimeError('Workers AI error ' + json.dumps([e.get('code') for e in data.get('errors') or []]))
    image = (data.get('result') or {}).get('image')
    if not image:
        raise RuntimeError('No image in response')
    return base64.b64decode(image)


def save_cover(raw, out):
    img = Image.open(io.BytesIO(raw)).convert('RGB')
    w, h = img.size
    if w / h > W / H:
        nw = int(h * W / H)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w * H / W)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.LANCZOS).save(out, 'JPEG', quality=84, optimize=True, progressive=True)


def main():
    if not os.environ.get('CF_ACCOUNT_ID') or not os.environ.get('CF_API_TOKEN'):
        print('CF_ACCOUNT_ID / CF_API_TOKEN secrets are not set; nothing generated.')
        return 0
    try:
        jobs = json.loads(os.environ.get('JOBS') or '[]')
    except ValueError:
        print('JOBS is not valid JSON.')
        return 1
    try:
        attempts = json.loads(FAILED.read_text())
    except (OSError, ValueError):
        attempts = {}
    done, failed = 0, []
    for job in jobs if isinstance(jobs, list) else []:
        if done + len(failed) >= MAX_PER_RUN:
            break
        kind, ident, prompt = job.get('kind'), str(job.get('id', '')), job.get('prompt')
        if kind not in ('news', 'articles') or not SAFE_ID.match(ident) or not isinstance(prompt, str) or not prompt.strip():
            continue
        out = OUT / kind / f'{ident}.jpg'
        key = f'{kind}/{ident}'
        if out.exists() or attempts.get(key, 0) >= 3:
            continue
        try:
            save_cover(generate(prompt), out)
            done += 1
            print(f'OK  {kind}/{ident}')
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, OSError, ValueError) as e:
            code = e.code if isinstance(e, urllib.error.HTTPError) else type(e).__name__
            failed.append(key)
            attempts[key] = attempts.get(key, 0) + 1
            print(f'ERR {kind}/{ident}: {code}', file=sys.stderr)
        time.sleep(1)
    if failed:
        FAILED.parent.mkdir(parents=True, exist_ok=True)
        FAILED.write_text(json.dumps(attempts, indent=1, sort_keys=True) + '\n')
    print(f'Generated {done} image(s).')
    return 1 if failed and not done else 0


if __name__ == '__main__':
    sys.exit(main())
