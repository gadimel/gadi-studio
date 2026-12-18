#!/usr/bin/env python3
"""Real-world footage for Gadimel reels: licensed stock clips/photos and screenshots of real products.

A scene may carry a "media" object. It is resolved here at render time (in the GitHub Action, which has
internet access), downloaded into a cache and described by a credit record that goes into manifest.json.

  {"source": "stock", "query": "typing on laptop close up", "kind": "video"}
      Searches, in order, Pexels (PEXELS_API_KEY), Pixabay (PIXABAY_API_KEY), then Wikimedia Commons
      (no key). The first result whose licence is confirmed reusable for commercial social posts wins.
  {"source": "pexels" | "pixabay" | "commons", "query": "...", "kind": "video" | "photo"}
      Same, but only that library.  {"source": "pexels", "id": 123456, "kind": "video"} picks one item.
      {"source": "commons", "file": "File:Example.webm"} picks one Commons file.
  {"source": "screen", "url": "https://www.notion.com/product", "device": "mobile" | "desktop"}
      Screenshot of a real product's PUBLIC page (no sign-in), full page, captured with headless
      Chromium (Playwright). Shown scrolling (mobile) or in a browser frame (desktop).
  {"source": "repo", "path": "uploads/news/x.jpg"}
      One of Gadimel's own site images (fetched from gadimel.com, see sitefiles.py).

Licence rules (never relaxed):
  - Pexels: Pexels License (free commercial use, no attribution required; we credit anyway).
  - Pixabay: Pixabay Content License (free commercial use, no attribution required; we credit anyway).
  - Wikimedia Commons: only CC0, public domain, CC BY (any version). Never BY-SA, NC, ND, GFDL-only,
    fair use, or files with extra restrictions (trademark, personality rights...).
  - Anything whose licence cannot be read from the library's own API is rejected.
Screenshots of a product's public page are used only to show that product while talking about it.

Every resolved item returns {"path", "type": "video"|"image", "credit": {...}}; a failure returns
{"error": "..."} and the scene is rendered without media (the manifest lists the warning).
"""
import hashlib, ipaddress, json, os, re, subprocess, urllib.parse, urllib.request

CACHE = os.environ.get("SOCIAL_MEDIA_CACHE", "/tmp/social-media-cache")
UA = "GadimelSocialRenderer/1.0 (https://gadimel.com; social video renderer)"
MAX_BYTES = 120 * 1024 * 1024


def _get(url, headers=None, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _json(url, headers=None):
    return json.loads(_get(url, headers).decode("utf-8"))


def _download(url, ext):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest()[:16] + ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
        n = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            n += len(b)
            if n > MAX_BYTES:
                raise ValueError("file too large")
            f.write(b)
    os.replace(path + ".part", path)
    return path


def _ext(url, default):
    e = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()
    return e if e in (".mp4", ".webm", ".ogv", ".mov", ".jpg", ".jpeg", ".png", ".webp") else default


def probe_seconds(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out)
    except Exception:  # noqa: BLE001
        return 0.0


# ------------------------------------------------------------------ libraries

def _pexels(m):
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        return None
    hdr = {"Authorization": key}
    video = m.get("kind", "video") == "video"
    if m.get("id"):
        items = [_json(f"https://api.pexels.com/{'videos/videos' if video else 'v1/photos'}/{int(m['id'])}", hdr)]
    else:
        q = urllib.parse.quote(m["query"])
        orient = m.get("orientation", "portrait")
        url = (f"https://api.pexels.com/videos/search?query={q}&orientation={orient}&per_page=15&size=medium" if video
               else f"https://api.pexels.com/v1/search?query={q}&orientation={orient}&per_page=15")
        items = _json(url, hdr).get("videos" if video else "photos", [])
    for it in items:
        if video:
            if not 3 <= it.get("duration", 0) <= 90:
                continue
            files = [f for f in it.get("video_files", []) if f.get("file_type") == "video/mp4" and (f.get("height") or 0) >= 720]
            if not files:
                continue
            f = min(files, key=lambda f: abs((f.get("height") or 0) - 1920))
            src, author = f["link"], (it.get("user") or {}).get("name", "")
        else:
            src, author = it["src"]["large2x"], it.get("photographer", "")
        return {"url": src, "type": "video" if video else "image",
                "credit": {"library": "Pexels", "author": author, "page_url": it.get("url"),
                           "license": "Pexels License", "license_url": "https://www.pexels.com/license/",
                           "attribution_required": False, "text": f"{'Video' if video else 'Photo'}: {author} / Pexels"}}
    return None


def _pixabay(m):
    key = os.environ.get("PIXABAY_API_KEY")
    if not key:
        return None
    video = m.get("kind", "video") == "video"
    base = "https://pixabay.com/api/videos/" if video else "https://pixabay.com/api/"
    if m.get("id"):
        url = f"{base}?key={key}&id={int(m['id'])}"
    else:
        url = f"{base}?key={key}&q={urllib.parse.quote(m['query'])}&safesearch=true&per_page=15" + ("" if video else "&image_type=photo")
    for it in _json(url).get("hits", []):
        if video:
            v = it.get("videos", {})
            f = v.get("large") if (v.get("large") or {}).get("url") else v.get("medium")
            if not f or not f.get("url") or not 3 <= it.get("duration", 0) <= 90:
                continue
            src = f["url"]
        else:
            src = it.get("largeImageURL")
            if not src:
                continue
        author = it.get("user", "")
        return {"url": src, "type": "video" if video else "image",
                "credit": {"library": "Pixabay", "author": author, "page_url": it.get("pageURL"),
                           "license": "Pixabay Content License", "license_url": "https://pixabay.com/service/license-summary/",
                           "attribution_required": False, "text": f"{'Video' if video else 'Photo'}: {author} / Pixabay"}}
    return None


def _commons_license_ok(meta):
    """Only CC0, public domain or CC BY (no SA/NC/ND), with no extra restrictions."""
    lic = re.sub(r"<[^>]+>", "", (meta.get("LicenseShortName") or {}).get("value", "")).strip()
    restr = re.sub(r"<[^>]+>", "", (meta.get("Restrictions") or {}).get("value", "")).strip()
    nonfree = str((meta.get("NonFree") or {}).get("value", "")).lower()
    if not lic or restr or nonfree in ("true", "1"):
        return None
    low = lic.lower()
    if low.startswith(("cc0", "cc-zero", "public domain", "pd-", "pd ")) or low == "pd":
        return lic
    tokens = [t for t in re.split(r"[\s\-_/]+", low) if t]
    if tokens[:2] == ["cc", "by"] and not any(t in ("sa", "nc", "nd") for t in tokens):
        return lic
    return None


def _commons(m):
    video = m.get("kind", "video") == "video"
    api = "https://commons.wikimedia.org/w/api.php?"
    common = {"action": "query", "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime|mediatype",
              "iiurlwidth": "1600", "format": "json", "formatversion": "2"}
    if m.get("file"):
        params = dict(common, titles=m["file"] if m["file"].startswith("File:") else "File:" + m["file"])
    else:
        q = m["query"] + (" filetype:video" if video else " filetype:bitmap")
        params = dict(common, generator="search", gsrsearch=q, gsrnamespace="6", gsrlimit="20")
    pages = _json(api + urllib.parse.urlencode(params)).get("query", {}).get("pages", [])
    pages.sort(key=lambda p: p.get("index", 0))
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if not ii.get("url"):
            continue
        is_video = (ii.get("mediatype") == "VIDEO") or ii.get("mime", "").startswith("video/")
        if is_video != video or ii.get("size", 0) > MAX_BYTES:
            continue
        meta = ii.get("extmetadata", {})
        lic = _commons_license_ok(meta)
        if not lic:
            continue
        author = re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", "")).strip()[:80] or "Unknown author"
        src = ii["url"] if video else (ii.get("thumburl") or ii["url"])
        needs_attr = not lic.lower().startswith(("cc0", "public domain", "pd"))
        return {"url": src, "type": "video" if video else "image",
                "credit": {"library": "Wikimedia Commons", "author": author, "page_url": ii.get("descriptionurl"),
                           "license": lic, "license_url": (meta.get("LicenseUrl") or {}).get("value", ""),
                           "attribution_required": needs_attr,
                           "text": f"{'Video' if video else 'Image'}: {author} / Wikimedia Commons, {lic}"}}
    return None


LIBS = {"pexels": _pexels, "pixabay": _pixabay, "commons": _commons}


# ------------------------------------------------------------------ screenshots

def _safe_public_url(url):
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or not u.hostname or u.username or u.password:
        return False
    host = u.hostname.lower()
    if host in ("localhost",) or host.endswith((".local", ".internal", ".localhost")) or "." not in host:
        return False
    try:
        ipaddress.ip_address(host)
        return False                      # bare IPs are never a product's public page
    except ValueError:
        return True


HIDE_CSS = """
[id*='cookie' i],[class*='cookie' i],[id*='consent' i],[class*='consent' i],[aria-label*='cookie' i],
[id*='onetrust' i],[class*='onetrust' i],[id*='didomi' i],[class*='cmp' i][class*='banner' i],
[class*='gdpr' i],[id*='gdpr' i] { display: none !important; visibility: hidden !important; }
html, body { overflow: visible !important; }
"""


def screenshot(url, device="mobile", max_height=7000):
    if not _safe_public_url(url):
        raise ValueError("only public https pages can be captured")
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "screen-" + hashlib.sha1(f"{url}|{device}".encode()).hexdigest()[:16] + ".png")
    if os.path.exists(path):
        return path
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        if device == "desktop":
            ctx = b.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5, locale="en-US")
        else:
            ctx = b.new_context(**p.devices["iPhone 13 Pro"], locale="en-US")
        page = ctx.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=45000)
        try:
            page.wait_for_load_state("networkidle", timeout=15000)
        except Exception:  # noqa: BLE001 - busy pages never go idle; the DOM is enough
            pass
        page.add_style_tag(content=HIDE_CSS)
        # lazy images: scroll through once, then back to the top
        page.evaluate("""async () => { for (let y = 0; y < Math.min(document.body.scrollHeight, 9000); y += 700) {
                          window.scrollTo(0, y); await new Promise(r => setTimeout(r, 120)); } window.scrollTo(0, 0); }""")
        page.wait_for_timeout(1200)
        final = page.url
        if not _safe_public_url(final):
            raise ValueError("page redirected to a non-public address")
        h = page.evaluate("document.documentElement.scrollHeight")
        vw = page.viewport_size
        page.screenshot(path=path, full_page=h <= max_height,
                        clip=None if h <= max_height else {"x": 0, "y": 0, "width": vw["width"], "height": max_height})
        b.close()
    return path


# ------------------------------------------------------------------ public API

def resolve(m):
    """Resolve one media spec into a local file + credit, or {"error": ...}."""
    try:
        src = m.get("source", "stock")
        if src == "screen":
            device = m.get("device", "mobile")
            path = screenshot(m["url"], device)
            host = urllib.parse.urlparse(m["url"]).hostname
            return {"path": path, "type": "image", "screen": device,
                    "credit": {"library": "screenshot", "page_url": m["url"],
                               "license": "screenshot of the product's public page, shown while discussing it",
                               "attribution_required": False, "text": m.get("label") or host}}
        if src == "repo":
            from sitefiles import site_file
            try:
                path = site_file(m["path"])
            except Exception as e:  # noqa: BLE001
                raise ValueError("site file not found: " + m["path"] + " (" + str(e) + ")")
            typ = "video" if path.lower().endswith((".mp4", ".webm", ".mov")) else "image"
            return {"path": path, "type": typ, "credit": {"library": "Gadimel", "license": "own", "attribution_required": False,
                                                           "text": "", "page_url": None}}
        order = ["pexels", "pixabay", "commons"] if src == "stock" else [src]
        tried = []
        for lib in order:
            if lib not in LIBS:
                raise ValueError("unknown media source: " + lib)
            try:
                hit = LIBS[lib](m)
            except Exception as e:  # noqa: BLE001 - try the next library
                tried.append(f"{lib}: {e!r}"[:160])
                continue
            if not hit:
                tried.append(f"{lib}: no licensed match" if lib != "pexels" or os.environ.get("PEXELS_API_KEY")
                             else "pexels: no API key")
                continue
            path = _download(hit["url"], _ext(hit["url"], ".mp4" if hit["type"] == "video" else ".jpg"))
            if hit["type"] == "video" and probe_seconds(path) < 1.0:
                tried.append(f"{lib}: unreadable video")
                continue
            return {"path": path, "type": hit["type"], "credit": hit["credit"]}
        return {"error": "no licensed media found (" + "; ".join(tried) + ")"}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:300]}


if __name__ == "__main__":
    import sys
    print(json.dumps(resolve(json.loads(sys.argv[1])), indent=1))
