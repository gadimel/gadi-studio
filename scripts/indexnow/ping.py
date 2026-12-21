#!/usr/bin/env python3
"""Tell Bing, Yandex and the other IndexNow search engines about new or changed gadimel.com pages.

Reads the live sitemaps (https://gadimel.com/sitemap.xml and news-sitemap.xml), compares each page's
<lastmod> with scripts/indexnow/state.json, and submits only the pages that are new or changed.
Only public URLs are handled. The IndexNow key is public by design: search engines check it at
https://gadimel.com/<key>.txt. No secrets are needed.

The first run (no state yet) only records the current pages and submits nothing.

Usage: python3 scripts/indexnow/ping.py [--dry-run]
"""
import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

HOST = "gadimel.com"
ORIGIN = "https://" + HOST
KEY = "285d3e350462db6b41efbc5394405fff"
SITEMAPS = [ORIGIN + "/sitemap.xml", ORIGIN + "/news-sitemap.xml"]
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")
NS = {
    "s": "http://www.sitemaps.org/schemas/sitemap/0.9",
    "n": "http://www.google.com/schemas/sitemap-news/0.9",
}
UA = "Mozilla/5.0 (compatible; GadiStudio-IndexNow/1.0; +https://gadimel.com)"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def pages():
    """Return {url: lastmod-or-empty} from all sitemaps; raise if none could be read."""
    found, read = {}, 0
    for sm in SITEMAPS:
        try:
            root = ET.fromstring(fetch(sm))
        except Exception as err:  # one sitemap failing should not lose the other
            print(f"Could not read {sm}: {err}")
            continue
        read += 1
        for url in root.findall("s:url", NS):
            loc = (url.findtext("s:loc", "", NS) or "").strip()
            if not loc.startswith(ORIGIN + "/"):
                continue
            mod = (url.findtext("s:lastmod", "", NS)
                   or url.findtext("n:news/n:publication_date", "", NS) or "").strip()
            found[loc] = max(found.get(loc, ""), mod)
    if not read:
        raise SystemExit("No sitemap could be read; nothing submitted.")
    return found


def main():
    dry = "--dry-run" in sys.argv
    now = pages()
    try:
        with open(STATE) as f:
            before = json.load(f)
    except (OSError, ValueError):
        before = None

    if before is None:
        print(f"First run: recorded {len(now)} pages, submitted nothing.")
        urls = []
    else:
        urls = sorted(u for u, m in now.items() if u not in before or (m and m != before.get(u)))

    if urls:
        urls = urls[:9999]
        print("Submitting:\n  " + "\n  ".join(urls))
        if not dry:
            body = json.dumps({"host": HOST, "key": KEY, "keyLocation": f"{ORIGIN}/{KEY}.txt",
                               "urlList": urls}).encode()
            req = urllib.request.Request("https://api.indexnow.org/indexnow", data=body,
                                         headers={"Content-Type": "application/json; charset=utf-8"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    print(f"IndexNow answered {resp.status}")
            except urllib.error.HTTPError as err:
                # 202 = accepted, key check pending; 403 = key file not reachable; 422 = URL/host mismatch.
                print(f"IndexNow answered {err.code}: {err.read()[:300]!r}")
                if err.code >= 500:
                    sys.exit(1)  # keep the old state so the same pages are tried again next time
    elif before is not None:
        print("No new or changed pages.")

    if not dry:
        # Keep pages that a sitemap briefly failed to list, so they are not resubmitted later.
        merged = dict(before or {})
        merged.update(now)
        with open(STATE, "w") as f:
            json.dump(merged, f, indent=0, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
