"""Gadimel's own site images (uploads/...) live in the private website repository, not here.

site_file("uploads/news/x.jpg") returns a local path: the file in this repository if it exists,
otherwise a copy downloaded once from the public site https://gadimel.com/<path> into .site-cache/.
Only plain relative paths under uploads/ are accepted.
"""
import os
import posixpath
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = "https://gadimel.com"
CACHE = os.path.join(ROOT, ".site-cache")
UA = "GadiStudio/1.0 (https://gadimel.com; social video renderer)"


def site_file(rel):
    rel = rel.lstrip("/")
    norm = posixpath.normpath(rel)
    if norm != rel or norm.startswith("..") or "\\" in rel or not rel.startswith("uploads/"):
        raise ValueError("not a site file path: " + rel)
    local = os.path.join(ROOT, rel)
    if os.path.exists(local):
        return local
    cached = os.path.join(CACHE, rel)
    if not os.path.exists(cached):
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        req = urllib.request.Request(SITE + "/" + rel, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r, open(cached + ".part", "wb") as f:
            f.write(r.read())
        os.replace(cached + ".part", cached)
    return cached
