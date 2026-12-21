"""Builds the Kaggle notebook folder for one batch of AI clips.

usage: python build_notebook.py PROMPTS.json OUT_DIR KAGGLE_USERNAME

PROMPTS.json is {"jobs": [{"name", "prompt", optional "width", "height", "frames", "steps",
"guidance", "seed", "fps", "negative", "sound"}]}. OUT_DIR gets clips.ipynb and kernel-metadata.json,
ready for `kaggle kernels push -p OUT_DIR`.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SLUG = "gadi-studio-clips"
MAX_JOBS = 12


def load_jobs(path):
    with open(path) as f:
        data = json.load(f)
    jobs = data["jobs"] if isinstance(data, dict) else data
    if not jobs or len(jobs) > MAX_JOBS:
        raise SystemExit(f"need 1..{MAX_JOBS} jobs, got {len(jobs)}")
    seen = set()
    for j in jobs:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", j.get("name", "")):
            raise SystemExit(f"bad clip name {j.get('name')!r}: use a-z, 0-9 and -")
        if j["name"] in seen:
            raise SystemExit(f"duplicate clip name {j['name']}")
        seen.add(j["name"])
        if not 10 <= len(j.get("prompt", "")) <= 2000:
            raise SystemExit(f"{j['name']}: prompt must be 10-2000 characters")
        if int(j.get("frames", 81)) > 121 or int(j.get("steps", 30)) > 50:
            raise SystemExit(f"{j['name']}: at most 121 frames and 50 steps")
    return jobs


def cells(code):
    out = []
    for block in re.split(r"^# %%[^\n]*\n", code, flags=re.M):
        block = block.strip("\n")
        if block:
            out.append({"cell_type": "code", "id": f"cell-{len(out)}", "execution_count": None,
                        "metadata": {}, "outputs": [],
                        "source": block.splitlines(keepends=True)})
    return out


def build(prompts, out_dir, user):
    jobs = load_jobs(prompts)
    with open(os.path.join(HERE, "notebook_code.py")) as f:
        code = f.read()
    marker = "\nJOBS = []\n"
    assert code.count(marker) == 1
    code = code.replace(marker, "\nJOBS = " + json.dumps(jobs, indent=1, ensure_ascii=False) + "\n")
    nb = {"cells": cells(code), "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                            "language": "python"},
                                             "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "clips.ipynb"), "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "clips.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{len(jobs)} clips -> {out_dir} ({meta['id']})")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    build(*sys.argv[1:])
