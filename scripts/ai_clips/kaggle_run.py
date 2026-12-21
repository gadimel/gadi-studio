"""Pushes the clips notebook to Kaggle, waits for it, and downloads its outputs.

usage: python kaggle_run.py BUILD_DIR OUTPUT_DIR [MAX_WAIT_MINUTES]

Needs KAGGLE_USERNAME and either KAGGLE_API_TOKEN (new Kaggle token) or KAGGLE_KEY (legacy key).
Exits non-zero if the notebook fails; its log is saved to OUTPUT_DIR/kaggle-log.txt.
"""
import json
import os
import sys
import time

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}


def status_name(resp):
    s = getattr(resp, "status", resp)
    return getattr(s, "name", str(s)).split(".")[-1].upper()


def main(build, out, max_wait_min=330):
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    with open(os.path.join(build, "kernel-metadata.json")) as f:
        kid = json.load(f)["id"]

    r = api.kernels_push(build, 11 * 3600, "NvidiaTeslaT4")
    if r is None or getattr(r, "error", None):
        raise SystemExit(f"push failed: {getattr(r, 'error', r)}")
    ver = getattr(r, "versionNumber", None) or getattr(r, "version_number", None)
    ref = f"{kid}/{ver}" if ver else kid
    print(f"pushed {ref}: {getattr(r, 'url', '')}", flush=True)

    t0, last = time.time(), None
    while True:
        time.sleep(60)
        try:
            st = status_name(api.kernels_status(ref))
        except Exception as e:                      # a short API hiccup should not kill a long run
            print("status error:", e, flush=True)
            st = None
        if st and st != last:
            print(f"{(time.time() - t0) / 60:.0f} min: {st}", flush=True)
            last = st
        if st in TERMINAL:
            break
        if time.time() - t0 > max_wait_min * 60:
            raise SystemExit(f"gave up after {max_wait_min} min (still {st}); the run may still finish "
                             "on Kaggle, and the next run's outputs replace it")

    os.makedirs(out, exist_ok=True)
    try:
        api.kernels_output(kid, out, force=True, quiet=True)
    except Exception as e:
        print("output download failed:", e)
    try:
        with open(os.path.join(out, "kaggle-log.txt"), "w") as f:
            f.write(api.kernels_logs(ref) or "")
    except Exception as e:
        print("log download failed:", e)
    if st != "COMPLETE":
        raise SystemExit(f"notebook ended with {st}; see kaggle-log.txt")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))
