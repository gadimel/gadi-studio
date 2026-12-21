# Gadi Studio AI clips: runs inside a Kaggle notebook on the free "GPU T4 x2".
# build_notebook.py turns this file into clips.ipynb; every "# %%" line starts a new cell and the
# line `JOBS = []` below is replaced with the clip list from a prompts JSON file.
#
# Model: Wan 2.2 TI2V-5B (Wan-AI/Wan2.2-TI2V-5B-Diffusers, Apache-2.0, not gated).
# Plan for two 15 GB T4 cards:
#   1. The umT5 text encoder runs in fp32 split over both cards (fp16 T5 can overflow to NaN),
#      encodes every prompt once, then is freed.
#   2. The 5B video transformer (fp16) and the VAE (fp32, tiled) render each clip on cuda:0.
# Output: /kaggle/working/out/<name>.mp4 (silent) + manifest.json. Sound is added later on GitHub.

# %%
JOBS = []

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers>=0.35.0", "transformers>=4.50",
                "accelerate", "ftfy", "sentencepiece", "imageio", "imageio-ffmpeg"], check=True)

# %%
import gc, html, json, os, re, shutil, time
os.environ.setdefault("HF_HOME", "/tmp/hf")            # big models go to the larger scratch disk
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch

T0 = time.time()
MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)
NEG = ("blurry, low quality, low resolution, distorted, deformed, warped, glitch, jpeg artifacts, "
       "text, letters, watermark, logo, subtitles, static image, frozen frame, extra fingers, ugly face")
BUDGET_S = 10.5 * 3600                                 # Kaggle stops a session at 12 h

n_gpu = torch.cuda.device_count()
assert n_gpu >= 1, "No GPU: in the notebook settings choose Accelerator = GPU T4 x2."
for i in range(n_gpu):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GiB, sm{p.major}{p.minor}")
print(shutil.disk_usage("/tmp"))
BF16_OK = torch.cuda.get_device_capability(0)[0] >= 8      # T4 is sm75: no native bf16

manifest = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "clips": []}


def save_manifest():
    with open(f"{OUT}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)


def clean(text):
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except Exception:
        pass
    return re.sub(r"\s+", " ", html.unescape(html.unescape(text))).strip()

# %%
# 1) Text encoder: fp32 over both cards, every prompt (and the negative prompt) encoded once.
from transformers import AutoTokenizer, UMT5EncoderModel

MAX_LEN = 512
tok = AutoTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
mem = {i: "13GiB" for i in range(n_gpu)}
mem["cpu"] = "24GiB"
te = UMT5EncoderModel.from_pretrained(MODEL, subfolder="text_encoder", torch_dtype=torch.float32,
                                      device_map="auto", max_memory=mem).eval()


@torch.no_grad()
def encode(text):
    t = tok([clean(text)], padding="max_length", max_length=MAX_LEN, truncation=True,
            add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
    first = next(te.parameters()).device
    ids, mask = t.input_ids.to(first), t.attention_mask.to(first)
    n = int(mask.gt(0).sum())
    e = te(ids, mask).last_hidden_state[0, :n].float().cpu()
    e = torch.cat([e, e.new_zeros(MAX_LEN - n, e.size(1))])   # same padding as WanPipeline
    assert torch.isfinite(e).all(), "text encoder produced NaN"
    return e.unsqueeze(0)


neg_cache = {}
embeds = {}
for job in JOBS:
    neg = job.get("negative", NEG)
    if neg not in neg_cache:
        neg_cache[neg] = encode(neg)
    embeds[job["name"]] = (encode(job["prompt"]), neg_cache[neg])
print(f"encoded {len(embeds)} prompts in {time.time() - T0:.0f}s")
del te
gc.collect()
torch.cuda.empty_cache()

# %%
# 2) Video model on cuda:0.
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video


def load(dtype):
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    p = WanPipeline.from_pretrained(MODEL, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=dtype)
    p.to("cuda:0")
    for fn in ("enable_tiling", "enable_slicing"):
        try:
            getattr(p.vae, fn)()
        except Exception as e:
            print("vae", fn, "unavailable:", e)
    p.set_progress_bar_config(disable=False)
    return p


DTYPE = torch.bfloat16 if BF16_OK else torch.float16
pipe = load(DTYPE)
print(f"video model ready ({DTYPE}) at {time.time() - T0:.0f}s")


def render(job, dtype):
    pos, neg = embeds[job["name"]]
    w, h = int(job.get("width", 480)), int(job.get("height", 832))
    w, h = w - w % 32, h - h % 32                       # Wan 2.2 5B needs multiples of 32
    frames = int(job.get("frames", 81))
    frames = frames - (frames - 1) % 4                  # 4k + 1 frames
    g = torch.Generator("cuda:0").manual_seed(int(job.get("seed", 42)))
    out = pipe(prompt_embeds=pos.to("cuda:0", dtype), negative_prompt_embeds=neg.to("cuda:0", dtype),
               width=w, height=h, num_frames=frames, guidance_scale=float(job.get("guidance", 5.0)),
               num_inference_steps=int(job.get("steps", 30)), generator=g, output_type="np").frames[0]
    bad = float(np.isnan(out).mean())                   # fp16 overflow shows up as NaN or black frames
    out = np.nan_to_num(out)
    return out, (w, h, frames), bad > 0.01 or float(out.max()) < 0.02


for job in JOBS:
    name = re.sub(r"[^a-z0-9-]", "-", job["name"].lower())
    if time.time() - T0 > BUDGET_S:
        manifest["clips"].append({"name": name, "error": "skipped: out of session time"})
        save_manifest()
        continue
    t = time.time()
    rec = {"name": name, "prompt": job["prompt"], "fps": int(job.get("fps", 24)),
           "sound": job.get("sound"), "dtype": str(DTYPE)}
    try:
        frames, (w, h, n), broken = render(job, DTYPE)
        if broken and DTYPE == torch.float16:
            # Try once more in bf16 (slow on T4); later clips then stay in bf16.
            print(name, "came out NaN/black in fp16, retrying in bf16")
            del pipe
            gc.collect(); torch.cuda.empty_cache()
            DTYPE = torch.bfloat16
            pipe = load(DTYPE)
            frames, (w, h, n), broken = render(job, DTYPE)
            rec["dtype"] = str(DTYPE)
        if broken:
            raise RuntimeError("frames came out NaN or black")
        path = f"{OUT}/{name}.mp4"
        export_to_video(list(frames), path, fps=rec["fps"])
        rec.update(file=f"{name}.mp4", width=w, height=h, frames=n,
                   seconds=round(n / rec["fps"], 2), mean_brightness=round(float(frames.mean()), 3))
    except Exception as e:
        import traceback
        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
        gc.collect(); torch.cuda.empty_cache()
    rec["render_s"] = round(time.time() - t)
    print(json.dumps({k: v for k, v in rec.items() if k != "prompt"}))
    manifest["clips"].append(rec)
    save_manifest()

manifest["total_s"] = round(time.time() - T0)
save_manifest()
print("done in", manifest["total_s"], "s")
