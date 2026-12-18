#!/usr/bin/env python3
"""Render Gadimel social media posts from a JSON spec.

  python3 scripts/social-make.py spec.json OUT_DIR

spec = {
  "type": "reel" | "carousel",
  "slug": "2026-12-06-remote-job",
  # reel: list of scenes, each 2.5-4.5 s
  "scenes": [{"kind": "hook"|"text"|"list"|"cta", "title": "...", "body": "...",
              "items": ["..."], "image": "uploads/...jpg", "seconds": 3.5}],
  "bg": "uploads/...jpg",          # optional background art (reel)
  # carousel: list of slides
  "slides": [{"kind": "cover"|"story"|"tip"|"cta", "eyebrow": "...", "title": "...",
              "body": "...", "image": "uploads/...jpg", "n": "01"}]
}
Reels: 1080x1920 H.264 + an original generated ambient pad (no third-party music).
Carousels: 1080x1350 JPEG slides.
"""
import json, math, os, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BLUE = (40, 92, 232)
INK = (15, 30, 42)
INK2 = (23, 32, 38)
CREAM = (255, 248, 236)
MUTED = (170, 184, 196)
FONT_DIR = "/usr/share/fonts/opentype/inter/"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def font(weight, size):
    names = {"black": "Inter-Black.otf", "bold": "Inter-Bold.otf", "semi": "Inter-SemiBold.otf",
             "med": "Inter-Medium.otf", "reg": "Inter-Regular.otf"}
    for p in (os.path.join(ROOT, "scripts/fonts", names[weight]), FONT_DIR + names[weight],
              os.path.join(ROOT, "scripts/fonts/LiberationSans-Bold.ttf")):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    lines = []
    for para in text.split("\n"):
        words, cur = [], ""
        for w0 in para.split():
            if draw.textlength(w0, font=fnt) <= width:
                words.append(w0)
                continue
            piece = ""
            for ch in w0:
                if piece and draw.textlength(piece + ch, font=fnt) > width:
                    words.append(piece)
                    piece = ch
                else:
                    piece += ch
            words.append(piece)
        for w in words:
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=fnt) <= width:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def text_block(draw, xy, text, fnt, width, fill, spacing=1.18, align="left", alpha=255):
    x, y = xy
    lh = int(fnt.size * spacing)
    for line in wrap(draw, text, fnt, width):
        lx = x if align == "left" else x + (width - draw.textlength(line, font=fnt)) / 2
        draw.text((lx, y), line, font=fnt, fill=fill + (alpha,))
        y += lh
    return y


def fit_font(draw, text, weight, size, width, max_lines):
    while size > 30:
        f = font(weight, size)
        if len(wrap(draw, text, f, width)) <= max_lines:
            return f
        size -= 4
    return font(weight, size)


def cover_crop(img, w, h):
    iw, ih = img.size
    s = max(w / iw, h / ih)
    img = img.resize((max(w, int(iw * s + 1)), max(h, int(ih * s + 1))), Image.LANCZOS)
    l, t = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((l, t, l + w, t + h))


def load(path):
    if os.path.isabs(path) and os.path.exists(path):
        p = path
    else:
        from sitefiles import site_file
        p = site_file(path)
    return Image.open(p).convert("RGB")


def gradient(w, h, top, bottom):
    g = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / (h - 1)
        g.putpixel((0, y), tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    return g.resize((w, h))


def brand_mark(draw, x, y, size=34, fill=CREAM):
    draw.rounded_rectangle((x, y, x + size, y + size), radius=size // 4, fill=BLUE + (255,))
    f = font("black", int(size * 0.62))
    draw.text((x + size / 2, y + size / 2 + 1), "G", font=f, fill=CREAM + (255,), anchor="mm")
    draw.text((x + size + 14, y + size / 2 + 1), "GADIMEL", font=font("bold", int(size * 0.66)),
              fill=fill + (255,), anchor="lm")


def ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


# ---------------------------------------------------------------- reels
W, H, FPS = 1080, 1920, 30
PAD = 96


def reel_background(spec):
    base = gradient(W, H, (18, 34, 52), (8, 14, 22))
    if spec.get("bg"):
        art = cover_crop(load(spec["bg"]), int(W * 1.12), int(H * 1.12))
        art = art.filter(ImageFilter.GaussianBlur(3))
        return base, art
    return base, None


def render_reel_frame(spec, base, art, scene, local_t, scene_len, global_t, total):
    frame = base.copy()
    if art is not None:
        z = 1.0 + 0.06 * (global_t / total)
        aw, ah = int(W * z), int(H * z)
        a = art.resize((aw, ah), Image.BILINEAR).crop(((aw - W) // 2, (ah - H) // 2, (aw - W) // 2 + W, (ah - H) // 2 + H))
        frame = Image.blend(frame, a, 0.42)
        shade = gradient(W, H, (8, 16, 26), (6, 10, 16))
        frame = Image.blend(frame, shade, 0.45)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    brand_mark(d, PAD, 150, 46)
    # progress bar
    d.rounded_rectangle((PAD, H - 190, W - PAD, H - 182), radius=4, fill=(255, 255, 255, 50))
    d.rounded_rectangle((PAD, H - 190, PAD + int((W - 2 * PAD) * global_t / total), H - 182), radius=4, fill=BLUE + (255,))
    d.text((PAD, H - 160), "gadimel.com", font=font("semi", 34), fill=MUTED + (255,))

    a_in = ease(local_t / 0.45)
    a_out = 1 - ease((local_t - (scene_len - 0.3)) / 0.3) if scene is not spec["scenes"][-1] else 1
    alpha = int(255 * a_in * a_out)
    dy = int(60 * (1 - a_in))
    kind = scene.get("kind", "text")
    tw = W - 2 * PAD

    if kind in ("hook", "text"):
        size = 104 if kind == "hook" else 84
        f = fit_font(d, scene["title"], "black", size, tw, 6)
        lines = wrap(d, scene["title"], f, tw)
        block_h = len(lines) * int(f.size * 1.12)
        bf = font("med", 46)
        body_lines = wrap(d, scene.get("body", ""), bf, tw) if scene.get("body") else []
        block_h += (40 + len(body_lines) * int(46 * 1.35)) if body_lines else 0
        y = (H - block_h) // 2 + dy - 40
        if scene.get("eyebrow"):
            d.text((PAD, y - 90), scene["eyebrow"].upper(), font=font("bold", 36), fill=BLUE[:3] + (alpha,))
        y = text_block(d, (PAD, y), scene["title"], f, tw, CREAM, 1.12, alpha=alpha)
        if body_lines:
            d.rounded_rectangle((PAD, y + 12, PAD + 120, y + 20), radius=4, fill=BLUE + (alpha,))
            text_block(d, (PAD, y + 50), scene["body"], bf, tw, (205, 214, 222), 1.35, alpha=alpha)
    elif kind == "list":
        f = fit_font(d, scene["title"], "black", 78, tw, 3)
        y = 470 + dy
        y = text_block(d, (PAD, y), scene["title"], f, tw, CREAM, 1.12, alpha=alpha) + 60
        items = scene["items"]
        step = (scene_len - 0.9) / max(1, len(items))
        for i, it in enumerate(items):
            ia = ease((local_t - 0.35 - i * step) / 0.35)
            if ia <= 0:
                continue
            ia_alpha = int(255 * ia * a_out)
            x = PAD + int(40 * (1 - ia))
            d.ellipse((x, y + 6, x + 64, y + 70), fill=BLUE + (ia_alpha,))
            d.text((x + 32, y + 38), str(i + 1), font=font("black", 36), fill=CREAM + (ia_alpha,), anchor="mm")
            y = text_block(d, (x + 96, y + 4), it, font("semi", 50), tw - 96, CREAM, 1.25, alpha=ia_alpha) + 48
    elif kind == "cta":
        y = 330 + dy
        if scene.get("image"):
            cov = load(scene["image"])
            ch = 900
            cw = int(cov.width * ch / cov.height)
            cov = cov.resize((cw, ch), Image.LANCZOS)
            sc = 0.92 + 0.08 * a_in
            cov = cov.resize((int(cw * sc), int(ch * sc)), Image.LANCZOS)
            sh = Image.new("RGBA", (cov.width + 80, cov.height + 80), (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle((40, 50, cov.width + 40, cov.height + 50), radius=20, fill=(0, 0, 0, int(150 * a_in)))
            sh = sh.filter(ImageFilter.GaussianBlur(22))
            cx = (W - cov.width) // 2
            layer.alpha_composite(sh, (cx - 40, y - 40))
            m = Image.new("L", cov.size, 0)
            ImageDraw.Draw(m).rounded_rectangle((0, 0, cov.width, cov.height), radius=16, fill=alpha)
            layer.paste(cov, (cx, y), m)
            y += ch + 70
        f = fit_font(d, scene["title"], "black", 76, tw, 2)
        y = text_block(d, (PAD, y), scene["title"], f, tw, CREAM, 1.1, align="center", alpha=alpha) + 24
        if scene.get("body"):
            bw = d.textlength(scene["body"], font=font("bold", 44)) + 90
            bx = (W - bw) / 2
            d.rounded_rectangle((bx, y, bx + bw, y + 92), radius=46, fill=BLUE + (alpha,))
            d.text((W / 2, y + 47), scene["body"], font=font("bold", 44), fill=CREAM + (alpha,), anchor="mm")
    frame = frame.convert("RGBA")
    frame.alpha_composite(layer)
    return frame.convert("RGB")


def write_pad(path, total, sr=44100):
    import wave
    import numpy as np
    t = np.arange(int(total * sr)) / sr
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (130.81, 196.0, 261.63), (196.0, 246.94, 293.66)]
    seg = total / len(chords)
    out = np.zeros_like(t)
    for ci, ch in enumerate(chords):
        a, b = ci * seg - 0.6, (ci + 1) * seg + 0.6
        m = (t >= a) & (t < b)
        env = np.zeros_like(t)
        env[m] = np.sin(np.pi * (t[m] - a) / (b - a)) ** 2
        for fr in ch:
            out += env * (0.09 * np.sin(2 * np.pi * fr * t) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t))
                          + 0.025 * np.sin(2 * np.pi * fr * 2 * t))
    d = int(0.09 * sr)
    out[d:] += 0.25 * out[:-d]
    fade = np.minimum(1, np.minimum(t / 1.0, (total - t) / 1.2))
    out *= np.clip(fade, 0, 1)
    out = out / max(1e-9, np.abs(out).max()) * 0.32
    pcm = (out * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


def make_reel(spec, out_dir):
    base, art = reel_background(spec)
    scenes = spec["scenes"]
    total = sum(s.get("seconds", 3.5) for s in scenes)
    tmp = tempfile.mkdtemp()
    n = int(total * FPS)
    starts, acc = [], 0.0
    for s in scenes:
        starts.append(acc)
        acc += s.get("seconds", 3.5)
    for i in range(n):
        t = i / FPS
        k = max(j for j in range(len(scenes)) if starts[j] <= t)
        sc = scenes[k]
        img = render_reel_frame(spec, base, art, sc, t - starts[k], sc.get("seconds", 3.5), t, total)
        img.save(os.path.join(tmp, f"f{i:05d}.jpg"), quality=92)
    # Original ambient pad (Am-F-C-G sine chords), synthesised here: no third-party music.
    wav = os.path.join(tmp, "pad.wav")
    write_pad(wav, total)
    out = os.path.join(out_dir, spec["slug"] + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%05d.jpg"),
                    "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out], check=True)
    thumb = os.path.join(out_dir, spec["slug"] + "-thumb.jpg")
    render_reel_frame(spec, base, art, scenes[0], 1.0, scenes[0].get("seconds", 3.5), 1.0, total).save(thumb, quality=88)
    return [out, thumb]


# ---------------------------------------------------------------- carousels
CW, CH = 1080, 1350
CP = 84


def slide_frame(i, n, dark=True):
    img = gradient(CW, CH, (18, 34, 52), (8, 14, 22)) if dark else Image.new("RGB", (CW, CH), CREAM)
    img = img.convert("RGBA")
    d = ImageDraw.Draw(img)
    fg = CREAM if dark else INK
    brand_mark(d, CP, 70, 40, fg)
    d.text((CW - CP, 90), f"{i}/{n}", font=font("semi", 32), fill=(MUTED if dark else (91, 103, 112)) + (255,), anchor="rm")
    return img, d, fg


def make_carousel(spec, out_dir):
    slides = spec["slides"]
    n = len(slides)
    outs = []
    tw = CW - 2 * CP
    for i, s in enumerate(slides, 1):
        kind = s.get("kind", "tip")
        if kind == "story" and s.get("image"):
            img, d, fg = slide_frame(i, n, dark=False)
            photo = cover_crop(load(s["image"]), tw, 610)
            m = Image.new("L", photo.size, 0)
            ImageDraw.Draw(m).rounded_rectangle((0, 0, tw, 610), radius=28, fill=255)
            img.paste(photo, (CP, 160), m)
            y = 820
            if s.get("eyebrow"):
                d.text((CP, y), s["eyebrow"].upper(), font=font("bold", 30), fill=BLUE + (255,))
                y += 56
            f = fit_font(d, s["title"], "black", 58, tw, 3)
            y = text_block(d, (CP, y), s["title"], f, tw, INK, 1.12) + 22
            text_block(d, (CP, y), s.get("body", ""), fit_font(d, s.get("body", ""), "reg", 36, tw, 4), tw, (60, 72, 82), 1.38)
        elif kind == "cover":
            img, d, fg = slide_frame(i, n)
            if s.get("image"):
                art = cover_crop(load(s["image"]), CW, CH).convert("RGBA")
                art.putalpha(70)
                img.alpha_composite(art)
                d = ImageDraw.Draw(img)
                brand_mark(d, CP, 70, 40, CREAM)
                d.text((CW - CP, 90), f"{i}/{n}", font=font("semi", 32), fill=MUTED + (255,), anchor="rm")
            y = 420
            if s.get("eyebrow"):
                d.rounded_rectangle((CP, y, CP + d.textlength(s["eyebrow"].upper(), font=font("bold", 30)) + 48, y + 60), radius=30, fill=BLUE + (255,))
                d.text((CP + 24, y + 31), s["eyebrow"].upper(), font=font("bold", 30), fill=CREAM + (255,), anchor="lm")
                y += 110
            f = fit_font(d, s["title"], "black", 112, tw, 4)
            y = text_block(d, (CP, y), s["title"], f, tw, CREAM, 1.06) + 30
            if s.get("body"):
                text_block(d, (CP, y), s["body"], font("med", 40), tw, (205, 214, 222), 1.35)
            d.text((CP, CH - 110), "Swipe  →", font=font("bold", 38), fill=CREAM + (255,))
        elif kind == "cta":
            img, d, fg = slide_frame(i, n)
            y = 380
            f = fit_font(d, s["title"], "black", 92, tw, 4)
            y = text_block(d, (CP, y), s["title"], f, tw, CREAM, 1.08) + 40
            if s.get("body"):
                y = text_block(d, (CP, y), s["body"], font("med", 40), tw, (205, 214, 222), 1.35) + 50
            btn = s.get("button", "Link in bio")
            bw = d.textlength(btn, font=font("bold", 42)) + 96
            d.rounded_rectangle((CP, y, CP + bw, y + 96), radius=48, fill=BLUE + (255,))
            d.text((CP + bw / 2, y + 49), btn, font=font("bold", 42), fill=CREAM + (255,), anchor="mm")
            d.text((CP, CH - 110), "Save this post for later", font=font("semi", 34), fill=MUTED + (255,))
        else:  # tip
            img, d, fg = slide_frame(i, n, dark=False)
            y = 300
            d.text((CP, y), s.get("n", f"{i-1:02d}"), font=font("black", 150), fill=BLUE + (255,))
            y += 210
            f = fit_font(d, s["title"], "black", 76, tw, 4)
            y = text_block(d, (CP, y), s["title"], f, tw, INK, 1.1) + 34
            text_block(d, (CP, y), s.get("body", ""), fit_font(d, s.get("body", ""), "reg", 40, tw, 7), tw, (60, 72, 82), 1.4)
        p = os.path.join(out_dir, f"{spec['slug']}-{i:02d}.jpg")
        img.convert("RGB").save(p, quality=90, optimize=True, progressive=True)
        outs.append(p)
    return outs


def main():
    spec = json.load(open(sys.argv[1]))
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    files = make_reel(spec, out_dir) if spec["type"] == "reel" else make_carousel(spec, out_dir)
    print("\n".join(files))


if __name__ == "__main__":
    main()
