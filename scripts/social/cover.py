"""Designed cover (thumbnail) for every reel.

Spec: "cover": {"title": "Stop asking AI *vague* questions", "face": "wow", "move": "point", "badge": "AI TIP",
                "layout": "photo", "palette": "coral", "kicker": "30s", "bg_scene": 2}
*word* = highlighted. Key content stays inside the central 1080x1440 so the Instagram grid crop
(3:4) and TikTok overlays never cut it.

layout (so the profile grid doesn't look like one repeated tile):
  classic  dark backdrop, rays, big title, big Gadi (the original look)
  bold     solid palette colour, one huge kicker word/number, title under it, small Gadi
  photo    full-bleed still from the video's real footage or screen, title over a dark fade, small Gadi
  split    footage/screen on top, solid palette panel with the title below
  minimal  light background, dark title, accent bar, small Gadi
palette: navy, yellow, coral, mint, violet, cream.
When layout or palette is missing they rotate by date (and platform), so two days in a row never
match. photo/split need a background (reel.py passes a still of the first media scene, or
bg_scene); without one they fall back to bold.
"""
import math, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W, H = 1080, 1920
YELLOW, CYAN, BLUE, WHITE = (255, 216, 77), (86, 214, 255), (40, 92, 232), (255, 255, 255)


def _font(name, size):
    return ImageFont.truetype(os.path.join(ROOT, "scripts/fonts", name), size)


def _classic(cv, title, gadi, pal):
    img = Image.new("RGB", (W, H), pal["deep"])
    # radial glow + rays behind Gadi
    glow = Image.new("L", (W, H), 0)
    gd = ImageDraw.Draw(glow)
    gd.ellipse((-150, 900, W + 150, 2100), fill=170)
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    img = Image.composite(Image.new("RGB", (W, H), pal["glow"]), img, glow)
    rays = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rays)
    cx, cy = W // 2, 1330
    for i in range(18):
        a0 = math.radians(i * 20)
        a1 = a0 + math.radians(8)
        rd.polygon([(cx, cy), (cx + 1600 * math.cos(a0), cy + 1600 * math.sin(a0)), (cx + 1600 * math.cos(a1), cy + 1600 * math.sin(a1))], fill=(120, 170, 255, 22))
    img = img.convert("RGBA")
    img.alpha_composite(rays)
    # pixel squares (brand motif)
    d = ImageDraw.Draw(img)
    for i in range(40):
        x = (i * 137) % W
        y = 200 + (i * 263) % 1400
        s = 6 + (i % 4) * 4
        d.rectangle((x, y, x + s, y + s * 1.4), fill=(CYAN if i % 3 else BLUE) + (90,))
    # brand
    d.rounded_rectangle((70, 90, 128, 148), radius=14, fill=BLUE + (255,))
    d.text((99, 120), "G", font=_font("Inter-Black.otf", 40), fill=WHITE + (255,), anchor="mm")
    d.text((146, 120), "GADIMEL", font=_font("Inter-Black.otf", 38), fill=WHITE + (255,), anchor="lm")
    badge = cv.get("badge")
    if badge:
        bf = _font("Inter-Black.otf", 36)
        bw = d.textlength(badge, font=bf) + 56
        d.rounded_rectangle((W - 70 - bw, 88, W - 70, 152), radius=32, fill=YELLOW + (255,))
        d.text((W - 70 - bw / 2, 121), badge, font=bf, fill=(10, 16, 30, 255), anchor="mm")
    # title: up to 4 lines, *highlighted* words
    words = title.split()
    size = 150
    while size > 40:
        f = _font("Inter-Black.otf", size)
        lines, cur = [], []
        for w in words:
            test = " ".join(x.replace("*", "") for x in cur + [w]).upper()
            if cur and d.textlength(test, font=f) > W - 140:
                lines.append(cur)
                cur = []
            cur.append(w)
        lines.append(cur)
        if len(lines) <= 4 and all(d.textlength(" ".join(x.replace("*", "") for x in ln).upper(), font=f) + 24 <= W - 140 for ln in lines):
            break
        size -= 8
    y = 250
    for ln in lines:
        x = 70
        for w in ln:
            hl = "*" in w
            txt = w.replace("*", "").upper()
            tw = d.textlength(txt, font=f)
            if hl:
                d.rounded_rectangle((x - 12, y + 4, x + tw + 12, y + size * 1.02), radius=18, fill=pal["hl"] + (255,))
                d.text((x, y), txt, font=f, fill=pal["hl_fg"] + (255,))
            else:
                d.text((x, y), txt, font=f, fill=WHITE + (255,), stroke_width=7, stroke_fill=(0, 0, 0, 255))
            x += tw + d.textlength(" ", font=f)
        y += int(size * 1.08)
    # Gadi, big and expressive
    from gadi import shadow
    g, (ax, ay) = gadi.render(1.0, size=1.0, mouth=0.0, face=cv.get("face", "wow"), move=cv.get("move", "point"),
                              move_t=1.0, emote=cv.get("emote", "surprised"), emote_age=0.6)
    gx, gy = W // 2 - 40, 1720
    sh = shadow(420)
    img.alpha_composite(sh, (gx - 210, min(H - sh.height, gy + 10)))
    x0, y0 = gx - ax, gy - ay
    g = g.crop((max(0, -x0), max(0, -y0), min(g.width, W - x0), min(g.height, H - y0)))
    img.alpha_composite(g, (max(0, x0), max(0, y0)))
    return img


# ---------------------------------------------------------------- layouts beyond classic
LAYOUTS = ["classic", "bold", "photo", "split", "minimal"]
PALETTES = {   # bg = main surface, fg = title, hl/hl_fg = highlighted word box/text, deep/glow = classic backdrop
    "navy":   dict(bg=(10, 20, 48),   fg=WHITE,          hl=YELLOW,          hl_fg=(10, 16, 30), deep=(6, 12, 28),  glow=BLUE),
    "yellow": dict(bg=YELLOW,         fg=(12, 16, 30),   hl=(12, 16, 30),    hl_fg=YELLOW,       deep=(30, 22, 4),  glow=(200, 150, 20)),
    "coral":  dict(bg=(255, 94, 77),  fg=WHITE,          hl=(12, 16, 30),    hl_fg=WHITE,        deep=(40, 8, 10),  glow=(220, 70, 60)),
    "mint":   dict(bg=(24, 201, 150), fg=(6, 30, 24),    hl=WHITE,           hl_fg=(6, 30, 24),  deep=(4, 30, 26),  glow=(20, 160, 120)),
    "violet": dict(bg=(124, 58, 237), fg=WHITE,          hl=YELLOW,          hl_fg=(10, 16, 30), deep=(20, 8, 44),  glow=(124, 58, 237)),
    "cream":  dict(bg=(250, 246, 236), fg=(14, 20, 36),  hl=YELLOW,          hl_fg=(14, 20, 36), deep=(6, 12, 28),  glow=BLUE),
}
PALETTE_ORDER = ["navy", "coral", "mint", "violet", "yellow", "cream"]


def _day(spec):
    import datetime, re
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", spec.get("slug", ""))
    if m:
        return (datetime.date(*map(int, m.groups())) - datetime.date(2026, 1, 1)).days
    return sum(map(ord, spec.get("slug", "")))


def choose(spec, has_bg=False):
    """(layout, palette) for this spec: the spec's own choice, else a date/platform rotation."""
    cv = spec.get("cover") or {}
    day = _day(spec) + (2 if spec.get("platform") == "tiktok" else 0)
    layout = cv.get("layout")
    if layout not in LAYOUTS:
        order = ["photo", "bold", "split", "minimal", "classic"] if has_bg else ["bold", "minimal", "classic"]
        layout = order[day % len(order)]
    if layout in ("photo", "split") and not has_bg:
        layout = "bold"
    palette = cv.get("palette")
    if palette not in PALETTES:
        palette = PALETTE_ORDER[(day * 5 + (1 if spec.get("platform") == "tiktok" else 0)) % len(PALETTE_ORDER)]
    return layout, palette


def _fit(d, words, max_w, max_lines, size, fname="Inter-Black.otf", min_size=48, upper=True):
    while size > min_size:
        f = _font(fname, size)
        lines, cur = [], []
        for w in words:
            test = " ".join(x.replace("*", "") for x in cur + [w])
            test = test.upper() if upper else test
            if cur and d.textlength(test, font=f) > max_w:
                lines.append(cur)
                cur = []
            cur.append(w)
        lines.append(cur)
        ok = all(d.textlength((" ".join(x.replace("*", "") for x in ln)).upper() if upper else " ".join(x.replace("*", "") for x in ln), font=f) <= max_w for ln in lines)
        if len(lines) <= max_lines and ok:
            return f, size, lines
        size -= 6
    f = _font(fname, min_size)
    return f, min_size, [words]


def _title(d, words, x, y, max_w, max_lines, size, pal, fg=None, stroke=0, center=False, upper=True, fname="Inter-Black.otf"):
    """Draw a title with *highlighted* words; returns the bottom y."""
    f, size, lines = _fit(d, words, max_w - 50, max_lines, size, fname=fname, upper=upper)
    fg = fg or pal["fg"]
    for ln in lines:
        txts = [(w.replace("*", "").upper() if upper else w.replace("*", ""), "*" in w) for w in ln]
        lw = sum(d.textlength(t, font=f) for t, _ in txts) + d.textlength(" ", font=f) * (len(txts) - 1) + sum(24 for n, (_, h) in enumerate(txts) if h and n < len(txts) - 1) + sum(18 for n, (_, h) in enumerate(txts) if h and n)
        xx = x + (max_w - lw) / 2 if center else x
        for n, (t, hl) in enumerate(txts):
            tw = d.textlength(t, font=f)
            if hl and n:
                xx += 18   # room for the highlight box after the previous word
            if hl:
                d.rounded_rectangle((xx - 12, y + 4, xx + tw + 12, y + size * (1.02 if upper else 1.24)), radius=18, fill=pal["hl"] + (255,))
                d.text((xx, y), t, font=f, fill=pal["hl_fg"] + (255,))
            else:
                d.text((xx, y), t, font=f, fill=fg + (255,), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            xx += tw + d.textlength(" ", font=f) + (24 if hl else 0)
        y += int(size * (1.08 if upper else 1.3))
    return y


def _brand(d, fg, chip):
    d.rounded_rectangle((70, 90, 128, 148), radius=14, fill=chip + (255,))
    # a light chip (white on "mint", yellow on "violet") needs a dark "G", or the logo vanishes
    light = 0.299 * chip[0] + 0.587 * chip[1] + 0.114 * chip[2] > 170
    d.text((99, 120), "G", font=_font("Inter-Black.otf", 40), fill=((12, 16, 30) if light else WHITE) + (255,), anchor="mm")
    d.text((146, 120), "GADIMEL", font=_font("Inter-Black.otf", 38), fill=fg + (255,), anchor="lm")


def _badge(d, cv, pal):
    badge = cv.get("badge")
    if badge:
        bf = _font("Inter-Black.otf", 36)
        bw = d.textlength(badge, font=bf) + 56
        d.rounded_rectangle((W - 70 - bw, 88, W - 70, 152), radius=32, fill=pal["hl"] + (255,))
        d.text((W - 70 - bw / 2, 121), badge, font=bf, fill=pal["hl_fg"] + (255,), anchor="mm")


def _small_gadi(img, gadi, cv, x, ground, size=0.5):
    from gadi import shadow
    g, (ax, ay) = gadi.render(1.0, size=size, mouth=0.0, face=cv.get("face", "wow"), move=cv.get("move", "point"),
                              move_t=1.0, emote=cv.get("emote", "surprised"), emote_age=0.6)
    sh = shadow(int(420 * size))
    img.alpha_composite(sh, (x - sh.width // 2, min(H - sh.height, ground + 6)))
    x0, y0 = x - ax, ground - ay
    g = g.crop((max(0, -x0), max(0, -y0), min(g.width, W - x0), min(g.height, H - y0)))
    img.alpha_composite(g, (max(0, x0), max(0, y0)))


def _cover_crop(bg, w, h):
    r = max(w / bg.width, h / bg.height)
    im = bg.resize((max(w, int(bg.width * r + 1)), max(h, int(bg.height * r + 1))), Image.LANCZOS)
    x0, y0 = (im.width - w) // 2, max(0, (im.height - h) // 4)   # keep the top of a page/screenshot
    return im.crop((x0, y0, x0 + w, y0 + h))


def _kicker(cv, title):
    k = cv.get("kicker")
    if k:
        return str(k)
    hl = [w.replace("*", "") for w in title.split() if "*" in w]
    return (hl[0] if hl else title.split()[0].replace("*", ""))[:10]


def _bold(cv, title, gadi, pal):
    img = Image.new("RGBA", (W, H), pal["bg"] + (255,))
    d = ImageDraw.Draw(img)
    for i in range(14):   # big soft circles, brand motif without the dark rays
        cx, cy, r = (i * 211) % W, 260 + (i * 337) % 1400, 40 + (i % 5) * 30
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=tuple(min(255, c + 22) for c in pal["bg"]) + (255,))
    _brand(d, pal["fg"], pal["hl"] if pal["hl"] != pal["bg"] else BLUE)
    _badge(d, cv, pal)
    k = _kicker(cv, title).upper()
    size = 330
    f = _font("Anton-Regular.ttf", size)
    while d.textlength(k, font=f) > W - 140 and size > 120:
        size -= 20
        f = _font("Anton-Regular.ttf", size)
    d.text((W // 2, 230 + size // 2), k, font=f, fill=pal["fg"] + (255,), anchor="mm")
    _title(d, title.split(), 70, 270 + size, W - 140, 3, 84, pal, center=True)
    _small_gadi(img, gadi, cv, W // 2, 1730, size=1.0)
    return img


def _photo(cv, title, gadi, pal, bg):
    img = _cover_crop(bg.convert("RGB"), W, H).convert("RGBA")
    shade = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(shade)
    for y in range(H):   # dark fade top and bottom so the title and Gadi read on any footage
        a = max(0, (y - 560) / 700) * 225 if y > 560 else max(0, (260 - y) / 260) * 150
        sd.line((0, y, W, y), fill=int(min(225, a)))
    img = Image.composite(Image.new("RGBA", (W, H), (0, 0, 0, 255)), img, shade)
    d = ImageDraw.Draw(img)
    _brand(d, WHITE, pal["hl"] if pal["hl"] not in (WHITE,) else BLUE)
    _badge(d, cv, pal)
    d.rectangle((70, 780, 230, 796), fill=pal["hl"] + (255,))
    _title(d, title.split(), 70, 820, W - 140, 3, 112, pal, fg=WHITE, stroke=4)
    _small_gadi(img, gadi, cv, W // 2 + 170, 1810, size=0.9)
    return img


def _split(cv, title, gadi, pal, bg):
    """Footage as a framed card on a solid colour, the title under it, Gadi big in front."""
    img = Image.new("RGBA", (W, H), pal["bg"] + (255,))
    d = ImageDraw.Draw(img)
    for i in range(10):
        cx, cy, r = (i * 233) % W, 980 + (i * 191) % 900, 30 + (i % 4) * 26
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=tuple(min(255, c + 20) for c in pal["bg"]) + (255,))
    _brand(d, pal["fg"], pal["hl"] if pal["hl"] != pal["bg"] else BLUE)
    _badge(d, cv, pal)
    x0, y0, cw, ch = 70, 190, W - 140, 600
    shadow_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow_).rounded_rectangle((x0 + 10, y0 + 24, x0 + cw + 10, y0 + ch + 24), radius=44, fill=(0, 0, 0, 110))
    img.alpha_composite(shadow_.filter(ImageFilter.GaussianBlur(18)))
    card = _cover_crop(bg.convert("RGB"), cw, ch).convert("RGBA")
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=40, fill=255)
    img.paste(card, (x0, y0), mask)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((x0, y0, x0 + cw, y0 + ch), radius=40, outline=pal["hl"] + (255,), width=8)
    _title(d, title.split(), 70, 850, W - 140, 3, 100, pal)
    _small_gadi(img, gadi, cv, W // 2 + 160, 1820, size=0.9)
    return img


def _minimal(cv, title, gadi, pal):
    """Light paper, dark title, Gadi big in front of one colour disc."""
    paper = PALETTES["cream"]
    accent = pal["bg"] if pal["bg"] != paper["bg"] else BLUE
    img = Image.new("RGBA", (W, H), paper["bg"] + (255,))
    d = ImageDraw.Draw(img)
    d.ellipse((W // 2 - 430, 900, W // 2 + 430, 1760), fill=accent + (255,))
    _brand(d, paper["fg"], accent)
    hl_fg = WHITE if sum(accent) < 500 else (14, 20, 36)
    _badge(d, cv, dict(paper, hl=accent, hl_fg=hl_fg))
    y = _title(d, title.split(), 70, 330, W - 140, 4, 124, dict(paper, hl=accent, hl_fg=hl_fg))
    d.rectangle((70, y + 20, 270, y + 36), fill=accent + (255,))
    _small_gadi(img, gadi, cv, W // 2, 1700, size=1.0)
    return img


def make(spec, gadi, bg=None):
    """The cover image (RGBA 1080x1920). bg: optional PIL still from the video's footage or screen."""
    cv = dict(spec.get("cover") or {})
    title = cv.get("title") or " ".join(next((s.get("headline", []) for s in spec["scenes"] if s["kind"] == "hook"), [])) or spec["slug"]
    layout, palette = choose(spec, has_bg=bg is not None)
    pal = PALETTES[palette]
    if layout == "photo":
        return _photo(cv, title, gadi, pal, bg)
    if layout == "split":
        return _split(cv, title, gadi, pal, bg)
    if layout == "bold":
        return _bold(cv, title, gadi, pal)
    if layout == "minimal":
        return _minimal(cv, title, gadi, pal)
    return _classic(cv, title, gadi, pal)
