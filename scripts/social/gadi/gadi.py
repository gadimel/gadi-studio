"""Gadi: Gadimel's hero character. One renderer for every video, cover and sheet.

    from gadi import Gadi
    g = Gadi()                       # reads character.json next to this file
    img, anchor = g.render(t, size=1.0, mouth=0.4, face="happy", move="wave", move_t=0.3)
    # anchor = (x, y) inside img of the point under the thruster (place it on the "ground")

Everything that defines how Gadi looks lives here and in character.json, so he stays the same
in every video.
"""
import json, math, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SS = 2                      # supersampling for smooth edges
UW, UH = 800, 1000          # design space (units)
NECK = (400, 372)


def _c(rgb, a=255):
    return tuple(rgb) + (a,)


def _lerp(a, b, t):
    return a + (b - a) * t


def _ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


class Gadi:
    def __init__(self, path=os.path.join(HERE, "character.json")):
        self.c = json.load(open(path))
        p = self.c["palette"]
        self.BODY, self.BL, self.BD = p["body"], p["body_light"], p["body_dark"]
        self.METAL, self.VISOR, self.LED = p["metal"], p["visor"], p["led"]
        self.WARM, self.ALERT, self.HAPPY, self.THR = p["led_warm"], p["led_alert"], p["led_happy"], p["thruster"]

    # ------------------------------------------------------------ pose
    def pose(self, move, mt, t):
        """Arm angles (deg from straight down, + = outward/up), elbow bend, head tilt, body offsets."""
        sway = math.sin(t * 2.1) * 4
        P = dict(l=(18 + sway, 12), r=(18 - sway, 12), tilt=math.sin(t * 1.3) * 2.5, dy=0.0, dx=0.0, lean=0.0,
                 thrust=0.6, eyes_up=0.0, spin=0.0, confetti=0.0, hand_l="open", hand_r="open")
        k = _ease(mt / 0.25)  # blend in
        if move == "wave":
            P["r"] = (_lerp(P["r"][0], 150, k), _lerp(12, 35 + 28 * math.sin(t * 13), k))
            P["tilt"] += 6 * k
        elif move == "point":
            P["r"] = (_lerp(P["r"][0], 98, k), _lerp(12, -8, k))
            P["hand_r"] = "point"
            P["tilt"] += 4 * k
        elif move == "shrug":
            P["l"] = (_lerp(P["l"][0], 55, k), _lerp(12, 105, k))
            P["r"] = (_lerp(P["r"][0], 55, k), _lerp(12, 105, k))
            P["tilt"] -= 9 * k
        elif move == "think":
            P["r"] = (_lerp(P["r"][0], 150, k), _lerp(12, 14, k))   # scratches the side of his head
            P["tilt"] += 10 * k
            P["eyes_up"] = k
        elif move == "celebrate":
            w = math.sin(t * 14) * 10
            P["l"] = (_lerp(P["l"][0], 160 + w, k), _lerp(12, 15, k))
            P["r"] = (_lerp(P["r"][0], 160 - w, k), _lerp(12, 15, k))
            P["dy"] = -abs(math.sin(t * 7)) * 18 * k
            P["thrust"] = 1.0
            P["confetti"] = min(1.0, mt / 1.2)
        elif move == "thumbs":
            P["r"] = (_lerp(P["r"][0], 70, k), _lerp(12, 70, k))
            P["hand_r"] = "thumb"
            P["tilt"] -= 5 * k
        elif move == "lean":
            P["l"] = (_lerp(P["l"][0], 140, k), _lerp(12, 60, k))    # hand by his face
            P["lean"] = 0.08 * k
            P["tilt"] += 7 * k
        elif move == "jolt":
            j = max(0.0, 1 - mt / 0.35)
            P["dy"] = -40 * math.sin(min(1, mt / 0.35) * math.pi)
            P["l"] = (40 + 30 * j, 20)
            P["r"] = (40 + 30 * j, 20)
            P["thrust"] = 1.0
        elif move == "spin":
            P["spin"] = min(1.0, mt / 0.8)
            P["thrust"] = 1.0
        return P

    # ------------------------------------------------------------ drawing helpers
    def _limb(self, d, k, x0, y0, a1, a2, side, hand):
        L1, L2, W = 88, 82, 34
        r1 = math.radians(a1)
        ex, ey = x0 + side * L1 * math.sin(r1), y0 + L1 * math.cos(r1)
        r2 = math.radians(a1 + a2)
        hx, hy = ex + side * L2 * math.sin(r2), ey + L2 * math.cos(r2)
        for (ax, ay, bx, by, col) in ((x0, y0, ex, ey, self.BD), (ex, ey, hx, hy, self.BODY)):
            d.line((ax * k, ay * k, bx * k, by * k), fill=_c(col), width=int(W * k))
            for (cx, cy) in ((ax, ay), (bx, by)):
                d.ellipse(((cx - W / 2) * k, (cy - W / 2) * k, (cx + W / 2) * k, (cy + W / 2) * k), fill=_c(col))
        # elbow joint
        d.ellipse(((ex - 15) * k, (ey - 15) * k, (ex + 15) * k, (ey + 15) * k), fill=_c(self.METAL))
        # hand (mitten + thumb), metal
        R = 27
        d.ellipse(((hx - R) * k, (hy - R) * k, (hx + R) * k, (hy + R) * k), fill=_c(self.METAL), outline=_c((160, 176, 205)), width=int(3 * k))
        if hand == "point":
            fx, fy = hx + side * 36 * math.sin(r2), hy + 36 * math.cos(r2)
            d.line((hx * k, hy * k, fx * k, fy * k), fill=_c(self.METAL), width=int(16 * k))
            d.ellipse(((fx - 8) * k, (fy - 8) * k, (fx + 8) * k, (fy + 8) * k), fill=_c(self.METAL))
        elif hand == "thumb":
            d.rounded_rectangle(((hx - 8) * k, (hy - 58) * k, (hx + 8) * k, (hy - 14) * k), radius=int(8 * k), fill=_c(self.METAL))
        else:
            tx, ty = hx - side * 22, hy - 14
            d.ellipse(((tx - 10) * k, (ty - 10) * k, (tx + 10) * k, (ty + 10) * k), fill=_c(self.METAL))
        # shoulder ball
        d.ellipse(((x0 - 24) * k, (y0 - 24) * k, (x0 + 24) * k, (y0 + 24) * k), fill=_c(self.METAL), outline=_c((160, 176, 205)), width=int(3 * k))

    def _emblem(self, d, k, cx, cy, glow):
        """Chest core: hexagon plate with the Gadimel 'G' as a pixel ring (brand motif)."""
        R = 62
        hexp = [((cx + R * math.cos(math.radians(60 * i + 30))) * k, (cy + R * math.sin(math.radians(60 * i + 30))) * k) for i in range(6)]
        d.polygon(hexp, fill=_c(self.VISOR), outline=_c((60, 90, 150)), width=int(4 * k))
        led = self.LED
        a = int(140 + 115 * glow)
        # arc of pixel squares (G ring, open at upper right)
        for i in range(17):
            ang = math.radians(-40 - i * 17.5)
            r = 36
            px, py = cx + r * math.cos(ang), cy + r * math.sin(ang)
            sz = 7.5 - (i % 3) * 1.2
            d.rounded_rectangle(((px - sz) * k, (py - sz) * k, (px + sz) * k, (py + sz) * k), radius=int(2 * k), fill=_c(led, a))
        # crossbar of the G
        d.rounded_rectangle(((cx + 2) * k, (cy - 6) * k, (cx + 40) * k, (cy + 7) * k), radius=int(3 * k), fill=_c(led, a))
        d.rounded_rectangle(((cx + 28) * k, (cy - 6) * k, (cx + 40) * k, (cy + 26) * k), radius=int(3 * k), fill=_c(led, a))
        # trailing data pixels (left)
        for j, (ox, oy) in enumerate(((-56, -20), (-66, 4), (-58, 26))):
            s = 4.5
            d.rectangle(((cx + ox - s) * k, (cy + oy - s) * k, (cx + ox + s) * k, (cy + oy + s) * k), fill=_c(led, int(a * (0.8 - j * 0.2))))

    # ------------------------------------------------------------ head
    def _head(self, t, k, face, mouth, P, emote, emote_age, look):
        img = Image.new("RGBA", (int(UW * k), int(UH * k)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        glow_l = Image.new("RGBA", img.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(glow_l)
        led = {"happy": self.HAPPY, "wow": self.LED, "serious": self.LED, "wink": self.LED}.get(face, self.LED)
        bulb = {"wow": self.HAPPY, "happy": self.WARM, "serious": self.ALERT, "think": self.HAPPY}.get(face, self.LED)
        # antenna
        ax = 400 + 8 * math.sin(t * 3)
        d.line((400 * k, 120 * k, ax * k, 62 * k), fill=_c(self.METAL), width=int(9 * k))
        pulse = 0.6 + 0.4 * math.sin(t * (9 if face == "think" else 5))
        g.ellipse(((ax - 26) * k, (48 - 26) * k, (ax + 26) * k, (48 + 26) * k), fill=_c(bulb, int(200 * pulse)))
        d.ellipse(((ax - 15) * k, (48 - 15) * k, (ax + 15) * k, (48 + 15) * k), fill=_c(bulb))
        d.ellipse(((ax - 6) * k, (41 - 5) * k, (ax + 2) * k, (41 + 3) * k), fill=(255, 255, 255, 200))
        # ears: discs with rings
        for side in (-1, 1):
            ex = 400 + side * 192
            d.ellipse(((ex - 38) * k, 190 * k, (ex + 38) * k, 290 * k), fill=_c(self.BD))
            d.ellipse(((ex - 24) * k, 206 * k, (ex + 24) * k, 274 * k), fill=_c(self.METAL))
            g.ellipse(((ex - 10) * k, 228 * k, (ex + 10) * k, 252 * k), fill=_c(self.LED, int(200 * pulse)))
        # head shell
        d.rounded_rectangle((215 * k, 110 * k, 585 * k, 372 * k), radius=int(96 * k), fill=_c(self.BODY))
        d.rounded_rectangle((240 * k, 118 * k, 560 * k, 170 * k), radius=int(40 * k), fill=_c(self.BL))
        d.line((300 * k, 175 * k, 500 * k, 175 * k), fill=_c(self.BD), width=int(4 * k))
        for rx in (262, 538):
            d.ellipse(((rx - 7) * k, (150 - 7) * k, (rx + 7) * k, (150 + 7) * k), fill=_c(self.METAL))
        # visor
        d.rounded_rectangle((246 * k, 186 * k, 554 * k, 346 * k), radius=int(70 * k), fill=_c(self.VISOR))
        d.polygon([(470 * k, 196 * k), (520 * k, 196 * k), (440 * k, 336 * k), (400 * k, 336 * k)], fill=(255, 255, 255, 14))
        # eyes
        ey = 252 - 14 * P.get("eyes_up", 0)
        lx = look * 14
        blink = (t % 3.4) < 0.11 and face not in ("wow",)
        for side in (-1, 1):
            x = 400 + side * 66 + lx
            if face == "happy":
                g.arc(((x - 34) * k, (ey - 22) * k, (x + 34) * k, (ey + 36) * k), 200, 340, fill=_c(led), width=int(14 * k))
            elif face == "wink" and side == 1:
                g.arc(((x - 34) * k, (ey - 22) * k, (x + 34) * k, (ey + 36) * k), 200, 340, fill=_c(led), width=int(14 * k))
            elif face == "wow":
                g.ellipse(((x - 34) * k, (ey - 38) * k, (x + 34) * k, (ey + 30) * k), outline=_c(led), width=int(11 * k))
                g.ellipse(((x - 13) * k, (ey - 17) * k, (x + 13) * k, (ey + 9) * k), fill=_c(led))
            elif face == "serious":
                g.rounded_rectangle(((x - 26) * k, (ey - 12) * k, (x + 26) * k, (ey + 16) * k), radius=int(12 * k), fill=_c(led))
            else:
                h = 6 if blink else 36
                g.rounded_rectangle(((x - 22) * k, (ey - h) * k, (x + 22) * k, (ey + h * 0.6) * k), radius=int(16 * k), fill=_c(led))
            # brows
            if face in ("serious",):
                g.line(((x - 34) * k, (ey - 38 + side * 7) * k, (x + 34) * k, (ey - 38 - side * 7) * k), fill=_c(led), width=int(9 * k))
            elif face in ("wow", "happy", "think"):
                g.arc(((x - 34) * k, (ey - 66) * k, (x + 34) * k, (ey - 34) * k), 200, 340, fill=_c(led, 200), width=int(7 * k))
        # cheeks
        if face in ("happy", "wink") or emote == "warm":
            for side in (-1, 1):
                cx = 400 + side * 120
                g.rounded_rectangle(((cx - 22) * k, 292 * k, (cx + 22) * k, 302 * k), radius=int(5 * k), fill=_c(self.WARM, 220))
        # mouth: equaliser bars (signature)
        my = 312
        if mouth > 0.06:
            for i, off in enumerate((-36, -18, 0, 18, 36)):
                h = (6 + mouth * 30 * (0.55 + 0.45 * abs(math.sin(t * 23 + i * 1.7)))) * (1.0 if i in (1, 2, 3) else 0.6)
                g.rounded_rectangle(((400 + off - 6) * k, (my - h) * k, (400 + off + 6) * k, (my + h) * k), radius=int(5 * k), fill=_c(led))
        elif face in ("happy", "wink", "wow"):
            g.arc(((400 - 40) * k, (my - 34) * k, (400 + 40) * k, (my + 10) * k), 20, 160, fill=_c(led), width=int(10 * k))
        else:
            g.rounded_rectangle(((400 - 28) * k, (my - 4) * k, (400 + 28) * k, (my + 4) * k), radius=int(4 * k), fill=_c(led))
        # emote bubble
        if emote and emote_age < 1.4:
            p = min(1.0, emote_age / 0.2) * (1 if emote_age < 1.1 else max(0.0, 1 - (emote_age - 1.1) / 0.3))
            bx, by, r = 640, 120 - 18 * emote_age, 50 * p
            if r > 2:
                d.ellipse(((bx - r) * k, (by - r) * k, (bx + r) * k, (by + r) * k), fill=(255, 255, 255, 240))
                sym = {"surprised": "!", "excited": "!!", "firm": "!", "warm": "♥", "playful": "★", "whisper": "…", "thinking": "?"}.get(emote, "")
                fp = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
                f = ImageFont.truetype(fp, max(6, int(54 * p * k))) if os.path.exists(fp) else ImageFont.load_default()
                col = self.ALERT if emote in ("surprised", "firm") else (self.WARM if emote == "warm" else self.BODY)
                d.text((bx * k, (by + 2) * k), sym, font=f, fill=_c(col), anchor="mm")
        blur = glow_l.filter(ImageFilter.GaussianBlur(12 * k))
        img.alpha_composite(blur)
        img.alpha_composite(glow_l)
        return img

    # ------------------------------------------------------------ public
    def render(self, t, size=1.0, mouth=0.0, face="talk", move="idle", move_t=0.0, emote=None, emote_age=9.0,
               look=0.0, core_glow=None):
        k = size * SS
        P = self.pose(move, move_t, t)
        bob = math.sin(t * 2 * math.pi * 0.85) * 10 + P["dy"]
        img = Image.new("RGBA", (int(UW * k), int(UH * k)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        fx = Image.new("RGBA", img.size, (0, 0, 0, 0))
        fd = ImageDraw.Draw(fx)
        # thruster flame (flicker)
        fl = P["thrust"] * (0.85 + 0.15 * math.sin(t * 40) + 0.08 * math.sin(t * 67))
        fd.polygon([(360 * k, 640 * k), (440 * k, 640 * k), (400 * k, (640 + 120 * fl) * k)], fill=_c(self.THR, 230))
        fd.polygon([(380 * k, 640 * k), (420 * k, 640 * k), (400 * k, (640 + 70 * fl) * k)], fill=(255, 255, 255, 230))
        # torso (egg)
        oy = 0
        d.ellipse((262 * k, 392 * k, 538 * k, 648 * k), fill=_c(self.BODY))
        d.ellipse((290 * k, 400 * k, 510 * k, 470 * k), fill=_c(self.BL))
        d.rounded_rectangle((350 * k, 612 * k, 450 * k, 654 * k), radius=int(18 * k), fill=_c(self.METAL))
        # belt with status LEDs
        d.arc((262 * k, 470 * k, 538 * k, 600 * k), 20, 160, fill=_c(self.BD), width=int(10 * k))
        for i, col in enumerate((self.LED, self.HAPPY, self.WARM)):
            on = (int(t * 3) + i) % 3 != 0
            fd.ellipse(((372 + i * 28 - 6) * k, (598 - 6) * k, (372 + i * 28 + 6) * k, (598 + 6) * k), fill=_c(col, 255 if on else 70))
        glow = core_glow if core_glow is not None else 0.5 + 0.5 * math.sin(t * 3)
        self._emblem(fd, k, 400, 508, glow)
        # arms (behind hands drawn on top)
        self._limb(d, k, 270, 432, P["l"][0], P["l"][1], -1, P["hand_l"])
        self._limb(d, k, 530, 432, P["r"][0], P["r"][1], 1, P["hand_r"])
        # neck rings
        for i, y in enumerate((362, 380)):
            d.rounded_rectangle((362 * k, y * k, 438 * k, (y + 16) * k), radius=int(8 * k), fill=_c(self.METAL if i else self.BD))
        fxb = fx.filter(ImageFilter.GaussianBlur(10 * k))
        img.alpha_composite(fxb)
        img.alpha_composite(fx)
        # head (tilt around the neck)
        head = self._head(t, k, face, mouth, P, emote, emote_age, look)
        head = head.rotate(P["tilt"], center=(NECK[0] * k, NECK[1] * k), resample=Image.BICUBIC)
        img.alpha_composite(head)
        # pixel confetti
        if P["confetti"] > 0:
            cd = ImageDraw.Draw(img)
            for i in range(26):
                a = i * 2.4
                rr = 120 + 260 * P["confetti"]
                px = 400 + rr * math.cos(a) * (0.7 + 0.3 * math.sin(i))
                py = 300 + rr * math.sin(a) * 0.8 + 140 * P["confetti"] ** 2
                col = (self.LED, self.HAPPY, self.WARM, self.BL)[i % 4]
                s_ = 10
                cd.rectangle(((px - s_) * k, (py - s_) * k, (px + s_) * k, (py + s_) * k), fill=_c(col, int(255 * (1 - P["confetti"] * 0.6))))
        # spin = horizontal squash
        if P["spin"] > 0:
            sx = abs(math.cos(P["spin"] * math.pi * 2))
            w = max(2, int(img.width * (0.15 + 0.85 * sx)))
            sq = img.resize((w, img.height), Image.BICUBIC)
            img = Image.new("RGBA", img.size, (0, 0, 0, 0))
            img.alpha_composite(sq, ((img.width - w) // 2, 0))
        if P["lean"]:
            z = 1 + P["lean"]
            img = img.resize((int(img.width * z), int(img.height * z)), Image.BICUBIC)
        out = img.resize((max(1, img.width // SS), max(1, img.height // SS)), Image.LANCZOS)
        sc = out.width / UW
        anchor = (int(400 * sc + P["dx"] * sc), int((660 - bob) * sc))
        return out, anchor


def shadow(width, alpha=110):
    """Soft ground shadow. The canvas has a margin so the blur never shows a box edge."""
    m = max(8, width // 6)
    sh = Image.new("RGBA", (width + 2 * m, width // 4 + 2 * m), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((m, m, m + width, m + width // 4), fill=(0, 0, 0, alpha))
    return sh.filter(ImageFilter.GaussianBlur(width // 18))
