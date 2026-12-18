#!/usr/bin/env python3
"""Gadi character sheet: faces x moves, for reference and visual checks.  python3 sheet.py OUT.png"""
import os, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadi import Gadi, shadow

g = Gadi()
cells = [("talk", "idle", 0.5), ("happy", "wave", 0), ("wow", "celebrate", 0), ("serious", "point", 0.4),
         ("wink", "thumbs", 0), ("think", "think", 0), ("talk", "lean", 0.3), ("happy", "shrug", 0)]
labels = ["Talk", "Wave", "Celebrate", "Point", "Thumbs-up", "Think", "Secret", "Shrug"]
CW, CH = 420, 560
sheet = Image.new("RGB", (CW * 4, CH * 2 + 90), (8, 16, 34))
d = ImageDraw.Draw(sheet)
F = os.path.join(os.path.dirname(__file__), "..", "..", "fonts", "Inter-Black.otf")
d.text((30, 24), "GADI  ·  Gadimel character sheet v2", font=ImageFont.truetype(F, 40), fill=(255, 255, 255))
for i, ((face, move, mouth), lab) in enumerate(zip(cells, labels)):
    img, (ax, ay) = g.render(1.0, size=0.5, mouth=mouth, face=face, move=move, move_t=1.0, emote={"happy": "warm", "wow": "excited", "think": "thinking"}.get(face))
    x0, y0 = (i % 4) * CW, 90 + (i // 4) * CH
    gx, gy = x0 + CW // 2, y0 + CH - 70
    sh = shadow(160)
    sheet.paste(sh, (gx - 80, gy + 10), sh)
    sheet.paste(img, (gx - ax, gy - ay), img)
    d.text((x0 + CW // 2, y0 + CH - 30), lab, font=ImageFont.truetype(F, 28), fill=(200, 215, 240), anchor="mm")
sheet.save(sys.argv[1])
