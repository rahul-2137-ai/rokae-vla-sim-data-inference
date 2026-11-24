"""Generate print textures for the retail shoe boxes (our own simple artwork).  python make_box_tex.py"""
from PIL import Image, ImageDraw, ImageFont
import os, random
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex")
def font(sz, bold=True):
    try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), sz)
    except Exception: return ImageFont.load_default()
SCHEMES = {"red": ((196, 22, 14), (255, 255, 255), (20, 30, 110)), "blue": ((14, 62, 160), (255, 255, 255), (240, 190, 20)),
           "white": ((232, 232, 228), (20, 40, 120), (200, 30, 20)), "black": ((22, 22, 24), (240, 240, 240), (235, 190, 20))}
for name, (bg, fg, ac) in SCHEMES.items():
    rnd = random.Random(name)
    im = Image.new("RGB", (1024, 640), bg); d = ImageDraw.Draw(im)                    # lid top
    d.polygon([(0, 470), (1024, 330), (1024, 420), (0, 560)], fill=ac)
    d.polygon([(0, 575), (1024, 435), (1024, 455), (0, 595)], fill=fg)
    d.polygon([(420, 150), (470, 60), (520, 150), (495, 150), (470, 105), (445, 150)], fill=fg)
    d.text((512, 235), "AAPTUS", fill=fg, font=font(120), anchor="mm"); d.text((512, 320), "F O O T W E A R", fill=fg, font=font(34, False), anchor="mm")
    im.save(os.path.join(OUT, "rbox_%s_top.png" % name))
    im = Image.new("RGB", (1024, 320), bg); d = ImageDraw.Draw(im)                    # long side
    d.rectangle([0, 250, 1024, 320], fill=ac); d.text((300, 125), "AAPTUS", fill=fg, font=font(96), anchor="mm")
    d.text((760, 130), "RUN FAST", fill=ac if name != "white" else fg, font=font(50), anchor="mm")
    im.save(os.path.join(OUT, "rbox_%s_side.png" % name))
    im = Image.new("RGB", (640, 320), bg); d = ImageDraw.Draw(im)                     # end with size label sticker
    d.rectangle([0, 250, 640, 320], fill=ac); d.rounded_rectangle([70, 40, 570, 225], 10, fill=(245, 245, 242))
    d.text((95, 55), "ART. %d" % rnd.randint(1100, 9900), fill=(20, 20, 20), font=font(30)); d.text((95, 100), "COLOUR: WHT/BLK", fill=(20, 20, 20), font=font(22, False))
    d.text((480, 110), str(rnd.choice([6, 7, 8, 9, 10])), fill=(20, 20, 20), font=font(90), anchor="mm")
    x = 95
    while x < 380:
        w = rnd.choice([2, 3, 5]); d.rectangle([x, 140, x + w, 205], fill=(15, 15, 15)); x += w + rnd.choice([2, 3, 4])
    im.save(os.path.join(OUT, "rbox_%s_end.png" % name))
# shipping carton print (stencil on kraft, transparent background -> used as a mix mask)
im = Image.new("RGB", (1024, 512), (150, 108, 62)); d = ImageDraw.Draw(im)
d.text((512, 170), "AAPTUS", fill=(40, 30, 22), font=font(150), anchor="mm"); d.text((512, 300), "FOOTWEAR  ·  12 PAIRS", fill=(40, 30, 22), font=font(44), anchor="mm")
d.rectangle([60, 380, 300, 470], outline=(40, 30, 22), width=5); d.text((180, 425), "FRAGILE", fill=(40, 30, 22), font=font(36), anchor="mm")
for i, t in enumerate(("↑↑", "☂")): d.text((800 + i * 110, 425), t, fill=(40, 30, 22), font=font(70), anchor="mm")
im.save(os.path.join(OUT, "carton_print.png"))
print("textures written")
