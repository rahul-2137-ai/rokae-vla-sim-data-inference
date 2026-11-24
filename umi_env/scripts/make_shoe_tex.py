"""Upper texture for the court sneaker in the generator's (u, v) space: x = u (heel 0 -> toe 1), y = lateral coordinate
(+1 = sole edge on the lateral side, 0 = top ridge, -1 = sole edge on the medial side).  python make_shoe_tex.py
Writes the default colourway (shoe_upper.png, shoe_label.png, shoe_insole_*.png: white upper, black stripes) and one
set per extra colourway in COLOURWAYS (shoe_upper_<cw>.png, shoe_label_<cw>.png, shoe_insole_{sticker,plain}_<cw>.png)
used by assets_shoe.court_sneaker(colourway=<cw>). Generic marks only, no brand artwork."""
from PIL import Image, ImageDraw, ImageFont
import os, math, random
TEXDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex")
OUT = os.path.join(TEXDIR, "shoe_upper.png")
W, H = 4096, 2048; SS = 1
X = lambda u: u * W
Y = lambda vl: (vl * 0.5 + 0.5) * H            # image row for lateral coord vl (PIL y down; Blender flips v, handled in the UVs)
try: f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 84); f3 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
except Exception: f2 = f3 = ImageFont.load_default()

def upper(out, BASE=(224, 224, 222), BLK=(10, 10, 12), ST=(176, 176, 174), COLLAR=None, MARK=None, word="sport"):
    """BASE = upper colour, BLK = stripe colour, ST = stitch lines, COLLAR = padded collar band (default = stripe colour),
    MARK = heel emblem colour (default = stripe colour)"""
    COLLAR = COLLAR or BLK; MARK = MARK or BLK
    im = Image.new("RGB", (W, H), BASE); d = ImageDraw.Draw(im)
    # padded collar: band round the foot opening, widest at the heel, thinning to piping towards the eyestay
    UC, RU, RV = 0.215, 0.170, 0.70
    d.ellipse([X(UC - 0.012 - (RU + 0.050)), Y(-(RV + 0.085)), X(UC - 0.012 + (RU + 0.050)), Y(RV + 0.085)], fill=COLLAR)
    # four slanted stripes on each side, from the eyestay (|vl| = 0.40) to the sole edge
    N, PER, DUTY, U0, SL = 4, 0.058, 0.60, 0.365, 0.20
    for sgn in (1, -1):
        for i in range(N):
            a0, a1 = U0 + i * PER, U0 + i * PER + PER * DUTY
            top, bot = 0.405, 0.995
            f = lambda c, av: X(c - SL * (av - 0.40))
            d.polygon([(f(a0, top), Y(sgn * top)), (f(a1, top), Y(sgn * top)), (f(a1, bot), Y(sgn * bot)), (f(a0, bot), Y(sgn * bot))], fill=BLK)
    # stitch lines: eyestay edge, heel counter, collar line
    for sgn in (1, -1):
        d.line([(X(0.40), Y(sgn * 0.385)), (X(0.775), Y(sgn * 0.385))], fill=ST, width=7)
        d.line([(X(0.775), Y(sgn * 0.385)), (X(0.80), Y(sgn * 0.20))], fill=ST, width=7)
        d.line([(X(0.135), Y(sgn * 0.62)), (X(0.10), Y(sgn * 0.995))], fill=ST, width=7)
    d.arc([X(0.80) - 40, Y(-0.20), X(0.80) + 40, Y(0.20)], 270, 90, fill=ST, width=7)
    # lateral heel quarter: plain emblem (three fanned leaves over bars) with a word mark; our own mark, not a brand logo
    for _sg in (1, -1):
        cx, cy, r = X(0.215), Y(_sg * 0.86), 105
        for ang in (-38, 0, 38):
            a = math.radians(ang - 90); ex, ey = cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r * 0.55
            leaf = Image.new("L", (W, H), 0); ImageDraw.Draw(leaf).ellipse([ex - 32, ey - 64, ex + 32, ey + 64], fill=255)
            leaf = leaf.rotate(-ang, center=(ex, ey)); im.paste(MARK, mask=leaf)
        d = ImageDraw.Draw(im)
        for k in range(3): d.rectangle([cx - 110, cy + 4 + k * 18, cx + 110, cy + 11 + k * 18], fill=BASE)
        try: f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 58)
        except Exception: f = ImageFont.load_default()
        d.text((cx, cy + 92), word, fill=MARK, font=f, anchor="mm")
    im = im.transpose(Image.FLIP_TOP_BOTTOM)      # Blender UV v runs upward
    im.save(out); print("wrote", out)

def label(out, bg=(206, 208, 210), fg=(40, 40, 44), fg2=(60, 60, 64), word="FASHION", line="DESIGNED FOR COMFORT"):
    """tongue label"""
    lab = Image.new("RGB", (512, 320), bg); dl = ImageDraw.Draw(lab)
    dl.rectangle([10, 10, 501, 309], outline=fg2, width=5)
    dl.text((256, 190), word, fill=fg, font=f2, anchor="mm"); dl.text((256, 80), line, fill=fg2, font=f3, anchor="mm")
    dl.ellipse([226, 245, 286, 295], outline=fg2, width=4)
    lab = lab.rotate(90, expand=True); lab.save(out); print("wrote label", out)

def insole(sticker, liner=(16, 16, 19), size="25", col=(222, 52, 22), ink=(30, 18, 16), shape="arrow", num=(120, 120, 124)):
    """sock liner; one shoe of the pair carries a printed sticker (red-orange in the reference frames)"""
    rnd = random.Random(5); t = Image.new("RGB", (1024, 512), liner); dt = ImageDraw.Draw(t)
    for _ in range(9000):
        x, y = rnd.randrange(1024), rnd.randrange(512); c = rnd.randrange(10, 34); dt.point((x, y), fill=(liner[0] - 16 + c, liner[1] - 16 + c, liner[2] - 19 + c + 2))
    dt.text((640, 256), size, fill=num, font=f3, anchor="mm")
    if sticker:
        st = Image.new("RGBA", (250, 300), (0, 0, 0, 0)); ds = ImageDraw.Draw(st)
        ds.rectangle([10, 10, 228, 290], fill=(*col, 255))
        for i in range(14): ds.polygon([(228, 10 + i * 20), (242, 20 + i * 20), (228, 30 + i * 20)], fill=(*col, 255))
        em = Image.new("RGBA", (200, 200), (0, 0, 0, 0)); de = ImageDraw.Draw(em)
        if shape == "arrow":
            de.polygon([(100, 30), (60, 150), (86, 150), (100, 108), (114, 150), (140, 150)], fill=(*ink, 255)); de.line([(45, 128), (155, 70)], fill=(*ink, 255), width=11)
        elif shape == "ring":
            de.ellipse([45, 45, 155, 155], outline=(*ink, 255), width=14); de.rectangle([92, 20, 108, 180], fill=(*ink, 255))
        elif shape == "bars":
            for k in range(4): de.rectangle([40, 40 + k * 32, 160 - k * 22, 58 + k * 32], fill=(*ink, 255))
        else:
            de.polygon([(100, 30), (165, 100), (100, 170), (35, 100)], outline=(*ink, 255), width=12); de.ellipse([84, 84, 116, 116], fill=(*ink, 255))
        em = em.rotate(90); st.paste(em, (20, 50), em)
        st = st.rotate(-11, expand=True, resample=Image.BICUBIC); t.paste(st, (70, 95), st)
    return t

# extra colourways (assets_shoe.COLOURWAYS holds the matching material colours)
COLOURWAYS = {
    "black": dict(upper=dict(BASE=(22, 22, 25), BLK=(226, 226, 224), ST=(70, 70, 74), COLLAR=(48, 48, 52), MARK=(226, 226, 224), word="court"),
                  label=dict(bg=(30, 30, 33), fg=(226, 226, 224), fg2=(170, 170, 172), word="COURT", line="EVERYDAY CLASSIC"),
                  insole=dict(liner=(120, 122, 126), num=(30, 30, 32), size="27", col=(236, 196, 30), ink=(24, 24, 26), shape="ring")),
    "red": dict(upper=dict(BASE=(226, 225, 221), BLK=(176, 20, 24), ST=(180, 176, 172), COLLAR=(176, 20, 24), MARK=(176, 20, 24), word="retro"),
                label=dict(bg=(176, 20, 24), fg=(240, 238, 232), fg2=(240, 238, 232), word="RETRO", line="ORIGINAL COURT STYLE"),
                insole=dict(liner=(150, 24, 28), num=(235, 200, 200), size="24", col=(240, 240, 236), ink=(150, 24, 28), shape="bars")),
    "grey": dict(upper=dict(BASE=(118, 122, 128), BLK=(228, 228, 226), ST=(84, 88, 94), COLLAR=(20, 34, 84), MARK=(20, 34, 84), word="urban"),
                 label=dict(bg=(20, 34, 84), fg=(228, 228, 226), fg2=(170, 178, 200), word="URBAN", line="MADE FOR WALKING"),
                 insole=dict(liner=(20, 30, 70), num=(150, 160, 200), size="26", col=(60, 190, 110), ink=(16, 22, 50), shape="diamond")),
}
if __name__ == "__main__":
    upper(OUT)
    label(os.path.join(TEXDIR, "shoe_label.png"))
    insole(True).save(os.path.join(TEXDIR, "shoe_insole_sticker.png")); insole(False).save(os.path.join(TEXDIR, "shoe_insole_plain.png")); print("wrote insoles")
    for cw, c in COLOURWAYS.items():
        upper(os.path.join(TEXDIR, "shoe_upper_%s.png" % cw), **c["upper"])
        label(os.path.join(TEXDIR, "shoe_label_%s.png" % cw), **c["label"])
        insole(True, **c["insole"]).save(os.path.join(TEXDIR, "shoe_insole_sticker_%s.png" % cw)); insole(False, **c["insole"]).save(os.path.join(TEXDIR, "shoe_insole_plain_%s.png" % cw))
    print("wrote colourways", list(COLOURWAYS))
