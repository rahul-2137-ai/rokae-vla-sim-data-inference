"""Prepare packing textures from the Gemini art + procedural maps (system python: PIL + numpy).
python3 scripts/make_tex.py  -> assets/gen/*.png
"""
import os, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "gen")
rng = np.random.default_rng(5)


def crop_aspect(im, aspect, valign=0.5, halign=0.5):
    w, h = im.size
    if w / h > aspect:
        nw = int(h * aspect)
        x0 = int((w - nw) * halign)
        return im.crop((x0, 0, x0 + nw, h))
    nh = int(w / aspect)
    y0 = int((h - nh) * valign)
    return im.crop((0, y0, w, y0 + nh))


def font(sz, bold=False):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


# ---- box art crops (aspect = physical face aspect)
crop_aspect(Image.open(os.path.join(G, "box_lid_top.jpg")).convert("RGB"), 0.266 / 0.166).save(os.path.join(G, "tex_lid_top.png"))
crop_aspect(Image.open(os.path.join(G, "box_side_long.jpg")).convert("RGB"), 0.26 / 0.09, valign=0.45).save(os.path.join(G, "tex_side_long.png"))
crop_aspect(Image.open(os.path.join(G, "box_lid_side.jpg")).convert("RGB"), 0.266 / 0.035, valign=1.0).save(os.path.join(G, "tex_lid_side.png"))
end = crop_aspect(Image.open(os.path.join(G, "box_end.jpg")).convert("RGB"), 0.16 / 0.09)
end.save(os.path.join(G, "tex_end.png"))

# ---- size / barcode sticker on the right half of one end panel
w, h = end.size
st = end.copy()
d = ImageDraw.Draw(st)
sx0, sy0, sx1, sy1 = int(w * 0.52), int(h * 0.30), int(w * 0.96), int(h * 0.92)
d.rectangle((sx0, sy0, sx1, sy1), fill=(246, 246, 240))
pad = int((sx1 - sx0) * 0.05)
d.text((sx0 + pad, sy0 + pad), "TINY STEPS  KIDS SNEAKER", fill=(20, 20, 20), font=font(int(h * 0.045), True))
d.text((sx0 + pad, sy0 + pad + int(h * 0.07)), "SIZE 9C   EU 26   NAVY", fill=(20, 20, 20), font=font(int(h * 0.06), True))
d.text((sx0 + pad, sy0 + pad + int(h * 0.15)), "ART. TS-2041   MRP 499.00", fill=(40, 40, 40), font=font(int(h * 0.04)))
bx0, by0, bx1, by1 = sx0 + pad, sy0 + int(h * 0.30), sx1 - pad, sy1 - int(h * 0.12)
x = bx0
while x < bx1:
    bw = random.choice([2, 2, 3, 4, 6])
    if random.random() < 0.55:
        d.rectangle((x, by0, min(x + bw, bx1), by1), fill=(10, 10, 10))
    x += bw + random.choice([2, 3, 4])
d.text((bx0, by1 + int(h * 0.01)), "8 901234 567891", fill=(20, 20, 20), font=font(int(h * 0.045)))
st.save(os.path.join(G, "tex_end_sticker.png"))

# ---- table top: drop the photographed border
t = Image.open(os.path.join(G, "table_top.jpg")).convert("RGB")
tw, th = t.size
t.crop((int(tw * 0.03), int(th * 0.05), int(tw * 0.97), int(th * 0.95))).save(os.path.join(G, "tex_table_top.png"))

# ---- tileable knit: V-stitch columns + diamond mesh cells -> albedo + normal
N, P = 1024, 16
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
u = (xx % P) / P
v = (yy % P) / P
hgt = np.zeros((N, N), np.float32)
for cx, ang in ((0.3, np.radians(28)), (0.7, -np.radians(28))):
    dx, dy = u - cx, v - 0.5
    rx = dx * np.cos(ang) - dy * np.sin(ang)
    ry = dx * np.sin(ang) + dy * np.cos(ang)
    hgt = np.maximum(hgt, np.clip(1 - (rx / 0.2) ** 2 - (ry / 0.5) ** 2, 0, 1))
col, row = (xx // P).astype(int), (yy // P).astype(int)
cell = ((col + (row // 3) % 2 * 2) % 4 == 0) & (row % 3 == 1)          # open diamond cells
hgt = np.where(cell, hgt * 0.25, hgt)
hgt += 0.08 * rng.standard_normal((N, N)).astype(np.float32)
hgt = np.array(Image.fromarray(np.clip(hgt * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
alb = 0.45 + 0.5 * hgt
Image.fromarray(np.clip(alb * 255, 0, 255).astype(np.uint8)).convert("RGB").save(os.path.join(G, "tex_knit_albedo.png"))
gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 2.5
gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 2.5
nz = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
nrm = np.stack([(-gx * nz + 1) / 2, (gy * nz + 1) / 2, (nz + 1) / 2], -1)
Image.fromarray((nrm * 255).astype(np.uint8)).save(os.path.join(G, "tex_knit_normal.png"))
print("textures written to", G)
