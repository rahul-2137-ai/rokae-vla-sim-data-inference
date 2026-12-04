"""Builds atlas_box1.png, the texture of the real shoe box, from the face photos in sim_tests/box_standalone/data/box1.

  .venv/bin/python umi_env/sim/real_box/make_atlas.py [--photos DIR]

One photo per panel, each in its own cell of a 3072 px square (about 60 px per cm). The cell layout must match CELLS in
test/sim/sdk_bridge/real_box.py, which maps the mesh onto it. Same layout as sim_tests/box_standalone/real_box_v2.py.
"""
import argparse
import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PHOTOS = os.path.join(PROJECT, "sim_tests", "box_standalone", "data", "box1")
OUT = os.path.join(HERE, "atlas_box1.png")
SAVE = 2048                               # saved size (MuJoCo reads PNG, not JPEG; 2048 keeps the file small)
AW = 3072
# cell name -> (photo, (x0, y0, w, h) in the atlas, crop of the photo or None)
CELLS = {"lid": ("top_lid_without_flap_w_30gm.jpg", (0, 0, 1830, 1080), None),
         "bottom": ("bottom_face_w_40gm.jpg", (0, 1080, 1830, 1080), None),
         "long": ("long_side_face_w_20gm.jpg", (0, 2160, 1830, 690), None),
         "tuck": ("top_lid_flap_w_6gm.jpg", (0, 2850, 1830, 192), None),
         "short": ("sort_side_face_w_10gm.jpg", (1900, 0, 1080, 690), None),
         "dust": ("side_dust_flap_w_6gm.jpg", (1900, 690, 1080, 480), (110, 65, 3535, 1730))}   # crop to the flap


def make_atlas(photos=PHOTOS, out=OUT):
    atlas = Image.new("RGB", (AW, AW), (176, 141, 96))              # kraft brown between the cells
    for fn, (x0, y0, w, h), crop in CELLS.values():
        im = Image.open(os.path.join(photos, fn)).convert("RGB")
        if crop:
            im = im.crop(crop)
        atlas.paste(im.resize((w, h), Image.LANCZOS), (x0, y0))
    atlas.resize((SAVE, SAVE), Image.LANCZOS).save(out, optimize=True)   # texcoords are relative: any size works
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=PHOTOS, help="folder with the face photos (default %(default)s)")
    print(make_atlas(ap.parse_args().photos))
