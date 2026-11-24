"""Tone-map raw linear float dumps to PNG: python3 scripts/tonemap.py <dir> <exposure> [cams...]"""
import sys, os, glob
import numpy as np
from PIL import Image

d, exposure = sys.argv[1], float(sys.argv[2])
names = sys.argv[3:] or [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, "*.raw"))]


def hable(x):
    A, B, C, D, E, F = 0.22, 0.30, 0.10, 0.20, 0.01, 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


for n in names:
    raw = os.path.join(d, n + ".raw")
    w, h = map(int, open(raw + ".size").read().split())
    rgb = np.fromfile(raw, dtype=np.float32).reshape(h, w, 4)[::-1, :, :3] * exposure
    out = np.clip(hable(rgb * 2.0) / hable(np.float32(11.2)), 0, 1)
    out = np.where(out <= 0.0031308, out * 12.92, 1.055 * np.power(out, 1 / 2.4) - 0.055)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(os.path.join(d, n + ".png"))
    print("tonemapped", n, "mean", float(out.mean()))
