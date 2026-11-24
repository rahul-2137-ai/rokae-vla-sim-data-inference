"""Compare mean colours of matching regions: region_stats.py real.jpg sim.jpg   (same camera, so same pixel regions)"""
import cv2, sys, numpy as np
REG = {"wall L under sill": (250, 430, 420, 470), "wall mid under sill": (900, 420, 1200, 480), "wall right of window": (1180, 150, 1300, 400), "cabinet 1": (1350, 200, 1500, 400),
       "cabinet 2": (1550, 150, 1700, 350), "sill trim": (300, 385, 900, 400), "table far": (880, 545, 1230, 640), "table mid": (1000, 650, 1250, 700), "floor left": (20, 640, 90, 700),
       "red box": (300, 515, 400, 560), "orange bowl": (170, 530, 215, 560), "box flap outer": (600, 600, 800, 640), "box inside floor": (600, 760, 740, 820), "right black mat": (1550, 700, 1700, 800),
       "window dark part": (820, 160, 1050, 320), "window bright part": (240, 60, 520, 200)}
a, b = cv2.imread(sys.argv[1]), cv2.imread(sys.argv[2]); b = cv2.resize(b, (a.shape[1], a.shape[0]))
print("%-20s %-22s %-22s  ratio(sim/real)" % ("region", "real RGB", "sim RGB"))
for n, (x0, y0, x1, y1) in REG.items():
    ra, rb = a[y0:y1, x0:x1].reshape(-1, 3), b[y0:y1, x0:x1].reshape(-1, 3); ra, rb = np.median(ra, 0)[::-1], np.median(rb, 0)[::-1]
    print("%-20s %-22s %-22s  %s" % (n, np.round(ra).astype(int), np.round(rb).astype(int), np.round(rb / np.maximum(ra, 1), 2)))
for n, im in (("real", a), ("sim", b)):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float); print(n, "luma mean %.0f std %.0f p5 %.0f p50 %.0f p95 %.0f | sat mean %.0f" % (g.mean(), g.std(), *np.percentile(g, [5, 50, 95]), cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].mean()))
