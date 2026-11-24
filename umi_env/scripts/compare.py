"""compare.py real.jpg sim.jpg out.jpg [label]: real | sim | 50% overlay, 3 x 960 px wide"""
import cv2, numpy as np, sys
r, s = cv2.imread(sys.argv[1]), cv2.imread(sys.argv[2]); s = cv2.resize(s, (r.shape[1], r.shape[0]))
def lab(im, t):
    im = cv2.resize(im, (960, 540)); cv2.rectangle(im, (0, 0), (len(t) * 13 + 16, 34), (0, 0, 0), -1); cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA); return im
tag = sys.argv[4] if len(sys.argv) > 4 else ""
cv2.imwrite(sys.argv[3], np.hstack([lab(r, "REAL " + tag), lab(s, "SIM " + tag), lab(cv2.addWeighted(r, 0.5, s, 0.5, 0), "OVERLAY")]), [cv2.IMWRITE_JPEG_QUALITY, 88])
