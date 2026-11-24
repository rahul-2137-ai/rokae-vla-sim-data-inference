"""Rectify textures from the UMI reference frames: undo the fisheye (equidistant, F px) and then apply a homography."""
import cv2, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(H, "..", "ref"); OUT = os.path.join(H, "..", "tex")
F, W, Hh = 900.0, 1920, 1080          # fisheye focal (px), must match the sim camera model (cam_model.py)
FP = 600.0                            # pinhole focal of the intermediate undistorted image
PW, PH = 4000, 2600
def pt_d2u(p):
    x, y = p[0] - W / 2, p[1] - Hh / 2; r = np.hypot(x, y); th = r / F; s = FP * np.tan(th) / max(r, 1e-9)
    return (x * s + PW / 2, y * s + PH / 2)
def undist(im):
    u, v = np.meshgrid(np.arange(PW) - PW / 2, np.arange(PH) - PH / 2); rp = np.hypot(u, v); th = np.arctan(rp / FP)
    s = np.where(rp > 1e-9, F * th / np.maximum(rp, 1e-9), F / FP)
    return cv2.remap(im, (u * s + W / 2).astype(np.float32), (v * s + Hh / 2).astype(np.float32), cv2.INTER_CUBIC)
def rect(src, quad, w, h, out, gain=1.0):
    im = undist(cv2.imread(os.path.join(REF, src)))
    q = np.float32([pt_d2u(p) for p in quad])
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    o = np.clip(cv2.warpPerspective(im, M, (w, h), flags=cv2.INTER_CUBIC).astype(np.float32) * gain, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, out), o); print(out, o.shape)
if __name__ == "__main__":
    rect("R_t044.jpg", [(705, 692), (1089, 699), (1122, 940), (642, 920)], 1024, 640, "lid_top.png", 1.15)
    rect("R_t001.jpg", [(8, 110), (1128, 0), (1085, 372), (95, 405)], 2048, 1024, "window_view.png")
    cv2.imwrite("/tmp/undist_R001.jpg", cv2.resize(undist(cv2.imread(os.path.join(REF, "R_t001.jpg"))), (2000, 1300)))
