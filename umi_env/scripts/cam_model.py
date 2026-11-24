"""Sim camera model for the UMI head camera: pinhole render -> equidistant fisheye + sensor/lens effects.
python cam_model.py pinhole.png out.jpg [clean|R|L]     (cam.json holds the lens + pinhole extents)"""
import cv2, numpy as np, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); C = json.load(open(os.path.join(H, "..", "cam.json")))
W, Hh, F = C["width"], C["height"], C["fisheye_f_px"]

def fisheye(pin):
    """pin: pinhole image covering tan half-extents pin_tan_x / pin_tan_y"""
    ph, pw = pin.shape[:2]
    x, y = np.meshgrid(np.arange(W) - W / 2 + 0.5, np.arange(Hh) - Hh / 2 + 0.5); r = np.hypot(x, y); th = r / F
    s = np.where(r > 1e-6, np.tan(th) / np.maximum(r, 1e-6), 1 / F)
    mx = (x * s / C["pin_tan_x"] * 0.5 + 0.5) * pw - 0.5; my = (y * s / C["pin_tan_y"] * 0.5 + 0.5) * ph - 0.5
    return cv2.remap(pin, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_AREA if pw > 2 * W else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

PRESET = {   # tuned by eye against the reference frames
    "clean": dict(exposure=1.0, bloom=0.0, blur=0.0, noise=0.0, smudge=0.0),
    "R": dict(exposure=1.0, bloom=0.5, blur=1.4, noise=2.0, smudge=0.0, vignette=0.22, jpeg=70),
    "L": dict(exposure=1.0, bloom=0.7, blur=2.2, noise=2.0, smudge=1.0, vignette=0.22, jpeg=60),
}
def effects(img, p, seed=0):
    """img uint8 BGR (display-referred). Bloom/veiling glare from highlights, lens softness, greasy-lens smudge, noise, JPEG."""
    rng = np.random.default_rng(seed); f = (img.astype(np.float32) / 255.0) ** 2.2 * p.get("exposure", 1.0)
    if p.get("bloom"):
        hi = np.clip(f - 0.62, 0, None) * 5.0
        glow = sum(cv2.GaussianBlur(hi, (0, 0), s) * w for s, w in ((12, 0.5), (45, 0.35), (140, 0.3)))
        f = f + p["bloom"] * glow * np.array([1.0, 0.95, 0.8], np.float32)       # BGR: cool cyan-ish window glow
    if p.get("smudge"):                       # dirty / greasy lens: strong blur + haze towards the frame edges
        yy, xx = np.mgrid[0:Hh, 0:W]; rr = np.hypot((xx - W * 0.55) / (W * 0.5), (yy - Hh * 0.55) / (Hh * 0.6))
        m = np.clip((rr - 0.45) / 0.55, 0, 1)[..., None] ** 1.5 * p["smudge"]
        soft = cv2.GaussianBlur(f, (0, 0), 22); haze = cv2.GaussianBlur(f, (0, 0), 120)
        f = f * (1 - m) + (0.6 * soft + 0.4 * haze + 0.06) * m
    if p.get("blur"): f = cv2.GaussianBlur(f, (0, 0), p["blur"])
    if p.get("vignette"):
        yy, xx = np.mgrid[0:Hh, 0:W]; rr = np.hypot(xx - W / 2, yy - Hh / 2) / np.hypot(W / 2, Hh / 2)
        f = f * (1 - p["vignette"] * rr[..., None] ** 2.5)
    f = np.clip(f, 0, 1) ** (1 / 2.2)
    if "tint" in p: f = f * np.array(p["tint"], np.float32)
    if p.get("contrast", 1) != 1: f = (f - 0.5) * p["contrast"] + 0.5
    if p.get("noise"): f = f + rng.normal(0, p["noise"] / 255.0, f.shape).astype(np.float32)
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if p.get("jpeg"): out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])[1], 1)
    return out

if __name__ == "__main__":
    pin = cv2.imread(sys.argv[1]); mode = sys.argv[3] if len(sys.argv) > 3 else "clean"
    cv2.imwrite(sys.argv[2], effects(fisheye(pin), PRESET[mode]), [cv2.IMWRITE_JPEG_QUALITY, 92])
