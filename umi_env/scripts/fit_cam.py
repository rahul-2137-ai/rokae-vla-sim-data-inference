"""Fit the head-camera pose and table size from image points picked in the reference frames (fisheye equidistant)."""
import numpy as np, json, os
from scipy.optimize import least_squares
H = os.path.dirname(os.path.abspath(__file__)); C = json.load(open(os.path.join(H, "..", "cam.json")))
W, Hh, F, TZ = 1920, 1080, C["fisheye_f_px"], 0.745
def Rcam(pitch, yaw, roll):
    p, y, r = np.radians([pitch, yaw, roll])
    d = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), -np.sin(p)]); right = np.cross(d, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, d)
    right, up = right * np.cos(r) + up * np.sin(r), up * np.cos(r) - right * np.sin(r)
    return right, up, d
def ray(px, R_):
    x, y = px[0] - W / 2, px[1] - Hh / 2; r = np.hypot(x, y); th = r / F
    v = np.array([np.sin(th) * x / r, -np.sin(th) * y / r, np.cos(th)])
    return v[0] * R_[0] + v[1] * R_[1] + v[2] * R_[2]
def to_plane(px, pos, R_, z):
    d = ray(px, R_); t = (z - pos[2]) / d[2]; return pos + t * d
def project(P, pos, R_):
    v = np.asarray(P) - pos; c = np.array([v @ R_[0], v @ R_[1], v @ R_[2]]); th = np.arccos(c[2] / np.linalg.norm(c)); rr = np.hypot(c[0], c[1])
    return np.array([W / 2 + F * th * c[0] / rr, Hh / 2 - F * th * c[1] / rr])
corners = {(-1, 1): (640, 512), (1, 1): (1252, 512), (-1, -1): (385, 1050), (1, -1): (1465, 1050)}
toe, heel, SHOE = (1010, 695), (1000, 1040), 0.275
def res(q):
    cx, cy, cz, pitch, yaw, roll, tw, td = q; pos = np.array([cx, cy, cz]); R_ = Rcam(pitch, yaw, roll); out = []
    for (sx, sy), px in corners.items():
        out += list(project([sx * tw / 2, sy * td / 2, TZ], pos, R_) - px)
    a, b = to_plane(toe, pos, R_, TZ + 0.05), to_plane(heel, pos, R_, TZ + 0.07)
    out.append((np.linalg.norm(a - b) - SHOE) * 3000)
    return out
s = least_squares(res, [0, -0.6, 1.5, 36, 0, 0, 0.8, 0.8])
cx, cy, cz, pitch, yaw, roll, tw, td = s.x
print("rms px", np.sqrt(np.mean(np.square(s.fun[:8]))), "\ncam", s.x[:3], "pitch yaw roll", s.x[3:6], "table", tw, td)
pos = np.array([cx, cy, cz]); R_ = Rcam(pitch, yaw, roll)
for n, px, z in (("box centre", (675, 765), TZ), ("shoeL heel", (1000, 1040), TZ), ("shoeR toe", (1135, 700), TZ), ("lid end centre", (880, 815), TZ + 0.125),
                 ("bowl", (215, 545), 0.5), ("redbox1", (350, 535), 0.6), ("redbox2", (385, 640), 0.42), ("bluebox R", (1545, 545), 0.75), ("black table centre", (1650, 760), 0.6)):
    print(n, np.round(to_plane(px, pos, R_, z), 3))
# wall: sill points -> assume wall y unknown; print the sill height for a few wall distances
for wy in (0.55, 0.65, 0.75, 0.85):
    zs = []
    for px in ((95, 405), (600, 388), (1085, 372), (1125, 5)):
        d = ray(px, R_); t = (wy + td / 2 - td / 2 - pos[1]) / d[1]; zs.append(np.round(pos + t * d, 2))
    print("wall y", wy, zs)
json.dump(dict(C, pos=[round(float(v), 4) for v in s.x[:3]], pitch_deg=round(float(pitch), 3), yaw_deg=round(float(yaw), 3), roll_deg=round(float(roll), 3), table=[round(float(tw), 3), round(float(td), 3)]),
          open(os.path.join(H, "..", "cam.json"), "w"), indent=1)
