"""Fit simple collision primitives (capsules / oriented boxes) to the ROKAE AR5 visual meshes (variants AR5-5_08 and AR5-5_07).
  python fit_colliders.py            -> colliders.json  (per variant, per side, per link: list of primitives in the link frame)
Method: vertices of each link mesh (link frame, metres) are split into k clusters (k-means, k = 1..3); each cluster is
covered completely by a capsule, a cylinder (axis along one of the 3 PCA or 3 link-frame axes, radius = max radial distance) or an oriented
box (PCA frame or link frame), whichever has the smallest volume. For each link the k with the smallest total primitive volume is kept, with a 12 % penalty per
extra primitive so that k only grows when it clearly removes empty space (L-shaped elbow links).
For links 1-7 the part around the link's own joint is first covered by a cylinder on the joint axis (rotation invariant,
so it never sweeps into the grandparent link), if that costs at most 25 % (roll joints) / 60 % (pitch joints 2, 4, 6) more total volume.
Coverage is checked afterwards: every mesh vertex must lie inside (or within 1 mm of) at least one primitive."""
import os, json, numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__))
LINKS = ["base"] + [f"link{i}" for i in range(1, 8)]
MODELS = {"08": "AR5-5_08{side}-W4C1C5", "07": "AR5-5_07{side}-W4C4A2"}     # ROKAE rokae_description 0.0.5 model codes

def verts(side, link, variant="08"):
    n = MODELS[variant].format(side=side); s = mujoco.MjSpec()
    m = s.add_mesh(name="m", file=os.path.join(H, f"src/meshes/{n}/visual/{n}_{link}.stl")); m.scale = [1e-3] * 3
    s.worldbody.add_body().add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m"); M = s.compile()
    R = np.zeros(9); mujoco.mju_quat2Mat(R, M.mesh_quat[0])
    return M.mesh_vert @ R.reshape(3, 3).T + M.mesh_pos[0]          # undo MuJoCo's re-centring -> original link frame

def pca(p):
    c = p.mean(0); w, V = np.linalg.eigh(np.cov((p - c).T)); V = V[:, ::-1]
    if np.linalg.det(V) < 0: V[:, 2] *= -1
    return c, V

def _axes(p):       # candidate axes: the 3 PCA axes and the 3 link-frame axes (joint axes of this arm are link-frame aligned)
    c, V = pca(p); return c, [V[:, i] for i in range(3)] + list(np.eye(3))

def capsule(p):
    c, axes = _axes(p); best = None
    for a in axes:
        t = (p - c) @ a; rad = np.linalg.norm((p - c) - np.outer(t, a), axis=1); r = rad.max()
        # shrink the segment so the hemispherical caps still cover the end vertices
        lo = (t + np.sqrt(np.maximum(r * r - rad * rad, 0))).min(); hi = (t - np.sqrt(np.maximum(r * r - rad * rad, 0))).max()
        if hi < lo: lo = hi = (lo + hi) / 2
        d = dict(type="capsule", fromto=[*(c + a * lo), *(c + a * hi)], size=[r], vol=np.pi * r * r * (hi - lo) + 4 / 3 * np.pi * r ** 3)
        if best is None or d["vol"] < best["vol"]: best = d
    return best

def cylinder(p):
    c, axes = _axes(p); best = None
    for a in axes:
        t = (p - c) @ a; perp = (p - c) - np.outer(t, a)
        # centre the axis on the bounding circle of the projected points (2 refinement passes from the PCA centre)
        for _ in range(30):
            rad = np.linalg.norm(perp, axis=1); far = perp[np.argmax(rad)]; shift = far * 0.02
            perp2 = perp - shift
            if np.linalg.norm(perp2, axis=1).max() < rad.max(): perp = perp2; c = c + shift
            else: break
        r = np.linalg.norm(perp, axis=1).max(); lo, hi = t.min(), t.max()
        d = dict(type="cylinder", fromto=[*(c + a * lo), *(c + a * hi)], size=[r], vol=np.pi * r * r * (hi - lo))
        if best is None or d["vol"] < best["vol"]: best = d
    return best

def box(p):         # oriented box in the PCA frame or axis-aligned in the link frame, whichever is smaller
    c, V = pca(p); best = None
    for F in (V, np.eye(3)):
        q = (p - c) @ F; lo, hi = q.min(0), q.max(0); ctr = c + F @ ((lo + hi) / 2); hs = (hi - lo) / 2
        qq = np.zeros(4); mujoco.mju_mat2Quat(qq, np.ascontiguousarray(F).ravel())
        d = dict(type="box", pos=list(ctr), quat=list(qq), size=list(hs), vol=float(8 * np.prod(hs)))
        if best is None or d["vol"] < best["vol"]: best = d
    return best

def kmeans(p, k, seed):
    rng = np.random.default_rng(seed); c = p[rng.choice(len(p), k, replace=False)]
    for _ in range(50):
        lab = np.argmin(((p[:, None] - c[None]) ** 2).sum(-1), 1)
        c = np.array([p[lab == i].mean(0) if np.any(lab == i) else c[i] for i in range(k)])
    return lab

def best_prims(p):
    best = None
    for k in (1, 2, 3):
        for seed in range(6 if k > 1 else 1):
            lab = np.zeros(len(p), int) if k == 1 else kmeans(p, k, seed)
            if min(np.sum(lab == i) for i in range(k)) < 50: continue
            prims = [min(capsule(p[lab == i]), cylinder(p[lab == i]), box(p[lab == i]), key=lambda d: d["vol"]) for i in range(k)]
            score = sum(d["vol"] for d in prims) * (1 + 0.12 * (k - 1))
            if best is None or score < best[0]: best = (score, prims)
    return best[1]

def joint_cyl(p, axis, r):
    """Cylinder centred on the link's own joint axis (through the link origin) holding all vertices within radius r of it:
    it looks the same at every joint angle, so it cannot sweep into the grandparent link as a box corner would."""
    axis = np.asarray(axis, float); t = p @ axis; rad = np.linalg.norm(p - np.outer(t, axis), axis=1); sel = rad <= r
    if sel.sum() < 50: return None, sel
    lo, hi = t[sel].min(), t[sel].max()
    return dict(type="cylinder", fromto=[*(axis * lo), *(axis * hi)], size=[float(r)], vol=float(np.pi * r * r * (hi - lo))), sel

def best_with_housing(p, axis):
    """Proximal joint housing as a joint-axis cylinder + best primitives for the rest; radius chosen by total volume.
    Used when it costs at most 25 % more volume than the free fit."""
    free = best_prims(p); vf = sum(d["vol"] for d in free); best = None
    for r in np.arange(0.035, 0.085, 0.0025):
        jc, sel = joint_cyl(p, axis, r)
        if jc is None: continue
        # points inside the cylinder's slab but outside its radius are left for the other primitives
        rest = p[~inside(p, jc, tol=0)]
        prims = [jc] + (best_prims(rest) if len(rest) >= 50 else [box(rest)] if len(rest) else [])
        v = sum(d["vol"] for d in prims)
        if best is None or v < best[0]: best = (v, prims)
    # pitch joints (axis across the link) are where box corners sweep into the grandparent: accept up to 60 % more volume
    lim = 1.25 if abs(axis[2]) > 0.9 else 1.6
    return best[1] if best and best[0] <= lim * vf else free

def inside(p, d, tol=1e-3):
    if d["type"] in ("capsule", "cylinder"):
        a, b = np.array(d["fromto"][:3]), np.array(d["fromto"][3:]); ab = b - a; L2 = max(ab @ ab, 1e-12)
        t = (p - a) @ ab / L2
        if d["type"] == "capsule":
            t = np.clip(t, 0, 1); return np.linalg.norm(p - (a + np.outer(t, ab)), axis=1) <= d["size"][0] + tol
        ok = (t >= -tol / np.sqrt(L2)) & (t <= 1 + tol / np.sqrt(L2))
        return ok & (np.linalg.norm(p - (a + np.outer(t, ab)), axis=1) <= d["size"][0] + tol)
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(d["quat"])); q = (p - np.array(d["pos"])) @ R.reshape(3, 3)
    return np.all(np.abs(q) <= np.array(d["size"]) + tol, axis=1)

if __name__ == "__main__":
    import ar5
    AXES = {v: {f"link{k + 1}": j["axis"] for k, j in enumerate(ar5.load_urdf(v, "R")["joints"])} for v in MODELS}
    out = {}
    for var in MODELS:
      out[var] = {}
      for side in "LR":
        out[var][side] = {}
        for link in LINKS:
            p = verts(side, link, var)
            prims = best_prims(p) if link == "base" else best_with_housing(p, AXES[var][link])
            cov = np.zeros(len(p), bool)
            for d in prims: cov |= inside(p, d)
            out[var][side][link] = [{k: (np.round(v, 5).tolist() if k != "type" else v) for k, v in d.items()} for d in prims]
            print(var, side, link, " + ".join(f'{d["type"]}' for d in prims), "vol %.2f L" % (1000 * sum(d["vol"] for d in prims)),
                  "coverage %.4f" % cov.mean())
    json.dump(out, open(os.path.join(H, "colliders.json"), "w"), indent=1)
    print("wrote colliders.json")
