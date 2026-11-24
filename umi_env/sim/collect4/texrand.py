"""Per-episode appearance randomisation without re-baking: edits the baked lightmap atlases in the loaded MuJoCo model
(model.tex_data) before any renderer is created.
Regions are found from the baked static meshes (world-space OBJ + UVs written by the bake): faces inside a region's box.
  regions(bake_dir)            -> {name: (atlas texture name, HxW bool mask)}   (cached as <bake_dir>/texrand_masks.npz)
  apply(model, bake_dir, spec) -> edits model.tex_data in place
spec = {"gain": float, "tint": [r,g,b],                       # whole scene: light level and colour temperature
        "regions": {"table_top": {"colour": [r,g,b] | None, "pattern": "plain"|"speckle"|"wood"|"marble", "pattern_strength": 0..1, "seed": int},
                    "walls": {"gain": float, "tint": [r,g,b]}, "floor": {...}}}"""
import os, json, numpy as np, cv2, mujoco
# region boxes in world coordinates (min, max); the scene frame is fixed by build_umi_scene.py
BOXES = {"table_top": ((-0.34, -0.32, 0.735), (0.34, 0.32, 0.75)),          # top face of the task table only
         "floor": ((-2.7, -3.5, -0.01), (2.3, 0.7, 0.01)),
         "walls": None}                                                      # special: the big wall panels (by atlas membership)
WALL_OBJECTS = ("umi_wall_back", "umi_wall_side_l", "umi_wall_side_r", "umi_wall_right", "umi_wall_above", "umi_wall_below", "umi_wall_left")
def _read_obj(path):
    V, VT, F = [], [], []
    for ln in open(path):
        if ln.startswith("v "): V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("vt "): VT.append([float(x) for x in ln.split()[1:3]])
        elif ln.startswith("f "):
            idx = [p.split("/") for p in ln.split()[1:]]
            if len(idx) >= 3:
                for k in range(1, len(idx) - 1): F.append([(int(idx[0][0]) - 1, int(idx[0][1]) - 1), (int(idx[k][0]) - 1, int(idx[k][1]) - 1), (int(idx[k + 1][0]) - 1, int(idx[k + 1][1]) - 1)])
    return np.array(V), np.array(VT), F
def regions(bake):
    cache = os.path.join(bake, "texrand_masks.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return {k: (str(z[k + "__atlas"]), z[k]) for k in z.files if not k.endswith("__atlas")}
    sc = json.load(open(os.path.join(bake, "scene.json"))); out = {}
    for name, dens, objs in sc["atlases"]:
        if name.startswith("task"): continue
        V, VT, F = _read_obj(os.path.join(bake, "mjcf", name + ".obj")); img = cv2.imread(os.path.join(bake, "mjcf", name + ".png")); H, W = img.shape[:2]
        for reg, bx in BOXES.items():
            if reg == "floor":
                if list(objs) != ["umi_floor"]: continue
                sel = F
            elif bx is None:                                                     # wall panels: faces lying in one of the four wall planes
                def onwall(p): return (0.595 < p[1] < 0.606) or (-2.61 < p[0] < -2.59) or (2.19 < p[0] < 2.21) or (-3.41 < p[1] < -3.39)   # room-side faces of the wall slabs
                sel = [f for f in F if all(onwall(V[i]) for i, _ in f)] if any(o in WALL_OBJECTS for o in objs) else []
            else:
                lo, hi = np.array(bx[0]), np.array(bx[1]); sel = [f for f in F if all((V[i] >= lo).all() and (V[i] <= hi).all() for i, _ in f)]
            if not sel: continue
            mk = np.zeros((H, W), np.uint8)
            for f in sel:
                pts = np.array([[VT[j][0] * W, (1 - VT[j][1]) * H] for _, j in f]); cv2.fillPoly(mk, [np.round(pts).astype(np.int32)], 1)
            mk = cv2.dilate(mk, np.ones((5, 5), np.uint8))                    # cover the bake margin round the islands
            key = reg if reg not in out else reg + "_" + name
            out[key] = (name, mk.astype(bool))
    np.savez_compressed(cache, **{k: v[1] for k, v in out.items()}, **{k + "__atlas": v[0] for k, v in out.items()})
    return out
def _tex(model, atlas):
    t = model.texture("t_" + atlas).id; H, W, C = model.tex_height[t], model.tex_width[t], model.tex_nchannel[t]
    return model.tex_data[model.tex_adr[t]:model.tex_adr[t] + H * W * C].reshape(H, W, C)
def _pattern(kind, shape, seed):
    """multiplicative pattern, mean about 1"""
    rng = np.random.default_rng(seed); H, W = shape
    if kind == "speckle":
        n = rng.normal(0, 1, (H // 4 + 1, W // 4 + 1)).astype(np.float32); n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 1.2), (W, H)); return 1 + 0.5 * n / (np.abs(n).max() + 1e-6)
    if kind in ("wood", "marble"):
        base = cv2.resize(cv2.GaussianBlur(rng.normal(0, 1, (H // 32 + 2, W // 32 + 2)).astype(np.float32), (0, 0), 2), (W, H))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); ang = rng.uniform(0, np.pi); u = xx * np.cos(ang) + yy * np.sin(ang)
        f = rng.uniform(0.02, 0.05) if kind == "wood" else rng.uniform(0.004, 0.01)
        p = np.sin(u * f * 2 * np.pi + base * (6 if kind == "wood" else 14)); return 1 + 0.5 * p
    return np.ones(shape, np.float32)
_OBJ_MASK = {}
def object_mask(bake, name, shape):
    """texels of one task object in the task atlas (from the UVs of its baked mesh)"""
    key = (bake, name)
    if key not in _OBJ_MASK:
        p_ = os.path.join(bake, "mjcf", "dyn_" + name + ".obj"); mk = np.zeros(shape, np.uint8)
        if os.path.exists(p_):
            V, VT, F = _read_obj(p_); H, W = shape
            for f in F:
                pts = np.array([[VT[j][0] * W, (1 - VT[j][1]) * H] for _, j in f]); cv2.fillPoly(mk, [np.round(pts).astype(np.int32)], 1)
            mk = cv2.dilate(mk, np.ones((3, 3), np.uint8))
        _OBJ_MASK[key] = mk.astype(bool)
    return _OBJ_MASK[key]
def recolour_objects(model, bake, objs, atlas="task_0"):
    """per-episode colourways of the shoes and the box. objs = {body name: {"light": [r,g,b] | None, "dark": [r,g,b] | None,
    "tint": [r,g,b], "gain": float}}: light, unsaturated texels (white leather, white board) take the "light" colour, near-black
    texels (stripes, collar) the "dark" colour, then everything is tinted. The baked shading is kept."""
    if not objs: return
    T = _tex(model, atlas); H, W = T.shape[:2]
    for name, o in objs.items():
        mk = object_mask(bake, name, (H, W)); mm = mk[::-1] if FLIP else mk
        if not mm.any(): continue
        px = T[mm].astype(np.float32)[:, :3]; mx, mn = px.max(1), px.min(1); sat = (mx - mn) / np.maximum(mx, 1.0)
        if o.get("light") is not None: sel = (mx > 135) & (sat < 0.22); px[sel] = px[sel] * np.array(o["light"], np.float32)
        if o.get("hue_deg"):                                           # coloured parts (stripes, insole, printed artwork): rotate the hue
            sel = (sat > 0.3) & (mx > 60)
            if sel.any():
                hsv = cv2.cvtColor(np.clip(px[sel], 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2HSV)[0].astype(np.int32); hsv[:, 0] = (hsv[:, 0] + int(round(float(o["hue_deg"]) / 2))) % 180
                px[sel] = cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0].astype(np.float32)
        if o.get("dark") is not None: sel = mx < 95; px[sel] = (0.35 + px[sel].mean(1, keepdims=True) / 110.0) * np.array(o["dark"], np.float32) * 255.0
        px = px * float(o.get("gain", 1.0)) * np.array(o.get("tint", [1, 1, 1]), np.float32); T[mm, :3] = np.clip(px, 0, 255).astype(np.uint8)
def apply(model, bake, spec):
    if not spec: return
    recolour_objects(model, bake, spec.get("objects"))
    R = regions(bake); g = float(spec.get("gain", 1.0)); tint = np.array(spec.get("tint", [1, 1, 1]), np.float32)
    for name, rs in spec.get("regions", {}).items():
        for key, (atlas, mk) in R.items():
            if key != name and not key.startswith(name + "_"): continue
            T = _tex(model, atlas); mm = mk[::-1] if FLIP else mk; px = T[mm].astype(np.float32)
            if rs.get("colour") is not None:                                   # re-colour: keep the baked shading, replace the hue
                lum = px.mean(1, keepdims=True); mean = max(float(lum.mean()), 1.0); col = np.array(rs["colour"], np.float32) * 255.0
                px = lum / mean * col
            px = px * float(rs.get("gain", 1.0)) * np.array(rs.get("tint", [1, 1, 1]), np.float32)
            if rs.get("pattern", "plain") != "plain":
                pat = _pattern(rs["pattern"], mk.shape, int(rs.get("seed", 0))); pat = (pat[::-1] if FLIP else pat)[mm]
                px = px * (1 + float(rs.get("pattern_strength", 0.3)) * (pat[:, None] - 1))
            T[mm] = np.clip(px, 0, 255).astype(np.uint8)
    if g != 1.0 or not np.allclose(tint, 1):
        for t in range(model.ntex):
            a0 = model.tex_adr[t]; n = model.tex_height[t] * model.tex_width[t] * model.tex_nchannel[t]
            if model.tex_nchannel[t] != 3: continue
            d_ = model.tex_data[a0:a0 + n].reshape(-1, 3).astype(np.float32) * g * tint; model.tex_data[a0:a0 + n] = np.clip(d_, 0, 255).astype(np.uint8).ravel()
FLIP = False     # model.tex_data rows are in PNG order (checked with the self-test below: FLIP=False paints the right surfaces)
if __name__ == "__main__":
    import sys
    os.environ.setdefault("MUJOCO_GL", "egl"); bake = sys.argv[1]; from PIL import Image
    for flip in (True, False):
        FLIP = flip; m = mujoco.MjModel.from_xml_path(os.path.join(bake, "scene.xml")); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        apply(m, bake, {"regions": {"table_top": {"colour": [0.9, 0.1, 0.1]}, "walls": {"tint": [0.3, 1.0, 0.3]}, "floor": {"tint": [0.4, 0.4, 1.6]}}})
        r = mujoco.Renderer(m, 540, 960); r.update_scene(d, camera="ext_wide"); Image.fromarray(r.render()).save("/tmp/texrand_flip%d.png" % flip); r.close()
    print({k: (v[0], int(v[1].sum())) for k, v in regions(bake).items()})
