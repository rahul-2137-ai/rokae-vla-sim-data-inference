"""Low-top white court sneaker with three black side stripes (modelled for the UMI scene from the teleop reference frames).
court_sneaker(side, L) -> mesh.  Local frame: x heel->toe (centred), y lateral, z up, origin on the ground under the centre.
Parts: cupsole with groove line, lofted upper with real collar + throat openings and black lining, padded collar roll,
tongue with label, 6 lace bars + bow, eyelets, heel-tab mark, insole with sticker."""
import bpy, bmesh, math, os
from math import pi, sin, cos, sqrt, radians
from mathutils import Vector
import scene_lib as L_
from scene_lib import new_mat, nd, lk, mth, mix, simple, noisy

def _ss(a, b, t):
    t = max(0.0, min(1.0, (t - a) / (b - a))); return t * t * (3 - 2 * t)
def _interp(ctrl, u):
    for (u0, w0), (u1, w1) in zip(ctrl, ctrl[1:]):
        if u <= u1:
            t = (u - u0) / (u1 - u0); t = t * t * (3 - 2 * t); return w0 + (w1 - w0) * t
    return ctrl[-1][1]

# extra colourways (same model, own materials + textures written by make_shoe_tex.py as shoe_*_<cw>.png).
# sole = (rubber, groove line), outsole / lining / lace = (colour a, colour b) of the noisy materials
COLOURWAYS = {
    "black": dict(look="black upper, white stripes, white sole", sole=((0.84, 0.84, 0.82), (0.50, 0.50, 0.49)), outsole=((0.10, 0.10, 0.105), (0.06, 0.06, 0.065)),
                  lining=((0.14, 0.14, 0.15), (0.20, 0.20, 0.21)), lace=((0.88, 0.88, 0.86), (0.76, 0.76, 0.74))),
    "red": dict(look="white upper, red stripes, red collar, white sole with red line", sole=((0.84, 0.84, 0.82), (0.55, 0.05, 0.05)), outsole=((0.50, 0.06, 0.05), (0.38, 0.04, 0.04)),
                lining=((0.40, 0.025, 0.03), (0.50, 0.04, 0.045)), lace=((0.88, 0.88, 0.86), (0.76, 0.76, 0.74))),
    "grey": dict(look="grey upper, white stripes, navy collar, gum sole", sole=((0.60, 0.42, 0.24), (0.36, 0.23, 0.12)), outsole=((0.50, 0.34, 0.18), (0.40, 0.26, 0.13)),
                 lining=((0.02, 0.035, 0.11), (0.035, 0.055, 0.15)), lace=((0.82, 0.82, 0.81), (0.70, 0.70, 0.69))),
}
_MATS_CW = {}
def _materials_cw(cw):
    """materials of one extra colourway; separate datablocks, the default ones are never touched"""
    if cw in _MATS_CW: return _MATS_CW[cw]
    C = COLOURWAYS[cw]; R = {}; tex = lambda fn: os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex", fn)
    def img_mat(name, fn, rough, emit=0.0):
        m, nt, b = new_mat(name); uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
        t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(tex(fn), check_existing=True)
        t.extension = "EXTEND"; lk(nt, uv.outputs["UV"], t.inputs["Vector"]); lk(nt, t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = rough
        if emit: lk(nt, t.outputs["Color"], b.inputs["Emission"]); b.inputs["Emission Strength"].default_value = emit
        return m, nt, b
    m, nt, b = img_mat("court_%s_upper" % cw, "shoe_upper_%s.png" % cw, 0.42); b.inputs["Specular"].default_value = 0.35
    grain = L_.tnoise(nt, nd(nt, "ShaderNodeTexCoord").outputs["Object"], 900, 3, 0.6)
    L_.bump(nt, b, mth(nt, "MULTIPLY", grain, 0.15), 0.25, 0.0006)
    R["upper"] = m
    m, nt, b = new_mat("court_%s_sole" % cw)
    uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"; s = nd(nt, "ShaderNodeSeparateXYZ"); lk(nt, uv.outputs["UV"], s.inputs[0])
    g = mth(nt, "LESS_THAN", mth(nt, "ABSOLUTE", mth(nt, "SUBTRACT", s.outputs["Y"], 0.64)), 0.035)
    lk(nt, mix(nt, g, C["sole"][0], C["sole"][1]), b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.5
    R["sole"] = m
    R["outsole"] = noisy("court_%s_outsole" % cw, C["outsole"][0], C["outsole"][1], 120, (0.6, 0.8), bump_s=0.4)
    R["lining"] = noisy("court_%s_lining" % cw, C["lining"][0], C["lining"][1], 400, (0.85, 0.95), bump_s=0.25)
    R["lace"] = noisy("court_%s_lace" % cw, C["lace"][0], C["lace"][1], 1500, (0.75, 0.9), bump_s=0.5)
    R["eyelet"] = simple("court_%s_eyelet" % cw, (0.62, 0.63, 0.65), 0.4, metal=0.8)
    R["label"] = img_mat("court_%s_tongue_label" % cw, "shoe_label_%s.png" % cw, 0.7)[0]
    R["mark"] = simple("court_%s_heel_mark" % cw, (0.03, 0.03, 0.035), 0.6)
    for nm in ("insole", "insole_sticker"):
        R[nm] = img_mat("court_%s_%s" % (cw, nm), "shoe_%s_%s.png" % ("insole_plain" if nm == "insole" else nm, cw), 0.85, emit=0.5)[0]
    _MATS_CW[cw] = R; return R

_MATS = {}
def materials(colourway=None):
    if colourway: return _materials_cw(colourway)
    if _MATS: return _MATS
    # upper: white synthetic leather; stripes + stitch lines drawn in (u, v) space stored in the "UVMap" layer
    m, nt, b = new_mat("court_upper_white_striped")
    uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
    t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex", "shoe_upper.png"), check_existing=True)
    t.extension = "EXTEND"; lk(nt, uv.outputs["UV"], t.inputs["Vector"])
    P = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    grain = L_.tnoise(nt, P, 900, 3, 0.6)
    lk(nt, t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.42; b.inputs["Specular"].default_value = 0.35
    L_.bump(nt, b, mth(nt, "MULTIPLY", grain, 0.15), 0.25, 0.0006)
    _MATS["upper"] = m
    # sole: white rubber with a darker groove line round the sidewall
    m, nt, b = new_mat("court_sole_white_rubber")
    uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"; s = nd(nt, "ShaderNodeSeparateXYZ"); lk(nt, uv.outputs["UV"], s.inputs[0])
    g = mth(nt, "LESS_THAN", mth(nt, "ABSOLUTE", mth(nt, "SUBTRACT", s.outputs["Y"], 0.64)), 0.035)
    lk(nt, mix(nt, g, (0.84, 0.84, 0.82), (0.50, 0.50, 0.49)), b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.5
    _MATS["sole"] = m
    _MATS["outsole"] = noisy("court_outsole_grey", (0.62, 0.62, 0.60), (0.50, 0.50, 0.48), 120, (0.6, 0.8), bump_s=0.4)
    _MATS["lining"] = noisy("court_lining_black", (0.018, 0.018, 0.022), (0.035, 0.035, 0.04), 400, (0.85, 0.95), bump_s=0.25)
    _MATS["lace"] = noisy("court_lace_white", (0.88, 0.88, 0.86), (0.76, 0.76, 0.74), 1500, (0.75, 0.9), bump_s=0.5)
    _MATS["eyelet"] = simple("court_eyelet", (0.62, 0.63, 0.65), 0.4, metal=0.8)
    m, nt, b = new_mat("court_tongue_label"); uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
    t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex", "shoe_label.png"), check_existing=True)
    t.extension = "EXTEND"; lk(nt, uv.outputs["UV"], t.inputs["Vector"]); lk(nt, t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.7
    _MATS["label"] = m
    _MATS["mark"] = simple("court_heel_mark", (0.03, 0.03, 0.035), 0.6)
    # insole: dark sock liner with an orange size sticker near the heel
    for nm, fn in (("insole", "shoe_insole_plain.png"), ("insole_sticker", "shoe_insole_sticker.png")):
        m, nt, b = new_mat("court_" + nm); uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
        t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex", fn), check_existing=True)
        t.extension = "EXTEND"; lk(nt, uv.outputs["UV"], t.inputs["Vector"]); lk(nt, t.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.85
        lk(nt, t.outputs["Color"], b.inputs["Emission"]); b.inputs["Emission Strength"].default_value = 0.5      # stays readable inside the dark shoe after baking
        _MATS[nm] = m
    m = _MATS["insole"]
    _MATS["insole"] = m
    return _MATS

_CACHE = {}
def court_sneaker(side=1, L=0.27, lod="hi", loose=True, colourway=None):
    """loose=False: no lace ends hanging over the sides (for the shoes the robot grasps).
    colourway: None = white / black stripes, or a key of COLOURWAYS (own materials and textures, same geometry)"""
    key = (side, round(L, 3), lod, loose) + ((colourway,) if colourway else ())
    if key in _CACHE: return _CACHE[key]
    M = materials(colourway); k = L / 0.27; hi = lod == "hi"
    UP, SO, OUT, LIN, LAC, EYE, LAB, MRK, INS = range(9)
    mats = [M["upper"], M["sole"], M["outsole"], M["lining"], M["lace"], M["eyelet"], M["label"], M["mark"], M["insole_sticker"] if side < 0 else M["insole"]]
    hw_ctrl = [(0.0, 0.130), (0.14, 0.144), (0.40, 0.146), (0.66, 0.188), (0.84, 0.182), (1.0, 0.162)]
    def shrink(u):
        if u < 0.11: return sqrt(max(0.0, 1 - ((0.11 - u) / 0.11) ** 2))
        if u > 0.74: return max(0.0, 1 - ((u - 0.74) / 0.26) ** 2.3) ** 0.5
        return 1.0
    hw = lambda u: _interp(hw_ctrl, u) * L * shrink(u)
    cen = lambda u: side * 0.011 * L * sin(pi * u)
    hs = lambda u: (0.026 - 0.004 * _ss(0.35, 0.85, u)) * k                 # sole wall height
    spring = lambda u: 0.007 * k * _ss(0.74, 1.0, u) ** 2                    # toe spring
    X = lambda u: (u - 0.5) * L
    # collar / throat opening in (u, v)
    UC, RU, RV = 0.215, 0.170, 0.70
    SLOT_V, SLOT_U1 = 0.185, 0.745
    def opening(u, v):
        if ((u - UC) / RU) ** 2 + (v / RV) ** 2 < 1.0: return True
        if UC < u < SLOT_U1 - SLOT_V * 0.25 and abs(v) < SLOT_V: return True
        return ((u - (SLOT_U1 - SLOT_V * 0.25)) / (SLOT_V * 0.25)) ** 2 + (v / SLOT_V) ** 2 < 1.0 and u >= SLOT_U1 - SLOT_V * 0.25
    rim_ctrl = [(0.0, 0.084), (0.10, 0.079), (0.22, 0.066), (0.36, 0.076), (0.46, 0.087)]      # collar rim height
    ridge_ctrl = [(0.44, 0.093), (0.55, 0.087), (0.70, 0.072), (0.85, 0.058), (0.95, 0.047), (1.0, 0.032)]
    E2 = 0.80
    def vc(u):          # half-opening of the collar ellipse at u (0 outside)
        t = 1 - ((u - UC) / RU) ** 2
        return RV * sqrt(t) if t > 0 else 0.0
    def height(u):      # virtual ridge height above the sole so that the collar rim lands on rim_ctrl
        r = _interp(ridge_ctrl, max(u, 0.44)) * k - hs(u)
        if u < 0.47:
            v = min(max(vc(u), 0.30), 0.70); rc = (_interp(rim_ctrl, u) * k - hs(u)) / cos(v * pi / 2) ** E2
            w = _ss(0.40, 0.47, u); return rc * (1 - w) + r * w
        return r
    def e1(u): return 0.55 + 0.30 * _ss(0.45, 0.9, u)
    def surf(u, v, scale=1.0, lift=0.0):
        ph = v * pi / 2; a = (hw(u) - 0.0025 * k * shrink(u)) * scale
        y = a * (1 if v >= 0 else -1) * abs(sin(ph)) ** e1(u)
        z = hs(u) + spring(u) + height(u) * scale * abs(cos(ph)) ** E2 + lift
        return Vector((X(u), cen(u) + y, z))
    def normal(u, v, scale=1.0):
        du, dv = 0.004, 0.01
        n = (surf(u + du, v, scale) - surf(u - du, v, scale)).cross(surf(u, v + dv, scale) - surf(u, v - dv, scale))
        n.normalize(); return n if n.z >= 0 or abs(v) > 0.9 else -n
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    # ---------------- upper shell
    NU, NV = (160, 64) if hi else (48, 24)
    us = [i / NU for i in range(NU + 1)]; vs = [-1 + 2 * j / NV for j in range(NV + 1)]
    grid = [[bm.verts.new(surf(u, v)) for v in vs] for u in us]
    up_faces = []
    for i in range(NU):
        for j in range(NV):
            uc_, vc_ = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
            if opening(uc_, vc_): continue
            try: f = bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
            except ValueError: continue
            f.material_index = UP; up_faces.append(f)
            for lp, (a, b_) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))): lp[uvl].uv = (us[a], (-side * vs[b_]) * 0.5 + 0.5)
    # inner lining shell (3 mm inside) + rim bridge
    T = 0.003 * k
    inner = {}
    for f in up_faces:
        if min(lp[uvl].uv.x for lp in f.loops) > 0.78: continue            # nothing to see inside the toe box
        if max(lp[uvl].uv.x for lp in f.loops) < 0.035: continue           # heel seam: outer skin only
        vsn = []
        for lp in f.loops:
            v = lp.vert
            if v not in inner:
                uu, vv = lp[uvl].uv.x, -side * (lp[uvl].uv.y * 2 - 1)
                inner[v] = bm.verts.new(surf(uu, vv) - normal(max(uu, 0.03), vv) * T * _ss(1.0, 0.80, uu) if uu < 0.80 else v.co.copy())
            vsn.append(inner[v])
        try:
            nf = bm.faces.new(vsn[::-1]); nf.material_index = LIN
        except ValueError: pass
    for e in [e for e in bm.edges if len(e.link_faces) == 1 and e.verts[0] in inner and e.verts[1] in inner]:
        a, b_ = e.verts
        if a.co.z < hs(0.5) + spring(1.0) + 0.012 * k and b_.co.z < hs(0.5) + spring(1.0) + 0.012 * k: continue      # bottom edge: closed by the sole
        if min(a.co.x, b_.co.x) < X(0.04) or max(a.co.x, b_.co.x) > X(0.79): continue                              # heel seam / toe: not part of the opening rim
        try: nf = bm.faces.new((a, b_, inner[b_], inner[a])); nf.material_index = LIN
        except ValueError: pass
    # ---------------- sole: outline rings
    NO = 72 if hi else 28
    ring_u = [0.5 - 0.5 * cos(pi * i / NO) for i in range(NO + 1)]
    outline = [(u, 1) for u in ring_u] + [(u, -1) for u in ring_u[-2:0:-1]]
    def sole_pt(u, sg, fz, bulge):
        w = hw(u) + bulge; return Vector((X(u) + (0.002 * k * (1 if u > 0.5 else -1) * (1 - shrink(u)) if bulge else 0), cen(u) + sg * w, spring(u) * (1 - fz * 0.0) + hs(u) * fz))
    levels = [(0.0, -0.002), (0.10, 0.0005), (0.5, 0.0012), (0.9, 0.0008), (1.0, -0.0005)]
    rings = [[bm.verts.new(sole_pt(u, sg, fz, bg * k)) for u, sg in outline] for fz, bg in levels]
    n = len(outline)
    for a, b_ in zip(rings, rings[1:]):
        for i in range(n):
            f = bm.faces.new((a[i], a[(i + 1) % n], b_[(i + 1) % n], b_[i])); f.material_index = SO
    def cap(ring, mi, flip, dz=0.0):
        half = NO
        for i in range(1, half):
            a, b_, c, d = ring[i - 1] if i > 1 else ring[0], ring[i], ring[(n - i) % n], ring[(n - i + 1) % n]
            vs_ = [ring[i - 1], ring[i], ring[(n - i) % n], ring[(n - i + 1) % n]] if i > 1 else [ring[0], ring[1], ring[n - 1]]
            try: f = bm.faces.new(vs_[::-1] if flip else vs_); f.material_index = mi
            except ValueError: pass
        try: f = bm.faces.new([ring[half - 1], ring[half], ring[half + 1]][::-1] if flip else [ring[half - 1], ring[half], ring[half + 1]]); f.material_index = mi
        except ValueError: pass
    cap(rings[0], OUT, True)
    # footbed / insole a little below the sole rim, inside the upper
    ins = [bm.verts.new(Vector((X(u), cen(u) + sg * max(hw(u) - 0.006 * k, 0.0), spring(u) + hs(u) + 0.003 * k))) for u, sg in outline]
    cap(ins, INS, False)
    cap(rings[-1], SO, False)
    # ---------------- padded collar roll (black) round the back of the opening
    def tube(path, r, mi, seg=8, flat=1.0, close=False):
        m = len(path); loops = []
        for i, p in enumerate(path):
            t = (path[min(i + 1, m - 1)] - path[max(i - 1, 0)]).normalized()
            a = t.cross(Vector((0, 0, 1))); a = a.normalized() if a.length > 1e-6 else Vector((1, 0, 0)); b_ = t.cross(a).normalized()
            loops.append([bm.verts.new(p + a * r * cos(2 * pi * q / seg) + b_ * r * flat * sin(2 * pi * q / seg)) for q in range(seg)])
        for A, B in zip(loops, loops[1:]):
            for q in range(seg):
                f = bm.faces.new((A[q], A[(q + 1) % seg], B[(q + 1) % seg], B[q])); f.material_index = mi
        for lp in (loops[0], loops[-1]):
            try: f = bm.faces.new(lp); f.material_index = mi
            except ValueError: pass
    NC = 40 if hi else 16
    path = []
    for i in range(NC + 1):
        th = radians(28) + (2 * pi - radians(56)) * i / NC                  # leave the front (throat) open
        u, v = UC + RU * cos(th) * 0.99, RV * sin(th) * 0.99
        path.append(surf(u, v) - normal(u, v) * 0.002 * k + Vector((0, 0, 0.0005 * k)))
    tube(path, 0.0036 * k, LIN, 10 if hi else 6, 0.9)
    # ---------------- tongue (white outside, black lining underneath) + label
    TU0, TU1, TV = 0.335, 0.775, 0.225
    NTu, NTv = (28, 10) if hi else (10, 4)
    def tongue_pt(u, v, d=0.0):
        v = v * (1 - 0.12 * _ss(0.40, 0.335, u))            # rounded, slightly narrower free end
        lift = 0.012 * k * _ss(0.47, 0.335, u) + 0.004 * k * (1 - (v / TV) ** 2) * _ss(0.50, 0.36, u)
        uu = max(u, 0.40)
        p = surf(uu, v, 0.955, lift); p.x = X(u)                              # the free end lies back over the front of the opening
        return p - normal(uu, v, 0.955) * d
    tg = [[bm.verts.new(tongue_pt(TU0 + (TU1 - TU0) * i / NTu, -TV + 2 * TV * j / NTv)) for j in range(NTv + 1)] for i in range(NTu + 1)]
    tb = [[bm.verts.new(tongue_pt(TU0 + (TU1 - TU0) * i / NTu, -TV + 2 * TV * j / NTv, 0.004 * k)) for j in range(NTv + 1)] for i in range(NTu + 1)]
    for i in range(NTu):
        for j in range(NTv):
            f = bm.faces.new((tg[i][j], tg[i + 1][j], tg[i + 1][j + 1], tg[i][j + 1])); f.material_index = UP
            for lp in f.loops: lp[uvl].uv = (0.93, 0.5)                    # plain white area of the upper material
            f.normal_update()
            if f.normal.z < 0: f.normal_flip()
            f = bm.faces.new((tb[i][j + 1], tb[i + 1][j + 1], tb[i + 1][j], tb[i][j])); f.material_index = LIN
            f.normal_update()
            if f.normal.z > 0: f.normal_flip()
    for j in range(NTv):                                                  # top edge of the tongue
        f = bm.faces.new((tg[0][j + 1], tb[0][j + 1], tb[0][j], tg[0][j])); f.material_index = UP
        for lp in f.loops: lp[uvl].uv = (0.93, 0.5)
    for i in range(NTu):
        for j0, j1 in ((0, 0), (NTv, NTv)):
            vs_ = (tg[i][j0], tb[i][j0], tb[i + 1][j0], tg[i + 1][j0])
            try: f = bm.faces.new(vs_ if j0 else vs_[::-1]); f.material_index = LIN
            except ValueError: pass
    def patch(u0, u1, v0, v1, mi, off, nu=4, nv=4, fn=None):
        fn = fn or (lambda u, v: surf(u, v) + normal(u, v) * off)
        g = [[bm.verts.new(fn(u0 + (u1 - u0) * i / nu, v0 + (v1 - v0) * j / nv)) for j in range(nv + 1)] for i in range(nu + 1)]
        for i in range(nu):
            for j in range(nv):
                f = bm.faces.new((g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1])); f.material_index = mi
                for lp, (a_, b2) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))): lp[uvl].uv = (1 - b2 / nv, a_ / nu)
    patch(0.345, 0.455, -0.19, 0.19, LAB, 0, fn=lambda u, v: tongue_pt(u, v, -0.0006 * k))
    # ---------------- laces: 6 flat bars across the throat, eyelets, bow
    EV = 0.275; eus = [0.480 + 0.049 * i for i in range(6)]
    for u in eus:
        nb = 10 if hi else 5; w = 0.0034 * k; t = 0.0016 * k
        pts = [(-EV + 2 * EV * j / nb) for j in range(nb + 1)]
        A = [bm.verts.new(surf(u - w / L, v, 1.0) + normal(u, v) * (t + 0.0035 * k * (1 - (v / EV) ** 4))) for v in pts]
        B = [bm.verts.new(surf(u + w / L, v, 1.0) + normal(u, v) * (t + 0.0035 * k * (1 - (v / EV) ** 4))) for v in pts]
        A0 = [bm.verts.new(surf(u - w / L, v, 1.0) + normal(u, v) * (0.0035 * k * (1 - (v / EV) ** 4) - 0.0002)) for v in pts]
        B0 = [bm.verts.new(surf(u + w / L, v, 1.0) + normal(u, v) * (0.0035 * k * (1 - (v / EV) ** 4) - 0.0002)) for v in pts]
        for j in range(nb):
            for q in ((A[j], B[j], B[j + 1], A[j + 1]), (A0[j], A[j], A[j + 1], A0[j + 1]), (B[j], B0[j], B0[j + 1], B[j + 1])):
                f = bm.faces.new(q); f.material_index = LAC
        for sg in (-1, 1):                                                # eyelets
            c = surf(u, sg * EV) + normal(u, sg * EV) * 0.0004; nn = normal(u, sg * EV)
            a = nn.cross(Vector((1, 0, 0))).normalized(); b_ = nn.cross(a)
            ring = [bm.verts.new(c + (a * cos(2 * pi * q / 10) + b_ * sin(2 * pi * q / 10)) * 0.0036 * k) for q in range(10)]
            f = bm.faces.new(ring); f.material_index = EYE
    if hi and loose:                                                      # loose lace ends: from the top eyelets over the sides down to the table
        for sg, reach, back in ((1, 0.030, 0.035), (-1, 0.022, 0.060)):
            p0 = surf(eus[0], sg * EV) + normal(eus[0], sg * EV) * 0.004 * k
            p1 = surf(eus[0] - 0.03, sg * 0.62) + normal(eus[0] - 0.03, sg * 0.62) * 0.004 * k
            p2 = surf(eus[0] - 0.05, sg * 0.97) + normal(eus[0] - 0.05, sg * 0.97) * 0.006 * k
            yo = cen(eus[0]) + sg * (hw(eus[0]) + reach * k)
            ground = [Vector((X(eus[0] - 0.07 - back * t_ / 0.06 * 0.2) , yo + sg * 0.012 * k * sin(3.0 * t_ / 0.06) , 0.0022 * k)) for t_ in [0.06 * i / 6 for i in range(7)]]
            mid = Vector((X(eus[0] - 0.06), yo - sg * 0.004 * k, 0.5 * (p2.z + spring(0.4))))
            pts = [p0, p1, p2, mid] + ground
            sm = []                                                      # Catmull-Rom resample for a smooth ribbon
            for i in range(len(pts) - 1):
                a0, a1, a2, a3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
                for t_ in (0.0, 0.25, 0.5, 0.75):
                    sm.append(0.5 * ((2 * a1) + (-a0 + a2) * t_ + (2 * a0 - 5 * a1 + 4 * a2 - a3) * t_ ** 2 + (-a0 + 3 * a1 - 3 * a2 + a3) * t_ ** 3))
            sm.append(pts[-1]); tube(sm, 0.0019 * k, LAC, 6, 0.55)
        tube([surf(eus[0], -0.06) + normal(eus[0], -0.06) * 0.0075 * k, surf(eus[0], 0.06) + normal(eus[0], 0.06) * 0.0075 * k], 0.0028 * k, LAC, 8, 0.7)
    # ---------------- finish
    # consistent outward normals: MuJoCo and the web viewer cull back faces
    bm.normal_update()
    for f in bm.faces:
        c = f.calc_center_median(); n = f.normal; mi = f.material_index
        uu = min(max(c.x / L + 0.5, 0.06), 0.90); rad = Vector((c.x - X(uu), c.y - cen(uu), 0.0))
        if mi == INS:
            for lp in f.loops: lp[uvl].uv = (lp.vert.co.x / L + 0.5, (lp.vert.co.y - cen(min(max(lp.vert.co.x / L + 0.5, 0), 1))) / 0.12 + 0.5)
        if mi == SO:
            for lp in f.loops:
                u_ = min(max(lp.vert.co.x / L + 0.5, 0.0), 1.0); lp[uvl].uv = (0.0, (lp.vert.co.z - spring(u_)) / hs(u_))
        if mi == INS: bad = n.z < 0
        elif mi == OUT: bad = n.z > 0
        elif mi == MRK: bad = n.x > 0
        elif mi == SO: bad = (n.z < 0) if abs(n.z) > 0.7 else (n.dot(rad) < 0)
        elif mi in (LAC, EYE, LAB): bad = n.z < -0.3
        else: bad = False
        if bad: f.normal_flip()
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges[:])
    bad = [f for f in bm.faces if f.calc_area() < 1e-10]
    if bad: bmesh.ops.delete(bm, geom=bad, context="FACES")
    mnx = min(v.co.x for v in bm.verts); mxx = max(v.co.x for v in bm.verts); mnz = min(v.co.z for v in bm.verts)
    bmesh.ops.translate(bm, vec=(-(mnx + mxx) / 2, 0, -mnz), verts=bm.verts)
    me = bpy.data.meshes.new("court_sneaker_%s_%d_%s%s%s" % ("R" if side > 0 else "L", int(L * 1000), lod, "" if loose else "_tidy", "_" + colourway if colourway else ""))
    bm.to_mesh(me); bm.free()
    for m in mats: me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
    me.use_auto_smooth = True; me.auto_smooth_angle = radians(55)
    _CACHE[key] = me
    return me
