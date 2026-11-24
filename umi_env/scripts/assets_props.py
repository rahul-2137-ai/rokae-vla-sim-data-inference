"""Props for the UMI room: retail shoe boxes (base + lid, printed), corrugated cartons with flaps, folding table,
orange bowl. All built in bmesh with UVs; meshes are cached so instances share data."""
import bpy, bmesh, os, math, random
from math import pi, radians, sin, cos
from mathutils import Vector, Matrix, Euler
import scene_lib as L, packing_v2 as P2
from scene_lib import new_mat, nd, lk, mth, mix, simple, noisy
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tex")
_M, _C = {}, {}
_MB = {}            # board_box materials (kept out of _M: mats() fills _M only when it is empty)

def img_mat(name, fname, rough=0.55, emit=0.0):
    m, nt, b = new_mat(name)
    uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
    t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(TEX, fname), check_existing=True); t.extension = "EXTEND"
    lk(nt, uv.outputs["UV"], t.inputs["Vector"]); b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Base Color"].default_value = (0, 0, 0, 1); lk(nt, t.outputs["Color"], b.inputs["Emission"]); b.inputs["Emission Strength"].default_value = emit
    else:
        lk(nt, t.outputs["Color"], b.inputs["Base Color"])
    return m

def mats():
    if _M: return _M
    _M["kraft"] = P2.kraft("prop_kraft", (0.66, 0.42, 0.28))
    _M["kraft_in"] = P2.kraft("prop_kraft_inner", (0.42, 0.25, 0.15))
    _M["kraft_light"] = P2.kraft("prop_kraft_light", (0.72, 0.50, 0.30))
    # cut edge of corrugated board: darker, with flute lines
    m, nt, b = new_mat("prop_corrugated_edge"); P = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    w = nd(nt, "ShaderNodeTexWave"); w.inputs["Scale"].default_value = 260; lk(nt, P, w.inputs["Vector"])
    lk(nt, mix(nt, w.outputs["Fac"], (0.36, 0.25, 0.14), (0.52, 0.38, 0.22)), b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.9
    _M["edge"] = m
    _M["tape"] = simple("prop_packing_tape", (0.62, 0.47, 0.25), 0.4, spec=0.6)
    _M["carton_print"] = img_mat("prop_carton_print", "carton_print.png", 0.85)
    for c in ("red", "blue", "white", "black"):
        for part in ("top", "side", "end"):
            _M["rbox_%s_%s" % (c, part)] = img_mat("prop_rbox_%s_%s" % (c, part), "rbox_%s_%s.png" % (c, part))
    _M["rbox_board"] = simple("prop_rbox_greyboard", (0.55, 0.53, 0.50), 0.85)
    _M["white_lam"] = noisy("prop_table_white_laminate", (0.52, 0.63, 0.71), (0.48, 0.59, 0.67), 5.0, (0.40, 0.52), bump_s=0.008)
    _M["lam_edge"] = simple("prop_table_edge_band", (0.70, 0.71, 0.72), 0.5)
    _M["steel"] = noisy("prop_table_steel_black", (0.02, 0.02, 0.023), (0.05, 0.05, 0.055), 60, (0.42, 0.6), metal=0.5, bump_s=0.05)
    _M["foot"] = simple("prop_table_foot_rubber", (0.02, 0.02, 0.02), 0.8)
    _M["orange"] = simple("prop_bowl_orange", (0.70, 0.11, 0.03), 0.45)
    return _M

def _mesh(bm, name, materials, angle=35):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for m in materials: me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
    me.use_auto_smooth = True; me.auto_smooth_angle = radians(angle); return me

def _join(parts, name, materials):
    """parts: list of (mesh, Matrix, material index remap dict or None)"""
    bm = bmesh.new()
    for me, mx, remap in parts:
        tmp = bmesh.new(); tmp.from_mesh(me); bmesh.ops.transform(tmp, matrix=mx, verts=tmp.verts)
        if remap:
            for f in tmp.faces: f.material_index = remap.get(f.material_index, f.material_index)
        t2 = bpy.data.meshes.new("tmp"); tmp.to_mesh(t2); tmp.free(); bm.from_mesh(t2); bpy.data.meshes.remove(t2)
    return _mesh(bm, name, materials)

# ---------------------------------------------------------------- retail shoe box (two-piece, printed)
def retail_parts(colour, size=(0.31, 0.19, 0.11), lid_h=0.032):
    """-> (base mesh, lid mesh, material list). Lid local origin = its bottom rim centre."""
    key = ("rparts", colour, size, lid_h)
    if key in _C: return _C[key]
    M = mats(); Lx, Wy, H = size; t = 0.002
    ml = [M["rbox_%s_side" % colour], M["rbox_%s_end" % colour], M["rbox_%s_top" % colour], M["rbox_board"]]
    base = P2.hollow_box("rbox_%s_base_%d" % (colour, int(Lx * 1000)), Lx, Wy, H, t, "top", {"-y": 0, "+y": 0, "+x": 1, "-x": 1, "bottom": 3, "top": 3}, 3, 3)
    lid = P2.hollow_box("rbox_%s_lid_%d" % (colour, int(Lx * 1000)), Lx + 0.006, Wy + 0.006, lid_h, t, "bottom", {"-y": 0, "+y": 0, "+x": 1, "-x": 1, "top": 2, "bottom": 3}, 3, 3)
    for me in (base, lid):
        for m in ml: me.materials.append(m)
    _C[key] = (base, lid, ml); return _C[key]

def retail_box(colour, size=(0.31, 0.19, 0.11), lid_h=0.032):
    """closed box as one mesh (static clutter)"""
    key = ("rbox", colour, size, lid_h)
    if key in _C: return _C[key]
    base, lid, ml = retail_parts(colour, size, lid_h)
    _C[key] = _join([(base, Matrix.Identity(4), None), (lid, Matrix.Translation((0, 0, size[2] - lid_h + 0.003)), None)], "rbox_%s_closed_%d" % (colour, int(size[0] * 1000)), ml)
    return _C[key]

# ---------------------------------------------------------------- corrugated carton with flaps
def carton(size, flaps=(0, 0, 0, 0), board=0.004, name=None, light=False, printed=False, tape=False, closed=False):
    """size (Lx, Wy, H). flaps = opening angle in degrees of the (+x, -x, +y, -y) top flaps measured from 'closed flat'
    (0 = folded shut, 90 = standing up, 180+ = hanging outside); None = flap missing. closed=True: sealed with tape."""
    key = ("carton", size, tuple(flaps), board, light, printed, tape, closed)
    if key in _C: return _C[key]
    M = mats(); Lx, Wy, H = size; t = board
    K, KI, ED, TP, PR = range(5); ml = [M["kraft_light"] if light else M["kraft"], M["kraft_in"], M["edge"], M["tape"], M["carton_print"]]
    body = P2.hollow_box("tmp_carton", Lx, Wy, H, t, "top", {"-y": PR if printed else K, "+y": PR if printed else K, "+x": K, "-x": K, "bottom": K, "top": K}, KI, ED)
    bm = bmesh.new(); bm.from_mesh(body); bpy.data.meshes.remove(body)
    uvl = bm.loops.layers.uv.verify()
    def flap(axis, sgn, ang, length, width):
        # hinge along the top edge of the wall; ang 0 = lying flat over the opening
        a = radians(ang); c = Vector((sgn * Lx / 2, 0, H)) if axis == "x" else Vector((0, sgn * Wy / 2, H))
        inward = Vector((-sgn, 0, 0)) if axis == "x" else Vector((0, -sgn, 0)); along = Vector((0, 1, 0)) if axis == "x" else Vector((1, 0, 0))
        d = inward * cos(a) + Vector((0, 0, 1)) * sin(a); nrm = d.cross(along).normalized()
        p = [c - along * width / 2, c + along * width / 2, c + along * width / 2 + d * length, c - along * width / 2 + d * length]
        top = [bm.verts.new(q + nrm * t / 2) for q in p]; bot = [bm.verts.new(q - nrm * t / 2) for q in p]
        for vs, mi in ((top, K), (bot[::-1], KI)):
            try: bm.faces.new(vs).material_index = mi
            except ValueError: pass
        for i in range(4):
            j = (i + 1) % 4
            try: bm.faces.new((top[j], top[i], bot[i], bot[j])).material_index = ED
            except ValueError: pass
    fl = (0, 0, 0, 0) if closed else flaps
    for (axis, sgn), ang in zip((("x", 1), ("x", -1), ("y", 1), ("y", -1)), fl):
        if ang is None: continue
        if axis == "x": flap("x", sgn, ang + (0.6 if closed else 0), Wy / 2 if False else min(Lx / 2, Wy / 2) - 0.002, Wy - 0.006)
        else: flap("y", sgn, ang + (1.2 if closed else 0), Wy / 2 - 0.001, Lx - 0.006)
    if closed or tape:
        P2._cube(bm, (0, 0, H + (0.003 if closed else -H + 0.0)), (Lx + 0.0015, 0.048, 0.0006), TP) if closed else None
        for sgn in (-1, 1):
            if closed: P2._cube(bm, (sgn * (Lx / 2 + 0.0004), 0, H - 0.03), (0.0006, 0.048, 0.06), TP)
    me = _mesh(bm, name or "carton_%d_%d_%d_%s" % (int(Lx * 100), int(Wy * 100), int(H * 100), "c" if closed else "".join(str(int(f or 0) // 10) for f in flaps)), ml, 30)
    _C[key] = me; return me

# ---------------------------------------------------------------- plain board box without flaps (open top)
def board_box(size, board=0.0025, colour=(0.80, 0.80, 0.78), inner=(0.50, 0.50, 0.49), name=None, tag="white"):
    """size (Lx, Wy, H), open top, origin at the bottom centre. Coated white/grey board outside, grey board inside.
    Own materials (prop_board_<tag>_*), created on first use only."""
    key = ("board_box", size, board, colour, inner, tag)
    if key in _C: return _C[key]
    if tag not in _MB:
        _MB[tag] = [noisy("prop_board_%s_outer" % tag, colour, tuple(c * 0.93 for c in colour), 30, (0.5, 0.62), bump_s=0.01),
                              noisy("prop_board_%s_inner" % tag, inner, tuple(c * 0.88 for c in inner), 60, (0.8, 0.9), bump_s=0.03),
                              simple("prop_board_%s_edge" % tag, tuple(c * 0.9 for c in inner), 0.9)]
    Lx, Wy, H = size
    me = P2.hollow_box(name or "board_box_%s_%d_%d_%d" % (tag, int(Lx * 1000), int(Wy * 1000), int(H * 1000)), Lx, Wy, H, board, "top",
                       {"-y": 0, "+y": 0, "+x": 0, "-x": 0, "bottom": 0, "top": 0}, 1, 2)
    for m in _MB[tag]: me.materials.append(m)
    _C[key] = me; return me

# ---------------------------------------------------------------- folding table: white laminate top, black steel frame
def folding_table(w=0.66, d=0.62, h=0.745, r=0.045):
    """local origin on the floor under the centre; returns (top mesh, frame mesh) so the top can take a finer bake"""
    key = ("table", w, d, h)
    if key in _C: return _C[key]
    M = mats(); tt = 0.022
    bm = bmesh.new(); pts = []
    for cx, cy, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)):
        for i in range(9): a = radians(a0 + 90 * i / 8); pts.append((cx + r * cos(a), cy + r * sin(a)))
    top = bm.faces.new([bm.verts.new((x, y, h)) for x, y in pts]); top.material_index = 0
    ex = bmesh.ops.extrude_face_region(bm, geom=[top])
    bmesh.ops.translate(bm, vec=(0, 0, -tt), verts=[v for v in ex["geom"] if isinstance(v, bmesh.types.BMVert)])
    for f in bm.faces:
        if abs(f.normal.z) < 0.5: f.material_index = 1
    top_me = _mesh(bm, "table_top_%d_%d" % (int(w * 100), int(d * 100)), [M["white_lam"], M["lam_edge"]], 40)
    bm = bmesh.new(); s = 0.022; zt = h - tt
    def bar(p0, p1, sec=s, mi=0):
        p0, p1 = Vector(p0), Vector(p1); dv = p1 - p0; mx = Matrix.Translation((p0 + p1) / 2) @ dv.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Diagonal((sec, sec, dv.length, 1))
        rr = bmesh.ops.create_cube(bm, size=1.0, matrix=mx)
        for f in {f for v in rr["verts"] for f in v.link_faces}: f.material_index = mi
    lx, ly = w / 2 - 0.05, d / 2 - 0.045
    for sy in (-1, 1):                                             # two leg frames (inverted U) + floor rail + diagonal brace
        for sx in (-1, 1):
            bar((sx * lx, sy * ly, 0.012), (sx * lx, sy * ly, zt)); bar((sx * lx, sy * ly, 0), (sx * lx, sy * ly, 0.012), s * 1.25, 1)
        bar((-lx, sy * ly, zt - s / 2), (lx, sy * ly, zt - s / 2)); bar((-lx, sy * ly, 0.10), (lx, sy * ly, 0.10))
        bar((-lx, sy * ly, 0.10), (lx, sy * ly, zt - 0.12), s * 0.7)
        bar((lx, sy * ly, 0.10), (-lx, sy * ly, zt - 0.12), s * 0.7)
    for sx in (-1, 1):
        bar((sx * lx, -ly, zt - s / 2), (sx * lx, ly, zt - s / 2)); bar((sx * lx * 0.0, -ly, zt - s / 2), (sx * lx * 0.0, ly, zt - s / 2), s * 0.8)
    bar((-lx, 0, 0.10), (lx, 0, 0.10), s * 0.8); bar((-lx, -ly, 0.10), (-lx, ly, 0.10), s * 0.8); bar((lx, -ly, 0.10), (lx, ly, 0.10), s * 0.8)
    frame_me = _mesh(bm, "table_frame_%d_%d" % (int(w * 100), int(d * 100)), [M["steel"], M["foot"]], 30)
    _C[key] = (top_me, frame_me); return _C[key]

def bowl(r=0.15):
    if "bowl" in _C: return _C["bowl"]
    bm = bmesh.new(); prof = [(0.0, 0.0), (0.45, 0.0), (0.62, 0.06), (0.85, 0.30), (1.0, 0.52), (0.97, 0.53), (0.82, 0.32), (0.58, 0.10), (0.42, 0.045), (0.0, 0.045)]
    n = 32; rings = [[bm.verts.new((r * pr * cos(2 * pi * i / n), r * pr * sin(2 * pi * i / n), r * pz)) for i in range(n)] for pr, pz in prof[1:-1]]
    for a, b_ in zip(rings, rings[1:]):
        for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b_[(i + 1) % n], b_[i]))
    bm.faces.new(rings[0][::-1]); bm.faces.new(rings[-1])
    _C["bowl"] = _mesh(bm, "orange_bowl", [mats()["orange"]], 60); return _C["bowl"]

# ---------------------------------------------------------------- preview layouts for asset_preview.py
VIEWS = {"props": {"a": ((1.5, -1.7, 1.25), (0.0, 0.0, 0.25)), "b": ((-1.4, -1.5, 0.9), (0.0, 0.0, 0.2))}}
def preview(kind, add):
    x = -0.9
    for c in ("red", "blue", "white", "black"):
        add(retail_box(c), (x, 0.5, 0), (0, 0, radians(100))); x += 0.3
    base, lid, _ = retail_parts("red"); add(base, (0.5, 0.45, 0)); add(lid, (0.56, 0.62, 0.0), (radians(-65), 0, 0.1))
    add(carton((0.45, 0.32, 0.30), (120, 200, 95, 250)), (-0.75, -0.25, 0), (0, 0, 0.3))
    add(carton((0.50, 0.36, 0.34), closed=True, printed=True), (-0.15, 0.05, 0), (0, 0, -0.1))
    add(carton((0.30, 0.20, 0.105), (100, 195, 185, 250), board=0.003), (0.35, -0.55, 0), (0, 0, 0.5))
    tt, tf = folding_table(); add(tt, (0.75, -0.1, 0)); add(tf, (0.75, -0.1, 0)); add(bowl(), (0.75, -0.1, 0.745))
