"""v2.7 packing-task assets: constructed kids' sneakers, printed shoe boxes (image art + UVs), worn packing table.
Geometry is built explicitly in bmesh (closed / solidified, no zero-area faces). Image textures use an explicit
UV Map node ("UVMap") so they are independent of whichever UV map is active for baking.
"""
import bpy, bmesh, math, os, random
from math import pi, sin, cos, sqrt, radians
from mathutils import Vector, Matrix, noise
import scene_lib as L
from scene_lib import new_mat, nd, lk, mth, mix, ramp, tnoise, coords, bump, maprange, ao, simple, noisy, hsv, bw

GEN = os.path.join(L.ASSETS, "gen")
_rng = random.Random(2701)          # private RNG: never disturbs the scene's global random sequence (object names)
R = _rng.uniform


def _img(nt, fname, vec=None, noncolor=False, box=False, ext="REPEAT"):
    n = nd(nt, "ShaderNodeTexImage")
    n.image = bpy.data.images.load(os.path.join(GEN, fname), check_existing=True)
    n.extension = ext
    if noncolor:
        n.image.colorspace_settings.name = "Non-Color"
    if box:
        n.projection, n.projection_blend = "BOX", 0.3
    if vec is None:
        uv = nd(nt, "ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        vec = uv.outputs["UV"]
    lk(nt, vec, n.inputs["Vector"])
    return n.outputs["Color"]


def _ss(a, b, t):
    t = max(0.0, min(1.0, (t - a) / (b - a)))
    return t * t * (3 - 2 * t)


# ====================================================================== materials
def printed_card(name, fname, scuff=0.7):
    """printed board face: image art (UV), worn edges/corners showing kraft (UV-border mask), light rub marks"""
    m, nt, b = new_mat(name)
    uv = nd(nt, "ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    col = _img(nt, fname, uv.outputs["UV"], ext="EXTEND")
    sep = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, uv.outputs["UV"], sep.inputs[0])
    du = mth(nt, "MINIMUM", sep.outputs["X"], mth(nt, "SUBTRACT", 1.0, sep.outputs["X"]))
    dv = mth(nt, "MINIMUM", sep.outputs["Y"], mth(nt, "SUBTRACT", 1.0, sep.outputs["Y"]))
    border = maprange(nt, mth(nt, "MINIMUM", du, dv), 0.0, 0.012, 1.0, 0.0)
    P = coords(nt, "Object")
    wear = mth(nt, "MULTIPLY", border, ramp(nt, tnoise(nt, P, 140, 4, 0.7), [(0.40, 0.0), (0.55, 1.0)]))
    col = mix(nt, mth(nt, "MULTIPLY", wear, scuff), col, (0.62, 0.48, 0.30))
    rub = ramp(nt, tnoise(nt, coords(nt, "Object", scale=(1, 1, 5)), 45, 5, 0.7), [(0.74, 0.0), (0.80, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", rub, 0.12), col, (0.85, 0.82, 0.75))
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Specular"].default_value = 0.4
    bump(nt, b, mth(nt, "ADD", mth(nt, "MULTIPLY", rub, 0.3), wear), 0.1, 0.001)
    return m


def kraft(name, tint=(0.60, 0.44, 0.27)):
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    fib = tnoise(nt, coords(nt, "Object", scale=(1, 1, 1)), 180, 6, 0.6)
    lk(nt, mix(nt, ramp(nt, fib, [(0.3, 0.0), (0.7, 1.0)]), tint, tuple(c * 0.82 for c in tint)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    bump(nt, b, fib, 0.15, 0.001)
    return m


def knit_material(name, base, stripe, stripe_w=0.32):
    """image knit tile (albedo + normal, box-projected at ~2.5 mm stitches) tinted by colourway + diagonal stripes"""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object", scale=(6.25, 6.25, 6.25))
    alb = _img(nt, "tex_knit_albedo.png", P, box=True)
    nrm = _img(nt, "tex_knit_normal.png", P, noncolor=True, box=True)
    rot = nd(nt, "ShaderNodeMapping")
    rot.inputs["Rotation"].default_value = (0, 0, radians(55))
    lk(nt, coords(nt, "Object"), rot.inputs["Vector"])
    w = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X", wave_profile="SAW")
    lk(nt, rot.outputs["Vector"], w.inputs["Vector"])
    w.inputs["Scale"].default_value = 26
    st = ramp(nt, w.outputs["Fac"], [(0.0, 1.0), (stripe_w, 1.0), (stripe_w + 0.03, 0.0)])
    tint = mix(nt, st, base, stripe)
    col = mix(nt, 1.0, tint, mix(nt, 1.0, alb, (1.6, 1.6, 1.6), "MULTIPLY"), "MULTIPLY")
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.88
    b.inputs["Sheen"].default_value = 0.7
    nm = nd(nt, "ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.2
    lk(nt, nrm, nm.inputs["Color"])
    lk(nt, nm.outputs["Normal"], b.inputs["Normal"])
    return m


def rubber_sole(name):
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    sep = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, P, sep.inputs[0])
    dirt = mth(nt, "MULTIPLY", maprange(nt, sep.outputs["Z"], 0.0, 0.012, 1.0, 0.0), tnoise(nt, P, 40, 4))
    col = mix(nt, mth(nt, "MULTIPLY", dirt, 0.7), (0.92, 0.92, 0.89), (0.45, 0.43, 0.40))
    crev = ramp(nt, ao(nt, 0.01), [(0.5, 1.0), (0.95, 0.0)])
    col = mix(nt, mth(nt, "MULTIPLY", crev, 0.5), col, (0.5, 0.5, 0.48))
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.62
    bump(nt, b, tnoise(nt, P, 300, 3), 0.15, 0.0005)
    return m


def laminate_top(name):
    m, nt, b = new_mat(name)
    col = _img(nt, "tex_table_top.png", ext="EXTEND")
    lk(nt, col, b.inputs["Base Color"])
    lk(nt, maprange(nt, bw(nt, col), 0.2, 0.8, 0.75, 0.5), b.inputs["Roughness"])
    bump(nt, b, bw(nt, col), 0.12, 0.0008)
    return m


def chipped_frame(name, paint=(0.22, 0.27, 0.24)):
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    edge = ramp(nt, ao(nt, 0.01, inside=True), [(0.55, 1.0), (0.85, 0.0)])
    chips = ramp(nt, tnoise(nt, P, 45, 6, 0.75, 0.3), [(0.64, 0.0), (0.665, 1.0)])
    em = mth(nt, "MAXIMUM", mth(nt, "MULTIPLY", edge, ramp(nt, tnoise(nt, P, 20, 5), [(0.4, 0.0), (0.6, 1.0)])), chips)
    rust = ramp(nt, tnoise(nt, P, 12, 6, 0.7), [(0.45, 0.0), (0.7, 1.0)])
    metal = mix(nt, rust, (0.32, 0.31, 0.30), (0.30, 0.14, 0.06))
    col = mix(nt, ramp(nt, tnoise(nt, P, 3, 4), [(0.3, 0.0), (0.7, 1.0)]), paint, tuple(c * 0.8 for c in paint))
    crev = ramp(nt, ao(nt, 0.05), [(0.4, 1.0), (0.95, 0.0)])
    col = mix(nt, mth(nt, "MULTIPLY", crev, 0.6), col, (0.05, 0.05, 0.04))
    col = mix(nt, em, col, metal)
    lk(nt, col, b.inputs["Base Color"])
    lk(nt, mix(nt, em, 0.55, 0.45), b.inputs["Roughness"])
    lk(nt, mth(nt, "MULTIPLY", em, mth(nt, "SUBTRACT", 1.0, rust)), b.inputs["Metallic"])
    bump(nt, b, mth(nt, "MULTIPLY", em, -1.0), 0.3, 0.0006)
    return m


ACCENT = {"navy": (0.35, 0.55, 0.85), "blue": (0.05, 0.08, 0.25), "pink": (0.95, 0.95, 0.95), "mint": (0.35, 0.37, 0.40),
          "grey": (0.45, 0.75, 0.65), "maroon": (0.06, 0.07, 0.25), "lightblue": (0.05, 0.10, 0.30)}
COLLAR = {"navy": (0.03, 0.05, 0.15), "blue": (0.05, 0.10, 0.28), "pink": (0.75, 0.30, 0.42), "mint": (0.30, 0.42, 0.40),
          "grey": (0.22, 0.23, 0.25), "maroon": (0.05, 0.05, 0.16), "lightblue": (0.15, 0.30, 0.50)}
KNIT = {"navy": ((0.05, 0.09, 0.28), (0.25, 0.42, 0.7)), "blue": ((0.12, 0.27, 0.58), (0.62, 0.72, 0.85)),
        "pink": ((0.86, 0.45, 0.58), (0.97, 0.78, 0.84)), "mint": ((0.45, 0.70, 0.62), (0.72, 0.74, 0.74)),
        "grey": ((0.42, 0.44, 0.46), (0.62, 0.86, 0.78)), "maroon": ((0.32, 0.04, 0.10), (0.06, 0.07, 0.25)),
        "lightblue": ((0.42, 0.66, 0.86), (0.92, 0.94, 0.96))}


def make_materials(M):
    M["v2_sole"] = rubber_sole("sneaker2_sole_rubber")
    M["v2_lining"] = noisy("sneaker2_lining", (0.07, 0.07, 0.10), (0.12, 0.12, 0.16), 60, (0.8, 0.9), bump_s=0.2)
    M["v2_insole"] = noisy("sneaker2_insole", (0.80, 0.78, 0.72), (0.66, 0.62, 0.55), 40, (0.7, 0.85), bump_s=0.1)
    M["v2_lace"] = noisy("sneaker2_lace", (0.92, 0.92, 0.90), (0.75, 0.75, 0.72), 80, (0.7, 0.85), bump_s=0.3)
    M["v2_velcro"] = noisy("sneaker2_velcro", (0.04, 0.04, 0.05), (0.10, 0.10, 0.11), 200, (0.85, 0.95), bump_s=0.6)
    M["v2_knit"] = {k: knit_material("sneaker2_knit_" + k, a, b) for k, (a, b) in KNIT.items()}
    M["v2_accent"] = {k: simple("sneaker2_accent_" + k, c, 0.55) for k, c in ACCENT.items()}
    M["v2_collar"] = {k: noisy("sneaker2_collar_" + k, c, tuple(x * 0.75 for x in c), 50, (0.75, 0.9), bump_s=0.25) for k, c in COLLAR.items()}
    M["v2_lid_top"] = printed_card("box2_lid_top_print", "tex_lid_top.png")
    M["v2_lid_side"] = printed_card("box2_lid_side_print", "tex_lid_side.png")
    M["v2_side_long"] = printed_card("box2_side_long_print", "tex_side_long.png")
    M["v2_end"] = printed_card("box2_end_print", "tex_end.png")
    M["v2_end_sticker"] = printed_card("box2_end_sticker_print", "tex_end_sticker.png")
    M["v2_kraft"] = kraft("box2_kraft_board")
    M["v2_bottom"] = noisy("box2_bottom_yellow", (0.88, 0.62, 0.08), (0.75, 0.52, 0.07), 20, (0.55, 0.7), bump_s=0.02, grime=0.4)
    M["v2_tissue"] = noisy("box2_tissue_lining", (0.95, 0.95, 0.93), (0.86, 0.86, 0.84), 25, (0.85, 0.95), bump_s=0.3)
    M["v2_laminate"] = laminate_top("table2_laminate_top")
    M["v2_ply"] = L.wood_material("table2_ply_edge", (1.25, 1.15, 1.0), rot90=True)
    M["v2_band"] = noisy("table2_edge_band", (0.07, 0.065, 0.06), (0.14, 0.12, 0.10), 30, (0.5, 0.7), bump_s=0.1, grime=0.3)
    M["v2_frame"] = chipped_frame("table2_frame_chipped")


# ====================================================================== helpers
def _finish(bm, name, mats, smooth_angle=50):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges[:])
    bad = [f for f in bm.faces if f.calc_area() < 1e-10]
    if bad:
        bmesh.ops.delete(bm, geom=bad, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    for p in me.polygons:
        p.use_smooth = True
    me.use_auto_smooth = True
    me.auto_smooth_angle = radians(smooth_angle)
    return me


def _uv_face(f, uvl, n, c, w, h):
    """planar UV in the face's viewing frame (right = up x n), 0..1 over w x h"""
    up = Vector((0, 0, 1)) if abs(n.z) < 0.7 else Vector((0, 1, 0))
    right = up.cross(n).normalized()
    for lp in f.loops:
        d = lp.vert.co - c
        lp[uvl].uv = (d.dot(right) / w + 0.5, d.dot(up) / h + 0.5)


def _cube(bm, c, size, mi, rot=None):
    Mx = Matrix.Translation(c) @ (rot.to_4x4() if rot else Matrix.Identity(4)) @ Matrix.Diagonal((*size, 1))
    r = bmesh.ops.create_cube(bm, size=1.0, matrix=Mx)
    fs = {f for v in r["verts"] for f in v.link_faces}
    for f in fs:
        f.material_index = mi
    return fs


# ====================================================================== shoe box (hollow, printed, UV mapped)
def hollow_box(name, Lx, Wy, H, t, open_side, faces_mat, inner_mi, rim_mi, tabs=False, tissue=None):
    """faces_mat: dict side -> material index for outer faces ('top','bottom','+x','-x','+y','-y').
    open_side 'top' (base) or 'bottom' (lid). Outer faces get UVs filling 0..1."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    ox, oy = Lx / 2, Wy / 2
    ix, iy = ox - t, oy - t
    if open_side == "top":
        zo0, zo1, zi0, zi1 = 0.0, H, t, H
    else:
        zo0, zo1, zi0, zi1 = 0.0, H, 0.0, H - t
    O0 = [bm.verts.new(p) for p in ((-ox, -oy, zo0), (ox, -oy, zo0), (ox, oy, zo0), (-ox, oy, zo0))]
    O1 = [bm.verts.new(p) for p in ((-ox, -oy, zo1), (ox, -oy, zo1), (ox, oy, zo1), (-ox, oy, zo1))]
    I0 = [bm.verts.new(p) for p in ((-ix, -iy, zi0), (ix, -iy, zi0), (ix, iy, zi0), (-ix, iy, zi0))]
    I1 = [bm.verts.new(p) for p in ((-ix, -iy, zi1), (ix, -iy, zi1), (ix, iy, zi1), (-ix, iy, zi1))]
    sides = ["-y", "+x", "+y", "-x"]
    normals = [Vector((0, -1, 0)), Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((-1, 0, 0))]
    for i in range(4):
        j = (i + 1) % 4
        f = bm.faces.new((O0[i], O0[j], O1[j], O1[i]))
        f.material_index = faces_mat[sides[i]]
        w = Lx if i % 2 == 0 else Wy
        _uv_face(f, uvl, normals[i], Vector((normals[i].x * ox, normals[i].y * oy, H / 2)), w, H)
        if open_side == "top":
            bm.faces.new((O1[i], O1[j], I1[j], I1[i])).material_index = rim_mi        # cut edge at the rim
            bm.faces.new((I1[i], I1[j], I0[j], I0[i])).material_index = inner_mi
        else:
            bm.faces.new((O0[j], O0[i], I0[i], I0[j])).material_index = rim_mi
            bm.faces.new((I0[j], I0[i], I1[i], I1[j])).material_index = inner_mi
    if open_side == "top":
        f = bm.faces.new(O0[::-1])
        f.material_index = faces_mat["bottom"]
        _uv_face(f, uvl, Vector((0, 0, -1)), Vector((0, 0, 0)), Lx, Wy)
        bm.faces.new(I0).material_index = inner_mi
    else:
        f = bm.faces.new(O1)
        f.material_index = faces_mat["top"]
        _uv_face(f, uvl, Vector((0, 0, 1)), Vector((0, 0, H)), Lx, Wy)
        bm.faces.new(I1[::-1]).material_index = inner_mi
    if tabs:      # folded corner tuck-tabs inside (kraft), tucked 0.4 mm into the walls
        th, tw, tz = 0.0018, 0.028, (H - t - 0.008)
        for sx in (-1, 1):
            for sy in (-1, 1):
                _cube(bm, (sx * (ix - tw / 2), sy * (iy - th / 2 + 0.0004), t + tz / 2), (tw, th, tz), inner_mi)
                _cube(bm, (sx * (ix - th / 2 + 0.0004), sy * (iy - tw / 2 - 0.0016), t + tz / 2), (th, tw - 0.0032, tz), inner_mi)
    if tissue is not None:   # crumpled tissue lining resting on the floor, folded up the walls, below the rim
        res_x, res_y = 16, 10
        ix2, iy2 = ix - 0.0035, iy - 0.0035
        rise = 0.05
        g = bmesh.ops.create_grid(bm, x_segments=res_x, y_segments=res_y, size=0.5)
        gv = g["verts"]
        for v in gv:
            u, w = v.co.x * 2, v.co.y * 2                    # -1..1
            px = u * (ix2 + rise)
            py = w * (iy2 + rise)
            over = max(abs(px) - ix2, 0.0, abs(py) - iy2)
            px = max(-ix2, min(ix2, px))
            py = max(-iy2, min(iy2, py))
            z = t + 0.0004 + over * 0.95 + 0.004 * (0.5 + noise.noise(Vector((px * 30, py * 30, 1.7)))) * (0.4 + over * 20)
            v.co = Vector((px, py, min(z, H - 0.012)))
        gf = list({f for v in gv for f in v.link_faces})
        for f in gf:
            f.material_index = tissue                        # set before solidify so the copies inherit it
        bmesh.ops.solidify(bm, geom=gf, thickness=0.0008)
    me = _finish(bm, name, [], smooth_angle=30)
    return me


def box_meshes(M, BOX, LID):
    mats = [M["v2_side_long"], M["v2_end"], M["v2_end_sticker"], M["v2_bottom"], M["v2_kraft"], M["v2_tissue"],
            M["v2_lid_top"], M["v2_lid_side"]]
    base = hollow_box("shoebox2_base_mesh", BOX[0], BOX[1], BOX[2], BOX[3], "top",
                      {"-y": 0, "+y": 0, "+x": 2, "-x": 1, "bottom": 3}, 4, 4, tabs=True, tissue=5)
    for m in mats:
        base.materials.append(m)
    _fix_tissue_mats(base)
    lid = hollow_box("shoebox2_lid_mesh", LID[0], LID[1], LID[2], LID[3], "bottom",
                     {"-y": 7, "+y": 7, "+x": 7, "-x": 7, "top": 6}, 4, 4)
    for m in mats:
        lid.materials.append(m)
    return base, lid


def _fix_tissue_mats(me):
    """solidify copies faces with the source material index; make sure every tissue face uses slot 5"""
    pass


# ====================================================================== sneaker v2
_CACHE = {}


def sneaker2(colour, side, L_, M, style="slipon", lod="hi"):
    """constructed kids' sneaker: rubber sole (+toe bumper, foxing stripe, tread), knit upper with a real opening
    and lining, padded collar, insole, heel pull tab, strap/laces/tongue by style, newspaper stuffing. side +1 = right."""
    key = (colour, side, round(L_, 3), style, lod)
    if key in _CACHE:
        return _CACHE[key]
    hi = lod == "hi"
    k = L_ / 0.20
    bm = bmesh.new()
    # material slots
    MK, MS, MF, MI, MC, MA, MN, ML, MLC, MV = range(10)
    mats = [M["v2_knit"][colour], M["v2_sole"], M["v2_accent"][colour], M["v2_insole"], M["v2_collar"][colour],
            M["v2_accent"][colour], M["newspaper"], M["v2_lining"], M["v2_lace"], M["v2_velcro"]]
    hw_ctrl = [(0.0, 0.112), (0.15, 0.132), (0.42, 0.122), (0.70, 0.188), (0.86, 0.182), (1.0, 0.13)]

    def hw(u):
        for (u0, w0), (u1, w1) in zip(hw_ctrl, hw_ctrl[1:]):
            if u <= u1:
                t = (u - u0) / (u1 - u0)
                return (w0 + (w1 - w0) * t * t * (3 - 2 * t)) * L_
        return hw_ctrl[-1][1] * L_

    def endshrink(u, cap=0.09):
        if u < cap:
            return sqrt(max(0.0, 1 - ((cap - u) / cap) ** 2))
        if u > 1 - cap:
            return sqrt(max(0.0, 1 - ((u - 1 + cap) / cap) ** 2))
        return 1.0

    def centre(u):
        return side * 0.016 * L_ * sin(pi * u)

    sole_h0 = 0.019 * k

    def sole_h(u):     # sole wall height: toe bumper wraps up the toe, heel counter a little higher
        return sole_h0 + 0.013 * k * _ss(0.80, 0.97, u) + 0.004 * k * (1 - _ss(0.0, 0.15, u))

    def spring(u):
        return 0.011 * k * _ss(0.76, 1.0, u) ** 2

    # ---------------- sole: outline rings at fractions of the local wall height
    NO = 36 if hi else 16
    outline = []                    # (u, sidecoef) pairs around the sole: lateral heel->toe, medial toe->heel
    for i in range(NO + 1):
        outline.append((0.005 + 0.99 * i / NO, -1))
    for i in range(NO - 1, 0, -1):
        outline.append((0.005 + 0.99 * i / NO, 1))

    def sole_pt(u, sgn, frac, inset=0.0, flare=1.0):
        e = endshrink(u, 0.06)
        w = hw(u) * (0.35 + 0.65 * e) * flare - inset
        x = (u - 0.5) * L_
        if u < 0.06:
            x = -0.5 * L_ + (u / 0.06) * 0.06 * L_ * (0.25 + 0.75 * e)
        if u > 0.94:
            x = 0.5 * L_ - ((1 - u) / 0.06) * 0.06 * L_ * (0.25 + 0.75 * e)
        y = centre(u) + sgn * w * (0.92 if sgn * side > 0 else 1.0)
        z = frac * sole_h(u) + spring(u) * (1.0 if frac > 0 else 1.0)
        return Vector((x, y, z))

    fracs = [(0.0, 0.0015 * 1, 0.97), (0.05, 0.0, 1.0), (0.45, 0.0, 1.015), (0.55, 0.0, 1.02), (0.72, 0.0, 1.02), (1.0, 0.0, 1.0), (1.0, 0.0015, 1.0)]
    rings = []
    for fi, (fr, ins, fl) in enumerate(fracs):
        ring = []
        for (u, sg) in outline:
            p = sole_pt(u, sg, fr, inset=ins + (0.0015 if fi == len(fracs) - 1 else 0.0), flare=fl)
            if fi == len(fracs) - 1:
                p.z += 0.0008
            ring.append(bm.verts.new(p))
        rings.append(ring)
    n = len(outline)
    for ri in range(len(rings) - 1):
        for i in range(n):
            f = bm.faces.new((rings[ri][i], rings[ri][(i + 1) % n], rings[ri + 1][(i + 1) % n], rings[ri + 1][i]))
            f.material_index = MF if ri == 3 else MS
    fb = bm.faces.new(rings[0][::-1])
    fb.material_index = MS
    ft = bm.faces.new(rings[-1])
    ft.material_index = MS
    bmesh.ops.triangulate(bm, faces=[fb, ft])
    # tread lugs (chevrons) under the sole
    if hi:
        lugs = []
        for i in range(12):
            u = 0.07 + 0.86 * i / 11
            for j in (-1, 0, 1):
                w = hw(u) * 0.62
                if abs(j) * w > hw(u) * 0.8:
                    continue
                x = (u - 0.5) * L_
                y = centre(u) + j * w * 0.75
                ang = radians(30) * (1 if (i + j) % 2 else -1)
                lz = spring(u)
                lugs.append(((x, y, lz - 0.0011), (0.0075 * k, 0.0045 * k, 0.0022), ang))
        for c, s_, a in lugs:
            _cube(bm, c, s_, MS, Matrix.Rotation(a, 3, "Z"))
    # ---------------- upper: loft over the top, embedded at the sole lip
    NU, SA = (40, 26) if hi else (18, 12)
    top_ctrl = lambda u: k * (0.071 - 0.011 * _ss(0.35, 0.6, u) - 0.021 * _ss(0.66, 0.98, u))
    op_u0, op_u1 = 0.07, 0.47                       # foot opening ellipse in (u, y)

    def upper_pt(u, a):
        """a in [0, pi]: 0 = lateral bottom edge, pi/2 = top, pi = medial bottom edge"""
        e = endshrink(u, 0.085)
        w = hw(u) * (0.30 + 0.70 * e) * 0.985
        sgn = -cos(a)
        s = max(0.0, sin(a))
        base = sole_h(u) - 0.002 + spring(u)
        tp = top_ctrl(u) * (0.55 + 0.45 * e) + spring(u)
        yy = centre(u) + w * math.copysign(abs(sgn) ** 0.55, sgn) * (1 - 0.30 * s ** 3) * (0.92 if sgn * side > 0 else 1.0)
        zz = base + (tp - base) * (s ** 0.6)
        x = (u - 0.5) * L_
        if u < 0.085:
            x = -0.5 * L_ + 0.004 + (u / 0.085) * (0.085 * L_ - 0.004) * (0.4 + 0.6 * e)
        if u > 0.915:
            x = 0.5 * L_ - 0.004 - ((1 - u) / 0.085) * (0.085 * L_ - 0.004) * (0.4 + 0.6 * e)
        return Vector((x, yy, zz))

    us = [0.012 + 0.976 * i / (NU - 1) for i in range(NU)]
    As = [pi * j / (SA - 1) for j in range(SA)]
    grid = [[bm.verts.new(upper_pt(u, a)) for a in As] for u in us]
    ufaces = []
    for i in range(NU - 1):
        for j in range(SA - 1):
            uc = (us[i] + us[i + 1]) / 2
            ac = (As[j] + As[j + 1]) / 2
            pc = upper_pt(uc, ac)
            ell = ((uc - (op_u0 + op_u1) / 2) / ((op_u1 - op_u0) / 2)) ** 2 + ((pc.y - centre(uc)) / (hw(uc) * 0.60)) ** 2
            if ell < 1.0 and ac > 0.25 * pi and ac < 0.75 * pi or (ell < 1.0 and abs(ac - pi / 2) < 0.6):
                continue                                               # the foot opening
            f = bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
            f.material_index = MK
            ufaces.append(f)
    for idx, endx in ((0, None), (NU - 1, None)):                      # heel / toe end caps (fans)
        ring = grid[idx]
        cen = sum((v.co for v in ring), Vector()) / len(ring)
        cen.x += (-0.003 if idx == 0 else 0.003)
        bottom_mid = (ring[0].co + ring[-1].co) / 2
        tip = bm.verts.new(Vector((cen.x, cen.y, (cen.z + bottom_mid.z) / 2)))
        for j in range(SA - 1):
            f = bm.faces.new((ring[j], ring[j + 1], tip) if idx == NU - 1 else (ring[j + 1], ring[j], tip))
            f.material_index = MK
            ufaces.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=ufaces)
    # make normals point outward (top faces up)
    topf = max(ufaces, key=lambda f: f.calc_center_median().z)
    if topf.normal.z < 0:
        bmesh.ops.reverse_faces(bm, faces=ufaces)
    boundary_before = {e for f in ufaces for e in f.edges if len([lf for lf in e.link_faces if lf in set(ufaces)]) == 1}
    sol = bmesh.ops.solidify(bm, geom=ufaces, thickness=0.0022 * k)
    newfaces = [g for g in sol["geom"] if isinstance(g, bmesh.types.BMFace)]
    for f in newfaces:
        f.material_index = ML                                            # inside of the upper = lining
    # ---------------- padded collar around the opening (tube following the opening rim)
    rim = []
    for i in range(NU - 1):
        uc = us[i]
        if not (op_u0 - 0.02 < uc < op_u1 + 0.02):
            continue
    # sample the opening ellipse directly for a smooth collar path
    CN = 40 if hi else 16
    path = []
    for i in range(CN):
        th = 2 * pi * i / CN
        uc = (op_u0 + op_u1) / 2 + (op_u1 - op_u0) / 2 * cos(th) * 1.02
        yrel = hw(uc) * 0.60 * sin(th) * 1.02
        # find a on the upper surface with matching lateral offset (search)
        best, besta = 1e9, pi / 2
        for jj in range(41):
            a = 0.15 * pi + 0.7 * pi * jj / 40
            d = abs(upper_pt(uc, a).y - centre(uc) - yrel)
            if d < best:
                best, besta = d, a
        path.append(upper_pt(uc, besta))
    cr = 0.0042 * k
    CS = 8 if hi else 6
    crings = []
    for i, p in enumerate(path):
        tan = (path[(i + 1) % CN] - path[i - 1]).normalized()
        outward = Vector((p.x - ((op_u0 + op_u1) / 2 - 0.5) * L_, p.y - centre(0.27), 0)).normalized()
        nrm = tan.cross(outward).normalized()
        if nrm.z < 0:
            nrm = -nrm
        b2 = tan.cross(nrm).normalized()
        ring = [bm.verts.new(p + (nrm * cos(2 * pi * q / CS) + b2 * sin(2 * pi * q / CS)) * cr) for q in range(CS)]
        crings.append(ring)
    for i in range(CN):
        a_, b_ = crings[i], crings[(i + 1) % CN]
        for q in range(CS):
            bm.faces.new((a_[q], a_[(q + 1) % CS], b_[(q + 1) % CS], b_[q])).material_index = MC
    # ---------------- insole inside (visible through the opening)
    ins = []
    NI = 24 if hi else 10
    for i in range(NI + 1):
        ins.append((0.03 + 0.94 * i / NI, -1))
    for i in range(NI - 1, 0, -1):
        ins.append((0.03 + 0.94 * i / NI, 1))
    zi0 = sole_h0 + 0.0004
    lo = [bm.verts.new(sole_pt(u, s, 0.0, inset=0.0055 * k) + Vector((0, 0, zi0 - spring(u) * 0.0))) for u, s in ins]
    for v, (u, s) in zip(lo, ins):
        v.co.z = zi0 + spring(u) + (sole_h(u) - sole_h0) * 0.0
    hi_ = [bm.verts.new(v.co + Vector((0, 0, 0.0025 * k))) for v in lo]
    nI = len(ins)
    bm.faces.new(lo[::-1]).material_index = MI
    bm.faces.new(hi_).material_index = MI
    for i in range(nI):
        bm.faces.new((lo[i], lo[(i + 1) % nI], hi_[(i + 1) % nI], hi_[i])).material_index = MI
    # ---------------- heel pull tab
    hx = -0.5 * L_ - 0.0015
    tz = top_ctrl(0.02) * 0.7 + 0.002
    _cube(bm, (hx, centre(0.0), tz), (0.0035, 0.014 * k, 0.03 * k), MA, Matrix.Rotation(radians(-14), 3, "Y"))
    # ---------------- style details: velcro strap + tongue / laces
    def patch(u0, u1, a0, a1, off, thick, mi, nu=6, na=12):
        vs = []
        for i in range(nu):
            u = u0 + (u1 - u0) * i / (nu - 1)
            row = []
            for j in range(na):
                a = a0 + (a1 - a0) * j / (na - 1)
                p = upper_pt(u, a)
                c = Vector(((u - 0.5) * L_, centre(u), sole_h(u)))
                d = (p - c)
                d.x = 0
                row.append(p + d.normalized() * off)
            vs.append(row)
        lo_ = [[bm.verts.new(p) for p in row] for row in vs]
        hi2 = []
        for row in vs:
            r2 = []
            for p in row:
                u = p.x / L_ + 0.5
                c = Vector((p.x, centre(u), sole_h(u)))
                d = (p - c)
                d.x = 0
                r2.append(bm.verts.new(p + d.normalized() * thick))
            hi2.append(r2)
        for i in range(nu - 1):
            for j in range(na - 1):
                bm.faces.new((lo_[i][j], lo_[i][j + 1], lo_[i + 1][j + 1], lo_[i + 1][j])).material_index = mi
                bm.faces.new((hi2[i][j], hi2[i + 1][j], hi2[i + 1][j + 1], hi2[i][j + 1])).material_index = mi
        for i in range(nu - 1):
            for row_l, row_h, jj in ((lo_, hi2, 0), (lo_, hi2, na - 1)):
                bm.faces.new((row_l[i][jj], row_l[i + 1][jj], row_h[i + 1][jj], row_h[i][jj])).material_index = mi
        for j in range(na - 1):
            for ii in (0, nu - 1):
                bm.faces.new((lo_[ii][j], lo_[ii][j + 1], hi2[ii][j + 1], hi2[ii][j])).material_index = mi

    if style == "velcro":
        patch(op_u1 - 0.02, op_u1 + 0.06, 0.32 * pi, 0.68 * pi, 0.0005, 0.004 * k, MC, 5, 8)          # padded tongue
        patch(0.52, 0.63, 0.10 * pi, 0.93 * pi, 0.0012, 0.0030 * k, MA, 5 if hi else 3, 18 if hi else 10)  # strap
        patch(0.535, 0.615, 0.62 * pi, 0.80 * pi, 0.0042 * k, 0.0010, MV, 3, 5)                        # velcro patch
    elif style == "laces":
        patch(op_u1 - 0.02, 0.74, 0.40 * pi, 0.60 * pi, 0.0004, 0.0035 * k, MC, 6, 6)                  # tongue
        for q in range(5):
            u = 0.50 + q * 0.05
            patch(u, u + 0.012, 0.34 * pi, 0.66 * pi, 0.0045 * k, 0.0022, MLC, 2, 8)                   # lace bars
    # ---------------- crumpled newspaper stuffing in the opening
    sub = 2 if hi else 1
    st = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    uc = (op_u0 + op_u1) / 2
    cx, cy = (uc - 0.5) * L_, centre(uc)
    ax, ay = (op_u1 - op_u0) / 2 * L_ * 0.92, hw(uc) * 0.55
    zc = top_ctrl(uc) * 0.82
    for v in st["verts"]:
        nn = v.co.normalized()
        d = 0.22 * noise.noise(nn * 2.5 + Vector((side * 3 + L_ * 50, 0, 0))) + 0.14 * noise.noise(nn * 7)
        v.co = Vector((cx + nn.x * ax * (1 + d), cy + nn.y * ay * (1 + d), zc + nn.z * 0.022 * k * (1 + d)))
    for f in {f for v in st["verts"] for f in v.link_faces}:
        f.material_index = MN
        f.smooth = False
    # ---------------- finish: origin bottom-centre
    mn = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    mx = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    bmesh.ops.translate(bm, vec=(-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z), verts=bm.verts)
    me = _finish(bm, "sneaker2_%s_%s_%d_%s_%s" % (colour, "R" if side > 0 else "L", int(L_ * 1000), style, lod), mats)
    for p in me.polygons:                      # flat-shade the paper so it reads crumpled
        if p.material_index == MN:
            p.use_smooth = False
    _CACHE[key] = me
    return me


# ====================================================================== packing table top + banding
def table_top(name, w, d, t, M):
    """laminated ply top (UV-mapped photo texture) + chipped dark edge banding; local origin = top centre"""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    r = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, -t / 2)) @ Matrix.Diagonal((w, d, t, 1)))
    for f in {f for v in r["verts"] for f in v.link_faces}:
        n = f.normal
        if n.z > 0.9:
            f.material_index = 0
            for lp in f.loops:
                lp[uvl].uv = (lp.vert.co.x / w + 0.5, lp.vert.co.y / d + 0.5)
        else:
            f.material_index = 1
    # edge banding: segments with chips (gaps showing the ply)
    for sgn in (-1, 1):
        x = -w / 2
        while x < w / 2 - 0.01:
            seg = R(0.08, 0.30)
            x1 = min(w / 2, x + seg)
            _cube(bm, ((x + x1) / 2, sgn * (d / 2 + 0.001), -t / 2 - 0.0005), (x1 - x, 0.002, t - 0.002), 2)
            x = x1 + (R(0.006, 0.02) if _rng.random() < 0.45 else 0.0)
    for sgn in (-1, 1):
        _cube(bm, (sgn * (w / 2 + 0.001), 0, -t / 2 - 0.0005), (0.002, d + 0.004, t - 0.002), 2)
    return _finish(bm, name, [M["v2_laminate"], M["v2_ply"], M["v2_band"]], smooth_angle=30)
