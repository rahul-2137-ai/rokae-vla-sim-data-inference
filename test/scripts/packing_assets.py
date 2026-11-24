"""Shoe-packing assets (reference: factory/whatsapp_factory_video_2026-11-14_0555IST.mp4).
Kids' knit sneakers (L/R pairs), printed shoe boxes (base + lid), blue boxes, cartons, newspaper balls/sheets,
tissue, bottles, tarp. All meshes are closed/solidified, sizes in metres, origin at bottom-centre.
"""
import bpy, bmesh, math, random
from math import pi, sin, cos, sqrt, radians
from mathutils import Vector, Matrix, Euler, noise
import scene_lib as L
from scene_lib import (new_mat, nd, lk, mth, mix, ramp, tnoise, coords, bump, maprange, ao, simple, noisy)

R = random.uniform


# ====================================================================== materials
def knit_material(name, base, stripe, stripe_w=0.35):
    """knit upper: diagonal stripes + fine knit relief"""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    rot = nd(nt, "ShaderNodeMapping")
    rot.inputs["Rotation"].default_value = (0, 0, radians(55))
    lk(nt, P, rot.inputs["Vector"])
    w = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X", wave_profile="SAW")
    lk(nt, rot.outputs["Vector"], w.inputs["Vector"])
    w.inputs["Scale"].default_value = 28
    st = ramp(nt, w.outputs["Fac"], [(0.0, 1.0), (stripe_w, 1.0), (stripe_w + 0.02, 0.0)])
    col = mix(nt, st, base, stripe)
    kn = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z")
    lk(nt, P, kn.inputs["Vector"])
    kn.inputs["Scale"].default_value = 420
    kv = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    lk(nt, P, kv.inputs["Vector"])
    kv.inputs["Scale"].default_value = 300
    knit = mth(nt, "MULTIPLY", kn.outputs["Fac"], kv.outputs["Fac"])
    col = mix(nt, mth(nt, "MULTIPLY", knit, 0.25), col, tuple(c * 0.6 for c in base))
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    b.inputs["Sheen"].default_value = 0.6
    bump(nt, b, mth(nt, "ADD", knit, mth(nt, "MULTIPLY", st, 0.4)), 0.35, 0.002)
    return m


def box_print_material(name, kind):
    """procedural kids' shoe-box print (no real brand). Object coords: x along length, y width, z up."""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    s = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, P, s.inputs[0])
    x, y, z = s.outputs["X"], s.outputs["Y"], s.outputs["Z"]
    yellow, blue, white = (0.92, 0.66, 0.06), (0.06, 0.10, 0.42), (0.92, 0.92, 0.88)

    def circ(cx, cy, r, u=x, v=y):
        d = nd(nt, "ShaderNodeCombineXYZ")
        lk(nt, mth(nt, "SUBTRACT", u, cx), d.inputs[0])
        lk(nt, mth(nt, "SUBTRACT", v, cy), d.inputs[1])
        ln = nd(nt, "ShaderNodeVectorMath", operation="LENGTH")
        lk(nt, d.outputs[0], ln.inputs[0])
        return mth(nt, "LESS_THAN", ln.outputs["Value"], r)

    def band(v, a, b_):
        return mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", v, a), mth(nt, "LESS_THAN", v, b_))

    txt = ramp(nt, tnoise(nt, coords(nt, "Object", scale=(260, 60, 260)), 1.0, 2, 0.5), [(0.47, 0.0), (0.53, 1.0)])
    if kind == "lid_top":            # blue lid top: yellow sweep, cartoon face, white title bar
        col = mix(nt, 1.0, blue, blue)
        sweep = mth(nt, "GREATER_THAN", mth(nt, "ADD", y, mth(nt, "MULTIPLY", x, 0.5)), 0.03)
        col = mix(nt, sweep, col, yellow)
        face = circ(-0.06, 0.0, 0.045)
        col = mix(nt, mth(nt, "MAXIMUM", circ(-0.095, 0.035, 0.018), circ(-0.025, 0.035, 0.018)), col, (0.35, 0.2, 0.1))
        col = mix(nt, face, col, (0.86, 0.62, 0.38))
        col = mix(nt, mth(nt, "MULTIPLY", circ(-0.07, 0.008, 0.007), 1.0), col, (0.05, 0.03, 0.02))
        col = mix(nt, mth(nt, "MULTIPLY", circ(-0.045, 0.008, 0.007), 1.0), col, (0.05, 0.03, 0.02))
        bar = mth(nt, "MULTIPLY", band(x, 0.01, 0.11), band(y, -0.055, -0.02))
        col = mix(nt, bar, col, white)
        col = mix(nt, mth(nt, "MULTIPLY", bar, txt), col, (0.75, 0.08, 0.06))
    elif kind == "box_side":          # yellow base / lid rim: blue band + white label on one end
        col = mix(nt, 1.0, yellow, yellow)
        col = mix(nt, band(z, 0.055, 0.07), col, blue)
        lab = mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", x, 0.125), band(z, 0.015, 0.05))
        col = mix(nt, lab, col, white)
        col = mix(nt, mth(nt, "MULTIPLY", lab, txt), col, (0.1, 0.1, 0.1))
    elif kind == "blue_box":          # blue branded box: white end label with red stripe
        col = mix(nt, 1.0, (0.05, 0.22, 0.62), (0.05, 0.22, 0.62))
        nrm = nd(nt, "ShaderNodeTexCoord").outputs["Normal"]
        sn = nd(nt, "ShaderNodeSeparateXYZ")
        lk(nt, nrm, sn.inputs[0])
        endf = mth(nt, "GREATER_THAN", mth(nt, "ABSOLUTE", sn.outputs["Y"]), 0.5)
        u = mth(nt, "FRACT", mth(nt, "DIVIDE", x, 0.20))
        v = mth(nt, "FRACT", mth(nt, "DIVIDE", z, 0.115))
        lab = mth(nt, "MULTIPLY", endf, mth(nt, "MULTIPLY", band(u, 0.2, 0.8), band(v, 0.25, 0.75)))
        col = mix(nt, lab, col, white)
        col = mix(nt, mth(nt, "MULTIPLY", lab, band(v, 0.62, 0.7)), col, (0.8, 0.08, 0.06))
        col = mix(nt, mth(nt, "MULTIPLY", lab, mth(nt, "MULTIPLY", band(v, 0.32, 0.52), txt)), col, (0.1, 0.1, 0.15))
    else:                             # "yellow_wall": stacked yellow boxes seen end-on (grid 0.165 x 0.09)
        col = mix(nt, 1.0, yellow, yellow)
        u = mth(nt, "FRACT", mth(nt, "DIVIDE", x, 0.165))
        v = mth(nt, "FRACT", mth(nt, "DIVIDE", z, 0.09))
        lab = mth(nt, "MULTIPLY", band(u, 0.12, 0.6), band(v, 0.2, 0.8))
        col = mix(nt, lab, col, blue)
        col = mix(nt, mth(nt, "MULTIPLY", band(u, 0.66, 0.9), band(v, 0.35, 0.65)), col, white)
        col = mix(nt, band(v, 0.0, 0.06), col, (0.55, 0.38, 0.05))
    dirt = ramp(nt, tnoise(nt, P, 30, 4), [(0.55, 0.0), (0.8, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", dirt, 0.15), col, (0.3, 0.25, 0.2))
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.55
    return m


def newspaper_material(name="newspaper"):
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    lines = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    lk(nt, P, lines.inputs["Vector"])
    lines.inputs["Scale"].default_value = 260
    words = ramp(nt, tnoise(nt, coords(nt, "Object", scale=(90, 8, 90)), 1, 2), [(0.35, 0.0), (0.4, 1.0)])
    t = mth(nt, "MULTIPLY", ramp(nt, lines.outputs["Fac"], [(0.55, 0.0), (0.6, 1.0)]), words)
    vor = nd(nt, "ShaderNodeTexVoronoi")
    lk(nt, P, vor.inputs["Vector"])
    vor.inputs["Scale"].default_value = 9
    photo = ramp(nt, vor.outputs["Distance"], [(0.0, 1.0), (0.25, 1.0), (0.27, 0.0)])
    pc = mix(nt, tnoise(nt, P, 40), (0.25, 0.22, 0.2), (0.6, 0.45, 0.4))
    col = mix(nt, mth(nt, "MULTIPLY", t, 0.7), (0.80, 0.79, 0.74), (0.12, 0.12, 0.12))
    col = mix(nt, mth(nt, "MULTIPLY", photo, 0.8), col, pc)
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def make_materials(M):
    M["sole_white"] = noisy("sneaker_sole_white", (0.90, 0.90, 0.87), (0.78, 0.77, 0.73), 25, (0.55, 0.7), bump_s=0.1)
    M["lining"] = simple("sneaker_lining", (0.05, 0.06, 0.10), 0.85)
    M["lace_white"] = noisy("sneaker_lace", (0.9, 0.9, 0.88), (0.75, 0.75, 0.72), 60, (0.7, 0.85), bump_s=0.3)
    cw = {
        "navy": ((0.05, 0.09, 0.28), (0.25, 0.42, 0.7)),
        "blue": ((0.12, 0.27, 0.58), (0.62, 0.72, 0.85)),
        "pink": ((0.86, 0.45, 0.58), (0.97, 0.78, 0.84)),
        "mint": ((0.45, 0.70, 0.62), (0.70, 0.72, 0.72)),
        "grey": ((0.42, 0.44, 0.46), (0.62, 0.86, 0.78)),
        "maroon": ((0.32, 0.04, 0.10), (0.06, 0.07, 0.25)),
        "lightblue": ((0.42, 0.66, 0.86), (0.92, 0.94, 0.96)),
    }
    M["knit"] = {k: knit_material("knit_" + k, a, b_) for k, (a, b_) in cw.items()}
    M["box_lid_top"] = box_print_material("shoebox_lid_print", "lid_top")
    M["box_side"] = box_print_material("shoebox_side_print", "box_side")
    M["box_inner"] = noisy("shoebox_inner_kraft", (0.86, 0.83, 0.76), (0.76, 0.72, 0.64), 20, (0.8, 0.9), bump_s=0.02)
    M["box_blue"] = box_print_material("bluebox_print", "blue_box")
    M["box_wall_yellow"] = box_print_material("shoebox_wall_print", "yellow_wall")
    M["newspaper"] = newspaper_material()
    M["tissue"] = noisy("tissue_white", (0.93, 0.93, 0.91), (0.86, 0.86, 0.84), 30, (0.85, 0.95), bump_s=0.2)
    M["tarp"] = noisy("tarp_white", (0.86, 0.87, 0.87), (0.62, 0.62, 0.60), 3, (0.5, 0.7), bump_s=0.15, grime=0.5)
    M["tape"] = simple("carton_tape", (0.62, 0.47, 0.25), 0.45)
    M["bottle_green"] = simple("bottle_green", (0.12, 0.55, 0.12), 0.45)
    M["bottle_orange"] = simple("bottle_orange", (0.95, 0.48, 0.03), 0.45)
    M["cap_white"] = simple("cap_white", (0.9, 0.9, 0.88), 0.5)


# ====================================================================== meshes
def _finish(bm, name, mats, smooth=True):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    for p in me.polygons:
        p.use_smooth = smooth
    me.use_auto_smooth = True
    me.auto_smooth_angle = radians(55)
    return me


def _ss(a, b, t):
    t = max(0.0, min(1.0, (t - a) / (b - a)))
    return t * t * (3 - 2 * t)


_SNEAKERS = {}


def sneaker_mesh(colour, side, L_, M, laces=False):
    """kids' knit sneaker, closed shell with a real foot-opening dish. side=+1 right, -1 left."""
    key = (colour, side, round(L_, 3), laces)
    if key in _SNEAKERS:
        return _SNEAKERS[key]
    k = L_ / 0.20
    N, S = 20, 18
    sole_h = 0.020 * k
    bm = bmesh.new()
    rings, meta = [], []
    hw_ctrl = [(0.0, 0.115), (0.15, 0.135), (0.42, 0.125), (0.70, 0.19), (0.85, 0.185), (1.0, 0.13)]

    def hw(u):
        for (u0, w0), (u1, w1) in zip(hw_ctrl, hw_ctrl[1:]):
            if u <= u1:
                t = (u - u0) / (u1 - u0)
                return (w0 + (w1 - w0) * t * t * (3 - 2 * t)) * L_
        return hw_ctrl[-1][1] * L_

    def top(u):   # upper height profile heel -> toe
        return k * (0.070 - 0.010 * _ss(0.35, 0.6, u) - 0.020 * _ss(0.65, 0.97, u))

    us = [0.03 + 0.94 * i / (N - 1) for i in range(N)]
    for u in us:
        cap = 0.10
        shrink = 1.0
        if u < cap:
            shrink = 0.35 + 0.65 * sqrt(max(0, 1 - ((cap - u) / cap) ** 2))
        if u > 1 - cap:
            shrink = 0.35 + 0.65 * sqrt(max(0, 1 - ((u - 1 + cap) / cap) ** 2))
        x = (u - 0.5) * L_
        c = side * 0.018 * L_ * sin(pi * u)
        w = hw(u) * shrink
        tp = top(u) * (0.55 + 0.45 * shrink)
        spring = 0.012 * k * _ss(0.75, 1.0, u) ** 2
        mid = sole_h + 0.006 * k
        ring = []
        for j in range(S):
            a = 2 * pi * j / S
            cy, sz = cos(a), sin(a)
            s = math.copysign(abs(sz) ** 0.45, sz)
            yy = c + w * math.copysign(abs(cy) ** 0.45, cy) * (1 - 0.22 * max(s, 0) ** 2)
            zz = mid + (tp - mid) * s if s >= 0 else mid * (1 + s)
            # foot opening: dish the top down to just above the insole between heel and instep
            win = _ss(0.10, 0.16, u) * (1 - _ss(0.40, 0.50, u))
            wt = win * _ss(0.55, 0.85, s)
            floor_z = sole_h + 0.012 * k
            zz = zz - wt * (zz - floor_z)
            ring.append(bm.verts.new((x, yy, zz + spring)))
        rings.append(ring)
        meta.append(u)
    faces = []
    for i in range(N - 1):
        for j in range(S):
            f = bm.faces.new((rings[i][j], rings[i][(j + 1) % S], rings[i + 1][(j + 1) % S], rings[i + 1][j]))
            faces.append(f)
    for idx, end_x in ((0, -0.5 * L_), (N - 1, 0.5 * L_)):     # rounded end caps (triangle fans)
        ring = rings[idx]
        cz = sum(v.co.z for v in ring) / S
        cyc = sum(v.co.y for v in ring) / S
        tip = bm.verts.new((end_x, cyc, cz * 0.8))
        for j in range(S):
            faces.append(bm.faces.new((ring[j], ring[(j + 1) % S], tip) if idx == N - 1 else (ring[(j + 1) % S], ring[j], tip)))
    # materials: 0 knit, 1 sole, 2 lining, 3 laces
    for f in bm.faces:
        cen = f.calc_center_median()
        u = cen.x / L_ + 0.5
        spring = 0.012 * k * _ss(0.75, 1.0, u) ** 2
        zr = cen.z - spring
        win = _ss(0.10, 0.16, u) * (1 - _ss(0.40, 0.50, u))
        if zr < sole_h:
            f.material_index = 1
        elif win > 0.5 and zr < sole_h + 0.02 * k and abs(cen.y) < hw(u) * 0.75:
            f.material_index = 2
        elif laces and 0.50 < u < 0.74 and zr > top(u) * 0.9 - 0.004:
            f.material_index = 3
        else:
            f.material_index = 0
    me = _finish(bm, "sneaker_%s_%s_%d%s" % (colour, "R" if side > 0 else "L", int(L_ * 1000), "_lace" if laces else ""),
                 [M["knit"][colour], M["sole_white"], M["lining"], M["lace_white"]])
    _SNEAKERS[key] = me
    return me


def open_box_mesh(name, Lx, Wy, H, t, mat_side, mat_bottom, mat_inner, lid=False):
    """open-top box (or lid when lid=True: opening faces down, printed top up). Origin bottom-centre."""
    bm = bmesh.new()
    ox, oy, ix, iy = Lx / 2, Wy / 2, Lx / 2 - t, Wy / 2 - t
    O = [bm.verts.new(p) for p in ((-ox, -oy, 0), (ox, -oy, 0), (ox, oy, 0), (-ox, oy, 0))]
    OT = [bm.verts.new(p) for p in ((-ox, -oy, H), (ox, -oy, H), (ox, oy, H), (-ox, oy, H))]
    I = [bm.verts.new(p) for p in ((-ix, -iy, t), (ix, -iy, t), (ix, iy, t), (-ix, iy, t))]
    IT = [bm.verts.new(p) for p in ((-ix, -iy, H), (ix, -iy, H), (ix, iy, H), (-ix, iy, H))]
    fb = bm.faces.new(O[::-1])
    fb.material_index = 1
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((O[i], O[j], OT[j], OT[i])).material_index = 0
        bm.faces.new((OT[i], OT[j], IT[j], IT[i])).material_index = 0
        bm.faces.new((IT[i], IT[j], I[j], I[i])).material_index = 2
    bm.faces.new(I).material_index = 2
    if lid:
        bmesh.ops.transform(bm, matrix=Matrix.Translation((0, 0, H)) @ Matrix.Rotation(pi, 4, "X"), verts=bm.verts)
    return _finish(bm, name, [mat_side, mat_bottom, mat_inner], smooth=False)


def closed_box_mesh(name, Lx, Wy, H, mat):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, H / 2)) @ Matrix.Diagonal((Lx, Wy, H, 1)))
    return _finish(bm, name, [mat], smooth=False)


def paper_ball_mesh(name, r, seed, mat):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)
    for v in bm.verts:
        n = v.co.normalized()
        d = 0.30 * noise.noise(n * 2.2 + Vector((seed, 0, 0))) + 0.18 * noise.noise(n * 6 + Vector((0, seed, 0)))
        v.co = n * r * (1 + d)
    mn = min(v.co.z for v in bm.verts)
    bmesh.ops.translate(bm, vec=(0, 0, -mn), verts=bm.verts)
    return _finish(bm, name, [mat], smooth=False)


def sheet_mesh(name, w, d, mat, fold=0.0, crumple=0.0, thick=0.0015, res=(10, 8), seed=0):
    """paper/tissue sheet: optional centre fold (tent height) and crumple, solidified"""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=res[0], y_segments=res[1], size=0.5)
    for v in bm.verts:
        x, y = v.co.x * w, v.co.y * d
        z = fold * (1 - abs(v.co.x) * 2) + crumple * (0.5 + noise.noise(Vector((x * 18, y * 18, seed))))
        v.co = Vector((x, y, max(0.0, z)))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    mn = min(v.co.z for v in bm.verts)
    bmesh.ops.translate(bm, vec=(0, 0, -mn), verts=bm.verts)
    return _finish(bm, name, [mat])


def tarp_mesh(name, w, d, mat, seed=3):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=36, y_segments=44, size=0.5)
    for v in bm.verts:
        x, y = v.co.x * w, v.co.y * d
        edge = max(abs(v.co.x), abs(v.co.y)) * 2
        z = 0.003 * (0.5 + noise.noise(Vector((x * 3, y * 3, seed)))) + 0.012 * max(0.0, edge - 0.92) * 10 * (0.5 + noise.noise(Vector((x * 2, y * 2, 9))))
        v.co = Vector((x + 0.02 * noise.noise(Vector((x, y, 4))), y, z))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.0012)
    return _finish(bm, name, [mat])


def lathe_bottle_mesh(name, prof, mat_body, mat_cap, cap_from, seg=24, squash=1.0):
    """bottle from a (r, z) profile; faces above z=cap_from get the cap material"""
    bm = bmesh.new()
    rings = []
    for r, z in prof:
        rings.append([bm.verts.new((r * cos(2 * pi * j / seg), r * sin(2 * pi * j / seg) * squash, z)) for j in range(seg)])
    for a, b in zip(rings, rings[1:]):
        for j in range(seg):
            bm.faces.new((a[j], a[(j + 1) % seg], b[(j + 1) % seg], b[j]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    for f in bm.faces:
        f.material_index = 1 if f.calc_center_median().z > cap_from else 0
    return _finish(bm, name, [mat_body, mat_cap])


def zero_area_faces(obs):
    bad = 0
    for o in obs:
        if o.type == "MESH":
            bad += sum(1 for p in o.data.polygons if p.area < 1e-9)
    return bad
