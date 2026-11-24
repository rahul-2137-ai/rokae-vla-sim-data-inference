"""Shared helpers for build_scene.py: node utilities, materials, mesh builders, asset import.
Conventions: metres, Z-up, floor top at z=0. Every object gets ob["sim"] in {static, dynamic, visual}.
"""
import bpy, bmesh, math, os, random
from math import pi, sin, cos, sqrt, radians
from mathutils import Vector, Matrix, Euler, noise

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
COLL = None          # set by init()
R = random.uniform


def init():
    global COLL
    bpy.ops.wm.read_factory_settings(use_empty=True)
    COLL = bpy.context.scene.collection
    random.seed(7)


# ====================================================================== nodes
def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt, nt.nodes["Principled BSDF"]


def nd(nt, typ, **kw):
    n = nt.nodes.new(typ)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def lk(nt, a, b):
    nt.links.new(a, b)


def setin(nt, sock, v):
    if isinstance(v, bpy.types.NodeSocket):
        lk(nt, v, sock)
    else:
        dv = sock.default_value
        n = len(dv) if hasattr(dv, "__len__") else 0
        if isinstance(v, (int, float)) and n:
            v = (v,) * min(n, 3) + ((1.0,) if n == 4 else ())
        elif isinstance(v, (tuple, list)) and len(v) == 3 and n == 4:
            v = (*v, 1.0)
        sock.default_value = v


def mth(nt, op, a, b=0.0, clamp=False):
    n = nd(nt, "ShaderNodeMath", operation=op, use_clamp=clamp)
    setin(nt, n.inputs[0], a)
    setin(nt, n.inputs[1], b)
    return n.outputs[0]


def mix(nt, fac, a, b, blend="MIX"):
    n = nd(nt, "ShaderNodeMixRGB", blend_type=blend)
    setin(nt, n.inputs["Fac"], fac)
    setin(nt, n.inputs["Color1"], a)
    setin(nt, n.inputs["Color2"], b)
    return n.outputs["Color"]


def ramp(nt, fac, stops, interp="LINEAR"):
    n = nd(nt, "ShaderNodeValToRGB")
    cr = n.color_ramp
    cr.interpolation = interp
    while len(cr.elements) < len(stops):
        cr.elements.new(0.5)
    for e, (p, c) in zip(cr.elements, stops):
        e.position = p
        e.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c[:3], 1)
    lk(nt, fac, n.inputs["Fac"])
    return n.outputs["Color"]


def tnoise(nt, vec, scale, detail=4.0, rough=0.5, dist=0.0, out="Fac"):
    n = nd(nt, "ShaderNodeTexNoise")
    if vec is not None:
        lk(nt, vec, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    n.inputs["Distortion"].default_value = dist
    return n.outputs[out]


def coords(nt, kind="Object", offset=(0, 0, 0), scale=(1, 1, 1)):
    tc = nd(nt, "ShaderNodeTexCoord")
    m = nd(nt, "ShaderNodeMapping")
    m.inputs["Location"].default_value = offset
    m.inputs["Scale"].default_value = scale
    lk(nt, tc.outputs[kind], m.inputs["Vector"])
    return m.outputs["Vector"]


def bump(nt, bsdf, height, strength=0.3, distance=0.01, normal=None):
    b = nd(nt, "ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = distance
    lk(nt, height, b.inputs["Height"])
    if normal is not None:
        lk(nt, normal, b.inputs["Normal"])
    lk(nt, b.outputs["Normal"], bsdf.inputs["Normal"])
    return b.outputs["Normal"]


def tex_path(aid, kind):
    return os.path.join(ASSETS, aid, "%s_%s.jpg" % (aid, kind))


def img(nt, aid, kind, vec, noncolor=False, box=True):
    n = nd(nt, "ShaderNodeTexImage")
    n.image = bpy.data.images.load(tex_path(aid, kind), check_existing=True)
    if noncolor:
        n.image.colorspace_settings.name = "Non-Color"
    if box:
        n.projection = "BOX"
        n.projection_blend = 0.3
    lk(nt, vec, n.inputs["Vector"])
    return n.outputs["Color"]


def ao(nt, dist, inside=False, only_local=True, samples=8):
    n = nd(nt, "ShaderNodeAmbientOcclusion", inside=inside, only_local=only_local, samples=samples)
    n.inputs["Distance"].default_value = dist
    return n.outputs["AO"]


def hsv(nt, col, h=0.5, s=1.0, v=1.0):
    n = nd(nt, "ShaderNodeHueSaturation")
    n.inputs["Hue"].default_value, n.inputs["Saturation"].default_value, n.inputs["Value"].default_value = h, s, v
    lk(nt, col, n.inputs["Color"])
    return n.outputs["Color"]


def bw(nt, col):
    n = nd(nt, "ShaderNodeRGBToBW")
    lk(nt, col, n.inputs[0])
    return n.outputs[0]


def maprange(nt, v, a, b, c, d):
    n = nd(nt, "ShaderNodeMapRange", clamp=True)
    lk(nt, v, n.inputs[0])
    n.inputs[1].default_value, n.inputs[2].default_value, n.inputs[3].default_value, n.inputs[4].default_value = a, b, c, d
    return n.outputs[0]


# ====================================================================== materials
ROUGH_MIN = 0.4   # baked lighting freezes reflections, so keep everything fairly rough


def frosted_glass(name, tint=(0.85, 0.86, 0.82)):
    """thin dirty frosted pane: diffuse transmission (view-independent, bakes cleanly, still lets daylight in)"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nd(nt, "ShaderNodeOutputMaterial")
    P = coords(nt, "Object")
    dirt = ramp(nt, tnoise(nt, P, 6, 8, 0.7, 0.3), [(0.35, 0.0), (0.75, 1.0)])
    sep = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, P, sep.inputs[0])
    lowdirt = maprange(nt, sep.outputs["Z"], 0.9, 2.0, 0.6, 0.0)
    d = mth(nt, "MINIMUM", mth(nt, "ADD", mth(nt, "MULTIPLY", dirt, 0.5), lowdirt), 1.0)
    col = mix(nt, d, tint, (0.38, 0.33, 0.26))
    tr = nd(nt, "ShaderNodeBsdfTranslucent")
    lk(nt, col, tr.inputs["Color"])
    df = nd(nt, "ShaderNodeBsdfDiffuse")
    lk(nt, col, df.inputs["Color"])
    mx = nd(nt, "ShaderNodeMixShader")
    lk(nt, maprange(nt, d, 0, 1, 0.25, 0.7), mx.inputs["Fac"])
    lk(nt, tr.outputs[0], mx.inputs[1])
    lk(nt, df.outputs[0], mx.inputs[2])
    lk(nt, mx.outputs[0], out.inputs["Surface"])
    return m


def simple(name, color, rough=0.6, metal=0.0, spec=0.5, emit=None, estr=0.0, trans=0.0, ior=1.45):
    rough = max(rough, ROUGH_MIN) if not emit else rough
    m, nt, b = new_mat(name)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular"].default_value = spec
    b.inputs["Transmission"].default_value = trans
    b.inputs["IOR"].default_value = ior
    if emit:
        b.inputs["Emission"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = estr
    return m


def noisy(name, c1, c2, scale=8.0, rough=(0.5, 0.8), metal=0.0, bump_s=0.15, detail=6.0, stretch=(1, 1, 1), grime=0.0):
    """two-tone noise material; optional AO crevice grime"""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object", scale=stretch)
    f = tnoise(nt, P, scale, detail, 0.6)
    col = mix(nt, ramp(nt, f, [(0.3, 0.0), (0.7, 1.0)]), c1, c2)
    if grime:
        g = ramp(nt, ao(nt, 0.05), [(0.4, 1.0), (0.95, 0.0)])
        col = mix(nt, mth(nt, "MULTIPLY", g, grime), col, (0.05, 0.04, 0.03))
    lk(nt, col, b.inputs["Base Color"])
    lk(nt, maprange(nt, f, 0, 1, max(rough[0], ROUGH_MIN), max(rough[1], ROUGH_MIN)), b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = metal
    if bump_s:
        bump(nt, b, tnoise(nt, P, scale * 6, 4), bump_s, 0.004)
    return m


def coords_rot(nt, offset, scale, rot_z):
    tc = nd(nt, "ShaderNodeTexCoord")
    m = nd(nt, "ShaderNodeMapping")
    m.inputs["Location"].default_value = offset
    m.inputs["Scale"].default_value = scale
    m.inputs["Rotation"].default_value = (0, 0, rot_z)
    lk(nt, tc.outputs["Object"], m.inputs["Vector"])
    return m.outputs["Vector"]


def wall_material(name, base=(1.0, 0.86, 0.55), damp=0.0, peel=0.6, seed=0):
    """aged distemper over plaster: two differently scaled/rotated image samples blended by low-freq
    noise (no visible tiling), per-wall seed, stains, AO grime that follows geometry, peeled patches"""
    m, nt, b = new_mat(name)
    rs = random.Random(seed * 7919 + 13)
    so = (rs.uniform(0, 50), rs.uniform(0, 50), rs.uniform(0, 50))
    P = coords(nt, "Object", offset=so)
    Pt = coords_rot(nt, (rs.uniform(0, 9), rs.uniform(0, 9), 0), (0.42,) * 3, rs.uniform(0, 6.28))
    Pt2 = coords_rot(nt, (rs.uniform(0, 9), rs.uniform(0, 9), 0), (0.27,) * 3, rs.uniform(0, 6.28))
    Pd = coords_rot(nt, (rs.uniform(0, 9), rs.uniform(0, 9), 0.2), (0.7,) * 3, rs.uniform(0, 6.28))
    blend = ramp(nt, tnoise(nt, P, 0.35, 3, 0.5), [(0.4, 0.0), (0.6, 1.0)])
    plas = mix(nt, blend, img(nt, "worn_plaster_wall", "Diffuse", Pt), img(nt, "worn_plaster_wall", "Diffuse", Pt2))
    col = mix(nt, 1.0, hsv(nt, plas, s=0.15, v=1.45), base, "MULTIPLY")
    # large water / smoke stains
    big = ramp(nt, tnoise(nt, P, 0.8, 8, 0.65, 0.5), [(0.35, 0.0), (0.72, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", big, 0.35), col, (0.58, 0.45, 0.24))
    mott = ramp(nt, tnoise(nt, P, 6.0, 8, 0.75, 0.3), [(0.42, 0.0), (0.78, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", mott, 0.18), col, (0.50, 0.40, 0.22))
    # grime rising from the floor
    sep = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, P, sep.inputs[0])
    low = maprange(nt, sep.outputs["Z"], 0.0, 1.6, 1.0, 0.0)
    gr = ramp(nt, mth(nt, "MULTIPLY", low, tnoise(nt, P, 2.5, 6, 0.7)), [(0.08, 0.0), (0.42, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", gr, 0.75), col, (0.25, 0.17, 0.08))
    # streaks running down (stretched vertically)
    Ps = coords(nt, "Object", scale=(2.0, 2.0, 0.25))
    st = ramp(nt, tnoise(nt, Ps, 6.0, 6, 0.6, 0.5), [(0.62, 0.0), (0.80, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", st, 0.35), col, (0.35, 0.25, 0.12))
    # black scuffs / hand marks
    Pk = coords(nt, "Object", scale=(1.0, 1.0, 3.0))
    sc = ramp(nt, tnoise(nt, Pk, 9.0, 5, 0.75, 1.5), [(0.64, 0.0), (0.70, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", sc, 0.8), col, (0.07, 0.06, 0.05))
    sp = ramp(nt, tnoise(nt, P, 55.0, 3, 0.6), [(0.70, 0.0), (0.73, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", sp, 0.7), col, (0.10, 0.08, 0.06))
    # geometry-following grime: floor line, corners, behind/around machines, furniture, switches
    occ = ramp(nt, ao(nt, 0.45, only_local=False, samples=16), [(0.35, 1.0), (0.9, 0.0)])
    occ = mth(nt, "MULTIPLY", occ, maprange(nt, tnoise(nt, P, 5.0, 6, 0.7), 0.3, 0.7, 0.55, 1.0))
    col = mix(nt, mth(nt, "MULTIPLY", occ, 0.75), col, (0.20, 0.14, 0.07))
    if damp:
        dn = ramp(nt, tnoise(nt, P, 3.0, 8, 0.7, 0.8), [(0.25, 0.0), (0.6, 1.0)])
        col = mix(nt, mth(nt, "MULTIPLY", dn, damp), col, (0.14, 0.11, 0.07))
    # peeled paint revealing damaged plaster / brick
    pn = tnoise(nt, P, 2.3, 12, 0.68, 0.5)
    lo = peel - 0.1 * damp
    pm = ramp(nt, pn, [(lo, 0.0), (lo + 0.006, 1.0)])
    edge = ramp(nt, pn, [(lo - 0.008, 0.0), (lo, 1.0), (lo + 0.006, 0.0)])
    under = img(nt, "damaged_plaster", "Diffuse", Pd)
    col = mix(nt, mth(nt, "MULTIPLY", edge, 0.5), col, (0.30, 0.24, 0.16))
    col = mix(nt, pm, col, hsv(nt, under, s=0.35, v=1.15))
    lk(nt, col, b.inputs["Base Color"])
    r1 = img(nt, "worn_plaster_wall", "Rough", Pt, True)
    lk(nt, mix(nt, pm, r1, (0.95, 0.95, 0.95)), b.inputs["Roughness"])
    b.inputs["Specular"].default_value = 0.3
    d1 = img(nt, "worn_plaster_wall", "Displacement", Pt, True)
    d2 = img(nt, "damaged_plaster", "Displacement", Pd, True)
    h = mth(nt, "ADD", mth(nt, "MULTIPLY", bw(nt, d1), 0.5), mth(nt, "MULTIPLY", pm, mth(nt, "SUBTRACT", mth(nt, "MULTIPLY", bw(nt, d2), 0.6), 0.5)))
    bump(nt, b, h, 0.5, 0.01)
    return m


def floor_material():
    """worn concrete tiles 60 cm, grout lines, per-tile variation, scuffs"""
    m, nt, b = new_mat("floor_tiles")
    P = coords(nt, "Object", offset=(0.13, 0.2, 0))
    Pt = coords(nt, "Object", scale=(0.5, 0.5, 0.5))
    br = nd(nt, "ShaderNodeTexBrick", offset=0.0)
    lk(nt, P, br.inputs["Vector"])
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = 0.6
    br.inputs["Row Height"].default_value = 0.6
    br.inputs["Mortar Size"].default_value = 0.005
    br.inputs["Mortar Smooth"].default_value = 0.3
    br.inputs["Bias"].default_value = 0.0
    br.inputs["Color1"].default_value = (0.85, 0.85, 0.85, 1)
    br.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1)
    br.inputs["Mortar"].default_value = (0.25, 0.25, 0.25, 1)
    conc = img(nt, "concrete_floor_worn_001", "Diffuse", Pt)
    col = mix(nt, 1.0, hsv(nt, conc, s=0.3, v=0.9), br.outputs["Color"], "MULTIPLY")
    n1 = tnoise(nt, P, 1.4, 8, 0.7, 0.5)
    col = mix(nt, ramp(nt, n1, [(0.3, 0.0), (0.75, 0.7)]), col, (0.08, 0.075, 0.068))
    sp = ramp(nt, tnoise(nt, P, 22, 4, 0.6), [(0.70, 0.0), (0.73, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", sp, 0.4), col, (0.55, 0.55, 0.52))
    ink = ramp(nt, tnoise(nt, coords(nt, "Object", offset=(5, 3, 0)), 9, 5, 0.7, 1.0), [(0.70, 0.0), (0.72, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", ink, 0.85), col, (0.02, 0.02, 0.022))
    occ = ramp(nt, ao(nt, 0.35, only_local=False, samples=16), [(0.35, 1.0), (0.9, 0.0)])
    col = mix(nt, mth(nt, "MULTIPLY", occ, 0.7), col, (0.05, 0.045, 0.04))
    lk(nt, col, b.inputs["Base Color"])
    r = img(nt, "concrete_floor_worn_001", "Rough", Pt, True)
    lk(nt, mix(nt, ramp(nt, n1, [(0.3, 0.0), (0.8, 0.6)]), maprange(nt, bw(nt, r), 0, 1, 0.55, 0.95), (0.5, 0.5, 0.5)), b.inputs["Roughness"])
    d = img(nt, "concrete_floor_worn_001", "Displacement", Pt, True)
    bump(nt, b, mth(nt, "ADD", br.outputs["Fac"], mth(nt, "MULTIPLY", bw(nt, d), 0.3)), -0.4, 0.004)
    return m


def wood_material(name, tint=(1, 1, 1), rot90=False):
    m, nt, b = new_mat(name)
    Pt = coords(nt, "Object", scale=(1.0, 0.25, 1.0) if rot90 else (0.25, 1.0, 1.0))
    col = img(nt, "wood_table_worn", "Diffuse", Pt)
    lk(nt, mix(nt, 1.0, col, tint, "MULTIPLY"), b.inputs["Base Color"])
    lk(nt, img(nt, "wood_table_worn", "Rough", Pt, True), b.inputs["Roughness"])
    bump(nt, b, bw(nt, img(nt, "wood_table_worn", "Displacement", Pt, True)), 0.3, 0.003)
    return m


def painted_metal(name, paint, wear_col=(0.32, 0.31, 0.30), wear=0.8, grime=0.7):
    """painted steel with AO-inside edge wear, crevice grime and rough-map variation"""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    Pt = coords(nt, "Object", scale=(1.5, 1.5, 1.5))
    rmap = bw(nt, img(nt, "rusty_painted_metal", "Rough", Pt, True))
    n = tnoise(nt, P, 4.0, 6, 0.6)
    col = mix(nt, ramp(nt, n, [(0.3, 0.0), (0.7, 1.0)]), paint, tuple(c * 0.85 for c in paint))
    edge = ao(nt, 0.012, inside=True)
    em = mth(nt, "MULTIPLY", ramp(nt, edge, [(0.55, 1.0), (0.85, 0.0)]),
             ramp(nt, tnoise(nt, P, 18, 6, 0.7, 0.4), [(0.50, 0.0), (0.62, 1.0)]))
    em = mth(nt, "MULTIPLY", em, wear)
    crev = mth(nt, "MULTIPLY", ramp(nt, ao(nt, 0.08), [(0.35, 1.0), (0.95, 0.0)]), grime)
    col = mix(nt, crev, col, (0.04, 0.035, 0.03))
    col = mix(nt, em, col, wear_col)
    lk(nt, col, b.inputs["Base Color"])
    lk(nt, mix(nt, em, maprange(nt, rmap, 0, 1, 0.5, 0.75), (0.5, 0.5, 0.5)), b.inputs["Roughness"])
    lk(nt, em, b.inputs["Metallic"])
    bump(nt, b, mth(nt, "ADD", mth(nt, "MULTIPLY", rmap, 0.4), mth(nt, "MULTIPLY", em, -0.3)), 0.25, 0.002)
    return m


def spatter_material(name="paint_spatter", base=(0.27, 0.26, 0.25)):
    """workbench top covered in years of screen-printing ink"""
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    v = nd(nt, "ShaderNodeTexVoronoi")
    lk(nt, P, v.inputs["Vector"])
    v.inputs["Scale"].default_value = 40
    vc = hsv(nt, v.outputs["Color"], s=0.55, v=0.6)
    mask = ramp(nt, tnoise(nt, P, 17, 6, 0.75, 1.2), [(0.60, 0.0), (0.64, 1.0)])
    col = mix(nt, tnoise(nt, P, 4, 5), base, (0.13, 0.125, 0.12))
    col = mix(nt, mth(nt, "MULTIPLY", mask, 0.8), col, vc)
    white = ramp(nt, tnoise(nt, P, 31, 5, 0.8, 2.0), [(0.63, 0.0), (0.66, 1.0)])
    col = mix(nt, white, col, (0.78, 0.77, 0.73))
    black = ramp(nt, tnoise(nt, coords(nt, "Object", offset=(3, 1, 0)), 12, 5, 0.8, 1.0), [(0.56, 0.0), (0.60, 1.0)])
    col = mix(nt, black, col, (0.03, 0.03, 0.035))
    lk(nt, col, b.inputs["Base Color"])
    lk(nt, mix(nt, black, 0.65, 0.45), b.inputs["Roughness"])
    bump(nt, b, mth(nt, "ADD", mth(nt, "ADD", mask, white), black), 0.25, 0.002)
    return m


def sack_material(name="woven_sack", tint=(0.82, 0.82, 0.80), dirt=0.45):
    m, nt, b = new_mat(name)
    P = coords(nt, "Object")
    w1 = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z")
    w2 = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    w3 = nd(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    for w in (w1, w2, w3):
        lk(nt, P, w.inputs["Vector"])
        w.inputs["Scale"].default_value = 260
    weave = mth(nt, "MULTIPLY", w1.outputs["Fac"], mth(nt, "MAXIMUM", w2.outputs["Fac"], w3.outputs["Fac"]))
    dn = ramp(nt, tnoise(nt, P, 3.5, 6, 0.7), [(0.35, 0.0), (0.8, 1.0)])
    sep = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, coords(nt, "Generated"), sep.inputs[0])
    bottom = maprange(nt, sep.outputs["Z"], 0.0, 0.35, 1.0, 0.0)
    col = mix(nt, mth(nt, "MULTIPLY", mth(nt, "MAXIMUM", dn, bottom), dirt), tint, (0.48, 0.45, 0.40))
    crev = ramp(nt, ao(nt, 0.06), [(0.4, 1.0), (0.95, 0.0)])
    col = mix(nt, mth(nt, "MULTIPLY", crev, 0.5), col, (0.30, 0.28, 0.25))
    lk(nt, col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.48
    b.inputs["Sheen"].default_value = 0.5
    b.inputs["Specular"].default_value = 0.45
    h = mth(nt, "ADD", mth(nt, "MULTIPLY", weave, 0.35), mth(nt, "MULTIPLY", tnoise(nt, P, 9, 5, 0.6), 0.6))
    bump(nt, b, h, 0.6, 0.006)
    return m


def insole_print_material():
    m, nt, b = new_mat("insole_white")
    G = coords(nt, "Generated")
    s = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, G, s.inputs[0])
    x, y, z = s.outputs["X"], s.outputs["Y"], s.outputs["Z"]
    box = mth(nt, "MULTIPLY", mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", x, 0.58), mth(nt, "LESS_THAN", x, 0.80)),
              mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", y, 0.32), mth(nt, "LESS_THAN", y, 0.68)))
    box = mth(nt, "MULTIPLY", box, mth(nt, "GREATER_THAN", z, 0.9))
    txt = ramp(nt, tnoise(nt, coords(nt, "Generated", scale=(30, 9, 1)), 1.0, 2, 0.5), [(0.48, 0.0), (0.52, 1.0)])
    col = mix(nt, mth(nt, "MULTIPLY", box, txt), (0.84, 0.84, 0.82), (0.07, 0.07, 0.08))
    dn = ramp(nt, tnoise(nt, coords(nt, "Object"), 30, 4), [(0.55, 0.0), (0.8, 1.0)])
    lk(nt, mix(nt, mth(nt, "MULTIPLY", dn, 0.25), col, (0.55, 0.53, 0.5)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.75
    b.inputs["Sheen"].default_value = 0.3
    return m


def bottle_liquid_material():
    m, nt, b = new_mat("bottle_milky")
    s = nd(nt, "ShaderNodeSeparateXYZ")
    lk(nt, coords(nt, "Generated"), s.inputs[0])
    col = ramp(nt, s.outputs["Z"], [(0.0, (0.55, 0.68, 0.38)), (0.24, (0.62, 0.72, 0.45)), (0.27, (0.86, 0.86, 0.82)), (1.0, (0.9, 0.9, 0.88))])
    spk = ramp(nt, tnoise(nt, coords(nt, "Object"), 90, 2), [(0.66, 0.0), (0.68, 1.0)])
    lk(nt, mix(nt, spk, col, (0.05, 0.05, 0.05)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.5
    return m


def gauge_face_material():
    m, nt, b = new_mat("gauge_face")
    G = coords(nt, "Generated", offset=(-0.5, -0.5, 0))
    g = nd(nt, "ShaderNodeTexGradient", gradient_type="RADIAL")
    lk(nt, G, g.inputs[0])
    ticks = ramp(nt, mth(nt, "FRACT", mth(nt, "MULTIPLY", g.outputs["Fac"], 40)), [(0.0, 1.0), (0.12, 1.0), (0.15, 0.0)])
    s = nd(nt, "ShaderNodeVectorMath", operation="LENGTH")
    lk(nt, G, s.inputs[0])
    ring = mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", s.outputs["Value"], 0.38), mth(nt, "LESS_THAN", s.outputs["Value"], 0.46))
    lk(nt, mix(nt, mth(nt, "MULTIPLY", ring, ticks), (0.9, 0.9, 0.86), (0.02, 0.02, 0.02)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.5
    return m


# ====================================================================== objects
def link(ob, sim="static", parent=None, **props):
    COLL.objects.link(ob)
    ob["sim"] = sim
    for k, v in props.items():
        ob[k] = v
    if parent:
        ob.parent = parent
    return ob


class MB:
    """accumulates primitives into one mesh with material slots"""

    def __init__(self, name, mats):
        self.bm = bmesh.new()
        self.name = name
        self.mats = list(mats)

    def _fin(self, verts, mi, smooth):
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = mi
            f.smooth = smooth

    def box(self, c, size, mi=0, rot=(0, 0, 0)):
        Mx = Matrix.Translation(c) @ Euler(rot).to_matrix().to_4x4() @ Matrix.Diagonal((*size, 1))
        r = bmesh.ops.create_cube(self.bm, size=1.0, matrix=Mx)
        self._fin(r["verts"], mi, False)

    def bx(self, p0, p1, mi=0):
        self.box([(a + b) / 2 for a, b in zip(p0, p1)], [abs(b - a) for a, b in zip(p0, p1)], mi)

    def cyl(self, c, r, depth, mi=0, rot=(0, 0, 0), seg=20, r2=None, caps=True, smooth=True):
        Mx = Matrix.Translation(c) @ Euler(rot).to_matrix().to_4x4()
        res = bmesh.ops.create_cone(self.bm, cap_ends=caps, cap_tris=False, segments=seg, radius1=r,
                                    radius2=r if r2 is None else r2, depth=depth, matrix=Mx)
        self._fin(res["verts"], mi, smooth)

    def sphere(self, c, r, mi=0, scale=(1, 1, 1), u=20, v=12):
        Mx = Matrix.Translation(c) @ Matrix.Diagonal((*scale, 1))
        res = bmesh.ops.create_uvsphere(self.bm, u_segments=u, v_segments=v, radius=r, matrix=Mx)
        self._fin(res["verts"], mi, True)

    def prism(self, pts2d, y0, y1, mi=0, plane="XZ"):
        """extrude a 2D outline (u,v) through the third axis from y0 to y1"""
        def P(u, v, w):
            return (u, w, v) if plane == "XZ" else (w, u, v) if plane == "YZ" else (u, v, w)
        a = [self.bm.verts.new(P(u, v, y0)) for u, v in pts2d]
        b = [self.bm.verts.new(P(u, v, y1)) for u, v in pts2d]
        n = len(pts2d)
        fs = [self.bm.faces.new(a[::-1]), self.bm.faces.new(b)]
        for i in range(n):
            fs.append(self.bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i])))
        for f in fs:
            f.material_index = mi
            f.smooth = False

    def done(self, loc=(0, 0, 0), rot=(0, 0, 0), sim="static", bevel=0.0, parent=None, **props):
        me = bpy.data.meshes.new(self.name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-6)
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(m)
        me.use_auto_smooth = True
        me.auto_smooth_angle = radians(40)
        ob = bpy.data.objects.new(self.name, me)
        ob.location, ob.rotation_euler = loc, rot
        if bevel:
            bv = ob.modifiers.new("bevel", "BEVEL")
            bv.width, bv.segments, bv.limit_method, bv.angle_limit = bevel, 2, "ANGLE", radians(35)
            bv.harden_normals = True
        return link(ob, sim, parent, **props)


def tube(name, pts, radius, mat, cyclic=False, bezier=True, res=3, sim="visual"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = res
    cu.resolution_u = 8
    cu.use_fill_caps = True
    if bezier:
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(len(pts) - 1)
        for bp, p in zip(sp.bezier_points, pts):
            bp.co = p
            bp.handle_left_type = bp.handle_right_type = "AUTO"
    else:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for q, p in zip(sp.points, pts):
            q.co = (*p, 1)
    sp.use_cyclic_u = cyclic
    cu.materials.append(mat)
    return link(bpy.data.objects.new(name, cu), sim)


def inst(name, mesh, loc, rot=(0, 0, 0), scale=(1, 1, 1), sim="dynamic", **props):
    ob = bpy.data.objects.new(name, mesh)
    ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
    return link(ob, sim, **props)


# ---------------------------------------------------------------- imported CC0 models
_MODEL_CACHE = {}


def model_mesh(aid, decimate=None):
    """import a Poly Haven glTF once, join its parts, base at z=0 centred in XY; return a mesh datablock"""
    if aid in _MODEL_CACHE:
        return _MODEL_CACHE[aid]
    path = os.path.join(ASSETS, aid, "%s_1k.gltf" % aid)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    bm = bmesh.new()
    mats = []
    for o in meshes:
        me = o.data
        tmp = bmesh.new()
        tmp.from_mesh(me)
        bmesh.ops.transform(tmp, matrix=o.matrix_world, verts=tmp.verts)
        remap = []
        for m in me.materials:
            if m not in mats:
                mats.append(m)
            remap.append(mats.index(m))
        for f in tmp.faces:
            f.material_index = remap[f.material_index] if remap else 0
        me2 = bpy.data.meshes.new("tmp")
        tmp.to_mesh(me2)
        tmp.free()
        bm.from_mesh(me2)
        bpy.data.meshes.remove(me2)
    mn = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    mx = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    bmesh.ops.translate(bm, vec=(-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z), verts=bm.verts)
    out = bpy.data.meshes.new(aid)
    bm.to_mesh(out)
    bm.free()
    for m in mats:
        out.materials.append(m)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    if decimate:
        tmp_ob = bpy.data.objects.new("tmp_dec", out)
        COLL.objects.link(tmp_ob)
        d = tmp_ob.modifiers.new("dec", "DECIMATE")
        d.ratio = decimate
        dg = bpy.context.evaluated_depsgraph_get()
        red = bpy.data.meshes.new_from_object(tmp_ob.evaluated_get(dg))
        red.name = aid
        bpy.data.objects.remove(tmp_ob, do_unlink=True)
        bpy.data.meshes.remove(out)
        out = red
    for p in out.polygons:
        p.use_smooth = True
    _MODEL_CACHE[aid] = out
    return out


def place(aid, name, loc, yaw=0.0, scale=1.0, sim="dynamic", decimate=None, rot=None):
    me = model_mesh(aid, decimate)
    return inst(name, me, loc, rot if rot else (0, 0, yaw), (scale, scale, scale), sim, source="polyhaven:" + aid)


# ---------------------------------------------------------------- insoles, shoes, sheets
def insole_outline(L=0.27, n=36):
    ctrl = [(0, 0.030), (0.12, 0.034), (0.38, 0.029), (0.68, 0.046), (0.85, 0.043), (1.0, 0.034)]

    def w(u):
        for (u0, w0), (u1, w1) in zip(ctrl, ctrl[1:]):
            if u <= u1:
                t = (u - u0) / (u1 - u0)
                t = t * t * (3 - 2 * t)
                return w0 + (w1 - w0) * t
        return ctrl[-1][1]

    top, bot = [], []
    cap = 0.13
    for i in range(n + 1):
        u = i / n
        ww = w(u)
        if u < cap:
            ww *= sqrt(max(0, 1 - ((cap - u) / cap) ** 2))
        if u > 1 - cap:
            ww *= sqrt(max(0, 1 - ((u - (1 - cap)) / cap) ** 2))
        cx = 0.010 * sin(pi * u)
        x = (u - 0.5) * L
        top.append((x, cx + ww))
        bot.append((x, cx - ww * 0.9))
    return top + bot[::-1][1:-1]


def outline_solid(name, outline, thick, mat, spring=None, chamfer=0.0):
    """extrude a closed 2D outline into a slab; optional toe-spring z(x) bend and top chamfer"""
    bm = bmesh.new()
    lo = [bm.verts.new((x, y, 0)) for x, y in outline]
    if chamfer:
        cx = sum(p[0] for p in outline) / len(outline)
        cy = sum(p[1] for p in outline) / len(outline)
        mid = [bm.verts.new((x, y, thick - chamfer)) for x, y in outline]
        hi = [bm.verts.new((x + (cx - x) * 0.0 - math.copysign(chamfer, x - cx) * 0.0 + (cx - x) * chamfer / max(1e-6, math.hypot(cx - x, cy - y)),
                            y + (cy - y) * chamfer / max(1e-6, math.hypot(cx - x, cy - y)), thick)) for x, y in outline]
        rings = [lo, mid, hi]
    else:
        rings = [lo, [bm.verts.new((x, y, thick)) for x, y in outline]]
    n = len(outline)
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    if spring:
        for v in bm.verts:
            v.co.z += spring(v.co.x)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    me.use_auto_smooth = True
    me.auto_smooth_angle = radians(50)
    for p in me.polygons:
        p.use_smooth = True
    return me


def insole_mesh(name, thick, mat, L=0.27, spring=0.004):
    sp = (lambda x: spring * max(0.0, (x / L + 0.5 - 0.78) / 0.22) ** 2) if spring else None
    return outline_solid(name, insole_outline(L), thick, mat, sp, chamfer=min(0.0015, thick * 0.3))


def rounded_rect(w, h, r, n=5):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(n + 1):
            a = radians(a0 + 90 * i / n)
            pts.append((cx + r * cos(a), cy + r * sin(a)))
    return pts


def upper_outline(w=0.36, h=0.30):
    """shoe-upper cut blank: rounded rect with a curved scallop on one long side"""
    pts = []
    for x, y in rounded_rect(w, h, 0.03, 4):
        if y > 0 and abs(x) < w / 2 - 0.03:
            y -= 0.035 * cos(pi * x / (w - 0.06)) ** 2
        pts.append((x, y))
    return pts


def shoe_mesh(name, mat, L=0.26, slipper=False, sole_mat=None):
    out = insole_outline(L, 24)
    n = len(out)
    bm = bmesh.new()
    levels = [(0.0, 1.0), (0.012, 1.03), (0.03, 1.02), (0.055, 0.96), (0.075, 0.82)] if not slipper else [(0.0, 1.0), (0.012, 1.02), (0.02, 1.0)]
    rings = []
    for li, (z, s) in enumerate(levels):
        ring = []
        for x, y in out:
            u = x / L + 0.5
            zz = z * (1.0 - 0.45 * max(0, (u - 0.45) / 0.55)) if li >= 3 else z
            zz += 0.012 * max(0.0, (u - 0.85) / 0.15) ** 2
            ring.append(bm.verts.new((x * s, (y - 0.005) * s + 0.005, zz)))
        rings.append(ring)
    faces = []
    for li, (a, b) in enumerate(zip(rings, rings[1:])):
        for i in range(n):
            f = bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
            f.material_index = 1 if (li == 0 and sole_mat) else 0
    f0 = bm.faces.new(rings[0][::-1])
    f0.material_index = 1 if sole_mat else 0
    bm.faces.new(rings[-1])
    if slipper:
        for k in range(8):
            a0, a1 = pi * k / 8, pi * (k + 1) / 8
            p = lambda a, x: (x, 0.008 - 0.047 * cos(a), 0.02 + 0.042 * sin(a))
            bm.faces.new([bm.verts.new(p(a0, 0.02)), bm.verts.new(p(a1, 0.02)), bm.verts.new(p(a1, 0.085)), bm.verts.new(p(a0, 0.085))])
    for f in bm.faces:
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    if sole_mat:
        me.materials.append(sole_mat)
    me.use_auto_smooth = True
    me.auto_smooth_angle = radians(50)
    return me


def die_mesh(name, mat, L=0.27, wall=0.0015, h=0.022):
    """steel-rule cutting die in the shape of an insole"""
    out = insole_outline(L, 30)
    cx = sum(p[0] for p in out) / len(out)
    cy = sum(p[1] for p in out) / len(out)
    inner = [(cx + (x - cx) * 0.985, cy + (y - cy) * 0.97) for x, y in out]
    bm = bmesh.new()
    n = len(out)
    oa = [bm.verts.new((x, y, 0)) for x, y in out]
    ob_ = [bm.verts.new((x, y, h)) for x, y in out]
    ia = [bm.verts.new((x, y, 0)) for x, y in inner]
    ib = [bm.verts.new((x, y, h)) for x, y in inner]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((oa[i], oa[j], ob_[j], ob_[i]))
        bm.faces.new((ia[j], ia[i], ib[i], ib[j]))
        bm.faces.new((ob_[i], ob_[j], ib[j], ib[i]))
        bm.faces.new((oa[j], oa[i], ia[i], ia[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def crumple_mesh(name, mat, w=0.3, d=0.25, res=14, amp=0.03, seed=0):
    """crumpled cloth / rag"""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=res, y_segments=res, size=0.5)
    for v in bm.verts:
        x, y = v.co.x * w * 2, v.co.y * d * 2
        r = math.hypot(v.co.x, v.co.y) * 2
        z = amp * (0.5 + noise.noise(Vector((x * 9, y * 9, seed)))) * (1.2 - r) + 0.012 * noise.noise(Vector((x * 30, y * 30, seed + 3)))
        v.co = Vector((x * (1 - 0.15 * r), y * (1 - 0.15 * r), max(0.0, z)))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.002)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


# ---------------------------------------------------------------- sacks
def sack_mesh(name, w, d, h, seed, mat, neck=True, open_top=False):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=26, radius=1.0)

    def ss(a, b, t):
        t = max(0.0, min(1.0, (t - a) / (b - a)))
        return t * t * (3 - 2 * t)

    def prof(t):
        if t < 0.08:
            return 0.70 + 0.30 * (t / 0.08) ** 0.5
        if not neck:
            return 1.0 - 0.25 * ss(0.75, 1.0, t)
        if open_top:
            return 1.0 - 0.15 * ss(0.8, 1.0, t)
        return 1.0 - 0.80 * ss(0.58, 0.88, t) + 0.30 * ss(0.92, 1.0, t)

    ph = [R(0, 6.28) for _ in range(3)]
    for v in bm.verts:
        p = v.co.copy()
        t = math.asin(max(-1, min(1, p.z))) / pi + 0.5
        rxy = math.hypot(p.x, p.y)
        if rxy < 1e-5:
            v.co = Vector((0, 0, 0 if p.z < 0 else h * (0.96 if neck and not open_top else 1.0)))
            continue
        a = math.atan2(p.y, p.x)
        dx, dy = cos(a), sin(a)
        sx = math.copysign(abs(dx) ** 0.55, dx)
        sy = math.copysign(abs(dy) ** 0.55, dy)
        pr = prof(t)
        env = min(1.0, pr * 1.4)
        lump = 1 + 0.20 * noise.noise(Vector((dx * 1.5 + seed * 7.3, dy * 1.5, t * 3.5))) * env
        lump += 0.07 * noise.noise(Vector((dx * 4.5 + seed, dy * 4.5, t * 10.0))) * env
        if neck and not open_top:   # gathered folds converging on the tie
            fa = 0.30 * ss(0.5, 0.86, t) * (1 - ss(0.9, 1.0, t))
            fold = 0.5 + 0.5 * sin(7 * a + ph[0] + 2.5 * noise.noise(Vector((dx, dy, t * 3 + seed))))
            lump *= 1 - fa * fold ** 2
        # vertical fabric creases on the body
        cr = 0.035 * ss(0.15, 0.5, t) * (1 - ss(0.75, 0.9, t)) * abs(noise.noise(Vector((a * 2.2 + seed, t * 1.5, 0.3))))
        lump -= cr
        sag = 1 + 0.12 * (1 - t) if t > 0.08 else 1.0
        z = t * h
        if t > 0.9 and neck and not open_top:
            z += 0.03 * noise.noise(Vector((dx * 3, dy * 3, seed)))
        v.co = Vector((sx * w / 2 * pr * lump * sag, sy * d / 2 * pr * lump * sag, z))
    if open_top:   # remove the top cap so the bag is open
        top = [f for f in bm.faces if all(v.co.z > h * 0.985 for v in f.verts)]
        bmesh.ops.delete(bm, geom=top, context="FACES")
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.003)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def sack(name, loc, w=0.5, d=0.42, h=0.8, yaw=0.0, lean=(0.0, 0.0), seed=0, neck=True, mat=None, open_top=False, sim="static"):
    me = sack_mesh(name, w, d, h, seed, mat, neck, open_top)
    ob = bpy.data.objects.new(name, me)
    rot = Euler((lean[0], lean[1], yaw))
    rm = rot.to_matrix()
    zmin = min((rm @ v.co).z for v in me.vertices)
    ob.location = (loc[0], loc[1], loc[2] - zmin)       # rest on the support after leaning
    ob.rotation_euler = rot
    return link(ob, sim)
