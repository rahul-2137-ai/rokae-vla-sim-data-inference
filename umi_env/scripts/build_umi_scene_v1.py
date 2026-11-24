"""UMI data-collection table scene (real2sim of the UMI clips). Frame: table centre at the origin, top at z = TZ,
operator / robot on the -Y side, window wall on +Y.
blender -b --python build_umi_scene.py -- <out.blend> [start|end|empty]"""
import bpy, bmesh, sys, os, json, math, random
from math import pi, radians
from mathutils import Vector, Matrix, Euler
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..")
sys.path.insert(0, os.path.join(ROOT, "..", "test", "scripts"))
import scene_lib as L, packing_v2 as P2
from scene_lib import new_mat, nd, lk, mth, mix, ramp, tnoise, coords, bump, simple, noisy
argv = sys.argv[sys.argv.index("--") + 1:]
OUT, STAGE = argv[0], (argv[1] if len(argv) > 1 else "start")
TEX = os.path.join(ROOT, "tex")
L.init()
rng = random.Random(11)
TZ, TW, TD = 0.745, 0.663, 0.621            # table top height, width (x), depth (y)
WY = 0.60                                  # wall plane (front face) y
SILL, WTOP, WX0, WX1 = 0.78, 2.10, -1.70, 0.215   # window opening

def obj(name, me, loc=(0, 0, 0), rot=(0, 0, 0), sim="static", **props):
    ob = bpy.data.objects.new(name, me); ob.location = loc; ob.rotation_euler = rot
    return L.link(ob, sim=sim, **props)

def box_me(name, size, mat, bevel=0.0):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1)))
    if bevel: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.materials.append(mat); return me

def cube(name, size, loc, mat, rot=(0, 0, 0), sim="static", bevel=0.0):
    return obj(name, box_me(name + "_mesh", size, mat, bevel), loc, rot, sim)

def img_mat(name, path, emit=0.0, rough=0.6):
    m, nt, b = new_mat(name)
    uv = nd(nt, "ShaderNodeUVMap"); uv.uv_map = "UVMap"
    t = nd(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(path, check_existing=True); t.extension = "EXTEND"
    lk(nt, uv.outputs["UV"], t.inputs["Vector"]); lk(nt, t.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if emit:
        lk(nt, t.outputs["Color"], b.inputs["Emission"]); b.inputs["Emission Strength"].default_value = emit
        b.inputs["Base Color"].default_value = (0, 0, 0, 1)
        for l in list(b.inputs["Base Color"].links): nt.links.remove(l)
    return m

def quad(name, p0, p1, p2, p3, mat, sim="static"):
    """UV-mapped quad; p0..p3 = bottom-left, bottom-right, top-right, top-left"""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    f = bm.faces.new([bm.verts.new(p) for p in (p0, p1, p2, p3)])
    for lp, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))): lp[uvl].uv = uv
    me = bpy.data.meshes.new(name + "_mesh"); bm.to_mesh(me); bm.free(); me.materials.append(mat)
    return obj(name, me, sim=sim)

# ------------------------------------------------------------------ materials
M = {}
P2.make_materials(M)
M["newspaper"] = simple("unused_paper", (0.5, 0.5, 0.5))
M["floor"] = noisy("umi_floor_grey", (0.36, 0.38, 0.40), (0.27, 0.29, 0.31), 3.0, (0.7, 0.9), bump_s=0.05, grime=0.3)
M["wall"] = L.wood_material("umi_wall_dark_laminate", (0.62, 0.36, 0.25))
M["wall2"] = L.wood_material("umi_cabinet_dark_laminate", (0.50, 0.30, 0.21), rot90=True)
M["trim"] = L.wood_material("umi_window_trim", (0.62, 0.36, 0.22))
M["groove"] = simple("umi_groove_dark", (0.02, 0.012, 0.01), 0.8)
M["white_lam"] = noisy("umi_table_white_laminate", (0.74, 0.76, 0.78), (0.68, 0.70, 0.72), 6.0, (0.42, 0.55), bump_s=0.01)
M["steel"] = simple("umi_table_steel", (0.03, 0.03, 0.035), 0.5, metal=0.6)
M["kraft"] = P2.kraft("umi_kraft_box", (0.58, 0.40, 0.23))
M["carton"] = P2.kraft("umi_carton", (0.55, 0.42, 0.28))
M["carton_l"] = P2.kraft("umi_carton_light", (0.68, 0.58, 0.44))
M["red"] = noisy("umi_box_red", (0.75, 0.07, 0.04), (0.62, 0.05, 0.03), 20, (0.5, 0.6), bump_s=0.02)
M["blue"] = noisy("umi_box_blue", (0.04, 0.22, 0.62), (0.03, 0.17, 0.5), 20, (0.5, 0.6), bump_s=0.02)
M["whitecard"] = simple("umi_box_white", (0.85, 0.85, 0.85), 0.6)
M["orange"] = simple("umi_bowl_orange", (0.95, 0.25, 0.03), 0.45)
M["black_plastic"] = noisy("umi_black_plastic", (0.02, 0.02, 0.022), (0.05, 0.05, 0.055), 40, (0.45, 0.6), bump_s=0.1)
M["window"] = img_mat("umi_window_view", os.path.join(TEX, "window_view.png"), emit=float(os.environ.get("WIN_EMIT", "2.2")))
M["lid_top"] = img_mat("umi_lid_top_print", os.path.join(TEX, "lid_top.png"), rough=0.5)
M["lid_side"] = img_mat("umi_lid_side_print", os.path.join(TEX, "lid_side.png"), rough=0.5)
M["tag"] = simple("umi_insole_tag_orange", (0.95, 0.22, 0.08), 0.6)

def sneaker_white():
    """white synthetic-leather upper with three black side stripes (object space: x = heel->toe, z up)"""
    m, nt, b = new_mat("umi_sneaker_white_striped")
    P = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    s = nd(nt, "ShaderNodeSeparateXYZ"); lk(nt, P, s.inputs[0])
    x, y, z = s.outputs["X"], s.outputs["Y"], s.outputs["Z"]
    slant = mth(nt, "ADD", x, mth(nt, "MULTIPLY", z, 0.9))                # stripes lean forward going up
    per = mth(nt, "FRACT", mth(nt, "DIVIDE", mth(nt, "ADD", slant, 0.5), 0.030))
    stripe = mth(nt, "LESS_THAN", per, 0.48)
    inx = mth(nt, "MULTIPLY", mth(nt, "GREATER_THAN", slant, -0.02), mth(nt, "LESS_THAN", slant, 0.068))
    side = mth(nt, "GREATER_THAN", mth(nt, "ABSOLUTE", y), 0.030)
    low = mth(nt, "LESS_THAN", z, 0.085)
    mask = mth(nt, "MULTIPLY", mth(nt, "MULTIPLY", stripe, inx), mth(nt, "MULTIPLY", side, low))
    lk(nt, mix(nt, mask, (0.90, 0.90, 0.89), (0.02, 0.02, 0.03)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.45
    return m
M["v2_knit"]["white"] = sneaker_white()
M["v2_accent"]["white"] = simple("umi_sneaker_accent_white", (0.90, 0.90, 0.89), 0.5)
M["v2_collar"]["white"] = simple("umi_sneaker_collar_white", (0.88, 0.88, 0.87), 0.6)
M["v2_sole_white"] = simple("umi_sneaker_sole_white", (0.90, 0.90, 0.88), 0.5)
M["v2_insole_dark"] = simple("umi_sneaker_insole_black", (0.03, 0.03, 0.035), 0.7)

# ------------------------------------------------------------------ room shell
cube("umi_floor", (7, 7, 0.1), (0, 0, -0.05), M["floor"])
T = 0.10                                   # wall thickness
def wall_piece(n, x0, x1, z0, z1, mat=None):
    cube("umi_wall_" + n, (x1 - x0, T, z1 - z0), ((x0 + x1) / 2, WY + T / 2, (z0 + z1) / 2), mat or M["wall"])
wall_piece("below", -3.5, WX1, 0, SILL)
wall_piece("above", -3.5, WX1, WTOP, 2.9)
wall_piece("left", -3.5, WX0, SILL, WTOP)
wall_piece("right", WX1, 3.5, 0, 2.9, M["wall2"])
cube("umi_ceiling", (7, 7, 0.1), (0, 0, 2.95), simple("umi_ceiling_white", (0.7, 0.7, 0.7), 0.8))
cube("umi_wall_back", (7, 0.1, 2.9), (0, -3.3, 1.45), M["wall"])
cube("umi_wall_side_l", (0.1, 7, 2.9), (-3.4, 0, 1.45), M["wall"])
cube("umi_wall_side_r", (0.1, 7, 2.9), (2.0, 0, 1.45), M["wall2"])
# panel seams: horizontal grooves under the window, vertical grooves on the cabinet wall
for z in (0.45,):
    cube("umi_groove_h_%d" % int(z * 100), (WX1 + 3.5, 0.004, 0.006), ((WX1 - 3.5) / 2, WY - 0.001, z), M["groove"])
for i, x in enumerate((-2.2, -1.2, -0.2)):
    cube("umi_groove_v_%d" % i, (0.006, 0.004, SILL), (x, WY - 0.001, SILL / 2), M["groove"])
for i, x in enumerate((WX1 + 0.50, WX1 + 1.0, WX1 + 1.5)):
    cube("umi_groove_c_%d" % i, (0.006, 0.004, 2.9), (x, WY - 0.001, 1.45), M["groove"])
# window trim (frame) + photo of the office behind the glass
tw, td = 0.06, 0.03
cube("umi_trim_sill", (WX1 - WX0 + 2 * tw, td + 0.04, tw), ((WX0 + WX1) / 2, WY - td / 2 - 0.01, SILL - tw / 2), M["trim"])
cube("umi_trim_top", (WX1 - WX0 + 2 * tw, td, tw), ((WX0 + WX1) / 2, WY - td / 2, WTOP + tw / 2), M["trim"])
cube("umi_trim_l", (tw, td, WTOP - SILL), (WX0 - tw / 2, WY - td / 2, (SILL + WTOP) / 2), M["trim"])
cube("umi_trim_r", (tw, td, WTOP - SILL), (WX1 + tw / 2, WY - td / 2, (SILL + WTOP) / 2), M["trim"])
# the photo covers the part of the window seen in the reference frame; the rest of the opening repeats its edge (EXTEND)
PX0, PZ1 = WX0, 1.27
quad("umi_window_photo", (PX0, WY + 0.05, SILL), (WX1, WY + 0.05, SILL), (WX1, WY + 0.05, PZ1), (PX0, WY + 0.05, PZ1), M["window"], sim="visual")
cube("umi_window_upper", (WX1 - WX0, 0.01, WTOP - PZ1), ((WX0 + WX1) / 2, WY + 0.055, (PZ1 + WTOP) / 2),
     simple("umi_window_upper_glow", (0, 0, 0), 0.5, emit=(0.75, 0.95, 1.0), estr=float(os.environ.get("WIN_EMIT", "2.2"))), sim="visual")

# ------------------------------------------------------------------ table (white laminate top with rounded corners, black steel frame)
def table():
    bm = bmesh.new(); r, n = 0.045, 8; pts = []
    for cx, cy, a0 in ((TW / 2 - r, TD / 2 - r, 0), (-TW / 2 + r, TD / 2 - r, 90), (-TW / 2 + r, -TD / 2 + r, 180), (TW / 2 - r, -TD / 2 + r, 270)):
        for i in range(n + 1):
            a = radians(a0 + 90 * i / n); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    top = bm.faces.new([bm.verts.new((x, y, 0)) for x, y in pts])
    ex = bmesh.ops.extrude_face_region(bm, geom=[top]); bmesh.ops.translate(bm, vec=(0, 0, -0.025), verts=[v for v in ex["geom"] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("umi_table_top_mesh"); bm.to_mesh(me); bm.free(); me.materials.append(M["white_lam"])
    obj("umi_table_top", me, (0, 0, TZ))
    lx, ly = TW / 2 - 0.05, TD / 2 - 0.05
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        cube("umi_table_leg_%d" % i, (0.025, 0.025, TZ - 0.025), (sx * lx, sy * ly, (TZ - 0.025) / 2), M["steel"])
    for i, sy in enumerate((1, -1)):
        cube("umi_table_rail_x_%d" % i, (2 * lx, 0.025, 0.025), (0, sy * ly, TZ - 0.04), M["steel"])
    for i, sx in enumerate((1, -1)):
        cube("umi_table_rail_y_%d" % i, (0.025, 2 * ly, 0.025), (sx * lx, 0, TZ - 0.04), M["steel"])
table()

# ------------------------------------------------------------------ clutter around the table (static)
def shoebox_static(name, loc, yaw, mat, size=(0.31, 0.19, 0.11), label=True, tilt=(0, 0)):
    o = cube(name, size, (loc[0], loc[1], loc[2] + size[2] / 2), mat, (tilt[0], tilt[1], yaw), bevel=0.002)
    if label:
        lab = cube(name + "_label", (size[0] * 0.5, size[1] * 0.45, 0.001), (0, 0, size[2] / 2 + 0.0006), M["whitecard"]); lab.parent = o
    return o
def carton(name, size, loc, yaw=0.0, mat=None):
    return cube(name, size, (loc[0], loc[1], loc[2] + size[2] / 2), mat or M["carton"], (0, 0, yaw), bevel=0.004)
# left: low stack of cartons with red boxes and an orange bowl
carton("umi_carton_l1", (0.55, 0.36, 0.55), (-1.08, 0.40, 0), 0.05)
carton("umi_carton_l2", (0.40, 0.34, 0.33), (-0.80, 0.16, 0), -0.25, M["carton_l"])
shoebox_static("umi_redbox_1", (-0.93, 0.40, 0.55), 0.20, M["red"])
shoebox_static("umi_redbox_2", (-0.80, 0.18, 0.33), -0.45, M["red"])
shoebox_static("umi_redbox_3", (-0.76, 0.02, 0.33), 0.9, M["blue"], size=(0.24, 0.15, 0.09))
def bowl(loc):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=10, radius=0.15)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > -0.02], context="VERTS")
    for v in bm.verts: v.co.z = v.co.z * 0.55
    me = bpy.data.meshes.new("umi_bowl_mesh"); bm.to_mesh(me); bm.free(); me.materials.append(M["orange"])
    o = obj("umi_orange_bowl", me, (loc[0], loc[1], loc[2] + 0.085)); md = o.modifiers.new("s", "SOLIDIFY"); md.thickness = 0.006
    cube("umi_bowl_item", (0.09, 0.07, 0.03), (loc[0] + 0.02, loc[1], loc[2] + 0.045), M["black_plastic"], (0, 0, 0.4))
bowl((-1.22, 0.42, 0.55))
# left floor: open cartons and scattered boxes
carton("umi_carton_l3", (0.40, 0.32, 0.22), (-0.95, -0.38, 0), 0.5)
carton("umi_carton_l4", (0.36, 0.30, 0.20), (-0.62, -0.62, 0), -0.3, M["carton_l"])
shoebox_static("umi_redbox_4", (-0.62, -0.32, 0), 0.6, M["red"])
shoebox_static("umi_redbox_5", (-0.55, -0.80, 0.20), -0.2, M["red"])
shoebox_static("umi_bluebox_1", (-0.80, -0.12, 0), 1.0, M["blue"], size=(0.24, 0.15, 0.09))
shoebox_static("umi_bluebox_2", (-0.75, -0.95, 0), 0.3, M["blue"], size=(0.24, 0.15, 0.09))
shoebox_static("umi_whitebox_1", (-1.15, -0.75, 0), 0.9, M["whitecard"], label=False)
# right: black crate / low table with tools, blue kids' box, cartons
cube("umi_black_table", (0.60, 0.80, 0.03), (0.80, -0.02, 0.60), M["black_plastic"])
cube("umi_black_table_body", (0.56, 0.76, 0.58), (0.80, -0.02, 0.29), M["black_plastic"])
for i in range(5):
    cube("umi_black_item_%d" % i, (rng.uniform(0.08, 0.2), rng.uniform(0.04, 0.12), rng.uniform(0.02, 0.05)),
         (rng.uniform(0.62, 1.0), rng.uniform(-0.2, 0.3), 0.63), M["black_plastic"], (0, 0, rng.uniform(0, 3)))
carton("umi_carton_r1", (0.40, 0.26, 0.66), (0.74, 0.44, 0), 0.1, M["black_plastic"])
shoebox_static("umi_bluebox_open", (0.68, 0.42, 0.66), 0.5, M["blue"], size=(0.25, 0.16, 0.10), tilt=(0.2, -0.25))
cube("umi_bluebox_open_card", (0.10, 0.07, 0.11), (0.74, 0.45, 0.77), M["whitecard"], (0.2, 0.1, 0.4))
carton("umi_carton_r2", (0.32, 0.22, 0.16), (1.12, 0.46, 0.62), -0.1, M["carton_l"])
cube("umi_carton_r2_base", (0.45, 0.30, 0.62), (1.10, 0.44, 0.31), M["black_plastic"])
carton("umi_carton_r3", (0.5, 0.4, 0.45), (1.05, -0.72, 0), 0.6, M["carton_l"])

# ------------------------------------------------------------------ task objects (dynamic)
BOX = (0.240, 0.170, 0.090, 0.003)         # brown carton: L, W, H, board
LID = (0.250, 0.180, 0.095, 0.003)        # printed outer box that goes over it (open at the bottom)
def brown_box():
    me = P2.hollow_box("umi_brown_box_mesh", BOX[0], BOX[1], BOX[2], BOX[3], "top", {k: 0 for k in ("-y", "+y", "+x", "-x", "bottom", "top")}, 0, 0)
    me.materials.append(M["kraft"])
    bm = bmesh.new(); bm.from_mesh(me)
    for f in bm.faces: f.material_index = 0
    Lx, Wy, Hh, t = BOX
    # back flap standing up, right-hand flap folded out flat, small front + left flaps folded down outside
    if STAGE == "end":
        bm.to_mesh(me); bm.free(); return me                           # flaps folded in under the printed outer box
    fl = Wy / 2                                                        # flap length = half the box width
    P2._cube(bm, (Lx / 2 + 0.010, 0, Hh + fl / 2 - 0.004), (t, Wy - 0.008, fl), 0, Euler((0, radians(10), 0)).to_matrix())      # end flap, standing
    for sgn in (-1, 1):                                                # long flaps folded out, drooping a little
        P2._cube(bm, (0, sgn * (Wy / 2 + fl / 2 - 0.003), Hh - 0.012), (Lx - 0.008, fl, t), 0, Euler((radians(-sgn * 10), 0, 0)).to_matrix())
    bm.to_mesh(me); bm.free()
    return me
def printed_lid():
    me = P2.hollow_box("umi_printed_lid_mesh", LID[0], LID[1], LID[2], LID[3], "bottom", {"top": 1, "-y": 2, "+y": 2, "+x": 2, "-x": 2}, 0, 0)
    for m in (M["kraft"], M["lid_top"], M["lid_side"]): me.materials.append(m)
    return me
def sneaker(side):
    me = P2.sneaker2("white", side, 0.275, M, "laces", "hi").copy()
    me.name = "umi_sneaker_%s_mesh" % ("R" if side > 0 else "L")
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index == 6], context="FACES")   # no paper stuffing
    bm.to_mesh(me); bm.free()
    me.materials[1] = M["v2_sole_white"]; me.materials[3] = M["v2_insole_dark"]; me.materials[7] = M["v2_insole_dark"]
    return me
if STAGE != "empty":
    bx, by = -0.19, -0.06
    obj("umi_brown_box", brown_box(), (bx, by, TZ), (0, 0, radians(93) if STAGE == "start" else radians(2)), sim="dynamic", asset="carton_box", size_m=list(BOX[:3]))
    if STAGE == "start":
        for side, x in ((-1, 0.045), (1, 0.160)):       # pair side by side, toes towards the window
            obj("umi_sneaker_%s" % ("R" if side > 0 else "L"), sneaker(side), (x, -0.125, TZ), (0, 0, radians(90 + 3 * side)), sim="dynamic", asset="sneaker")
        obj("umi_printed_lid", printed_lid(), (0.98, -0.30, 0.615), (0, 0, radians(80)), sim="dynamic", asset="printed_lid", size_m=list(LID[:3]))
    else:
        ex, ey = -0.017, -0.16
        bpy.data.objects["umi_brown_box"].location = (ex, ey, TZ)
        # shoes are not spawned in this still: at the measured sizes (shoe 0.275 m, box 0.24 m) they do not fit flat inside
        obj("umi_printed_lid", printed_lid(), (ex, ey, TZ + 0.002), (0, 0, radians(2)), sim="dynamic", asset="printed_lid", size_m=list(LID[:3]))

# ------------------------------------------------------------------ lights + camera + render settings
def area(name, loc, size, power, col=(1, 1, 1), rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.energy = power; ld.color = col
    o = bpy.data.objects.new(name, ld); o.location = loc; o.rotation_euler = rot; L.COLL.objects.link(o)
area("umi_light_ceiling", (0.1, -0.3, 2.85), 1.2, float(os.environ.get("CEIL_W", "26")), (0.92, 0.97, 1.0))
area("umi_light_room", (-1.5, -2.0, 2.85), 1.5, float(os.environ.get("ROOM_W", "110")), (0.95, 0.97, 1.0))
w = bpy.data.worlds.new("umi_world"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.02, 0.022, 1)
sc = bpy.context.scene; sc.world = w
C = json.load(open(os.path.join(ROOT, "cam.json")))
cd = bpy.data.cameras.new("umi_head_cam"); cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36; cd.lens = 18 / C["pin_tan_x"]; cd.clip_start = 0.02
co = bpy.data.objects.new("umi_head_cam", cd); L.COLL.objects.link(co)
p, yw = radians(C["pitch_deg"]), radians(C["yaw_deg"])
d = Vector((math.sin(yw) * math.cos(p), math.cos(yw) * math.cos(p), -math.sin(p)))
co.location = C["pos"]; co.rotation_euler = (d.to_track_quat("-Z", "Y") @ Euler((0, 0, radians(C["roll_deg"]))).to_quaternion()).to_euler()
sc.camera = co
sc.render.engine = "CYCLES"; sc.cycles.samples = 96; sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 3200, 1800
sc.view_settings.view_transform = "Standard"
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUT))
print("saved", OUT, "objects", len(bpy.data.objects))
