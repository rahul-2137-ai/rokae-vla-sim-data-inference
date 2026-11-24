"""UMI data-collection table scene (real2sim of the UMI clips). Frame: table centre at the origin, top at z = TZ,
operator / robot on the -Y side, window wall on +Y.
blender -b --python build_umi_scene.py -- <out.blend> [start|end|empty]"""
import bpy, bmesh, sys, os, json, math, random
from math import pi, radians
from mathutils import Vector, Matrix, Euler
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..")
sys.path.insert(0, os.path.join(ROOT, "..", "test", "scripts"))
sys.path.insert(0, H)
import scene_lib as L, packing_v2 as P2, assets_shoe as SH, assets_props as PR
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
M["floor"] = noisy("umi_floor_grey", (0.26, 0.31, 0.35), (0.20, 0.24, 0.27), 3.0, (0.7, 0.9), bump_s=0.05, grime=0.3)
def laminate(name, tint, rot90=False):
    """wood-grain laminate with the hue under our control: grain from the wood photo (greyscale), colour from tint"""
    m, nt, b = new_mat(name)
    Pt = coords(nt, "Object", scale=(1.0, 0.25, 1.0) if rot90 else (0.25, 1.0, 1.0))
    g = L.bw(nt, L.img(nt, "wood_table_worn", "Diffuse", Pt))
    lk(nt, mix(nt, L.maprange(nt, g, 0.02, 0.30, 0.0, 1.0), tuple(c * 0.42 for c in tint), tuple(c * 1.15 for c in tint)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.5
    return m
M["wall"] = laminate("umi_wall_dark_laminate", tuple(float(v) for v in os.environ.get("WALL_COL", "0.85,0.36,0.24").split(",")))
M["wall2"] = laminate("umi_cabinet_dark_laminate", tuple(float(v) for v in os.environ.get("CAB_COL", "0.36,0.135,0.075").split(",")), rot90=True)
M["trim"] = laminate("umi_window_trim", tuple(float(v) for v in os.environ.get("TRIM_COL", "0.11,0.045,0.035").split(",")))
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
M["black_plastic"] = noisy("umi_black_plastic", (0.045, 0.05, 0.058), (0.075, 0.082, 0.095), 40, (0.45, 0.6), bump_s=0.1)
M["window"] = img_mat("umi_window_view", os.path.join(TEX, "window_view.png"), emit=float(os.environ.get("WIN_EMIT", "1.5")))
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
cube("umi_wall_back", (7, 0.1, 2.9), (0, -3.45, 1.45), M["wall"])
cube("umi_wall_side_l", (0.1, 7, 2.9), (-2.65, 0, 1.45), M["wall"])
cube("umi_wall_side_r", (0.1, 7, 2.9), (2.25, 0, 1.45), M["wall2"])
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
     simple("umi_window_upper_glow", (0, 0, 0), 0.5, emit=(0.55, 0.80, 0.90), estr=float(os.environ.get("WIN_EMIT", "1.5")) * 0.7), sim="visual")

# ------------------------------------------------------------------ helpers for dressing the room
_n = {}
def uname(base):
    _n[base] = _n.get(base, 0) + 1; return "%s_%03d" % (base, _n[base])
def put(me, base, loc, yaw=0.0, sim="static", rot=None, **props):
    return obj(uname(base), me, loc, rot if rot else (0, 0, yaw), sim, **props)
COLS = ["red", "red", "blue", "white", "black", "red", "blue"]
RB = (0.31, 0.19, 0.11)                      # retail shoe box
def box_stack(x, y, z, n, yaw, jitter=0.02, col=None):
    for i in range(n):
        put(PR.retail_box(col or rng.choice(COLS)), "umi_rbox", (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), z + i * (RB[2] + 0.004)), yaw + rng.uniform(-0.06, 0.06))
def shoe_pair(x, y, z, yaw, gap=0.105, sim="static", Ls=0.265, messy=0.0):
    for side in (-1, 1):
        dx, dy = -math.sin(yaw) * side * gap / 2, math.cos(yaw) * side * gap / 2
        put(SH.court_sneaker(side, Ls, "lo" if sim == "static" else "hi"), "umi_shoe_%s" % ("R" if side > 0 else "L"), (x + dx + rng.uniform(-messy, messy), y + dy + rng.uniform(-messy, messy), z), yaw + rng.uniform(-messy, messy) * 8, sim)

# ------------------------------------------------------------------ main table (as in the UMI clips)
tt, tf = PR.folding_table(TW, TD, TZ)
obj("umi_table_top", tt); obj("umi_table_frame", tf)

# ------------------------------------------------------------------ what the UMI camera sees around the table
# left of the table: low carton stack with red boxes and the orange bowl
put(PR.carton((0.55, 0.36, 0.55), closed=True, printed=True), "umi_carton", (-1.08, 0.40, 0), 0.05)
put(PR.carton((0.40, 0.34, 0.33), (115, 200, 100, 230), light=True), "umi_carton", (-0.80, 0.14, 0), -0.25)
put(PR.retail_box("red"), "umi_rbox", (-0.93, 0.40, 0.557), 0.20)
put(PR.retail_box("red"), "umi_rbox", (-0.80, 0.16, 0.006), -0.25 + 1.57)
put(PR.retail_box("blue", (0.24, 0.15, 0.09)), "umi_rbox", (-0.74, -0.06, 0), 0.9)
put(PR.bowl(), "umi_orange_bowl", (-1.22, 0.42, 0.557))
cube("umi_bowl_item", (0.09, 0.07, 0.03), (-1.20, 0.42, 0.60), M["black_plastic"], (0, 0, 0.4))
# left floor: open cartons, loose boxes and lids
put(PR.carton((0.40, 0.32, 0.22), (130, 215, 160, 250)), "umi_carton", (-0.95, -0.40, 0), 0.5)
put(PR.carton((0.36, 0.30, 0.20), (100, 190, 120, 240), light=True), "umi_carton", (-0.66, -0.66, 0), -0.3)
put(PR.retail_box("red"), "umi_rbox", (-0.62, -0.32, 0), 0.6)
put(PR.retail_box("red"), "umi_rbox", (-0.92, -0.42, 0.006), 0.55)
put(PR.retail_box("blue", (0.24, 0.15, 0.09)), "umi_rbox", (-0.84, -0.10, 0), 1.0)
put(PR.retail_box("white"), "umi_rbox", (-1.25, -0.80, 0), 0.9)
rb_base, rb_lid, _ = PR.retail_parts("blue", (0.24, 0.15, 0.09))
put(rb_base, "umi_rbox_open", (-1.35, -0.25, 0), 0.3); put(rb_lid, "umi_rbox_lid", (-1.42, -0.02, 0.0), 1.2)
# right of the table: black work bench with tools, open blue box, cartons
cube("umi_bench_top", (0.60, 0.80, 0.03), (0.80, -0.02, 0.60), M["black_plastic"])
bt, bf = PR.folding_table(0.56, 0.76, 0.585); obj("umi_bench_frame", bf, (0.80, -0.02, 0))
for i in range(6):
    cube("umi_bench_item_%d" % i, (rng.uniform(0.08, 0.2), rng.uniform(0.03, 0.08), rng.uniform(0.015, 0.04)),
         (rng.uniform(0.62, 1.0), rng.uniform(-0.02, 0.3), 0.63), M["black_plastic"], (0, 0, rng.uniform(0, 3)), bevel=0.003)
put(PR.carton((0.40, 0.26, 0.66), closed=True), "umi_carton", (0.76, 0.44, 0), 0.1)
rb_base2, rb_lid2, _ = PR.retail_parts("blue", (0.25, 0.16, 0.10))
put(rb_base2, "umi_rbox_open", (0.70, 0.42, 0.67), 0.5, rot=(0.15, -0.2, 0.5)); put(rb_lid2, "umi_rbox_lid", (0.80, 0.50, 0.70), 0.4, rot=(1.1, 0.1, 0.6))
put(PR.carton((0.32, 0.22, 0.16), closed=True, light=True), "umi_carton", (1.12, 0.46, 0), -0.1)
put(PR.carton((0.50, 0.40, 0.45), (120, 220, 95, 260), light=True), "umi_carton", (1.10, -0.80, 0), 0.6)

# ------------------------------------------------------------------ the rest of the room: racks full of shoe boxes, carton stacks, sorting table
if os.environ.get("ROOM", "1") == "1":
    rack = L.model_mesh("worn_metal_rack")
    rd = [max(v.co[i] for v in rack.vertices) - min(v.co[i] for v in rack.vertices) for i in range(3)]
    print("rack dims", [round(x, 3) for x in rd])
    SHELVES = (0.02, 0.45, 0.94, 1.43)
    def rack_with_boxes(x, y, yaw, fill=0.9):
        put(rack, "umi_rack", (x, y, 0), yaw, source="polyhaven:worn_metal_rack")
        ax = Vector((math.cos(yaw), math.sin(yaw), 0))                   # rack long axis after yaw (model long axis = x)
        long_ = max(rd[0], rd[1]); ax = ax if rd[0] >= rd[1] else Vector((-math.sin(yaw), math.cos(yaw), 0))
        nslot = int((long_ - 0.08) // (RB[1] + 0.012))
        for z in SHELVES:
            for k in range(nslot):
                if rng.random() > fill: continue
                o = (k - (nslot - 1) / 2) * (RB[1] + 0.012); c = Vector((x, y, 0)) + ax * o
                box_stack(c.x, c.y, z, rng.choice([1, 2, 2, 3]) if z < 1.4 else rng.choice([1, 2]), math.atan2(ax.y, ax.x) + pi / 2, 0.006)
    for y in (-0.75, -1.80, -2.85):
        rack_with_boxes(-2.30, y, pi / 2)                                # along the left wall
    for x in (-1.25, -0.20, 0.85):
        rack_with_boxes(x, -3.12, 0.0)                                   # along the back wall
    # carton stacks by the right wall and in the corners
    for i, (x, y) in enumerate(((1.85, -1.55), (1.85, -2.10), (1.80, -2.68))):
        for lv in range(rng.choice([2, 3])):
            put(PR.carton((0.50, 0.36, 0.34), closed=True, printed=True), "umi_carton", (x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02), lv * 0.345), pi / 2 + rng.uniform(-0.05, 0.05))
    put(PR.carton((0.50, 0.36, 0.34), (110, 215, 100, 250), printed=True), "umi_carton", (1.45, -3.0, 0), 0.2)
    for i in range(3): box_stack(1.45 + (i - 1) * 0.0, -3.0 + (i - 1) * 0.11, 0.006 + 0.0, 1, 0.2 + pi / 2, 0.0) if i == 1 else None
    put(PR.carton((0.45, 0.32, 0.30), closed=True), "umi_carton", (1.90, -0.60, 0), 0.05); put(PR.carton((0.45, 0.32, 0.30), closed=True, light=True), "umi_carton", (1.88, -0.62, 0.305), -0.1)
    # sorting table with pairs waiting to be packed
    st, sf = PR.folding_table(1.10, 0.60, 0.745)
    SX, SY = 1.35, -1.25 - 1.0
    obj("umi_sort_table_top", st, (0.55, -2.35, 0)); obj("umi_sort_table_frame", sf, (0.55, -2.35, 0))
    for i in range(4):
        shoe_pair(0.15 + i * 0.25, -2.25 + rng.uniform(-0.03, 0.03), 0.745, pi / 2 + rng.uniform(-0.15, 0.15), messy=0.004)
    b3, l3, _ = PR.retail_parts("red"); put(b3, "umi_rbox_open", (0.22, -2.52, 0.745), 0.1); put(l3, "umi_rbox_lid", (0.56, -2.53, 0.745), -0.2)
    box_stack(0.92, -2.50, 0.745, 3, 0.05)
    # loose pairs and a stool on the floor
    shoe_pair(-1.55, -1.35, 0, 0.4, messy=0.01); shoe_pair(-1.30, -2.20, 0, 2.2, messy=0.015); shoe_pair(1.30, -1.70, 0, -1.0, messy=0.01)
    L.place("metal_stool_01", "umi_stool", (-0.55, -2.30, 0), 0.6, 0.75, sim="static", decimate=0.45)
    L.place("plastic_crate_01", "umi_crate_1", (-1.75, 0.28, 0), 0.1, sim="static", decimate=0.15)
    L.place("plastic_crate_01", "umi_crate_2", (-1.73, 0.27, 0.264), 0.0, sim="static", decimate=0.15)
    for i in range(3): box_stack(-1.75, 0.27, 0.55, 2, 0.1, 0.0) if i == 0 else None

# ------------------------------------------------------------------ task objects (dynamic)
SHOE_L = 0.255
_BW = float(os.environ.get("UMI_BOX_W", 0.270))          # env overrides so experiments can build their own blend without editing this file
BOX = (0.300, _BW, 0.105, 0.003)        # brown carton: sized so a pair fits flat heel-to-toe (the frames suggest about 24 x 17 cm)
LID = (0.312, _BW + 0.012, 0.110, 0.003)        # printed outer box that goes over it (open at the bottom)
def printed_lid():
    me = P2.hollow_box("umi_printed_lid_mesh", LID[0], LID[1], LID[2], LID[3], "bottom", {"top": 1, "-y": 2, "+y": 2, "+x": 2, "-x": 2}, 0, 0)
    for m in (PR.mats()["rbox_board"], M["lid_top"], M["lid_side"]): me.materials.append(m)
    return me
if STAGE != "empty":
    if STAGE == "start":
        bx, by = float(os.environ.get("UMI_BOX_X", -0.20)), -0.06
        obj("umi_brown_box", PR.carton(BOX[:3], (100, 190, 185, 250), board=BOX[3], name="umi_brown_box_mesh"), (bx, by, TZ), (0, 0, radians(93)), sim="dynamic", asset="carton_box", size_m=list(BOX[:3]))
        _SX = [float(v) for v in os.environ.get("UMI_SHOE_X", "0.060,0.205").split(",")]
        for side, x in ((-1, _SX[0]), (1, _SX[1])):       # pair side by side, toes towards the window
            obj("umi_sneaker_%s" % ("R" if side > 0 else "L"), SH.court_sneaker(side, SHOE_L, loose=False), (x, -0.145, TZ), (0, 0, radians(90 + 3 * side)), sim="dynamic", asset="sneaker", length_m=SHOE_L, collider_slices=9, **({"collider": os.environ["UMI_SHOE_COLLIDER"]} if os.environ.get("UMI_SHOE_COLLIDER") else {}))
        obj("umi_printed_lid", printed_lid(), (0.82, -0.24, 0.616), (0, 0, radians(85)), sim="dynamic", asset="printed_lid", size_m=list(LID[:3]))
    else:
        ex, ey = -0.017, -0.16
        obj("umi_brown_box", PR.carton(BOX[:3], (None, None, None, None), board=BOX[3], name="umi_brown_box_mesh"), (ex, ey, TZ), (0, 0, radians(2)), sim="dynamic", asset="carton_box", size_m=list(BOX[:3]))
        obj("umi_sneaker_L", SH.court_sneaker(-1, SHOE_L), (ex - 0.012, ey + 0.045, TZ + 0.004), (0, 0, radians(2)), sim="dynamic", asset="sneaker", length_m=SHOE_L, collider_slices=9, **({"collider": os.environ["UMI_SHOE_COLLIDER"]} if os.environ.get("UMI_SHOE_COLLIDER") else {}))
        obj("umi_sneaker_R", SH.court_sneaker(1, SHOE_L), (ex + 0.012, ey - 0.045, TZ + 0.004), (0, 0, radians(182)), sim="dynamic", asset="sneaker", length_m=SHOE_L, collider_slices=9, **({"collider": os.environ["UMI_SHOE_COLLIDER"]} if os.environ.get("UMI_SHOE_COLLIDER") else {}))
        if os.environ.get("LID_ON", "1") == "1":
            obj("umi_printed_lid", printed_lid(), (ex, ey, TZ + 0.002), (0, 0, radians(2)), sim="dynamic", asset="printed_lid", size_m=list(LID[:3]))
        else:
            obj("umi_printed_lid", printed_lid(), (0.82, -0.24, 0.616), (0, 0, radians(85)), sim="dynamic", asset="printed_lid", size_m=list(LID[:3]))

# ------------------------------------------------------------------ lights + camera + render settings
def area(name, loc, size, power, col=(1, 1, 1), rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.energy = power; ld.color = col
    o = bpy.data.objects.new(name, ld); o.location = loc; o.rotation_euler = rot; L.COLL.objects.link(o)
LCOL = tuple(float(v) for v in os.environ.get("LIGHT_COL", "0.52,0.82,1.0").split(","))     # the room is lit through the tinted window: cool light
area("umi_light_ceiling", (0.1, -0.3, 2.85), 1.2, float(os.environ.get("CEIL_W", "5")), LCOL)
area("umi_light_window", ((WX0 + WX1) / 2, WY - 0.12, 1.55), 1.6, float(os.environ.get("WIN_W", "42")), LCOL, rot=(radians(-65), 0, 0))
area("umi_light_room", (-1.0, -1.9, 2.85), 1.5, float(os.environ.get("ROOM_W", "60")), LCOL)
area("umi_light_room2", (1.0, -2.3, 2.85), 1.5, float(os.environ.get("ROOM_W", "60")), LCOL)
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

# ------------------------------------------------------------------ task-object variants for domain randomisation (UMI_VARIANTS=1)
# Extra shoe pairs and boxes as dynamic objects, so the collector can swap them per episode without re-baking.
# Lightmaps are baked where an object stands, and the light on the table changes by 20-40 % over 0.5 m, so every variant
# has to be baked AT the task position. One bake, no overlap: for each variant set k the whole static room (shell, lights,
# table, clutter) is duplicated 8 m * k to the side ("store room k", closed, no light leaks) and box v<k> + pair v<k> stand
# there at exactly the task pose. The copies are named exterior_twin<k>_* with sim="visual": the bake gives them a tiny
# low-density "exterior" atlas and collision.py skips them. Only the store table top is a normal static prop
# (umi_store<k>_table_top) so the parked variants rest on a collider in MuJoCo, outside the walls of the real room.
# UMI_VARIANTS=probe: same layout, but every variant is a copy of v0 (to measure the lighting match of the store rooms).
VAR = os.environ.get("UMI_VARIANTS", "")
if VAR not in ("", "0") and STAGE == "start":
    STORE_DX = 8.0
    SHOE_VARS = [("v0", None, SHOE_L, "white upper, black stripes, black collar, white sole"),
                 ("v1", "black", 0.270, "black upper, white stripes, dark grey collar, white sole, dark outsole"),
                 ("v2", "red", 0.245, "white upper, red stripes, red collar and lining, white sole with red line"),
                 ("v3", "grey", 0.262, "grey upper, white stripes, navy collar and lining, gum sole")]
    V0_FLAPS = (100, 190, 185, 250)
    BOX_VARS = [("v0", "umi_brown_box", tuple(BOX[:3]), BOX[3], True, "brown kraft carton, four open flaps", None),
                ("v1", "umi_box_v1", (0.330, 0.240, 0.115), 0.003, True, "larger light-kraft carton, flaps at other angles",
                 lambda: PR.carton((0.330, 0.240, 0.115), (115, 215, 230, 262), board=0.003, light=True, name="umi_box_v1_mesh")),
                ("v2", "umi_box_v2", (0.315, 0.232, 0.110), 0.0025, False, "white coated board box, grey inside, no flaps",
                 lambda: PR.board_box((0.315, 0.232, 0.110), 0.0025, name="umi_box_v2_mesh")),
                ("v3", "umi_box_v3", (0.320, 0.235, 0.110), 0.002, False, "printed retail box base (blue, generic artwork), greyboard inside, no flaps",
                 lambda: PR.retail_parts("blue", (0.320, 0.235, 0.110))[0])]
    probe = VAR == "probe"
    src = [o for o in L.COLL.objects]
    for k in range(1, len(SHOE_VARS)):
        dx = Vector((STORE_DX * k, 0, 0))
        for o in src:
            if o.type == "CAMERA" or (o.get("sim") == "dynamic" and o.name != "umi_printed_lid"): continue
            c = o.copy(); c.location = o.location + dx; L.COLL.objects.link(c)
            if o.type == "LIGHT": c.name = "%s_twin%d" % (o.name, k); continue
            if o.name == "umi_table_top": c.name = "umi_store%d_table_top" % k; c["sim"] = "static"; continue
            c.name = "exterior_twin%d_%s" % (k, o.name); c["sim"] = "visual"
            for key in ("asset", "size_m"):
                if key in c: del c[key]
    quat = lambda yaw: [round(math.cos(yaw / 2), 6), 0.0, 0.0, round(math.sin(yaw / 2), 6)]
    bbox = lambda me: [max(v.co[i] for v in me.vertices) - min(v.co[i] for v in me.vertices) for i in range(3)]
    shoe_kw = dict(asset="sneaker", collider_slices=9, **({"collider": os.environ["UMI_SHOE_COLLIDER"]} if os.environ.get("UMI_SHOE_COLLIDER") else {}))
    J = {"shoes": [], "boxes": []}
    for k, (vid, cw, Ls, look) in enumerate(SHOE_VARS):
        rec = {"id": vid, "length_m": Ls, "colour": look}
        for side, x in ((-1, _SX[0]), (1, _SX[1])):
            nm = "umi_sneaker_%s" % ("R" if side > 0 else "L") + ("" if k == 0 else "_" + vid); yaw = radians(90 + 3 * side)
            me = SH.court_sneaker(side, SHOE_L if probe else Ls, loose=False, colourway=None if probe else cw)
            if k: obj(nm, me, (x + STORE_DX * k, -0.145, TZ), (0, 0, yaw), sim="dynamic", length_m=SHOE_L if probe else Ls, variant=vid, **shoe_kw)
            bb = bbox(me); rec["left" if side < 0 else "right"] = nm
            rec["max_width_m"] = round(bb[1], 4); rec["height_m"] = round(bb[2], 4)
            rec["park_" + ("left" if side < 0 else "right")] = {"pos": [round(x + STORE_DX * k, 4), -0.145, TZ], "quat": quat(yaw)}
            rec["task_" + ("left" if side < 0 else "right")] = {"pos": [round(x, 4), -0.145, TZ], "quat": quat(yaw)}
        J["shoes"].append(rec)
    for k, (vid, nm, size, t, flaps, look, make) in enumerate(BOX_VARS):
        if k: obj(nm, PR.carton(BOX[:3], V0_FLAPS, board=BOX[3], name="umi_brown_box_mesh") if probe else make(), (bx + STORE_DX * k, by, TZ), (0, 0, radians(93)), sim="dynamic", asset="carton_box",
                  size_m=list(BOX[:3]) if probe else list(size), variant=vid)
        inner = [round(size[0] - 2 * t, 4), round(size[1] - 2 * t, 4), round(size[2] - t, 4)]
        J["boxes"].append({"id": vid, "name": nm, "size_m": list(size), "inner_m": inner, "board_m": t, "has_flaps": flaps, "look": look,
                           "fits_shoes": [s[0] for s in SHOE_VARS if inner[0] >= s[2] + 0.035 and inner[1] >= 2 * 0.376 * s[2] + 0.015],
                           "park": {"pos": [round(bx + STORE_DX * k, 4), by, TZ], "quat": quat(radians(93))},
                           "task": {"pos": [round(bx, 4), by, TZ], "quat": quat(radians(93))}})
    J["notes"] = {
        "frame": "world, metres, quat = w x y z (MuJoCo free-joint order); table top z = %.3f" % TZ,
        "park": "pose of the object in the built scene (blend / scene.xml qpos0). v0 stands at the task pose in the real room; variant k stands at the "
                "same pose shifted by x = +%.1f * k m, on umi_store<k>_table_top (a collider outside the room walls, out of sight)." % STORE_DX,
        "swap": "to use a variant set its free-joint qpos to the task pose and move the v0 object it replaces into the park pose that the variant "
                "just left (the v0 box / pair fits every store slot). All lightmaps are baked at the task pose.",
        "fits_shoes": "pairs that fit side by side heel-to-toe by the rule inner width >= 2 * 0.376 * length + 15 mm and inner length >= length + 35 mm",
        "store_rooms": "static copies of the room named exterior_twin<k>_* (visual only, atlas exterior_0) exist only to light the variants during the bake",
        "build_env": {k_: os.environ[k_] for k_ in ("UMI_VARIANTS", "UMI_SHOE_COLLIDER", "UMI_BOX_W", "UMI_BOX_X", "UMI_SHOE_X") if k_ in os.environ}}
    if not probe:
        json.dump(J, open(os.path.join(ROOT, "sim", "variants.json"), "w"), indent=1); print("wrote sim/variants.json")
    print("variants:", VAR, "| dynamic objects", sum(1 for o in L.COLL.objects if o.get("sim") == "dynamic"))
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUT))
print("saved", OUT, "objects", len(bpy.data.objects))
