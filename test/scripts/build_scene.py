"""Footwear-workshop scene (reference: factory-scene-reference.png), sim-ready.
Run: tools/blender-3.6.23-linux-x64/blender -b --python scripts/build_scene.py -- factory_scene.blend
Units metres, Z-up, floor top z=0. X right, Y into the room (back wall at y=6.4).
Every object has ob["sim"] = static | dynamic | visual. Stacked items share ob["group"].
All modifiers/curves are applied to plain meshes at the end.
"""
import bpy, bmesh, sys, os, math, random
from math import pi, sin, cos, sqrt, radians
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_lib as L
import packing_assets as PA
import packing_v2 as P2
from scene_lib import (MB, R, link, tube, inst, place, simple, noisy, sack, model_mesh, new_mat, nd, lk)

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "factory_scene.blend"
L.init()
scene = bpy.context.scene

XL, XR = -2.2, 2.2      # inner faces of left / right walls
YF, YB = -2.0, 6.4      # inner faces of front / back walls
H = 3.7                 # ceiling height
T = 0.2                 # wall thickness
BAY_OPEN = (-1.90, -0.60)               # y-range of the opening in wall_left into the packing bay
BX0, BX1, BY0, BY1 = -5.6, XL - T, YF, 2.4   # packing bay interior (x -5.6..-2.4, y -2.0..2.4)

# ====================================================================== materials
M = {}
M["wall"] = L.wall_material("wall_plaster", peel=0.70, seed=1)
M["wall_l"] = L.wall_material("wall_plaster_left", peel=0.69, seed=2)
M["wall_b"] = L.wall_material("wall_plaster_back", base=(1.0, 0.85, 0.53), peel=0.68, seed=3)
M["wall_r"] = L.wall_material("wall_plaster_right", base=(0.98, 0.87, 0.58), peel=0.71, seed=4)
M["wall_f"] = L.wall_material("wall_plaster_front", peel=0.70, seed=5)
M["wall_damp"] = L.wall_material("wall_plaster_damp", base=(0.85, 0.72, 0.46), damp=0.85, peel=0.6, seed=6)
M["wall_side"] = L.wall_material("wall_plaster_side", base=(0.85, 0.85, 0.80), peel=0.64, seed=7)
M["ext_wall"] = L.wall_material("exterior_plaster", base=(0.95, 0.80, 0.62), damp=0.4, peel=0.66, seed=8)
M["ceiling"] = noisy("ceiling", (0.70, 0.68, 0.62), (0.50, 0.48, 0.43), 1.5, (0.8, 0.9), bump_s=0.1, grime=0.6)
M["floor"] = L.floor_material()
M["spatter"] = L.spatter_material()
M["sack"] = L.sack_material()
M["sack2"] = L.sack_material("woven_sack_dirty", (0.76, 0.75, 0.70), 0.7)
M["wrap"] = L.sack_material("plastic_wrap", (0.90, 0.90, 0.89), 0.2)
M["wood"] = L.wood_material("wood_worn")
M["wood_dark"] = L.wood_material("wood_worn_dark", (0.55, 0.45, 0.38))
M["wood_paint"] = L.spatter_material("wood_frame_spatter", base=(0.30, 0.20, 0.12))
M["cardboard"] = noisy("cardboard", (0.62, 0.47, 0.27), (0.50, 0.37, 0.21), 5, (0.75, 0.9), bump_s=0.05)
M["purple"] = L.painted_metal("machine_purple", (0.17, 0.10, 0.50), wear=0.6)
M["purple_dark"] = simple("machine_purple_shadow", (0.04, 0.025, 0.12), 0.6)
M["steel"] = noisy("steel_worn", (0.36, 0.35, 0.33), (0.14, 0.13, 0.12), 10, (0.3, 0.55), metal=0.9, bump_s=0.1, grime=0.6)
M["steel_dark"] = noisy("steel_dark", (0.10, 0.10, 0.10), (0.04, 0.04, 0.04), 12, (0.35, 0.6), metal=0.8, bump_s=0.1, grime=0.5)
M["chrome"] = simple("chrome_ram", (0.62, 0.62, 0.6), 0.4, metal=0.9)
M["galv"] = L.painted_metal("rack_frame", (0.20, 0.17, 0.13), wear_col=(0.4, 0.38, 0.35), wear=0.5, grime=0.4)
M["pe_board"] = noisy("cutting_board_pe", (0.80, 0.76, 0.64), (0.55, 0.50, 0.40), 14, (0.5, 0.7), bump_s=0.3)
M["black_rubber"] = simple("black_rubber", (0.015, 0.015, 0.015), 0.5)
M["hose"] = noisy("hydraulic_hose", (0.02, 0.02, 0.02), (0.05, 0.05, 0.05), 30, (0.35, 0.55), bump_s=0.05)
M["foam_black"] = noisy("foam_sheet_black", (0.03, 0.03, 0.035), (0.055, 0.055, 0.06), 30, (0.75, 0.95), bump_s=0.05)
M["foam_grey"] = simple("insole_dark", (0.11, 0.115, 0.13), 0.85)
M["insole_white"] = L.insole_print_material()
M["insole_beige"] = noisy("insole_beige", (0.72, 0.64, 0.47), (0.62, 0.54, 0.38), 20, (0.75, 0.9), bump_s=0.03)
M["shoe_white"] = noisy("shoe_white", (0.80, 0.79, 0.75), (0.65, 0.63, 0.58), 12, (0.6, 0.8), bump_s=0.05)
M["shoe_dark"] = simple("shoe_dark", (0.03, 0.03, 0.035), 0.55)
M["shoe_tan"] = simple("shoe_tan", (0.55, 0.42, 0.25), 0.7)
M["sole"] = simple("sole_rubber", (0.35, 0.33, 0.30), 0.8)
M["red"] = simple("red_paint", (0.75, 0.06, 0.03), 0.45)
M["green"] = simple("green_button", (0.05, 0.5, 0.1), 0.35)
M["yellow"] = simple("safety_yellow", (0.85, 0.65, 0.02), 0.45)
M["white_plastic"] = simple("white_plastic", (0.82, 0.82, 0.80), 0.35)
M["clear"] = simple("pet_bottle_frosted", (0.70, 0.76, 0.80), 0.45)   # no transmission: bakes as opaque
M["cap_blue"] = simple("cap_blue", (0.05, 0.15, 0.6), 0.4)
M["milky"] = L.bottle_liquid_material()
M["can_black"] = noisy("tin_black", (0.02, 0.02, 0.02), (0.06, 0.06, 0.06), 15, (0.25, 0.5), metal=0.6, bump_s=0.05)
M["ink"] = simple("ink_black", (0.008, 0.008, 0.009), 0.4)
M["tin"] = simple("tin_metal", (0.55, 0.55, 0.53), 0.35, metal=0.9)
M["label"] = noisy("label_paper", (0.82, 0.80, 0.72), (0.65, 0.62, 0.52), 25, (0.6, 0.8), bump_s=0.0)
M["teal_mesh"] = simple("screen_mesh_teal", (0.05, 0.28, 0.30), 0.35)
M["dark_mesh"] = simple("screen_mesh_dark", (0.03, 0.045, 0.05), 0.3)
M["frame_paint"] = L.painted_metal("window_frame_paint", (0.62, 0.62, 0.58), wear_col=(0.25, 0.2, 0.15), wear=0.6)
M["conduit"] = noisy("conduit_grey", (0.40, 0.38, 0.33), (0.25, 0.23, 0.20), 6, (0.5, 0.7), bump_s=0.0)
M["cable"] = simple("cable_black", (0.02, 0.02, 0.02), 0.5)
M["cable_blue"] = simple("cable_blue", (0.03, 0.2, 0.7), 0.4)
M["fan"] = L.painted_metal("fan_brown", (0.18, 0.09, 0.04), wear=0.3)
M["cream_panel"] = L.painted_metal("cream_panel", (0.80, 0.70, 0.50), wear_col=(0.35, 0.25, 0.15), wear=0.6)
M["drum"] = L.painted_metal("drum_mustard", (0.70, 0.45, 0.06), wear_col=(0.25, 0.18, 0.1))
M["gold"] = simple("gold_frame", (0.8, 0.55, 0.15), 0.35, metal=1.0)
M["paper_grey"] = simple("paper_grey", (0.42, 0.40, 0.38), 0.8)
M["picture"] = noisy("picture_print", (0.75, 0.45, 0.40), (0.35, 0.25, 0.5), 3, (0.3, 0.4), bump_s=0.0)
M["fixture"] = L.painted_metal("fixture_white", (0.78, 0.78, 0.74), wear=0.2)
M["tube_e"] = simple("tube_emit", (1, 1, 1), 0.3, emit=(1.0, 0.98, 0.93), estr=60)
M["bulb_e"] = simple("bulb_emit", (1, 1, 1), 0.3, emit=(0.93, 0.97, 1.0), estr=220)
M["bulb_warm"] = simple("bulb_emit_warm", (1, 1, 1), 0.3, emit=(1.0, 0.82, 0.6), estr=160)
M["bag_blue"] = simple("bag_blue", (0.04, 0.10, 0.45), 0.6)
M["bucket"] = noisy("bucket_steel", (0.45, 0.45, 0.44), (0.25, 0.24, 0.22), 9, (0.3, 0.5), metal=0.9, bump_s=0.05, grime=0.6)
M["gauge"] = L.gauge_face_material()
M["glass"] = L.frosted_glass("window_pane_frosted")
M["door"] = L.painted_metal("door_paint", (0.30, 0.38, 0.42), wear_col=(0.35, 0.25, 0.15), wear=0.9)
M["rope"] = noisy("rope", (0.75, 0.70, 0.55), (0.55, 0.50, 0.38), 40, (0.8, 0.9), bump_s=0.2)
M["packing_top"] = noisy("packing_laminate_worn", (0.66, 0.62, 0.53), (0.50, 0.46, 0.38), 3.5, (0.55, 0.8), bump_s=0.08, grime=0.5)
M["packing_frame"] = L.painted_metal("packing_frame_paint", (0.22, 0.27, 0.24), wear_col=(0.30, 0.29, 0.28), wear=0.7)
M["packing_edge"] = simple("packing_edge_band", (0.08, 0.075, 0.07), 0.6)
M["wall_bay"] = L.wall_material("wall_plaster_bay", base=(1.0, 0.88, 0.62), peel=0.71, seed=9)
M["rag"] = noisy("rag_cloth", (0.45, 0.42, 0.40), (0.15, 0.12, 0.12), 6, (0.8, 0.95), bump_s=0.2)
TIN_COLS = [(0.7, 0.08, 0.05), (0.85, 0.7, 0.1), (0.1, 0.25, 0.65), (0.85, 0.85, 0.82), (0.05, 0.4, 0.2), (0.9, 0.4, 0.05)]
M["tin_labels"] = [simple("tin_label_%d" % i, c, 0.45) for i, c in enumerate(TIN_COLS)]
HANG_COLS = [(0.02, 0.02, 0.02), (0.05, 0.12, 0.5), (0.05, 0.4, 0.15), (0.7, 0.1, 0.08), (0.62, 0.47, 0.27), (0.85, 0.85, 0.8)]
M["hang"] = [simple("pattern_%d" % i, c, 0.7) for i, c in enumerate(HANG_COLS)]

# shared meshes
INS_W = L.insole_mesh("insole_white_mesh", 0.004, M["insole_white"])
INS_B = L.insole_mesh("insole_beige_mesh", 0.006, M["insole_beige"])
INS_D = L.insole_mesh("insole_dark_mesh", 0.005, M["foam_grey"])
SHEET_L = L.outline_solid("foam_sheet_large_mesh", L.upper_outline(0.40, 0.36), 0.008, M["foam_black"])
SHEET_S = L.outline_solid("foam_sheet_small_mesh", L.upper_outline(0.33, 0.30), 0.008, M["foam_black"])
DIE = L.die_mesh("cutting_die_mesh", M["steel"])
SHOES = [L.shoe_mesh("shoe_white_mesh", M["shoe_white"], sole_mat=M["sole"]),
         L.shoe_mesh("shoe_dark_mesh", M["shoe_dark"], sole_mat=M["sole"]),
         L.shoe_mesh("slipper_dark_mesh", M["shoe_dark"], slipper=True, sole_mat=M["sole"]),
         L.shoe_mesh("slipper_tan_mesh", M["shoe_tan"], slipper=True, sole_mat=M["sole"])]
_count = {}


def uname(base):
    _count[base] = _count.get(base, 0) + 1
    return "%s_%03d" % (base, _count[base])


def stack(group, mesh, base, n, dz, yaw=0.0, jit_yaw=0.05, jit=0.004):
    x, y, z = base
    for i in range(n):
        inst(uname(group), mesh, (x + R(-jit, jit), y + R(-jit, jit), z + i * dz), (0, 0, yaw + R(-jit_yaw, jit_yaw)), group=group)


# ====================================================================== room shell
def build_shell():
    wl = MB("wall_left", [M["wall_l"]])                       # doorway y 3.3..4.0, z<2.05
    wl.bx((XL - T, YF - T, 0), (XL, BAY_OPEN[0], H))            # opening y -1.90..-0.60, z<2.2 into the packing bay
    wl.bx((XL - T, BAY_OPEN[1], 0), (XL, 3.3, H))
    wl.bx((XL - T, BAY_OPEN[0], 2.2), (XL, BAY_OPEN[1], H))
    wl.bx((XL - T, 4.0, 0), (XL, YB + T, H))
    wl.bx((XL - T, 3.3, 2.05), (XL, 4.0, H))
    wl.done()
    wb = MB("wall_back", [M["wall_b"]])                       # window x -1.73..0.08, z 0.9..3.15
    wb.bx((XL, YB, 0), (-1.73, YB + T, H))
    wb.bx((0.08, YB, 0), (XR, YB + T, H))
    wb.bx((-1.73, YB, 0), (0.08, YB + T, 0.9))
    wb.bx((-1.73, YB, 3.15), (0.08, YB + T, H))
    wb.done()
    wr = MB("wall_right", [M["wall_r"]])                      # grille window y 5.0..5.9, z 2.7..3.45
    wr.bx((XR, YF - T, 0), (XR + T, 5.0, H))
    wr.bx((XR, 5.9, 0), (XR + T, YB + T, H))
    wr.bx((XR, 5.0, 0), (XR + T, 5.9, 2.7))
    wr.bx((XR, 5.0, 3.45), (XR + T, 5.9, H))
    wr.done()
    wf = MB("wall_front", [M["wall_f"]])                      # door x 1.15..2.05, z<2.1
    wf.bx((XL, YF - T, 0), (1.15, YF, H))
    wf.bx((2.05, YF - T, 0), (XR, YF, H))
    wf.bx((1.15, YF - T, 2.1), (2.05, YF, H))
    wf.done()
    wp = MB("wall_pilaster", [M["wall_damp"]])              # damp column + reveals at back-left
    wp.bx((XL, 4.85, 0), (XL + 0.10, 5.65, H))
    wp.bx((XL, 5.65, 0), (XL + 0.03, YB, H))
    wp.bx((XL, YB - 0.03, 0), (-1.75, YB, H))
    wp.done()
    # side room behind the left doorway
    ws = MB("wall_side_room", [M["wall_side"]])
    ws.bx((-4.6, 2.6, 0), (XL - T, 2.8, 2.8))
    ws.bx((-4.6, 4.8, 0), (XL - T, 5.0, 2.8))
    ws.bx((-4.8, 2.6, 0), (-4.6, 5.0, 2.8))
    ws.done()
    sc = MB("ceiling_side_room", [M["ceiling"]])
    sc.bx((-4.8, 2.6, 2.6), (XL - T, 5.0, 2.8))
    sc.done()
    fl = MB("floor", [M["floor"]])
    fl.bx((XL - T, YF - T, -0.1), (XR + T, YB + T, 0))
    fl.bx((-4.6, 2.8, -0.1), (XL - T, 4.8, 0))
    fl.done()
    c = MB("ceiling", [M["ceiling"]])
    c.bx((XL - T, YF - T, H), (XR + T, YB + T, H + 0.15))
    c.done()
    bm_ = MB("ceiling_beams", [M["ceiling"]])
    bm_.bx((XL, 4.25, 3.38), (XR, 4.85, H))
    bm_.bx((XL, 0.9, 3.42), (XR, 1.4, H))
    bm_.bx((1.55, YF, 3.45), (XR, YB, H))
    bm_.done()
    # skirting of grime-darkened cement
    sk = MB("skirting", [M["steel_dark"]])
    for (p0, p1) in (((XL, YF, 0), (XL + 0.012, 3.3, 0.1)), ((XL, 4.0, 0), (XL + 0.012, 4.85, 0.1)),
                     ((XR - 0.012, YF, 0), (XR, YB, 0.1)), ((XL, YF, 0), (1.15, YF + 0.012, 0.1)),
                     ((0.08, YB - 0.012, 0), (XR, YB, 0.1))):
        sk.bx(p0, p1)
    sk.done(sim="visual")

    # ---- back window: painted steel frame, open panes, boarded upper-right pane with torn hole
    wf_ = MB("window_back_frame", [M["frame_paint"]])
    x0, x1, z0, z1, y = -1.73, 0.08, 0.9, 3.15, YB + 0.10
    fr = 0.05
    for z in (z0 + fr / 2, 2.52, z1 - fr / 2):
        wf_.box(((x0 + x1) / 2, y, z), (x1 - x0, 0.06, fr))
    for x in (x0 + fr / 2, x1 - fr / 2):
        wf_.box((x, y, (z0 + z1) / 2), (fr, 0.06, z1 - z0))
    wf_.box(((x0 + x1) / 2, y, (2.52 + z1) / 2), (fr, 0.06, z1 - 2.52))
    for x in (x0 + 0.62, x0 + 1.22):
        wf_.box((x, y, (z0 + 2.52) / 2), (fr * 0.8, 0.06, 2.52 - z0))
    wf_.box(((x0 + x1) / 2, y - 0.01, 1.72), (x1 - x0, 0.03, 0.03))
    for k in range(9):                                     # security bars
        xx = x0 + 0.1 + k * (x1 - x0 - 0.2) / 8
        wf_.cyl((xx, y + 0.05, (z0 + 2.52) / 2), 0.008, 2.52 - z0, seg=8)
    wf_.bx((x0 - 0.05, YB - 0.06, z0 - 0.04), (x1 + 0.05, YB + 0.05, z0))
    wf_.done(bevel=0.004)
    pn = MB("window_back_panes", [M["glass"]])          # frosted dirty glass fills the whole opening
    pn.bx((x0 + 0.01, YB + 0.135, z0 + 0.01), (x1 - 0.01, YB + 0.139, z1 - 0.01))
    pn.done()
    # board with a real jagged hole (grid with faces removed)
    bm = bmesh.new()
    bx0, bx1, bz0, bz1 = -0.80, 0.05, 2.55, 3.12
    nx, nz = 34, 24
    bmesh.ops.create_grid(bm, x_segments=nx, y_segments=nz, size=0.5)
    for v in bm.verts:
        v.co = Vector(((v.co.x + 0.5) * (bx1 - bx0) + bx0, 0.0, (v.co.y + 0.5) * (bz1 - bz0) + bz0))
    kill = []
    for f in bm.faces:
        c_ = f.calc_center_median()
        d1 = math.hypot((c_.x + 0.42) / 1.4, c_.z - 2.70) + 0.05 * L.noise.noise(Vector((c_.x * 14, c_.z * 14, 1)))
        d2 = math.hypot(c_.x + 0.13, c_.z - 2.95) + 0.03 * L.noise.noise(Vector((c_.x * 20, c_.z * 20, 2)))
        if d1 < 0.17 or d2 < 0.08:
            kill.append(f)
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.012)
    me = bpy.data.meshes.new("window_board")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(noisy("window_board_ply", (0.62, 0.46, 0.30), (0.42, 0.30, 0.19), 3, (0.7, 0.9), bump_s=0.2, grime=0.4))
    ob = bpy.data.objects.new("window_board", me)
    ob.location = (0, YB + 0.065, 0)
    link(ob, "static")

    # ---- right wall high grille window
    pr = MB("window_right_pane", [M["glass"]])
    pr.bx((XR + 0.12, 5.0, 2.7), (XR + 0.124, 5.9, 3.45))
    pr.done()
    g = MB("window_right_grille", [M["steel_dark"]])
    for i in range(19):
        g.box((XR + 0.05, 5.0 + 0.9 * i / 18, 3.075), (0.006, 0.006, 0.75))
    for i in range(16):
        g.box((XR + 0.05, 5.45, 2.7 + 0.75 * i / 15), (0.006, 0.9, 0.006))
    g.done(sim="visual")

    # ---- front door (closed) with frame
    d = MB("door_front", [M["door"], M["steel"]])
    d.bx((1.19, YF - 0.12, 0.0), (2.01, YF - 0.08, 2.07), 0)
    for zz in (0.5, 1.0, 1.55):
        d.bx((1.27, YF - 0.085, zz), (1.93, YF - 0.075, zz + 0.4), 0)
    d.cyl((1.9, YF - 0.06, 1.0), 0.012, 0.05, 1, rot=(pi / 2, 0, 0))
    d.box((1.86, YF - 0.035, 1.0), (0.1, 0.015, 0.015), 1)
    for zz in (0.3, 1.8):
        d.cyl((1.205, YF - 0.07, zz), 0.012, 0.1, 1)
    d.done(bevel=0.003)
    df = MB("door_front_frame", [M["wood_dark"]])
    df.bx((1.15, YF - T, 0), (1.19, YF + 0.02, 2.1))
    df.bx((2.01, YF - T, 0), (2.05, YF + 0.02, 2.1))
    df.bx((1.15, YF - T, 2.07), (2.05, YF + 0.02, 2.12))
    df.done(bevel=0.003)


def build_exterior():
    """what is seen through the windows: lane, neighbouring buildings (lit by the HDRI)"""
    gnd = MB("exterior_ground", [noisy("exterior_lane", (0.30, 0.28, 0.25), (0.18, 0.16, 0.14), 2, (0.8, 0.95), bump_s=0.3, grime=0.3)])
    gnd.bx((-14, -8, -0.2), (14, 18, -0.1))
    gnd.done(sim="visual")
    ext = MB("exterior_buildings", [M["ext_wall"], M["steel_dark"], M["frame_paint"]])
    # back neighbour (6.5 m behind the back wall), right neighbour (3 m past the right wall)
    ext.bx((-10, YB + 9.0, -0.1), (10, YB + 9.4, 9.0), 0)
    ext.bx((XR + 3.0, -4, -0.1), (XR + 3.4, YB + 9.0, 9.0), 0)
    ext.bx((-12, -4, -0.1), (-9.0, YB + 9.0, 9.0), 0)               # left block (3.2 m lane past the bay window)
    ext.bx((-12, YF - 3.2, -0.1), (XR + 3.0, YF - 2.8, 9.0), 0)
    # our own building's outer shell above/around the room
    ext.bx((BX0 - T, YF - T, H + 0.15), (XR + T, YB + T, H + 0.35), 0)
    for (x, z) in ((-3.5, 1.5), (-1.0, 1.5), (1.5, 1.5), (-3.5, 4.8), (-1.0, 4.8), (1.5, 4.8), (4.0, 4.8), (-1.0, 8.0), (1.5, 8.0)):
        ext.bx((x - 0.5, YB + 8.95, z), (x + 0.5, YB + 9.02, z + 1.3), 1)
        ext.bx((x - 0.55, YB + 8.9, z - 0.08), (x + 0.55, YB + 9.02, z - 0.02), 2)
    for (y, z) in ((3.0, 4.2), (5.5, 4.2), (8.0, 4.2), (5.5, 1.2)):
        ext.bx((XR + 2.94, y - 0.5, z), (XR + 3.01, y + 0.5, z + 1.3), 1)
    ext.done(sim="visual")
    tube("exterior_wire_1", [(-8, YB + 4.0, 6.0), (-2, YB + 3.5, 5.2), (4, YB + 4.2, 5.6), (9, YB + 4.5, 6.2)], 0.006, M["cable"])
    tube("exterior_wire_2", [(-8, YB + 4.4, 6.4), (0, YB + 4.0, 5.7), (9, YB + 4.9, 6.6)], 0.006, M["cable"])


# ====================================================================== services, lights
def build_services():
    for i, z in enumerate((3.02, 3.09, 3.16)):
        tube("conduit_back_%d" % i, [(-1.6, YB - 0.03, z), (XR - 0.04, YB - 0.03, z)], 0.013, M["conduit"], bezier=False)
        tube("conduit_right_%d" % i, [(XR - 0.03, YB - 0.05, z + 0.25), (XR - 0.03, YF + 0.1, z + 0.25)], 0.013, M["conduit"], bezier=False)
    tube("conduit_drop_r", [(XR - 0.03, 4.55, 3.3), (XR - 0.03, 4.55, 1.5)], 0.012, M["conduit"], bezier=False)
    tube("conduit_drop_r2", [(XR - 0.03, 3.1, 3.3), (XR - 0.03, 3.1, 2.75)], 0.012, M["conduit"], bezier=False)
    tube("conduit_front", [(XL + 0.03, YF + 0.03, 3.2), (0.9, YF + 0.03, 3.2), (0.9, YF + 0.03, 1.85)], 0.013, M["conduit"], bezier=False)
    for i, yy in enumerate((5.05, 5.14, 5.42)):
        tube("pipe_pilaster_%d" % i, [(XL + 0.125, yy, 0.0), (XL + 0.125, yy, H)], 0.018 if i < 2 else 0.03, M["steel_dark"], bezier=False, sim="static")
    tube("cable_left", [(XL + 0.02, YF + 0.1, 3.45), (XL + 0.02, 0.8, 3.05), (XL + 0.02, 2.6, 2.78), (XL + 0.02, 4.2, 2.72),
                        (XL + 0.12, 5.0, 2.85), (-1.7, YB - 0.04, 3.0)], 0.006, M["cable"])
    tube("cable_ceil", [(-1.0, 4.5, 3.36), (-0.2, 4.0, 3.2), (0.6, 3.6, 3.3), (1.5, 3.4, 3.42)], 0.005, M["cable"])
    tube("cable_ceil2", [(-0.5, 4.9, 3.6), (0.2, 5.3, 3.45), (1.0, 5.4, 3.55), (2.1, 5.2, 3.5)], 0.005, M["cable"])

    def batten(name, c, axis, length=1.22):
        b = MB(name, [M["fixture"], M["tube_e"], M["steel_dark"]])
        x, y, z = c
        if axis == "x":
            b.box((x, y, z + 0.025), (length + 0.06, 0.07, 0.04), 0)
            b.cyl((x, y, z - 0.012), 0.013, length, 1, rot=(0, pi / 2, 0), seg=12)
            for s in (-1, 1):
                b.box((x + s * (length / 2 + 0.015), y, z), (0.03, 0.045, 0.05), 0)
        elif axis == "y":
            b.box((x, y, z + 0.025), (0.07, length + 0.06, 0.04), 0)
            b.cyl((x, y, z - 0.012), 0.013, length, 1, rot=(pi / 2, 0, 0), seg=12)
            for s in (-1, 1):
                b.box((x, y + s * (length / 2 + 0.015), z), (0.045, 0.03, 0.05), 0)
        else:   # wall mounted on +x wall, tube horizontal along y
            b.box((x + 0.02, y, z), (0.04, length + 0.06, 0.07), 0)
            b.cyl((x - 0.015, y, z), 0.013, length, 1, rot=(pi / 2, 0, 0), seg=12)
        return b.done(bevel=0.003, sim="visual")

    batten("light_tube_beam", (-0.95, 4.55, 3.33), "x")
    batten("light_tube_hanging", (-0.32, 5.4, 3.16), "x")
    for x in (-0.75, 0.1):
        tube("light_tube_hanging_rod_%d" % (x > 0), [(x, 5.4, 3.2), (x, 5.4, H)], 0.004, M["steel_dark"], bezier=False)
    batten("light_tube_right_wall", (XR - 0.06, 3.65, 2.6), "wall")
    batten("light_tube_front", (-0.6, 0.0, 3.40), "x")
    batten("light_tube_front2", (0.6, -1.2, 3.62), "x")
    for i, (x, y, z, top) in enumerate(((-0.43, 3.7, 2.5, H), (0.52, 3.2, 2.17, H), (0.28, 2.0, 3.25, 3.42))):
        b = MB("light_bulb_%d" % i, [M["white_plastic"], M["bulb_e"], M["cable"]])
        b.cyl((x, y, z + 0.08), 0.019, 0.055, 0, seg=12)
        b.sphere((x, y, z), 0.048, 1, scale=(1, 1, 1.15))
        b.done(sim="visual")
        tube("light_bulb_%d_cord" % i, [(x, y, z + 0.1), (x, y, top)], 0.003, M["cable"], bezier=False)

    # ceiling fan
    f = MB("ceiling_fan", [M["fan"], M["steel_dark"]])
    fx, fy, fz = 1.0, 5.5, 3.40
    f.cyl((fx, fy, H - 0.03), 0.06, 0.05, 0, seg=20)
    f.cyl((fx, fy, fz + 0.15), 0.012, 0.25, 1, seg=8)
    f.cyl((fx, fy, fz), 0.12, 0.08, 0, seg=28, r2=0.10)
    f.cyl((fx, fy, fz - 0.05), 0.07, 0.03, 0, seg=20)
    for k in range(3):
        a = 0.5 + k * 2 * pi / 3
        f.box((fx + cos(a) * 0.13, fy + sin(a) * 0.13, fz - 0.01), (0.12, 0.03, 0.012), 1, rot=(0, 0, a))
        f.box((fx + cos(a) * 0.45, fy + sin(a) * 0.45, fz - 0.01), (0.58, 0.115, 0.006), 0, rot=(0.12, 0, a))
    f.done(bevel=0.002, sim="visual")

    # hose coil, switchboards, power box
    for i in range(5):
        r = 0.30 + R(-0.03, 0.03)
        pts = [(XR - 0.05 - i * 0.012, 4.55 + cos(a) * r, 2.25 + sin(a) * r * 1.12 + R(-.01, .01)) for a in [2 * pi * k / 12 for k in range(12)]]
        tube("hose_coil_%d" % i, pts, 0.014, M["hose"], cyclic=True, res=1)
    s = MB("switchboards", [M["label"], M["steel_dark"], M["cable"]])
    s.box((XR - 0.03, 3.25, 1.45), (0.06, 0.28, 0.2), 0)
    s.box((XR - 0.03, 2.5, 1.7), (0.06, 0.18, 0.25), 1)
    s.box((XL + 0.03, 4.55, 1.45), (0.05, 0.16, 0.12), 0)
    s.box((-0.2, YF + 0.03, 1.35), (0.25, 0.05, 0.18), 0)
    for k in range(4):
        s.box((XR - 0.065, 3.16 + k * 0.06, 1.45), (0.012, 0.03, 0.05), 1)
    s.done(bevel=0.003)
    tube("wire_sw", [(XR - 0.03, 3.25, 1.55), (XR - 0.04, 3.2, 2.2), (XR - 0.03, 3.1, 2.75)], 0.005, M["cable"])

    # shutter panel with X brace on right wall
    p = MB("shutter_panel", [M["cream_panel"]])
    px = XR - 0.05
    p.bx((px - 0.02, 5.32, 1.55), (px, 6.36, 2.68))
    for (ya, yb) in ((5.32, 5.38), (6.30, 6.36)):
        p.bx((px - 0.035, ya, 1.55), (px - 0.02, yb, 2.68))
    for (za, zb) in ((1.55, 1.61), (2.62, 2.68)):
        p.bx((px - 0.035, 5.32, za), (px - 0.02, 6.36, zb))
    ang = math.atan2(1.13, 1.04)
    dl = sqrt(1.13 ** 2 + 1.04 ** 2)
    for sgn in (1, -1):
        p.box((px - 0.028, 5.84, 2.115), (0.014, dl - 0.05, 0.05), 0, rot=(sgn * ang, 0, 0))
    p.done(bevel=0.003)

    # hanging cut patterns + posters on the back wall
    hg = MB("wall_patterns", M["hang"])
    for i in range(13):
        x = 0.2 + i * 0.068 + R(-0.01, 0.01)
        z = 2.18 + R(-0.12, 0.1)
        hh = R(0.16, 0.3)
        a = R(-0.5, 0.5)
        hg.box((x, YB - 0.012 - 0.004 * (i % 3), z), (R(0.07, 0.13), 0.003, hh), 4, rot=(0, a, 0))
        hg.box((x + R(-.02, .02), YB - 0.02 - 0.004 * (i % 3), z - hh * 0.45), (R(0.08, 0.14), 0.003, R(0.09, 0.15)),
               random.choice([0, 0, 0, 1, 2, 0, 3]), rot=(0, a + R(-.2, .2), 0))
    hg.box((0.83, YB - 0.008, 1.86), (0.15, 0.003, 0.2), 3)
    hg.box((0.62, YB - 0.008, 1.84), (0.1, 0.003, 0.15), 1)
    hg.box((0.42, YB - 0.008, 1.9), (0.02, 0.004, 0.42), 0, rot=(0, 0.08, 0))
    hg.done(sim="visual")
    tube("pattern_string", [(0.15, YB - 0.01, 2.35), (0.55, YB - 0.025, 2.28), (1.05, YB - 0.01, 2.36)], 0.002, M["rope"])

    pic = MB("picture_frame", [M["gold"], M["picture"], M["paper_grey"]])
    pic.bx((XL, 1.5, 1.35), (XL + 0.03, 2.05, 1.95), 0)
    pic.bx((XL + 0.03, 1.55, 1.40), (XL + 0.032, 2.0, 1.90), 1)
    pic.bx((XL, 1.7, 0.95), (XL + 0.004, 2.25, 1.6), 2)
    pic.done(sim="visual")
    cal = MB("calendar_front", [M["label"], M["red"]])
    cal.bx((-1.2, YF, 1.3), (-0.85, YF + 0.004, 1.8), 0)
    cal.bx((-1.18, YF + 0.004, 1.62), (-0.87, YF + 0.006, 1.78), 1)
    cal.done(sim="visual")


# ====================================================================== furniture helpers
def table(name, x0, x1, y0, y1, h, top_mat, thick=0.04, leg=0.07, leg_mat=None, shelf=None):
    b = MB(name, [top_mat, leg_mat or M["wood"]])
    b.bx((x0, y0, h - thick), (x1, y1, h), 0)
    for x in (x0 + leg, x1 - leg):
        for y in (y0 + leg, y1 - leg):
            b.box((x, y, (h - thick) / 2), (leg, leg, h - thick), 1)
    for y in (y0 + leg, y1 - leg):
        b.bx((x0 + leg, y - 0.015, h - thick - 0.09), (x1 - leg, y + 0.015, h - thick), 1)
        b.bx((x0 + leg, y - 0.015, 0.16), (x1 - leg, y + 0.015, 0.22), 1)
    for x in (x0 + leg, x1 - leg):
        b.bx((x - 0.015, y0 + leg, h - thick - 0.09), (x + 0.015, y1 - leg, h - thick), 1)
    if shelf:
        b.bx((x0 + 0.03, y0 + 0.03, shelf - 0.02), (x1 - 0.03, y1 - 0.03, shelf), 1)
    return b.done(bevel=0.004)


def screen_frame(name, loc, rot, w=0.5, h=0.65, mesh_mat=None, bar=0.045, t=0.035):
    b = MB(name, [M["wood_paint"], mesh_mat or M["dark_mesh"]])
    for sx in (-1, 1):
        b.box((sx * (w - bar) / 2, 0, 0), (bar, h, t), 0)
        b.box((0, sx * (h - bar) / 2, 0), (w, bar, t), 0)
    b.box((0, 0, -t * 0.3), (w - bar, h - bar, 0.003), 1)
    return b.done(loc, rot, sim="dynamic", bevel=0.003)


def tin(name, c, r, h, body, label=None, lid=None, ink=None, sim="dynamic", **props):
    b = MB(name, [body] + ([label] if label else []) + ([lid] if lid else []) + ([ink] if ink else []))
    b.cyl((0, 0, h / 2), r, h, 0, seg=28)
    b.cyl((0, 0, h - 0.003), r * 1.02, 0.006, 0, seg=28, caps=False)
    b.cyl((0, 0, 0.003), r * 1.02, 0.006, 0, seg=28, caps=False)
    if label:
        b.cyl((0, 0, h * 0.5), r * 1.006, h * 0.62, 1, seg=28, caps=False)
    if lid:
        b.cyl((0, 0, h + 0.004), r * 1.03, 0.008, 2 if label else 1, seg=28)
    if ink:
        b.cyl((0, 0, h - 0.012), r * 0.96, 0.002, len(b.mats) - 1, seg=28)
    return b.done(c, sim=sim, **props)


def bottle(name, loc, r=0.033, h=0.23, body_mat=None, cap_mat=None):
    b = MB(name, [body_mat, cap_mat or M["cap_blue"]])
    hb = h * 0.68
    b.cyl((0, 0, hb / 2), r, hb, 0, seg=24)
    b.cyl((0, 0, hb + h * 0.09), r, h * 0.18, 0, seg=24, r2=0.013)
    b.cyl((0, 0, hb + h * 0.22), 0.013, h * 0.1, 0, seg=16)
    b.cyl((0, 0, h - 0.012), 0.016, 0.024, 1, seg=16)
    return b.done(loc, sim="dynamic")


def squeegee(name, loc, yaw, w=0.32):
    b = MB(name, [M["wood_paint"], M["black_rubber"]])
    b.box((0, 0, 0.035), (w, 0.03, 0.06), 0)
    b.box((0, 0.0, 0.006), (w - 0.01, 0.008, 0.012), 1)
    return b.done(loc, (0, 0, yaw), sim="dynamic", bevel=0.002)


# ====================================================================== left side
def build_left_side():
    TOP = 0.87
    table("worktable_near", -2.15, -0.82, -0.5, 2.5, TOP, M["spatter"], thick=0.045, leg=0.09, leg_mat=M["wood_paint"])
    z = TOP
    for i, (c, s, a) in enumerate((((-1.55, 1.52), (0.78, 0.62), 0.18), ((-1.9, 0.55), (0.4, 0.5), -0.3))):
        b = MB("cardboard_sheet_%d" % i, [M["cardboard"]])
        b.box((0, 0, 0.003), (*s, 0.004))
        b.done((c[0], c[1], z), (0, 0, a), sim="dynamic")
    zc = z + 0.004
    # tall stack of black foam blanks + a second stack (red-dot top)
    stack("foam_stack_a", SHEET_L, (-1.42, 2.28, z), 46, 0.0085, yaw=0.0, jit_yaw=0.06, jit=0.01)
    stack("foam_stack_b", SHEET_S, (-1.01, 2.30, z), 17, 0.0085, yaw=0.1, jit_yaw=0.07, jit=0.01)
    b = MB("red_dot_marker", [M["red"]])
    b.cyl((0, 0, 0.001), 0.022, 0.002, 0)
    b.done((-1.03, 2.27, z + 17 * 0.0085 + 0.0005), sim="visual")
    stack("insole_beige_a", INS_B, (-1.70, 2.18, z), 9, 0.0062, yaw=0.15)
    stack("insole_beige_b", INS_B, (-1.06, 2.02, z), 7, 0.0062, yaw=-0.2)
    stack("insole_beige_c", INS_B, (-0.99, 1.86, z), 4, 0.0062, yaw=0.5, jit_yaw=0.2)
    stack("insole_dark_a", INS_D, (-1.42, 1.93, zc), 5, 0.0052, yaw=0.3, jit_yaw=0.25, jit=0.02)
    stack("insole_dark_b", INS_D, (-1.55, 1.86, zc), 3, 0.0052, yaw=-0.3, jit_yaw=0.25, jit=0.02)
    stack("insole_beige_near_a", INS_B, (-1.04, 1.13, z), 8, 0.0062, yaw=0.05)
    stack("insole_beige_near_b", INS_B, (-1.02, 0.96, z), 3, 0.0062, yaw=0.08)
    stack("insole_beige_near_c", INS_B, (-1.10, 0.62, z), 12, 0.0062, yaw=-0.1)
    # heap of printed white insoles: dropped with rigid-body physics later
    heap = []
    for i in range(48):
        t = i / 47
        px = -1.42 + 0.30 * t + R(-.03, .03)
        py = 1.48 + 0.30 * t + 0.08 * sin(t * 5) + R(-.04, .04)
        heap.append(inst(uname("insole_white_heap"), INS_W, (px, py, zc + 0.03 + 0.011 * i),
                         (R(-0.25, 0.25), R(-0.25, 0.25), 0.9 + R(-0.6, 0.6)), group="insole_white_heap"))
    for (x, y, a) in ((-1.42, 1.36, 0.1), (-0.93, 1.43, 0.25), (-1.08, 1.30, -0.4), (-0.95, 0.80, 0.4)):
        inst(uname("insole_white_loose"), INS_W, (x, y, zc + 0.001), (0, 0, a))

    for i, (x, y) in enumerate(((-1.13, 1.27), (-1.66, 1.48))):
        tin("ink_tin_%d" % i, (x, y, zc), 0.062, 0.125, M["can_black"], M["label"], ink=M["ink"])
    bottle("bottle_milky", (-1.29, 1.33, zc), 0.036, 0.225, M["milky"], M["white_plastic"])
    bottle("bottle_water", (-1.30, 2.12, z), 0.034, 0.24, M["clear"], M["cap_blue"])
    screen_frame("screen_table_a", (-1.66, 1.10, zc + 0.018), (0, 0, 0.3), 0.55, 0.7)
    screen_frame("screen_table_b", (-1.95, 1.75, zc + 0.018), (0, 0, -0.2), 0.4, 0.5)
    squeegee("squeegee_a", (-1.85, 0.35, z), 0.4)
    squeegee("squeegee_b", (-1.25, 0.20, z), -0.1, 0.25)
    place("pliers", "pliers_table", (-1.45, 0.45, z + 0.009), rot=(radians(90), 0, 0.7))
    place("measuring_tape_01", "measuring_tape_table", (-1.62, 0.15, z), 0.3)
    inst("rag_table", L.crumple_mesh("rag_mesh", M["rag"], seed=3), (-1.95, 0.0, z), (0, 0, 0.4))
    inst("rag_table_2", L.crumple_mesh("rag_mesh_2", M["rag"], 0.22, 0.2, seed=8), (-1.15, -0.25, z), (0, 0, 1.4))

    # ---- side table against the left wall
    T2 = 0.86
    table("side_table", -2.18, -1.58, 2.62, 3.27, T2, M["spatter"], leg=0.06)
    for k, (x, y) in enumerate(((-1.93, 2.80), (-1.80, 2.95))):
        stack("insole_white_stack_%d" % k, INS_W, (x, y, T2), 30, 0.0042, yaw=0.2, jit_yaw=0.35, jit=0.008)
    screen_frame("screen_lean_a", (-2.06, 3.02, T2 + 0.36), Euler((radians(78), 0, radians(90))), 0.55, 0.72, M["teal_mesh"])
    screen_frame("screen_lean_b", (-2.00, 3.10, T2 + 0.33), Euler((radians(74), 0, radians(90))), 0.5, 0.66, M["dark_mesh"])
    tr = MB("teal_tray", [M["teal_mesh"]])
    tr.box((0, 0, 0.02), (0.22, 0.3, 0.04))
    tr.done((-1.72, 3.12, T2), sim="dynamic", bevel=0.003)
    place("spray_paint_bottles", "spray_paints_side_table", (-1.68, 2.72, T2), 1.2)

    # ---- middle table: cardboard top, black blanks with red dots
    T3 = 0.90
    table("mid_table", -1.62, -0.80, 3.5, 4.9, T3, M["cardboard"], leg=0.05, leg_mat=M["steel_dark"], shelf=0.35)
    k = 0
    for i in range(3):
        for j in range(5):
            if random.random() < 0.12:
                continue
            x = -1.42 + i * 0.25 + R(-.015, .015)
            y = 3.68 + j * 0.25 + R(-.015, .015)
            n = random.choice([1, 1, 2, 3])
            for m in range(n):
                b = MB(uname("cut_blank"), [M["foam_black"], M["red"]])
                b.box((0, 0, 0.003), (0.21, 0.13, 0.006), 0)
                if m == n - 1:
                    b.cyl((R(-.03, .03), 0, 0.0065), 0.02, 0.001, 1)
                b.done((x, y, T3 + m * 0.0062), (0, 0, R(-.12, .12)), sim="dynamic", group="cut_blanks_%d" % k)
            k += 1
    stack("foam_stack_mid", SHEET_S, (-1.02, 3.62, T3), 12, 0.0085, yaw=1.57, jit_yaw=0.05)
    # lower shelf of the mid table
    for i in range(3):
        place("cardboard_box_01", uname("box_mid_shelf"), (-1.42 + i * 0.29, 4.2, 0.35), 1.57 + R(-.1, .1), 0.62, decimate=0.1)

    # ---- tin table near the pilaster
    T4 = 1.02
    table("tin_table", -2.17, -1.62, 4.2, 4.84, T4, M["wood"], leg=0.05, shelf=0.5)
    spots = [(-2.08 + 0.1 * (i % 5) + R(-.01, .01), 4.28 + 0.12 * (i // 5) + R(-.01, .01)) for i in range(20)]
    random.shuffle(spots)
    for i, (x, y) in enumerate(spots[:14]):
        if i % 3 == 0:
            place("cleaner_tin_01", uname("paint_tin"), (x, y, T4), R(0, 6.28), R(0.85, 1.0), decimate=0.3)
        else:
            tin(uname("paint_tin"), (x, y, T4), R(0.038, 0.046), R(0.08, 0.12), M["tin"], random.choice(M["tin_labels"]), M["tin"])
    for i in range(5):
        tin(uname("paint_tin"), (-2.05 + i * 0.09, 4.45 + R(-.05, .05), 0.5), 0.042, 0.11, M["tin"], random.choice(M["tin_labels"]), M["tin"])
    place("leather_cleaner_can", "can_tin_table", (-1.70, 4.32, T4), 0.4)
    bottle("bottle_tin_table", (-1.74, 4.75, T4), 0.04, 0.19, M["white_plastic"], M["red"])

    # under-table clutter (kept under the table so the aisle stays clear)
    b = MB("bucket", [M["bucket"]])
    b.cyl((0, 0, 0.19), 0.15, 0.38, 0, seg=32, r2=0.20, caps=False)
    b.cyl((0, 0, 0.006), 0.15, 0.01, 0, seg=32)
    b.cyl((0, 0, 0.378), 0.203, 0.012, 0, seg=32, caps=False)
    b.done((-1.12, 1.92, 0), sim="dynamic")
    place("multi_cleaner_5_litre", "jerrycan_blue", (-1.08, 2.36, 0), 1.6)
    place("cardboard_box_01", "box_under_table_1", (-1.55, 1.3, 0), 0.1, 0.8, decimate=0.1)
    place("cardboard_box_01", "box_under_table_2", (-1.65, 0.4, 0), 1.4, 0.9, decimate=0.1)
    sack("sack_under_1", (-1.15, 1.0, 0), 0.40, 0.36, 0.55, 0.3, (0.05, 0.1), seed=31, mat=M["sack2"])
    sack("sack_under_2", (-1.25, 0.2, 0), 0.45, 0.40, 0.6, 1.1, (0, 0.1), seed=32, mat=M["sack2"])
    sack("sack_under_3", (-1.2, 3.55, 0), 0.45, 0.40, 0.55, 0.5, (-0.1, 0.05), seed=33)
    sack("sack_under_4", (-1.2, 4.4, 0), 0.40, 0.36, 0.30, 2.0, (0.0, 0.0), seed=34, neck=False)
    return heap


# ====================================================================== rack of footwear
def build_rack():
    x0, x1, y0, y1, zt = -1.5, -0.22, 5.02, 5.62, 2.26
    r = MB("drying_rack", [M["galv"], M["black_rubber"]])
    for x in (x0, x1):
        for y in (y0, y1):
            r.box((x, y, (zt + 0.1) / 2 + 0.05), (0.035, 0.035, zt - 0.1), 0)
            r.cyl((x, y, 0.05), 0.05, 0.03, 1, rot=(0, pi / 2, 0))
            r.box((x, y, 0.09), (0.05, 0.05, 0.02), 0)
    levels = [0.22 + i * 0.185 for i in range(12)]
    for z in levels:
        for y in (y0, y1):
            r.box(((x0 + x1) / 2, y, z), (x1 - x0, 0.018, 0.018), 0)
        for x in (x0, x1):
            r.box((x, (y0 + y1) / 2, z), (0.018, y1 - y0, 0.018), 0)
        for k in range(1, 26):
            r.box((x0 + (x1 - x0) * k / 26, (y0 + y1) / 2, z), (0.007, y1 - y0, 0.007), 0)
        r.box(((x0 + x1) / 2, (y0 + y1) / 2, z - 0.004), (x1 - x0, 0.006, 0.006), 0)
    r.box((x0, (y0 + y1) / 2, zt), (0.02, y1 - y0, 0.02), 0)
    r.box((x1, (y0 + y1) / 2, zt), (0.02, y1 - y0, 0.02), 0)
    r.box(((x0 + x1) / 2, y1 + 0.02, 1.2), (0.02, 0.02, 2.0), 0, rot=(0, 0.55, 0))
    r.done()
    plan = {0: [0, 3], 1: [0, 0], 2: [3, 0], 3: [1, 0, 2], 4: [0, 1], 5: [1, 2, 0], 6: [0, 1, 0], 7: [2, 2, 3], 8: [2, 2]}
    for li, kinds in plan.items():
        z = levels[li] + 0.0075
        x = x0 + 0.12 + R(0, 0.1)
        while x < x1 - 0.12:
            k = random.choice(kinds)
            yaw = random.choice([0, pi]) + R(-0.2, 0.2) if random.random() < 0.6 else pi / 2 + R(-.15, .15)
            along = abs(sin(yaw)) < 0.5
            if random.random() < 0.82:
                for dy in ((-0.13, 0.0, 0.13) if along else (0.0,)):
                    if random.random() < 0.75:
                        inst(uname("shoe"), SHOES[k], (x, 5.32 + dy + R(-.015, .015), z), (0, 0, yaw + R(-.08, .08)))
            x += R(0.24, 0.3) if along else R(0.11, 0.13)


# ====================================================================== presses
def c_frame_profile(x_col0, x_col1, x_tip, z0, z_top, arm_h, fillet=0.07, n=6):
    """C-frame outline in (x, z): column [x_col0,x_col1] rising from z0, arm reaching to x_tip (x_tip < x_col0)"""
    pts = [(x_col1, z0), (x_col1, z_top - 0.03), (x_col1 - 0.03, z_top), (x_tip + 0.04, z_top), (x_tip, z_top - 0.04),
           (x_tip, z_top - arm_h)]
    cx, cz = x_col0 - fillet, z_top - arm_h - fillet
    for i in range(n + 1):
        a = pi / 2 - (pi / 2) * i / n
        pts.append((cx + fillet * cos(a), cz + fillet * sin(a)))
    pts.append((x_col0, z0))
    return pts


def machine(name, x0, y0, W=0.95, D=0.8, Hc=1.0, head=1.0, seed=0):
    random.seed(100 + seed)
    cx, cy = W / 2, D / 2
    # ---- cabinet
    b = MB(name + "_cabinet", [M["purple"], M["purple_dark"], M["steel"], M["steel_dark"], M["label"], M["red"], M["yellow"], M["black_rubber"]])
    p = 0.04
    for x in (p / 2, W - p / 2):
        for y in (p / 2, D - p / 2):
            b.box((x, y, (Hc + 0.06) / 2), (p, p, Hc - 0.06), 0)
    for z in (0.06 + p / 2, Hc - p / 2):
        for y in (p / 2, D - p / 2):
            b.box((cx, y, z), (W, p, p), 0)
        for x in (p / 2, W - p / 2):
            b.box((x, cy, z), (p, D, p), 0)
    b.bx((0.012, 0.012, 0.08), (W - 0.012, D - 0.012, Hc - 0.02), 1)     # dark carcass behind panels
    inset = 0.006
    # door panels on aisle face (x=0) and camera face (y=0) + rear/side panels
    for (a0, a1) in ((p, cy - 0.004), (cy + 0.004, D - p)):
        b.bx((inset, a0, 0.06 + p), (inset + 0.012, a1, Hc - p), 0)
        b.bx((W - inset - 0.012, a0, 0.06 + p), (W - inset, a1, Hc - p), 0)
    for (a0, a1) in ((p, cx - 0.004), (cx + 0.004, W - p)):
        b.bx((a0, inset, 0.06 + p), (a1, inset + 0.012, Hc - p), 0)
        b.bx((a0, D - inset - 0.012, 0.06 + p), (a1, D - inset, Hc - p), 0)
    # louvres pressed into the lower panels
    for row in range(7):
        z = 0.2 + row * 0.042
        for c_ in (0.28, 0.72):
            b.box((inset - 0.002, D * c_, z), (0.01, 0.16, 0.012), 1, rot=(0, 0.6, 0))
            b.box((W * c_, inset - 0.002, z), (0.18, 0.01, 0.012), 1, rot=(-0.6, 0, 0))
            b.box((W * c_, D - inset + 0.002, z), (0.18, 0.01, 0.012), 1, rot=(0.6, 0, 0))
    # hinges, handles, nameplate, warning label, oil sight glass
    for z in (0.25, Hc - 0.2):
        b.cyl((0.012, p + 0.02, z), 0.008, 0.06, 3, seg=10)
        b.cyl((p + 0.02, 0.012, z), 0.008, 0.06, 3, seg=10)
    b.box((0.0, cy - 0.04, 0.62), (0.02, 0.02, 0.1), 3)
    b.box((cx - 0.05, 0.0, 0.62), (0.02, 0.02, 0.1), 3)
    b.box((W * 0.22, 0.001, 0.78), (0.11, 0.004, 0.15), 4)
    b.box((W * 0.22, -0.001, 0.82), (0.08, 0.004, 0.025), 5)
    b.box((0.001, D * 0.3, 0.78), (0.004, 0.09, 0.13), 4)
    b.box((W * 0.75, 0.001, 0.80), (0.08, 0.004, 0.07), 6, rot=(0, 0.785, 0))
    b.cyl((0.0, D * 0.75, 0.45), 0.02, 0.012, 2, rot=(0, pi / 2, 0))
    for x in (0.06, W - 0.06):
        for y in (0.06, D - 0.06):
            b.cyl((x, y, 0.03), 0.03, 0.06, 7, seg=12)
    ob_cab = b.done((x0, y0, 0), bevel=0.004)
    # ---- steel bed + PE cutting board
    zt = Hc + 0.035
    b = MB(name + "_bed", [M["steel"], M["pe_board"]])
    b.bx((-0.02, -0.02, Hc), (W + 0.02, D + 0.02, zt))
    if head:
        b.bx((0.05, 0.08, zt), (W * 0.62 - 0.05, D - 0.08, zt + 0.025), 1)
    b.done((x0, y0, 0), bevel=0.003)
    if head:
        hx = W * 0.72                    # column centre x
        rx = W * 0.30                    # ram centre x
        Hf = 0.62 * head                 # frame height above bed
        ch = zt + Hf
        prof = c_frame_profile(hx - 0.11, hx + 0.13, rx - 0.17, zt, ch, 0.24)
        b = MB(name + "_frame", [M["purple"], M["steel_dark"], M["red"], M["green"], M["yellow"], M["gauge"], M["black_rubber"], M["glass"]])
        b.prism(prof, cy - 0.11, cy + 0.11, 0)
        b.bx((hx - 0.2, cy - 0.21, zt), (hx + 0.22, cy + 0.21, zt + 0.07), 0)       # foot flange
        for sx in (-0.16, 0.18):
            for sy in (-0.17, 0.17):
                b.cyl((hx + sx, cy + sy, zt + 0.078), 0.012, 0.016, 1, seg=6)
        b.bx((hx - 0.08, cy + 0.11, zt + 0.12), (hx + 0.1, cy + 0.115, ch - 0.06), 1)  # side cover plate
        # control box on the arm's camera face
        cbx, cbz = (rx + hx) / 2 + 0.02, ch - 0.12
        b.bx((cbx - 0.11, cy - 0.17, cbz - 0.08), (cbx + 0.11, cy - 0.11, cbz + 0.08), 0)
        b.cyl((cbx - 0.06, cy - 0.175, cbz + 0.03), 0.016, 0.014, 3, rot=(pi / 2, 0, 0))
        b.cyl((cbx - 0.06, cy - 0.175, cbz - 0.03), 0.016, 0.014, 2, rot=(pi / 2, 0, 0))
        b.cyl((cbx + 0.045, cy - 0.176, cbz), 0.038, 0.012, 1, rot=(pi / 2, 0, 0))           # gauge bezel
        b.cyl((cbx + 0.045, cy - 0.183, cbz), 0.033, 0.002, 5, rot=(pi / 2, 0, 0))           # dial
        b.box((cbx + 0.045 + 0.012, cy - 0.185, cbz + 0.008), (0.026, 0.002, 0.003), 6, rot=(0, 0.6, 0))
        # e-stop on the column front
        b.cyl((hx, cy - 0.115, ch - 0.3), 0.035, 0.008, 4, rot=(pi / 2, 0, 0))
        b.cyl((hx, cy - 0.13, ch - 0.3), 0.012, 0.025, 1, rot=(pi / 2, 0, 0))
        b.sphere((hx, cy - 0.145, ch - 0.3), 0.026, 2, scale=(1, 0.5, 1))
        b.done((x0, y0, 0), bevel=0.004)
        # ---- hydraulic cylinder, ram, platen, motor
        b = MB(name + "_hydraulics", [M["steel_dark"], M["chrome"], M["steel"], M["black_rubber"], M["purple"]])
        b.cyl((rx, cy, ch + 0.13), 0.072, 0.22, 0, seg=28)
        for zz in (ch + 0.015, ch + 0.245):
            b.cyl((rx, cy, zz), 0.092, 0.03, 0, seg=28)
        for k in range(6):
            a = k * pi / 3 + pi / 6
            b.cyl((rx + 0.08 * cos(a), cy + 0.08 * sin(a), ch + 0.13), 0.007, 0.26, 2, seg=8)
            b.cyl((rx + 0.08 * cos(a), cy + 0.08 * sin(a), ch + 0.265), 0.011, 0.012, 2, seg=6)
        for k, zz in enumerate((ch + 0.06, ch + 0.2)):
            b.cyl((rx + 0.075, cy, zz), 0.016, 0.04, 2, rot=(0, pi / 2, 0), seg=10)
        ram_bot = zt + 0.15
        b.cyl((rx, cy, (ch - 0.24 + ram_bot) / 2), 0.034, ch - 0.24 - ram_bot, 1, seg=24)
        b.cyl((rx, cy, ch - 0.25), 0.05, 0.02, 2, seg=24)
        for sy in (-0.075, 0.075):
            b.cyl((rx, cy + sy, (ch - 0.24 + ram_bot) / 2 + 0.02), 0.011, ch - 0.24 - ram_bot, 1, seg=10)
        b.box((rx, cy, ram_bot - 0.015), (0.30, 0.26, 0.03), 2)
        b.box((rx, cy, ram_bot - 0.035), (0.28, 0.24, 0.012), 3)
        # motor on the back of the column, finned
        mx, mz = hx + 0.13 + 0.11, ch - 0.15
        b.cyl((mx, cy, mz), 0.095, 0.26, 0, rot=(pi / 2, 0, 0), seg=28)
        for k in range(9):
            b.cyl((mx, cy - 0.11 + k * 0.0275, mz), 0.103, 0.008, 0, rot=(pi / 2, 0, 0), seg=28, caps=False)
        b.cyl((mx, cy - 0.14, mz), 0.06, 0.03, 0, rot=(pi / 2, 0, 0), seg=20)
        b.box((mx, cy + 0.02, mz + 0.105), (0.09, 0.09, 0.05), 4)
        b.box((mx - 0.06, cy, mz - 0.05), (0.06, 0.2, 0.12), 0)
        b.done((x0, y0, 0), bevel=0.002)
        # hoses: cylinder ports -> loop -> down the back of the column into the cabinet
        X, Y = x0, y0
        for k, (zz, off) in enumerate(((ch + 0.06, -0.035), (ch + 0.2, 0.035))):
            tube("%s_hose_%d" % (name, k),
                 [(X + rx + 0.1, Y + cy + off * 0.3, zz), (X + rx + 0.2, Y + cy + off, zz + 0.12 + 0.05 * k),
                  (X + hx, Y + cy + off * 1.5, ch + 0.38 + 0.06 * k), (X + hx + 0.32, Y + cy + off * 2.0, ch + 0.15),
                  (X + hx + 0.30, Y + cy + off * 2.0, zt + 0.35), (X + hx + 0.24, Y + cy + off * 1.4, zt + 0.08)],
                 0.012, M["hose"])
            for (px, pz) in ((X + rx + 0.105, zz), (X + hx + 0.24, zt + 0.08)):
                fit = MB("%s_hose_fitting_%d_%d" % (name, k, int(pz * 100)), [M["steel"]])
                fit.cyl((0, 0, 0), 0.016, 0.035, 0, rot=(0, pi / 2, 0) if pz > zt + 0.1 else (0, 0, 0), seg=10)
                fit.done((px, Y + cy + off * (0.3 if pz > zt + 0.1 else 1.4), pz), sim="visual")
        tube("%s_cable" % name, [(X + hx + 0.24, Y + cy + 0.12, ch - 0.05), (X + hx + 0.6, Y + cy + 0.25, ch + 0.2),
                                 (XR - 0.05, Y + cy + 0.3, ch + 0.15), (XR - 0.04, Y + cy + 0.3, 2.6)], 0.008, M["cable"])
        # two-hand buttons on the cabinet top front corners
        b = MB(name + "_twohand", [M["yellow"], M["black_rubber"], M["green"]])
        for sx in (0.06, W - 0.30):
            b.box((sx + 0.05, 0.03, zt + 0.03), (0.08, 0.05, 0.06), 0)
            b.sphere((sx + 0.05, 0.03, zt + 0.07), 0.02, 2, scale=(1, 1, 0.5))
        b.done((x0, y0, 0), bevel=0.003)
    # ---- clutter on top: cutting dies, offcuts, steel blocks (dynamic)
    top_z = zt + (0.025 if head else 0.0)
    for i in range(10 if head else 14):
        x, y = R(0.08, W * (0.55 if head else 0.9)), R(0.1, D - 0.1)
        if head and abs(x - W * 0.30) < 0.2 and abs(y - cy) < 0.18:
            continue
        kind = random.random()
        if kind < 0.35:
            inst(uname("cutting_die"), DIE, (x0 + x, y0 + y, top_z), (0, 0, R(0, 6.28)), (R(0.85, 1.05),) * 3)
        elif kind < 0.75:
            bb = MB(uname("offcut"), [M["cardboard"] if random.random() < 0.6 else M["insole_beige"]])
            bb.box((0, 0, 0.002), (R(.14, .3), R(.06, .12), 0.004))
            bb.done((x0 + x, y0 + y, top_z), (0, 0, R(0, 3)), sim="dynamic")
        else:
            bb = MB(uname("steel_block"), [M["steel_dark"]])
            bb.box((0, 0, 0.025), (R(.06, .12), R(.06, .1), 0.05))
            bb.done((x0 + x, y0 + y, top_z), (0, 0, R(0, 3)), sim="dynamic", bevel=0.003)
    random.seed(7 + seed)


def build_right_side():
    machine("press_1", 0.78, 1.95, head=1.0, seed=1)
    machine("press_2", 0.80, 3.45, W=0.9, head=0.85, seed=2)
    machine("press_3", 0.82, 4.85, W=0.9, Hc=0.98, head=0.0, seed=3)
    for i, (p0, p1, hh) in enumerate((((1.25, 1.0), (1.95, 1.65), 0.66), ((0.9, 2.95), (1.4, 3.35), 0.55))):
        b = MB("bench_%d" % i, [M["wood"], M["steel_dark"]])
        b.bx((p0[0], p0[1], hh - 0.04), (p1[0], p1[1], hh), 0)
        for x in (p0[0] + 0.03, p1[0] - 0.03):
            for y in (p0[1] + 0.03, p1[1] - 0.03):
                b.box((x, y, (hh - 0.04) / 2), (0.04, 0.04, hh - 0.04), 1)
        b.bx((p0[0] + 0.02, p0[1] + 0.02, 0.12), (p1[0] - 0.02, p1[1] - 0.02, 0.14), 0)
        b.done(bevel=0.003)
        for k in range(4):
            if random.random() < 0.5:
                inst(uname("cutting_die"), DIE, (R(p0[0] + 0.12, p1[0] - 0.12), R(p0[1] + 0.1, p1[1] - 0.1), hh), (0, 0, R(0, 6.28)))
            else:
                bb = MB(uname("steel_plate"), [M["steel_dark"]])
                bb.box((0, 0, 0.012), (R(.1, .2), R(.06, .12), 0.024))
                bb.done((R(p0[0] + 0.1, p1[0] - 0.1), R(p0[1] + 0.1, p1[1] - 0.1), hh), (0, 0, R(0, 3)), sim="dynamic", bevel=0.002)
    place("metal_stool_01", "stool_press_2", (0.55, 3.0, 0), 0.4, 0.75, sim="dynamic", decimate=0.45)

    # sacks along the aisle; left edges stay at x >= 0.05 so the aisle is >= 0.85 m wide
    row = [  # x, y, w, d, h, yaw, lean(x,y), mat
        (0.36, 1.55, 0.50, 0.44, 0.62, 0.2, (0.0, 0.05)),
        (0.36, 2.05, 0.50, 0.44, 0.74, 1.0, (0.05, 0.10)),
        (0.40, 2.55, 0.52, 0.46, 0.80, 0.4, (0.0, 0.08)),
        (0.36, 3.55, 0.50, 0.46, 0.84, 0.9, (0.0, 0.10)),
        (0.38, 4.05, 0.48, 0.42, 0.72, 0.1, (0.1, 0.08)),
        (0.40, 4.55, 0.50, 0.45, 0.82, 1.4, (0.0, 0.10)),
        (0.36, 5.05, 0.50, 0.45, 0.90, 2.4, (-0.05, 0.08)),
        (0.62, 2.95, 0.44, 0.40, 0.60, 0.6, (0.0, 0.06)),
        (0.30, 5.55, 0.46, 0.42, 0.9, 1.9, (0.0, 0.05)),
    ]
    for i, (x, y, w, d, h, yaw, lean) in enumerate(row):
        sack("sack_%02d" % i, (x, y, 0), w, d, h, yaw, lean, seed=i, mat=M["sack"] if i % 3 else M["sack2"])
    sack("sack_open", (0.40, 3.05, 0), 0.5, 0.44, 0.70, 0.3, (0, 0.05), seed=21, open_top=True, mat=M["sack2"])
    for i in range(7):
        b = MB(uname("offcut_in_sack"), [M["foam_black"]])
        b.box((0, 0, 0.004), (R(.12, .25), R(.06, .14), 0.008))
        b.done((0.40 + R(-.12, .12), 3.05 + R(-.1, .1), 0.55 + i * 0.012), (R(-.4, .4), R(-.4, .4), R(0, 3)), sim="dynamic")
    inst("insole_in_sack", INS_B, (0.42, 3.02, 0.64), (0.3, 0.15, 0.4))
    # mustard drum with a black bag stuffed in
    dr = MB("drum", [M["drum"]])
    dr.cyl((0, 0, 0.3), 0.17, 0.6, 0, seg=32)
    for zz in (0.15, 0.45):
        dr.cyl((0, 0, zz), 0.175, 0.02, 0, seg=32, caps=False)
    dr.cyl((0, 0, 0.6), 0.178, 0.02, 0, seg=32, caps=False)
    dr.done((0.62, 3.95, 0), bevel=0.002)
    place("trashbag", "black_bag_in_drum", (0.62, 3.95, 0.48), 0.7, 0.62)

    # back: table with wrapped fabric rolls and bundles
    table("roll_table", -0.12, 0.72, 5.72, 6.3, 0.95, M["wood"], leg=0.05)
    for i, (c, r_, ln, rot) in enumerate((((0.28, 5.98, 0.95 + 0.19), 0.19, 0.78, (0, pi / 2, 0.15)),
                                          ((0.22, 6.08, 0.95 + 0.55), 0.17, 0.7, (0, pi / 2, -0.2)),
                                          ((-0.02, 5.86, 0.95 + 0.13), 0.13, 0.4, (pi / 2, 0, 0.3)))):
        b = MB("fabric_roll_%d" % i, [M["wrap"], M["foam_grey"]])
        b.cyl((0, 0, 0), r_, ln, 0, seg=32)
        b.cyl((0, 0, 0), 0.03, ln + 0.02, 1, seg=12)
        b.done(c, rot, sim="dynamic")
    sack("bundle_a", (-0.05, 6.02, 1.20), 0.5, 0.45, 0.5, 0.4, (0.1, 0), seed=41, neck=False, mat=M["wrap"], sim="dynamic")
    sack("bundle_b", (1.0, 5.95, 0.0), 0.72, 0.62, 0.92, 0.9, (0, 0), seed=42, neck=False, mat=M["wrap"])
    sack("bundle_c", (0.5, 5.50, 0.0), 0.46, 0.42, 0.78, 0.2, (0.05, 0.05), seed=43)
    sack("bundle_d", (-0.1, 5.95, 0.0), 0.46, 0.42, 0.72, 1.2, (0, 0.05), seed=44, mat=M["sack2"])

    table("back_table", 1.25, 2.15, 5.85, 6.35, 0.95, M["wood"], leg=0.05)
    b = MB("amplifier_box", [M["steel_dark"], M["label"]])
    b.box((0, 0, 0.14), (0.42, 0.3, 0.28), 0)
    b.box((0, -0.151, 0.14), (0.3, 0.002, 0.08), 1)
    b.done((1.45, 6.1, 0.95), bevel=0.003)
    b = MB("helmet", [M["black_rubber"]])
    b.sphere((0, 0, 0), 0.13, 0, scale=(1.2, 1, 0.75))
    b.done((1.48, 6.1, 1.23 + 0.005), sim="dynamic")
    sack("bag_blue", (1.95, 6.15, 0.95), 0.3, 0.2, 0.45, 0.2, (0, 0.1), seed=55, neck=False, mat=M["bag_blue"], sim="dynamic")
    b = MB("papers_back_table", [M["label"]])
    b.box((0, 0, 0.003), (0.35, 0.25, 0.006))
    b.done((1.85, 5.98, 0.95), (0, 0, 0.2), sim="dynamic")
    b = MB("toolbox_floor", [M["steel_dark"]])
    b.box((0, 0, 0.25), (0.5, 0.4, 0.5))
    b.done((1.6, 5.4, 0), bevel=0.004)
    tube("blue_cable_1", [(1.6, 5.95, 1.0), (1.8, 5.9, 1.12), (2.0, 6.0, 1.3), (2.1, 6.1, 1.0), (1.9, 5.88, 0.98)], 0.007, M["cable_blue"])


# ====================================================================== front zone + side room
def build_front_and_side():
    # front-left corner: metal rack with boxes, crates
    place("worn_metal_rack", "rack_bay", (BX0 + 0.32, 1.9, 0), pi / 2, 1.0, sim="static")
    for i, (z, n) in enumerate(((0.0, 2), (0.43, 2), (0.92, 1), (1.41, 2))):
        for k in range(n):
            place("cardboard_box_01", uname("box_rack"), (BX0 + 0.32, 1.9 - 0.22 + k * 0.44 + (0.22 if n == 1 else 0), z + 0.002), R(-.05, .05), 0.62 if n == 2 else 0.8, decimate=0.1)
    for i in range(3):
        place("plastic_crate_01", uname("crate_front"), (-1.08 + R(-.01, .01), YF + 0.28, i * 0.264), 1.57, sim="dynamic", decimate=0.15)
    place("plastic_broom", "broom", (0.92, YF + 0.29, 0.0), pi, sim="dynamic", decimate=0.3)
    place("metal_stool_01", "stool_front", (BX0 + 0.45, 0.95, 0), 0.6, 0.75)
    packing_table()
    # front-right: stacked boxes, sack
    for i, (x, y, z) in enumerate(((1.75, -1.4, 0), (1.75, -0.9, 0), (1.75, -1.15, 0.33))):
        place("cardboard_box_01", uname("box_front_right"), (x, y, z), 1.57 + R(-.08, .08), 0.85, decimate=0.1)
    sack("sack_front", (1.2, -0.3, 0), 0.5, 0.44, 0.8, 0.5, (0, 0.05), seed=61, mat=M["sack2"])

    # side room: rack with boxes and tins, small table, trash bag, warm bulb
    place("worn_metal_rack", "rack_side_room", (-4.15, 3.6, 0), radians(90), 1.0, sim="static")
    for i, z in enumerate((0.0, 0.43, 0.92, 1.41)):
        for k in range(2):
            if random.random() < 0.8:
                place("cardboard_box_01", uname("box_side"), (-4.15, 3.37 + k * 0.46, z + 0.002), R(-.1, .1), 0.62, decimate=0.1)
    for k in range(3):
        place("oil_tin", uname("oil_tin_side"), (-3.7 + k * 0.14, 4.6, 0.75), R(-.2, .2), decimate=0.4)
    table("side_room_table", -3.95, -3.25, 4.45, 4.75, 0.75, M["wood"], leg=0.04)
    place("trashbag", "trash_bag_side_room", (-3.0, 3.0, 0), 1.0)
    sack("sack_side_1", (-2.9, 4.45, 0), 0.5, 0.44, 0.85, 0.2, (0, 0.05), seed=71)
    sack("sack_side_2", (-3.5, 3.1, 0), 0.5, 0.44, 0.8, 1.2, (0.05, 0), seed=72, mat=M["sack2"])
    b = MB("light_bulb_side_room", [M["white_plastic"], M["bulb_warm"]])
    b.cyl((-3.4, 3.8, 2.47), 0.019, 0.055, 0, seg=12)
    b.sphere((-3.4, 3.8, 2.40), 0.045, 1, scale=(1, 1, 1.15))
    b.done(sim="visual")
    tube("light_bulb_side_room_cord", [(-3.4, 3.8, 2.5), (-3.4, 3.8, 2.6)], 0.003, M["cable"], bezier=False)


_pending_joins = []      # (object, mesh, local matrix): joined after modifiers are applied in finalize()


def join_mesh(ob, me, mx):
    """append mesh `me` (transformed by local matrix mx) into object ob, merging material slots"""
    import bmesh as _bm
    slot = {}
    for m in me.materials:
        if m.name not in [x.name for x in ob.data.materials if x]:
            ob.data.materials.append(m)
        slot[m.name] = [x.name for x in ob.data.materials].index(m.name)
    bm = _bm.new()
    bm.from_mesh(ob.data)
    tmp = me.copy()
    tmp.transform(mx)
    remap = [slot[m.name] for m in me.materials]
    for p in tmp.polygons:
        p.material_index = remap[p.material_index]
    bm.from_mesh(tmp)
    bm.to_mesh(ob.data)
    bm.free()
    bpy.data.meshes.remove(tmp)
    bpy.data.meshes.remove(me)


# ====================================================================== packing table (robot work cell)
def packing_table():
    """worn packing bench against the front wall. Top surface z=0.85, footprint x -0.70..0.50, y -1.85..-1.35.
    Robot side is the +y long edge. Top left EMPTY for packing items added later."""
    x0, x1, y0, y1, ztop = -0.70, 0.50, -1.85, -1.35, 0.85
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hd = (x1 - x0) / 2, (y1 - y0) / 2
    if "v2_frame" not in M:
        P2.make_materials(M)
    b = MB("packing_table", [M["v2_ply"], M["v2_frame"], M["black_rubber"]])
    t, tub = 0.025, 0.04
    za0, za1 = ztop - t - tub, ztop - t                                             # apron frame under the top
    lx, ly = hw - 0.03 - tub / 2, hd - 0.03 - tub / 2
    for y in (-ly, ly):
        b.box((0, y, (za0 + za1) / 2), (2 * lx + tub, tub, tub), 1)
    for x in (-lx, lx, 0.0):
        b.box((x, 0, (za0 + za1) / 2), (tub, 2 * ly + tub, tub), 1)
    for x in (-lx, lx):                                                             # legs + levelling feet
        for y in (-ly, ly):
            b.box((x, y, (0.03 + za0) / 2), (tub, tub, za0 - 0.03), 1)
            b.cyl((x, y, 0.015), 0.022, 0.03, 2, seg=16)
            b.cyl((x, y, 0.035), 0.006, 0.02, 1, seg=8)
    zs0, zs1 = 0.18, 0.22                                                           # lower shelf frame + board
    for y in (-ly, ly):
        b.box((0, y, (zs0 + zs1) / 2), (2 * lx + tub, tub, tub), 1)
    for x in (-lx, lx):
        b.box((x, 0, (zs0 + zs1) / 2), (tub, 2 * ly + tub, tub), 1)
    b.bx((-lx - tub / 2, -ly - tub / 2, zs1), (lx + tub / 2, ly + tub / 2, zs1 + 0.018), 0)
    b.box((0, -ly, 0.5), (2 * lx, 0.02, 0.02), 1, rot=(0, math.atan2(za0 - zs1, 2 * lx) * 0.0, 0))  # rear stiffener
    tob = b.done((cx, cy, 0), sim="static", bevel=0.003, role="packing_table", top_z=ztop)
    join_mesh(tob, P2.table_top("packing_table_top_v2", 2 * hw - 0.004, 2 * hd - 0.004, t, M), Matrix.Translation((0, 0, ztop)))
    shelf_top = zs1 + 0.018
    for i in range(3):                                                              # a few flat cardboard sheets
        c = MB("packing_shelf_cardboard_%d" % i, [M["cardboard"]])
        c.box((0, 0, 0.0015), (0.95 + R(-.05, .02), 0.36 + R(-.03, .01), 0.003))
        c.done((cx + R(-.03, .03), cy + R(-.02, .02), shelf_top + i * 0.0032), (0, 0, R(-.04, .04)), sim="dynamic",
               group="packing_shelf_cardboard")


# ====================================================================== packing bay shell
def build_bay_shell():
    w = MB("wall_bay", [M["wall_bay"]])
    w.bx((BX0 - T, YF - T, 0), (BX1, YF, H))                                   # front
    w.bx((BX0 - T, BY1, 0), (BX1, BY1 + T, H))                                 # back
    wy0, wy1, wz0, wz1 = -0.6, 0.6, 1.0, 2.3                                   # window in the left bay wall
    w.bx((BX0 - T, YF, 0), (BX0, wy0, H))
    w.bx((BX0 - T, wy1, 0), (BX0, BY1, H))
    w.bx((BX0 - T, wy0, 0), (BX0, wy1, wz0))
    w.bx((BX0 - T, wy0, wz1), (BX0, wy1, H))
    w.done()
    f = MB("floor_bay", [M["floor"]])
    f.bx((BX0, YF, -0.1), (BX1, BY1, 0))
    f.done()
    c = MB("ceiling_bay", [M["ceiling"]])
    c.bx((BX0 - T, YF - T, H), (BX1 + 0.01, BY1 + T, H + 0.15))
    c.done()
    lt = MB("lintel_bay_opening", [M["wood_dark"]])
    lt.bx((XL - T - 0.01, BAY_OPEN[0], 2.18), (XL + 0.01, BAY_OPEN[1], 2.22))
    lt.done(bevel=0.003)
    fr = MB("window_bay_frame", [M["frame_paint"]])
    x = BX0 - 0.10
    for z in (wz0 + 0.025, (wz0 + wz1) / 2, wz1 - 0.025):
        fr.box((x, 0, z), (0.06, wy1 - wy0, 0.05))
    for y in (wy0 + 0.025, 0.0, wy1 - 0.025):
        fr.box((x, y, (wz0 + wz1) / 2), (0.06, 0.05, wz1 - wz0))
    for k in range(7):
        fr.cyl((x + 0.04, wy0 + 0.1 + k * 0.167, (wz0 + wz1) / 2), 0.008, wz1 - wz0, seg=8)
    fr.bx((BX0 - 0.02, wy0 - 0.05, wz0 - 0.04), (BX0 + 0.05, wy1 + 0.05, wz0))
    fr.done(bevel=0.003)
    pn = MB("window_bay_pane", [M["glass"]])
    pn.bx((BX0 - 0.139, wy0 + 0.01, wz0 + 0.01), (BX0 - 0.135, wy1 - 0.01, wz1 - 0.01))
    pn.done()
    ld = bpy.data.lights.new("portal_bay_window", "AREA")
    ld.shape, ld.size, ld.size_y = "RECTANGLE", wy1 - wy0, wz1 - wz0
    ld.cycles.is_portal = True
    o = bpy.data.objects.new("portal_bay_window", ld)
    o.location, o.rotation_euler = (BX0 - 0.17, 0.0, (wz0 + wz1) / 2), (0, -pi / 2, 0)
    link(o, "visual")


def build_bay_services():
    b = MB("light_tube_bay", [M["fixture"], M["tube_e"]])
    x, y, z = -4.0, 0.2, 3.36
    b.box((x, y, z + 0.025), (0.07, 1.28, 0.04), 0)
    b.cyl((x, y, z - 0.012), 0.013, 1.22, 1, rot=(pi / 2, 0, 0), seg=12)
    b.done(bevel=0.003, sim="visual")
    b = MB("light_bulb_bay", [M["white_plastic"], M["bulb_e"]])
    b.cyl((-3.1, 1.6, 2.68), 0.019, 0.055, 0, seg=12)
    b.sphere((-3.1, 1.6, 2.6), 0.048, 1, scale=(1, 1, 1.15))
    b.done(sim="visual")
    tube("light_bulb_bay_cord", [(-3.1, 1.6, 2.7), (-3.1, 1.6, H)], 0.003, M["cable"], bezier=False)
    tube("conduit_bay", [(BX0 + 0.03, YF + 0.03, 3.2), (BX1 - 0.03, YF + 0.03, 3.2)], 0.013, M["conduit"], bezier=False)
    tube("cable_bay", [(BX1 - 0.03, YF + 0.05, 3.2), (-3.0, 0.0, 3.55), (-4.0, 0.2, 3.62)], 0.005, M["cable"])
    s = MB("switchboard_bay", [M["label"]])
    s.box((BX1 - 0.03, 1.0, 1.4), (0.05, 0.22, 0.16))
    s.done(bevel=0.003)


# ====================================================================== packing assets: helpers
def sneaker_pair(colour, L_, loc, yaw=0.0, laces=False, gap=None, tilt=(0.0, 0.0), name="pair"):
    """L+R shoe objects side by side; returns [left, right]"""
    gap = gap if gap is not None else 0.085 * L_ / 0.2
    out = []
    style = "velcro" if colour == "mint" else ("laces" if laces else "slipon")
    lod = "hi" if name.startswith(("table_pile", "in_box")) else "lo"
    for side in (-1, 1):
        me = P2.sneaker2(colour, side, L_, M, style, lod)
        off = Vector((0, side * gap / 2, 0))
        off.rotate(Euler((0, 0, yaw)))
        out.append(inst(uname("sneaker_%s_%s" % (colour, "R" if side > 0 else "L")), me,
                        (loc[0] + off.x, loc[1] + off.y, loc[2]), (tilt[0], tilt[1], yaw), group=name,
                        asset="kids_sneaker", colour=colour, side="R" if side > 0 else "L", length_m=round(L_, 3)))
    return out


BOX = (0.26, 0.16, 0.09, 0.0025)                     # kids' shoe box base: L, W, H, board thickness
LID = (0.266, 0.166, 0.035, 0.0025)
_BOXMESH = {}


def shoe_box(loc, yaw=0.0, closed=False, lid_loc=None, lid_yaw=None, lid_flip=False):
    """base + separate lid (both dynamic). Lid sits on the base when closed, else at lid_loc."""
    if not _BOXMESH:
        _BOXMESH["base"], _BOXMESH["lid"] = P2.box_meshes(M, BOX, LID)
    base_me, lid_me = _BOXMESH["base"], _BOXMESH["lid"]
    n = uname("shoebox")
    b = inst(n + "_base", base_me, loc, (0, 0, yaw), asset="shoebox_base", size_m=[BOX[0], BOX[1], BOX[2]])
    if closed:
        lz = loc[2] + BOX[2] - (LID[2] - LID[3])
        l = inst(n + "_lid", lid_me, (loc[0], loc[1], lz), (0, 0, yaw), asset="shoebox_lid", size_m=[LID[0], LID[1], LID[2]])
    else:
        l = inst(n + "_lid", lid_me, lid_loc, (pi if lid_flip else 0, 0, lid_yaw if lid_yaw is not None else yaw),
                 asset="shoebox_lid", size_m=[LID[0], LID[1], LID[2]])
        if lid_flip:   # upside-down lid: rotate about its own centre, keep it resting on the support
            l.location.z += LID[2]
    return b, l


def paper_ball(loc, r=None, seed=None):
    r = r or R(0.028, 0.045)
    seed = seed if seed is not None else R(0, 100)
    me = PA.paper_ball_mesh(uname("newspaper_ball_mesh"), r, seed, M["newspaper"])
    return inst(uname("newspaper_ball"), me, loc, (0, 0, R(0, 6.28)), asset="newspaper_ball")


def flat_sheet(kind, loc, yaw, w, d, fold=0.0, crumple=0.0):
    mat = M["newspaper"] if kind == "newspaper" else M["tissue"]
    me = PA.sheet_mesh(uname(kind + "_sheet_mesh"), w, d, mat, fold, crumple, 0.0015 if kind == "newspaper" else 0.001, seed=R(0, 50))
    return inst(uname(kind + "_sheet"), me, loc, (0, 0, yaw), asset=kind + "_sheet")


def box_wall(name, x0, y_front, n_cols, heights, pitch_x, box_dims, mat, facing=+1, gap=0.004, jitter=0.003):
    """background wall of boxes seen end-on, merged into one static object (grid-aligned for the print)"""
    bL, bW, bH = box_dims            # bL along x (end width), bW depth along y, bH height
    b = MB(name, [mat])
    for i in range(n_cols):
        for k in range(heights[i % len(heights)]):
            cx = i * pitch_x + pitch_x / 2 + R(-jitter, jitter)
            cy = -facing * bW / 2 + R(-jitter, jitter)
            b.box((cx, cy, k * bH + bH / 2), (pitch_x - gap, bW, bH - 0.002))
    return b.done((x0, y_front, 0), sim="static", background_stack=True)


def carton(name, loc, yaw, dims=(0.50, 0.36, 0.34), sim="dynamic"):
    b = MB(name, [M["cardboard"], M["tape"]])
    Lx, Wy, Hz = dims
    b.box((0, 0, Hz / 2), (Lx, Wy, Hz), 0)
    b.box((0, 0, Hz + 0.0005), (Lx + 0.002, 0.05, 0.001), 1)
    for s_ in (-1, 1):
        b.box((s_ * (Lx / 2 + 0.0005), 0, Hz - 0.04), (0.001, 0.05, 0.08), 1)
    return b.done(loc, (0, 0, yaw), sim=sim, bevel=0.004, asset="carton")


def bottle_green(name, loc):
    prof = [(0.040, 0.0), (0.043, 0.004), (0.043, 0.16), (0.038, 0.19), (0.020, 0.235), (0.016, 0.245), (0.017, 0.25), (0.017, 0.27)]
    me = PA.lathe_bottle_mesh(name + "_mesh", prof, M["bottle_green"], M["cap_white"], 0.246)
    return inst(name, me, loc, (0, 0, R(0, 6)), asset="bottle")


def jug_orange(name, loc):
    prof = [(0.06, 0.0), (0.065, 0.005), (0.065, 0.18), (0.055, 0.21), (0.022, 0.25), (0.018, 0.26), (0.02, 0.265), (0.02, 0.285)]
    me = PA.lathe_bottle_mesh(name + "_mesh", prof, M["bottle_orange"], M["cap_white"], 0.262, squash=0.75)
    return inst(name, me, loc, (0, 0, R(0, 6)), asset="bottle")


# ====================================================================== packing table layout + bay contents
def build_packing_zone():
    PA.make_materials(M)
    P2.make_materials(M)
    settle_dyn, settle_pas = [], ["packing_table", "floor", "floor_bay"]
    Z = 0.85
    # --- packing table (x -0.70..0.50, y -1.85..-1.35). Two rows:
    #  back (y -1.84..-1.66): pile | open box base (pair + tissue inside) | 3 paper balls | flat-box stack
    #  front (y -1.62..-1.38): pile | upside-down lid | tissue sheets | closed box
    for i, (c, x, y) in enumerate((("blue", -0.60, -1.76), ("navy", -0.42, -1.76), ("mint", -0.60, -1.50), ("pink", -0.42, -1.50))):
        settle_dyn += sneaker_pair(c, 0.18, (x, y, Z + 0.004), yaw=(0 if i % 2 else pi) + R(-0.08, 0.08), laces=(c == "mint"),
                                   name="table_pile_%d" % i)
    settle_dyn += sneaker_pair("blue", 0.18, (-0.51, -1.63, Z + 0.10), yaw=pi / 2 + 0.3, name="table_pile_top")
    b1, l1 = shoe_box((-0.15, -1.75, Z), yaw=0.0, lid_loc=(-0.15, -1.50, Z), lid_flip=True)
    settle_pas += [b1.name, l1.name]
    for o in sneaker_pair("blue", 0.18, (-0.15, -1.75, Z + BOX[3] + 0.003), yaw=0.0, gap=0.074, name="in_box_pair"):
        o.location.x += (0.025 if o["side"] == "R" else -0.025)       # heel-to-toe, placed exactly (not simulated)
        o.rotation_euler.z = 0.0 if o["side"] == "R" else pi
    flat_sheet("tissue", (-0.15, -1.75, Z + 0.083), 0.0, 0.24, 0.17, crumple=0.004)   # tissue laid over the pair
    settle_dyn.append(flat_sheet("tissue", (0.105, -1.50, Z + 0.003), 0.0, 0.20, 0.19, fold=0.003))
    settle_dyn.append(flat_sheet("tissue", (0.105, -1.50, Z + 0.012), 0.04, 0.19, 0.18, fold=0.003))
    for k, (x, y) in enumerate(((0.035, -1.80), (0.035, -1.69), (0.125, -1.745))):
        settle_dyn.append(paper_ball((x, y, Z + 0.003), r=0.025))
    for k in range(10):                       # knocked-down (flattened) boxes stacked at the right end
        bb = MB(uname("shoebox_flat"), [M["box_side"]])
        bb.box((0, 0, 0.002), (0.30, 0.19, 0.004))
        bb.done((0.33 + R(-.003, .003), -1.745 + R(-.003, .003), Z + k * 0.0042), (0, 0, R(-.02, .02)),
                sim="dynamic", group="shoebox_flat_stack", asset="shoebox_flat")
    shoe_box((0.36, -1.50, Z), yaw=0.0, closed=True)
    # --- packing bay contents
    tarp = PA.tarp_mesh("tarp_mesh", 2.2, 3.1, M["tarp"])
    inst("tarp_floor", tarp, (-3.80, 0.25, 0.0), (0, 0, 0.03), sim="static", asset="tarp")
    settle_pas.append("tarp_floor")
    TZ = 0.006
    # rows of paired shoes on the tarp, mostly blue like the video, a few pinks/mint/maroon on top
    palette = ["blue"] * 6 + ["navy", "lightblue", "pink", "mint", "grey", "maroon"]
    for r in range(5):
        for c in range(5):
            x = -4.45 + c * 0.24 + R(-.02, .02) + (0.12 if r % 2 else 0)
            y = -0.35 + r * 0.25 + R(-.02, .02)
            col = random.choice(palette)
            settle_dyn += sneaker_pair(col, R(0.17, 0.22), (x, y, TZ + 0.002), yaw=pi / 2 + R(-.15, .15),
                                       laces=(col in ("mint", "grey")), name="tarp_rows")
    for k in range(8):
        col = random.choice(["pink", "mint", "maroon", "navy", "lightblue"])
        settle_dyn += sneaker_pair(col, R(0.17, 0.21), (-4.3 + R(0, 0.9), -0.2 + R(0, 1.0), TZ + 0.11 + 0.08 * (k % 2)),
                                   yaw=pi / 2 + R(-.4, .4), name="tarp_top")
    for k in range(12):                       # loose insoles on the tarp
        settle_dyn.append(inst(uname("insole_white_bay"), INS_W, (-3.25 + R(-.25, .25), 1.15 + R(-.3, .3), TZ + 0.01 + 0.005 * k),
                               (0, 0, R(0, 6.28)), group="insole_bay"))
    for k in range(5):
        settle_dyn.append(flat_sheet("newspaper", (-3.0 + R(-.25, .25), -0.85 + R(-.25, .25), TZ + 0.004 * (k + 1)), R(0, 3), 0.56, 0.38))
    for k in range(9):
        settle_dyn.append(paper_ball((-3.25 + R(-.3, .3), -0.45 + R(-.25, .25), TZ + 0.02 + 0.03 * (k % 3))))
    for k in range(2):                        # open boxes with lids on the tarp + closed boxes
        b, l = shoe_box((-3.05 + 0.32 * k, 0.55, TZ), yaw=pi / 2, lid_loc=(-3.05 + 0.32 * k, 0.95, TZ), lid_yaw=pi / 2 + 0.2)
        settle_pas += [b.name, l.name]
    for k in range(4):                        # a small stack of closed boxes
        shoe_box((-2.60, 1.30, TZ + k * (BOX[2] + LID[3] + 0.0005)), yaw=R(-0.04, 0.04), closed=True)
    jug_orange("jug_orange_bay", (-4.75, -0.75, TZ))
    bottle_green("bottle_green_bay", (-3.6, 1.72, TZ))
    bottle_green("bottle_green_table_floor", (0.72, -1.30, 0.0))
    # background: wall of yellow kids' boxes along the bay front wall, blue boxes along the back wall, cartons
    box_wall("shoebox_wall_yellow", BX0 + 0.05, YF + 0.265, 14, [15, 16, 14, 16, 15, 12, 16, 15], 0.165, (0.165, 0.26, 0.09),
             M["box_wall_yellow"], facing=+1)
    box_wall("bluebox_wall", BX0 + 0.65, BY1 - 0.305, 8, [12, 13, 11, 13, 12], 0.20, (0.20, 0.30, 0.115),
             M["box_blue"], facing=-1)
    for k in range(6):
        carton(uname("carton_stack"), (-2.78 - 0.365 * (k % 2), 2.12, 0.341 * (k // 2)), pi / 2 + R(-.02, .02), sim="static")
    carton("carton_loose_1", (-3.55, -1.45, 0), 0.05)
    carton("carton_loose_2", (-4.15, -1.47, 0), -0.08, dims=(0.45, 0.32, 0.30))
    sack("sack_bay_1", (BX0 + 0.35, -1.30, 0), 0.5, 0.44, 0.82, 0.2, (0, 0.05), seed=81, mat=M["sack2"])
    sack("sack_bay_2", (BX0 + 0.30, -0.70, 0), 0.46, 0.42, 0.75, 1.0, (0.05, 0), seed=82)
    return settle_dyn, settle_pas


# ====================================================================== litter
def build_litter():
    lt = MB("floor_litter", [M["label"], M["foam_black"], M["cardboard"], M["insole_beige"]])
    for i in range(110):
        x, y = R(-0.75, 0.15), R(-1.6, 5.0)
        if random.random() < 0.6:
            x = random.choice([R(-0.8, -0.6), R(-0.05, 0.2)])
        if -0.85 < x < 0.65 and y < -0.45:      # keep the robot / packing-table zone clear
            continue
        s_ = R(0.015, 0.05)
        lt.box((x, y, 0.0015), (s_, s_ * R(0.3, 1.0), 0.003), random.choice([0, 0, 1, 2, 3]), rot=(0, 0, R(0, 3)))
    for i in range(40):
        lt.box((R(-2.1, -0.85), R(-0.3, 2.4), 0.8715), (R(.01, .05), R(.01, .03), 0.003), random.choice([0, 1, 2]), rot=(0, 0, R(0, 3)))
    lt.done(sim="visual")


# ====================================================================== physics settle for the heap
def settle(dynamic_obs, passive_names, frames=60):
    sc = bpy.context.scene
    if sc.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    rw = sc.rigidbody_world
    rw.substeps_per_frame = 60
    rw.solver_iterations = 40
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, frames
    vl = bpy.context.view_layer

    def add(o, typ, shape):
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        vl.objects.active = o
        bpy.ops.rigidbody.object_add(type=typ)
        o.rigid_body.collision_shape = shape
        o.rigid_body.collision_margin = 0.0005
        o.rigid_body.use_margin = True
        o.rigid_body.friction = 0.8
        o.rigid_body.mass = 0.03

    for n in passive_names:
        add(bpy.data.objects[n], "PASSIVE", "MESH")
    for o in dynamic_obs:
        add(o, "ACTIVE", "CONVEX_HULL")
    for f in range(1, frames + 1):
        sc.frame_set(f)
    bpy.ops.object.select_all(action="DESELECT")
    for o in dynamic_obs:
        o.select_set(True)
    vl.objects.active = dynamic_obs[0]
    bpy.ops.object.visual_transform_apply()
    for o in dynamic_obs + [bpy.data.objects[n] for n in passive_names]:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        vl.objects.active = o
        bpy.ops.rigidbody.object_remove()
    bpy.ops.rigidbody.world_remove()
    sc.frame_set(1)
    # anything that escaped (tunnelled / slid off) goes back onto the top of the heap, flat
    ok = [o for o in dynamic_obs if 0.86 < o.location.z < 1.2 and -2.1 < o.location.x < -0.87 and -0.45 < o.location.y < 2.45]
    top = max((o.location.z for o in ok), default=0.88)
    for i, o in enumerate(o for o in dynamic_obs if o not in ok):
        o.location = (-1.05 + 0.03 * i, 1.62 + 0.02 * i, top + 0.006 * (i + 1))
        o.rotation_euler = (0, 0, 0.8 + 0.3 * i)
    print("SETTLE replaced", len(dynamic_obs) - len(ok))


def settle_generic(dyn, passive_names, frames=80, min_z=None):
    """drop dynamic items onto passive supports; anything that ends below min_z[obj] is restored to its start pose"""
    sc = bpy.context.scene
    start = {o.name: o.matrix_world.copy() for o in dyn}
    bpy.ops.rigidbody.world_add()
    rw = sc.rigidbody_world
    rw.substeps_per_frame, rw.solver_iterations = 60, 40
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, frames
    vl = bpy.context.view_layer
    pas = [bpy.data.objects[n] for n in passive_names]

    def add(o, typ, shape):
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        vl.objects.active = o
        bpy.ops.rigidbody.object_add(type=typ)
        o.rigid_body.collision_shape = shape
        o.rigid_body.collision_margin = 0.0005
        o.rigid_body.use_margin = True
        o.rigid_body.friction = 0.9
        o.rigid_body.mass = 0.05
    for o in pas:
        add(o, "PASSIVE", "MESH")
    for o in dyn:
        add(o, "ACTIVE", "CONVEX_HULL")
    for f in range(1, frames + 1):
        sc.frame_set(f)
    bpy.ops.object.select_all(action="DESELECT")
    for o in dyn:
        o.select_set(True)
    vl.objects.active = dyn[0]
    bpy.ops.object.visual_transform_apply()
    for o in dyn + pas:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        vl.objects.active = o
        bpy.ops.rigidbody.object_remove()
    bpy.ops.rigidbody.world_remove()
    sc.frame_set(1)
    restored = 0
    for o in dyn:
        if o.location.z < (min_z(o) if min_z else -1):
            print("  restored", o.name, round(o.location.z, 3))
            o.matrix_world = start[o.name]
            restored += 1
    print("SETTLE2 restored", restored, "of", len(dyn))


# ====================================================================== cameras, world, render
def add_camera(name, loc, target=None, lens=22.0, shift_y=0.0, rot=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.sensor_width, cd.shift_y = lens, 36.0, shift_y
    cd.clip_start, cd.clip_end = 0.05, 100
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    else:
        d = Vector(target) - Vector(loc)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return link(ob, "visual")


def setup_world_and_render():
    cam = add_camera("cam_main", (-0.5, 0.0, 1.45), rot=(pi / 2, 0, 0), lens=22.0, shift_y=-0.055)
    add_camera("cam_table", (-0.15, 0.35, 1.75), (-1.35, 1.9, 0.9), lens=24)
    add_camera("cam_machines", (-0.35, 5.0, 1.65), (0.9, 2.6, 0.95), lens=20)
    add_camera("cam_back", (-0.35, 2.6, 1.5), (-0.5, 6.4, 1.45), lens=24)
    add_camera("cam_overview", (-1.95, -1.75, 3.25), (0.2, 3.6, 0.9), lens=17)
    add_camera("cam_front", (-0.35, 4.6, 1.6), (0.2, -2.0, 1.2), lens=18)
    add_camera("cam_side_room", (-1.6, 3.65, 1.6), (-4.4, 3.8, 1.0), lens=18)
    add_camera("cam_packing_table", (-0.1, -0.35, 1.55), (-0.1, -1.65, 0.85), lens=22)
    add_camera("cam_packing_bay", (-2.6, 2.1, 1.7), (-4.2, -0.6, 0.3), lens=18)
    add_camera("cam_packing_bay2", (-5.3, -1.6, 1.6), (-3.0, 1.2, 0.5), lens=18)
    add_camera("cam_window_out", (-0.8, 5.0, 1.6), (-0.8, 12.0, 2.5), lens=24)
    scene.camera = cam
    # world: overcast urban HDRI (lights the room only through the window openings)
    w = bpy.data.worlds.new("world_hdri")
    w.use_nodes = True
    nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(L.ASSETS, "hdri_urban_street_01", "urban_street_01_2k.hdr"), check_existing=True)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, radians(200))
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], nt.nodes["Background"].inputs["Color"])
    nt.nodes["Background"].inputs["Strength"].default_value = 6.0
    scene.world = w
    # light portals in the window openings (sampling guides only, emit no light themselves)
    for name, loc, size, rot in (("portal_back_window", (-0.825, YB + 0.17, 2.025), (1.81, 2.25), (-pi / 2, 0, 0)),
                                 ("portal_right_window", (XR + 0.17, 5.45, 3.075), (0.9, 0.75), (0, pi / 2, 0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = size
        ld.cycles.is_portal = True
        o = bpy.data.objects.new(name, ld)
        o.location, o.rotation_euler = loc, rot
        link(o, "visual")
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = 256
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 8, 5, 4, 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 8.0
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 2528, 1696
    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"


# ====================================================================== finalize: apply everything, report
def finalize():
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in list(scene.objects):
        if ob.type == "CURVE" or (ob.type == "MESH" and ob.modifiers):
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
            if ob.type == "CURVE":
                new = bpy.data.objects.new(ob.name, me)
                for k in ob.keys():
                    new[k] = ob[k]
                new.matrix_world = ob.matrix_world
                name = ob.name
                bpy.data.objects.remove(ob, do_unlink=True)
                new.name = name
                COLL = scene.collection
                COLL.objects.link(new)
            else:
                ob.modifiers.clear()
                ob.data = me
    for ob, me, mx in _pending_joins:
        join_mesh(ob, me, mx)
    # dynamic props: origin at the bottom-centre of their own geometry (only for unshared meshes)
    fixed = 0
    for ob in scene.objects:
        if ob.type != "MESH" or ob.get("sim") != "dynamic" or ob.data.users > 1:
            continue
        vs = [v.co for v in ob.data.vertices]
        c = Vector(((min(v.x for v in vs) + max(v.x for v in vs)) / 2, (min(v.y for v in vs) + max(v.y for v in vs)) / 2, min(v.z for v in vs)))
        if c.length > 1e-4:
            ob.data.transform(Matrix.Translation(-c))
            ob.matrix_world = ob.matrix_world @ Matrix.Translation(c)
            fixed += 1
    print("ORIGINS recentred:", fixed)
    # clean geometry: dissolve degenerate (zero-area) faces / zero-length edges left by bevels & merged primitives
    import bmesh as _bm
    seen, removed = set(), 0
    for ob in scene.objects:
        if ob.type != "MESH" or ob.data.name in seen:
            continue
        seen.add(ob.data.name)
        bm = _bm.new()
        bm.from_mesh(ob.data)
        n0 = len(bm.faces)
        _bm.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
        bad = [f for f in bm.faces if f.calc_area() < 1e-9]
        if bad:
            _bm.ops.delete(bm, geom=bad, context="FACES")
        removed += n0 - len(bm.faces)
        bm.to_mesh(ob.data)
        bm.free()
    print("DEGENERATE faces removed:", removed)
    for t in list(bpy.data.textures):
        if t.users == 0:
            bpy.data.textures.remove(t)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    tris, by = 0, {}
    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        n = sum(len(p.vertices) - 2 for p in ob.data.polygons)
        tris += n
        s = ob.get("sim", "MISSING")
        by[s] = by.get(s, 0) + 1
    print("REPORT objects:", len(scene.objects), "mesh-by-sim:", by, "triangles:", tris)


build_shell()
build_exterior()
build_services()
heap = build_left_side()
build_rack()
build_right_side()
build_front_and_side()
build_litter()
build_bay_shell()
build_bay_services()
pz_dyn, pz_pas = build_packing_zone()
setup_world_and_render()
try:
    settle(heap, ["worktable_near", "floor"])
    print("SETTLE ok")
except Exception as e:
    print("SETTLE failed:", e)
try:
    start_z = {o.name: o.location.z for o in pz_dyn}
    settle_generic(pz_dyn, pz_pas, min_z=lambda o: 0.80 if start_z[o.name] > 0.8 else -0.01)
except Exception as e:
    print("SETTLE2 failed:", e)
finalize()
for im in bpy.data.images:          # absolute paths: the .blend can be copied/moved and still find its textures
    if im.filepath:
        im.filepath = bpy.path.abspath(im.filepath)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUT), relative_remap=False)
print("SAVED", OUT)
