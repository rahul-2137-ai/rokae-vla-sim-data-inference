"""Chest B (compact upright block) in the torso frame: +Y front, +X robot right, Z up; Nero mount faces at x=+-0.07, z=0.05.
blender -b --python build_chest.py  ->  chest/*.obj + chest/chest.json (per-material meshes)"""
import bpy, bmesh, os, json, math
import numpy as np
from mathutils import Matrix, Vector
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chest")
bpy.ops.wm.read_factory_settings(use_empty=True)
MATS = {"anodized_black": (0.045, 0.047, 0.05, 1), "accent_grey": (0.20, 0.21, 0.22, 1), "badge": (0.30, 0.31, 0.32, 1),
        "aluminium": (0.62, 0.64, 0.66, 1), "bolt": (0.10, 0.10, 0.11, 1), "rubber": (0.02, 0.02, 0.02, 1)}
objs = []
def box(name, mat, c, s, bevel=0.0, segs=3):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c); o = bpy.context.object; o.scale = s; o.name = name
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        m = o.modifiers.new("b", "BEVEL"); m.width = bevel; m.segments = segs; m.limit_method = "ANGLE"
    o["mat"] = mat; objs.append(o); return o
def cyl(name, mat, c, r, h, axis="X", bevel=0.0, verts=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=c); o = bpy.context.object; o.name = name
    if axis == "X": o.rotation_euler = (0, math.pi / 2, 0)
    elif axis == "Y": o.rotation_euler = (math.pi / 2, 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    if bevel:
        m = o.modifiers.new("b", "BEVEL"); m.width = bevel; m.segments = 2; m.limit_method = "ANGLE"
    o["mat"] = mat; objs.append(o); return o
# main body: 0.14 wide, depth y -0.085..0.065, height z -0.10..0.15, generous machined bevels
body = box("chest_body", "anodized_black", (0, -0.010, 0.025), (0.140, 0.150, 0.250), bevel=0.012, segs=4)
# chamfered top/bottom taper: scale the front-bottom edge loop slightly inward for a sleeker silhouette
bm = bmesh.new(); bm.from_mesh(body.data)
for v in bm.verts:
    if v.co.y > 0.0: v.co.x *= 1.0 - 0.10 * max(0.0, (0.15 - v.co.z) / 0.25)   # front face narrows toward the bottom
    if v.co.z < -0.05 and v.co.y > 0.0: v.co.y -= 0.018 * (-0.05 - v.co.z) / 0.05   # lower front leans back
bm.to_mesh(body.data); bm.free()
# recessed front panel + vertical accent slit + badge
box("front_panel", "accent_grey", (0, 0.0655, 0.040), (0.096, 0.004, 0.170), bevel=0.004)
box("accent_slit", "anodized_black", (0, 0.0680, 0.0), (0.006, 0.003, 0.090), bevel=0.0015)
box("badge", "badge", (0, 0.0682, 0.100), (0.050, 0.002, 0.024), bevel=0.002)
# shoulder flanges (Nero base_link bolts here) with 6 bolts each
for sgn in (-1, 1):
    cyl(f"flange_{sgn}", "aluminium", (sgn * 0.0735, 0.0, 0.05), 0.052, 0.007, "X", bevel=0.0015)
    for k in range(6):
        a = k * math.pi / 3
        cyl(f"bolt_{sgn}_{k}", "bolt", (sgn * 0.0775, 0.042 * math.cos(a), 0.05 + 0.042 * math.sin(a)), 0.0045, 0.003, "X", verts=12)
# carriage plate clamped on the rail behind the chest + bolts
box("carriage_plate", "aluminium", (0, -0.0905, 0.025), (0.200, 0.010, 0.270), bevel=0.003)
for x in (-0.08, 0.08):
    for z in (-0.09, 0.14):
        cyl(f"cbolt_{x}_{z}", "bolt", (x, -0.0855, z), 0.006, 0.004, "Y", verts=16)
# cable gland on top back
cyl("gland", "rubber", (0, -0.055, 0.153), 0.014, 0.012, "Z", bevel=0.002)
# export per material
os.makedirs(OUT, exist_ok=True)
dg = bpy.context.evaluated_depsgraph_get(); groups = {}
for o in objs:
    me = o.evaluated_get(dg).to_mesh(); me.transform(o.matrix_world); me.calc_loop_triangles()
    co = np.array([v.co[:] for v in me.vertices]); t = np.array([lt.vertices[:] for lt in me.loop_triangles])
    groups.setdefault(o["mat"], []).append(co[t]); o.to_mesh_clear()
info = []
for mat, tris in groups.items():
    T = np.concatenate(tris); n = len(T) * 3
    with open(os.path.join(OUT, f"chest_{mat}.obj"), "w") as fh:
        fh.write("".join("v %.5f %.5f %.5f\n" % tuple(v) for v in T.reshape(-1, 3)))
        fh.write("".join("f %d %d %d\n" % (i, i + 1, i + 2) for i in range(1, n, 3)))
    rgba = [round(c ** (1 / 2.2), 3) for c in MATS[mat][:3]] + [1]
    info.append({"mesh": f"chest_{mat}", "rgba": rgba, "tris": len(T)})
json.dump(info, open(os.path.join(OUT, "chest.json"), "w"), indent=1)
print("CHEST", [(i["mesh"], i["tris"]) for i in info])
