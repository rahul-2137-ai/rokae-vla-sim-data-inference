"""Detail parts for the LinearBot base (robot frame: +X front, base box x,y in +-0.272/+-0.258, top z=0.314).
blender -b --python build_base_detail.py -> chest/basedet_*.obj + chest/basedet.json"""
import bpy, os, json, math
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chest")
bpy.ops.wm.read_factory_settings(use_empty=True)
COL = {"estop_red": (0.6, 0.02, 0.02), "estop_yellow": (0.85, 0.65, 0.02), "led_green": (0.1, 0.9, 0.3), "seam": (0.01, 0.01, 0.012),
       "bumper": (0.015, 0.015, 0.015), "alu": (0.7, 0.71, 0.72), "port": (0.04, 0.04, 0.045), "label": (0.85, 0.85, 0.82)}
objs = []
def box(mat, c, s, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c); o = bpy.context.object; o.scale = s; bpy.ops.object.transform_apply(scale=True)
    if bevel: m = o.modifiers.new("b", "BEVEL"); m.width = bevel; m.segments = 2
    o["mat"] = mat; objs.append(o); return o
def cyl(mat, c, r, h, axis="X", verts=32, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=c); o = bpy.context.object
    o.rotation_euler = {"X": (0, math.pi / 2, 0), "Y": (math.pi / 2, 0, 0), "Z": (0, 0, 0)}[axis]; bpy.ops.object.transform_apply(rotation=True)
    if bevel: m = o.modifiers.new("b", "BEVEL"); m.width = bevel; m.segments = 2
    o["mat"] = mat; objs.append(o); return o
X0, Y0, ZT = 0.272, 0.258, 0.314
# front: e-stop (yellow collar + red mushroom), status LED bar, two indicator lamps, label plate
cyl("estop_yellow", (X0 + 0.004, 0.13, 0.245), 0.032, 0.008, "X", bevel=0.002)
cyl("estop_red", (X0 + 0.016, 0.13, 0.245), 0.022, 0.018, "X", bevel=0.006)
box("led_green", (X0 + 0.002, -0.02, 0.285), (0.004, 0.12, 0.006), bevel=0.001)
for k, y in enumerate((-0.12, -0.15)):
    cyl("led_green" if k == 0 else "estop_yellow", (X0 + 0.003, y, 0.245), 0.007, 0.006, "X", verts=16)
box("label", (X0 + 0.0015, -0.02, 0.215), (0.003, 0.10, 0.035), bevel=0.001)
# rubber bumper band around the lower perimeter
for sgn in (-1, 1):
    box("bumper", (sgn * (X0 + 0.006), 0, 0.145), (0.012, 2 * Y0 + 0.012, 0.045), bevel=0.004)
    box("bumper", (0, sgn * (Y0 + 0.006), 0.145), (2 * X0 + 0.024, 0.012, 0.045), bevel=0.004)
# panel seams on all four faces (thin dark grooves) + horizontal seam under the top plate
for sgn in (-1, 1):
    box("seam", (sgn * (X0 + 0.0006), 0, 0.296), (0.0016, 2 * Y0, 0.003))
    box("seam", (0, sgn * (Y0 + 0.0006), 0.296), (2 * X0, 0.0016, 0.003))
    for y in (-0.09, 0.09):
        box("seam", (0.0, sgn * (Y0 + 0.0006), 0.23), (0.0016, 0.0016, 0.1)) if False else None
    for x in (-0.13, 0.13):
        box("seam", (x, sgn * (Y0 + 0.0006), 0.225), (0.0025, 0.0016, 0.11))
# side vent slots
for sgn in (-1, 1):
    for i in range(9):
        box("seam", (-0.20 + i * 0.022 + 0.30, sgn * (Y0 + 0.0008), 0.24), (0.010, 0.0018, 0.045), bevel=0.001) if False else \
        box("seam", (-0.09 + i * 0.022, sgn * (Y0 + 0.0008), 0.24), (0.010, 0.0018, 0.045), bevel=0.001)
# rear: handle + charge port
for y in (-0.09, 0.09):
    cyl("alu", (-X0 - 0.018, y, 0.27), 0.007, 0.036, "X", verts=16)
cyl("alu", (-X0 - 0.036, 0, 0.27), 0.009, 0.2, "Y", verts=24, bevel=0.002)
box("port", (-X0 - 0.003, 0.15, 0.215), (0.006, 0.05, 0.035), bevel=0.002)
cyl("alu", (-X0 - 0.007, 0.15, 0.215), 0.009, 0.004, "X", verts=20)
os.makedirs(OUT, exist_ok=True)
dg = bpy.context.evaluated_depsgraph_get(); groups = {}
for o in objs:
    me = o.evaluated_get(dg).to_mesh(); me.transform(o.matrix_world); me.calc_loop_triangles()
    co = np.array([v.co[:] for v in me.vertices]); t = np.array([lt.vertices[:] for lt in me.loop_triangles])
    groups.setdefault(o["mat"], []).append(co[t]); o.to_mesh_clear()
info = []
for mat, tris in groups.items():
    T = np.concatenate(tris); n = len(T) * 3
    with open(os.path.join(OUT, f"basedet_{mat}.obj"), "w") as fh:
        fh.write("".join("v %.5f %.5f %.5f\n" % tuple(v) for v in T.reshape(-1, 3)))
        fh.write("".join("f %d %d %d\n" % (i, i + 1, i + 2) for i in range(1, n, 3)))
    info.append({"mesh": f"basedet_{mat}", "rgba": [round(c ** (1 / 2.2), 3) for c in COL[mat]] + [1], "tris": len(T)})
json.dump(info, open(os.path.join(OUT, "basedet.json"), "w"), indent=1)
print("BASEDET", [(i["mesh"], i["tris"]) for i in info])
