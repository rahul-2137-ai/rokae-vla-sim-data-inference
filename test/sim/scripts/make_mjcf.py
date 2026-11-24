"""Native MuJoCo scene from a bake folder (runs inside Blender for robust glTF reading):
blender -b --python sim/scripts/make_mjcf.py -- sim/build/<name>   ->  <dir>/mjcf/factory.xml (+ obj/png)
Visual: one textured mesh per atlas, unlit (baked Cycles light via emission=1, headlight off).
Collision: boxes from scene.json (group 3).
"""
import bpy, sys, os, json, shutil
import numpy as np

d = os.path.abspath(sys.argv[sys.argv.index("--") + 1]); out = os.path.join(d, "mjcf"); os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(d, "scene.json")))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(d, "factory.glb"))
dg = bpy.context.evaluated_depsgraph_get()
simtag = {c["name"]: c["sim"] for c in meta["collision"]}
TABLE = dict(x=(-0.72, 0.52), y=(-1.87, -1.33), z=(0.84, 1.6))   # packing table top: these become free rigid bodies
def on_table(o):
    p = o.matrix_world.translation
    return simtag.get(o.name) == "dynamic" and TABLE["x"][0] < p.x < TABLE["x"][1] and TABLE["y"][0] < p.y < TABLE["y"][1] and TABLE["z"][0] < p.z < TABLE["z"][1]
DYN = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.materials and on_table(o)]
DYN_NAMES = {o.name for o in DYN}
groups = {}
for o in bpy.context.scene.objects:
    if o.type != "MESH" or not o.data.materials or o.name in DYN_NAMES: continue
    a = o.data.materials[0].name.replace("baked_", "").split(".")[0]
    groups.setdefault(a, []).append(o)

assets, geoms = [], []
for a, objs in groups.items():
    V, UV, F = [], [], []; n = 0
    for o in objs:
        me = o.evaluated_get(dg).to_mesh(); me.transform(o.matrix_world); me.calc_loop_triangles()
        uvl = me.uv_layers.active.data
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        tris = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tris)
        lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
        uv = np.empty(len(me.loops) * 2); uvl.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        V.append(co[lv[tris]]); UV.append(uv[tris]); F.append(np.arange(len(tris)).reshape(-1, 3) + n); n += len(tris)
        o.to_mesh_clear() if False else None
    V, UV, F = np.concatenate(V), np.concatenate(UV), np.concatenate(F) + 1
    with open(os.path.join(out, a + ".obj"), "w") as fh:
        fh.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in V))
        fh.write("".join("vt %.6f %.6f\n" % tuple(x) for x in UV))
        fh.write("".join("f %d/%d %d/%d %d/%d\n" % (i, i, j, j, k, k) for i, j, k in F))
    shutil.copy(os.path.join(d, a + ".png"), os.path.join(out, a + ".png"))
    assets.append(f'<texture name="t_{a}" type="2d" file="{a}.png"/>\n    <material name="m_{a}" texture="t_{a}" emission="1" specular="0" shininess="0" reflectance="0"/>\n    <mesh name="v_{a}" file="{a}.obj" inertia="shell"/>')
    geoms.append(f'<geom name="vis_{a}" type="mesh" mesh="v_{a}" material="m_{a}" contype="0" conaffinity="0" group="1" mass="0"/>')
    print("MJCF atlas", a, len(F), "tris", flush=True)

MASS = (("sneaker", 0.18), ("kids_sneaker", 0.18), ("_base", 0.12), ("_lid", 0.06), ("shoebox_flat", 0.15),
        ("newspaper_ball", 0.012), ("newspaper_sheet", 0.02), ("tissue", 0.004))
bodies = []
for o in DYN:
    a = o.data.materials[0].name.replace("baked_", "").split(".")[0]
    nm = "".join(ch if ch.isalnum() else "_" for ch in o.name)
    me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles()     # local frame (origin = object origin)
    uvl = me.uv_layers.active.data
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    tris = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tris)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2); uvl.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    V, UV = co[lv[tris]], uv[tris]; n = len(V)
    with open(os.path.join(out, "dyn_" + nm + ".obj"), "w") as fh:
        fh.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in V)); fh.write("".join("vt %.6f %.6f\n" % tuple(x) for x in UV))
        fh.write("".join("f %d/%d %d/%d %d/%d\n" % (i, i, i + 1, i + 1, i + 2, i + 2) for i in range(1, n, 3)))
    assets.append(f'<mesh name="dyn_{nm}" file="dyn_{nm}.obj"/>')
    mass = next((ms for k, ms in MASS if k in o.name), 0.05)
    lo, hi = co.min(0), co.max(0); c, h = (lo + hi) / 2, (hi - lo) / 2
    loc = o.matrix_world.translation; q = o.matrix_world.to_quaternion()
    b = [f'<body name="{nm}" pos="{loc.x:.4f} {loc.y:.4f} {loc.z:.4f}" quat="{q.w:.5f} {q.x:.5f} {q.y:.5f} {q.z:.5f}">', '  <freejoint/>']
    if "shoebox" in o.name and "flat" not in o.name and (o.name.endswith("_base") or o.name.endswith("_lid") or "shoebox_base" in o.name or "shoebox_lid" in o.name):
        # hollow box: which z side is closed? (more horizontal face area at that extreme)
        me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
        top = sum(p.area for p in me.polygons if abs(p.normal.z) > 0.9 and p.center.z > hi[2] - 0.004)
        bot = sum(p.area for p in me.polygons if abs(p.normal.z) > 0.9 and p.center.z < lo[2] + 0.004)
        t = 0.0025; zc = lo[2] + t / 2 if bot >= top else hi[2] - t / 2   # real 2.5 mm board
        b.append(f'  <geom type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" contype="0" conaffinity="0" mass="0"/>')
        parts = [((c[0], c[1], zc), (h[0], h[1], t / 2)),
                 ((lo[0] + t / 2, c[1], c[2]), (t / 2, h[1], h[2])), ((hi[0] - t / 2, c[1], c[2]), (t / 2, h[1], h[2])),
                 ((c[0], lo[1] + t / 2, c[2]), (h[0], t / 2, h[2])), ((c[0], hi[1] - t / 2, c[2]), (h[0], t / 2, h[2]))]
        for i, (pp, ss) in enumerate(parts):
            b.append(f'  <geom name="{nm}_w{i}" type="box" pos="{pp[0]:.4f} {pp[1]:.4f} {pp[2]:.4f}" size="{ss[0]:.4f} {ss[1]:.4f} {ss[2]:.4f}" group="3" mass="{mass / 5:.4f}" friction="0.7 0.01 0.001" rgba="0.2 0.8 1 0.3"/>')
    else:   # visual mesh doubles as collider: MuJoCo collides with its convex hull
        b.append(f'  <geom type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" mass="{mass}" friction="0.9 0.01 0.001"/>')
    b.append("</body>"); bodies.append("\n    ".join(b))
    o.to_mesh_clear()
declared = set(groups.keys())
for o in DYN:                                    # atlases used only by movable bodies (e.g. the task atlas) still need texture/material
    a = o.data.materials[0].name.replace("baked_", "").split(".")[0]
    if a not in declared:
        shutil.copy(os.path.join(d, a + ".png"), os.path.join(out, a + ".png"))
        assets.append(f'<texture name="t_{a}" type="2d" file="{a}.png"/>\n    <material name="m_{a}" texture="t_{a}" emission="1" specular="0" shininess="0" reflectance="0"/>')
        declared.add(a)
print("MJCF dynamic bodies", len(bodies), flush=True)

for ob in meta["collision"]:
    if ob["name"] in DYN_NAMES: continue
    nm = "".join(ch if ch.isalnum() else "_" for ch in ob["name"])
    for i, (c, h) in enumerate(ob["boxes"]):
        geoms.append(f'<geom name="col_{nm}_{i}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" group="3" rgba="0.2 0.8 1 0.3"/>')

NL = "\n    "
xml = f"""<mujoco model="shoe_factory">
  <compiler meshdir="." texturedir="."/>
  <option timestep="0.002"/>
  <visual>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
    <quality shadowsize="0"/>
    <global offwidth="1920" offheight="1080" fovy="70"/>
  </visual>
  <default><geom contype="1" conaffinity="1"/></default>
  <asset>
    {NL.join(assets)}
  </asset>
  <worldbody>
    <camera name="main" pos="-0.5 0 1.6" xyaxes="1 0 0 0 0 1"/>
    {NL.join(geoms)}
    {NL.join(bodies)}
  </worldbody>
</mujoco>
"""
open(os.path.join(out, "factory.xml"), "w").write(xml)
print("MJCF wrote", os.path.join(out, "factory.xml"), len(geoms), "geoms")
