"""Native MuJoCo scene from a bake folder. Adapted copy of test/sim/scripts/make_mjcf.py for the UMI table scene:
  blender -b --python make_mjcf_umi.py -- <bake_dir>   ->  <bake_dir>/mjcf/factory.xml (+ obj/png)
Differences from the factory version:
- free bodies = every object tagged sim="dynamic" in the source blend (no hard-coded table region)
- each free body uses the SOURCE object's frame (origin + rotation from src_objects.json written by prep_blend.py);
  the bake applies transforms, so without this the body frames would be world-aligned at the bbox centre
- colliders: `size_m` = [L, W, H] custom prop -> hollow box of 5 thin walls (origin at the bottom centre, L along
  local x); asset="sneaker" (or collider="boxes5") -> 5 flat-bottomed boxes along the long axis; otherwise the convex
  hull of the visual mesh (collider="hull")
- mass from the `mass` custom prop (kg), else from the `asset` prop, else 0.05 kg
Visual: one textured mesh per atlas, unlit (baked Cycles light via emission=1, headlight off). Static collision: boxes
from scene.json (group 3).
"""
import bpy, sys, os, json, shutil
import numpy as np
from mathutils import Quaternion

d = os.path.abspath(sys.argv[sys.argv.index("--") + 1]); out = os.path.join(d, "mjcf"); os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(d, "scene.json")))
src = {o["name"]: o for o in json.load(open(os.path.join(d, "src_objects.json")))["dynamic"]}
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(d, "factory.glb"))
dg = bpy.context.evaluated_depsgraph_get()
DYN = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.materials and o.name in src]
DYN_NAMES = {o.name for o in DYN}
for n in src:
    if n not in DYN_NAMES: print("MJCF WARNING dynamic object missing from the bake:", n, flush=True)
atlas_of = lambda o: o.data.materials[0].name.replace("baked_", "").split(".")[0]
safe = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s)
groups = {}
for o in bpy.context.scene.objects:
    if o.type != "MESH" or not o.data.materials or o.name in DYN_NAMES: continue
    groups.setdefault(atlas_of(o), []).append(o)

def tri_soup(o):
    """world-space triangle soup (V: n x 3 x 3, UV: n x 3 x 2)"""
    me = o.evaluated_get(dg).to_mesh(); me.transform(o.matrix_world); me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    tris = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tris)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    V, UV = co[lv[tris]].reshape(-1, 3, 3), uv[tris].reshape(-1, 3, 2)
    o.to_mesh_clear()
    return V, UV

def write_obj(path, V, UV):
    V, UV = V.reshape(-1, 3), UV.reshape(-1, 2); n = len(V)
    with open(path, "w") as fh:
        fh.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in V))
        fh.write("".join("vt %.6f %.6f\n" % tuple(x) for x in UV))
        fh.write("".join("f %d/%d %d/%d %d/%d\n" % (i, i, i + 1, i + 1, i + 2, i + 2) for i in range(1, n, 3)))

MAT = 'emission="1" specular="0" shininess="0" reflectance="0"'
assets, geoms = [], []
for a, objs in groups.items():
    parts = [tri_soup(o) for o in objs]
    V, UV = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    write_obj(os.path.join(out, a + ".obj"), V, UV)
    shutil.copy(os.path.join(d, a + ".png"), os.path.join(out, a + ".png"))
    assets.append(f'<texture name="t_{a}" type="2d" file="{a}.png"/>\n    <material name="m_{a}" texture="t_{a}" {MAT}/>\n    <mesh name="v_{a}" file="{a}.obj" inertia="shell"/>')
    geoms.append(f'<geom name="vis_{a}" type="mesh" mesh="v_{a}" material="m_{a}" contype="0" conaffinity="0" group="1" mass="0"/>')
    print("MJCF atlas", a, len(V), "tris", flush=True)

ASSET_MASS = {"sneaker": 0.18, "carton_box": 0.12, "printed_lid": 0.08}
WALL = 0.0025                                   # collision wall thickness of hollow boxes (real board)
bodies = []; frames = {}
for o in DYN:
    a = atlas_of(o); nm = safe(o.name); s = src[o.name]; props = s["props"]
    # rest frames: MuJoCo body (source object frame) vs glTF node (bbox centre, no rotation) -> used by the web viewer
    frames[nm] = {"node": o.name, "node_pos": [round(v, 6) for v in o.matrix_world.translation], "body_pos": s["pos"], "body_quat": s["quat"]}
    pos = np.array(s["pos"]); R = np.array(Quaternion(s["quat"]).to_matrix())
    Vw, UV = tri_soup(o)
    V = (Vw.reshape(-1, 3) - pos) @ R                     # world -> source-object frame (row vectors: R^T applied)
    write_obj(os.path.join(out, "dyn_" + nm + ".obj"), V, UV)
    assets.append(f'<mesh name="dyn_{nm}" file="dyn_{nm}.obj"/>')
    mass = float(props.get("mass", ASSET_MASS.get(props.get("asset"), 0.05)))
    q = s["quat"]
    b = [f'<body name="{nm}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">', '  <freejoint/>']
    size = props.get("size_m")
    if size and props.get("collider", "hollow_box") == "hollow_box":
        Lx, Wy, Hh = size; T = V.reshape(-1, 3, 3)
        # which z side is closed? more horizontal triangle area near that end (override with custom prop open="top"|"bottom")
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); area = np.linalg.norm(nrm, axis=1) / 2
        horiz = np.abs(nrm[:, 2]) > 0.9 * 2 * np.maximum(area, 1e-12); zc_ = T[:, :, 2].mean(1)
        inside = (np.abs(T[:, :, 0].mean(1)) < Lx / 2) & (np.abs(T[:, :, 1].mean(1)) < Wy / 2)
        bot = area[horiz & inside & (zc_ < 0.006)].sum(); top = area[horiz & inside & (zc_ > Hh - 0.006)].sum()
        opn = props.get("open") or ("top" if bot >= top else "bottom")
        t = WALL; zc = t / 2 if opn == "top" else Hh - t / 2
        b.append(f'  <geom type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" contype="0" conaffinity="0" mass="0"/>')
        hx, hy, hz = Lx / 2, Wy / 2, Hh / 2
        parts = [((0, 0, zc), (hx, hy, t / 2)),
                 ((-hx + t / 2, 0, hz), (t / 2, hy, hz)), ((hx - t / 2, 0, hz), (t / 2, hy, hz)),
                 ((0, -hy + t / 2, hz), (hx, t / 2, hz)), ((0, hy - t / 2, hz), (hx, t / 2, hz))]
        for i, (pp, ss) in enumerate(parts):
            b.append(f'  <geom name="{nm}_w{i}" type="box" pos="{pp[0]:.4f} {pp[1]:.4f} {pp[2]:.4f}" size="{ss[0]:.4f} {ss[1]:.4f} {ss[2]:.4f}" group="3" mass="{mass / 5:.4f}" friction="0.7 0.01 0.001" rgba="0.2 0.8 1 0.3"/>')
        print("MJCF body", nm, "hollow box", size, "open", opn, "mass", mass, flush=True)
    elif props.get("collider") == "shoe_hollow":
        # hollow sneaker for collar / heel pinch grasps (object frame: +x = toe, origin on the ground under the centre):
        # sole slab (slices), solid forefoot, thin side walls and heel wall round an empty foot opening
        NS = int(props.get("collider_slices", 9)); x0, x1 = V[:, 0].min(), V[:, 0].max(); Lsh = x1 - x0; zmin = V[:, 2].min(); edges = np.linspace(x0, x1, NS + 1)
        SOLE, WALL_T, OPEN_FRONT, HEEL_T = 0.031, 0.005, x0 + 0.47 * Lsh, 0.012
        b.append(f'  <geom type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" contype="0" conaffinity="0" mass="0"/>'); parts = []
        for i in range(NS):
            sel = (V[:, 0] >= edges[i]) & (V[:, 0] <= edges[i + 1]); band = sel & (V[:, 2] > zmin + 0.008) & (V[:, 2] < zmin + 0.030)
            y0, y1 = np.percentile(V[band if band.sum() >= 8 else sel, 1], [3, 97]); xc, hxs = (edges[i] + edges[i + 1]) / 2, (edges[i + 1] - edges[i]) / 2
            parts.append((f"c{i}", (xc, (y0 + y1) / 2, zmin + SOLE / 2), (hxs, (y1 - y0) / 2, SOLE / 2)))                       # sole slab
            if xc > OPEN_FRONT:
                ztop = min(np.percentile(V[sel, 2], 98), zmin + 0.075)
                parts.append((f"u{i}", (xc, (y0 + y1) / 2, (zmin + SOLE + ztop) / 2), (hxs, (y1 - y0) / 2 - 0.002, (ztop - zmin - SOLE) / 2)))   # forefoot
            elif edges[i] >= x0 + HEEL_T - 1e-6 or True:
                xa = max(edges[i], x0 + 0.004); hx2 = (edges[i + 1] - xa) / 2; ztop = zmin + 0.066
                for sgn, yy in ((1, y1 - WALL_T / 2), (-1, y0 + WALL_T / 2)):
                    parts.append((f"w{i}{'p' if sgn > 0 else 'n'}", ((xa + edges[i + 1]) / 2, yy, (zmin + SOLE + ztop) / 2), (hx2, WALL_T / 2, (ztop - zmin - SOLE) / 2)))   # side walls
        hsel = (V[:, 0] < x0 + 0.03) & (V[:, 2] > zmin + 0.008) & (V[:, 2] < zmin + 0.030); yh0, yh1 = np.percentile(V[hsel, 1], [10, 90])
        parts.append(("heel", (x0 + 0.002 + HEEL_T / 2, (yh0 + yh1) / 2, zmin + SOLE + 0.0245), (HEEL_T / 2, (yh1 - yh0) / 2, 0.0245)))             # heel wall, 49 mm above the insole
        for gn, pp, ss in parts:
            b.append(f'  <geom name="{nm}_{gn}" type="box" pos="{pp[0]:.4f} {pp[1]:.4f} {pp[2]:.4f}" size="{ss[0]:.4f} {ss[1]:.4f} {ss[2]:.4f}" mass="{mass / len(parts):.4f}" group="3" friction="1.0 0.01 0.001" rgba="0.2 0.8 1 0.3"/>')
        print("MJCF body", nm, "hollow sneaker (%d boxes), mass" % len(parts), mass, flush=True)
    elif props.get("collider", "boxes5" if props.get("asset") == "sneaker" else "hull") == "boxes5":
        # compound of 5 flat-bottomed boxes along the long axis following the width profile (as in
        # test/sim/native/build_train_scene.py): a convex hull of a shoe has a rocker bottom and never comes to rest,
        # and it fills the waist. Capped at 5.5 cm: a tall soft collar wedges between the fingers (HANDOFF gotcha).
        c = V.mean(0); xy = V[:, :2] - c[:2]; w_, E = np.linalg.eigh(xy.T @ xy); Lax = np.array([*E[:, 1], 0]); Aax = np.array([-Lax[1], Lax[0], 0])
        NS = int(props.get('collider_slices', 5)); s_ = (V - c) @ Lax; a_ = (V - c) @ Aax; edges = np.linspace(s_.min(), s_.max(), NS + 1); yaw = np.arctan2(Lax[1], Lax[0])
        cap = float(props.get("collider_height", 0.055)); zmin = V[:, 2].min(); nb = 0
        b.append(f'  <geom type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" contype="0" conaffinity="0" mass="0"/>')
        for i in range(NS):
            sel = (s_ >= edges[i]) & (s_ <= edges[i + 1])
            if sel.sum() < 4: continue
            band = sel & (V[:, 2] > zmin + 0.008) & (V[:, 2] < zmin + 0.030)     # width from the sole sidewall: ignores loose lace ends
            a0, a1 = np.percentile(a_[band if band.sum() >= 8 else sel], [6, 94]); z0, z1 = V[sel, 2].min(), min(V[sel, 2].max(), zmin + cap)
            ctr = c + Lax * (edges[i] + edges[i + 1]) / 2 + Aax * (a0 + a1) / 2; ctr[2] = (z0 + z1) / 2
            hs = [(edges[i + 1] - edges[i]) / 2, (a1 - a0) / 2, (z1 - z0) / 2]; nb += 1
            b.append(f'  <geom name="{nm}_c{i}" type="box" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}" size="{hs[0]:.4f} {hs[1]:.4f} {hs[2]:.4f}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}" mass="{mass / NS:.4f}" group="3" friction="1.0 0.01 0.001" rgba="0.2 0.8 1 0.3"/>')
        print("MJCF body", nm, "5-box compound (%d boxes, capped at %.3f m), mass" % (nb, cap), mass, flush=True)
    else:   # visual mesh doubles as collider: MuJoCo collides with its convex hull
        b.append(f'  <geom name="{nm}_hull" type="mesh" mesh="dyn_{nm}" material="m_{a}" group="1" mass="{mass}" friction="0.9 0.01 0.001"/>')
        print("MJCF body", nm, "convex hull, mass", mass, flush=True)
    b.append("</body>"); bodies.append("\n    ".join(b))
declared = set(groups.keys())
for o in DYN:                                    # atlases used only by movable bodies (e.g. the task atlas) still need texture/material
    a = atlas_of(o)
    if a not in declared:
        shutil.copy(os.path.join(d, a + ".png"), os.path.join(out, a + ".png"))
        assets.append(f'<texture name="t_{a}" type="2d" file="{a}.png"/>\n    <material name="m_{a}" texture="t_{a}" {MAT}/>')
        declared.add(a)
json.dump(frames, open(os.path.join(out, "dyn_frames.json"), "w"), indent=1)
print("MJCF dynamic bodies", len(bodies), flush=True)

for ob in meta["collision"]:
    if ob["name"] in DYN_NAMES or ob["sim"] == "dynamic": continue
    nm = safe(ob["name"])
    for i, (c, h) in enumerate(ob["boxes"]):
        geoms.append(f'<geom name="col_{nm}_{i}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" group="3" rgba="0.2 0.8 1 0.3"/>')

NL = "\n    "
xml = f"""<mujoco model="umi_table">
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
    <camera name="main" pos="0 -2.0 1.6" xyaxes="1 0 0 0 0.35 0.94"/>
    {NL.join(geoms)}
    {NL.join(bodies)}
  </worldbody>
</mujoco>
"""
open(os.path.join(out, "factory.xml"), "w").write(xml)
print("MJCF wrote", os.path.join(out, "factory.xml"), len(geoms), "geoms")
