"""Step 0 (runs inside Blender on the SOURCE .blend, which is only read):
  blender -b <src.blend> --python prep_blend.py -- <packed_out.blend> <bake_dir>
- packs all images and saves a self-contained copy (the bake never touches the source file)
- writes <bake_dir>/src_objects.json: every dynamic object's world pose + custom props (the bake joins/splits
  meshes and loses rotation and props, make_mjcf_umi.py needs them), plus the scene cameras
- prints convention warnings (lines starting with PREP-WARN)
"""
import bpy, sys, os, json
a = sys.argv[sys.argv.index("--") + 1:]
OUT_BLEND, BAKE = os.path.abspath(a[0]), os.path.abspath(a[1])
os.makedirs(BAKE, exist_ok=True)
sc = bpy.context.scene
warn = lambda *x: print("PREP-WARN", *x, flush=True)

def plain(v):
    if isinstance(v, (str, int, float)): return v
    try: return list(v)
    except TypeError: return v

dyn, names = [], []
for o in sc.objects:
    if o.type not in ("MESH", "CURVE", "SURFACE", "FONT") or o.hide_render: continue
    simk = o.get("sim")
    if simk is None: warn(o.name, "has no 'sim' property -> treated as static")
    elif simk not in ("static", "dynamic", "visual"): warn(o.name, "unknown sim value", simk)
    if not all(ch.isalnum() or ch == "_" for ch in o.name): warn(o.name, "name should be [A-Za-z0-9_] only (and must not end in .001 etc.)")
    if simk == "dynamic":
        if o.type != "MESH": warn(o.name, "dynamic object is not a mesh")
        if o.parent is not None: warn(o.name, "dynamic object is parented; it will be un-parented")
        if any(c.get("sim") != "dynamic" for c in o.children): warn(o.name, "has children that are not dynamic: they stay behind as static objects")
        s = o.matrix_world.to_scale()
        if max(abs(s.x - 1), abs(s.y - 1), abs(s.z - 1)) > 1e-4: warn(o.name, "dynamic object has non-unit scale", tuple(round(v, 4) for v in s))
        mw = o.matrix_world; q = mw.to_quaternion(); t = mw.translation
        props = {k: plain(o[k]) for k in o.keys() if k not in ("_RNA_UI",) and isinstance(plain(o[k]), (int, float, str, list))}
        dyn.append({"name": o.name, "pos": [round(v, 6) for v in t], "quat": [round(v, 7) for v in (q.w, q.x, q.y, q.z)], "props": props})
        names.append(o.name)
for im in bpy.data.images:
    if im.source == "FILE" and not im.packed_file and im.filepath and not os.path.exists(bpy.path.abspath(im.filepath)):
        warn("image file missing:", im.filepath)
cams = {o.name: {"loc": list(o.matrix_world.translation), "rot": list(o.matrix_world.to_euler()), "lens": o.data.lens}
        for o in sc.objects if o.type == "CAMERA"}
json.dump({"dynamic": dyn, "cameras": cams, "source": bpy.data.filepath}, open(os.path.join(BAKE, "src_objects.json"), "w"), indent=1)
try: bpy.ops.file.pack_all()
except Exception as e: warn("pack_all:", e)
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=False, copy=True)
print("PREP dynamic:", ",".join(names), flush=True)
print("PREP wrote", OUT_BLEND, flush=True)
