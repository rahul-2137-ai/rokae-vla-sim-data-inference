"""Robot GLB parts -> per-material OBJ (+png) for native MuJoCo.  blender -b --python export_visuals.py
Writes vis/<part>_<k>.obj and vis/visuals.json {part: [{mesh, rgba, texture|null}]}"""
import bpy, os, json, math
import numpy as np
from mathutils import Matrix
H = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(H, "src"); OUT = os.path.join(H, "vis")
os.makedirs(OUT, exist_ok=True)
parts = ["yubi_adapter", "yubi_base", "yubi_left", "yubi_right"] + ["nero_" + l for l in
         ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "flange_link")]
res = {}
for part in parts:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(SRC, part + ".glb"))
    dg = bpy.context.evaluated_depsgraph_get()
    bymat = {}
    for o in bpy.context.scene.objects:
        if o.type != "MESH": continue
        me = o.evaluated_get(dg).to_mesh(); me.transform(o.matrix_world)
        me.transform(Matrix.Rotation(-math.pi / 2, 4, "X"))   # GLBs hold link-frame Z-up coords; undo the importer's Y-up->Z-up
        me.calc_loop_triangles()
        co = np.array([v.co[:] for v in me.vertices])
        uvl = me.uv_layers.active.data if me.uv_layers.active else None
        for t in me.loop_triangles:
            mat = me.materials[t.material_index] if me.materials else None
            key = mat.name if mat else "none"
            b = bymat.setdefault(key, {"mat": mat, "v": [], "uv": []})
            for li, vi in zip(t.loops, t.vertices):
                b["v"].append(co[vi]); b["uv"].append(uvl[li].uv[:] if uvl else (0, 0))
        o.to_mesh_clear()
    out = []
    for k, (key, b) in enumerate(bymat.items()):
        if len(b["v"]) < 3: continue
        rgba, tex, mat = [0.8, 0.8, 0.8, 1], None, b["mat"]
        if mat and mat.use_nodes:
            bs = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs:
                inp = bs.inputs["Base Color"]; rgba = list(inp.default_value)
                if inp.is_linked and inp.links[0].from_node.type == "TEX_IMAGE":
                    img = inp.links[0].from_node.image; tex = f"{part}_{k}.png"
                    img.filepath_raw = os.path.join(OUT, tex); img.file_format = "PNG"; img.save()
                    rgba = [1, 1, 1, 1]
                rgba = [c ** (1 / 2.2) if i < 3 and not tex else c for i, c in enumerate(rgba)]  # linear -> display
        name = f"{part}_{k}"
        V = np.array(b["v"]); UV = np.array(b["uv"]); n = len(V)
        with open(os.path.join(OUT, name + ".obj"), "w") as fh:
            fh.write("".join("v %.5f %.5f %.5f\n" % tuple(x) for x in V))
            fh.write("".join("vt %.5f %.5f\n" % tuple(x) for x in UV))
            fh.write("".join("f %d/%d %d/%d %d/%d\n" % (i, i, i + 1, i + 1, i + 2, i + 2) for i in range(1, n, 3)))
        out.append({"mesh": name, "rgba": [round(c, 3) for c in rgba], "texture": tex, "tris": n // 3})
    res[part] = out
    print("VIS", part, [(o["mesh"], o["tris"], o["texture"]) for o in out], flush=True)
json.dump(res, open(os.path.join(OUT, "visuals.json"), "w"), indent=1)
