"""Collision boxes straight from the source scene (no bake needed).
blender -b scene.blend --python sim/scripts/collision.py -- <builddir>   (updates <builddir>/scene.json["collision"])
"""
import bpy, bmesh, sys, os, json, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1]); T0 = time.time()
VOX = 0.05
KEEP = [x for x in os.environ.get("TABLE_KEEP", "").split(",") if x]
for o in list(bpy.context.scene.objects):
    p_ = o.matrix_world.translation
    if KEEP and o.get("sim") == "dynamic" and o.name not in KEEP and -0.72 < p_.x < 0.52 and -1.87 < p_.y < -1.33 and p_.z > 0.84:
        o.hide_render = True
for spec in [x for x in os.environ.get("MOVE", "").split(";") if x]:
    n_, xy = spec.split(":"); x_, y_ = map(float, xy.split(",")); o = bpy.context.scene.objects[n_]
    o.location.x += x_ - o.matrix_world.translation.x; o.location.y += y_ - o.matrix_world.translation.y
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

def world_bm(o):
    bm = bmesh.new(); bm.from_object(o, dg); bm.transform(o.matrix_world)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    return bm

def islands(bm):
    bm.verts.ensure_lookup_table(); seen = set(); res = []
    for v in bm.verts:
        if v.index in seen: continue
        stack = [v]; comp = []; seen.add(v.index)
        while stack:
            x = stack.pop(); comp.append(tuple(x.co))
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen: seen.add(y.index); stack.append(y)
        res.append(np.array(comp))
    return res

def voxel_boxes(bvh, lo, hi):
    n = np.maximum(np.ceil((hi - lo) / VOX).astype(int), 1); cell = (hi - lo) / n
    occ = np.zeros(n, bool)
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                p = Vector(lo + (np.array([i, j, k]) + 0.5) * cell)
                loc, nor, idx, dist = bvh.find_nearest(p)
                if loc is not None and (dist < VOX * 0.6 or (p - loc).dot(nor) < 0):
                    occ[i, j, k] = True
    used = np.zeros_like(occ); boxes = []
    for i, j, k in zip(*np.nonzero(occ)):
        if used[i, j, k]: continue
        i2 = i
        while i2 + 1 < n[0] and occ[i2 + 1, j, k] and not used[i2 + 1, j, k]: i2 += 1
        j2 = j
        while j2 + 1 < n[1] and (occ[i:i2 + 1, j2 + 1, k] & ~used[i:i2 + 1, j2 + 1, k]).all(): j2 += 1
        k2 = k
        while k2 + 1 < n[2] and (occ[i:i2 + 1, j:j2 + 1, k2 + 1] & ~used[i:i2 + 1, j:j2 + 1, k2 + 1]).all(): k2 += 1
        used[i:i2 + 1, j:j2 + 1, k:k2 + 1] = True
        b0 = lo + np.array([i, j, k]) * cell; b1 = lo + np.array([i2 + 1, j2 + 1, k2 + 1]) * cell
        boxes.append(box(b0, b1))
    return boxes

def box(lo, hi):
    return [((lo + hi) / 2).round(4).tolist(), np.maximum((hi - lo) / 2, 0.002).round(4).tolist()]

col = []
for o in bpy.context.scene.objects:
    if o.type != "MESH" or o.hide_render: continue
    simk = o.get("sim", "static"); n = o.name.lower()
    if simk == "visual" or n.startswith(("exterior", "floor_litter", "cable", "hole_", "peel_", "board_hole", "wall_pattern")):
        continue
    bm = world_bm(o)
    if not bm.verts: bm.free(); continue
    allp = np.array([tuple(v.co) for v in bm.verts])
    if simk == "dynamic":
        boxes = [box(allp.min(0), allp.max(0))]
    else:
        isl = islands(bm)
        if len(isl) > 60: isl = [allp]
        bvh = None; boxes = []
        for pts in isl:
            lo, hi = pts.min(0), pts.max(0); sz = hi - lo
            if sz.max() < 0.03: continue
            if sz.max() > 1.0 and np.prod(np.maximum(sz, VOX)) > 0.05:
                bvh = bvh or BVHTree.FromBMesh(bm)
                vb = voxel_boxes(bvh, lo, hi)
                if 0 < len(vb) < 400: boxes += vb; continue
            boxes.append(box(lo, hi))
    bm.free()
    col.append({"name": o.name, "sim": simk, "boxes": boxes})

p = os.path.join(OUT, "scene.json"); meta = json.load(open(p)) if os.path.exists(p) else {}
meta["collision"] = col; json.dump(meta, open(p, "w"))
top = sorted(((len(c["boxes"]), c["name"]) for c in col), reverse=True)[:8]
print("[collision %.0fs] boxes %d top %s" % (time.time() - T0, sum(len(c["boxes"]) for c in col), top))
