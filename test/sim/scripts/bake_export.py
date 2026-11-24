"""Bake the Cycles-lit factory into texture atlases and export glTF + collision boxes.

blender -b factory_scene.blend --python sim/scripts/bake_export.py -- <outdir> <quality>
quality: preview (fast, 1k atlases, few samples) | final
"""
import bpy, bmesh, sys, os, json, time, math
import numpy as np
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(a[0]); Q = a[1] if len(a) > 1 else "preview"
os.makedirs(OUT, exist_ok=True)
CFG = {
    "preview": dict(size=1024, shell=40, prop=80, samples=24, fill=0.5),
    "medium": dict(size=4096, shell=100, prop=250, samples=128, fill=0.6),
    "local": dict(size=4096, shell=80, prop=200, samples=64, fill=0.6),
    "final": dict(size=4096, shell=150, prop=300, samples=256, fill=0.55),
}[Q]
EXPOSURE = 0.75
SHELL = ("walls", "floor", "ceiling")
sc = bpy.context.scene
T0 = time.time()
def log(*x): print("[bake %5.0fs]" % (time.time() - T0), *x, flush=True)

# ------------------------------------------------------------------ 1. make everything plain, single-user meshes
for ob in list(sc.objects):
    ob.hide_set(False); ob.hide_render = ob.hide_render  # keep render visibility
bpy.ops.object.select_all(action="DESELECT")
for ob in sc.objects:
    if ob.type in ("CURVE", "MESH", "SURFACE", "FONT") and not ob.hide_render:
        ob.select_set(True)
bpy.context.view_layer.objects.active = next(o for o in sc.objects if o.select_get())
bpy.ops.object.make_single_user(object=True, obdata=True, material=False)
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")   # parented objects (v2.7+) must keep their world placement through join/split
bpy.ops.object.convert(target="MESH")  # applies modifiers, curves -> meshes
# optional task-specific variant: hide dynamic table items not used by the task, move kept ones
KEEP = [x for x in os.environ.get("TABLE_KEEP", "").split(",") if x]
if KEEP:
    for o in list(sc.objects):
        p_ = o.matrix_world.translation
        if o.get("sim") == "dynamic" and o.name not in KEEP and -0.72 < p_.x < 0.52 and -1.87 < p_.y < -1.33 and p_.z > 0.84:
            o.hide_render = True
    log("hidden table items:", sum(1 for o in sc.objects if o.hide_render and o.get("sim") == "dynamic"))
    if os.environ.get("NOSHADOW_KEEP"):
        # movable task objects must not leave baked shadow prints on the table (MuJoCo draws live shadows instead)
        for n_ in KEEP:
            if n_ in sc.objects: sc.objects[n_].visible_shadow = False
        log("task objects cast no baked shadows:", KEEP)
for spec in [x for x in os.environ.get("MOVE", "").split(";") if x]:
    n_, xy = spec.split(":"); x_, y_ = map(float, xy.split(","))
    o = sc.objects[n_]; o.location.x += x_ - o.matrix_world.translation.x; o.location.y += y_ - o.matrix_world.translation.y
    log("moved", n_, "to", round(x_, 3), round(y_, 3))
bpy.context.view_layer.update()
objs = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons)]
log("objects", len(objs))

def cull_exterior(ob, nrays=10):
    """delete faces of shell objects that can't be seen from inside: every ray from them escapes the building"""
    dg = bpy.context.evaluated_depsgraph_get()
    mw = ob.matrix_world; nm = mw.to_3x3().inverted().transposed()
    rng = np.random.default_rng(0)
    bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table()
    dead = []
    for f in bm.faces:
        n = (nm @ f.normal).normalized(); c = mw @ f.calc_center_median() + n * 0.003
        t1 = n.orthogonal().normalized(); t2 = n.cross(t1)
        hit = False
        for i in range(nrays):
            u, v = rng.uniform(0, 1, 2); r = math.sqrt(u) * 0.95; th = 2 * math.pi * v
            d = (n * math.sqrt(1 - r * r) + t1 * (r * math.cos(th)) + t2 * (r * math.sin(th))).normalized()
            if sc.ray_cast(dg, c, d, distance=60.0)[0]:
                hit = True; break
        if not hit: dead.append(f)
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.to_mesh(ob.data); bm.free()
    log("culled", ob.name, len(dead), "faces")

for o in objs:
    if o.name.lower().startswith(("wall", "floor", "ceiling")):
        cull_exterior(o)

def world_area(ob):
    mw = ob.matrix_world
    return sum(((mw @ p.center) * 0 + p.area * mw.to_scale().length / math.sqrt(3) ** 1) for p in ob.data.polygons) if False else \
        sum(p.area for p in ob.data.polygons) * abs(mw.determinant()) ** (2 / 3)

# ------------------------------------------------------------------ 2. assign objects to atlases
S = CFG["size"]; cap_px = S * S * CFG["fill"]
atlases = []  # list of (name, density, [objs])
def is_shell(o):
    n = o.name.lower()
    return (n.startswith(("wall_", "ceiling")) or n == "floor") and "pattern" not in n and o.get("sim", "static") == "static"
def greedy(lst, prefix, dens):
    cur = None
    for o in sorted(lst, key=world_area, reverse=True):
        px = world_area(o) * dens ** 2
        if cur is None or cur[3] + px > cap_px:
            cur = ["%s_%d" % (prefix, sum(1 for x in atlases if x[0].startswith(prefix))), dens, [], 0.0]
            atlases.append(cur)
        cur[2].append(o); cur[3] += px
is_ext = lambda o: o.name.lower().startswith("exterior")
TASK = set(KEEP) if KEEP else set()
if TASK:      # task objects: own high-density atlas (sharp in wrist cameras), hidden while the rest of the scene bakes
    greedy([o for o in objs if o.name in TASK], "task", float(os.environ.get("TASK_DENS", 1200)))
    objs_rest = [o for o in objs if o.name not in TASK]
else:
    objs_rest = objs
greedy([o for o in objs_rest if is_ext(o)], "exterior", CFG["shell"] / 4)
greedy([o for o in objs_rest if is_shell(o) and not is_ext(o)], "shell", CFG["shell"])
greedy([o for o in objs_rest if not is_shell(o) and not is_ext(o)], "props", CFG["prop"])
atlases = [x[:3] for x in atlases]
SIZE = {}
for n, d, l in atlases:   # smallest power-of-two atlas that holds the islands at the target density
    px = sum(world_area(o) for o in l) * d * d / CFG["fill"]
    SIZE[n] = int(min(CFG["size"], max(512, 2 ** math.ceil(math.log2(math.sqrt(px))))))
log("sizes", SIZE)
log("atlases", [(n, len(l)) for n, d, l in atlases])

# ------------------------------------------------------------------ 2b. join each atlas into one mesh (Cycles bakes per object
# and re-syncs the scene for each one, so 300 small props would take ages). Remember the source object per face.
SRC = []   # index -> (name, sim tag)
joined = []
for at in atlases:
    name, dens, lst = at
    for o in lst:
        sid = len(SRC); SRC.append((o.name, o.get("sim", "static")))
        if "_bk_src" in o.data.attributes: o.data.attributes.remove(o.data.attributes["_bk_src"])
        a_ = o.data.attributes.new("_bk_src", "INT", "FACE")
        a_.data.foreach_set("value", [sid] * len(o.data.polygons))
        if "bake" not in o.data.uv_layers: o.data.uv_layers.new(name="bake")
    bpy.ops.object.select_all(action="DESELECT")
    for o in lst: o.select_set(True)
    bpy.context.view_layer.objects.active = lst[0]
    if os.environ.get("NOBAKE"):
        for o in lst:
            if o.name == "shoebox_001_base":
                vs = [o.matrix_world @ v.co for v in o.data.vertices]; import numpy as _n; V_ = _n.array([tuple(v) for v in vs])
                log("PREJOIN box verts", len(V_), "bbox", V_.min(0).round(3), V_.max(0).round(3), "sid", o.data.attributes["_bk_src"].data[0].value, "nfaces", len(o.data.polygons))
    if len(lst) > 1: bpy.ops.object.join()
    j = bpy.context.view_layer.objects.active; j.name = "ATLAS_" + name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # zero-area / sliver faces blow up average_islands_scale and squash every other island into a corner
    bm = bmesh.new(); bm.from_mesh(j.data)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
    bad = [f for f in bm.faces if f.calc_area() < 1e-8]
    bmesh.ops.delete(bm, geom=bad, context="FACES"); bm.to_mesh(j.data); bm.free()
    log("cleaned", name, "removed", len(bad), "degenerate faces")
    at[2] = [j]; joined.append(j)
objs = joined
log("joined", [(o.name, len(o.data.polygons)) for o in objs])

# ------------------------------------------------------------------ 3. UV unwrap + pack per atlas into new UV map "bake"
for name, dens, lst in atlases:
    S = SIZE[name]
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object and bpy.context.object.mode != "OBJECT" else None
    bpy.ops.object.select_all(action="DESELECT")
    for o in lst:
        uv = o.data.uv_layers.get("bake") or o.data.uv_layers.new(name="bake")
        for l in o.data.uv_layers:
            l.active_render = l.name != "bake" and l == o.data.uv_layers[0] or (len(o.data.uv_layers) == 1)
        o.data.uv_layers.active = uv
        o.select_set(True)
    bpy.context.view_layer.objects.active = lst[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=4.0 / S, shape_method="AABB")
    bpy.ops.object.mode_set(mode="OBJECT")
    me = lst[0].data; uv = np.empty(len(me.loops) * 2); me.uv_layers["bake"].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    cov = 0.0
    for p_ in me.polygons:
        q = uv[p_.loop_start:p_.loop_start + p_.loop_total]
        cov += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    log("uv packed", name, "coverage %.2f" % cov)
    src = np.empty(len(me.polygons), np.int32); me.attributes["_bk_src"].data.foreach_get("value", src)
    ua = np.zeros(len(SRC)); wa = np.zeros(len(SRC))
    for p_ in me.polygons:
        q = uv[p_.loop_start:p_.loop_start + p_.loop_total]
        ua[src[p_.index]] += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
        wa[src[p_.index]] += p_.area
    ids = [i for i in np.unique(src) if wa[i] > 1e-6]
    dens = {SRC[i][0]: ua[i] / wa[i] for i in ids}
    med = float(np.median(list(dens.values())))
    out_ = sorted(dens.items(), key=lambda kv: -kv[1] / med)[:4]
    log("density", name, "median %.2e" % med, "top", [(k, round(v / med, 1)) for k, v in out_])
    if os.environ.get("UV_ONLY"): continue

if os.environ.get("UV_ONLY"): sys.exit(0)
# ------------------------------------------------------------------ 4. per-atlas material copies with an active bake image node
c = sc.cycles
c.device = "CPU"
if os.environ.get("BAKE_GPU"):
    pr = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = kind; pr.get_devices()
            devs = [d for d in pr.devices if d.type == kind]
            if devs:
                for d in pr.devices: d.use = d.type == kind
                c.device = "GPU"; log("GPU bake on", kind, [d.name for d in devs]); break
        except Exception as e: log("gpu", kind, e)
c.samples = CFG["samples"]; c.use_adaptive_sampling = False
c.sample_clamp_indirect = 8.0
sc.render.bake.margin = 6; sc.render.bake.margin_type = "EXTEND"
sc.render.bake.use_clear = True
copies = {}
for name, dens, lst in atlases:
    for o in lst:
        if not o.material_slots:
            o.data.materials.append(bpy.data.materials.get("bake_default") or bpy.data.materials.new("bake_default"))
        for s in o.material_slots:
            m = s.material or bpy.data.materials.new("bake_default")
            m.use_nodes = True
            key = (m.name, name)
            if key not in copies:
                mc = m.copy(); mc.name = m.name + "@" + name
                n = mc.node_tree.nodes.new("ShaderNodeTexImage"); n.name = "BAKE_TARGET"
                mc.node_tree.nodes.active = n
                copies[key] = mc
            s.link = "OBJECT" if False else s.link
            s.material = copies[key]

def set_target(name, img):
    for (mn, an), mc in copies.items():
        if an == name:
            n = mc.node_tree.nodes["BAKE_TARGET"]; n.image = img; mc.node_tree.nodes.active = n

def bake(name, lst, kind):
    img = bpy.data.images.new("%s_%s" % (name, kind), S, S, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color" if kind == "normal" else "Linear"
    set_target(name, img)
    bpy.ops.object.select_all(action="DESELECT")
    for o in lst: o.select_set(True)
    bpy.context.view_layer.objects.active = lst[0]
    if kind == "combined":
        c.samples = CFG["samples"]
        bpy.ops.object.bake(type="COMBINED", pass_filter={"DIRECT", "INDIRECT", "DIFFUSE", "GLOSSY", "TRANSMISSION", "EMIT"})
    elif kind == "albedo":
        c.samples = 1
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})
    else:
        c.samples = 1
        bpy.ops.object.bake(type="NORMAL", normal_space="OBJECT")
    return img

def denoise(beauty, albedo):
    """run OIDN through the compositor without rendering the 3D scene"""
    sc.use_nodes = True
    t = sc.node_tree; t.nodes.clear()
    ib = t.nodes.new("CompositorNodeImage"); ib.image = beauty
    ia = t.nodes.new("CompositorNodeImage"); ia.image = albedo
    dn = t.nodes.new("CompositorNodeDenoise"); dn.use_hdr = True
    try: dn.prefilter = "ACCURATE"
    except Exception: pass
    out = t.nodes.new("CompositorNodeComposite")
    t.links.new(ib.outputs[0], dn.inputs["Image"]); t.links.new(ia.outputs[0], dn.inputs["Albedo"])
    t.links.new(dn.outputs[0], out.inputs[0])
    r = sc.render
    r.resolution_x = r.resolution_y = S; r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "32"
    fp = os.path.join(OUT, "_dn.exr"); r.filepath = fp
    t1 = time.time(); bpy.ops.render.render(write_still=True); log("denoise %.1fs" % (time.time() - t1))
    im = bpy.data.images.load(fp); return im

def hable(x):
    A, B, C, D, E, F = 0.22, 0.30, 0.10, 0.20, 0.01, 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F

def save_png(img, path, mask=None):
    px = np.empty(S * S * 4, np.float32); img.pixels.foreach_get(px)
    rgb = px.reshape(S, S, 4)[:, :, :3] * EXPOSURE
    out = np.clip(hable(rgb * 2.0) / hable(np.float32(11.2)), 0, 1)
    out = np.where(out <= 0.0031308, out * 12.92, 1.055 * np.power(out, 1 / 2.4) - 0.055)
    o = bpy.data.images.new("o", S, S, alpha=False)
    o.pixels.foreach_set(np.concatenate([out, np.ones((S, S, 1), np.float32)], 2).ravel())
    o.filepath_raw = path; o.file_format = "PNG"; o.save()

# use the scene camera so render.render() is happy; scene geometry is not rendered (no RenderLayers node)
for name, dens, lst in atlases:
    S = SIZE[name]
    if os.environ.get("NOBAKE"): continue
    for n2, d2, l2 in atlases:
        if n2.startswith("task"): l2[0].hide_render = not name.startswith("task")   # no task-object shadows/AO baked into the table
    t1 = time.time()
    beauty = bake(name, lst, "combined"); log("baked", name, "%.0fs" % (time.time() - t1))
    px = np.empty(S * S * 4, np.float32); beauty.pixels.foreach_get(px)
    bad = ~np.isfinite(px); log("non-finite px", int(bad.sum()))
    px = np.clip(np.nan_to_num(px, nan=0.0, posinf=50.0, neginf=0.0), 0, 50); beauty.pixels.foreach_set(px)
    alb = bake(name, lst, "albedo")
    try:
        dn = denoise(beauty, alb)
    except Exception as e:
        log("denoise failed", e); dn = beauty
    save_png(dn, os.path.join(OUT, name + ".png"))
    log("saved", name)

# ------------------------------------------------------------------ 4b. split atlases back into the original named objects
def split_atlas(j, atlas_name):
    res = []
    me = j.data; src = np.empty(len(me.polygons), np.int32); me.attributes["_bk_src"].data.foreach_get("value", src)
    for sid in np.unique(src):
        name, simk = SRC[int(sid)]
        if os.environ.get("NOBAKE") and name == "shoebox_001_base": log("SPLITDBG box sid", sid, "faces", int((src == sid).sum()))
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        lay = bm.faces.layers.int["_bk_src"]
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[lay] != sid], context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")   # loose verts/edges of other objects
        m2 = bpy.data.meshes.new(name); bm.to_mesh(m2); bm.free()
        o = bpy.data.objects.new(name, m2); sc.collection.objects.link(o)
        o["sim"] = simk; o["atlas"] = atlas_name
        co = np.empty(len(m2.vertices) * 3); m2.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        ctr = (co.min(0) + co.max(0)) / 2; m2.vertices.foreach_set("co", (co - ctr).ravel()); m2.update(); o.location = Vector(ctr)
        res.append(o)
    j.hide_render = True; j.hide_set(True)
    return res

# ------------------------------------------------------------------ 5. collision boxes from mesh islands
def islands(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data); bm.verts.ensure_lookup_table()
    seen = set(); res = []
    for v in bm.verts:
        if v.index in seen: continue
        stack = [v]; comp = []
        seen.add(v.index)
        while stack:
            x = stack.pop(); comp.append(x.co.copy())
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen: seen.add(y.index); stack.append(y)
        res.append(comp)
    bm.free(); return res

split_objs = []
for name, dens, lst in atlases:
    split_objs += [(name, o) for o in split_atlas(lst[0], name)]
objs = [o for n, o in split_objs]
bpy.context.view_layer.update(); log('split into', len(objs))
if os.environ.get("NOBAKE"):
    for o in objs:
        if o.name.startswith(("sneaker_mint_L_001", "shoebox_001", "packing_table")): log("SPLIT", o.name, tuple(round(v, 3) for v in o.matrix_world.translation))
    for name, dens, lst in atlases:
        j = lst[0]; log("ATLAS", name, j.name, "loc", tuple(round(v, 3) for v in j.location), "rot", tuple(round(v, 3) for v in j.rotation_euler), "scale", tuple(round(v, 3) for v in j.scale), "parent", j.parent)
    sys.exit(0)
from mathutils.bvhtree import BVHTree
VOX = 0.05
def voxel_boxes(o, lo, hi):
    """solid voxels of a closed mesh inside [lo,hi], greedily merged into boxes (handles walls with holes, L-shapes...)"""
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    bvh = BVHTree.FromBMesh(bm); bm.free()
    n = np.maximum(np.ceil((hi - lo) / VOX).astype(int), 1)
    occ = np.zeros(n, bool)
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                p = Vector(lo + (np.array([i, j, k]) + 0.5) * (hi - lo) / n)
                loc, nor, idx, dist = bvh.find_nearest(p)
                if loc is not None and (dist < VOX * 0.5 or (p - loc).dot(nor) < 0):
                    occ[i, j, k] = True
    boxes = []; cell = (hi - lo) / n
    used = np.zeros_like(occ)
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if not occ[i, j, k] or used[i, j, k]: continue
                i2 = i
                while i2 + 1 < n[0] and occ[i2 + 1, j, k] and not used[i2 + 1, j, k]: i2 += 1
                j2 = j
                while j2 + 1 < n[1] and (occ[i:i2 + 1, j2 + 1, k] & ~used[i:i2 + 1, j2 + 1, k]).all(): j2 += 1
                k2 = k
                while k2 + 1 < n[2] and (occ[i:i2 + 1, j:j2 + 1, k2 + 1] & ~used[i:i2 + 1, j:j2 + 1, k2 + 1]).all(): k2 += 1
                used[i:i2 + 1, j:j2 + 1, k:k2 + 1] = True
                b0 = lo + np.array([i, j, k]) * cell; b1 = lo + np.array([i2 + 1, j2 + 1, k2 + 1]) * cell
                boxes.append([((b0 + b1) / 2).round(4).tolist(), ((b1 - b0) / 2).round(4).tolist()])
    return boxes

col = []  # collision boxes come from scripts/collision.py (runs on the source scene)

# ------------------------------------------------------------------ 6. single baked material per atlas, keep only the bake UV, export glTF
for name, dens, lst in atlases:
    m = bpy.data.materials.new("baked_" + name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(OUT, name + ".png"))
    nt.links.new(tex.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 1.0; bsdf.inputs["Specular"].default_value = 0.0
    for an, o in split_objs:
        if an != name: continue
        o.data.materials.clear(); o.data.materials.append(m)
        for l in [l for l in o.data.uv_layers if l.name != "bake"]:
            o.data.uv_layers.remove(l)
        if "_bk_src" in o.data.attributes: o.data.attributes.remove(o.data.attributes["_bk_src"])
bpy.ops.object.select_all(action="DESELECT")
for o in objs: o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "factory.glb"), export_format="GLB", use_selection=True,
                          export_extras=True, export_yup=True, export_apply=True, export_texcoords=True,
                          export_normals=True, export_materials="EXPORT", export_image_format="AUTO",
                          export_cameras=False, export_lights=False)
cams = {o.name: {"loc": list(o.location), "rot": list(o.rotation_euler), "lens": o.data.lens}
        for o in sc.objects if o.type == "CAMERA"}
json.dump({"atlases": [[n, d, [o.name for an, o in split_objs if an == n]] for n, d, l in atlases], "collision": col, "cameras": cams,
           "quality": Q, "size": S}, open(os.path.join(OUT, "scene.json"), "w"))
log("DONE")
