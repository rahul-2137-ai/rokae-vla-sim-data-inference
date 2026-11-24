"""Studio preview of one asset.  blender -b --python asset_preview.py -- <shoe|...> out_prefix"""
import bpy, sys, os, math
from mathutils import Vector
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, "..", "..", "test", "scripts"))
import scene_lib as L
a = sys.argv[sys.argv.index("--") + 1:]
L.init(); sc = bpy.context.scene
def add(me, loc=(0, 0, 0), rot=(0, 0, 0)):
    o = bpy.data.objects.new(me.name, me); o.location = loc; o.rotation_euler = rot; L.COLL.objects.link(o); return o
if a[0] == "shoe":
    import assets_shoe as S
    add(S.court_sneaker(-1, 0.27), (0, 0.08, 0), (0, 0, math.radians(15))); add(S.court_sneaker(1, 0.27), (0.02, -0.08, 0), (0, 0, math.radians(-10)))
    views = {"a": ((0.42, -0.42, 0.30), (0, 0, 0.04)), "top": ((0.0, -0.02, 0.62), (0, 0, 0.03)), "side": ((0.0, -0.60, 0.10), (0, 0, 0.04)), "back": ((-0.50, 0.12, 0.22), (0, 0, 0.04))}
else:
    import assets_props as P
    P.preview(a[0], add); views = P.VIEWS.get(a[0], {"a": ((0.9, -0.9, 0.7), (0, 0, 0.15))})
import bmesh
bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3); me = bpy.data.meshes.new("floor"); bm.to_mesh(me)
me.materials.append(L.simple("pv_floor", (0.55, 0.56, 0.58), 0.5)); add(me)
for n, loc, e, s in (("k", (0.6, -0.8, 1.2), 32, 0.8), ("f", (-0.9, -0.3, 0.8), 10, 1.2), ("r", (-0.2, 0.9, 0.7), 14, 0.8)):
    ld = bpy.data.lights.new(n, "AREA"); ld.energy = e; ld.size = s; o = bpy.data.objects.new(n, ld); o.location = loc
    o.rotation_euler = (Vector((0, 0, 0.05)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); L.COLL.objects.link(o)
w = bpy.data.worlds.new("w"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.10, 0.10, 0.11, 1); sc.world = w
sc.render.engine = "CYCLES"; sc.cycles.samples = 64; sc.cycles.use_denoising = True; sc.render.resolution_x, sc.render.resolution_y = 1100, 800
pr = bpy.context.preferences.addons["cycles"].preferences
try:
    pr.compute_device_type = "OPTIX"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
except Exception: pass
for n, (pos, tgt) in views.items():
    cd = bpy.data.cameras.new(n); cd.lens = 55; co = bpy.data.objects.new(n, cd); L.COLL.objects.link(co)
    co.location = pos; co.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler(); sc.camera = co
    sc.render.filepath = a[1] + "_" + n + ".png"; bpy.ops.render.render(write_still=True)
