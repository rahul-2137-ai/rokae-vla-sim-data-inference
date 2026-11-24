import bpy, sys
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
sc = bpy.context.scene; tgt = Vector([float(x) for x in a[1].split(",")]); pos = Vector([float(x) for x in a[2].split(",")])
cd = bpy.data.cameras.new("c"); cd.lens = float(a[3]) if len(a) > 3 else 50; co = bpy.data.objects.new("c", cd); sc.collection.objects.link(co)
co.location = pos; co.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler(); sc.camera = co
sc.render.resolution_x, sc.render.resolution_y = 1200, 800; sc.cycles.samples = 64; sc.cycles.device = "GPU"
pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
for d in pr.devices: d.use = d.type == "OPTIX"
sc.render.filepath = a[0]; bpy.ops.render.render(write_still=True)
