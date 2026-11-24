"""blender -b scene.blend --python render_cycles.py -- out.png [samples]  (GPU if available)"""
import bpy, sys
a = sys.argv[sys.argv.index("--") + 1:]
sc = bpy.context.scene
pr = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA"):
    try:
        pr.compute_device_type = t; pr.get_devices()
        if any(d.type == t for d in pr.devices):
            for d in pr.devices: d.use = d.type == t
            sc.cycles.device = "GPU"; break
    except Exception: pass
if len(a) > 1: sc.cycles.samples = int(a[1])
sc.render.filepath = a[0]; sc.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
