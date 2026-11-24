"""GPU (OptiX) render of cameras straight to PNG with Blender's Filmic view transform. Runs on a machine with an NVIDIA GPU.
blender -b scene_packed.blend --python render_gpu.py -- <outdir> <pct> <samples> <exposure> cam1 [cam2 ...]
"""
import bpy, sys, os, time

a = sys.argv[sys.argv.index("--") + 1:]
outdir, pct, samples, exposure = a[0], int(a[1]), int(a[2]), float(a[3])
cams = a[4:] or ["cam_main"]
os.makedirs(outdir, exist_ok=True)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
print("DEVICES", [(d.name, d.type, d.use) for d in prefs.devices])
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX"
sc.render.resolution_percentage = pct
sc.view_settings.view_transform = "Filmic"
sc.view_settings.look = "Medium High Contrast"
sc.view_settings.exposure = exposure
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_depth = "8"
for cn in cams:
    sc.camera = bpy.data.objects[cn]
    sc.render.filepath = os.path.join(outdir, cn + ".png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print("RENDERED %s in %.1fs" % (cn, time.time() - t))
