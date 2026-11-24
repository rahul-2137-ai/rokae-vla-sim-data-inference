"""Render cameras from the saved .blend to linear EXR, then tone-map to PNG.
blender -b factory_scene.blend --python scripts/render.py -- <outdir> <pct> <samples> <exposure> cam1 [cam2 ...]
"""
import bpy, sys, os, time

a = sys.argv[sys.argv.index("--") + 1:]
outdir, pct, samples, exposure = a[0], int(a[1]), int(a[2]), float(a[3])
cams = a[4:] or ["cam_main"]
os.makedirs(outdir, exist_ok=True)
sc = bpy.context.scene
sc.render.resolution_percentage = pct
sc.cycles.samples = samples
sc.render.threads_mode = "AUTO"
try:
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception as e:
    print("DENOISER unavailable:", e)
    sc.cycles.use_denoising = False
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.exr_codec = "ZIP"


def dump_raw(exr, raw):
    """dump linear float pixels so system python (numpy) can tone-map them"""
    import array
    img = bpy.data.images.load(exr)
    w, h = img.size
    px = array.array("f", [0.0]) * (w * h * 4)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    with open(raw, "wb") as f:
        px.tofile(f)
    open(raw + ".size", "w").write("%d %d" % (w, h))


for cn in cams:
    sc.camera = bpy.data.objects[cn]
    exr = os.path.join(outdir, cn + ".exr")
    sc.render.filepath = exr
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dump_raw(exr, os.path.join(outdir, cn + ".raw"))
    print("RENDERED %s in %.0fs" % (cn, time.time() - t))
