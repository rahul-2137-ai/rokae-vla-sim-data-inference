"""blender -b scene.blend --python pack_blend.py -- out.blend : pack all images so the .blend is self-contained"""
import bpy, sys
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], compress=False)
print("PACKED", len(bpy.data.images))
