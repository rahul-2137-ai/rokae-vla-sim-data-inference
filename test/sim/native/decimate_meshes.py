"""Low-poly copies of a packed scene's visual meshes for training cameras.
blender -b --python decimate_meshes.py -- <pkg_dir> <scene.xml> <out_scene.xml> [ratio]"""
import bpy, os, re, sys, math
a = sys.argv[sys.argv.index("--") + 1:]; pkg, src, dst = a[0], a[1], a[2]; RATIO = float(a[3]) if len(a) > 3 else 0.15
xml = open(os.path.join(pkg, src)).read()
vis_meshes = set(re.findall(r'<geom[^>]*class="vis"[^>]*mesh="([^"]+)"', xml)) | set(re.findall(r'<geom name="vis_[^"]*"[^>]*mesh="([^"]+)"', xml)) \
           | set(re.findall(r'<geom type="mesh" mesh="(dyn_[^"]+)"[^>]*group="1"', xml))
files = dict(re.findall(r'<mesh name="([^"]+)" file="([^"]+)"', xml))
done = {}
for name in sorted(vis_meshes):
    f = files.get(name)
    if not f or f in done: continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    p = os.path.join(pkg, f)
    if f.endswith(".stl"): bpy.ops.import_mesh.stl(filepath=p, axis_forward="Y", axis_up="Z")
    else: bpy.ops.wm.obj_import(filepath=p, forward_axis="Y", up_axis="Z")
    o = bpy.context.selected_objects[0]; nf = len(o.data.polygons)
    if nf < 3000: done[f] = f; continue
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.object.mode_set(mode="OBJECT")
    md = o.modifiers.new("d", "DECIMATE"); md.ratio = max(RATIO, 3000 / nf); bpy.ops.object.modifier_apply(modifier="d")
    out = os.path.splitext(f)[0] + "_lo.obj"
    bpy.ops.wm.obj_export(filepath=os.path.join(pkg, out), export_selected_objects=True, forward_axis="Y", up_axis="Z", export_materials=False, export_normals=True, export_uv=True)
    done[f] = out; print("DEC", name, nf, "->", len(o.data.polygons), flush=True)
for name in vis_meshes:
    f = files.get(name)
    if f and done.get(f, f) != f:
        xml = xml.replace(f'<mesh name="{name}" file="{f}"', f'<mesh name="{name}" file="{done[f]}"')
open(os.path.join(pkg, dst), "w").write(xml); print("WROTE", dst)
