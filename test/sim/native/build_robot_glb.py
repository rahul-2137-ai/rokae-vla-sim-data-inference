"""Robot visual model for the web viewer: one empty per MuJoCo body (named like the body), meshes in body-local
Z-up frames, PBR materials. blender -b --python build_robot_glb.py -- robot_visuals.json out.glb"""
import bpy, sys, os, json, math
from mathutils import Vector, Quaternion
a = sys.argv[sys.argv.index("--") + 1:]; vis = json.load(open(a[0])); OUT = a[1]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
def mat(name, base, metal=0.0, rough=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = rough
    return m
LIB = {"powder_blue": mat("powder_blue", (0.055, 0.15, 0.48), 0.0, 0.45), "alu": mat("alu", (0.66, 0.68, 0.70), 1.0, 0.3),
       "caster": mat("caster", (0.02, 0.02, 0.022), 0.0, 0.7), "anod_black": mat("anod_black", (0.02, 0.021, 0.024), 0.6, 0.38),
       "accent": mat("accent", (0.06, 0.065, 0.07), 0.4, 0.45), "bolt": mat("bolt", (0.08, 0.08, 0.085), 1.0, 0.35),
       "rubber": mat("rubber", (0.012, 0.012, 0.012), 0.0, 0.8), "white": mat("white_plastic", (0.78, 0.79, 0.8), 0.0, 0.35),
       "black": mat("black_plastic", (0.025, 0.026, 0.028), 0.0, 0.42), "red": mat("red_plastic", (0.55, 0.03, 0.03), 0.0, 0.38),
       "dark": mat("metal_dark", (0.2, 0.21, 0.22), 1.0, 0.35), "estop_red": mat("estop_red", (0.5, 0.01, 0.01), 0.0, 0.25),
       "yellow": mat("estop_yellow", (0.8, 0.55, 0.02), 0.0, 0.4), "seam": mat("seam", (0.005, 0.005, 0.006), 0.0, 0.9),
       "label": mat("label", (0.7, 0.7, 0.66), 0.0, 0.5), "led": mat("led_green", (0.1, 0.9, 0.3), 0.0, 0.3)}
def pick(o):
    n = o["mesh"]; r, g, b, _ = o["rgba"]; lum = 0.3 * r + 0.59 * g + 0.11 * b
    if n == "lb_base": return LIB["powder_blue"]
    if n == "lb_linear_lift": return LIB["alu"]
    if n.startswith("lb_motor"): return LIB["caster"]
    if n.startswith("basedet_"):
        return LIB.get({"estop_red": "estop_red", "estop_yellow": "yellow", "led_green": "led", "seam": "seam", "bumper": "rubber",
                        "alu": "alu", "label": "label", "port": "black"}.get(n[8:], "black"))
    if n.startswith("chest_"):
        return LIB[{"chest_anodized_black": "anod_black", "chest_accent_grey": "accent", "chest_badge": "alu", "chest_aluminium": "alu",
                    "chest_bolt": "bolt", "chest_rubber": "rubber"}[n]]
    if r > 0.4 and g < 0.25 and b < 0.25: return LIB["red"]
    if lum > 0.55: return LIB["white"]
    if lum > 0.25: return LIB["dark"]
    return LIB["black"]
bodies = {}
for o in vis:
    if o["body"] not in bodies:
        e = bpy.data.objects.new(o["body"], None); sc.collection.objects.link(e); bodies[o["body"]] = e
    before = set(bpy.data.objects)
    if o["file"].endswith(".stl"): bpy.ops.import_mesh.stl(filepath=o["file"], axis_forward="Y", axis_up="Z")
    else: bpy.ops.wm.obj_import(filepath=o["file"], forward_axis="Y", up_axis="Z")
    ob = [x for x in bpy.data.objects if x not in before][0]; ob.name = o["body"] + "__" + o["mesh"]
    if len(ob.data.polygons) > 6000:                     # web budget: decimate heavy CAD meshes
        md = ob.modifiers.new("d", "DECIMATE"); md.ratio = max(0.2, 6000 / len(ob.data.polygons))
        bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier="d")
    ob.rotation_mode = "QUATERNION"; ob.location = Vector(o["pos"]); ob.rotation_quaternion = Quaternion(o["quat"])
    ob.parent = bodies[o["body"]]; ob.data.materials.clear(); ob.data.materials.append(pick(o))
    for p in ob.data.polygons: p.use_smooth = True
    ob.data.use_auto_smooth = True; ob.data.auto_smooth_angle = math.radians(32)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_yup=False, export_apply=True, export_normals=True)
print("ROBOT_GLB", OUT, len(bodies), "bodies")
