"""MuJoCo <-> robot_sdk bridge: applies SDK commands to the simulated robot and fills SDK state messages.

Arms and grippers: the model's position servos are turned into torque motors and the bridge applies, every physics step,
    tau = mode * (tau_ff + kp * (q_cmd - q) + kd * (dq_cmd - dq)),   clipped to the motor torque limit.
Until the first command arrives each joint holds its start pose with the model's original gains.
Base: cmd_vel is in the robot frame and is rotated into the sim's world-frame velocity actuators; it times out.
Lift: control_height sets the target of the lift's position servo.
Scenes whose base and lift are welded in place (the default ROKAE AR5 scene) ignore cmd_vel / control_height and
report the fixed pose in base_state.

Robots: 'nero' (AgileX Nero arms, shoe factory: native/scene.xml, constants robot_sdk.robot_config) and
'rokae' (ROKAE AR5 arms, UMI table room: umi_env/sim/physics_v2, constants robot_sdk.rokae_config).
"""
import copy
import math
import os
import threading

import mujoco
import numpy as np

import real_box
from robot_sdk import robot_config as rc
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import (BaseState_, GripperCmd_, GripperState_, HeightCmd_, LowCmd_,
                                               LowState_, MotorState_)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SCENE = os.path.join(HERE, "..", "native", "scene.xml")                                # Nero arms, shoe factory
ROKAE_MOBILE_SCENE = os.path.join(PROJECT, "umi_env", "sim", "physics_v2", "build", "scene.xml")  # AR5, base + lift
# The box on the table of the fixed-base AR5 scene (run_sim.py --box):
#   seg  : the real shoe box as rigid strips on fitted spring hinges with one photo skin (the team's T017 box from
#          sim_tests: umi_env/sim/physics_v3, built from physics_v2/build_fixed by build_v3.py; 148 g, 2 mm board).
#          Box type min = new box (lid 80 deg), max = worn box (lid 220 deg). The default.
#   shell: the real shoe box as one bendable cardboard shell (real_box.py), swapped into physics_v2 at load time.
#   old  : physics_v2's rigid hinged box.
# The shoes of every fixed-base scene: shoe v1.1 (ID 59, the team's deformable shoe from sim_tests shoe-v1.1, physics_v3/
# shoe_v1.py, card params/cards/shoe_ID59_v1.json): sole and forefoot on a bend + twist hinge, a sprung toe box, squeezable
# side walls, lace-area tops and tongue that give down and sideways, heel counter and collar on springs; 280 x 100 x 100 mm,
# L 275.1 g, R 279.6 g. The scenes are built by physics_v3/build_v3.py --shoe v1 from physics_v2/build_fixed (camera mount
# kept). The mobile scene (physics_v2/build) still has the earlier one-piece shoe: build_v3.py builds fixed-base scenes only.
PHYSICS_V3 = os.path.join(PROJECT, "umi_env", "sim", "physics_v3")
ROKAE_SCENE = os.path.join(PHYSICS_V3, "build_fixed_shoev1", "scene.xml")   # AR5, fixed base, the earlier rigid box (old / shell)
BOXES = ("seg", "shell", "old")
BOX_TYPES = ("min", "max")
DEFAULT_BOX, DEFAULT_BOX_TYPE = "seg", "min"


def rokae_box_scene(box=DEFAULT_BOX, box_type=DEFAULT_BOX_TYPE):
    """The fixed-base AR5 scene file for a box choice."""
    if box not in BOXES:
        raise ValueError(f"unknown box {box!r}; choose one of: {', '.join(BOXES)}")
    if box == "seg":
        if box_type not in BOX_TYPES:
            raise ValueError(f"unknown box type {box_type!r}; choose one of: {', '.join(BOX_TYPES)}")
        return os.path.join(PHYSICS_V3, f"build_fixed_real_seg_{box_type}_shoev1", "scene.xml")
    return ROKAE_SCENE


DEFAULT_SCENES = {"nero": SCENE, "rokae": rokae_box_scene()}
SEG_ROOT = "rbox_bottom"        # the segmented box's root piece (3 slides + a ball joint); every rbox_* piece hangs on it
LIFT_ZERO_Z = 0.526      # LinearBot: height of the lift body above the robot frame at lift = 0 (same in every scene)
# The 'home' keyframe mirrors the left arm's joint angles onto the right arm, which puts right_joint4 at -1.97 rad,
# outside its range [-1.01, 2.14]: the joint limit snaps it back and the right gripper hits the packing table.
# This right-arm pose (solved by IK) puts the right gripper exactly where the mirror image of the left one is,
# within all joint limits and without contact.
RIGHT_ARM_START = [-2.0444, 0.7444, -0.7606, 1.9703, -2.5133, 0.7002, 0.7507]

# Where the objects start on the table in the ROKAE AR5 scene (run_sim.py --layout). World frame: the robot stands at
# y = -0.66 facing +y, so robot-left is -x; the table top is x +-0.33, y +-0.31 at z = 0.745. Each entry: body ->
# (x, y, yaw in degrees); the height is the one the scene rests it at.
#   bimanual: the box lengthwise at the back of the table (its long side pointing at the robot, flaps folded down
#             along its outside walls: open, the four flaps would reach out 12 cm), the left shoe in front of it on
#             the robot's left, the right shoe in front of it on the robot's right, both lying crosswise (pointing
#             left / right): each arm picks up the shoe on its side and puts it into its half of the box. In front
#             of the box there are 23 cm of table, so a shoe can turn up to ~30 deg from crosswise (ShoeRandomizer
#             draws only what fits); pointing at the robot it would not fit. Every point of a shoe and the arm's
#             half of the box can be reached with the gripper pointing straight down and turned 0-90 deg (teleop
#             IK); the box's far wall is a stretch (6 mm / 27 deg short).
#   original: as the scene is built: the box at the back on the left, both shoes together in front, right of the
#             middle. With the segmented box the scene stands it where the team placed it clear of the robot and the
#             shoes (T015: -0.108, 0.0945, yaw 3 deg), its long side across the table.
#   box_left: the default (2026-12-04). As original, but the box stands lengthwise (long side pointing at the robot).
#             A box entry may give a spot per box type (seg / shell / old), found by grid search at the home pose
#             against the team's T015 rule (>= 25 mm from the robot, >= 20 mm from the shoes):
#               seg  : lid on the outer (robot-left) side, so the side facing the shoes is open for putting them in.
#                      Its lid (80 deg) then reaches over to the left gripper, which fixes x (27 mm from the robot,
#                      whatever y). y -0.10 brings it 23 cm nearer the robot than the first spot (y 0.13), beside the
#                      shoes, 43 mm from the table's front edge (about as near as the table allows); to keep the shoes
#                      clear, both stand 3 cm right of where the scene builds them (30 mm from the box).
#               old  : no lid (four flaps folded down): 53 mm from the robot, 40 mm from the shoes.
#               shell: lid on the inner side: its lid leans 30 deg past upright, and on the outer side it touches the
#                      left gripper or hangs past the table edge wherever it fits. 40 mm from the robot, 71 mm from
#                      the shoes.
ROKAE_LAYOUTS = {
    "bimanual": {"umi_brown_box": (0.0, 0.115, 90.0),
                 "umi_sneaker_L": (-0.165, -0.19, 0.0),
                 "umi_sneaker_R": (0.165, -0.19, 180.0)},
    "original": {},
    "box_left": {"umi_brown_box": {"seg": (-0.09, -0.10, 90.0), "old": (-0.18, 0.05, 90.0), "shell": (-0.16, 0.06, 270.0)},
                 "umi_sneaker_L": (0.075, -0.145, 87.0),                 # as built (0.045, 0.165), 3 cm to the right
                 "umi_sneaker_R": (0.195, -0.145, 93.0)},
}
DEFAULT_LAYOUT = "box_left"
# Folded-down flaps of umi_brown_box: joint -> (start angle, spring rest angle). The spring rest is the hinge's limit
# (folded flat against the outside of the wall); the start is where the flap tip is 1 mm above the table, so the
# spring lays it onto the table instead of starting it inside the table.
BOX_FLAPS_FOLDED = {"umi_brown_box_flap0": (2.6084, 2.8274), "umi_brown_box_flap1": (-1.0373, -1.2566),
                    "umi_brown_box_flap2": (-1.1003, -1.3439), "umi_brown_box_flap3": (0.0, 0.2095)}
_ACTUATORS =[f"left_joint{k}" for k in range(1, 8)] + [f"right_joint{k}" for k in range(1, 8)] + ["left_gripper", "right_gripper"]


# NVIDIA's OpenGL driver draws a mesh with more than ~1M vertices about 30x slower. The baked factory mesh
# vis_props_3 has 1.05M, which made every 640x480 camera image (and every viewer frame) cost ~30 ms instead of ~3 ms.
# Visual-only meshes above this size are therefore split into pieces at load time (same look, no physics change).
MAX_MESH_VERTICES = 300_000
_split_cache = {}


_compiled_cache = {}


def _compiled(scene: str):
    """The scene as built, compiled once per file version (read-only: mesh data for the split and table plans)."""
    key = (os.path.abspath(scene), os.path.getmtime(scene))
    if key not in _compiled_cache:
        _compiled_cache[key] = mujoco.MjSpec.from_file(scene).compile()
    return _compiled_cache[key]


def _mesh_data(m0, mid, fa, fn):
    return {"vert": (m0.mesh_vert[m0.mesh_vertadr[mid]:][:m0.mesh_vertnum[mid]], m0.mesh_face[fa:fa + fn]),
            "texcoord": (m0.mesh_texcoord[m0.mesh_texcoordadr[mid]:][:m0.mesh_texcoordnum[mid]], m0.mesh_facetexcoord[fa:fa + fn]),
            "normal": (m0.mesh_normal[m0.mesh_normaladr[mid]:][:m0.mesh_normalnum[mid]], m0.mesh_facenormal[fa:fa + fn])}


# The UMI table in the AR5 scenes: as built 66.3 cm side to side (x +-0.3315) and 62.1 cm front to back. TABLE_WIDTH widens
# it to both sides alike (run_sim.py --table-width): the top grows, the legs and side bars move out, the cross bars grow,
# and the table's vertices in the baked room mesh move out with them (the rest of that mesh stays). Front to back and the
# height stay. Nearest other furniture: a cardboard box on the floor at x <= -0.434 (11 cm high), so up to ~20 cm extra
# nothing new touches.
TABLE_TOP = "col_umi_table_top_0"
TABLE_WIDTH_BUILT = 0.663
TABLE_WIDTH = 0.86
_table_cache = {}


def _table_plan(scene: str, width: float):
    """Visual mesh geoms carrying the table, with the table's vertices moved out by (width - built) / 2 per side."""
    key = (os.path.abspath(scene), os.path.getmtime(scene), round(width, 6))
    if key in _table_cache:
        return _table_cache[key]
    m0 = _compiled(scene)
    t = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, TABLE_TOP)
    plan = []
    if t >= 0:
        d0 = mujoco.MjData(m0)
        mujoco.mj_kinematics(m0, d0)
        c, (hx, hy, hz) = d0.geom_xpos[t], m0.geom_size[t]
        top_z, grow = c[2] + hz, (width - 2 * hx) / 2
        for g in range(m0.ngeom):
            mid = m0.geom_dataid[g]
            if (m0.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m0.geom_contype[g] or m0.geom_conaffinity[g]
                    or m0.geom_bodyid[g] != 0 or m0.mesh_vertnum[mid] > MAX_MESH_VERTICES):   # (split meshes: not table)
                continue
            R, p = d0.geom_xmat[g].reshape(3, 3), d0.geom_xpos[g]
            data = _mesh_data(m0, mid, m0.mesh_faceadr[mid], m0.mesh_facenum[mid])
            V = np.array(data["vert"][0]); W = V @ R.T + p
            inside = ((np.abs(W[:, 0] - c[0]) < hx + 0.013) & (np.abs(W[:, 1] - c[1]) < hy + 0.013)
                      & (W[:, 2] > 0.005) & (W[:, 2] < top_z + 0.013))            # the table: top, frame and legs
            outer = inside & (np.abs(W[:, 0] - c[0]) > 0.15)                       # its outer parts move out
            if not outer.any():
                continue
            W[outer, 0] += np.sign(W[outer, 0] - c[0]) * grow
            V = (W - p) @ R
            piece = {k: (np.array(v).ravel(), np.asarray(f, dtype=np.int32).ravel()) for k, (v, f) in data.items()}
            piece["vert"] = (V.ravel(), piece["vert"][1])
            plan.append({"geom": m0.geom(g).name, "mesh": m0.mesh(mid).name, "body": 0, "body_name": "",
                         "pos": m0.geom_pos[g].copy(), "quat": m0.geom_quat[g].copy(), "pieces": [piece]})
    _table_cache[key] = plan
    return plan


def _widen_table(spec, scene, width):
    """Widen the table's collision boxes (in spec) and its look (via _table_plan) to `width` m side to side."""
    top = spec.geom(TABLE_TOP)
    if top is None or abs(width - 2 * top.size[0]) < 1e-6:
        return
    grow = (width - 2 * top.size[0]) / 2
    cx = top.pos[0]
    top.size = [top.size[0] + grow, top.size[1], top.size[2]]
    for g in spec.geoms:
        if not g.name.startswith("col_umi_table_frame_"):
            continue
        if g.size[0] > 0.1:                                   # bars running side to side: longer
            g.size = [g.size[0] + grow, g.size[1], g.size[2]]
        elif abs(g.pos[0] - cx) > 0.15:                      # legs and bars at the sides: outwards
            g.pos = [g.pos[0] + math.copysign(grow, g.pos[0] - cx), g.pos[1], g.pos[2]]
    _apply_split(spec, _table_plan(scene, width), suffix="w")


def _split_plan(scene: str):
    """Per oversized visual mesh geom: its placement plus the vertex/face arrays of each piece (cached per file)."""
    key = (os.path.abspath(scene), os.path.getmtime(scene))
    if key in _split_cache:
        return _split_cache[key]
    m0 = _compiled(scene)
    plan = []
    for g in range(m0.ngeom):
        mid = m0.geom_dataid[g]
        if (m0.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m0.geom_contype[g] or m0.geom_conaffinity[g]
                or m0.mesh_vertnum[mid] <= MAX_MESH_VERTICES):
            continue
        fa, fn = m0.mesh_faceadr[mid], m0.mesh_facenum[mid]
        data = {"vert": (m0.mesh_vert[m0.mesh_vertadr[mid]:][:m0.mesh_vertnum[mid]], m0.mesh_face[fa:fa + fn]),
                "texcoord": (m0.mesh_texcoord[m0.mesh_texcoordadr[mid]:][:m0.mesh_texcoordnum[mid]], m0.mesh_facetexcoord[fa:fa + fn]),
                "normal": (m0.mesh_normal[m0.mesh_normaladr[mid]:][:m0.mesh_normalnum[mid]], m0.mesh_facenormal[fa:fa + fn])}
        n = -(-int(m0.mesh_vertnum[mid]) // MAX_MESH_VERTICES)
        while True:                                       # enough pieces that each stays under the limit
            pieces = []
            for faces in np.array_split(np.arange(fn), n):
                piece = {}
                for kind, (values, face_idx) in data.items():
                    used, local = np.unique(face_idx[faces], return_inverse=True)
                    piece[kind] = (np.array(values[used]).ravel(), local.astype(np.int32).ravel())
                pieces.append(piece)
            if max(len(p["vert"][0]) // 3 for p in pieces) <= MAX_MESH_VERTICES:
                break
            n += 1
        plan.append({"geom": m0.geom(g).name, "mesh": m0.mesh(mid).name, "body": int(m0.geom_bodyid[g]),
                     "body_name": m0.body(m0.geom_bodyid[g]).name,
                     "pos": m0.geom_pos[g].copy(), "quat": m0.geom_quat[g].copy(), "pieces": pieces})
    _split_cache[key] = plan
    return plan


def _apply_split(spec, plan, suffix="part"):
    for p in plan:
        g = spec.geom(p["geom"])
        if g is None:                                         # (already replaced by another plan)
            continue
        material, rgba, group = g.material, list(g.rgba), g.group
        spec.delete(g)
        if not any(other.meshname == p["mesh"] for other in spec.geoms):
            spec.delete(spec.mesh(p["mesh"]))
        body = spec.worldbody if p["body"] == 0 else spec.body(p["body_name"])
        for k, piece in enumerate(p["pieces"]):
            name = f"{p['mesh']}_{suffix}{k}"
            spec.add_mesh(name=name, uservert=piece["vert"][0], userface=piece["vert"][1],
                          usertexcoord=piece["texcoord"][0], userfacetexcoord=piece["texcoord"][1],
                          usernormal=piece["normal"][0], userfacenormal=piece["normal"][1],
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(name=f"{p['geom']}_{suffix}{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                          material=material, rgba=rgba, group=group, contype=0, conaffinity=0, mass=0,
                          pos=p["pos"], quat=p["quat"])


def load_sim(scene: str = None, robot: str = "nero", layout: str = None, box: str = None,
             box_type: str = DEFAULT_BOX_TYPE, box_mesh: float = real_box.MESH, table_width: float = TABLE_WIDTH):
    """Load a scene for the robot (default scene per robot) and reset it to the 'home' keyframe.

    table_width (rokae only): the UMI table's size side to side, m (TABLE_WIDTH; TABLE_WIDTH_BUILT = as built).

    box (rokae only, see BOXES): None = what the scene file has ('seg' for the default scene). 'shell' swaps the
           scene's rigid box for the one-sheet shell (real_box.py; mesh size box_mesh m) at load time, which switches
           the scene to integrator 'discrete' and noslip off. To get 'seg' or 'old', load rokae_box_scene(box, box_type).

    nero : physics settings as in native/pack_bimanual.py; the right arm starts at RIGHT_ARM_START.
    rokae: physics settings come from the scene file. The objects are put where `layout` says (ROKAE_LAYOUTS, default
           DEFAULT_LAYOUT). MuJoCo's sleeping is switched on and the loose objects are left to settle (and fall asleep)
           before this returns, with the clock then reset to 0.
    """
    if robot not in DEFAULT_SCENES:
        raise ValueError(f"unknown robot {robot!r}; choose one of: {', '.join(DEFAULT_SCENES)}")
    layout = layout or DEFAULT_LAYOUT
    if robot == "rokae" and layout not in ROKAE_LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; choose one of: {', '.join(ROKAE_LAYOUTS)}")
    if robot == "rokae" and box is not None and scene is None:
        scene = rokae_box_scene(box, box_type)
    scene = scene or DEFAULT_SCENES[robot]
    spec = mujoco.MjSpec.from_file(scene)
    _apply_split(spec, _split_plan(scene))
    if robot == "rokae":
        _widen_table(spec, scene, table_width)
    if robot == "rokae" and box == "shell":
        _swap_in_real_box(spec, layout, box_mesh)
    elif robot == "rokae" and os.path.abspath(scene) == os.path.abspath(ROKAE_SCENE):
        # old box: physics_v2's own settings (build_v3.py wrote the scene with integrator discrete and no noslip)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.noslip_iterations = 4
    m = spec.compile()
    if robot == "rokae":
        return _prepare_rokae(m, layout)
    m.opt.timestep = 0.002; m.opt.iterations = 50; m.opt.ls_iterations = 20
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10; m.opt.noslip_iterations = 4
    box = m.body("shoebox_001_base").id                 # empty shoebox ~0.25 kg, cardboard-on-ply friction
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == box and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_friction[g][0] = 1.0
    if m.body_mass[box] > 0:
        s = 0.25 / m.body_mass[box]; m.body_mass[box] *= s; m.body_inertia[box] *= s
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    for k, q in enumerate(RIGHT_ARM_START):
        name = f"right_joint{k + 1}"
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
        d.ctrl[m.actuator(name).id] = q
    mujoco.mj_forward(m, d)
    return m, d


def _swap_in_real_box(spec, layout, mesh):
    """Replace the rigid umi_brown_box with the real shoe box shell, where the layout (or else the scene) puts it."""
    old = spec.body(real_box.NAME)
    if real_box.NAME in ROKAE_LAYOUTS[layout]:
        x, y, yaw = _spot(ROKAE_LAYOUTS[layout][real_box.NAME], "shell")
        yaw = math.radians(yaw)
    else:                                                   # where the scene has it
        x, y = old.pos[0], old.pos[1]
        qw, qx, qy, qz = old.quat
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    z = old.pos[2]                                          # the table top: the rigid box's bottom rests there
    spec.delete(old)
    real_box.add_real_box(spec, (x, y, z), yaw, mesh=mesh)


def _apply_layout(m, d, layout):
    """Put the objects of ROKAE_LAYOUTS[layout] in place (bodies the scene does not have are skipped); with the box
    in the middle, fold its flaps down. Call after resetting to the keyframe, before settling."""
    kind = ("shell" if real_box.flex_id(m) >= 0 else
            "seg" if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0 else "old")
    placed = {body: _spot(spot, kind) for body, spot in ROKAE_LAYOUTS[layout].items()}
    for body, (x, y, yaw) in placed.items():
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        if b < 0 or m.body_jntnum[b] < 1 or m.jnt_type[m.body_jntadr[b]] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        a = m.jnt_qposadr[m.body_jntadr[b]]
        h = math.radians(yaw) / 2
        d.qpos[a:a + 2] = (x, y)                              # the height stays: the scene rests it on the table
        d.qpos[a + 3:a + 7] = (math.cos(h), 0.0, 0.0, math.sin(h))
        d.qvel[m.jnt_dofadr[m.body_jntadr[b]]:][:6] = 0.0
    if "umi_brown_box" in placed and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0:
        _place_seg_box(m, d, *placed["umi_brown_box"])        # its own lid and flaps: nothing to fold
    elif "umi_brown_box" in placed:
        for joint, (start, rest) in BOX_FLAPS_FOLDED.items():
            if _has_joint(m, joint):
                a = m.jnt_qposadr[m.joint(joint).id]
                d.qpos[a], m.qpos_spring[a] = start, rest


def _spot(spot, kind):
    """A layout entry's (x, y, yaw): the same for every box type, or one per box type ({"seg": ..., "old": ...})."""
    return spot[kind] if isinstance(spot, dict) else spot


def _place_seg_box(m, d, x, y, yaw_deg):
    """Stand the segmented box with its bottom centre at (x, y) on the table, turned to yaw_deg (yaw 0: long side along
    world x, lid hinged on the +y wall), and its 1 g name holder `umi_brown_box` with it (they are tied by connect
    constraints, so they must move together). Its pieces hang on SEG_ROOT, so moving the root moves the whole box."""
    b = m.body(SEG_ROOT).id
    adr = m.jnt_qposadr[m.body_jntadr[b]]                    # slide x, slide y, slide z, ball (qw qx qy qz)
    yaw0 = 2 * math.atan2(m.body_quat[b][3], m.body_quat[b][0])
    c, s_ = math.cos(yaw0), math.sin(yaw0)                    # the slides run along the root's own (turned) x and y axes
    dx, dy = x - m.body_pos[b][0], y - m.body_pos[b][1]
    d.qpos[adr:adr + 3] = (c * dx + s_ * dy, -s_ * dx + c * dy, 0.0)
    h = (math.radians(yaw_deg) - yaw0) / 2
    d.qpos[adr + 3:adr + 7] = (math.cos(h), 0.0, 0.0, math.sin(h))
    d.qvel[m.jnt_dofadr[m.body_jntadr[b]]:][:6] = 0.0
    # the name holder: its free joint is already set to (x, y, yaw) by the layout loop above


def _subtree_corners(m, d, body, collide_only=True):
    """The world corners of the bounding boxes of a body's geoms, its child bodies included (n x 3)."""
    root, pts = m.body(body).id, []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b != 0 and b != root:
            b = m.body_parentid[b]
        if b != root or (collide_only and not (m.geom_contype[g] or m.geom_conaffinity[g])):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        pts += [p + R @ (c + np.array(s) * h) for s in ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
                                                         (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1))]
    return np.array(pts)


def _subtree_bounds(m, d, body, collide_only=True):
    """World axis-aligned bounds of a body's geoms, its child bodies included (lo, hi). For the real shell box (no
    body of that name) the bounds of its vertices, grown by half the board thickness."""
    if body == real_box.NAME and real_box.flex_id(m) >= 0:
        pts = real_box.points(m, d)
        return pts.min(axis=0) - real_box.T / 2, pts.max(axis=0) + real_box.T / 2
    if body == real_box.NAME and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0:
        body = SEG_ROOT                                       # the holder carries only collision-free copies of the old box
    pts = _subtree_corners(m, d, body, collide_only)
    return pts.min(axis=0), pts.max(axis=0)


def _rect_corners(c, h, yaw):
    """The 4 corners of a rectangle with centre c, half sizes h, turned by yaw (rad)."""
    cs, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[cs, -sn], [sn, cs]])
    return np.array([np.asarray(c) + R @ (np.array(s) * h) for s in ((-1, -1), (-1, 1), (1, 1), (1, -1))])


def _rects_apart(a, b, gap):
    """True if two rectangles ((centre, half sizes, yaw) each) are at least `gap` apart (separating axes)."""
    pa, pb = _rect_corners(*a), _rect_corners(*b)
    for yaw in (a[2], b[2]):
        for axis in (np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])):
            qa, qb = pa @ axis, pb @ axis
            if qa.max() + gap <= qb.min() or qb.max() + gap <= qa.min():
                return True
    return False


class ShoeRandomizer:
    """A new random start for the two shoes at every reset (run_sim.py: at launch and on Backspace; off with
    --no-randomize): each shoe lands within +-jitter m of its layout spot (x and y), turned by up to +-yaw degrees
    (180 = any direction), and half of the time the two shoes are swapped (the left shoe starts on the right spot and
    the right one on the left). A draw that would put a shoe over the table edge, into the box or into the other shoe
    is thrown away and drawn again; the box stays where it is. Same seed, same sequence of tables."""

    SHOES = ("umi_sneaker_L", "umi_sneaker_R")
    BOX = "umi_brown_box"
    TABLE_MARGIN, BOX_GAP, SHOE_GAP = 0.01, 0.005, 0.01         # m kept to the table edge / the box / the other shoe
    TRIES = 500             # (bimanual layout, +-3 cm, any direction: about 1 draw in 6 fits)

    def __init__(self, m, d_start, jitter=0.03, yaw=180.0, swap=True, seed=None):
        self.m, self.jitter, self.yaw, self.swap = m, float(jitter), math.radians(yaw), bool(swap)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.slots, self.half, self._adr = [], {}, {}
        for n in self.SHOES:
            b = m.body(n).id
            a = m.jnt_qposadr[m.body_jntadr[b]]
            self._adr[n] = (a, m.jnt_dofadr[m.body_jntadr[b]])
            x, y, _, qw, qx, qy, qz = d_start.qpos[a:a + 7]
            self.slots.append((float(x), float(y), math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
            pts = _subtree_corners(m, d_start, n)                            # footprint in the shoe's own frame
            R, p = d_start.xmat[b].reshape(3, 3), d_start.xpos[b]
            loc = (pts - p) @ R
            self.half[n] = np.array([max(-loc[:, 0].min(), loc[:, 0].max()), max(-loc[:, 1].min(), loc[:, 1].max())])
        t = m.geom("col_umi_table_top_0").id
        self.table = (d_start.geom_xpos[t][:2].copy(), m.geom_size[t][:2].copy())
        lo, hi = _subtree_bounds(m, d_start, self.BOX)
        self.box = ((lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2, 0.0)
        self.last = None                                          # (swapped, {shoe: (x, y, yaw)}) of the last apply()

    def fits(self, poses):
        """True if the shoes at `poses` {shoe: (x, y, yaw)} are on the table, clear of the box and of each other."""
        rects = {n: (np.array(p[:2]), self.half[n], p[2]) for n, p in poses.items()}
        c, size = self.table
        for r in rects.values():
            corners = _rect_corners(*r) - c
            if np.any(np.abs(corners) > size - self.TABLE_MARGIN) or not _rects_apart(r, self.box, self.BOX_GAP):
                return False
        return _rects_apart(rects[self.SHOES[0]], rects[self.SHOES[1]], self.SHOE_GAP)

    def draw(self):
        """(swapped, {shoe: (x, y, yaw)}): a random start that fits; the layout's own if none fits in TRIES draws."""
        for _ in range(self.TRIES):
            swapped = self.swap and self.rng.random() < 0.5
            slots = self.slots[::-1] if swapped else self.slots
            poses = {}
            for n, (x, y, yaw) in zip(self.SHOES, slots):
                dx, dy, dyaw = self.rng.uniform(-1, 1, 3) * (self.jitter, self.jitter, self.yaw)
                poses[n] = (x + dx, y + dy, yaw + dyaw)
            if self.fits(poses):
                return swapped, poses
        return False, dict(zip(self.SHOES, self.slots))

    def apply(self, d):
        """Put the shoes at a new draw in `d` (the height stays; at rest). Returns (swapped, poses)."""
        self.last = swapped, poses = self.draw()
        for n, (x, y, yaw) in poses.items():
            a, v = self._adr[n]
            d.qpos[a:a + 2] = (x, y)
            d.qpos[a + 3:a + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            d.qvel[v:v + 6] = 0.0
        return self.last

    def describe(self, result=None):
        """One line about a draw (default: the last one), e.g. for the terminal."""
        swapped, poses = result or self.last
        parts = ["shoes swapped (L on the right)" if swapped else "shoes not swapped"]
        slots = self.slots[::-1] if swapped else self.slots
        for n, (x, y, yaw), (x0, y0, yaw0) in zip(self.SHOES, (poses[k] for k in self.SHOES), slots):
            turn = math.degrees((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
            parts.append(f"{n[-1]} shoe at ({x * 100:+.1f}, {y * 100:+.1f}) cm turned {turn:+.0f} deg")
        return ", ".join(parts)


# The real shoe box glows a little: its materials get this emission (the strength of MuJoCo's selection glow,
# visual/global/glow). In this dim room (headlight 0.22 ambient + 0.12 diffuse, two faint ceiling lights) the box
# otherwise looked dark brown and only turned bright while selected (clicked) in the viewer; now it always looks as
# bright as it does then, in the viewer and in the camera images alike.
BOX_EMISSION = 0.3


def _box_materials(m):
    """The real box's materials: rbox_* (segmented box: photo atlas outside, kraft inside) and the shell's material."""
    return [k for k in range(m.nmat)
            if m.material(k).name.startswith("rbox_") or m.material(k).name.endswith("brown_box_mat")]


def _prepare_rokae(m, layout=DEFAULT_LAYOUT, settle_max=3.0):
    m.mat_emission[_box_materials(m)] = BOX_EMISSION
    # The UMI room has 24 loose objects (20 are spare shoe/box variants parked metres away) resting in ~600 contacts,
    # which cost ~6 ms per 2 ms step: a third of real time. Asleep, an object costs nothing; it wakes on the step
    # something awake (a gripper, a pushed shoe) touches it. The flag must be set before any MjData is created.
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    _apply_layout(m, d, layout)
    mujoco.mj_forward(m, d)
    never = sum(1 for t in range(m.ntree) if m.tree_sleep_policy[t] in (mujoco.mjtSleepPolicy.mjSLEEP_AUTO_NEVER,
                                                                         mujoco.mjtSleepPolicy.mjSLEEP_NEVER))
    while d.ntree_awake > never and d.time < settle_max:     # the arms (actuated) never sleep
        mujoco.mj_step(m, d)
    d.time = 0.0
    return m, d


def _has_joint(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0


class SimBridge:
    def __init__(self, m, d, cfg=rc):
        """cfg: the robot's constants module (robot_sdk.robot_config for Nero, robot_sdk.rokae_config for the AR5)."""
        self.m, self.d, self.cfg = m, d, cfg
        names = cfg.JOINT_NAMES + cfg.GRIPPER_JOINT_NAMES      # 16 motors: 14 arm joints, then 2 grippers
        self._qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        self._dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
        self._act = np.array([m.actuator(n).id for n in _ACTUATORS])
        self._tau_max = np.array(list(cfg.JOINT_TAU_MAX) + [cfg.GRIPPER_TAU_MAX] * cfg.NUM_GRIPPER, dtype=float)
        for a, tmax in zip(self._act, self._tau_max):           # position servo -> torque motor (ctrl = N*m)
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_gainprm[a][:] = 0; m.actuator_gainprm[a][0] = 1
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_biasprm[a][:] = 0
            m.actuator_ctrlrange[a] = (-tmax, tmax)
        # command arrays (mode, q, dq, tau, kp, kd) for the 16 motors; start by holding the current pose
        self._kp0 = np.array(list(cfg.JOINT_KP) + [cfg.GRIPPER_KP] * cfg.NUM_GRIPPER, dtype=float)
        self._kd0 = np.array(list(cfg.JOINT_KD) + [cfg.GRIPPER_KD] * cfg.NUM_GRIPPER, dtype=float)
        self._cmd = self._hold_current_pose()
        self._vel = None                                         # (vx, vy, wz, sim time received)
        self._lock = threading.Lock()
        self._pubs = None
        self._subs = []
        self._ignored_topics = set()
        self._height = None                                      # lift target (mobile scenes only)
        # base and lift: a scene may have them welded in place (no joints); then only their pose is reported
        self.mobile = all(_has_joint(m, k) for k in ("base_x", "base_y", "base_yaw", "lift"))
        if self.mobile:
            self._init_base_and_lift()
        else:
            self._robot_body, self._lift_body = m.body("robot").id, m.body("lift").id
        self._height0 = self._height
        self._start = copy.copy(d)                               # the start state, for reset()
        self.randomizer = None                                   # a ShoeRandomizer: new shoe poses at every reset()
        self.last_reset = None                                   # what the last reset() drew (swapped, poses), or None

    def randomize_shoes(self, jitter=0.03, yaw=180.0, swap=True, seed=None):
        """From now on every reset() (and the first call of it) puts the shoes at a new random start: see
        ShoeRandomizer. Returns the randomizer."""
        self.randomizer = ShoeRandomizer(self.m, self._start, jitter=jitter, yaw=yaw, swap=swap, seed=seed)
        return self.randomizer

    def _hold_current_pose(self):
        """Command arrays (mode, q, dq, tau, kp, kd) for the 16 motors that hold the current pose, default gains."""
        n = len(self._qadr)
        return dict(mode=np.ones(n), q=self.d.qpos[self._qadr].copy(), dq=np.zeros(n), tau=np.zeros(n),
                    kp=self._kp0.copy(), kd=self._kd0.copy())

    def reset(self, time=None):
        """Put the robot and every object back to the start state and hold the start pose, as at launch; with
        randomize_shoes() on, the shoes get a new random start instead (self.last_reset says where).

        Commands received before the reset are dropped (a client that keeps publishing takes over again).
        The clock is set to `time` (default: unchanged) rather than back to 0, so state ticks and camera frame ids
        keep counting up. Call it from the thread that steps the physics.
        """
        d = self.d
        t = d.time if time is None else time
        mujoco.mj_copyData(d, self.m, self._start)             # also restores which objects are asleep
        d.time = t
        self.last_reset = None
        if self.randomizer is not None:
            self.last_reset = self.randomizer.apply(d)         # the moved shoes wake up here and settle (<1 s) live
            mujoco.mj_forward(self.m, d)
        with self._lock:
            self._cmd = self._hold_current_pose()
            self._vel = None
            self._height = self._height0
        self._mode = self._cmd["mode"]

    def _init_base_and_lift(self):
        m, d, cfg = self.m, self.d, self.cfg
        self._base = {k: m.joint(k).id for k in ("base_x", "base_y", "base_yaw")}
        self._base_q = {k: m.jnt_qposadr[j] for k, j in self._base.items()}
        self._base_v = {k: m.jnt_dofadr[j] for k, j in self._base.items()}
        self._base_act = [m.actuator(k).id for k in ("base_vx", "base_vy", "base_wz")]
        self._lift_q, self._lift_v = m.jnt_qposadr[m.joint("lift").id], m.jnt_dofadr[m.joint("lift").id]
        self._lift_act = m.actuator("lift").id
        self._height = float(d.ctrl[self._lift_act])            # keyframe target until control_height arrives
        # the lift's position servo carries the chest and arm bases (arm links have gravcomp), so without help it
        # sags load/kp (~6 mm); offset its target by that much so the commanded height is the height reached
        lift_body = m.body("lift").id
        load = sum(m.body_mass[b] * (1 - m.body_gravcomp[b]) for b in range(m.nbody) if self._below(b, lift_body))
        self._lift_ff = load * abs(m.opt.gravity[2]) / m.actuator_gainprm[self._lift_act][0]
        m.actuator_ctrlrange[self._lift_act][1] = cfg.HEIGHT_MAX + self._lift_ff

    # ---- commands (called from DDS threads or directly) ---------------------------------------------------------
    def on_low_cmd(self, msg: LowCmd_):
        self._store(msg.motor_cmd, slice(0, self.cfg.NUM_MOTOR))

    def on_gripper_cmd(self, msg: GripperCmd_):
        self._store(msg.motor_cmd, slice(self.cfg.NUM_MOTOR, self.cfg.NUM_MOTOR + self.cfg.NUM_GRIPPER))

    def _store(self, motor_cmds, sl):
        new = {k: np.array([getattr(c, k) for c in motor_cmds], dtype=float) for k in self._cmd}
        if not all(np.all(np.isfinite(v)) for v in new.values()):
            return
        new["mode"] = (new["mode"] != 0).astype(float)
        with self._lock:
            for k, v in new.items():
                self._cmd[k][sl] = v

    def on_cmd_vel(self, msg: Twist_):
        if not self.mobile:
            return self._ignore(self.cfg.TOPIC_CMD_VEL)
        v = (msg.linear.x, msg.linear.y, msg.angular.z)
        if all(math.isfinite(x) for x in v):
            with self._lock:
                self._vel = (*v, self.d.time)

    def on_height(self, msg: HeightCmd_):
        if not self.mobile:
            return self._ignore(self.cfg.TOPIC_CONTROL_HEIGHT)
        if math.isfinite(msg.height):
            with self._lock:
                self._height = min(max(float(msg.height), self.cfg.HEIGHT_MIN), self.cfg.HEIGHT_MAX)

    def _ignore(self, topic):
        with self._lock:
            first = topic not in self._ignored_topics
            self._ignored_topics.add(topic)
        if first:
            print(f"note: this simulation has its base and lift fixed in place, so {topic} is ignored "
                  "(start it with --mobile for a moving base and lift)", flush=True)

    # ---- every physics step --------------------------------------------------------------------------------------
    def apply(self):
        d = self.d
        with self._lock:
            c = {k: v.copy() for k, v in self._cmd.items()}
            vel, height = self._vel, self._height
        q, dq = d.qpos[self._qadr], d.qvel[self._dadr]
        tau = c["mode"] * (c["tau"] + c["kp"] * (c["q"] - q) + c["kd"] * (c["dq"] - dq))
        d.ctrl[self._act] = np.clip(tau, -self._tau_max, self._tau_max)
        self._mode = c["mode"]
        if self.mobile:
            self._apply_base_and_lift(vel, height)

    def _apply_base_and_lift(self, vel, height):
        d, cfg = self.d, self.cfg
        if vel is None or d.time - vel[3] > cfg.CMD_VEL_TIMEOUT:
            vx = vy = wz = 0.0
        else:
            vx, vy, wz = vel[:3]
            speed = math.hypot(vx, vy)
            if speed > cfg.MAX_LINEAR_SPEED:
                vx, vy = vx * cfg.MAX_LINEAR_SPEED / speed, vy * cfg.MAX_LINEAR_SPEED / speed
            wz = min(max(wz, -cfg.MAX_ANGULAR_SPEED), cfg.MAX_ANGULAR_SPEED)
        yaw = d.qpos[self._base_q["base_yaw"]]
        cy, sy = math.cos(yaw), math.sin(yaw)
        d.ctrl[self._base_act] = (cy * vx - sy * vy, sy * vx + cy * vy, wz)
        d.ctrl[self._lift_act] = height + self._lift_ff

    def _below(self, body, ancestor):
        while body != 0:
            if body == ancestor:
                return True
            body = self.m.body_parentid[body]
        return False

    # ---- state ---------------------------------------------------------------------------------------------------
    def _tick(self):
        return int(round(self.d.time * 1000))

    def _motor_states(self, idx):
        d = self.d
        mode = getattr(self, "_mode", self._cmd["mode"])
        return [MotorState_(mode=int(mode[i]), q=float(d.qpos[self._qadr[i]]), dq=float(d.qvel[self._dadr[i]]),
                            ddq=float(d.qacc[self._dadr[i]]), tau_est=float(d.actuator_force[self._act[i]]))
                for i in idx]

    def low_state(self) -> LowState_:
        return LowState_(tick=self._tick(), motor_state=self._motor_states(range(self.cfg.NUM_MOTOR)))

    def gripper_state(self) -> GripperState_:
        n, g = self.cfg.NUM_MOTOR, self.cfg.NUM_GRIPPER
        return GripperState_(tick=self._tick(), motor_state=self._motor_states(range(n, n + g)))

    def base_state(self) -> BaseState_:
        d = self.d
        if not self.mobile:                                      # welded in place: the fixed pose, no motion
            p, R = d.xpos[self._robot_body], d.xmat[self._robot_body]
            return BaseState_(tick=self._tick(), x=float(p[0]), y=float(p[1]), yaw=float(math.atan2(R[3], R[0])),
                              vx=0.0, vy=0.0, wz=0.0, height=float(self.m.body_pos[self._lift_body][2] - LIFT_ZERO_Z),
                              dheight=0.0)
        yaw = float(d.qpos[self._base_q["base_yaw"]])
        vxw, vyw = d.qvel[self._base_v["base_x"]], d.qvel[self._base_v["base_y"]]
        cy, sy = math.cos(yaw), math.sin(yaw)
        return BaseState_(tick=self._tick(), x=float(d.qpos[self._base_q["base_x"]]), y=float(d.qpos[self._base_q["base_y"]]),
                          yaw=yaw, vx=float(cy * vxw + sy * vyw), vy=float(-sy * vxw + cy * vyw),
                          wz=float(d.qvel[self._base_v["base_yaw"]]),
                          height=float(d.qpos[self._lift_q]), dheight=float(d.qvel[self._lift_v]))

    # ---- DDS -----------------------------------------------------------------------------------------------------
    def start_dds(self):
        """Subscribe to the command topics and create the state publishers (call ChannelFactoryInitialize first)."""
        from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
        rc = self.cfg
        for topic, typ, handler in ((rc.TOPIC_LOW_CMD, LowCmd_, self.on_low_cmd),
                                    (rc.TOPIC_GRIPPER_CMD, GripperCmd_, self.on_gripper_cmd),
                                    (rc.TOPIC_CMD_VEL, Twist_, self.on_cmd_vel),
                                    (rc.TOPIC_CONTROL_HEIGHT, HeightCmd_, self.on_height)):
            sub = ChannelSubscriber(topic, typ); sub.Init(handler); self._subs.append(sub)
        self._pubs = []
        for topic, typ, make in ((rc.TOPIC_LOW_STATE, LowState_, self.low_state),
                                 (rc.TOPIC_GRIPPER_STATE, GripperState_, self.gripper_state),
                                 (rc.TOPIC_BASE_STATE, BaseState_, self.base_state)):
            pub = ChannelPublisher(topic, typ); pub.Init(); self._pubs.append((pub, make))

    def publish(self):
        for pub, make in self._pubs:
            pub.Write(make())
