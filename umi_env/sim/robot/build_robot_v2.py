"""Robot v2: official i2rt LinearBot (base + linear lift, MIT) + chest B + two AgileX Nero arms with YUBI grippers.
python3 build_robot_v2.py  -> robot2.xml (+ robot2_home.json).  Env ROBOT_PREFIX / ROBOT_OUT as in build_robot.py.
Frame: robot origin on the floor at the column, +X = robot front, +Y = robot left, Z up."""
import os, sys, json, math, subprocess, xml.etree.ElementTree as ET
import numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__)); PRE = os.environ.get("ROBOT_PREFIX", ""); OUT = os.environ.get("ROBOT_OUT", "robot2.xml")
LB = os.path.join(H, "ref_src/i2rt/i2rt/robot_models/linearbot"); LBP = PRE + "ref_src/i2rt/i2rt/robot_models/linearbot/assets/"
f = lambda v: " ".join("%.6g" % x for x in v)
# 1. LinearBot geometry at its zero pose, flattened into the robot frame (casters become fixed; the base drives as a planar body)
lb = mujoco.MjModel.from_xml_string(open(os.path.join(LB, "linearbot.xml")).read().replace('file="assets/', f'file="{LB}/assets/'))
ld = mujoco.MjData(lb); mujoco.mj_forward(lb, ld)
holder = lb.body("linear_lift_holder").id
static, lift_geoms = [], []
for g in range(lb.ngeom):
    if lb.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    mesh = lb.mesh(lb.geom_dataid[g]).name
    if mesh == "linear_lift_holder": continue                     # i2rt YAM crossbar replaced by our chest + carriage plate
    # MuJoCo re-centres meshes at compile time (mesh_pos/mesh_quat); undo that to get the original mesh frame,
    # which the new model will re-centre again identically
    mid = lb.geom_dataid[g]
    Rg = ld.geom_xmat[g].reshape(3, 3); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, lb.mesh_quat[mid]); Rm = Rm.reshape(3, 3)
    Rf = Rg @ Rm.T; pf = ld.geom_xpos[g] - Rf @ lb.mesh_pos[mid]
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rf.ravel())
    static.append(f'<geom class="vis" mesh="lb_{mesh}" pos="{f(pf)}" quat="{f(q)}" rgba="{f(lb.geom_rgba[g])}"/>')
meshes = sorted({lb.mesh(lb.geom_dataid[g]).name for g in range(lb.ngeom) if lb.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH} - {"linear_lift_holder"})
holder_pos = ld.xpos[holder].copy()                                # carriage frame at rail q = 0 (world)
# 2. Nero arms + YUBI from the existing generator
subprocess.run([sys.executable, os.path.join(H, "build_robot.py")], env=dict(os.environ, ROBOT_OUT="_robot_tmp.xml"), check=True, capture_output=True)
rb = ET.parse(os.path.join(H, "_robot_tmp.xml")).getroot()
CHEST_W, TORSO = 0.14, np.array([0.11, 0.0, 0.12])               # torso origin: 0.11 m in front of the carriage frame (0.25 m from the column axis), 0.12 m above the carriage frame
mounts = []
for b in rb.iter("body"):
    if b.get("name") in ("left_mount", "right_mount"):
        sgn = -1 if b.get("name").startswith("left") else 1
        b.set("pos", f"{sgn * CHEST_W / 2} 0 0.05"); mounts.append(ET.tostring(b, encoding="unicode"))
chest = json.load(open(os.path.join(H, "chest", "chest.json")))
basedet = json.load(open(os.path.join(H, "chest", "basedet.json")))
rdef = ET.tostring(rb.find("default"), encoding="unicode")
assets = "".join(ET.tostring(a, encoding="unicode") for a in rb.find("asset") if a.get("name") not in ("base_dark", "steel", "alu", "black", "paint"))
assets += "".join(f'<mesh name="lb_{m}" file="{LBP}{m}.stl"/>' for m in meshes)
assets += "".join(f'<mesh name="{c["mesh"]}" file="{PRE}chest/{c["mesh"]}.obj"/><material name="m_{c["mesh"]}" rgba="{f(c["rgba"])}" specular="0.35" shininess="0.6"/>' for c in chest + basedet)
contact = [ET.tostring(e, encoding="unicode") for e in rb.find("contact") if "robot" not in (e.get("body1"), e.get("body2"))]
equality = "".join(ET.tostring(e, encoding="unicode") for e in rb.find("equality"))
acts = [ET.tostring(a, encoding="unicode") for a in rb.find("actuator")]
# head / ego camera on a short post on top of the chest, looking forward-down at the work area
_cp = np.array([0.0, 0.075, 0.27]); _tg = np.array([0.0, 0.62, -0.30]); _fw = (_tg - _cp) / np.linalg.norm(_tg - _cp)
_z = -_fw; _y = np.array([0.0, 0.0, 1.0]); _y = _y - _z * np.dot(_y, _z); _y /= np.linalg.norm(_y); _x = np.cross(_y, _z)
head_cam = (f'<camera name="head_cam" pos="{f(_cp)}" xyaxes="{f(_x)} {f(_y)}" fovy="80"/>'
            f'<geom class="vis" type="cylinder" size="0.008 0.06" pos="0 0.06 0.205" rgba="0.1 0.1 0.11 1"/>'
            f'<geom class="vis" type="box" size="0.045 0.022 0.018" pos="{f(_cp + np.array([0, -0.012, 0.0]))}" rgba="0.05 0.05 0.055 1"/>'
            f'<geom class="vis" type="cylinder" size="0.011 0.004" pos="{f(_cp + np.array([0.022, 0.011, 0.0]))}" zaxis="0 1 0" rgba="0.02 0.02 0.03 1"/>'
            f'<geom class="vis" type="cylinder" size="0.011 0.004" pos="{f(_cp + np.array([-0.022, 0.011, 0.0]))}" zaxis="0 1 0" rgba="0.02 0.02 0.03 1"/>')
lift_q0 = 0.774                                                    # shoulders at 1.35 m
torso_world0 = holder_pos + TORSO
xml = f"""<mujoco model="linearbot_nero_yubi">
  {rdef}
  <asset>{assets}</asset>
  <worldbody>
    <body name="robot" childclass="robot">
      <joint name="base_x" type="slide" axis="1 0 0" damping="50"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="50"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="30"/>
      <inertial pos="0 0 0.25" mass="60" diaginertia="4 4 3"/>
      {''.join(static)}
      {''.join(f'<geom class="vis" mesh="{c["mesh"]}" material="m_{c["mesh"]}"/>' for c in basedet)}
      <geom name="base_col" type="box" size="0.272 0.258 0.146" pos="0 0 0.168" group="3" rgba="0.9 0.4 0.1 0.3"/>
      <geom name="column_col" type="box" size="0.127 0.1 0.68" pos="0.0285 0 0.978" group="3" rgba="0.9 0.4 0.1 0.3"/>
      <body name="lift" pos="{f(torso_world0)}">
        <joint name="lift" type="slide" axis="0 0 1" range="0 1" damping="200" armature="5"/>
        <inertial pos="0 0 0" mass="4.0" diaginertia="0.05 0.05 0.03"/>
        <body name="torso" quat="0.70710678 0 0 -0.70710678">
          {''.join(f'<geom class="vis" mesh="{c["mesh"]}" material="m_{c["mesh"]}"/>' for c in chest)}
          <geom name="chest_col" type="box" size="0.07 0.075 0.125" pos="0 -0.01 0.025" group="3" rgba="0.9 0.4 0.1 0.3"/>
          <site name="chest_cam" pos="0 0.07 0.12" size="0.01" group="4"/>
          {head_cam}
          {''.join(mounts)}
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="robot" body2="lift"/><exclude body1="robot" body2="torso"/>
    <exclude body1="torso" body2="left_base_link"/><exclude body1="torso" body2="right_base_link"/>
    <exclude body1="torso" body2="left_link1"/><exclude body1="torso" body2="right_link1"/>
    {''.join(contact)}
  </contact>
  <equality>{equality}</equality>
  <actuator>
    {''.join(acts)}
    <position name="lift" joint="lift" kp="20000" kv="2000" ctrlrange="0 1" forcerange="-2000 2000"/>
  </actuator>
</mujoco>
"""
# torso: rotate -90 deg about Z so the torso's +Y (front) points along robot +X
open(os.path.join(H, OUT), "w").write(xml)
home = json.load(open(os.path.join(H, "robot_home.json")))
json.dump({"lift_q0": lift_q0, "lift_body_z0": float(torso_world0[2]), "gripper": home["gripper"]}, open(os.path.join(H, "robot2_home.json"), "w"), indent=1)
print("wrote", OUT, "| torso at q=0:", torso_world0.round(3), "| shoulders at", round(float(torso_world0[2] + lift_q0 + 0.05), 3), "m")
