"""Generate the MuJoCo model of the bimanual Nero + YUBI robot on a wheeled mobile base (older v1 model; v2 is build_robot_v2.py).
python3 build_robot.py   ->  robot.xml (+ meshes in src/)
Sources: official Nero URDF (joint frames, limits, inertias), YUBI robot-side gripper CAD hinge axes,
Linearbot-style base footprint, prototype shoulder stand.
Robot frame: +Y is the robot's front (towards the work table), Z up.
"""
import json, math, xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path

H = Path(__file__).parent; S = H / "src"
spec = json.loads((S / "model.json").read_text()); place = json.loads((S / "placement.json").read_text())
urdf = ET.parse(S / "nero_kiwi.urdf").getroot()

def rpy_quat(r, p, y):  # URDF fixed-axis rpy -> MuJoCo quaternion (w x y z), R = Rz Ry Rx
    cr, sr, cp, sp, cy, sy = math.cos(r/2), math.sin(r/2), math.cos(p/2), math.sin(p/2), math.cos(y/2), math.sin(y/2)
    return [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
f = lambda v: " ".join("%.6g" % x for x in v)

inert = {}
for l in urdf.findall("link"):
    i = l.find("inertial")
    if i is None: continue
    o = i.find("origin"); I = i.find("inertia").attrib
    inert[l.get("name")] = dict(pos=[float(x) for x in o.get("xyz").split()], mass=float(i.find("mass").get("value")),
                                full=[float(I[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
J = {j["name"]: j for j in spec["joints"]}
chain = [("base_link", None), ("link1", "joint1"), ("link2", "joint2"), ("link3", "joint3"), ("link4", "joint4"),
         ("link5", "joint5"), ("link6", "joint6"), ("link7", "joint7")]
STL = {"base_link": "base_link", "link1": "link1", "link2": "link2", "link3": "link3", "link4": "link4",
       "link5": "link5", "link6": "link6", "link7": "link7", "flange_link": "flange"}

def arm(side, mount):
    out = []; ind = "      "
    out.append(f'{ind}<body name="{side}_mount" pos="{f(mount["position"])}" quat="{f(rpy_quat(*mount["rpy"]))}">')
    depth = 1
    for link, jn in chain:
        b = f"{side}_{link}"
        if jn:
            j = J[jn]
            out.append(ind + "  " * depth + f'<body name="{b}" pos="{f(j["xyz"])}" quat="{f(rpy_quat(*j["rpy"]))}" gravcomp="1">')
            out.append(ind + "  " * depth + f'  <joint name="{side}_{jn}" class="arm" axis="{f(j["axis"])}" range="{f(j["limits"])}"/>')
        else:
            out.append(ind + "  " * depth + f'<body name="{b}">')
        it = inert[link]
        out.append(ind + "  " * depth + f'  <inertial pos="{f(it["pos"])}" mass="{it["mass"]:.6g}" fullinertia="{f(it["full"])}"/>')
        out.append(ind + "  " * depth + f'  <geom class="col" mesh="nero_{STL[link]}"/>')
        out += [ind + "  " * depth + "  " + g for g in vis_geoms("nero_" + link)]
        depth += 1
    # flange + YUBI gripper (adapter merged into flange body)
    fj = J["flange_joint"]; t = ind + "  " * depth
    out.append(t + f'<body name="{side}_flange" pos="{f(fj["xyz"])}" quat="{f(rpy_quat(*fj["rpy"]))}" gravcomp="1">')
    out.append(t + f'  <inertial pos="0 0 0.04" mass="0.45" diaginertia="4e-4 4e-4 3e-4"/>')
    out += [t + "  " + g for g in vis_geoms("nero_flange_link") + vis_geoms("yubi_adapter") + vis_geoms("yubi_base", [0, 0, 0.012])]
    out.append(t + f'  <geom class="col" type="cylinder" size="0.026 0.006" pos="0 0 0.006"/>')
    out.append(t + f'  <geom class="col" type="box" size="0.042 0.058 0.024" pos="0 0.012 0.036"/>')
    out.append(t + f'  <site name="{side}_tcp" pos="0 0.00975 0.14514" size="0.008" rgba="1 0.3 0.1 1" group="4"/>')
    # wrist camera on the flange (behind the gripper, offset to one side) looking at the fingertips
    cp = np.array([0.0, -0.088, 0.045]); tgt = np.array([0.0, 0.0, 0.175]); fw = (tgt - cp) / np.linalg.norm(tgt - cp)
    zc = -fw; yc = np.array([0.0, -1.0, 0.0]); yc = yc - zc * np.dot(yc, zc); yc /= np.linalg.norm(yc); xc = np.cross(yc, zc)
    out.append(t + f'  <camera name="{side}_wrist_cam" pos="{f(cp)}" xyaxes="{f(xc)} {f(yc)}" fovy="75"/>')
    out.append(t + f'  <geom class="vis" type="box" size="0.014 0.009 0.012" pos="{f(cp + np.array([0, -0.004, -0.006]))}" rgba="0.08 0.08 0.09 1"/>')
    for jaw, jn, rng, x0, x1 in (("left", "yubi_left_joint", J["yubi_left_joint"]["limits"], -0.031, 0.0159),
                                  ("right", "yubi_right_joint", J["yubi_right_joint"]["limits"], -0.016, 0.031)):
        jj = J[jn]; p = [jj["xyz"][0], jj["xyz"][1], jj["xyz"][2] + 0.012]
        out.append(t + f'  <body name="{side}_jaw_{jaw}" pos="{f(p)}" gravcomp="1">')
        out.append(t + f'    <joint name="{side}_jaw_{jaw}" class="jaw" axis="0 1 0" range="{f(rng)}"/>')
        out.append(t + f'    <inertial pos="0 0 0.05" mass="0.04" diaginertia="4e-5 4e-5 1e-5"/>')
        out += [t + "    " + g for g in vis_geoms("yubi_" + jaw)]
        # measured YUBI finger shape (jaw frame): slim tip pad centred under the hinge (z 0.06-0.105),
        # finger body bulging outward higher up (z 0.015-0.06)
        sg = -1 if jaw == "left" else 1
        out.append(t + f'    <geom class="col" type="box" size="0.006 0.0115 0.0225" pos="0 0.0005 0.0825" friction="1.5 0.05 0.001" condim="4"/>')
        out.append(t + f'    <geom class="col" type="box" size="0.0165 0.017 0.0225" pos="{sg * 0.0135:.4f} 0 0.0375" friction="1.0 0.02 0.001"/>')
        out.append(t + "  </body>")
    out.append(t + "</body>")
    for d in range(depth - 1, -1, -1):
        out.append(ind + "  " * d + "</body>")
    return out

VIS = json.loads((H / "vis" / "visuals.json").read_text())
def vis_geoms(part, pos=None):
    p = f' pos="{f(pos)}"' if pos else ""
    return [f'<geom class="vis" mesh="{v["mesh"]}" material="m_{v["mesh"]}"{p}/>' for v in VIS[part]]
mounts = {m["name"]: m for m in place["arm_mounts"]}
hS = place["shoulder_height"]; bottom, top = 0.402, hS - 0.025
stand = [  # (type, size, pos, rgba)
    ("box", [.33, .30, .19], [0, 0, .195], "base_dark", "colonly"),
    ("box", [.14, .13, .011], [0, .065, .396], "steel", False),
    ("box", [.0775, .075, (top - bottom) / 2], [0, .065, (top + bottom) / 2], "alu", True),
    ("box", [.255, .09, .065], [0, .10, hS], "black", True),
    ("box", [.12, .0045, .06], [0, .194, hS], "paint", False),
]
L = []
L.append('<mujoco model="nero_yubi_bimanual">')
L.append("""  <default>
    <default class="robot">
      <default class="arm"><joint damping="2" armature="0.05" frictionloss="0.1"/><position kp="250" kv="15" forcerange="-60 60"/></default>
      <default class="jaw"><joint damping="0.5" armature="0.005"/><position kp="60" kv="1.0" forcerange="-20 20"/></default>
      <default class="col"><geom type="mesh" group="3" contype="1" conaffinity="1" rgba="0.9 0.4 0.1 0.4" density="0"/></default>
      <default class="vis"><geom type="mesh" group="2" contype="0" conaffinity="0" density="0"/></default>
    </default>
  </default>""")
L.append("  <asset>")
PRE = __import__("os").environ.get("ROBOT_PREFIX", "")
for k in sorted(set(STL.values())):
    L.append(f'    <mesh name="nero_{k}" file="{PRE}src/{k}.stl"/>')
for part, vs in VIS.items():
    for v in vs:
        L.append(f'    <mesh name="{v["mesh"]}" file="{PRE}vis/{v["mesh"]}.obj"/>')
        if v["texture"]:
            L.append(f'    <texture name="t_{v["mesh"]}" type="2d" file="{PRE}vis/{v["texture"]}"/>')
            L.append(f'    <material name="m_{v["mesh"]}" texture="t_{v["mesh"]}" specular="0.2" shininess="0.3"/>')
        else:
            L.append(f'    <material name="m_{v["mesh"]}" rgba="{f(v["rgba"])}" specular="0.4" shininess="0.5"/>')
for n, c in (("nero_white", ".86 .87 .88 1"), ("base_dark", ".18 .19 .2 1"), ("steel", ".56 .6 .62 1"),
             ("alu", ".52 .55 .56 1"), ("black", ".14 .17 .18 1"), ("paint", ".83 .84 .83 1")):
    L.append(f'    <material name="{n}" rgba="{c}" specular="0.3"/>')
L.append("  </asset>")
L.append("  <worldbody>")
L.append('    <body name="robot" childclass="robot" pos="0 0 0">')
L.append('      <joint name="base_x" type="slide" axis="1 0 0" damping="50"/>')
L.append('      <joint name="base_y" type="slide" axis="0 1 0" damping="50"/>')
L.append('      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="30"/>')
L.append('      <inertial pos="0 0 0.25" mass="70" diaginertia="4 4 3"/>')
for i, (tp, sz, pos, mat, col) in enumerate(stand):
    if col == "colonly":
        L.append(f'      <geom name="stand_{i}" type="{tp}" size="{f(sz)}" pos="{f(pos)}" group="3" rgba="0.9 0.4 0.1 0.3"/>'); continue
    L.append(f'      <geom name="stand_{i}" type="{tp}" size="{f(sz)}" pos="{f(pos)}" material="{mat}" group="2" contype="{1 if col else 0}" conaffinity="{1 if col else 0}"/>')
# generic wheeled base (own design): chassis, bumper, deck, 4 wheels
for g in ('<geom type="box" size="0.33 0.30 0.14" pos="0 0 0.22" material="base_dark" group="2" contype="0" conaffinity="0"/>',
          '<geom type="box" size="0.345 0.315 0.025" pos="0 0 0.105" material="black" group="2" contype="0" conaffinity="0"/>',
          '<geom type="box" size="0.31 0.28 0.012" pos="0 0 0.372" material="steel" group="2" contype="0" conaffinity="0"/>',
          '<geom type="box" size="0.12 0.004 0.05" pos="0 0.302 0.24" material="paint" group="2" contype="0" conaffinity="0"/>',
          '<geom type="cylinder" size="0.018 0.006" pos="0.22 0.302 0.30" zaxis="0 1 0" rgba="0.75 0.1 0.1 1" group="2" contype="0" conaffinity="0"/>'):
    L.append("      " + g)
for wx in (-0.25, 0.25):
    for wy in (-0.21, 0.21):
        L.append(f'      <geom type="cylinder" size="0.075 0.03" pos="{wx + (0.04 if wx > 0 else -0.04)} {wy} 0.075" zaxis="1 0 0" rgba="0.08 0.08 0.08 1" group="2" contype="0" conaffinity="0"/>')
for sgn in (-1, 1):
    L.append(f'      <geom type="cylinder" size="0.065 0.006" pos="{.25*sgn} 0.1 {hS}" zaxis="1 0 0" material="steel" group="2" contype="0" conaffinity="0"/>')
L.append('      <site name="robot_front_cam" pos="0 0.2 1.55" size="0.01" group="4"/>')
for side in ("left", "right"):
    L += arm(side, mounts[side])
L.append("    </body>")
L.append("  </worldbody>")
L.append("  <contact>")
for side in ("left", "right"):
    for b in ("base_link", "link1", "link2"):
        L.append(f'    <exclude body1="robot" body2="{side}_{b}"/>')
    L.append(f'    <exclude body1="{side}_jaw_left" body2="{side}_jaw_right"/>')
    L.append(f'    <exclude body1="{side}_link7" body2="{side}_flange"/>')
    L.append(f'    <exclude body1="{side}_link5" body2="{side}_link7"/>')
L.append("  </contact>")
L.append("  <equality>")
for side in ("left", "right"):
    L.append(f'    <joint joint1="{side}_jaw_right" joint2="{side}_jaw_left" polycoef="0 -1 0 0 0"/>')
L.append("  </equality>")
L.append("  <actuator>")
L.append('    <velocity name="base_vx" joint="base_x" kv="2000" ctrlrange="-0.8 0.8" forcerange="-3000 3000"/>')
L.append('    <velocity name="base_vy" joint="base_y" kv="2000" ctrlrange="-0.8 0.8" forcerange="-3000 3000"/>')
L.append('    <velocity name="base_wz" joint="base_yaw" kv="800" ctrlrange="-1.2 1.2" forcerange="-1500 1500"/>')
for side in ("left", "right"):
    for k in range(1, 8):
        rng = J[f"joint{k}"]["limits"]
        L.append(f'    <position name="{side}_joint{k}" class="arm" joint="{side}_joint{k}" ctrlrange="{f(rng)}"/>')
    L.append(f'    <position name="{side}_gripper" class="jaw" joint="{side}_jaw_left" ctrlrange="{f(J["yubi_left_joint"]["limits"])}"/>')
L.append("  </actuator>")
L.append("</mujoco>")
(H / __import__("os").environ.get("ROBOT_OUT", "robot.xml")).write_text("\n".join(L) + "\n")
home = {m["name"]: m["home"] for m in place["arm_mounts"]}
(H / "robot_home.json").write_text(json.dumps({"arms": home, "gripper": -place["gripper_angle"]}, indent=1))
print("wrote robot.xml", len(L), "lines")
