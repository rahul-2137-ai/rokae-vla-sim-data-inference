"""Compose the native MuJoCo scene: baked factory (sim/build/<bake>/mjcf) + Nero/YUBI robot at the packing table.
python3 build_scene.py <bake_name>   ->  scene.xml (in this folder)"""
import os, re, sys, subprocess, json
H = os.path.dirname(os.path.abspath(__file__)); SIM = os.path.dirname(H)
bake = sys.argv[1] if len(sys.argv) > 1 else "v24_final"
fx = open(os.path.join(SIM, "build", bake, "mjcf", "factory.xml")).read()
env = dict(os.environ, ROBOT_PREFIX="../robot/", ROBOT_OUT="robot_fragment.xml")
subprocess.run([sys.executable, os.path.join(SIM, "robot", "build_robot_v2.py")], env=env, check=True, capture_output=True)
rb = open(os.path.join(SIM, "robot", "robot_fragment.xml")).read()
sec = lambda s, tag: re.search(rf"<{tag}>(.*?)</{tag}>", s, re.S).group(1)
fpre = f"../build/{bake}/mjcf/"
f_assets = re.sub(r'file="([^"]+)"', lambda m: f'file="{fpre}{m.group(1)}"', sec(fx, "asset"))
f_assets = f_assets.replace('emission="1"', 'emission="0.78"')       # baked light; MuJoCo lights add the rest
f_world = sec(fx, "worldbody").replace('<camera name="main"', '<camera name="factory_main"')
import numpy as np
def cam(name, pos, target, fovy=60):
    p, t = np.array(pos, float), np.array(target, float); fwd = (t - p) / np.linalg.norm(t - p)
    x = np.cross(fwd, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(x, fwd)
    return f'    <camera name="{name}" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}" fovy="{fovy}"/>'
cams = "\n".join([cam("table_overview", (1.15, -0.25, 1.85), (-0.15, -1.35, 0.95)), cam("robot_front34", (1.0, -1.2, 1.5), (-0.1, -1.1, 1.0)),
                   cam("robot_back", (-0.1, 0.55, 1.95), (-0.1, -1.5, 0.85)),
                   cam("table_side", (-1.35, -0.75, 1.55), (0.0, -1.45, 0.95)),
                   cam("wide", (1.6, 2.2, 2.4), (-0.3, -1.2, 0.8), 70)])
rdef = rb[rb.index("<default>") + 9: rb.rindex("</default>")]
# home: LinearBot + Nero robot v2 facing the packing table (-Y), lift so shoulders sit ~0.45 m above the table top
import mujoco as _mj
ref = _mj.MjModel.from_xml_path(os.path.join(SIM, "robot", "ref_assembly.xml"))
pose = json.load(open(os.path.join(SIM, "robot", "refs_v2", "pose.json")))["q"]
HOME = {"base_x": -0.10, "base_y": -1.05, "base_yaw": -1.5707963, "lift": 0.82}
for side in ("left", "right"):
    for k in range(1, 8): HOME[f"{side}_joint{k}"] = pose[ref.jnt_qposadr[ref.joint(f"{side}_joint{k}").id]]
    HOME[f"{side}_jaw_left"], HOME[f"{side}_jaw_right"] = -0.15, 0.15
CTRL = dict(HOME); CTRL.update({"base_vx": 0, "base_vy": 0, "base_wz": 0, "left_gripper": -0.15, "right_gripper": -0.15})
xml = f"""<mujoco model="shoe_factory_packing">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.22 0.22 0.22" diffuse="0.12 0.12 0.12" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096"/>
    <global offwidth="1920" offheight="1080" fovy="60"/>
    <map znear="0.004" zfar="10"/>
  </visual>
  <statistic extent="4" center="-0.1 -1.3 1.0"/>
  <default><geom contype="1" conaffinity="1"/>{rdef}</default>
  <asset>{f_assets}{sec(rb, "asset")}  </asset>
  <worldbody>
    <light name="ceiling_tube_1" pos="-0.2 -1.0 3.4" dir="0 0 -1" diffuse="0.35 0.35 0.33" specular="0.1 0.1 0.1" castshadow="true" cutoff="70" exponent="2"/>
    <light name="ceiling_tube_2" pos="-0.2 1.5 3.4" dir="0 -0.3 -1" diffuse="0.18 0.18 0.17" castshadow="false"/>
{cams}
{f_world}
{sec(rb, "worldbody")}
  </worldbody>
  <contact>{sec(rb, "contact")}</contact>
  <equality>{sec(rb, "equality")}</equality>
  <actuator>{sec(rb, "actuator")}</actuator>
  KEYFRAME
</mujoco>
"""
import mujoco
path = os.path.join(H, "scene.xml")
open(path, "w").write(xml.replace("KEYFRAME", ""))
mdl = mujoco.MjModel.from_xml_path(path)            # full qpos0 (free bodies at rest), then robot joints
q0 = mdl.qpos0.copy(); c0 = np.zeros(mdl.nu)
for n, v in HOME.items(): q0[mdl.jnt_qposadr[mdl.joint(n).id]] = v
for i in range(mdl.nu):
    n = mdl.actuator(i).name; c0[i] = CTRL.get(n, CTRL.get(n.replace("_joint", "_joint"), 0.0))
key = f'<keyframe><key name="home" qpos="{" ".join("%.6f" % v for v in q0)}" ctrl="{" ".join("%.6f" % v for v in c0)}"/></keyframe>'
open(path, "w").write(xml.replace("KEYFRAME", key))
print("wrote scene.xml for bake", bake)
