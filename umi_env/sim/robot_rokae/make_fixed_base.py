"""Fixed-base dual-arm variant: weld the LinearBot base and lift of a scene at their keyframe pose.
  python make_fixed_base.py [in=build/scene_rokae.xml] [out=build/scene_rokae_fixed.xml]
Removes the joints base_x, base_y, base_yaw and lift and their actuators base_vx, base_vy, base_wz and lift. The robot
body is placed at the keyframe (x, y, yaw) and the lift body raised by the keyframe lift value, so every robot part ends
up at exactly the same world pose as at the home keyframe. The keyframe is rewritten without those 4 qpos / 4 ctrl entries.
What remains movable on the robot: 2 x 7 arm joints + 2 x 2 jaw joints (14 position actuators + 2 gripper actuators)."""
import os, sys, math, re, xml.etree.ElementTree as ET
import numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__))
src = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "build", "scene_rokae.xml"))
out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, "build", "scene_rokae_fixed.xml"))
FIX_J = ("base_x", "base_y", "base_yaw", "lift"); FIX_A = ("base_vx", "base_vy", "base_wz", "lift")
m0 = mujoco.MjModel.from_xml_path(src); d0 = mujoco.MjData(m0); mujoco.mj_resetDataKeyframe(m0, d0, 0); mujoco.mj_forward(m0, d0)
qv = {n: float(d0.qpos[m0.jnt_qposadr[m0.joint(n).id]]) for n in FIX_J}
root = ET.parse(src).getroot()
robot = [b for b in root.iter("body") if b.get("name") == "robot"][0]; lift = [b for b in root.iter("body") if b.get("name") == "lift"][0]
assert robot.get("pos") in (None, "0 0 0") and robot.get("quat") is None and lift.get("quat") is None
for b in (robot, lift):
    for j in list(b.findall("joint")):
        if j.get("name") in FIX_J: b.remove(j)
y = qv["base_yaw"]; robot.set("pos", f'{qv["base_x"]:.6g} {qv["base_y"]:.6g} 0'); robot.set("quat", f"{math.cos(y / 2):.8f} 0 0 {math.sin(y / 2):.8f}")
lp = [float(v) for v in lift.get("pos").split()]; lp[2] += qv["lift"]; lift.set("pos", " ".join("%.6g" % v for v in lp))
act = root.find("actuator")
for e in list(act):
    if e.get("name") in FIX_A: act.remove(e)
kf = root.find("keyframe"); root.remove(kf); root.set("model", root.get("model", "scene") + "_fixed_base")
open(out, "w").write(ET.tostring(root, encoding="unicode"))
m = mujoco.MjModel.from_xml_path(out)
# keyframe: copy qpos / ctrl by joint / actuator name
q = m.qpos0.copy(); c = np.zeros(m.nu)
def jkey(mm, j):                  # free joints of the task objects are unnamed: identify joints by (body name, joint name)
    return (mm.body(mm.jnt_bodyid[j]).name, mm.joint(j).name)
J0 = {jkey(m0, j): j for j in range(m0.njnt)}
for j in range(m.njnt):
    j0 = J0[jkey(m, j)]; a, a0 = m.jnt_qposadr[j], m0.jnt_qposadr[j0]
    k = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]; q[a:a + k] = d0.qpos[a0:a0 + k]
for i in range(m.nu): c[i] = d0.ctrl[m0.actuator(m.actuator(i).name).id]
xml = open(out).read().replace("</mujoco>", f'<keyframe><key name="home" qpos="{" ".join("%.6f" % v for v in q)}" ctrl="{" ".join("%.6f" % v for v in c)}"/></keyframe></mujoco>')
open(out, "w").write(xml)
m = mujoco.MjModel.from_xml_path(out); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
err = max(float(np.abs(d.xpos[m.body(m0.body(b).name).id] - d0.xpos[b]).max()) for b in range(1, m0.nbody))
print(f"wrote {out} | base fixed at x {qv['base_x']:.3f} y {qv['base_y']:.3f} yaw {math.degrees(y):.1f} deg, lift {qv['lift']:.3f} m "
      f"| nq {m0.nq}->{m.nq} nu {m0.nu}->{m.nu} | max body position change vs home {err * 1000:.3f} mm")
print("actuators:", [m.actuator(i).name for i in range(m.nu)])
