"""Lean RL task scene: robot + packing table + only the task objects.  python3 build_lean_scene.py [src.xml] [out.xml]"""
import re, sys, os, mujoco, numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else "train_scene_novis.xml"; out = sys.argv[2] if len(sys.argv) > 2 else "lean_scene.xml"
KEEP = {"shoebox_001_base", "shoebox_001_lid", "sneaker_mint_L_001", "sneaker_mint_R_001"}
x = open(src).read()
old = mujoco.MjModel.from_xml_path(src); od = mujoco.MjData(old); mujoco.mj_resetDataKeyframe(old, od, 0)
def drop(mm):
    return mm.group(0) if mm.group(1) in KEEP else ""
x = re.sub(r'<body name="([^"]+)" pos="[^"]+" quat="[^"]+">\s*<freejoint/>.*?</body>', drop, x, flags=re.S)
x = re.sub(r"<keyframe>.*?</keyframe>", "KEYFRAME", x, flags=re.S)
open(out, "w").write(x.replace("KEYFRAME", ""))
m = mujoco.MjModel.from_xml_path(out); q = m.qpos0.copy()
for j in range(m.njnt):                     # copy robot/home joint values by name from the full scene's keyframe
    n = m.joint(j).name
    if n and m.jnt_type[j] != 0: q[m.jnt_qposadr[j]] = od.qpos[old.jnt_qposadr[old.joint(n).id]]
ctrl = np.array([od.ctrl[old.actuator(m.actuator(i).name).id] for i in range(m.nu)])
key = f'<keyframe><key name="home" qpos="{" ".join("%.6f" % v for v in q)}" ctrl="{" ".join("%.6f" % v for v in ctrl)}"/></keyframe>'
open(out, "w").write(x.replace("KEYFRAME", key)); m = mujoco.MjModel.from_xml_path(out)
print("wrote", out, "| nq", m.nq, "nv", m.nv, "nbody", m.nbody, "free bodies", int((m.jnt_type == 0).sum()))
