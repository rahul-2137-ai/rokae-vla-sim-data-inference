"""Reference assembly: official i2rt LinearBot (base + linear lift) + sleek chest placeholder + 2 Nero/YUBI arms.
python3 assemble_ref.py  -> ref_assembly.xml"""
import os, re, json, math, subprocess, sys, xml.etree.ElementTree as ET
H = os.path.dirname(os.path.abspath(__file__))
LB = os.path.join(H, "ref_src/i2rt/i2rt/robot_models/linearbot")
subprocess.run([sys.executable, os.path.join(H, "build_robot.py")], env=dict(os.environ, ROBOT_PREFIX=H + "/", ROBOT_OUT="robot_abs.xml"), check=True, capture_output=True)
rb = ET.parse(os.path.join(H, "robot_abs.xml")).getroot()
lb = open(os.path.join(LB, "linearbot.xml")).read().replace('file="assets/', f'file="{LB}/assets/')
CHEST_W, SHOULDER_DZ = 0.14, 0.12
mounts = []
for b in rb.iter("body"):
    if b.get("name") in ("left_mount", "right_mount"):
        sgn = -1 if b.get("name").startswith("left") else 1
        b.set("pos", f"{sgn * CHEST_W / 2} 0 0.05")
        mounts.append(ET.tostring(b, encoding="unicode"))
torso = f"""<body name="torso" pos="0 -0.11 {SHOULDER_DZ}" quat="0 0 0 1" childclass="robot">
              <geom name="chest_placeholder" type="box" size="{CHEST_W/2} 0.08 0.11" pos="0 -0.01 0.02" rgba="0.55 0.55 0.55 1" group="1" contype="0" conaffinity="0"/>
              {''.join(mounts)}
            </body>"""
# hide i2rt's YAM crossbar on the carriage; put our torso there instead
lb = re.sub(r'<geom[^>]*mesh="linear_lift_holder"[^>]*/>', lambda mm: re.sub(r'rgba="[^"]*"', 'rgba="1 0.6 0 0"', mm.group(0)), lb)
lb = lb.replace('<body name="left_arm_mount"', torso + '\n            <body name="left_arm_mount"', 1)
rdef = ET.tostring(rb.find("default"), encoding="unicode")
assets = "".join(ET.tostring(a, encoding="unicode") for a in rb.find("asset"))
lb = lb.replace("<asset>", "<asset>" + assets, 1)
lb = lb.replace("<worldbody>", rdef + "\n  <worldbody>", 1) if "<default>" not in lb else lb
lb = lb.replace("<mujoco", "<mujoco", 1)
if "<visual>" not in lb:
    lb = lb.replace("<asset>", '<visual><global offwidth="2000" offheight="1500"/><quality shadowsize="4096"/></visual>\n  <asset>', 1)
open(os.path.join(H, "ref_assembly.xml"), "w").write(lb)
print("wrote ref_assembly.xml")
