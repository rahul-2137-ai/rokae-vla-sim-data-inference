"""ROKAE AR5 (Humanoid Force-Controlled Arm AR, 5 kg payload) -> MuJoCo MJCF pieces.

Kinematics, link meshes and inertials: ROKAE `rokae_description` 0.0.5 (ROS 2 package, maintainer wangyifan@rokae.com,
Apache-2.0), files copied unmodified to src/upstream/ and src/meshes/ (see src/SOURCE.md, src/SHA256SUMS).
Datasheet values: https://www.rokae.com/en/product/show/595/Humanoid-Force-Controlled-Arm-AR.html (read 2026-11-20) and
"ROKAE Embodied Intelligence Products" brochure (static.rokae.com, updated 2026-09-24), p. 5 "AR Series Parameter Specifications".

Variants (both are "AR5-5", 5 kg):
  "08" = AR5-5_08{L,R}-W4C1C5: shoulder->wrist 0.332 + 0.278, wrist->flange 0.090 -> 0.700 m  (= brochure "Operating radius 700 mm")
  "07" = AR5-5_07{L,R}-W4C4A2: 0.314 + 0.272, 0.097                     -> 0.683 m  (= web page "Operating radius 683 mm")
Default "08": it matches the newer brochure and is the arm used by the public dual-arm descriptions with a real-hardware driver.

Usage as a module: arm_xml(...) returns MJCF snippets; `python ar5.py` writes standalone test models to build/.
"""
import os, math, json, xml.etree.ElementTree as ET
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
MODELS = {"08": "AR5-5_08{side}-W4C1C5", "07": "AR5-5_07{side}-W4C4A2"}
LINKS = ["base"] + [f"link{i}" for i in range(1, 8)]

# ------------------------------------------------------------------ datasheet (quoted; both sources agree unless noted)
DATASHEET = {
    "source": ["https://www.rokae.com/en/product/show/595/Humanoid-Force-Controlled-Arm-AR.html (AR5 Specifications table)",
               "ROKAE Embodied Intelligence Products brochure, updated 2026-09-24, p.5 AR Series Parameter Specifications"],
    "rated_load_kg": 5, "weight_kg": 10, "dof": 7,
    "operating_radius_mm": {"web page": 683, "brochure": 700},
    "repeatability_mm": {"web page": 0.05, "brochure": 0.1}, "absolute_accuracy_mm": 1, "tcp_max_speed_m_s": ">=2",
    "joint_hollow_aperture_mm": 9, "ip": "IP54", "power": "48 V DC (+-15%)", "bus": "EtherCAT, 1 +- 0.1 ms",
    "range_deg": [[-178, 178], [-120, 120], [-178, 178], [-60, 145], [-178, 178], [-60, 60], [-90, 90]],
    "joint_speed": "not published", "joint_torque": "not published", "link_lengths": "not published",
}

def urdf_path(variant, side):
    return os.path.join(H, "src/upstream", MODELS[variant].format(side=side) + ".urdf.xacro")

def load_urdf(variant="08", side="R"):
    """Joint origins/axes/limits and link inertials from the ROKAE xacro (plain URDF apart from one xacro:include)."""
    t = ET.parse(urdf_path(variant, side)).getroot(); name = MODELS[variant].format(side=side)
    fl = lambda s: [float(x) for x in s.split()]
    joints = []
    for j in t.findall("joint"):
        if j.get("type") != "revolute": continue
        o, l, a = j.find("origin"), j.find("limit"), j.find("axis")
        assert fl(o.get("rpy")) == [0, 0, 0]
        joints.append(dict(name=j.get("name"), xyz=fl(o.get("xyz")), axis=fl(a.get("xyz")), lower=float(l.get("lower")),
                           upper=float(l.get("upper")), effort=float(l.get("effort")), velocity=float(l.get("velocity"))))
    inert = {}
    for L in t.findall("link"):
        i = L.find("inertial")
        if i is None or float(i.find("mass").get("value")) == 0: continue      # massless tcp frame
        I = i.find("inertia").attrib
        inert[L.get("name").replace(name + "_", "")] = dict(mass=float(i.find("mass").get("value")), pos=fl(i.find("origin").get("xyz")),
                                                          full=[float(I[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
    tcp = [j for j in t.findall("joint") if j.get("name").endswith("tcp_joint")][0]
    return dict(name=name, joints=joints, inertial=inert, flange=fl(tcp.find("origin").get("xyz")))

# ------------------------------------------------------------------ simulation parameters
# Torque / speed limits: from the ROKAE URDF <limit effort velocity> (NOT published in the datasheet).
# Gains, armature, damping, friction: ASSUMED simulation values (ROKAE does not publish rotor inertia or joint friction).
SIM = dict(kp=[900, 900, 500, 500, 120, 120, 120], damping_ratio=1.0,
           armature=[0.12, 0.12, 0.06, 0.06, 0.02, 0.02, 0.02], damping=[1.0, 1.0, 0.5, 0.5, 0.2, 0.2, 0.2],
           frictionloss=[0.3, 0.3, 0.2, 0.2, 0.05, 0.05, 0.05])

def joint_limits(variant, side, limits="safe"):
    """'datasheet' = published ranges; 'urdf' = ROKAE URDF ranges; 'safe' (default) = intersection of both."""
    U = load_urdf(variant, side); out = []
    for k, j in enumerate(U["joints"]):
        ds = [math.radians(v) for v in DATASHEET["range_deg"][k]]; ur = [j["lower"], j["upper"]]
        out.append(ds if limits == "datasheet" else ur if limits == "urdf" else [max(ds[0], ur[0]), min(ds[1], ur[1])])
    return out

f = lambda v: " ".join("%.6g" % x for x in v)

def colliders(variant, side):
    return json.load(open(os.path.join(H, "colliders.json")))[variant][side]

def col_geom(d, name, cls="col"):
    if d["type"] == "box":
        return f'<geom name="{name}" class="{cls}" type="box" pos="{f(d["pos"])}" quat="{f(d["quat"])}" size="{f(d["size"])}"/>'
    return f'<geom name="{name}" class="{cls}" type="{d["type"]}" fromto="{f(d["fromto"])}" size="{f(d["size"])}"/>'

def arm_xml(prefix="", variant="08", side="R", mesh_dir="", limits="safe", kv=None, flange_xml="", gravcomp=True,
            body_names=None, mat="ar5_white"):
    """Return dict(asset, body, actuator, contact, info). `body` is the base body (fixed, to be placed inside a mount body).
    mesh_dir: path of src/meshes as seen from the final MJCF file.
    body_names: optional list of 8 body names (base, link1..7); default <prefix>base_link, <prefix>link1..7.
    flange_xml: inserted in a <prefix>flange body at the flange face (frame = ROKAE tcp frame: +Z out of the flange)."""
    U = load_urdf(variant, side); C = colliders(variant, side); lim = joint_limits(variant, side, limits)
    names = body_names or [f"{prefix}base_link"] + [f"{prefix}link{i}" for i in range(1, 8)]
    kv = kv or [2 * SIM["damping_ratio"] * math.sqrt(k * 0.5) for k in SIM["kp"]]     # placeholder; build scripts pass tuned kv
    asset = "".join(f'<mesh name="{prefix}ar5_{l}" file="{mesh_dir}{U["name"]}/visual/{U["name"]}_{l}.stl" scale="0.001 0.001 0.001"/>' for l in LINKS)
    gc = ' gravcomp="1"' if gravcomp else ""
    body, close = [], []
    for k, l in enumerate(LINKS):
        if k == 0:
            body.append(f'<body name="{names[0]}">')
        else:
            j = U["joints"][k - 1]
            body.append(f'<body name="{names[k]}" pos="{f(j["xyz"])}"{gc}>')
            body.append(f'<joint name="{prefix}joint{k}" axis="{f(j["axis"])}" range="{f(lim[k - 1])}" armature="{SIM["armature"][k - 1]}" '
                        f'damping="{SIM["damping"][k - 1]}" frictionloss="{SIM["frictionloss"][k - 1]}" '
                        f'actuatorfrcrange="{-j["effort"]:g} {j["effort"]:g}"' + (' actuatorgravcomp="true"' if gravcomp else "") + '/>')
            it = U["inertial"][l]
            body.append(f'<inertial pos="{f(it["pos"])}" mass="{it["mass"]:g}" fullinertia="{f(it["full"])}"/>')
        body.append(f'<geom class="vis" mesh="{prefix}ar5_{l}" material="{mat}"/>')
        body += [col_geom(d, f"{names[k]}_col{i}") for i, d in enumerate(C[l])]
        close.append("</body>")
    body.append(f'<site name="{prefix}flange_site" pos="{f(U["flange"])}" size="0.006" group="4" rgba="0.2 0.6 1 1"/>')
    if flange_xml:
        body.append(f'<body name="{prefix}flange" pos="{f(U["flange"])}"{gc}>{flange_xml}</body>')
    body += close
    act = "".join(f'<position name="{prefix}joint{k + 1}" joint="{prefix}joint{k + 1}" kp="{SIM["kp"][k]:g}" kv="{kv[k]:.4g}" '
                  f'ctrlrange="{f(lim[k])}" forcerange="{-j["effort"]:g} {j["effort"]:g}"/>' for k, j in enumerate(U["joints"]))
    # j6 and j7 intersect (2-axis wrist), so link5 and link7 are only one tiny body apart: exclude that pair, as ROKAE's
    # own meshes interpenetrate there at zero pose. base/link1 is a parent-child pair, but MuJoCo does not filter it when the
    # base is welded to the world body.
    # base/link2: ROKAE meshes stay >= 1.7 mm apart over the full joint1 x joint2 range (checked on a 37 x 49 grid, all
    # variants/sides), but the primitive colliders overlap near |j2| = 120 deg -> excluded ("never in collision" pair).
    contact = (f'<exclude body1="{names[5]}" body2="{names[7]}"/><exclude body1="{names[0]}" body2="{names[1]}"/>'
               f'<exclude body1="{names[0]}" body2="{names[2]}"/>')
    info = dict(model=U["name"], variant=variant, side=side, limits_mode=limits, range=lim,
                effort=[j["effort"] for j in U["joints"]], velocity=[j["velocity"] for j in U["joints"]],
                urdf_range=[[j["lower"], j["upper"]] for j in U["joints"]], flange=U["flange"],
                link_mass=sum(v["mass"] for v in U["inertial"].values()))
    return dict(asset=asset, body="".join(body), actuator=act, contact=contact, info=info)

DEFAULTS = """<default>
    <default class="vis"><geom type="mesh" group="2" contype="0" conaffinity="0" density="0"/></default>
    <default class="col"><geom group="3" contype="1" conaffinity="1" rgba="0.9 0.4 0.1 0.4" density="0" friction="0.8 0.02 0.001"/></default>
  </default>"""
MATS = '<material name="ar5_white" rgba="0.90 0.90 0.91 1" specular="0.45" shininess="0.6"/>'

def standalone(variant="08", side="R", limits="safe", payload=0.0, gravcomp=True, base_z=0.745, kv=None, table=True):
    """Single arm, base upright on a pedestal top at base_z (default: table height). Optional point payload at the flange."""
    pl = (f'<inertial pos="0 0 0.0" mass="1e-4" diaginertia="1e-7 1e-7 1e-7"/>'
          f'<body name="payload" pos="0 0 0.03"><inertial pos="0 0 0" mass="{payload:g}" diaginertia="{max(payload, 1e-4) * 4e-4:g} {max(payload, 1e-4) * 4e-4:g} {max(payload, 1e-4) * 4e-4:g}"/>'
          f'<geom class="vis" type="cylinder" size="0.03 0.03" rgba="0.2 0.2 0.25 1"/></body>') if payload > 0 else \
         '<geom class="vis" type="cylinder" size="0.031 0.004" pos="0 0 0.004" rgba="0.3 0.3 0.32 1"/>'
    A = arm_xml("", variant, side, mesh_dir="../src/meshes/", limits=limits, kv=kv, flange_xml=pl, gravcomp=gravcomp)
    tab = (f'<geom name="table" type="box" size="0.45 0.6 0.02" pos="0.45 0 {base_z - 0.02}" rgba="0.75 0.68 0.55 1"/>' if table else "")
    xml = f"""<mujoco model="rokae_{A['info']['model']}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"><flag multiccd="enable"/></option>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/></visual>
  {DEFAULTS}
  <asset>{MATS}{A['asset']}
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.32 0.33 0.35" rgb2="0.26 0.27 0.29"/>
    <material name="grid" texture="grid" texrepeat="8 8"/></asset>
  <worldbody>
    <light pos="0.5 -1 2.5" dir="-0.2 0.4 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light pos="-1 1 2" dir="0.4 -0.4 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="grid"/>
    <geom name="pedestal" type="cylinder" size="0.07 {base_z / 2 - 0.01:g}" pos="0 0 {base_z / 2 - 0.01:g}" rgba="0.25 0.25 0.27 1"/>
    {tab}
    <camera name="front" pos="1.9 -1.4 1.6" xyaxes="0.59 0.81 0 -0.3 0.22 0.93" fovy="45"/>
    <body name="mount" pos="0 0 {base_z:g}">{A['body']}</body>
  </worldbody>
  <contact>{A['contact']}<exclude body1="world" body2="base_link"/></contact>
  <actuator>{A['actuator']}</actuator>
</mujoco>"""
    return xml, A["info"]

if __name__ == "__main__":
    os.makedirs(os.path.join(H, "build"), exist_ok=True)
    for var in MODELS:
        for side in "LR":
            xml, info = standalone(var, side)
            p = os.path.join(H, "build", f"ar5_{var}_{side}.xml"); open(p, "w").write(xml); print("wrote", p, info["model"])
