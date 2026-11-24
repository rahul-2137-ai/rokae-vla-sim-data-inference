"""Render the annotated figures used by robot_info.md.
Run from test/sim/robot:   MUJOCO_GL=egl ../../../.venv/bin/python make_robot_info_images.py
Writes robot_info_images/*.png. Studio shots use robot2.xml on a plain floor; camera views use ../native/scene.xml."""
import os, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "robot_info_images"); os.makedirs(OUT, exist_ok=True)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = lambda p, s: ImageFont.truetype(p, s)
C = dict(base=(37, 99, 235), lift=(124, 58, 237), arm=(234, 88, 12), grip=(220, 38, 38), cam=(22, 163, 74), ink=(31, 35, 40), sub=(75, 82, 92))

# home pose of the robot joints (same values as the 'home' keyframe in native/scene.xml)
HOME = {"lift": 0.82, "jaw": -0.15,
        "left": [0.2251, 0.9444, -1.0935, 1.9705, 0.0984, -0.3957, -1.0387],
        "right": [-0.2251, -0.9444, 1.0935, -1.9705, -0.0984, -0.3957, 1.0387]}

def studio_model():
    s = mujoco.MjSpec.from_file(os.path.join(H, "robot2.xml"))
    s.compiler.degree = False                      # robot2.xml stores radians but has no <compiler angle="radian">
    s.visual.global_.offwidth, s.visual.global_.offheight = 2400, 1600
    s.visual.quality.shadowsize = 8192
    s.visual.headlight.ambient = [0.42, 0.42, 0.42]; s.visual.headlight.diffuse = [0.35, 0.35, 0.35]; s.visual.headlight.specular = [0.1, 0.1, 0.1]
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[0.97, 0.97, 0.98], rgb2=[0.86, 0.88, 0.91], width=512, height=3072)
    s.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.90, 0.91, 0.92], rgb2=[0.84, 0.85, 0.87], width=512, height=512)
    mat = s.add_material(name="grid", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="grid", contype=0, conaffinity=0)
    s.worldbody.add_light(pos=[2.5, 2.0, 4.0], dir=[-0.5, -0.4, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.55, 0.55, 0.55], castshadow=1)
    s.worldbody.add_light(pos=[-2.0, -2.5, 3.0], dir=[0.4, 0.5, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.25, 0.25, 0.27], castshadow=0)
    return s.compile()

def set_pose(m, d, lift=None, jaw=None):
    for side in ("left", "right"):
        for k, q in enumerate(HOME[side]): d.qpos[m.jnt_qposadr[m.joint(f"{side}_joint{k + 1}").id]] = q
        j = HOME["jaw"] if jaw is None else jaw
        d.qpos[m.jnt_qposadr[m.joint(f"{side}_jaw_left").id]] = j; d.qpos[m.jnt_qposadr[m.joint(f"{side}_jaw_right").id]] = -j
    d.qpos[m.jnt_qposadr[m.joint("lift").id]] = HOME["lift"] if lift is None else lift
    mujoco.mj_forward(m, d)

def free_cam(lookat, dist, az, el):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat; c.distance = dist; c.azimuth = az; c.elevation = el
    return c

class Shot:
    """Render one view and project world points into its pixels."""
    def __init__(self, m, d, cam, W, Hh, opt=None, shadow=True):
        self.W, self.H = W, Hh
        r = mujoco.Renderer(m, Hh, W); r.update_scene(d, camera=cam, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
        g = mujoco.mjv_averageCamera(r.scene.camera[0], r.scene.camera[1])   # camera[0]/[1] are the stereo eyes
        self.pos, self.fw, self.up = np.array(g.pos), np.array(g.forward), np.array(g.up)
        self.top, self.bot, self.near = g.frustum_top, g.frustum_bottom, g.frustum_near
        self.img = Image.fromarray(r.render()).convert("RGBA"); r.close()
    def px(self, p):
        v = np.asarray(p, float) - self.pos; z = v @ self.fw; x = v @ np.cross(self.fw, self.up); y = v @ self.up
        hh = (self.top - self.bot) / 2; hw = hh * self.W / self.H
        return (self.W / 2 + (x / z * self.near) / hw * self.W / 2, self.H / 2 - (y / z * self.near - (self.top + self.bot) / 2) / hh * self.H / 2)

def _box(dr, x, y, lines, col, ft):
    w = max(dr.textlength(s, font=f) for s, f in lines) + 28; h = sum(f.size + 6 for _, f in lines) + 16
    return w, h

def _draw_box(dr, bx, by, lines, col, ft, w, h):
    dr.rounded_rectangle([bx, by, bx + w, by + h], radius=10, fill=(255, 255, 255, 240), outline=col + (255,), width=3)
    yy = by + 9
    for s, f in lines:
        dr.text((bx + 14, yy), s, font=f, fill=(C["ink"] if f is ft else C["sub"]) + (255,)); yy += f.size + 6

def _lines(t, sub, fs):
    ft, fsub = font(FB, fs), font(FR, int(fs * 0.78))
    return [(t, ft)] + [(sl, fsub) for sl in (sub.split("\n") if sub else [])], ft

def _dot(dr, a, col):
    r = 7; dr.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], fill=col + (255,), outline=(255, 255, 255, 255), width=2)

def callouts(img, items, side, x_col, y0, y1, fs=24):
    """items: (anchor_px, title, subtitle, colour). Labels stacked in a column on one side with leader lines."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    boxes = []
    for a, t, sub, col in items:
        lines, ft = _lines(t, sub, fs); w, h = _box(dr, 0, 0, lines, col, ft)
        boxes.append(dict(a=a, lines=lines, ft=ft, w=w, h=h, col=col, y=a[1] - h / 2))
    boxes.sort(key=lambda b: b["a"][1]); gap = 12
    for i in range(1, len(boxes)):                      # push down to remove overlaps, then pull up from the bottom
        boxes[i]["y"] = max(boxes[i]["y"], boxes[i - 1]["y"] + boxes[i - 1]["h"] + gap)
    if boxes and boxes[-1]["y"] + boxes[-1]["h"] > y1:
        boxes[-1]["y"] = y1 - boxes[-1]["h"]
        for i in range(len(boxes) - 2, -1, -1): boxes[i]["y"] = min(boxes[i]["y"], boxes[i + 1]["y"] - boxes[i]["h"] - gap)
    for b in boxes:
        b["y"] = max(b["y"], y0)
        bx = x_col if side == "left" else x_col - b["w"]
        ex = bx + b["w"] if side == "left" else bx; ey = b["y"] + b["h"] / 2
        dr.line([b["a"], (ex, ey)], fill=b["col"] + (255,), width=3); _dot(dr, b["a"], b["col"])
        _draw_box(dr, bx, b["y"], b["lines"], b["col"], b["ft"], b["w"], b["h"])
    return Image.alpha_composite(img, ov)

def pin(img, a, box_xy, t, sub, col, fs=22):
    """One label at an explicit position (box top-left), leader line to anchor a."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    lines, ft = _lines(t, sub, fs); w, h = _box(dr, 0, 0, lines, col, ft); bx, by = box_xy
    e = (min(max(a[0], bx), bx + w), min(max(a[1], by), by + h))
    dr.line([a, e], fill=col + (255,), width=3); _dot(dr, a, col); _draw_box(dr, bx, by, lines, col, ft, w, h)
    return Image.alpha_composite(img, ov)

def tag(img, xy, text, size=28, col=None, bold=True):
    """Text on a white rounded background."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov); f = font(FB if bold else FR, size)
    w = dr.textlength(text, font=f); x, y = xy
    dr.rounded_rectangle([x - 10, y - 6, x + w + 10, y + size + 10], radius=8, fill=(255, 255, 255, 235))
    dr.text((x, y), text, font=f, fill=(col or C["ink"]) + (255,))
    return Image.alpha_composite(img, ov)

def title(img, text, sub=None):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    f1, f2 = font(FB, 34), font(FR, 22)
    w = max(dr.textlength(text, font=f1), dr.textlength(sub or "", font=f2))
    dr.rounded_rectangle([12, 10, 44 + w, 100 if sub else 64], radius=10, fill=(255, 255, 255, 235))
    dr.text((28, 20), text, font=f1, fill=C["ink"] + (255,))
    if sub: dr.text((28, 64), sub, font=f2, fill=C["sub"] + (255,))
    return Image.alpha_composite(img, ov)

def arrow(img, p0, p1, col, w=6, head=22):
    dr = ImageDraw.Draw(img); p0, p1 = np.array(p0, float), np.array(p1, float); col = col + (255,)
    u = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-u[1], u[0]])
    dr.line([tuple(p0), tuple(p1 - u * head * 0.6)], fill=col, width=w)
    dr.polygon([tuple(p1), tuple(p1 - u * head + n * head * 0.5), tuple(p1 - u * head - n * head * 0.5)], fill=col)

def save(img, name):
    img.convert("RGB").save(os.path.join(OUT, name), optimize=True); print("wrote", name)

def split_lr(items, xmid):
    return [it for it in items if it[0][0] < xmid], [it for it in items if it[0][0] >= xmid]

m = studio_model(); d = mujoco.MjData(m); set_pose(m, d)
X = lambda n: d.xpos[m.body(n).id].copy(); S = lambda n: d.site_xpos[m.site(n).id].copy()
A = lambda n: d.xanchor[m.joint(n).id].copy(); CAMP = lambda n: d.cam_xpos[m.camera(n).id].copy()

# 1. overview -------------------------------------------------------------------------------------------------
W, Hh = 1800, 1250
sh = Shot(m, d, free_cam([0.05, 0, 0.85], 3.3, 215, -14), W, Hh)
items = [(sh.px([0.27, 0.15, 0.22]), "Mobile base", "i2rt LinearBot, 4 steerable casters\nsim: base_x / base_y / base_yaw", C["base"]),
         (sh.px([0.07, 0.0, 1.62]), "Lift column", "slide joint 'lift', 0 to 1 m", C["lift"]),
         (sh.px(X("torso") + [0.03, 0, 0.02]), "Chest (torso)", "rides on the lift carriage", C["lift"]),
         (sh.px(CAMP("head_cam")), "Head camera", "head_cam, fovy 80", C["cam"]),
         (sh.px(A("left_joint4")), "Left arm", "AgileX Nero, 7 joints", C["arm"]),
         (sh.px(A("right_joint4")), "Right arm", "AgileX Nero, 7 joints", C["arm"]),
         (sh.px(S("left_tcp")), "YUBI gripper", "2 jaw joints, 1 actuator", C["grip"]),
         (sh.px(CAMP("right_wrist_cam")), "Wrist camera", "left_wrist_cam / right_wrist_cam", C["cam"])]
l, r_ = split_lr(items, W * 0.47)
img = callouts(sh.img, l, "left", 30, 120, Hh - 30); img = callouts(img, r_, "right", W - 30, 120, Hh - 30)
save(title(img, "Bimanual mobile robot (robot2.xml)", "LinearBot base + lift, chest, two 7-joint Nero arms with YUBI grippers"), "01_overview.png")

# 2. arm joints (right arm, seen from front-right) -----------------------------------------------------------
opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
m.vis.scale.jointlength = 0.55; m.vis.scale.jointwidth = 0.05
W, Hh = 1800, 1250
mid = (A("right_joint1") + S("right_tcp")) / 2
sh = Shot(m, d, free_cam(mid + [0.03, -0.02, -0.02], 1.35, 128, -18), W, Hh, opt)
items = []
for k in range(1, 8):
    j = m.joint(f"right_joint{k}").id; lo, hi = np.degrees(m.jnt_range[j])
    items.append((sh.px(A(f"right_joint{k}")), f"J{k}  right_joint{k}", f"{lo:+.0f} to {hi:+.0f} deg", C["arm"]))
items.append((sh.px(A("right_jaw_left")), "right_jaw_left", "driven by 'right_gripper'", C["grip"]))
items.append((sh.px(A("right_jaw_right")), "right_jaw_right", "mirrors jaw_left (equality)", C["grip"]))
l, r_ = split_lr(items, W * 0.5)
img = callouts(sh.img, l, "left", 30, 120, Hh - 30); img = callouts(img, r_, "right", W - 30, 120, Hh - 30)
save(title(img, "Arm joints: right arm (the left arm mirrors it)", "Each arm: 7 revolute joints + 2 gripper jaw joints. Blue arrows = joint axes"), "02_arm_joints.png")
m.vis.scale.jointlength = 1.0; m.vis.scale.jointwidth = 0.1

# 3. gripper open vs closed ----------------------------------------------------------------------------------
def pad_gap():
    pads = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("right_jaw") and m.geom_condim[g] == 4]
    return np.linalg.norm(d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]]) - m.geom_size[pads[0]][0] - m.geom_size[pads[1]][0]
panels = []
set_pose(m, d, jaw=0.0); look = (S("right_tcp") + X("right_flange")) / 2
for jaw, lab in ((-0.4363, "OPEN: ctrl = -0.4363 rad (-25 deg)"), (0.0, "CLOSED: ctrl = 0")):
    set_pose(m, d, jaw=jaw)
    sh = Shot(m, d, free_cam(look, 0.42, 120, -8), 900, 900)
    it = [(sh.px(A("right_jaw_left")), "jaw_left", "hinge, 0 to -25 deg\nactuated", C["grip"]),
          (sh.px(A("right_jaw_right")), "jaw_right", "hinge, 0 to +25 deg\nfollows jaw_left", C["grip"]),
          (sh.px(S("right_tcp")), "TCP site", "right_tcp", C["arm"]),
          (sh.px(CAMP("right_wrist_cam")), "wrist camera", "right_wrist_cam", C["cam"])]
    l, r_ = split_lr(it, 450)
    im = callouts(sh.img, l, "left", 18, 110, 880, fs=21); im = callouts(im, r_, "right", 882, 110, 880, fs=21)
    im = tag(im, (24, 20), lab, 26); im = tag(im, (24, 62), f"gap between finger pads = {pad_gap() * 1000:.0f} mm", 21, C["grip"], bold=False)
    panels.append(im)
set_pose(m, d)
img = Image.new("RGBA", (1820, 900), (255, 255, 255, 255)); img.paste(panels[0], (0, 0)); img.paste(panels[1], (920, 0))
save(img, "03_gripper_open_closed.png")

# 4. lift range ----------------------------------------------------------------------------------------------
panels = []
for q in (0.0, 0.5, 1.0):
    set_pose(m, d, lift=q)
    sh = Shot(m, d, free_cam([0.05, 0, 1.0], 3.6, 270, -4), 640, 1150)
    im = sh.img; dr = ImageDraw.Draw(im)
    zs = A("left_joint1")[2]; p = sh.px([0.0, 0.0, zs]); p_floor = sh.px([0.0, 0.0, 0.0])
    dr.line([(0, p[1]), (640, p[1])], fill=C["lift"] + (255,), width=3)
    arrow(im, (60, p_floor[1]), (60, p[1]), C["lift"], w=5, head=18)
    im = tag(im, (80, p[1] - 52), f"shoulders at {zs:.2f} m", 26, C["lift"])
    im = tag(im, (24, 20), f"lift = {q:.2f} m", 34)
    panels.append(im)
set_pose(m, d)
img = Image.new("RGBA", (1940, 1150), (255, 255, 255, 255))
for i, p in enumerate(panels): img.paste(p, (i * 650, 0))
save(img, "04_lift_range.png")

# 5. base motion (top view, front up) + casters (low view) ---------------------------------------------------
W, Hh = 1000, 1100; z0 = 0.33
sh = Shot(m, d, free_cam([0.1, 0.0, z0], 3.0, 0, -89.9), W, Hh, shadow=False)
im = sh.img; P = lambda x, y: sh.px([x, y, z0])
o = P(0, 0)
arrow(im, o, P(0.78, 0), C["base"]); arrow(im, o, P(0, 0.62), C["base"])
ts = [(t, P(0.40 * np.cos(t), 0.40 * np.sin(t))) for t in np.radians(np.linspace(115, 245, 60))]
ImageDraw.Draw(im).line([p for _, p in ts], fill=C["base"] + (255,), width=6)
arrow(im, ts[-4][1], P(0.40 * np.cos(np.radians(250)), 0.40 * np.sin(np.radians(250))), C["base"], w=6)
WH = {"FL": (0.19, 0.205), "FR": (0.19, -0.205), "RL": (-0.19, 0.205), "RR": (-0.19, -0.205)}
dr = ImageDraw.Draw(im)
for k, (wx, wy) in WH.items():
    q = sh.px([wx, wy, 0.05]); dr.ellipse([q[0] - 20, q[1] - 20, q[0] + 20, q[1] + 20], outline=(15, 23, 42, 255), width=4)
for k, (wx, wy) in WH.items():
    q = sh.px([wx, wy, 0.05]); dx = 28 if wy < 0 else -66; im = tag(im, (q[0] + dx, q[1] - 16), k, 22, (15, 23, 42))
tip_x, tip_y = P(0.78, 0), P(0, 0.62)
im = tag(im, (tip_x[0] + 20, tip_x[1] - 10), "+X = front   base_x / ctrl base_vx", 22, C["base"])
im = tag(im, (tip_y[0] - 120, tip_y[1] + 26), "+Y = left", 22, C["base"])
im = tag(im, (tip_y[0] - 120, tip_y[1] + 62), "base_y / base_vy", 20, C["base"], bold=False)
rr = P(-0.46, 0); im = tag(im, (rr[0] - 190, rr[1] + 14), "base_yaw / ctrl base_wz (CCW = +)", 22, C["base"])
im = tag(im, (24, Hh - 56), "circles: the 4 caster wheels under the base (FL/FR/RL/RR)", 19, C["sub"], bold=False)
top = title(im, "Base motion (top view)")
sh = Shot(m, d, free_cam([0.0, 0.0, 0.16], 1.75, 215, -8), 1000, 1100)
low = sh.img
low = pin(low, sh.px([0.182, -0.205, 0.05]), (30, 760), "FR caster", "front-right", C["base"])
low = pin(low, sh.px([0.182, 0.205, 0.05]), (330, 840), "FL caster", "front-left", C["base"])
low = pin(low, sh.px([-0.181, 0.206, 0.05]), (690, 760), "RL caster", "rear-left", C["base"])
low = pin(low, sh.px([0.0, 0.0, 0.26]), (640, 330), "Base body", "60 kg in sim, 0.54 x 0.52 m\ncollider box", C["base"])
low = tag(low, (30, 960), "Real robot: every caster has a steer motor + a drive motor.", 20, C["ink"], bold=False)
low = tag(low, (30, 1000), "Sim: casters are fixed meshes; the body slides on x / y / yaw.", 20, C["ink"], bold=False)
low = title(low, "Casters (low view)")
img = Image.new("RGBA", (2010, 1100), (255, 255, 255, 255)); img.paste(top, (0, 0)); img.paste(low, (1010, 0))
save(img, "05_base_wheels.png")

# 6. camera mounts (frustums) -------------------------------------------------------------------------------
opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True
m.vis.scale.camera = 0.6
W, Hh = 1800, 1150
sh = Shot(m, d, free_cam([0.25, 0, 1.2], 1.9, 200, -20), W, Hh, opt)
items = [(sh.px(CAMP("head_cam")), "head_cam", "on a post above the chest, fovy 80\nlooks forward-down at the work area", C["cam"]),
         (sh.px(CAMP("left_wrist_cam")), "left_wrist_cam", "on the left flange, fovy 75\nlooks at the fingertips", C["cam"]),
         (sh.px(CAMP("right_wrist_cam")), "right_wrist_cam", "on the right flange, fovy 75\nlooks at the fingertips", C["cam"])]
l, r_ = split_lr(items, W * 0.5)
img = callouts(sh.img, l, "left", 30, 120, Hh - 30); img = callouts(img, r_, "right", W - 30, 120, Hh - 30)
save(title(img, "On-robot cameras (3)", "Green blocks = camera markers. Head camera moves with the lift, wrist cameras with the arms"), "06_camera_mounts.png")

# 7. what the robot cameras see, in the factory scene --------------------------------------------------------
ms = mujoco.MjModel.from_xml_path(os.path.join(H, "..", "native", "scene.xml"))
ms.vis.global_.offwidth, ms.vis.global_.offheight = 1920, 1080
ds = mujoco.MjData(ms); mujoco.mj_resetDataKeyframe(ms, ds, 0); mujoco.mj_forward(ms, ds)
TW, TH = 960, 540; grid = Image.new("RGBA", (TW * 2, TH * 2), (255, 255, 255, 255))
for i, (cam, lab) in enumerate((("robot_front34", "robot_front34 (fixed scene camera)"), ("head_cam", "head_cam"),
                                ("left_wrist_cam", "left_wrist_cam"), ("right_wrist_cam", "right_wrist_cam"))):
    r = mujoco.Renderer(ms, TH, TW); r.update_scene(ds, camera=cam); im = Image.fromarray(r.render()).convert("RGBA"); r.close()
    grid.paste(tag(im, (24, 18), lab, 28), ((i % 2) * TW, (i // 2) * TH))
grid.convert("RGB").save(os.path.join(OUT, "07_camera_views.jpg"), quality=88); print("wrote 07_camera_views.jpg")
