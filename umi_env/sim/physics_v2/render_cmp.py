"""old vs new colliders, side by side: python render_cmp.py -> build/colliders_*.png"""
import os, numpy as np, mujoco, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); NEW = os.path.join(HERE, "build", "scene.xml"); OLD = os.path.join(HERE, "..", "robot_rokae", "build", "scene_rokae.xml")
def shot(path, lookat, dist, az, el, groups):
    m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    for g in range(m.ngeom):
        if m.geom_group[g] == 3: m.geom_rgba[g] = (1.0, 0.35, 0.05, 0.6) if m.geom_bodyid[g] else (0, 0, 0, 0)      # room and table colliders hidden: they did not change
    r = mujoco.Renderer(m, 720, 960); o = mujoco.MjvOption(); o.geomgroup[:] = 0
    for g in groups: o.geomgroup[g] = 1
    c = mujoco.MjvCamera(); c.lookat[:] = lookat; c.distance = dist; c.azimuth = az; c.elevation = el; r.update_scene(d, c, o); img = r.render().copy(); r.close(); return img
def tcp(path):
    m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); return d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_tcp")].copy(), d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "umi_brown_box")].copy(), d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "umi_sneaker_L")].copy()
t, b, s = tcp(NEW)
VIEWS = {"box_flaps": (b + [0, 0, 0.06], 0.75, 60, -28), "shoes": ((s + [0.06, 0, 0.04]), 0.42, 100, -25), "gripper": (t + [0, -0.03, 0.05], 0.30, 200, -10)}
for name, (la, di, az, el) in VIEWS.items():
    rows = []
    for label, path in (("before", OLD), ("after", NEW)):
        a = shot(path, la, di, az, el, (0, 1, 2)); c = shot(path, la, di, az, el, (0, 1, 2, 3)); row = np.concatenate([a, c], 1)
        cv2.putText(row, label + ": what you see", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2); cv2.putText(row, label + ": collision shapes (orange)", (980, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2); rows.append(row)
    out = os.path.join(HERE, "build", "colliders_%s.jpg" % name); cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
