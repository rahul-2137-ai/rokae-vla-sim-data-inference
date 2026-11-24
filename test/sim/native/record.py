"""Record a demo video of the robot at the packing table (native MuJoCo, offscreen EGL).
MUJOCO_GL=egl python3 record.py out.mp4 [seconds]"""
import sys, subprocess, numpy as np, mujoco
out = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"; T = float(sys.argv[2]) if len(sys.argv) > 2 else 24
m = mujoco.MjModel.from_xml_path("scene.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
W, H, FPS = 1280, 720, 30
jid = lambda n: m.joint(n).id
def arm_q(side): return [m.jnt_qposadr[jid(f"{side}_joint{k}")] for k in range(1, 8)]
def arm_v(side): return [m.jnt_dofadr[jid(f"{side}_joint{k}")] for k in range(1, 8)]

MIRROR = np.array([-1, -1, -1, -1, -1, 1, -1])   # right-arm joints = MIRROR * left-arm joints (symmetric chest)
def ik(side, target, down=True, iters=300):
    """left arm: DLS IK with random restarts (keep best); right arm: mirror of the left solution"""
    if side == "right":
        cx = d.joint("base_x").qpos[0]
        ql, e = ik("left", (2 * cx - target[0], target[1], target[2]), down, iters)
        return MIRROR * ql, e
    rng = np.random.default_rng(0); best = None
    lo_, hi_ = m.jnt_range[[jid(f"left_joint{k}") for k in range(1, 8)]].T
    seeds = [d.qpos[arm_q("left")].copy()] + [rng.uniform(lo_ * 0.7, hi_ * 0.7) for _ in range(24)]
    for sd in seeds:
        q, e = _ik1("left", target, down, iters, sd)
        elbow_pen = 0.0
        if best is None or e + elbow_pen < best[1]: best = (q, e)
        if e < 2e-3: break
    return best
def _ik1(side, target, down, iters, seed):
    dd = mujoco.MjData(m); dd.qpos[:] = d.qpos; dd.qpos[arm_q(side)] = seed; s = m.site(f"{side}_tcp").id
    qa, va = arm_q(side), arm_v(side)
    lo, hi = m.jnt_range[[jid(f"{side}_joint{k}") for k in range(1, 8)]].T
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, s)
        e = np.concatenate([np.array(target) - dd.site_xpos[s], 0.5 * np.cross(dd.site_xmat[s].reshape(3, 3)[:, 2], [0, 0, -1]) if down else np.zeros(3)])
        if np.linalg.norm(e[:3]) < 2e-3 and np.linalg.norm(e[3:]) < 2e-2: break
        J = np.vstack([jp[:, va], jr[:, va]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        dd.qpos[qa] = np.clip(dd.qpos[qa] + 0.5 * dq, lo, hi)
    return dd.qpos[qa].copy(), np.linalg.norm(e[:3])

home = {s: d.qpos[arm_q(s)].copy() for s in ("left", "right")}
TZ = 0.85                                   # packing table top
poses = {
    "above": {"left": ik("left", (0.08, -1.52, TZ + 0.15)), "right": ik("right", (-0.28, -1.52, TZ + 0.15))},
    "down":  {"left": ik("left", (0.08, -1.55, TZ + 0.07)), "right": ik("right", (-0.28, -1.55, TZ + 0.07))},
}
for k, v in poses.items(): print("IK", k, {s: round(float(e), 4) for s, (q, e) in v.items()})
G_OPEN, G_CLOSED = m.actuator("left_gripper").ctrlrange[0], 0.0
# timeline: (t_start, arm pose name, gripper)
plan = [(0, "home", G_OPEN * 0.4), (2.5, "home", G_OPEN * 0.4), (4.5, "above", G_OPEN), (7, "down", G_OPEN), (9.5, "down", G_CLOSED), (11, "above", G_CLOSED),
        (13.5, "above", G_OPEN), (16, "home", G_OPEN * 0.4), (T, "home", G_OPEN * 0.4)]
def target(t):
    for (t0, p0, g0), (t1, p1, g1) in zip(plan, plan[1:]):
        if t0 <= t <= t1:
            a = 0.5 - 0.5 * np.cos(np.pi * min(1, (t - t0) / max(1e-6, (t1 - t0) * 0.8)))
            q = lambda p, s: home[s] if p == "home" else poses[p][s][0]
            return {s: (1 - a) * q(p0, s) + a * q(p1, s) for s in ("left", "right")}, (1 - a) * g0 + a * g1
    return home, plan[-1][2]

cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (-0.1, -1.35, 1.0)
r = mujoco.Renderer(m, H, W)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
steps = int(1 / FPS / m.opt.timestep)
import os, json as _json
DUMP = os.environ.get("DUMP_POSES")           # write per-frame body poses for the Blender/Cycles renderer
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]
frames = []
for f in range(int(T * FPS)):
    t = f / FPS
    q, g = target(t)
    for s in ("left", "right"):
        for k in range(7): d.actuator(f"{s}_joint{k+1}").ctrl = q[s][k]
        d.actuator(f"{s}_gripper").ctrl = g
    LIFT_HOME = 0.70; lift = LIFT_HOME - 0.18 * (max(0, 1 - t / 2.5) + max(0, (t - (T - 2.5)) / 2.5))   # show the linear lift
    d.actuator("lift").ctrl = lift
    for _ in range(steps): mujoco.mj_step(m, d)
    u = t / T                                # slow orbit around the work cell
    cam.azimuth = 165 + 50 * u; cam.elevation = -18 + 4 * np.sin(np.pi * u); cam.distance = 1.75 - 0.15 * np.sin(np.pi * u)
    if DUMP:
        frames.append({"bodies": {m.body(b).name: [d.xpos[b].round(5).tolist(), d.xquat[b].round(6).tolist()] for b in rbodies},
                       "cam": {"lookat": list(cam.lookat), "azimuth": cam.azimuth, "elevation": cam.elevation, "distance": cam.distance}})
    if os.environ.get("NO_VIDEO"): continue
    r.update_scene(d, camera=cam); ff.stdin.write(r.render().tobytes())
ff.stdin.close(); ff.wait(); print("wrote", out)
if DUMP: _json.dump({"fps": FPS, "frames": frames}, open(DUMP, "w")); print("poses", DUMP, len(frames))
