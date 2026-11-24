"""Tests for the single-arm ROKAE AR5 MuJoCo model (small, CPU only; renders with MUJOCO_GL=egl).
  MUJOCO_GL=egl python test_ar5.py [--variant 08] [--side R]   -> build/test_ar5_<variant>_<side>.json + renders/*.png
1 load  2 hold against gravity (with and without gravity compensation, and with the rated 5 kg payload)
3 joint sweeps at the URDF speed limits  4 self-collision (zero pose, sweeps, random sampling)
5 reach on a table plane at 0.745 m (arm standing on the table, gripper pointing down)  6 render."""
import os, sys, json, math, argparse
import numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar5
H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="08"); ap.add_argument("--side", default="R")
ap.add_argument("--limits", default="safe"); ap.add_argument("--nsamp", type=int, default=20000); ap.add_argument("--no-render", action="store_true")
a = ap.parse_args()
TABLE_Z = 0.745; TOOL = 0.145            # YUBI gripper TCP is 0.145 m beyond the flange face (current gripper)
R = {"variant": a.variant, "side": a.side}

def model(**kw):
    xml, info = ar5.standalone(a.variant, a.side, limits=a.limits, **kw)
    p = os.path.join(H, "build", f"_t_{a.variant}_{a.side}_{a.limits}.xml"); open(p, "w").write(xml)
    return mujoco.MjModel.from_xml_path(p), info

# critically damped kv from the joint-space inertia at a mid pose (arm bent, as in packing)
m, info = model()
d = mujoco.MjData(m); QMID = np.array([0, 0.6, 0, 1.4, 0, 0.3, 0]); d.qpos[:] = QMID; mujoco.mj_forward(m, d)
M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
KV = [2 * math.sqrt(ar5.SIM["kp"][k] * M[k, k]) for k in range(7)]
R["kv"] = [round(v, 3) for v in KV]; R["kp"] = ar5.SIM["kp"]
m, info = model(kv=KV); R["info"] = info
print("1 load:", info["model"], "nq", m.nq, "nu", m.nu, "ngeom", m.ngeom, "link mass %.3f kg" % info["link_mass"])
R["load"] = dict(nq=m.nq, nu=m.nu, ngeom=m.ngeom, link_mass=info["link_mass"])
EFF = np.array(info["effort"]); VEL = np.array(info["velocity"]); lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]

def self_contacts(m, d, skip_world=True):
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if skip_world and (m.body_weldid[b1] == 0 or m.body_weldid[b2] == 0) and not (m.body(b1).name == "base_link" or m.body(b2).name == "base_link"): continue
        if c.dist < 0: out.append((m.body(b1).name, m.body(b2).name, float(c.dist)))
    return out

# ---------------------------------------------------------------- 2 hold against gravity
poses = {"zero (upright)": np.zeros(7), "mid (bent)": QMID, "shoulder 90 deg, arm horizontal": np.array([0, 1.5708, 0, 0, 0, 0, 0]),
         "elbow 90 deg": np.array([0, 0.8, 0, 1.5708, 0, 0.5, 0.3])}
R["hold"] = {}
for gc in (True, False):
    for pl in (0.0, 5.0):
        mm, _ = model(kv=KV, gravcomp=gc, payload=pl); dd = mujoco.MjData(mm)
        for pn, q in poses.items():
            mujoco.mj_resetData(mm, dd); dd.qpos[:] = q; dd.ctrl[:] = q; mujoco.mj_forward(mm, dd)
            peak = np.zeros(7)
            for _ in range(1500):                              # 3 s
                mujoco.mj_step(mm, dd); peak = np.maximum(peak, np.abs(dd.qfrc_actuator[:7]))
            err = np.abs(dd.qpos - q).max(); key = f"gravcomp={'on' if gc else 'off'}, payload={pl:g} kg, {pn}"
            R["hold"][key] = dict(max_err_rad=float(err), peak_torque=peak.round(2).tolist(), saturated=bool(np.any(peak > EFF - 1e-3)))
            print("2 hold:", key, "err %.4f rad" % err, "peak |tau|", peak.round(1), "SATURATED" if np.any(peak > EFF - 1e-3) else "")
# static torque needed (inverse dynamics, no gravcomp) for the worst case: arm stretched horizontally with 5 kg at the flange
mm, _ = model(kv=KV, gravcomp=False, payload=5.0); dd = mujoco.MjData(mm)
dd.qpos[:] = [0, 1.5708, 0, 0, 0, 0, 0]; mujoco.mj_inverse(mm, dd); tau = dd.qfrc_inverse.copy()
R["static_torque_5kg_horizontal"] = dict(tau=tau.round(2).tolist(), limit=EFF.tolist(), ratio=(np.abs(tau) / EFF).round(3).tolist())
print("2 static torque, 5 kg at flange, arm horizontal:", tau.round(1), "limits", EFF, "ratio", (np.abs(tau) / EFF).round(2))

# ---------------------------------------------------------------- 3 joint sweeps (+ self-collision during the sweep)
R["sweep"] = {}
m_nt, _ = model(kv=KV, table=False)          # no table: the sweeps test the arm alone
base_q = np.array([0, 0.5, 0, 1.2, 0, 0, 0])
for k in range(7):
    dd = mujoco.MjData(m_nt); dd.qpos[:] = base_q; dd.ctrl[:] = base_q; mujoco.mj_forward(m_nt, dd)
    a0, a1 = lo[k] + 0.02, hi[k] - 0.02; v = 0.8 * VEL[k]               # 80 % of the URDF speed limit, trapezoid in time
    path = [base_q[k], a0, a1, base_q[k]]; T = sum(abs(path[i + 1] - path[i]) for i in range(3)) / v
    t, n = 0.0, int(T / m.opt.timestep) + 500; seg = 0; target = base_q[k]; err = 0; peak = np.zeros(7); hits = set(); qmin, qmax = 9, -9
    for s in range(n):
        if seg < 3:
            step = math.copysign(v * m.opt.timestep, path[seg + 1] - path[seg]); target += step
            if (step > 0 and target >= path[seg + 1]) or (step < 0 and target <= path[seg + 1]): target = path[seg + 1]; seg += 1
        dd.ctrl[k] = target; mujoco.mj_step(m_nt, dd)
        err = max(err, abs(dd.qpos[k] - target)); peak = np.maximum(peak, np.abs(dd.qfrc_actuator[:7]))
        qmin, qmax = min(qmin, dd.qpos[k]), max(qmax, dd.qpos[k])
        for c in self_contacts(m_nt, dd): hits.add(f"{c[0]}-{c[1]}")
    R["sweep"][f"joint{k + 1}"] = dict(range_cmd=[a0, a1], reached=[float(qmin), float(qmax)], speed=float(v), max_track_err=float(err),
                                       peak_torque=peak.round(2).tolist(), self_contacts=sorted(hits))
    print(f"3 sweep joint{k + 1}: cmd [{a0:.2f},{a1:.2f}] reached [{qmin:.2f},{qmax:.2f}] @ {v:.2f} rad/s  track err {err:.3f}  "
          f"peak tau j{k + 1} {peak[k]:.1f}/{EFF[k]:g}  self-contacts {sorted(hits) or 'none'}")

# ---------------------------------------------------------------- 4 self-collision sampling
dd = mujoco.MjData(m); mujoco.mj_forward(m, dd)
R["selfcol_zero_pose"] = self_contacts(m, dd); print("4 self-collision at zero pose:", R["selfcol_zero_pose"] or "none")
rng = np.random.default_rng(0); cnt = {}; ncol = 0
for i in range(a.nsamp):
    dd.qpos[:] = rng.uniform(lo, hi); mujoco.mj_kinematics(m, dd); mujoco.mj_collision(m, dd)
    sc = [c for c in self_contacts(m, dd) if c[2] < -0.001]
    if sc: ncol += 1
    for c in sc: cnt[f"{c[0]}-{c[1]}"] = cnt.get(f"{c[0]}-{c[1]}", 0) + 1
R["selfcol_random"] = dict(n=a.nsamp, frac_in_collision=ncol / a.nsamp, pairs=dict(sorted(cnt.items(), key=lambda x: -x[1])))
print("4 random configs in self-collision: %.1f %%" % (100 * ncol / a.nsamp), dict(list(R["selfcol_random"]["pairs"].items())[:8]))

# ---------------------------------------------------------------- 5 reach on the table plane
# arm base on the table top (z 0.745); targets: TCP (TOOL m beyond the flange) 0.03 m above the table, gripper pointing
# straight down, any rotation about the vertical. Collision with the table/pedestal and self-collision are rejected.
dd = mujoco.MjData(m); fs = m.site("flange_site").id; tb = m.geom("table").id
WARM = [None]
def ik_down(p, seeds=30):
    for s in range(seeds):
        q = (WARM[0] if WARM[0] is not None else np.array([math.atan2(p[1], p[0]), 0.6, 0, 1.6, 0, 0.8, 0])) if s == 0 else rng.uniform(lo, hi)
        for it in range(300):
            dd.qpos[:] = q; mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
            Rf = dd.site_xmat[fs].reshape(3, 3); tcp = dd.site_xpos[fs] + Rf[:, 2] * TOOL
            ep = p - tcp; eo = np.cross(Rf[:, 2], [0, 0, -1])            # align flange +Z with world -Z
            if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(eo) < 1e-2: break
            jp, jr = np.zeros((3, 7)), np.zeros((3, 7)); mujoco.mj_jacSite(m, dd, jp, jr, fs)
            off = Rf[:, 2] * TOOL; jt = jp - np.cross(off, jr.T).T
            J = np.vstack([jt, 0.5 * jr]); e = np.concatenate([ep, 0.5 * eo])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e), lo, hi)
        ok = np.linalg.norm(ep) < 2e-3 and np.linalg.norm(eo) < 2e-2
        if ok:
            mujoco.mj_collision(m, dd)
            bad = any(c.dist < -0.001 and (m.body(m.geom_bodyid[c.geom1]).name not in ("world", "mount") or m.body(m.geom_bodyid[c.geom2]).name not in ("world", "mount"))
                      for c in dd.contact[:dd.ncon] if not ({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} <= {0, m.body("mount").id, m.body("base_link").id}))
            if not bad: WARM[0] = q.copy(); return q
    return None
radii = np.arange(0.15, 0.80, 0.025); angs = np.radians(np.arange(0, 360, 45)); reach = []
for r_ in radii:
    hit = 0
    for t_ in angs:
        hit += ik_down(np.array([r_ * math.cos(t_), r_ * math.sin(t_), TABLE_Z + 0.03])) is not None
    reach.append(hit / len(angs))
reach = np.array(reach); ok_r = radii[reach >= 0.99]
R["reach_table"] = dict(limits=a.limits, tool_offset_m=TOOL, tcp_height_above_table=0.03, radii=radii.round(3).tolist(), frac_dirs_reachable=reach.round(3).tolist(),
                        full_ring_min=float(ok_r.min()) if len(ok_r) else None, full_ring_max=float(ok_r.max()) if len(ok_r) else None,
                        any_max=float(radii[reach > 0].max()) if np.any(reach > 0) else None)
print("5 reach on table plane (TCP 3 cm above, pointing down): full ring %s..%s m, max any %s m"
      % (R["reach_table"]["full_ring_min"], R["reach_table"]["full_ring_max"], R["reach_table"]["any_max"]))
# straight-arm reach of the flange (kinematic, from the shoulder joint): datasheet "operating radius" check
dd.qpos[:] = 0; mujoco.mj_kinematics(m, dd)
R["shoulder_to_flange_m"] = float(np.linalg.norm(dd.site_xpos[fs] - dd.xpos[m.body("link2").id]))
print("   shoulder(j2) -> flange, arm straight: %.4f m" % R["shoulder_to_flange_m"])

# ---------------------------------------------------------------- 6 render
if not a.no_render:
    os.makedirs(os.path.join(H, "renders"), exist_ok=True)
    rd = mujoco.Renderer(m, 900, 1200); dd = mujoco.MjData(m)
    q = ik_down(np.array([0.45, -0.15, TABLE_Z + 0.03])); dd.qpos[:] = q if q is not None else QMID; mujoco.mj_forward(m, dd)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.2, 0, 1.05]; cam.distance = 2.0; cam.azimuth = 135; cam.elevation = -18
    out = []
    for name, groups in (("visual", {0: 1, 1: 1, 2: 1, 3: 0}), ("colliders", {0: 1, 1: 1, 2: 0, 3: 1})):
        opt = mujoco.MjvOption()
        for g, v in groups.items(): opt.geomgroup[g] = v
        rd.update_scene(dd, cam, opt); img = rd.render(); out.append(img)
    try:
        from PIL import Image
        Image.fromarray(np.concatenate(out, 1)).save(os.path.join(H, "renders", f"ar5_{a.variant}_{a.side}_{a.limits}.png"))
        print("6 render: renders/ar5_%s_%s_%s.png" % (a.variant, a.side, a.limits))
    except Exception as e: print("render save failed", e)
json.dump(R, open(os.path.join(H, "build", f"test_ar5_{a.variant}_{a.side}_{a.limits}.json"), "w"), indent=1, default=float)
os.remove(os.path.join(H, "build", f"_t_{a.variant}_{a.side}_{a.limits}.xml"))
