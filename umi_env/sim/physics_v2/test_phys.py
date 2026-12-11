"""Checks for the rebuilt physics scene. Small tests only, no data generation.
  python test_phys.py            -> build/test_report.json + printed summary
Compares against the source scene (robot_rokae/build/scene_rokae.xml) where that makes sense.
"""
import os, sys, json, time, collections
import numpy as np, mujoco
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "build", "scene.xml"); OLD = os.path.join(HERE, "..", "robot_rokae", "build", "scene_rokae.xml")
OB, OG, OJ = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_JOINT
REP = {}
def q2R(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)
def bname(m, b): return mujoco.mj_id2name(m, OB, b) or "world"
def top(m, b):
    while m.body_parentid[b] != 0: b = m.body_parentid[b]
    return b
def body_geoms(m, b):                                              # a shoe's spring-mounted collar pieces sit in child bodies at the shoe origin: count them with the shoe
    sn = "sneaker" in bname(m, b); return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b or (sn and m.body_parentid[m.geom_bodyid[g]] == b)]
def mesh_verts(m, g):
    mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]; return v @ q2R(m.geom_quat[g]).T + m.geom_pos[g]
def vis_verts(m, b):
    V = [mesh_verts(m, g) for g in body_geoms(m, b) if m.geom_type[g] == 7 and not m.geom_contype[g]]; return np.concatenate(V) if V else np.zeros((0, 3))
def dist_to_colliders(m, b, P, skip=-1):
    """distance from points P (body frame) to the nearest collider of body b (0 inside)"""
    dmin = np.full(len(P), 9.0)
    for g in body_geoms(m, b):
        if not m.geom_contype[g] or g == skip: continue
        t = m.geom_type[g]; L = (P - m.geom_pos[g]) @ q2R(m.geom_quat[g]); s = m.geom_size[g]
        if t == 6: dd = np.linalg.norm(np.clip(np.abs(L) - s, 0, None), axis=1)
        elif t == 5: r = np.hypot(L[:, 0], L[:, 1]) - s[0]; z = np.abs(L[:, 2]) - s[1]; dd = np.hypot(np.clip(r, 0, None), np.clip(z, 0, None))
        elif t == 3: z = np.clip(L[:, 2], -s[1], s[1]); dd = np.clip(np.linalg.norm(L - np.c_[0 * z, 0 * z, z], axis=1) - s[0], 0, None)
        elif t == 2: dd = np.clip(np.linalg.norm(L, axis=1) - s[0], 0, None)
        elif t == 7:                                                # convex mesh: signed distance to the hull planes (exact inside, upper bound on the gap outside is fine here)
            from scipy.spatial import ConvexHull
            mid = m.geom_dataid[g]; hv = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]; h = ConvexHull(hv); dd = np.clip((L @ h.equations[:, :3].T + h.equations[:, 3]).max(1), 0, None)
        else: continue
        dmin = np.minimum(dmin, dd)
    return dmin
def collider_samples(m, b):
    S = []
    for g in body_geoms(m, b):
        if not m.geom_contype[g] or any(k in (mujoco.mj_id2name(m, OG, g) or '') for k in ('_cam', '_pcol', 'head_cam', 'boom')): continue   # copies of primitive visuals: exact by construction
        t = m.geom_type[g]; s = m.geom_size[g]
        if t == 6: u = np.linspace(-1, 1, 7); P = np.array([(a, c, e) for a in u for c in u for e in u if max(abs(a), abs(c), abs(e)) == 1]) * s
        elif t == 7: mid = m.geom_dataid[g]; P = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        elif t == 5: a = np.linspace(0, 2 * np.pi, 16, endpoint=False); P = np.concatenate([np.c_[s[0] * np.cos(a), s[0] * np.sin(a), z * np.ones(16)] for z in (-s[1], 0, s[1])])
        else: continue
        W = P @ q2R(m.geom_quat[g]).T + m.geom_pos[g]; c = W.mean(0); out = W + 0.0015 * (W - c) / np.maximum(np.linalg.norm(W - c, axis=1, keepdims=True), 1e-9)
        S.append(W[dist_to_colliders(m, b, out, skip=g) > 1e-6])   # only the outer skin: samples buried in a neighbouring collider are dropped
    return np.concatenate(S) if S else np.zeros((0, 3))
def fit(m, name):
    b = mujoco.mj_name2id(m, OB, name)
    if b < 0: return None
    V = vis_verts(m, b)
    if not len(V): return None
    d = dist_to_colliders(m, b, V); S = collider_samples(m, b); ex = cKDTree(V).query(S)[0] if len(S) else np.zeros(1)
    return dict(vis_out3=round(float((d > .003).mean() * 100), 1), vis_out10=round(float((d > .01).mean() * 100), 1), vis_max_mm=round(float(d.max() * 1000), 1),
                col_excess3=round(float((ex > .003).mean() * 100), 1), col_excess10=round(float((ex > .01).mean() * 100), 1), col_excess_max_mm=round(float(ex.max() * 1000), 1), ncol=int(sum(1 for g in body_geoms(m, b) if m.geom_contype[g])))

mo = mujoco.MjModel.from_xml_path(OLD); mn = mujoco.MjModel.from_xml_path(NEW)
# ------------------------------------------------------------ T1 collider fit, both directions
print("T1 collider fit: % of visual surface points further than 3 / 10 mm outside any collider | % of collider surface samples further than 3 / 10 mm from the visual surface")
REP["fit"] = {}
for name in ["right_jaw_left", "right_jaw_right", "right_flange", "torso", "umi_sneaker_L", "umi_sneaker_L_v1", "umi_sneaker_L_v2", "umi_sneaker_L_v3", "umi_sneaker_R"]:
    a, b = fit(mo, name), fit(mn, name); REP["fit"][name] = dict(old=a, new=b)
    print("  %-18s old: out %5.1f / %5.1f  max %5.1f mm  excess %5.1f / %5.1f (%d col)   new: out %5.1f / %5.1f  max %5.1f mm  excess %5.1f / %5.1f (%d col)" % (name, a["vis_out3"], a["vis_out10"], a["vis_max_mm"], a["col_excess3"], a["col_excess10"], a["ncol"], b["vis_out3"], b["vis_out10"], b["vis_max_mm"], b["col_excess3"], b["col_excess10"], b["ncol"]))
for box in ["umi_brown_box", "umi_box_v1"]:                        # boxes: visual of the old single mesh vs old colliders, and new body + flaps
    b = mujoco.mj_name2id(mo, OB, box); d = dist_to_colliders(mo, b, vis_verts(mo, b)); bn = mujoco.mj_name2id(mn, OB, box); dn = [dist_to_colliders(mn, bn, vis_verts(mn, bn))]
    for c in range(mn.nbody):
        if mn.body_parentid[c] == bn: dn.append(dist_to_colliders(mn, c, vis_verts(mn, c)))
    dn = np.concatenate(dn); REP["fit"][box] = dict(old_out3=round(float((d > .003).mean() * 100), 1), old_max_mm=round(float(d.max() * 1000), 1), new_out3=round(float((dn > .003).mean() * 100), 1), new_max_mm=round(float(dn.max() * 1000), 1))
    print("  %-18s old: %.0f%% of visual points >3 mm outside, max %.0f mm    new (with hinged flaps): %.0f%%, max %.1f mm" % (box, REP["fit"][box]["old_out3"], REP["fit"][box]["old_max_mm"], REP["fit"][box]["new_out3"], REP["fit"][box]["new_max_mm"]))

# ------------------------------------------------------------ T2 home pose and settle
def pair_counts(m, d):
    c = collections.Counter(); worst = 0.0
    for i in range(d.ncon):
        k = d.contact[i]; a, b = sorted((bname(m, m.geom_bodyid[k.geom1]), bname(m, m.geom_bodyid[k.geom2]))); c[(a, b)] += 1; worst = min(worst, k.dist)
    return c, -worst * 1000
d = mujoco.MjData(mn); mujoco.mj_resetDataKeyframe(mn, d, 0); mujoco.mj_forward(mn, d); c0, w0 = pair_counts(mn, d)
robot = mujoco.mj_name2id(mn, OB, "robot"); isrob = lambda n: n != "world" and top(mn, mujoco.mj_name2id(mn, OB, n)) == robot
bad0 = {"%s|%s" % k: v for k, v in c0.items() if isrob(k[0]) or isrob(k[1])}
wk = min(range(d.ncon), key=lambda i: d.contact[i].dist) if d.ncon else -1
if wk >= 0: print("   deepest home contact:", mujoco.mj_id2name(mn, OG, d.contact[wk].geom1), mujoco.mj_id2name(mn, OG, d.contact[wk].geom2), round(d.contact[wk].dist * 1000, 2), "mm")
print("T2 home pose: %d contacts, robot contacts %s, max penetration %.2f mm" % (d.ncon, bad0 or "none", w0))
free = [j for j in range(mn.njnt) if mn.jnt_type[j] == 0]; flapj = [j for j in range(mn.njnt) if "flap" in (mujoco.mj_id2name(mn, OJ, j) or "")]
p0 = np.array([d.qpos[mn.jnt_qposadr[j]:mn.jnt_qposadr[j] + 3].copy() for j in free]); t0 = time.time(); n = int(3.0 / mn.opt.timestep); wmax = 0
for i in range(n):
    mujoco.mj_step(mn, d)
    if i % 50 == 0: wmax = max(wmax, pair_counts(mn, d)[1])
wall = time.time() - t0; p1 = np.array([d.qpos[mn.jnt_qposadr[j]:mn.jnt_qposadr[j] + 3] for j in free]); drift = np.linalg.norm(p1 - p0, axis=1) * 1000
fl = {mujoco.mj_id2name(mn, OJ, j): round(float(np.degrees(d.qpos[mn.jnt_qposadr[j]])), 2) for j in flapj}; c1, w1 = pair_counts(mn, d)
bad1 = {"%s|%s" % k: v for k, v in c1.items() if isrob(k[0]) or isrob(k[1])}
spd = {a: float(np.abs(d.qvel[mn.jnt_dofadr[j]:mn.jnt_dofadr[j] + 6]).max()) for j, a in zip(free, [bname(mn, mn.jnt_bodyid[j]) for j in free])}
REP["settle"] = dict(home_contacts=int(sum(c0.values())), home_robot_contacts=bad0, drift_mm_max=round(float(drift.max()), 2), flap_angle_drift_deg=fl, max_penetration_mm=round(float(max(wmax, w1)), 2), robot_contacts_after=bad1, max_speed_after=round(max(spd.values()), 4), realtime_factor=round(3.0 / wall, 2))
print("   after 3 s: max object drift %.2f mm, max residual speed %.4f, flap angle drift (deg) %s, max penetration %.2f mm, robot contacts %s, sim runs at %.1fx real time (full scene, 1 thread)" % (drift.max(), max(spd.values()), fl, max(wmax, w1), bad1 or "none", 3.0 / wall))
# old scene speed for comparison
do = mujoco.MjData(mo); mujoco.mj_resetDataKeyframe(mo, do, 0); t0 = time.time()
for i in range(int(3.0 / mo.opt.timestep)): mujoco.mj_step(mo, do)
REP["settle"]["realtime_factor_old"] = round(3.0 / (time.time() - t0), 2); print("   source scene for comparison: %.1fx real time" % REP["settle"]["realtime_factor_old"])

# ------------------------------------------------------------ T3 flaps: a shoe dropped on each flap must be stopped, the flap bends and springs back
def set_free(m, d, name, pos, quat=(1, 0, 0, 0)):
    b = mujoco.mj_name2id(m, OB, name); a = m.jnt_qposadr[m.body_jntadr[b]]; d.qpos[a:a + 3] = pos; d.qpos[a + 3:a + 7] = quat; va = m.jnt_dofadr[m.body_jntadr[b]]; d.qvel[va:va + 6] = 0
REP["flaps"] = []; print("T3 flaps: a shoe dropped from 6 cm onto each flap of the brown box")
mn_full = mn; mn = mujoco.MjModel.from_xml_path(NEW)                # robot colliders off for this test only: the home-pose gripper hangs over one flap
for g in range(mn.ngeom):
    if mn.geom_bodyid[g] and top(mn, mn.geom_bodyid[g]) == robot: mn.geom_contype[g] = 0; mn.geom_conaffinity[g] = 0
box = "umi_brown_box"; bb = mujoco.mj_name2id(mn, OB, box)
for c in range(mn.nbody):
    if not bname(mn, c).startswith(box + "_") or not ("flap" in bname(mn, c) or "wall" in bname(mn, c)): continue
    d = mujoco.MjData(mn); mujoco.mj_resetDataKeyframe(mn, d, 0); mujoco.mj_forward(mn, d); g = next(g for g in body_geoms(mn, c) if mn.geom_contype[g]); tip = d.geom_xpos[g].copy(); j = mn.body_jntadr[c]; qa = mn.jnt_qposadr[j]
    other = "umi_sneaker_R"; set_free(mn, d, other, (3.0, 3.0, 0.2)); shoe = "umi_sneaker_L"; sub = {c} | {x for x in range(mn.nbody) if mn.body_parentid[x] == c}; ztop = max(d.geom_xpos[k][2] + mn.geom_rbound[k] for k in range(mn.ngeom) if mn.geom_bodyid[k] in sub and mn.geom_contype[k])
    set_free(mn, d, shoe, (tip[0], tip[1], max(tip[2], ztop) + 0.06)); sb = mujoco.mj_name2id(mn, OB, shoe); mujoco.mj_forward(mn, d)
    touched = False; maxdef = 0; minz = 9; pen = 0; q_rest = d.qpos[qa]; others = set()
    for i in range(int(2.0 / mn.opt.timestep)):
        mujoco.mj_step(mn, d); maxdef = max(maxdef, abs(d.qpos[qa]))
        for k in range(d.ncon):
            cn = d.contact[k]; b1, b2 = mn.geom_bodyid[cn.geom1], mn.geom_bodyid[cn.geom2]
            if c in (b1, b2) and (sb in (b1, b2) or mn.body_parentid[b1] == sb or mn.body_parentid[b2] == sb): touched = True; pen = max(pen, -cn.dist)
            elif sb in (b1, b2) and i < 150: others.add(bname(mn, b1 if b2 == sb else b2))
    set_free(mn, d, shoe, (3.0, 3.4, 0.2))
    for i in range(int(1.5 / mn.opt.timestep)): mujoco.mj_step(mn, d)
    r = dict(flap=bname(mn, c), shoe_touched_flap=bool(touched), max_deflection_deg=round(float(np.degrees(maxdef)), 1), max_penetration_mm=round(pen * 1000, 2), angle_after_release_deg=round(float(np.degrees(d.qpos[qa])), 1), shoe_first_touched=sorted(others)); REP["flaps"].append(r); print("  ", r)

# ------------------------------------------------------------ T4 pinch: close the gripper on a shoe side wall and hold it against gravity
print("T4 pinch on the shoe collar wall (gripper at the home pose, shoe placed between the pads, then released into the grip)")
REP["pinch"] = []
def pinch(m, label, force=None, seconds=2.5, shut=None):
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); side = "right"; shoe = "umi_sneaker_L"; sb = mujoco.mj_name2id(m, OB, shoe)
    tcp = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, side + "_tcp")].copy(); Rt = d.site_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, side + "_tcp")].reshape(3, 3).copy()
    wall = next(g for g in body_geoms(m, sb) if (mujoco.mj_id2name(m, OG, g) or "").endswith("_w3p") or (mujoco.mj_id2name(m, OG, g) or "").endswith("_w2p")); wp = m.geom_pos[g_ := wall].copy(); wz = wp[2] + m.geom_size[wall][2] - 0.012
    Rw = q2R(m.geom_quat[wall])                                      # wall frame in the shoe: x tangent, y normal
    # shoe orientation: wall normal along the jaw closing axis (tcp x), wall tangent along tcp y, shoe up = -tcp z (gripper approaches along its z)
    Ms = np.stack([Rw[:, 0], Rw[:, 1], np.array([0, 0, 1.0])], 1); Mw = np.stack([Rt[:, 1], Rt[:, 0], -Rt[:, 2]], 1)   # wall tangent -> tcp y, wall normal -> closing axis (tcp x), shoe up -> against the approach axis
    Rs = Mw @ Ms.T; wtop = wp[2] + m.geom_size[wall][2]; ps = (tcp - 0.022 * Rt[:, 2]) - Rs @ np.array([wp[0], wp[1], wtop]); q = np.zeros(4); mujoco.mju_mat2Quat(q, Rs.reshape(9))
    act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "_gripper"); lo, hi = m.actuator_ctrlrange[act]; openv, closev = (lo, hi)
    if force is not None: m.actuator_forcerange[act] = (-force, force)
    if shut is not None:                                           # what the old collection code did at run time (widen_jaws): pads may pass through each other
        for jn, r in ((side + "_jaw_left", (-0.436, shut)), (side + "_jaw_right", (-shut, 0.436))): m.jnt_range[mujoco.mj_name2id(m, OJ, jn)] = r
        m.actuator_ctrlrange[act] = (-0.436, shut); closev = shut
    for o in ("umi_sneaker_R",): set_free(m, d, o, (3, 3, 0.2))
    d.ctrl[:] = m.key_ctrl[0]; d.ctrl[act] = openv; a = m.jnt_qposadr[m.body_jntadr[sb]]; va = m.jnt_dofadr[m.body_jntadr[sb]]
    for i in range(int(0.6 / m.opt.timestep)): d.qpos[a:a + 3] = ps; d.qpos[a + 3:a + 7] = q; d.qvel[va:va + 6] = 0; mujoco.mj_step(m, d)          # open, shoe held in place
    d.ctrl[act] = closev
    for i in range(int(0.8 / m.opt.timestep)): d.qpos[a:a + 3] = ps; d.qpos[a + 3:a + 7] = q; d.qvel[va:va + 6] = 0; mujoco.mj_step(m, d)          # close on the wall
    z0 = d.qpos[a + 2]; pen = 0; nf = 0; jb = [mujoco.mj_name2id(m, OB, side + "_jaw_left"), mujoco.mj_name2id(m, OB, side + "_jaw_right")]; fr = np.zeros(6)
    for i in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if i % 10 == 0:
            for k in range(d.ncon):
                cn = d.contact[k]; b1, b2 = m.geom_bodyid[cn.geom1], m.geom_bodyid[cn.geom2]
                if (b1 in jb and (b2 == sb or m.body_parentid[b2] == sb)) or (b2 in jb and (b1 == sb or m.body_parentid[b1] == sb)): pen = max(pen, -cn.dist); mujoco.mj_contactForce(m, d, k, fr); nf = max(nf, fr[0])
    ja = d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, OJ, side + "_jaw_left")]]
    wj = [j for j in range(m.njnt) if m.jnt_type[j] == 2 and m.body_parentid[m.jnt_bodyid[j]] == sb and not __import__("re").search(r"_u\d+t_j$", mujoco.mj_id2name(m, OJ, j) or "")]; give = max([abs(d.qpos[m.jnt_qposadr[j]]) for j in wj] + [0.0]) * 1000      # T025: shoe v1's lace-area top slides are not collar give
    r = dict(case=label, collar_give_mm=round(float(give), 2), held=bool(z0 - d.qpos[a + 2] < 0.02), slip_mm=round(float((z0 - d.qpos[a + 2]) * 1000), 1), max_pad_penetration_mm=round(pen * 1000, 2), max_normal_force_N=round(float(nf), 1), jaw_angle_deg=round(float(np.degrees(ja)), 1), jaw_range_deg=np.degrees(m.jnt_range[mujoco.mj_name2id(m, OJ, side + "_jaw_left")]).round(1).tolist())
    REP["pinch"].append(r); print("  ", r); return r
try:
    pinch(mujoco.MjModel.from_xml_path(NEW), "new scene (jaws stop when the pad tips meet, 3 N.m)")
    pinch(mujoco.MjModel.from_xml_path(OLD), "source scene with the old run-time jaw widening (0.12 rad, 20 N.m)", shut=0.12)
except Exception as e:
    import traceback; traceback.print_exc(); REP["pinch"].append(dict(error=str(e)))
json.dump(REP, open(os.path.join(HERE, "build", "test_report.json"), "w"), indent=1, default=str)
print("report:", os.path.join(HERE, "build", "test_report.json"))
