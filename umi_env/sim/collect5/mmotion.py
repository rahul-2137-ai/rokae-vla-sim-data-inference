"""mink-based hand-path follower for the dual AR5 robot.
The planner gives a hand path (one pose per control step); this turns it into joint motion with a QP per step (mink):
hand pose task (orientation weight can vary along the path), posture task (keeps the elbow near a natural pose), damping,
and as hard limits: joint ranges, AR5 joint speed limits, and a minimum distance between the two arms.
If the arm cannot keep up within its speed limits the path is slowed down (the target waits), never cut short."""
import os, re, numpy as np, mujoco, mink
import xml.etree.ElementTree as ET
VLIM_DEG = [175, 175, 270, 300, 240, 240, 240]
def robot_only_xml(lean):
    """the robot without room and objects (same joint names): a small model for the QP"""
    out = lean.replace(".xml", "_robot.xml")
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(lean): return out
    tree = ET.parse(lean); root = tree.getroot(); wb = root.find("worldbody"); gone = set()
    for el in list(wb):
        if el.tag == "body" and el.get("name") != "robot":
            gone |= {b.get("name") for b in el.iter("body")}; wb.remove(el)
        elif el.tag == "geom": wb.remove(el)
    for tag in ("keyframe",):
        k = root.find(tag)
        if k is not None: root.remove(k)
    ct = root.find("contact")
    if ct is not None:
        for ex in list(ct):
            if ex.get("body1") in gone or ex.get("body2") in gone: ct.remove(ex)
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}; a = root.find("asset")
    for me in list(a.findall("mesh")):
        if me.get("name") not in used: a.remove(me)
    tree.write(out); return out
class Follower:
    def __init__(self, lean, speed_fraction=0.8, arm_gap=0.03):
        self.m = mujoco.MjModel.from_xml_path(robot_only_xml(lean)); m = self.m; self.cfg = mink.Configuration(m); self.dt = 0.02; self.J = {}; self.dof = {}; self.site = {}
        for s in ("left", "right"):
            jn = ["%s_joint%d" % (s, k) for k in range(1, 8)]; self.J[s] = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); self.dof[s] = [int(m.jnt_dofadr[m.joint(n).id]) for n in jn]; self.site[s] = "%s_tcp" % s
        self.jaw = {s: [int(m.jnt_qposadr[m.joint("%s_jaw_%s" % (s, k)).id]) for k in ("left", "right")] for s in ("left", "right")}
        self.jawdof = [int(m.jnt_dofadr[m.joint("%s_jaw_%s" % (s, k)).id]) for s in ("left", "right") for k in ("left", "right")]
        vel = {"%s_joint%d" % (s, k + 1): np.radians(VLIM_DEG[k]) * speed_fraction * (0.55 if k >= 4 else 1.0) for s in ("left", "right") for k in range(7)}
        def arm_geoms(s):
            root = m.body("%s_mount" % s).id; ids = []
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                while b and b != root: b = m.body_parentid[b]
                if b == root and m.geom_contype[g] and "base_link" not in m.body(m.geom_bodyid[g]).name and "link1" not in m.body(m.geom_bodyid[g]).name: ids.append(g)
            return ids
        self.limits = [mink.ConfigurationLimit(m, min_distance_from_limits=0.01), mink.VelocityLimit(m, vel), mink.CollisionAvoidanceLimit(m, [(arm_geoms("left"), arm_geoms("right"))], minimum_distance_from_collisions=arm_gap, collision_detection_distance=0.12)]
        # position (metres) must outweigh orientation (radians): the hand stays on its path, the wrist turns as far as it can
        self.tasks = {s: mink.FrameTask(self.site[s], "site", position_cost=30.0, orientation_cost=1.0, lm_damping=1e-3) for s in ("left", "right")}
        self.posture = mink.PostureTask(m, cost=1e-2); self.damp = mink.DampingTask(m, cost=2e-3); self.stats = {"steps": 0, "stalls": 0, "qp_fail": 0}
    def set_state(self, q_left, q_right, jaw_left=0.0, jaw_right=0.0):
        q = self.m.qpos0.copy(); q[self.J["left"]] = q_left; q[self.J["right"]] = q_right
        for s, v in (("left", jaw_left), ("right", jaw_right)): q[self.jaw[s][0]] = v; q[self.jaw[s][1]] = -v
        self.cfg.update(q)
    def pose(self, s):
        T = self.cfg.get_transform_frame_to_world(self.site[s], "site"); return T.translation().copy(), T.rotation().as_matrix().copy()
    def follow(self, paths, q_ref, ori_w=None, max_stall=40, pos_tol=0.004, rot_tol=0.08, goal_pull=None):
        """paths = {side: (X[n,3], R[n,3,3])}: arms not in `paths` stay still. q_ref = {side: natural posture}.
        ori_w = {side: weight[n]} (1 = hold the orientation exactly, small = the wrist may turn as it likes at that point).
        Returns ({side: [q7 per step]}, steps) or (None, reason)."""
        m = self.m; n = max(len(p[0]) for p in paths.values()); frozen = [d for s in ("left", "right") if s not in paths for d in self.dof[s]] + self.jawdof
        cons = [mink.DofFreezingTask(m, frozen)] if frozen else []; qp = self.cfg.q.copy()
        for s, qr in q_ref.items(): qp[self.J[s]] = qr
        self.posture.set_target(qp); out = {s: [] for s in ("left", "right")}; i = 0; stall = 0
        while i < n:
            # towards the end the arm is pulled to the known reachable goal posture, so that it arrives on the right side of its wrist limits
            f = (i / max(n - 1, 1)) ** 2; self.posture.set_cost(np.full(m.nv, 1e-2 + (0.6 * f if goal_pull is None else float(goal_pull) * f)))
            tasks = [self.posture, self.damp]
            for s, (X, R) in paths.items():
                k = min(i, len(X) - 1); t = self.tasks[s]; t.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R[k]), X[k]))
                t.set_orientation_cost(float(ori_w[s][k]) if ori_w and s in ori_w else 1.0); tasks.append(t)
            try: v = mink.solve_ik(self.cfg, tasks, self.dt, "daqp", damping=1e-6, limits=self.limits, constraints=cons)
            except Exception as e:
                self.stats["qp_fail"] += 1; return None, "qp: " + type(e).__name__
            self.cfg.integrate_inplace(v, self.dt); self.stats["steps"] += 1
            for s in ("left", "right"): out[s].append(self.cfg.q[self.J[s]].copy())
            late = False
            for s, (X, R) in paths.items():
                k = min(i, len(X) - 1); p, Rc = self.pose(s); w = float(ori_w[s][k]) if ori_w and s in ori_w else 1.0
                er = np.arccos(np.clip((np.trace(Rc.T @ R[k]) - 1) / 2, -1, 1))
                if np.linalg.norm(p - X[k]) > pos_tol or (k >= len(X) - 3 and er > rot_tol): late = True       # orientation has to be right only on arrival
            if late:
                stall += 1; self.stats["stalls"] += 1
                if stall > max_stall:
                    why = []
                    for s, (X, R) in paths.items():
                        k = min(i, len(X) - 1); p, Rc = self.pose(s); q = self.cfg.q[self.J[s]]; lo, hi = m.jnt_range[[m.joint("%s_joint%d" % (s, j)).id for j in range(1, 8)]].T
                        atl = [j + 1 for j in range(7) if min(q[j] - lo[j], hi[j] - q[j]) < 0.02]; why.append("%s pos err %.0f mm, joints at limit %s" % (s, np.linalg.norm(p - X[k]) * 1000, atl))
                    return None, "cannot follow at %d/%d: %s" % (i, n, "; ".join(why))
            else: i += 1; stall = 0
        return out, len(out["left"])
