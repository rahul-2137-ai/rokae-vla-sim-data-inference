"""Which visible static geometry near the robot has no collision shape?  python audit_static.py [scene.xml]"""
import sys, os, numpy as np, mujoco, json
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "build_fixed", "scene.xml")
m = mujoco.MjModel.from_xml_path(P); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
def q2R(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)
LO, HI = np.array([-0.95, -1.0, 0.0]), np.array([0.95, 0.75, 1.9])          # everything an arm could touch (reach 0.7 m from shoulders at |x| 0.245, z 1.145)
boxes = [(m.geom_pos[g], q2R(m.geom_quat[g]), m.geom_size[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_contype[g] and m.geom_type[g] == 6]
out = {}
for g in range(m.ngeom):
    if m.geom_bodyid[g] != 0 or m.geom_type[g] != 7 or m.geom_contype[g]: continue
    mid = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ q2R(m.geom_quat[g]).T + m.geom_pos[g]
    F = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]; C = V[F].mean(1); A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    sel = np.all((C > LO) & (C < HI), axis=1); C, A = C[sel], A[sel]; dmin = np.full(len(C), 9.0)
    for p, R_, s in boxes: dmin = np.minimum(dmin, np.linalg.norm(np.clip(np.abs((C - p) @ R_) - s, 0, None), axis=1))
    bad = dmin > 0.015; name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    print("%-18s faces in workspace %6d, area %.2f m2, more than 15 mm from any collider: %.2f m2 (%.0f%%)" % (name, len(C), A.sum(), A[bad].sum(), 100 * A[bad].sum() / max(A.sum(), 1e-9)))
    if bad.any():                                                   # cluster the uncovered faces on a 10 cm grid and list the biggest clumps
        key = np.floor(C[bad] / 0.1).astype(int); u, inv = np.unique(key, axis=0, return_inverse=True); ar = np.bincount(inv.ravel(), A[bad])
        for k in np.argsort(-ar)[:6]: print("      clump near %s  area %.3f m2  max gap %.0f mm" % (((u[k] + 0.5) * 0.1).round(2), ar[k], dmin[bad][inv.ravel() == k].max() * 1000))
