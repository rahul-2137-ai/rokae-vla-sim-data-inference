"""At which jaw angle do the two fingers of the published YUBI geometry touch each other? (upper bound of how far the jaws can close)"""
import mujoco, numpy as np
from scipy.spatial import cKDTree
m = mujoco.MjModel.from_xml_path('build_fixed/scene.xml'); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
for j in ('right_jaw_left', 'right_jaw_right'): m.jnt_range[m.joint(j).id] = (-1, 1)
def verts(body):
    b = m.body(body).id; out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 7 and not m.geom_contype[g]:
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]; out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(out)
jl, jr = m.joint('right_jaw_left'), m.joint('right_jaw_right'); sid = m.site('right_tcp').id; prev = None
for q in np.arange(0.0, 0.1401, 0.005):
    d.qpos[jl.qposadr[0]] = q; d.qpos[jr.qposadr[0]] = -q; mujoco.mj_forward(m, d); L, Rr = verts('right_jaw_left'), verts('right_jaw_right'); dist, idx = cKDTree(L).query(Rr); k = int(np.argmin(dist))
    tcp = d.site_xpos[sid]; Rm = d.site_xmat[sid].reshape(3, 3); loc = (Rr[k] - tcp) @ Rm; cross = ((L - tcp) @ Rm)[:, 0].max() - ((Rr - tcp) @ Rm)[:, 0].min()
    print('angle %.3f rad (%.1f deg): closest points %.1f mm apart, %.0f mm back from the tip; overlap along closing axis %.1f mm' % (q, np.degrees(q), dist.min() * 1000, -loc[2] * 1000, cross * 1000))
    if cross > 0 and prev is None: prev = q
print('fingers first cross between %.3f and %.3f rad' % (prev - 0.005, prev) if prev else 'no crossing up to 0.14 rad')
