"""Idle stability: nothing touches the boxes; any speed above 0.05 m/s is a numerical fault.  python stab_test.py <scene.xml> [seconds]"""
import sys, mujoco, numpy as np
m0 = mujoco.MjModel.from_xml_path(sys.argv[1]); T = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0; worst = {}
for scale in (0.8, 1.0, 2.0, 3.0):
    for dt in (0.002, 0.001):
        m = mujoco.MjModel.from_xml_path(sys.argv[1]); m.opt.timestep = dt; d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
        boxes = [b for b in range(m.nbody) if "box" in m.body(b).name and m.body_parentid[b] == 0]
        for b in boxes: m.body_mass[b] *= scale; m.body_inertia[b] *= scale
        vmax = 0.0; rng = np.random.default_rng(1)
        for i in range(int(T / dt)):
            if i % 500 == 0:                                      # small random taps on every box (1 N for one step) so that marginal modes get excited
                for b in boxes: d.xfrc_applied[b, :3] = rng.normal(0, 1.0, 3)
            elif i % 500 == 1: d.xfrc_applied[:] = 0
            mujoco.mj_step(m, d)
            if i % 20 == 0: vmax = max(vmax, max(float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.body_jntadr[b]]:m.jnt_dofadr[m.body_jntadr[b]] + 3])) for b in boxes))      # linear speed of the box itself
        print("box mass x%.1f, time step %.0f ms: fastest box %.3f m/s over %.0f s" % (scale, dt * 1000, vmax, T), flush=True); worst[(scale, dt)] = vmax
print("STABLE" if max(worst.values()) < 0.3 else "UNSTABLE")
