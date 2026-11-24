import sys, time, mujoco, numpy as np, warp as wp, mujoco_warp as mjw
path, N, res, decim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mjm = mujoco.MjModel.from_xml_path(path); mjd = mujoco.MjData(mjm); mujoco.mj_resetDataKeyframe(mjm, mjd, 0); mujoco.mj_forward(mjm, mjd)
cam = mjm.camera("robot_front34").id
m = mjw.put_model(mjm); d = mjw.put_data(mjm, mjd, nworld=N, nconmax=128, njmax=512)
rc = mjw.create_render_context(mjm, nworld=N, cam_res=(res, res), render_rgb=True, render_depth=False, cam_active=[i == cam for i in range(mjm.ncam)])
out = wp.zeros((N, res, res), dtype=wp.vec3f)
def control_step():
    for _ in range(decim): mjw.step(m, d)
    mjw.refit_bvh(m, d, rc); mjw.render(m, d, rc); mjw.get_rgb(rc, 0, out)
control_step(); wp.synchronize()
with wp.ScopedCapture() as cap: control_step()
g = cap.graph; wp.capture_launch(g); wp.synchronize()
reps = 30; t = time.time()
for _ in range(reps): wp.capture_launch(g)
wp.synchronize(); dt = (time.time() - t) / reps
print(f"{N} envs | {decim} physics steps + {res}x{res} RGB per control step: {dt*1000:.1f} ms -> {N/dt:,.0f} control steps/s (with images), {N*decim/dt:,.0f} physics steps/s", flush=True)
