import sys, time, mujoco, numpy as np, warp as wp, mujoco_warp as mjw
from PIL import Image
path, N, res = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
mjm = mujoco.MjModel.from_xml_path(path); mjd = mujoco.MjData(mjm); mujoco.mj_resetDataKeyframe(mjm, mjd, 0); mujoco.mj_forward(mjm, mjd)
cam = mjm.camera("table_overview").id
active = [i == cam for i in range(mjm.ncam)]
m = mjw.put_model(mjm); d = mjw.put_data(mjm, mjd, nworld=N, nconmax=256, njmax=1024)
mjw.forward(m, d)
rc = mjw.create_render_context(mjm, nworld=N, cam_res=(res, res), render_rgb=True, render_depth=False, cam_active=active, use_shadows=False)
out = wp.zeros((N, res, res), dtype=wp.vec3f)
mjw.render(m, d, rc); wp.synchronize()
t = time.time(); reps = 10
for _ in range(reps): mjw.render(m, d, rc)
wp.synchronize(); dt = (time.time() - t) / reps
mjw.get_rgb(rc, cam, out); img = out.numpy()[0]
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"render_{res}.png")
print(f"{path}: {N} envs x {res}x{res} RGB: {dt*1000:.1f} ms per batch = {N/dt:,.0f} images/s", flush=True)
