import sys, time, mujoco, numpy as np, warp as wp, mujoco_warp as mjw
path = sys.argv[1]; Ns = [int(x) for x in sys.argv[2].split(",")]
mjm = mujoco.MjModel.from_xml_path(path); mjd = mujoco.MjData(mjm); mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
for _ in range(200): mujoco.mj_step(mjm, mjd)
ncon_cpu = mjd.ncon; print(f"{path}: nv={mjm.nv} ngeom={mjm.ngeom} cpu ncon={ncon_cpu}", flush=True)
m = mjw.put_model(mjm)
for N in Ns:
    d = mjw.put_data(mjm, mjd, nworld=N, nconmax=max(256, ncon_cpu * 3), njmax=max(1024, ncon_cpu * 12))
    mjw.step(m, d)   # compile kernels
    with wp.ScopedCapture() as cap:
        for _ in range(10): mjw.step(m, d)
    g = cap.graph; wp.capture_launch(g); wp.synchronize()
    reps = 20; t = time.time()
    for _ in range(reps): wp.capture_launch(g)
    wp.synchronize(); dt = time.time() - t
    sps = N * 10 * reps / dt
    print(f"  nworld={N:6d}: {sps:12.0f} env-steps/s = {sps*mjm.opt.timestep:9.0f}x realtime total  ({dt/reps/10*1000:.2f} ms per batched step)", flush=True)
