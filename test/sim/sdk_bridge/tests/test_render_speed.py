import mujoco
import numpy as np

from sim_bridge import MAX_MESH_VERTICES, SCENE, load_sim


def test_no_visual_mesh_is_big_enough_to_hit_the_slow_driver_path():
    # NVIDIA's OpenGL driver draws a mesh with more than ~1M vertices ~30x slower (vis_props_3 has 1.05M):
    # one such mesh made each 640x480 camera image cost ~30 ms instead of ~3 ms
    m, _ = load_sim()
    used = {m.geom_dataid[g] for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    biggest = max(int(m.mesh_vertnum[i]) for i in used)
    assert biggest <= MAX_MESH_VERTICES < 1_000_000


def _render_head_cam(m, d):
    from mujoco.egl import GLContext
    gl = GLContext(640, 480); gl.make_current()
    ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
    scn = mujoco.MjvScene(m, maxgeom=10000)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; cam.fixedcamid = m.camera("head_cam").id
    mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    rect = mujoco.MjrRect(0, 0, 640, 480); buf = np.empty((480, 640, 3), np.uint8)
    mujoco.mjr_render(rect, scn, ctx); mujoco.mjr_readPixels(buf, None, rect, ctx)
    ctx.free(); gl.free()
    return buf


def test_split_scene_renders_the_same_image_as_the_original():
    m, d = load_sim()
    m0 = mujoco.MjModel.from_xml_path(SCENE); d0 = mujoco.MjData(m0)
    d0.qpos[:] = d.qpos; mujoco.mj_forward(m0, d0)
    split, original = _render_head_cam(m, d).astype(int), _render_head_cam(m0, d0).astype(int)
    assert original.std() > 10                                   # a real image
    assert np.abs(split - original).mean() < 0.5
