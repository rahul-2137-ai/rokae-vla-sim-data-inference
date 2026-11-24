"""Render pass: replays the qpos logged by episode.py and writes the camera videos.
  MUJOCO_GL=egl python render.py <scene.xml> <episode_dir> [--look N]
Reads <episode_dir>/meta.json (the episode spec) and data.npz. Writes {head,left_wrist,right_wrist}.mp4 (fisheye + camera
effects), *_clean.mp4 (fisheye only), optional external.mp4 / grid.mp4.
--look N (N >= 1) re-samples only the visual side (scene colours, light level, camera mount, lens, image effects) with a
new seed and writes into <episode_dir>/look_NN/: several visually different copies of one physics trajectory."""
import sys, os, json, subprocess, time, numpy as np, mujoco, cv2
SCENE, EDIR = sys.argv[1], sys.argv[2]; LOOK = int(sys.argv[sys.argv.index("--look") + 1]) if "--look" in sys.argv else 0
META = json.load(open(os.path.join(EDIR, "meta.json"))); SPEC = META["spec"]; SEED = int(SPEC["seed"]); BAKE = os.path.dirname(os.path.abspath(SCENE)); T0 = time.time()
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import texrand
ODIR = EDIR
if LOOK:
    import collect_sample
    vis = collect_sample.sample_visual(SEED * 1000 + LOOK, json.load(open(os.path.join(H, "dr_config.json"))))
    SPEC = dict(SPEC, **vis); ODIR = os.path.join(EDIR, "look_%02d" % LOOK); os.makedirs(ODIR, exist_ok=True); json.dump(vis, open(os.path.join(ODIR, "look.json"), "w"), indent=1)
OUT = os.path.join(ODIR, "grid.mp4")
CJ = json.load(open(os.path.join(H, "..", "..", "cam.json"))); CJ["fisheye_f_px"] *= float(SPEC.get("camera", {}).get("focal_scale", 1.0))
m = mujoco.MjModel.from_xml_path(SCENE)
texrand.apply(m, BAKE, SPEC.get("appearance"))               # scene colours / light level, before any renderer exists
for li in range(m.nlight): m.light_diffuse[li] *= float(SPEC.get("appearance", {}).get("gain", 1.0))
m.vis.headlight.ambient[:] *= float(SPEC.get("appearance", {}).get("gain", 1.0))
cj = SPEC.get("camera", {}); cid = m.camera("umi_head_cam").id; m.cam_pos[cid] += np.array(cj.get("head_dpos", [0, 0, 0]))
rv = np.radians(np.array(cj.get("head_drot_deg", [0, 0, 0]), float)); ang = np.linalg.norm(rv)
if ang > 1e-9:
    qd = np.zeros(4); mujoco.mju_axisAngle2Quat(qd, rv / ang, ang); qn = np.zeros(4); mujoco.mju_mulQuat(qn, m.cam_quat[cid], qd); m.cam_quat[cid] = qn
for gn_ in ("umi_head_cam_body", "umi_head_cam_boom"):          # the head camera must not see its own housing when its mount is jittered
    try: m.geom_rgba[m.geom(gn_).id][3] = 0.0
    except KeyError: pass
d = mujoco.MjData(m); DATA = np.load(os.path.join(EDIR, "data.npz")); QPOS = DATA["qpos"]; PHASES = DATA["phase"]
PSRC = [int(v) for v in os.environ["RENDER_SRC"].split("x")] if os.environ.get("RENDER_SRC") else SPEC.get("video", {}).get("source", [1280, 720])                       # pinhole render size fed to the fisheye remap
# ---------- recording: the three robot cameras through the fisheye model (clean + with camera effects), optional outside view
from PIL import Image, ImageDraw, ImageFont
VW, VH = SPEC.get("video", {}).get("size", [640, 360]); FPS = 30; TW, TH = 960, 540
SAVE_GRID, SAVE_EXT = bool(SPEC.get("video", {}).get("grid", False)), bool(SPEC.get("video", {}).get("external", False))
rp = mujoco.Renderer(m, PSRC[1], PSRC[0])                                    # pinhole source for the fisheye remap
r = mujoco.Renderer(m, TH, TW) if (SAVE_GRID or SAVE_EXT) else None
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; m.vis.global_.fovy = 60
def _fish_maps(w, h):
    x, y = np.meshgrid((np.arange(w) + 0.5) * (CJ["width"] / w) - CJ["width"] / 2, (np.arange(h) + 0.5) * (CJ["height"] / h) - CJ["height"] / 2)
    rr = np.hypot(x, y); th = rr / CJ["fisheye_f_px"]; sc = np.where(rr > 1e-6, np.tan(np.minimum(th, 1.45)) / np.maximum(rr, 1e-6), 1 / CJ["fisheye_f_px"])
    return ((x * sc / CJ["pin_tan_x"] * 0.5 + 0.5) * PSRC[0] - 0.5).astype(np.float32), ((y * sc / CJ["pin_tan_y"] * 0.5 + 0.5) * PSRC[1] - 0.5).astype(np.float32)
FMX, FMY = _fish_maps(VW, VH)
def fish(cname):
    rp.update_scene(d, camera=cname); return cv2.remap(rp.render(), FMX, FMY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
FX = SPEC.get("effects", {}); _yy, _xx = np.mgrid[0:VH, 0:VW]; _rr = (np.hypot(_xx - VW / 2, _yy - VH / 2) / np.hypot(VW / 2, VH / 2)).astype(np.float32)[..., None]
_sm = (np.clip((np.hypot((_xx - VW * 0.55) / (VW * 0.5), (_yy - VH * 0.55) / (VH * 0.6)) - 0.45) / 0.55, 0, 1).astype(np.float32)[..., None] ** 1.5) * float(FX.get("smudge", 0.0))
_frng = np.random.default_rng(77 + SEED); _k = VW / 1920.0
_LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)                 # sRGB byte -> linear, as a lookup table (np.power per frame is slow)
_GAM = (np.clip(np.arange(4097) / 4096.0, 0, 1) ** (1 / 2.2)).astype(np.float32)   # linear (12 bit) -> display
_NOISE = [_frng.normal(0, 1, (VH, VW, 3)).astype(np.float32) for _ in range(6)]   # noise pool, rolled per frame
_EXP = float(FX.get("exposure", 1.0)) * np.array(FX.get("wb", [1, 1, 1]), np.float32); _VIG = 1 - float(FX.get("vignette", 0.0)) * _rr ** 2.5; _fc = [0]
def effects(img, fidx=None):
    """camera look (RGB uint8 in, same out): exposure / white balance, highlight bloom, lens softness, dirty-lens smudge,
    vignette, sensor noise, JPEG artefacts; strengths come from the episode spec"""
    f = _LIN[img] * _EXP
    if FX.get("bloom", 0) > 0:
        hs = cv2.resize(np.clip(f - 0.62, 0, None) * 5.0, (VW // 8, VH // 8), interpolation=cv2.INTER_AREA)       # glow is low-frequency: do it at 1/8 size
        gl = sum(cv2.GaussianBlur(hs, (0, 0), max(0.5, s_ * _k / 8)) * w_ for s_, w_ in ((12, 0.5), (45, 0.35), (140, 0.3)))
        f = f + float(FX["bloom"]) * cv2.resize(gl, (VW, VH), interpolation=cv2.INTER_LINEAR)
    if FX.get("smudge", 0) > 0:
        fs = cv2.resize(f, (VW // 8, VH // 8), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(0.6 * cv2.GaussianBlur(fs, (0, 0), max(0.5, 22 * _k / 8)) + 0.4 * cv2.GaussianBlur(fs, (0, 0), max(0.5, 120 * _k / 8)), (VW, VH), interpolation=cv2.INTER_LINEAR)
        f = f * (1 - _sm) + (sm + 0.06) * _sm
    if FX.get("blur", 0) > 0: f = cv2.GaussianBlur(f, (0, 0), max(0.3, float(FX["blur"]) * _k))
    f = _GAM[np.clip(f * _VIG * 4096.0, 0, 4096).astype(np.int32)]
    c_ = float(FX.get("contrast", 1.0))
    if c_ != 1.0: f = (f - 0.5) * c_ + 0.5
    if FX.get("noise", 0) > 0:
        if fidx is None: _fc[0] += 1; fidx = _fc[0]
        n_ = _NOISE[fidx % len(_NOISE)]; f = f + np.roll(n_, (fidx * 37) % VH, axis=0) * (float(FX["noise"]) / 255.0)
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if FX.get("jpeg", 0): out = cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(FX["jpeg"])])[1], 1), cv2.COLOR_BGR2RGB)
    return out
CAMS = [("HEAD", "head", "umi_head_cam"), ("LEFT WRIST", "left_wrist", "left_wrist_cam"), ("RIGHT WRIST", "right_wrist", "right_wrist_cam")]
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except Exception: FONT = ImageFont.load_default()
def enc(path, w, h, crf=23):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
FFS = {}
for _, k_, _ in CAMS:
    FFS[k_] = enc(os.path.join(ODIR, k_ + ".mp4"), VW, VH); FFS[k_ + "_clean"] = enc(os.path.join(ODIR, k_ + "_clean.mp4"), VW, VH)
if SAVE_EXT: FFS["external"] = enc(os.path.join(ODIR, "external.mp4"), TW, TH)
ff = enc(OUT, 2 * TW, 2 * TH, 26) if SAVE_GRID else None
frames = 0; PHASE = ["start"]
from concurrent.futures import ThreadPoolExecutor as _TPE
from collections import deque as _dq
_nt = int(os.environ.get("RENDER_FX_THREADS", SPEC.get("video", {}).get("fx_threads", 3))); POOL = _TPE(_nt) if _nt > 0 else None; PEND = {k_: _dq() for _, k_, _ in CAMS}
T_REN = [0.0]
def render_grid():
    _t0 = time.time(); _render_grid(); T_REN[0] += time.time() - _t0
def _render_grid():
    tt = frames / FPS; tiles = []
    if r is not None:
        cam.lookat[:] = (-0.05, -0.10, 0.84); cam.distance = 1.15; cam.elevation = -42; cam.azimuth = -35
        r.update_scene(d, camera=cam); ext = r.render(); tiles.append(("EXTERNAL", ext))
        if SAVE_EXT: FFS["external"].stdin.write(np.ascontiguousarray(ext).tobytes())
    for ci, (label, key, cname) in enumerate(CAMS):
        fr = fish(cname)
        if POOL is None or ff is not None:
            fx = effects(fr, frames * 3 + ci + 1); FFS[key].stdin.write(np.ascontiguousarray(fx).tobytes()); tiles.append((label, fx))
        else:                                                   # camera effects run in worker threads (numpy / OpenCV release the GIL); frames are written in order
            PEND[key].append(POOL.submit(effects, fr, frames * 3 + ci + 1))
            while len(PEND[key]) > 12 or (PEND[key] and PEND[key][0].done()): FFS[key].stdin.write(np.ascontiguousarray(PEND[key].popleft().result()).tobytes())
        FFS[key + "_clean"].stdin.write(np.ascontiguousarray(fr).tobytes())
    if ff is not None:
        grid = Image.new("RGB", (2 * TW, 2 * TH))
        for i, (label, fr) in enumerate(tiles):
            im = Image.fromarray(fr).resize((TW, TH)); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 16 + 13 * len(label), 34], fill=(0, 0, 0)); dr.text((8, 5), label, fill=(255, 210, 120), font=FONT)
            grid.paste(im, ((i % 2) * TW, (i // 2) * TH))
        ImageDraw.Draw(grid).text((2 * TW - 470, 2 * TH - 34), f"ep {SEED:05d}  {PHASE[0][:22]:22s} t={tt:5.1f}s", fill=(255, 255, 255), font=FONT)
        ff.stdin.write(np.asarray(grid).tobytes())

for k in range(len(QPOS)):
    d.qpos[:] = QPOS[k]; mujoco.mj_forward(m, d); PHASE[0] = str(PHASES[k]); frames = k; render_grid()
if ff is not None: ff.stdin.close(); ff.wait()
for k_, q_ in PEND.items():
    while q_: FFS[k_].stdin.write(np.ascontiguousarray(q_.popleft().result()).tobytes())
for p_ in FFS.values(): p_.stdin.close(); p_.wait()
json.dump({"frames": int(len(QPOS)), "video_size": [VW, VH], "render_seconds": round(time.time() - T0, 1), "look": LOOK, "cameras": [k for _, k, _ in CAMS]}, open(os.path.join(ODIR, "render.json"), "w"))
print("RENDERED", ODIR, len(QPOS), "frames in %.0f s" % (time.time() - T0)); os._exit(0)
