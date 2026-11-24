"""Robustness of recorded demonstrations to physics we do not know exactly.
  python robust.py <scene.xml> <dataset_dir> <out_dir> [workers]
Each successful episode is first re-run to record its commands at the control rate, then its commands are replayed
open loop (no feedback at all) under changed physics. Reports how many replays still pack both shoes."""
import sys, os, json, glob, subprocess
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; SCENE, DS, OUT = sys.argv[1:4]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 6
CASES = {"same physics": ({}, None), "time step 1 ms": ({}, "0.001"), "friction x0.7": ({"shoe_friction": 0.7, "pad_friction_scale": 0.7, "table_friction": 0.7}, None),
         "friction x1.3": ({"shoe_friction": 1.3, "pad_friction_scale": 1.3, "table_friction": 1.3}, None), "shoe 30% heavier": ({"shoe_mass_scale": 1.3}, None), "shoe 30% lighter": ({"shoe_mass_scale": 0.7}, None),
         "grip force x0.6": ({"grip_torque_scale": 0.6}, None), "grip force x1.6": ({"grip_torque_scale": 1.6}, None), "arm stiffness x0.6": ({"arm_kp_scale": 0.6}, None),
         "one more step of delay": ({"delay_plus": 1}, None), "box 50% heavier": ({"box_mass_scale": 1.5}, None)}
def run(ed, spec, env):
    lf = os.path.join(ed, "log.txt"); os.makedirs(ed, exist_ok=True)
    subprocess.run([PY, "-u", os.path.join(H, "episode_v2.py"), SCENE, ed, spec], stdout=open(lf, "w"), stderr=subprocess.STDOUT, timeout=900, env=dict(os.environ, MUJOCO_GL="egl", **env))
    try: return json.load(open(os.path.join(ed, "meta.json")))
    except Exception: return {"success": False, "reason": "crashed"}
eps = [os.path.dirname(f) for f in sorted(glob.glob(os.path.join(DS, "ep*/meta.json"))) if json.load(open(f))["success"]]
def one(e):
    name = os.path.basename(e); spec = os.path.join(e, "spec.json"); base = os.path.join(OUT, name, "record"); m0 = run(base, spec, {})
    if not m0["success"]: return name, None
    ph0 = json.load(open(spec)).get("physics", {}); res = {}
    for label, (ph, dt) in CASES.items():
        ov = {}
        for k, v in ph.items():
            if k == "delay_plus": ov["delay_steps"] = round(float(ph0.get("delay_steps", 1))) + v
            else: ov[k] = float(ph0.get(k, 1.0)) * v
        env = {"V2_REPLAY": os.path.join(base, "data.npz"), "V2_PH": json.dumps(ov)}
        if dt: env["V2_DT"] = dt
        mm = run(os.path.join(OUT, name, label.replace(" ", "_").replace("%", "pc")), spec, env); res[label] = (bool(mm["success"]), mm.get("reason"))
    return name, res
with ThreadPoolExecutor(NW) as ex: R = dict(ex.map(one, eps))
ok = {k: v for k, v in R.items() if v is not None}; print("episodes re-recorded successfully: %d of %d" % (len(ok), len(R)))
summ = {c: sum(v[c][0] for v in ok.values()) for c in CASES}
for c in CASES: print("  %-26s %2d / %d still succeed   failures: %s" % (c, summ[c], len(ok), sorted({(v[c][1] or "")[:38] for v in ok.values() if not v[c][0]})))
json.dump({"episodes": R, "summary": summ, "n": len(ok)}, open(os.path.join(OUT, "robust.json"), "w"), indent=1)
