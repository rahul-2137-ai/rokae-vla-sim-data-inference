"""Collection manager: samples one episode spec per seed from dr_config.json (+ variants.json), runs episode.py in
parallel workers, keeps a manifest, can be stopped and resumed.
  python collect.py --scene <bake>/scene.xml --out <dataset_dir> --n 2000 [--workers 8] [--seed0 0] [--config dr_config.json]
Stops when --n successful episodes exist (or after --max-attempts seeds). Failed attempts keep only meta.json + log."""
import argparse, json, os, sys, subprocess, time, shutil, numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
H = os.path.dirname(os.path.abspath(__file__))
# memory on the shared PC: a physics worker (stripped model) holds about 0.5 GB, a render worker about 2.5 GB
ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--config", default=os.path.join(H, "dr_config.json"))
ap.add_argument("--variants", default=os.path.join(H, "variants.json")); ap.add_argument("--max-attempts", type=int, default=0); ap.add_argument("--keep-failed", action="store_true")
ap.add_argument("--version", type=int, default=2, help="2 = standing robot, both arms (episode_v2.py); 1 = driving base, one arm (episode.py)")
ap.add_argument("--dry", type=int, default=0, help="only print this many sampled specs")
ap.add_argument("--robust", action="store_true", help="keep an episode only if replaying its commands with no feedback still succeeds under 30 percent lower friction and under 40 percent weaker grip")
ap.add_argument("--render-workers", type=int, default=0, help="0 = 5 render workers (about 2.5 GB each); -1 = physics only"); ap.add_argument("--looks", type=int, default=0, help="extra visual variants rendered per episode")
A = ap.parse_args(); CFG = json.load(open(A.config)); os.makedirs(A.out, exist_ok=True)
sys.path.insert(0, H); import dr_sample
VAR = json.load(open(A.variants)) if os.path.exists(A.variants) else None
dr_sample.load_flaps(A.scene)
_rp = os.path.join(os.path.dirname(os.path.abspath(A.scene)), "reachdb.npz"); RT = dr_sample.Reach(_rp) if (A.version == 2 and os.path.exists(_rp)) else None
def sample(seed): return dr_sample.sample_v2(seed, CFG, VAR, RT) if A.version == 2 else dr_sample.sample(seed, CFG, VAR)
EP = "episode_v2.py" if A.version == 2 else "episode.py"
if A.dry:
    for s_ in range(A.seed0, A.seed0 + A.dry): print(json.dumps(sample(s_)))
    sys.exit(0)
PY = sys.executable; MAN = os.path.join(A.out, "manifest.jsonl"); json.dump(CFG, open(os.path.join(A.out, "dr_config.json"), "w"), indent=1)
def run(seed):
    ed = os.path.join(A.out, "ep%05d" % seed); mp = os.path.join(ed, "meta.json")
    if os.path.exists(mp): return json.load(open(mp)), True
    os.makedirs(ed, exist_ok=True); sp = os.path.join(ed, "spec.json"); json.dump(sample(seed), open(sp, "w"), indent=1); t0 = time.time()
    try:
        with open(os.path.join(ed, "log.txt"), "w") as lf:
            subprocess.run([PY, "-u", os.path.join(H, EP), A.scene, ed, sp], stdout=lf, stderr=subprocess.STDOUT, timeout=900, env=dict(os.environ, MUJOCO_GL="egl"))
    except subprocess.TimeoutExpired: pass
    if os.path.exists(mp): meta = json.load(open(mp))
    else:
        meta = {"seed": seed, "success": False, "reason": "crash or timeout", "wall_seconds": round(time.time() - t0, 1)}; json.dump(meta, open(mp, "w"), indent=1)
    if meta.get("success") and A.robust:                             # robustness filter: open-loop replays under changed physics (see robust.py)
        ph0 = json.load(open(sp)).get("physics", {}); bad = None
        for label, ov in (("friction x0.7", {k: float(ph0.get(k, 1.0)) * 0.7 for k in ("shoe_friction", "pad_friction_scale", "table_friction")}), ("grip force x0.6", {"grip_torque_scale": float(ph0.get("grip_torque_scale", 1.0)) * 0.6})):
            rd = os.path.join(ed, "_replay"); os.makedirs(rd, exist_ok=True)
            try:
                with open(os.path.join(rd, "log.txt"), "w") as lf:
                    subprocess.run([PY, "-u", os.path.join(H, EP), A.scene, rd, sp], stdout=lf, stderr=subprocess.STDOUT, timeout=900, env=dict(os.environ, MUJOCO_GL="egl", V2_REPLAY=os.path.join(ed, "data.npz"), V2_PH=json.dumps(ov)))
                rm = json.load(open(os.path.join(rd, "meta.json")))
            except Exception: rm = {"success": False, "reason": "replay crashed"}
            if not rm.get("success"): bad = "%s: %s" % (label, (rm.get("reason") or "")[:60]); break
        shutil.rmtree(os.path.join(ed, "_replay"), ignore_errors=True)
        meta["robust_check"] = "passed" if bad is None else bad
        if bad is not None: meta["success"] = False; meta["reason"] = "not robust (%s)" % bad
        json.dump(meta, open(mp, "w"), indent=1)
    if not meta.get("success") and not A.keep_failed:
        for f in os.listdir(ed):
            if f.endswith((".mp4", ".npz")): os.remove(os.path.join(ed, f))
    return meta, False
def render(seed, look=0):
    ed = os.path.join(A.out, "ep%05d" % seed); od = os.path.join(ed, "look_%02d" % look) if look else ed
    if os.path.exists(os.path.join(od, "render.json")): return True
    with open(os.path.join(ed, "render_log.txt"), "a") as lf:
        subprocess.run([PY, "-u", os.path.join(H, "render.py"), A.scene, ed] + (["--look", str(look)] if look else []), stdout=lf, stderr=subprocess.STDOUT, timeout=1800, env=dict(os.environ, MUJOCO_GL="egl"))
    return os.path.exists(os.path.join(od, "render.json"))
done = ok = 0; reasons = {}; t0 = time.time(); seed = A.seed0; limit = A.max_attempts or int(A.n * 2 + 20); pending = set()
RW = 5 if A.render_workers == 0 else A.render_workers; rex = ThreadPoolExecutor(max(RW, 1)); rjobs = []
with ThreadPoolExecutor(A.workers) as ex, open(MAN, "a") as man:
    while ok < A.n and (done < limit or pending):
        while len(pending) < A.workers and ok + len(pending) < A.n and done + len(pending) < limit:
            pending.add(ex.submit(run, seed)); seed += 1
        if not pending: break
        f = next(as_completed(pending)); pending.remove(f); meta, cached = f.result(); done += 1; ok += bool(meta.get("success"))
        if meta.get("success") and RW > 0: rjobs += [rex.submit(render, meta["seed"], lk) for lk in range(0, A.looks + 1)]
        if not meta.get("success"): reasons[meta.get("reason") or "check failed"] = reasons.get(meta.get("reason") or "check failed", 0) + 1
        if not cached: man.write(json.dumps({k: meta.get(k) for k in ("seed", "success", "reason", "sim_seconds", "wall_seconds", "frames", "events")} | {"shoe": meta.get("spec", {}).get("shoe_variant"), "box": meta.get("spec", {}).get("box_variant")}) + "\\n"); man.flush()
        if done % 5 == 0 or ok == A.n: print(f"[{time.time() - t0:6.0f}s] attempts {done}  success {ok}/{A.n}  ({100 * ok / max(done, 1):.0f}%)  failures {reasons}", flush=True)
t_phys = time.time() - t0; nr = sum(bool(f.result()) for f in rjobs); rex.shutdown()
print(f"physics pass {t_phys:.0f} s; rendered {nr}/{len(rjobs)} videos sets, total {time.time() - t0:.0f} s", flush=True)
json.dump({"episodes_ok": ok, "attempts": done, "physics_seconds": round(t_phys), "rendered": nr, "success_rate": round(ok / max(done, 1), 3), "failure_reasons": reasons, "wall_seconds": round(time.time() - t0), "scene": os.path.abspath(A.scene)}, open(os.path.join(A.out, "summary.json"), "w"), indent=1)
print("DONE", ok, "successful episodes in", done, "attempts,", round(time.time() - t0), "s ->", A.out)
