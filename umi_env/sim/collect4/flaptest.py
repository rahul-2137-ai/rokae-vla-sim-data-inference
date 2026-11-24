"""small test with flap boxes only: python flaptest.py <scene> <out> <n> [workers]"""
import sys, os, json, subprocess, collections, re
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import dr_sample
SCENE, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); NW = int(sys.argv[4]) if len(sys.argv) > 4 else 8
CFG = json.load(open(os.path.join(H, "dr_config.json"))); VAR = json.load(open(os.path.join(H, "variants.json"))); _sh = os.environ.get("ONLY_SHOES"); _bx = os.environ.get("ONLY_BOXES", "umi_brown_box,umi_box_v1")      # restrict the variants for a targeted test
VAR = dict(VAR, boxes=[b for b in VAR["boxes"] if _bx == "all" or b["name"] in _bx.split(",")], shoes=[x for x in VAR["shoes"] if not _sh or x["id"] in _sh.split(",")])
if os.environ.get("ONLY_STYLES"): CFG["robot"]["grasp_styles"] = os.environ["ONLY_STYLES"].split(",")
dr_sample.load_flaps(SCENE); RT = dr_sample.Reach(os.path.join(os.path.dirname(os.path.abspath(SCENE)), "reachdb.npz"))
def one(seed):
    try: spec = dr_sample.sample_v2(seed, CFG, VAR, RT)
    except RuntimeError as e: return seed, None, str(e)
    ed = os.path.join(OUT, "ep%05d" % seed); os.makedirs(ed, exist_ok=True); sp = os.path.join(ed, "spec.json"); json.dump(spec, open(sp, "w"))
    subprocess.run([sys.executable, "-u", os.path.join(H, "episode_v2.py"), SCENE, ed, sp], stdout=open(os.path.join(ed, "log.txt"), "w"), stderr=subprocess.STDOUT, timeout=900, env=dict(os.environ, MUJOCO_GL="egl"))
    try: m = json.load(open(os.path.join(ed, "meta.json"))); return seed, m["success"], m["reason"]
    except Exception: return seed, False, "crashed"
with ThreadPoolExecutor(NW) as ex: R = list(ex.map(one, range(N)))
c = collections.Counter("no layout" if ok is None else ("ok" if ok else (r or "")[:40]) for _, ok, r in R); print(dict(c))
why = collections.Counter()
for s_, ok, r in R:
    if ok is False:
        for ln in open(os.path.join(OUT, "ep%05d" % s_, "log.txt")):
            if "no grasp plan" in ln or "no set-down" in ln:
                for k, v in re.findall(r"'([a-zA-Z0-9_ :|]+)': (\d+)", ln): why[k[:46]] += int(v)
                for k, v in re.findall(r"\('([a-z ]+)', (\d+)\)", ln): why["setdown:" + k] += int(v)
print(why.most_common(14))
