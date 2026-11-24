"""Download CC0 assets from Poly Haven into assets/<id>/ (one dir per asset).
python3 scripts/fetch_assets.py
"""
import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
TEXTURES = {  # id: resolution
    "worn_plaster_wall": "2k", "damaged_plaster": "2k", "peeling_painted_wall": "2k",
    "concrete_floor_worn_001": "2k", "wood_table_worn": "2k", "rusty_painted_metal": "1k",
    "painted_plaster_wall": "2k",
}
TEX_MAPS = ["Diffuse", "Rough", "nor_gl", "Displacement"]
MODELS = ["oil_tin", "cleaner_tin_01", "leather_cleaner_can", "multi_cleaner_5_litre", "cardboard_box_01",
          "plastic_broom", "mounted_fluorescent_lights", "power_box_01", "worn_metal_rack", "metal_stool_01",
          "trashbag", "measuring_tape_01", "pliers", "spray_paint_bottles", "plastic_crate_01", "lightbulb_01"]
UA = {"User-Agent": "blender-scene-builder"}


def get(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
        f.write(r.read())
    os.replace(dst + ".part", dst)


def api(aid):
    with urllib.request.urlopen(urllib.request.Request("https://api.polyhaven.com/files/" + aid, headers=UA), timeout=60) as r:
        return json.load(r)


jobs = []
for aid, res in TEXTURES.items():
    d = api(aid)
    for m in TEX_MAPS:
        u = d[m][res]["jpg"]["url"]
        jobs.append((u, os.path.join(ROOT, aid, "%s_%s.jpg" % (aid, m))))
for aid in MODELS:
    g = api(aid)["gltf"]["1k"]["gltf"]
    base = os.path.join(ROOT, aid)
    jobs.append((g["url"], os.path.join(base, os.path.basename(g["url"]))))
    for rel, inc in g["include"].items():
        jobs.append((inc["url"], os.path.join(base, rel)))

with ThreadPoolExecutor(8) as ex:
    for f in [ex.submit(get, u, p) for u, p in jobs]:
        f.result()
print("downloaded", len(jobs), "files")
