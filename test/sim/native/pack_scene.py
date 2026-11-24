"""Make a self-contained copy of an MJCF (all file= assets copied next to it).  python3 pack_scene.py in.xml outdir"""
import re, os, sys, shutil, hashlib
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(os.path.join(out, "assets"), exist_ok=True)
xml = open(src).read(); base = os.path.dirname(src); seen = {}
def rep(mm):
    p = os.path.normpath(os.path.join(base, mm.group(1)))
    if p not in seen:
        name = hashlib.md5(p.encode()).hexdigest()[:8] + "_" + os.path.basename(p); seen[p] = name
        shutil.copy(p, os.path.join(out, "assets", name))
    return f'file="assets/{seen[p]}"'
xml = re.sub(r'file="([^"]+)"', rep, xml)
open(os.path.join(out, os.path.basename(src)), "w").write(xml); print("packed", len(seen), "files")
