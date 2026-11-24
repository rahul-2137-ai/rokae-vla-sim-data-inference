"""RL training variant of scene.xml: same robot + packing-table items, but only task-relevant colliders,
larger timestep and lighter solver.  python3 build_train_scene.py [--no-visual]  ->  train_scene.xml
--no-visual drops the baked factory meshes too (state-based RL; fastest load, no camera images)."""
import re, sys, os, mujoco, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); xml = open(os.path.join(H, "scene.xml")).read()
novis = "--no-visual" in sys.argv
KEEP = ("col_packing_table", "col_floor")                      # static colliders the task needs
def keep_geom(tag):
    n = re.search(r'name="([^"]+)"', tag)
    if not n or not n.group(1).startswith("col_"): return True     # not a factory collider
    return n.group(1).startswith(KEEP)
xml = re.sub(r'<geom [^>]*name="col_[^"]*"[^>]*/>', lambda mm: mm.group(0) if keep_geom(mm.group(0)) else "", xml)
if novis:
    xml = re.sub(r'<geom name="vis_[^"]*"[^>]*/>', "", xml)
    xml = re.sub(r'<mesh name="v_(exterior|shell|props)_[^"]*"[^>]*/>', "", xml)
xml = xml.replace('<option timestep="0.002" integrator="implicitfast"/>',
                  '<option timestep="0.004" integrator="implicitfast" iterations="20" ls_iterations="8" cone="pyramidal" impratio="1"><flag eulerdamp="disable"/></option>')
# cap convex hulls used for collision (robot STL hulls were ~12.7k verts, objects ~1k)
xml = re.sub(r'<mesh name="((?:nero_|dyn_)[^"]*)" file="([^"]*)"( inertia="shell")? ?/>', lambda mm: f'<mesh name="{mm.group(1)}" file="{mm.group(2)}"{mm.group(3) or ""} maxhullvert="32"/>', xml)
# flat (folded) shoe boxes are thin slabs: collide as boxes instead of meshes
def flat_box(mm):
    body = mm.group(0)
    if "shoebox_flat" not in body: return body
    import numpy as _np
    nm = re.search(r'mesh="(dyn_[^"]+)"', body).group(1)
    f = re.search(rf'<mesh name="{nm}" file="([^"]+)"', xml).group(1)
    V = _np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(H, f)) if l.startswith("v ")])
    lo, hi = V.min(0), V.max(0); c, h = (lo + hi) / 2, (hi - lo) / 2
    g = re.search(r'<geom type="mesh" mesh="dyn_[^"]+"[^>]*/>', body).group(0)
    vis = g.replace('mass=', 'contype="0" conaffinity="0" mass="0" _m=').replace('group="1"', 'group="1"')
    vis = re.sub(r'_m="[^"]*"', '', vis)
    mass = re.search(r'mass="([^"]+)"', g).group(1)
    col = f'<geom type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{h[0]:.4f} {h[1]:.4f} {max(h[2],0.002):.4f}" mass="{mass}" group="3" friction="0.8 0.01 0.001"/>'
    return body.replace(g, vis + col)
xml = re.sub(r'<body name="shoebox_flat[^"]*".*?</body>', flat_box, xml, flags=re.S)
# sneakers: compound of 5 boxes following the real width profile (a single convex hull fills the waist)
def sneaker_compound(mm):
    body = mm.group(0)
    if "sneaker" not in mm.group(1): return body
    import numpy as _np
    g = re.search(r'<geom type="mesh" mesh="(dyn_[^"]+)"[^>]*/>', body)
    f = re.search(rf'<mesh name="{g.group(1)}" file="([^"]+)"', xml).group(1)
    V = _np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(H, f)) if l.startswith("v ")])
    c = V.mean(0); xy = V[:, :2] - c[:2]; w, E = _np.linalg.eigh(xy.T @ xy); L = _np.array([*E[:, 1], 0]); A = _np.array([-L[1], L[0], 0])
    s_ = (V - c) @ L; a_ = (V - c) @ A; edges = _np.linspace(s_.min(), s_.max(), 6); yaw = _np.arctan2(L[1], L[0])
    mass = float(re.search(r'mass="([^"]+)"', g.group(0)).group(1)); boxes = []
    for i in range(5):
        sel = (s_ >= edges[i]) & (s_ <= edges[i + 1])
        if sel.sum() < 4: continue
        a0, a1 = a_[sel].min(), a_[sel].max(); z0, z1 = V[sel, 2].min(), V[sel, 2].max()
        z1 = min(z1, V[:, 2].min() + 0.055)                     # soft collar/stuffing above 5.5 cm is not a rigid collider
        ctr = c + L * (edges[i] + edges[i + 1]) / 2 + A * (a0 + a1) / 2; ctr[2] = (z0 + z1) / 2
        hs = [(edges[i + 1] - edges[i]) / 2, (a1 - a0) / 2, (z1 - z0) / 2]
        boxes.append(f'<geom type="box" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}" size="{hs[0]:.4f} {hs[1]:.4f} {hs[2]:.4f}" euler="0 0 {yaw:.4f}" mass="{mass/5:.4f}" group="3" friction="1.0 0.01 0.001"/>')
    vis = re.sub(r'mass="[^"]*"', 'mass="0" contype="0" conaffinity="0"', g.group(0))
    return body.replace(g.group(0), vis + "".join(boxes))
xml = re.sub(r'<body name="([^"]+)" pos="[^"]+" quat="[^"]+">\s*<freejoint/>.*?</body>', sneaker_compound, xml, flags=re.S)
# simpler robot collision: arms only collide with the world/objects, not with each other (big contact saving)
xml = xml.replace("<contact>", '<contact>\n    <exclude body1="left_link7" body2="right_link7"/>', 1)
out = os.path.join(H, "train_scene_novis.xml" if novis else "train_scene.xml")
open(out, "w").write(xml)
m = mujoco.MjModel.from_xml_path(out)
print("wrote", os.path.basename(out), "| ngeom", m.ngeom, "| static colliders", int(((m.geom_contype > 0) & (m.geom_bodyid == 0)).sum()))
