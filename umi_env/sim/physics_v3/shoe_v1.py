"""Shoe v1 (T025 release, card params/cards/shoe_ID59_v1.json, version shoe_ID59_v1). Built from experiments/T024-shoe-v1-pilot/shoe_v1.py
(= physics_v3/shoe_tierT.py + T021 squeezable mid-shoe upper + T024 lace-area tops, deeper toe box, forefoot twist, bend range, optional collar fold),
plus (T025): the per-axis scale to the card's measured size (scale_shoe), every part mass spread over the shoe's own weighed mass (model.mass_L_kg /
mass_R_kg), the card's sole / upper friction, and sample_card(card, seed) for domain randomisation over the card's ranges.
build_v3.py --shoe v1 calls scale_shoe() then tierT_block(). Collider names: c*, u*, w*, heel* kept; new pieces u<k>p/n/t, heel*t (A5, off by default).
T021 part (from experiments/T021-shoe-squeeze-upper/shoe_tierT2.py), a VARIANT of physics_v3/shoe_tierT.py (copied 2026-12-04; changes marked "T021"). Tier T2 = Tier T + a squeezable mid-shoe upper:
each fixed upper slice u<k> that is not in the toe box is replaced by two side walls u<k>p / u<k>n (convex pieces clipped from the slice's hull,
WALL_T thick along the side's horizontal normal, each on its own body u<k>p_b / u<k>n_b with a slide joint along the inward normal: stiffness
card literature.upper_squeeze_stiffness, damping card joints.collar.damping, range / armature / solreflimit / solimplimit copied from the collar
wall joints) and one top piece u<k>t (the rest of the hull), fixed to the slice's body. Masses: the three pieces share the slice's mass by
volume, then the card's upper + laces mass is spread as before. All bodies of one shoe are excluded from colliding with each other.
Original docstring:
Tier T jointed per-part shoe for physics_v3 (T007). Rewrites the physics_v2 shoe body from a shoe card (params/cards/shoe_*.json):
- rear sole (the shoe body) and forefoot sole as two bodies on a hinge at the ball-of-foot line, spring and damping from the card
- toe box: the upper pieces in front of toe_box_from, on a vertical spring slide carried by the forefoot
- heel counter, collar walls and tongue: today's spring-mounted pieces, stiffness and damping from the card
- every part's mass from the card, spread over that part's collider pieces in proportion to their present mass (= volume)
- visual: the repaired mesh split at the ball line (physics_v3/shoes/dyn_<shoe>_v3_rear.obj on the rear body, _fore.obj on the forefoot),
  because one rigid mesh cannot follow the bending sole
Collider piece names (c*, u*, w*, heel*) and the one-level body layout are kept, because collect4/episode_v2.py and test_phys.py rely on them."""
import json, os, re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull      # T021

HERE = os.path.dirname(os.path.abspath(__file__))


def val(d): return d["value"]


def mesh_points(scene_xml, names):
    out = {}
    for n in names:
        m = re.search(rf'<mesh name="{re.escape(n)}"[^>]*vertex="([^"]*)"', scene_xml)
        if m: out[n] = np.array(m.group(1).split(), float).reshape(-1, 3)
    return out


def geom_points(g, meshes):
    """collider points of a geom in the shoe frame (all shoe sub-bodies sit at the shoe origin)"""
    if g.get("type") == "mesh": P = meshes[g.get("mesh")]
    else:
        s = np.array(g.get("size").split(), float); P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        if g.get("quat"):
            w, x, y, z = map(float, g.get("quat").split()); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); P = P @ R.T
    if g.get("pos") and g.get("type") != "mesh" or g.get("pos"): P = P + np.array(g.get("pos").split(), float)
    return P


WALL_T = 0.008                                                       # T021: wall thickness (m), "about 8 mm like the collar walls" (brief)


def clip(P, n, c):
    """T021: convex hull of P intersected with the halfspace p.n <= c; returns the clipped vertex set (None if empty)"""
    h = ConvexHull(P); V = h.points[h.vertices]; s = P @ n - c; inside = P[s <= 1e-12]; cut = []
    for tri in h.simplices:
        for a_, b_ in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            if (s[a_] < 0) != (s[b_] < 0) and abs(s[a_] - s[b_]) > 1e-15:
                t = s[a_] / (s[a_] - s[b_]); cut.append(P[a_] + t * (P[b_] - P[a_]))
    Q = np.concatenate([inside] + ([np.array(cut)] if cut else [])) if len(inside) or cut else None
    if Q is None or len(Q) < 4: return None
    return np.unique(np.round(Q, 7), axis=0)


def side_normal(P, sign):
    """T021: area-weighted outward normal of the hull faces on one side (sign +1: +y side), projected to the horizontal plane"""
    h = ConvexHull(P); N = h.equations[:, :3]; A = np.array([0.5 * np.linalg.norm(np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])) for t in h.simplices])
    sel = (N[:, 1] * sign) > 0.7; n = (N[sel] * A[sel, None]).sum(0); n[2] = 0.0; return n / np.linalg.norm(n)


def chamfer(P, leg):
    """T026 B2: cut the two upper side edges of a lace-area piece (shoe frame: y = width, z = height) with 45 deg planes, `leg` m along each axis,
    so a push across the piece's height slide (from the side or from above when the shoe lies on its side) has a part along that slide"""
    for sg in (1.0, -1.0):
        n = np.array([0.0, sg, 1.0]) / np.sqrt(2.0); P = clip(P, n, float((P @ n).max()) - leg / np.sqrt(2.0))
    return P


def split_slice(P):
    """T021: hull points of one slice -> dict(p=(points, outward normal), n=(...), t=points); walls = the slab within WALL_T of each side's outermost point"""
    out = {}; T = P
    for tag, sg in (("p", 1), ("n", -1)):
        nrm = side_normal(P, sg); top = float((P @ nrm).max()); out[tag] = (clip(P, -nrm, -(top - WALL_T)), nrm)       # p.nrm >= top - WALL_T
        T = clip(T, nrm, top - WALL_T)
    out["t"] = T; return out


def tierT_block(block, scene_xml, card, shoe, mesh_dir_rel, visual="v4", vis_scale=None):      # T021: vis_scale "sx sy sz" for the visual mesh; T025: default from the card
    """block: XML of <body name=shoe>...</body>. Returns (new block, extra <mesh> asset XML, extra <contact> XML, info)."""
    if vis_scale is None and "sim_mesh_size_m" in card.get("model", {}): vis_scale = "%.5f %.5f %.5f" % tuple(card_scale(card))
    b = ET.fromstring(block); J = card["joints"]; FR = card["frame"]; info = {}
    col = [g for g in b.iter("geom") if g.get("name")]; meshes = mesh_points(scene_xml, [g.get("mesh") for g in col if g.get("type") == "mesh"])
    P = {g.get("name"): geom_points(g, meshes) for g in col}; allp = np.concatenate(list(P.values())); x0, x1 = allp[:, 0].min(), allp[:, 0].max(); L = x1 - x0
    xb = x0 + val(FR["ball_line_fraction"]) * L; xt = x0 + val(FR["toe_box_from_fraction"]) * L; short = lambda g: g.get("name")[len(shoe) + 1:]
    cx = {n: float((p[:, 0].min() + p[:, 0].max()) / 2) for n, p in P.items()}
    # --- forefoot body + toe box body
    sb = J["sole_bend"]; fore = ET.Element("body", name=f"{shoe}_fore_b", pos="0 0 0")
    ET.SubElement(fore, "joint", name=f"{shoe}_fore_j", type="hinge", pos=f"{xb:.5f} 0 {val(sb['hinge_height']):.5f}", axis="0 -1 0", range="%g %g" % tuple(val(sb["range"])),
                  stiffness="%g" % val(sb["stiffness"]), damping="%g" % val(sb["damping"]), armature="0.0001", solreflimit="0.004 1", solimplimit="0.95 0.99 0.001")
    tb = J["toe_box"]; toe = ET.Element("body", name=f"{shoe}_toe_b", pos="0 0 0")
    ET.SubElement(toe, "joint", name=f"{shoe}_toe_j", type="slide", axis="0 0 1", range="%g 0.0005" % -val(tb["travel"]), stiffness="%g" % val(tb["stiffness"]), damping="%g" % val(tb["damping"]), armature="0.02",
                  solreflimit="0.004 1", solimplimit="0.95 0.99 0.001")
    part_of = {}; moved = {"fore": [], "toe": []}; new_mesh_t026 = []
    for g in list(b.findall("geom")):                                # direct geoms of the shoe body: visual, sole slices c*, fixed upper slices u*
        n = g.get("name")
        if not n: continue
        s = short(g)
        if s.startswith("c"):
            part_of[n] = "sole"
            if cx[n] > xb: b.remove(g); fore.append(g); moved["fore"].append(s)
        elif s.startswith("u"):
            if cx[n] > xt: part_of[n] = "toe_box"; b.remove(g); toe.append(g); moved["toe"].append(s)
            else:
                part_of[n] = "upper"
                if cx[n] > xb: b.remove(g); fore.append(g); moved["fore"].append(s)
    for child in b.findall("body"):                                  # spring-mounted pieces of today's shoe
        cn = child.get("name")[len(shoe) + 1:]; kind = "heel_counter" if cn.startswith("heel") else ("collar" if cn.startswith("w") else "tongue"); j = child.find("joint")
        j.set("stiffness", "%g" % val(J[kind]["stiffness"])); j.set("damping", "%g" % val(J[kind]["damping"]))
        T6 = card.get("t026", {})                                    # T026 B2: the tongue gets the same sideways slide and sloped edges as the lace-area tops
        if kind == "tongue" and "lace_side_stiffness" in T6:
            j2 = ET.Element("joint", name=j.get("name")[:-2] + "_side_j", type="slide", axis="0 1 0", range="%g %g" % (-val(T6["lace_side_travel"]), val(T6["lace_side_travel"])),
                                               stiffness="%g" % val(T6["lace_side_stiffness"]), damping="%g" % val(J["tongue"]["damping"]))
            for a_ in ("armature", "solreflimit", "solimplimit"):
                if j.get(a_) is not None: j2.set(a_, j.get(a_))
            child.insert(list(child).index(j) + 1, j2)
        if kind == "tongue" and "lace_chamfer_leg" in T6:
                for g in child.findall("geom"):
                    if g.get("type") != "mesh" or g.get("mesh") not in meshes: continue
                    off = np.array(g.get("pos", "0 0 0").split(), float); Pc = chamfer(meshes[g.get("mesh")] + off, val(T6["lace_chamfer_leg"])) - off; mn = g.get("mesh") + "_c"
                    new_mesh_t026.append(f'\n    <mesh name="{mn}" vertex="{" ".join("%.6f" % v for v in Pc.ravel())}" />'); g.set("mesh", mn)
        for g in child.findall("geom"): part_of[g.get("name")] = kind
    # --- T021: squeezable mid-shoe upper. Every fixed upper slice that is not toe box -> walls u<k>p / u<k>n on slides + fixed top u<k>t
    LIT = card["literature"]; k_up = val(LIT["upper_squeeze_stiffness"]); c_up = val(J["collar"]["damping"])
    wj = next(c.find("joint") for c in b.findall("body") if c.get("name")[len(shoe) + 1:].startswith("w"))     # collar wall joint: range etc. copied
    new_mesh = "".join(new_mesh_t026); replaced = []
    for host in (b, fore):
        for g in list(host.findall("geom")):
            n = g.get("name")
            if not n or part_of.get(n) != "upper" or not short(g).startswith("u"): continue
            Pm = meshes[g.get("mesh")]; parts = split_slice(Pm); vol0 = ConvexHull(Pm).volume; m0 = float(g.get("mass", "0")); idx = list(host).index(g); host.remove(g); vols = {}
            for tag in ("p", "n", "t"):
                Q = parts[tag][0] if tag != "t" else parts["t"]
                if tag == "t" and "lace_chamfer_leg" in card.get("t026", {}): Q = chamfer(Q, val(card["t026"]["lace_chamfer_leg"]))       # T026 B2
                vols[tag] = ConvexHull(Q).volume; mn = f"colh_{shoe}_{short(g)}{tag}"
                new_mesh += f'\n    <mesh name="{mn}" vertex="{" ".join("%.6f" % v for v in Q.ravel())}" />'
                a = dict(g.attrib); a["name"] = f"{n}{tag}"; a["mesh"] = mn; a["mass"] = "%.6f" % (m0 * vols[tag] / vol0); ng = ET.Element("geom", a); part_of[a["name"]] = "upper"
                if tag == "t":                                                     # T024 A1: the top rides its own vertical slide (down toward the sole)
                    T4 = card.get("t024")
                    if T4 is None: host.insert(idx, ng)
                    else:
                        tb_ = ET.Element("body", name=f"{n}t_b", pos="0 0 0")
                        ET.SubElement(tb_, "joint", name=f"{n}t_j", type="slide", axis="0 0 1", range="%g 0.0005" % -val(T4["upper_top_travel"]), solreflimit=wj.get("solreflimit"),
                                      solimplimit=wj.get("solimplimit"), stiffness="%g" % val(T4["upper_top_stiffness"]), damping="%g" % val(T4["upper_top_damping"]), armature=wj.get("armature"))
                        T6 = card.get("t026", {})                                  # T026 B2: a second slide along the shoe's width axis (sideways), so the lace area gives when pushed across its height slide
                        if "lace_side_stiffness" in T6: ET.SubElement(tb_, "joint", name=f"{n}t_side_j", type="slide", axis="0 1 0", range="%g %g" % (-val(T6["lace_side_travel"]), val(T6["lace_side_travel"])), solreflimit=wj.get("solreflimit"),
                                                         solimplimit=wj.get("solimplimit"), stiffness="%g" % val(T6["lace_side_stiffness"]), damping="%g" % val(T4["upper_top_damping"]), armature=wj.get("armature"))
                        tb_.append(ng); host.append(tb_)
                else:
                    nrm = parts[tag][1]; wb = ET.Element("body", name=f"{n}{tag}_b", pos="0 0 0")
                    ET.SubElement(wb, "joint", name=f"{n}{tag}_j", type="slide", axis="%.4f %.4f %.4f" % tuple(-nrm), range=wj.get("range"), solreflimit=wj.get("solreflimit"),
                                  solimplimit=wj.get("solimplimit"), stiffness="%g" % k_up, damping="%g" % c_up, armature=wj.get("armature"))
                    wb.append(ng); host.append(wb)
            del part_of[n]; replaced.append(dict(slice=short(g), body="forefoot" if host is fore else "shoe", volume_cm3=vol0 * 1e6, pieces_cm3={t_: v * 1e6 for t_, v in vols.items()},
                                                 inward_axis_p=(-parts["p"][1]).round(4).tolist(), inward_axis_n=(-parts["n"][1]).round(4).tolist()))
    info["t021"] = dict(replaced=replaced, wall_thickness_m=WALL_T, stiffness_N_per_m=k_up, damping=c_up, copied_from=wj.get("name"), range=wj.get("range"), armature=wj.get("armature"),
                        solreflimit=wj.get("solreflimit"), solimplimit=wj.get("solimplimit"), top_piece="fixed to the slice's body (shoe or forefoot): the tongue u4/u5 ends at x = 0, in front of it there is no tongue to ride")
    # hinge line = rear edge of the forefoot sole pieces: no forefoot point lies behind it, so nothing dips into the table when the toe lifts
    xh = min(float(P[g.get("name")][:, 0].min()) for g in fore.findall("geom") if g.get("name") and short(g).startswith("c")); fore.find("joint").set("pos", f"{xh:.5f} 0 {val(sb['hinge_height']):.5f}")
    T4 = card.get("t024")                                               # T024 A3: forefoot twist, a hinge about the shoe's long axis at the forefoot joint
    if T4 is not None:
        jf = fore.find("joint"); tw = ET.Element("joint", name=f"{shoe}_fore_twist_j", type="hinge", pos=jf.get("pos"), axis="1 0 0", range="%g %g" % tuple(val(T4["forefoot_torsion_range"])),
                                                 stiffness="%g" % val(T4["forefoot_torsion_stiffness"]), damping="%g" % val(T4["forefoot_torsion_damping"]), armature=jf.get("armature"),
                                                 solreflimit=jf.get("solreflimit"), solimplimit=jf.get("solimplimit"))
        fore.insert(list(fore).index(jf) + 1, tw)
    if T4 is not None and T4.get("collar_fold_enabled", {}).get("value"):     # T024 A5: heel collar fold: each heel-counter piece split at a fold line, the top part on a hinge
        cx0 = allp[:, 0].min() + 0.15 * L; folded = []
        for hb in [c_ for c_ in b.findall("body") if "_heel" in c_.get("name")]:
            hg = next(g for g in hb.findall("geom") if g.get("type") == "mesh"); Pm = meshes[hg.get("mesh")]; zl, zh = Pm[:, 2].min(), Pm[:, 2].max(); zf = zl + val(T4["collar_fold_height_fraction"]) * (zh - zl)
            lo_, up_ = clip(Pm, np.array([0, 0, 1.0]), zf), clip(Pm, np.array([0, 0, -1.0]), -zf); v0 = ConvexHull(Pm).volume; m0 = float(hg.get("mass", "0"))
            c_ = Pm.mean(0); n_in = np.array([cx0 - c_[0], -c_[1], 0.0]); n_in /= np.linalg.norm(n_in); ax_ = np.cross([0, 0, 1.0], n_in)            # +angle: the top moves inward (and down)
            inner = Pm[np.argmax(Pm @ n_in)]; pivot = np.array([c_[0], c_[1], zf]) + n_in * float((inner - c_) @ n_in)
            mn_lo, mn_up = hg.get("mesh") + "_lo", hg.get("mesh") + "t"
            new_mesh += f'\n    <mesh name="{mn_lo}" vertex="{" ".join("%.6f" % v for v in lo_.ravel())}" />' + f'\n    <mesh name="{mn_up}" vertex="{" ".join("%.6f" % v for v in up_.ravel())}" />'
            hg.set("mesh", mn_lo); hg.set("mass", "%.6f" % (m0 * ConvexHull(lo_).volume / v0))
            a = dict(hg.attrib); a["name"] = hg.get("name") + "t"; a["mesh"] = mn_up; a["mass"] = "%.6f" % (m0 * ConvexHull(up_).volume / v0); part_of[a["name"]] = part_of.get(hg.get("name"), "heel_counter")
            fb_ = ET.SubElement(hb, "body", name=hg.get("name") + "t_b", pos="0 0 0")
            ET.SubElement(fb_, "joint", name=hg.get("name") + "t_j", type="hinge", pos="%.5f %.5f %.5f" % tuple(pivot), axis="%.4f %.4f %.4f" % tuple(ax_), range="%g %g" % tuple(val(T4["collar_fold_range"])),
                          stiffness="%g" % val(T4["collar_fold_stiffness"]), damping="%g" % val(T4["collar_fold_damping"]), armature="0.0001", solreflimit="0.004 1", solimplimit="0.95 0.99 0.001")
            fb_.append(ET.Element("geom", a)); folded.append(dict(piece=hg.get("name")[len(shoe) + 1:], fold_z_m=float(zf), axis=ax_.round(4).tolist()))
        info["t024_collar_fold"] = folded
    fore.append(toe); b.append(fore)
    # --- masses from the card
    pm = {k: val(v["mass"]) for k, v in card["parts"].items() if isinstance(v, dict) and "mass" in v}
    mk = "mass_L_kg" if shoe.endswith("_L") else "mass_R_kg"                       # T025: the parts are spread over this shoe's weighed mass
    if "model" in card and mk in card["model"]: tot = sum(pm.values()); pm = {k: v * val(card["model"][mk]) / tot for k, v in pm.items()}
    fr = card.get("friction", {})                                                   # T025: the card's friction on the colliders (first coefficient only)
    for g in b.iter("geom"):
        n_ = g.get("name") or ""; f_ = g.get("friction")
        if not n_ or not f_: continue
        key = "sole_table" if short(g).startswith("c") else "upper_pad" if short(g).startswith(("u", "w", "heel")) else None
        if key and fr.get(key, {}).get("value") is not None and g.get("type") == "mesh": g.set("friction", "%g %s" % (val(fr[key]), " ".join(f_.split()[1:])))
    target = {"sole": pm["outsole"] + pm["midsole"] + pm["insole"], "toe_box": pm["toe_box"], "heel_counter": pm["heel_counter"], "collar": pm["collar"], "tongue": pm["tongue"], "upper": pm["upper"] + pm["laces"]}
    byname = {g.get("name"): g for g in b.iter("geom") if g.get("name")}; got = {}
    for kind, mt in target.items():
        gs = [byname[n] for n, k in part_of.items() if k == kind]; w = np.array([float(g.get("mass", "0")) for g in gs])
        if w.sum() <= 0: w = np.ones(len(gs))
        for g, wi in zip(gs, w): g.set("mass", "%.6f" % (mt * wi / w.sum()))
        got[kind] = {"mass_kg": mt, "pieces": len(gs)}
    # --- visual: repaired mesh, split at the ball line
    vis = next(g for g in b.findall("geom") if not g.get("name")); b.remove(vis); at = dict(vis.attrib); extra = ""
    for tag, body in (("rear", b), ("fore", fore)):
        a = dict(at); a["mesh"] = f"dyn_{shoe}_{visual}_{tag}"; body.insert(1 if body is b else 1, ET.Element("geom", a))
        extra += f'\n    <mesh name="dyn_{shoe}_{visual}_{tag}" file="{mesh_dir_rel}/dyn_{shoe}_{visual}_{tag}.obj"' + (f' scale="{vis_scale}"' if vis_scale else "") + ' />'
    # the forefoot and toe box overlap their neighbours by design (the slices abut): no contacts inside one shoe across the new joints.
    # Parent-child pairs are skipped by MuJoCo anyway, but not grandchildren, siblings, or children of a body that is held fixed.
    sibs = [c.get("name") for c in b.findall("body") if c.get("name") != f"{shoe}_fore_b"]
    excl = [(shoe, f"{shoe}_fore_b"), (shoe, f"{shoe}_toe_b")] + [(f"{shoe}_fore_b", n) for n in sibs] + [(f"{shoe}_toe_b", n) for n in sibs]
    # T021: the new walls overlap the top piece, the sole and their neighbours by design -> every pair of bodies of this shoe is excluded
    # (the AR5 scene excludes all sibling pairs of today's shoe in its contact block; parent-child pairs are skipped by MuJoCo anyway)
    allb = [x.get("name") for x in b.iter("body")]; excl = list(dict.fromkeys(excl + [(allb[i], allb[j]) for i in range(len(allb)) for j in range(i + 1, len(allb))]))
    extra_contact = "".join(f'\n    <exclude body1="{a_}" body2="{b_}" />' for a_, b_ in excl); extra += new_mesh
    ET.indent(b, space="  ", level=2)
    info = {"ball_line_x_m": xb, "hinge_x_m": xh, "hinge_from_heel_fraction": (xh - x0) / L, "toe_box_from_x_m": xt, "length_m": L, "forefoot_pieces": moved["fore"], "toe_box_pieces": moved["toe"], "parts": got, "total_mass_kg": float(sum(v["mass_kg"] for v in got.values())),
            "visual": "repaired mesh split at the ball line into a rear and a fore piece, each rigid on its body", "t021": info["t021"], "t024_collar_fold": info.get("t024_collar_fold")}
    return ET.tostring(b, encoding="unicode"), extra, extra_contact, info


# ---------------------------------------------------------------- T025: scale, sampler ----------------------------------------------------------------
def card_scale(card):
    """per-axis scale (x length, y width, z height) from the card's measured size over the sim mesh size"""
    M = card["model"]; sim = M["sim_mesh_size_m"]["value"]; return np.array([val(M["length_m"]) / sim[0], val(M["width_m"]) / sim[1], val(M["height_m"]) / sim[2]])


def _scale_nums(txt, s):
    v = np.array(txt.split(), float).reshape(-1, 3) * s; return " ".join("%.6f" % x for x in v.ravel())


def scale_shoe(scene, block, name, card):
    """(T024 scene2.scale_shoe) scale one shoe per axis in its own frame: every collider mesh vertex colh_<name>_*, every geom pos, box half sizes,
    slide axes as normals (divided by the scale, renormalised). Body positions (where the shoe stands) are not changed. Returns (scene, block)."""
    import re
    s = card_scale(card)
    scene = re.sub(rf'(<mesh name="colh_{re.escape(name)}_[^"]*"[^>]*vertex=")([^"]*)(")', lambda q: q.group(1) + _scale_nums(q.group(2), s) + q.group(3), scene)
    def geom(q):
        g = q.group(0); g = re.sub(r' pos="([^"]*)"', lambda p: ' pos="%s"' % _scale_nums(p.group(1), s), g)
        if 'type="box"' in g: g = re.sub(r' size="([^"]*)"', lambda p: ' size="%s"' % _scale_nums(p.group(1), s), g)
        return g
    def joint(q):
        j = q.group(0); m_ = re.search(r' axis="([^"]*)"', j)
        if m_ and 'type="slide"' in j:
            a = np.array(m_.group(1).split(), float) / s; a /= np.linalg.norm(a); j = j.replace(m_.group(0), ' axis="%.4f %.4f %.4f"' % tuple(a))
        return j
    head = block[:block.index(">") + 1]; rest = block[len(head):]                  # the shoe body's own pos stays (where the shoe stands)
    rest = re.sub(r"<geom [^>]*/>", geom, rest); rest = re.sub(r"<joint [^>]*/>", joint, rest)
    return scene, head + rest


def _leaves(n, p=""):
    if isinstance(n, dict):
        if "range" in n and "value" in n: yield p, n
        for k, x in n.items():
            if isinstance(x, dict): yield from _leaves(x, p + "." + k if p else k)


LOG_UNITS = ("N/m", "N.m/rad", "N/mm", "Pa", "N.s/m", "N.m.s/rad")


def sample_card(card, seed, corner=None):
    """one draw over the card's ranges (training's domain randomisation): log-uniform for stiffness and damping, uniform for the rest; the part
    masses are drawn +-30 % and renormalised to the drawn shoe mass by the builder. L and R share every draw except their own masses (each drawn in its
    own +-2 %). corner = "low" / "high": every ranged value at its low / high end. Returns a new card the builder accepts (values only change)."""
    import copy
    c = copy.deepcopy(card); rng = np.random.default_rng(seed)
    for p, n in _leaves(c):
        r = n.get("range")
        if not r or not isinstance(n.get("value"), (int, float)) or isinstance(n.get("value"), bool): continue
        lo, hi = float(r[0]), float(r[1])
        if corner == "low": v = lo
        elif corner == "high": v = hi
        elif str(n.get("units") or "").startswith(LOG_UNITS) or "damping" in p or "stiffness" in p: v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else: v = float(rng.uniform(lo, hi))
        n["value"] = v
    # values the card ties together (T024): the Tier T hinge spring is the literature bending stiffness; t024.toe_box_travel mirrors joints.toe_box.travel
    if "literature" in c and "forefoot_bending_stiffness" in c["literature"]: c["joints"]["sole_bend"]["stiffness"]["value"] = c["literature"]["forefoot_bending_stiffness"]["value"]
    c["_sample"] = dict(seed=seed, corner=corner); return c
