"""Tier T jointed per-part shoe for physics_v3 (T007). Rewrites the physics_v2 shoe body from a shoe card (params/cards/shoe_*.json):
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


def tierT_block(block, scene_xml, card, shoe, mesh_dir_rel, visual="v3"):
    """block: XML of <body name=shoe>...</body>. Returns (new block, extra <mesh> asset XML, extra <contact> XML, info)."""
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
    part_of = {}; moved = {"fore": [], "toe": []}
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
        for g in child.findall("geom"): part_of[g.get("name")] = kind
    # hinge line = rear edge of the forefoot sole pieces: no forefoot point lies behind it, so nothing dips into the table when the toe lifts
    xh = min(float(P[g.get("name")][:, 0].min()) for g in fore.findall("geom") if g.get("name") and short(g).startswith("c")); fore.find("joint").set("pos", f"{xh:.5f} 0 {val(sb['hinge_height']):.5f}")
    fore.append(toe); b.append(fore)
    # --- masses from the card
    pm = {k: val(v["mass"]) for k, v in card["parts"].items()}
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
        extra += f'\n    <mesh name="dyn_{shoe}_{visual}_{tag}" file="{mesh_dir_rel}/dyn_{shoe}_{visual}_{tag}.obj" />'
    # the forefoot and toe box overlap their neighbours by design (the slices abut): no contacts inside one shoe across the new joints.
    # Parent-child pairs are skipped by MuJoCo anyway, but not grandchildren, siblings, or children of a body that is held fixed.
    sibs = [c.get("name") for c in b.findall("body") if c.get("name") != f"{shoe}_fore_b"]
    excl = [(shoe, f"{shoe}_fore_b"), (shoe, f"{shoe}_toe_b")] + [(f"{shoe}_fore_b", n) for n in sibs] + [(f"{shoe}_toe_b", n) for n in sibs]
    extra_contact = "".join(f'\n    <exclude body1="{a_}" body2="{b_}" />' for a_, b_ in excl)
    ET.indent(b, space="  ", level=2)
    info = {"ball_line_x_m": xb, "hinge_x_m": xh, "hinge_from_heel_fraction": (xh - x0) / L, "toe_box_from_x_m": xt, "length_m": L, "forefoot_pieces": moved["fore"], "toe_box_pieces": moved["toe"], "parts": got, "total_mass_kg": float(sum(v["mass_kg"] for v in got.values())),
            "visual": "repaired mesh split at the ball line into a rear and a fore piece, each rigid on its body"}
    return ET.tostring(b, encoding="unicode"), extra, extra_contact, info
