"""Sampling of episode specs from dr_config.json (used by collect.py and render.py)."""
import json, numpy as np
TABLE = ((-0.3315, 0.3315), (-0.3105, 0.3105))
DEFAULT_VAR = {"shoes": [{"id": "v0", "left": "umi_sneaker_L", "right": "umi_sneaker_R", "length_m": 0.255, "max_width_m": 0.097}],
             "boxes": [{"id": "v0", "name": "umi_brown_box", "size_m": [0.30, 0.225, 0.105]}]}
def U(rng, r): return float(rng.uniform(r[0], r[1]))
def rect(xy, yaw_deg, L, W):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg)); R = np.array([[c, -s], [s, c]])
    return np.array(xy) + np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]]) @ R.T
def overlap(P, Q):
    for A_, B_ in ((P, Q), (Q, P)):                       # separating axis test for two convex quads
        for i in range(4):
            e = A_[(i + 1) % 4] - A_[i]; n = np.array([-e[1], e[0]]); a, b = A_ @ n, B_ @ n
            if a.max() < b.min() or b.max() < a.min(): return False
    return True
def sample_visual(seed, CFG, rng=None):
    """the purely visual part of a spec: scene colours, light level, camera mount / lens, image effects"""
    rng = rng or np.random.default_rng(1_000_003 + seed)
    ap_ = CFG["appearance"]; tb = ap_["table"]; regions = {}
    if rng.random() < tb["keep_probability"]: regions["table_top"] = {"gain": U(rng, tb["gain"])}
    else:
        pats = list(tb["patterns"]); regions["table_top"] = {"colour": tb["colours"][rng.integers(len(tb["colours"]))], "gain": U(rng, tb["gain"]),
            "pattern": pats[rng.choice(len(pats), p=np.array([tb["patterns"][p] for p in pats]) / sum(tb["patterns"].values()))], "pattern_strength": U(rng, tb["pattern_strength"]), "seed": int(seed)}
    w = ap_["walls"]; regions["walls"] = {"gain": U(rng, w["gain"]), "tint": [U(rng, w["tint"]) for _ in range(3)]}
    if rng.random() < w["recolour_probability"]: regions["walls"]["colour"] = w["colours"][rng.integers(len(w["colours"]))]
    regions["floor"] = {"gain": U(rng, ap_["floor"]["gain"]), "tint": [U(rng, ap_["floor"]["tint"]) for _ in range(3)]}
    fx = CFG["effects"]; ef = {k: U(rng, fx[k]) for k in ("exposure", "bloom", "blur", "vignette", "noise", "contrast")}
    ef["wb"] = [U(rng, fx["wb"]) for _ in range(3)]; ef["jpeg"] = int(rng.integers(fx["jpeg"][0], fx["jpeg"][1] + 1)); ef["smudge"] = U(rng, fx["smudge"]) if rng.random() < fx["smudge_probability"] else 0.0
    cm = CFG["camera"]
    return {"camera": {"head_dpos": [U(rng, cm["head_dpos"]) for _ in range(3)], "head_drot_deg": [U(rng, cm["head_drot_deg"]) for _ in range(3)], "focal_scale": U(rng, cm["focal_scale"])},
            "effects": ef, "appearance": {"gain": U(rng, ap_["gain"]), "tint": [U(rng, ap_["tint"]), 1.0, U(rng, ap_["tint"])], "regions": regions}}
def sample(seed, CFG, VAR=None, strict=True):
    VAR = VAR or DEFAULT_VAR; rng = np.random.default_rng(seed); lay = CFG["layout"]; sv = VAR["shoes"][rng.integers(len(VAR["shoes"]))]; g = lay["min_gap_m"]
    fits = [b for b in VAR["boxes"] if b["size_m"][0] - 0.006 >= sv["length_m"] + 0.030 and b["size_m"][1] - 0.006 >= 2 * sv["max_width_m"] + 0.012]
    bv = (fits or VAR["boxes"])[rng.integers(len(fits or VAR["boxes"]))]
    for _ in range(2000 if strict else 20):
        bxy = [U(rng, lay["box_x"]), U(rng, lay["box_y"])]; byaw = U(rng, lay["box_yaw_deg"]); Rb = rect(bxy, byaw, bv["size_m"][0] + 2 * g, bv["size_m"][1] + 2 * g)
        sh = []
        for _k in range(2): sh.append(([U(rng, lay["shoe_region_x"]), U(rng, lay["shoe_region_y"])], U(rng, lay["shoe_yaw_deg"])))
        Rs = [rect(xy, yw, sv["length_m"] + 2 * g, sv["max_width_m"] + 2 * g) for xy, yw in sh]
        m_ = lay["table_margin_m"]; allp = np.concatenate([rect(bxy, byaw, bv["size_m"][0], bv["size_m"][1])] + [rect(xy, yw, sv["length_m"], sv["max_width_m"]) for xy, yw in sh])
        if allp[:, 0].min() < TABLE[0][0] + m_ or allp[:, 0].max() > TABLE[0][1] - m_ or allp[:, 1].min() < TABLE[1][0] + m_ or allp[:, 1].max() > TABLE[1][1] - m_: continue
        if overlap(Rs[0], Rs[1]) or overlap(Rs[0], Rb) or overlap(Rs[1], Rb): continue
        break
    else:
        if strict: raise RuntimeError("no collision-free layout for seed %d" % seed)
    order = sorted(range(2), key=lambda i: sh[i][0][0])                      # the pair's left shoe starts on the left
    vis = sample_visual(seed, CFG, rng)
    ph, rb, vd, mo, mc = CFG["physics"], CFG["robot"], CFG["video"], CFG["motion"], CFG["mistakes"]
    motion = {"curvature": U(rng, mo["curvature"]), "hand_speed": mo["hand_speed"], "speed_wobble": U(rng, mo["speed_wobble"]), "pause_s": mo["pause_s"],
              "hesitation": {"probability": U(rng, mo["hesitation"]["probability"]), "pause_s": mo["hesitation"]["pause_s"]}}
    mk = {}
    for sd in ("left", "right"):
        e = {}
        if rng.random() < mc["miss_probability"]: e["miss_offset"] = U(rng, mc["miss_offset"]) * (1 if rng.random() < 0.5 else -1)
        if rng.random() < mc["regrasp_probability"]: e["regrasp"] = True
        if rng.random() < mc["misplace_probability"]: e["misplace_scale"] = U(rng, mc["misplace_scale"])
        if e: mk[sd] = e
    return {"seed": int(seed), "shoe_variant": sv["id"], "box_variant": bv["id"], "box": bv["name"], "shoes": {"left": sv["left"], "right": sv["right"]},
            "poses": {bv["name"]: {"xy": bxy, "yaw_deg": byaw}, sv["left"]: {"xy": sh[order[0]][0], "yaw_deg": sh[order[0]][1]}, sv["right"]: {"xy": sh[order[1]][0], "yaw_deg": sh[order[1]][1]}},
            "first": CFG["task"]["first_shoe"][rng.integers(len(CFG["task"]["first_shoe"]))], "slot_order": [int(i) for i in (rng.permutation(4) if CFG["task"]["shuffle_slot_order"] else range(4))],
            "physics": {k: U(rng, ph[k]) for k in ph}, "speed": U(rng, rb["speed"]),
            "robot": {"base_dxy": [U(rng, rb["base_dxy"]), U(rng, rb["base_dxy"])], "approach_jaw": U(rng, rb["approach_jaw"]), "pad_clear": U(rng, rb["pad_clear"])},
            "motion": motion, "mistakes": mk, **vis,
            "video": {"size": vd["size"], "source": vd.get("source", [1280, 720]), "grid": seed % vd["grid_every"] == 0, "external": seed % vd["external_every"] == 0}}

# ---------------------------------------------------------------- reach-aware layouts for the standing robot (v2)
class Reach:
    """reach table lookup (see reachdb.py)"""
    def __init__(self, path):
        z = np.load(path); self.xs, self.ys, self.yaws, self.rolls = z["xs"], z["ys"], z["yaws"], z["rolls"]
        self.ok = {}
        for arm in ("left", "right"):                                      # reachable at both heights: [x, y, yaw, roll] ...
            o = z["ok_" + arm].all(axis=2); r = o.copy()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):              # ... and still reachable 2 cm to every side and 15 degrees either way,
                sh_ = np.roll(o, (dx, dy), axis=(0, 1))                    # so that a layout does not depend on one marginal joint solution
                if dx == 1: sh_[0] = False
                if dx == -1: sh_[-1] = False
                if dy == 1: sh_[:, 0] = False
                if dy == -1: sh_[:, -1] = False
                r &= sh_
            r &= np.roll(o, 1, axis=2) & np.roll(o, -1, axis=2); r[..., np.abs(self.rolls) > np.radians(12.5)] = False; self.ok[arm] = r      # layouts must work with a near-vertical hand; leaned hands are a bonus chosen at run time      # the episode script only rolls the hand up to 12 degrees (true finger shape)
    def rolls_ok(self, arm, p, yaw):
        ix = int(round((p[0] - self.xs[0]) / 0.02)); iy = int(round((p[1] - self.ys[0]) / 0.02))
        if not (0 <= ix < len(self.xs) and 0 <= iy < len(self.ys)): return np.zeros(len(self.rolls), bool)
        return self.ok[arm][ix, iy, int(round((yaw % (2 * np.pi)) / np.radians(15))) % len(self.yaws)]
def _rot(yaw): c, s_ = np.cos(yaw), np.sin(yaw); return np.array([[c, -s_], [s_, c]])
def grasp_points(xy, yaw, L, W):
    """(style, hand point, closing direction angle) for a shoe at xy / yaw (rad): heel pinch and the two side-collar pinches"""
    R = _rot(yaw); xy = np.array(xy); out = [("heel", xy + R @ np.array([-L / 2 + 0.008, 0.0]), yaw)]
    for sg in (1, -1): out.append(("side", xy + R @ np.array([-L / 2 + 0.26 * L, sg * (0.37 * W)]), yaw + np.pi / 2))
    return out
def shoe_options(RT, xy, yaw, L, W, box_xy, box_yaw, bL, bW, slots, styles=("heel", "side")):
    """set of (arm, slot, toe) with which this shoe can be picked and set into the box by one arm"""
    res = set(); bl = _rot(box_yaw) @ np.array([1.0, 0]); bw = np.array([-bl[1], bl[0]]); hl, hw = bL / 2 - 0.0026, bW / 2 - 0.0026
    for ss, ts in slots:
        td = ts * bl; pc = np.array(box_xy) + td * (hl - 0.003 - L / 2) + bw * ss * (hw - W / 2 - 0.004); pyaw = np.arctan2(td[1], td[0])
        for (st, gp, ga), (_, pp, pa) in zip(grasp_points(xy, yaw, L, W), grasp_points(pc, pyaw, L, W)):
            if st not in styles: continue
            for arm in ("left", "right"):
                for flip in (0.0, np.pi):
                    if (RT.rolls_ok(arm, gp, ga + flip) & RT.rolls_ok(arm, pp, pa + flip)).any(): res.add((arm, ss, ts)); break
    return res
def feasible_layout(RT, shoes, box, styles=("heel", "side")):
    """shoes = [(xy, yaw_rad, L, W)] * 2, box = (xy, yaw_rad, L, W). True if the two shoes can go heel-to-toe into the box"""
    O = [shoe_options(RT, *sh, box[0], box[1], box[2], box[3], [(-1, -1), (-1, 1), (1, 1), (1, -1)], styles) for sh in shoes]
    return any((a2, -s1, -t1) in O[1] for (a1, s1, t1) in O[0] for a2 in ("left", "right"))
FLAPINFO = {}                                                # box name -> its flaps (physics_v2 build report)
def load_flaps(scene):
    import json as _j, os as _o
    p_ = _o.path.join(_o.path.dirname(_o.path.abspath(scene)), "build_report.json")
    if not _o.path.exists(p_): return
    for f in _j.load(open(p_)).get("flaps", []): FLAPINFO.setdefault(f["name"].rsplit("_flap", 1)[0], []).append(f)
def sample_flaps(rng, box):
    """per-episode flap angles (0 = straight up, 90 = flat outwards, 180 = down the wall): most folded down, some half open, some
    as modelled. Returns ({joint name: joint angle}, reach beyond the box body on (-x, +x, -y, +y))"""
    q = {}; e = [0.0, 0.0, 0.0, 0.0]
    for f in FLAPINFO.get(box, []):
        ln = f["size_mm"][1] / 1000; amax = 180 - np.degrees(np.arccos(min(1.0, (f["hinge"][2] - 0.006) / ln))) - 1; r = rng.random()
        # the real clips (UMI and teleop) show the carton with its flaps spread open, not folded down: half of the flaps as modelled (with jitter), the rest half open or down
        a = float(np.clip(f["rest_angle_deg"] + rng.uniform(-15, 15), 5, amax)) if r < 0.5 else (rng.uniform(95, 140) if r < 0.8 else rng.uniform(max(amax - 14, 120), amax))
        q[f["name"]] = float(f["sign"] * np.radians(a - f["rest_angle_deg"])); reach = ln * abs(np.sin(np.radians(a))) + 0.008
        i = (1 if f["hinge"][0] > 0 else 0) if abs(f["axis"][1]) > 0.5 else (3 if f["hinge"][1] > 0 else 2); e[i] = max(e[i], reach)
    return q, e
def sample_v2(seed, CFG, VAR=None, RT=None):
    """v2 spec: layout over everything the standing robot reaches (checked with the reach table), any yaw"""
    VAR = VAR or DEFAULT_VAR; rng = np.random.default_rng(seed); lay = CFG["layout_v2"]; g = lay["min_gap_m"]; m_ = lay["table_margin_m"]
    for _try in range(4000):
        if _try % 400 == 0:                                      # keep one shoe / box choice for many layout tries: otherwise boxes that are harder to place (open flaps) almost never get picked
            sv = VAR["shoes"][rng.integers(len(VAR["shoes"]))]
            fits = [b for b in VAR["boxes"] if b["size_m"][0] - 0.006 >= sv["length_m"] + 0.030 and b["size_m"][1] - 0.006 >= 2 * sv["max_width_m"] + 0.012] or VAR["boxes"]
            bv = fits[rng.integers(len(fits))]; L, W = sv["length_m"], sv["max_width_m"]
        def on_table(P): return P[:, 0].min() >= TABLE[0][0] + m_ and P[:, 0].max() <= TABLE[0][1] - m_ and P[:, 1].min() >= TABLE[1][0] + m_ and P[:, 1].max() <= TABLE[1][1] - m_
        bxy = [U(rng, lay["box_x"]), U(rng, lay["box_y"])]; byaw = U(rng, lay["box_yaw_deg"])
        if not on_table(rect(bxy, byaw, bv["size_m"][0], bv["size_m"][1])): continue
        flapq, (fx0, fx1, fy0, fy1) = sample_flaps(rng, bv["name"]); off = _rot(np.radians(byaw)) @ np.array([(fx1 - fx0) / 2, (fy1 - fy0) / 2])      # keep shoes clear of the open flaps too
        placed = [rect([bxy[0] + off[0], bxy[1] + off[1]], byaw, bv["size_m"][0] + fx0 + fx1 + 2 * g, bv["size_m"][1] + fy0 + fy1 + 2 * g)]; sh = []
        for _k in range(2):                                      # objects one after the other, each into the space that is left
            for _t in range(300):
                xy = [U(rng, lay["shoe_x"]), U(rng, lay["shoe_y"])]; yw = U(rng, lay["shoe_yaw_deg"])
                if on_table(rect(xy, yw, L, W)) and not any(overlap(rect(xy, yw, L + 2 * g, W + 2 * g), q_) for q_ in placed): sh.append((xy, yw)); placed.append(rect(xy, yw, L, W)); break
        if len(sh) < 2: continue
        if RT is not None and not feasible_layout(RT, [(xy, np.radians(yw), L, W) for xy, yw in sh], (bxy, np.radians(byaw), bv["size_m"][0], bv["size_m"][1]), tuple(CFG["robot"].get("grasp_styles", ["heel", "side"]))): continue
        break
    else: raise RuntimeError("no feasible layout for seed %d" % seed)
    spec = sample(seed, CFG, {"shoes": [sv], "boxes": [bv]}, strict=False)                    # everything else (physics, looks, motion, mistakes) as in v1
    spec["flaps"] = flapq
    ob = CFG.get("appearance", {}).get("objects")                             # colourways of this episode's shoes and box
    if ob:
        O = {}
        if rng.random() > ob.get("keep_shoe_probability", 0.3):
            lc = ob["shoe_light"][rng.integers(len(ob["shoe_light"]))]; dc = ob["shoe_dark"][rng.integers(len(ob["shoe_dark"]))]; gn = U(rng, ob["gain"])
            hue = float(rng.uniform(0, 360)) if rng.random() < ob.get("hue_probability", 0.7) else 0.0
            for n_ in (sv["left"], sv["right"]): O[n_] = {"light": lc, "dark": dc, "gain": gn, "hue_deg": hue}
        if rng.random() > ob.get("keep_box_probability", 0.3):
            O[bv["name"]] = {"light": ob["box_light"][rng.integers(len(ob["box_light"]))], "tint": [U(rng, ob["box_tint"]), U(rng, ob["box_tint"]), U(rng, ob["box_tint"])], "gain": U(rng, ob["gain"]), "hue_deg": float(rng.uniform(0, 360)) if rng.random() < ob.get("hue_probability", 0.7) else 0.0}
        spec["appearance"]["objects"] = O
    spec.update(shoe_variant=sv["id"], box_variant=bv["id"], box=bv["name"], shoes={"left": sv["left"], "right": sv["right"]}, layout_tries=_try + 1,
                poses={bv["name"]: {"xy": bxy, "yaw_deg": byaw}, sv["left"]: {"xy": sh[0][0], "yaw_deg": sh[0][1]}, sv["right"]: {"xy": sh[1][0], "yaw_deg": sh[1][1]}})
    rb = CFG["robot"]; spec["robot"] = {"approach_jaw": U(rng, rb["approach_jaw"]), "pad_clear": U(rng, rb["pad_clear"]), "grip_extra": U(rng, rb.get("grip_extra", [0.07, 0.11])),
                                        "grasp_styles": rb.get("grasp_styles", ["heel", "side"])}
    mo = CFG["motion"]; spec["motion"].update(approach_spread=U(rng, mo.get("approach_spread", [0.3, 1.2])), pre_grasp_pause_probability=U(rng, mo.get("pre_grasp_pause_probability", [0.0, 0.5])),
                                              retire_probability=U(rng, mo.get("retire_probability", [0.4, 1.0])), wrist_free=U(rng, mo.get("wrist_free", [0.12, 0.12])))
    return spec
