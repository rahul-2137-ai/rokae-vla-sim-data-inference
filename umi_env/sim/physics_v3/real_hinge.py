"""The user's real brown box as Tier T: rigid panels on hinge joints (T013 Part C). Fast version of real_box.py (Tier F) for training.

Construction:
- Same geometry as real_box.geometry() with hinge creases (lid fold one board thickness above the back rim, dust-flap corner reliefs,
  trapezoid dust and tuck flaps). Each panel is ONE rigid body; its collider is the convex hull of the panel's mid-surface
  vertices offset by +-t/2 (a thin plate of the real outline).
- Tree: bottom (3 slides + ball joint = free, but not a MuJoCo free joint: collect4/episode_v2.py parks free-jointed bodies that are not the box or a shoe) -> front, back, side_px, side_mx walls (hinge on the bottom edge) ; back -> lid (hinge on the lid fold) ->
  tuck (hinge on the lid's free edge) ; side_px / side_mx -> dust flap (hinge on the side rim).
- Crease joints: stiffness, springyield (ideal plastic) and damping per metre of crease from the Tier T card (fitted to Tier F).
  Wall joints: a stiff spring standing in for the glued box body (Tier T card; not fitted, see the card).
- Every body has its own joint, so MuJoCo's parent filter only removes crease neighbours: the lid lands on the front and side walls and
  on the dust flaps, the tuck flap meets the front wall. Wall-wall pairs (they meet at the corners) are excluded; instead the four top corners are tied by connect constraints (glued box body).
- Look: the same two skins per panel as Tier F (photo outside, kraft inside), each bound to its panel body.
- Measuring points: 3 x 3 massless marker bodies per panel named <prefix>_v<k>, with info["panels"] grids and info["vertex_bodies"] in the
  same layout as real_box.build(), so the bench tests (experiments/T013-box) measure Tier T and Tier F the same way.
build(...) returns XML pieces (asset, worldbody, deformable (skins only), equality (empty), contact) and an info dict."""
import json, os
import numpy as np, mujoco
import real_box
from real_box import val

TREE = {"front": "bottom", "back": "bottom", "side_px": "bottom", "side_mx": "bottom", "lid": "back", "tuck": "lid", "dust_px": "side_px", "dust_mx": "side_mx"}
CARD_T = os.path.join(real_box.PARAMS, "cards", "cardboard_tierT_real_brown_box.json")
# Rigid-panel contact = the robot scene's default geom contact. The flex settings (solref 0.003 1, solimp 0.9999 0.9999 0.001, solmix 1000)
# made the solver stop after 0-1 iterations on the light rigid lid: pusher force jumped 0.4 -> 16 N between steps and the lid test jammed at
# 116 deg; with these settings the lid closes to -0.1 deg (T013 log 2026-11-30, numerical choice).
CONTACT = 'condim="3" solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2"'


def build(box_json=real_box.BOX_JSON, card_json=CARD_T, mass="faces", pos=None, yaw_deg=None, angles=None, prefix="rbox", textures=True, tex_rel=None, open_preset=None, holder_kg=0.0, **_):
    box = json.load(open(box_json)); card = json.load(open(card_json)); t = val(box["board_thickness"]); limits = open_preset not in (None, "photo")
    if limits: angles = dict(real_box.preset_angles(box, open_preset), **(angles or {})); angles, _ = real_box.fit_lid_above_table(box, angles, t)
    M, D = real_box.geometry(box, angles, lid_raise=t); P = np.array(M.P); a, b, z0, zr = D["a"], D["b"], D["z0"], D["zr"]
    pl = box["placement"]; xy = pos if pos is not None else pl["xy"]; zt = 0.0 if len(xy) < 3 else xy[2]; yaw = np.radians(pl["yaw_deg"] if yaw_deg is None else yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); org = np.array([xy[0], xy[1], zt]); W = P @ Rz.T + org
    fr = val(card["friction"]["board_table"]); faces = box["mass"]["faces"]; area = {n: 0.0 for n in M.panels}
    for n, p in M.panels.items():
        T_ = p["tris"]; area[n] = float((np.linalg.norm(np.cross(P[T_[:, 1]] - P[T_[:, 0]], P[T_[:, 2]] - P[T_[:, 0]]), axis=1) / 2).sum())
    faces = dict(faces); faces["bottom"] -= holder_kg                   # T017: the robot scene's name holder rides on the bottom
    pmass = {n: (faces[n] if mass == "faces" else (val(box["mass"]["total"]) - holder_kg) * area[n] / sum(area.values())) for n in M.panels}
    # hinge lines (box frame): (point, axis)
    lid, tuck = M.panels["lid"]["ids"], M.panels["tuck"]["ids"]
    hinge = {"front": ((0, -b, z0), (1, 0, 0)), "back": ((0, b, z0), (1, 0, 0)), "side_px": ((a, 0, z0), (0, 1, 0)), "side_mx": ((-a, 0, z0), (0, 1, 0)),
             "lid": (P[lid[0]].mean(0), (1, 0, 0)), "tuck": (P[tuck[0]].mean(0), (1, 0, 0)), "dust_px": ((a, 0, zr), (0, 1, 0)), "dust_mx": ((-a, 0, zr), (0, 1, 0))}
    origin = {"bottom": np.array([0.0, 0.0, z0])}; origin.update({n: np.asarray(h[0], float) for n, h in hinge.items()})
    cz, wz = card["crease"], card["wall_joint"]; kpm, thy, dpm = val(cz["stiffness_per_m"]), val(cz["yield_angle"]), val(cz["damping_per_m"])
    length = {"lid": float(np.linalg.norm(P[lid[0][-1]] - P[lid[0][0]])), "tuck": float(np.linalg.norm(P[tuck[0][-1]] - P[tuck[0][0]])),
              "dust_px": float(np.ptp(P[M.panels["dust_px"]["ids"][0]][:, 1])), "dust_mx": float(np.ptp(P[M.panels["dust_mx"]["ids"][0]][:, 1]))}
    asset = ""; markers = []; mk_panels = {}; vb = []
    def body(n, depth):
        o = origin[n]; par = origin[TREE[n]] if n in TREE else None; rel = (o if par is None else Rz.T @ (Rz @ o - Rz @ par)) if par is not None else None
        ids = sorted({int(i) for i in M.panels[n]["ids"].ravel()}); nrm = np.cross(*(P[ids[1:3]] - P[ids[0]])) if False else None
        # collider: convex hull of the panel outline offset by +-t/2 along the panel normal
        g = M.panels[n]["ids"]; c00, c01, c10 = P[g[0, 0]], P[g[0, -1]], P[g[-1, 0]]; nv_ = np.cross(c01 - c00, c10 - c00); nv_ /= np.linalg.norm(nv_)
        outline = np.concatenate([P[g[0]], P[g[-1]], P[g[:, 0]], P[g[:, -1]]]) - o; V = np.concatenate([outline + nv_ * t / 2, outline - nv_ * t / 2])
        nonlocal asset; asset += f'<mesh name="{prefix}_m_{n}" vertex="{" ".join("%.6f" % x for x in V.ravel())}"/>\n'
        rows = [0, g.shape[0] // 2, g.shape[0] - 1]; cols = [0, g.shape[1] // 2, g.shape[1] - 1]; grid = []
        mk = ""
        for j in rows:
            row = []
            for i in cols:
                k = len(markers); markers.append(int(g[j, i])); row.append(k); q = P[g[j, i]] - o; vb.append(f"{prefix}_v{k}")
                mk += f'<body name="{prefix}_v{k}" pos="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"/>'
            grid.append(row)
        mk_panels[n] = grid
        if n == "bottom":
            w = Rz @ o + org; head = f'<body name="{prefix}_bottom" pos="{w[0]:.6f} {w[1]:.6f} {w[2]:.6f}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"><joint name="{prefix}_free_x" type="slide" axis="1 0 0"/><joint name="{prefix}_free_y" type="slide" axis="0 1 0"/><joint name="{prefix}_free_z" type="slide" axis="0 0 1"/><joint name="{prefix}_free_rot" type="ball"/>'
        else:
            ax = hinge[n][1]
            rng = ""
            if limits and n in ("lid", "dust_px", "dust_mx"): g_ = M.panels[n]["ids"]; rng = " " + real_box.crease_range(box, n, ax, P[g_[1]].mean(0) - P[g_[0]].mean(0), D["angles"]["lid" if n == "lid" else "dust_flaps"])
            if n in length: L = length[n]; jnt = f'<joint name="{prefix}_crease_{n}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{kpm * L:.6g}" springyield="{thy:g}" damping="{dpm * L:.6g}" armature="1e-6"{rng}/>'
            else: jnt = f'<joint name="{prefix}_wall_{n}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{val(wz["stiffness"]):g}" damping="{val(wz["damping"]):g}" armature="1e-5"/>'
            head = f'<body name="{prefix}_{n}" pos="{rel[0]:.6f} {rel[1]:.6f} {rel[2]:.6f}">{jnt}'
        geom = f'<geom name="{prefix}_g_{n}" type="mesh" mesh="{prefix}_m_{n}" mass="{pmass[n]:.6g}" friction="{fr:g} 0.005 0.0001" {CONTACT} group="3" rgba="{real_box.KRAFT}"/>'
        kids = "".join(body(c, depth + 1) for c in TREE if TREE[c] == n)
        return head + geom + mk + "\n" + kids + "</body>\n"
    wb = body("bottom", 0)
    # glued box body: each top corner ties its two walls (connect), so walls cannot splay apart (bottom edges are on the wall hinges)
    eq = ""
    for wy, sy_ in (("front", -1), ("back", 1)):
        for wx, sx_ in (("side_px", 1), ("side_mx", -1)):
            p_ = np.array([sx_ * a, sy_ * b, zr]); an = p_ - origin[wy]; eq += f'<connect name="{prefix}_corner_{wy}_{wx}" body1="{prefix}_{wy}" body2="{prefix}_{wx}" anchor="{an[0]:.6f} {an[1]:.6f} {an[2]:.6f}" solref="0.004 1"/>\n'
    walls = ("front", "back", "side_px", "side_mx"); contact = "".join(f'<exclude body1="{prefix}_{p}" body2="{prefix}_{q}"/>\n' for i, p in enumerate(walls) for q in walls[i + 1:])
    # skins: same as Tier F, every vertex bound to its panel body (bind pose = build pose)
    asset += f'<material name="{prefix}_kraft" rgba="{real_box.KRAFT}" specular="0.05" shininess="0.05"/>\n'; skins = ""
    tex = box["textures"]["faces"] if textures else {}; rel = tex_rel if tex_rel is not None else real_box.TEXDIR
    for f_ in sorted(set(tex.values())):
        tn = os.path.splitext(f_)[0]; asset += f'<texture name="{prefix}_t_{tn}" type="2d" file="{rel}/{tn}.png"/><material name="{prefix}_m_{tn}" texture="{prefix}_t_{tn}" specular="0.05" shininess="0.05"/>\n'
    bq = f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"
    for name, p in M.panels.items():
        ids = [int(i) for i in p["ids"].ravel()]; loc = {g_: k for k, g_ in enumerate(ids)}; T_ = p["tris"]; bp = Rz @ origin[name] + org
        verts = " ".join("%.6f %.6f %.6f" % tuple(W[i]) for i in ids); bone = f'<bone body="{prefix}_{name}" bindpos="{bp[0]:.6f} {bp[1]:.6f} {bp[2]:.6f}" bindquat="{bq}" vertid="{" ".join(map(str, range(len(ids))))}" vertweight="{" ".join(["1"] * len(ids))}"/>'
        uv = " ".join("%.5f %.5f" % real_box.uvmap(name, *p["uv"][i]) for i in ids)
        out = " ".join(f"{loc[int(x)]} {loc[int(y)]} {loc[int(z)]}" for x, y, z in T_); inn = " ".join(f"{loc[int(x)]} {loc[int(z)]} {loc[int(y)]}" for x, y, z in T_)
        mat = f'{prefix}_m_{os.path.splitext(tex[name])[0]}' if name in tex else f"{prefix}_kraft"
        skins += f'<skin name="{prefix}_out_{name}" material="{mat}" inflate="{t/2:g}" vertex="{verts}" texcoord="{uv}" face="{out}">{bone}</skin>\n'
        skins += f'<skin name="{prefix}_in_{name}" material="{prefix}_kraft" inflate="{t/2:g}" vertex="{verts}" face="{inn}">{bone}</skin>\n'
    creases = {c: {"joint": f"{prefix}_crease_{c}", "length_m": length[c], "stiffness": kpm * length[c], "yield_angle": thy, "holding_moment_Nm": kpm * length[c] * thy} for c in length}
    info = dict(prefix=prefix, crease="rigid", mass_mode=mass, open_preset=open_preset or "photo", built_angles_deg={k: float(v) for k, v in D["angles"].items()}, nvert=len(markers), vertex_bodies=vb, total_mass_kg=float(sum(pmass.values())), face_mass_kg=pmass, face_area_m2=area, creases=creases,
                panels=mk_panels, dims={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items()}, pose=dict(xy=[float(xy[0]), float(xy[1])], z=float(zt), yaw_deg=float(np.degrees(yaw))),
                card=os.path.abspath(card_json), box_json=os.path.abspath(box_json), rest_xyz=W[markers].tolist(), panel_bodies={n: f"{prefix}_{n}" for n in M.panels})
    return dict(asset=asset, worldbody=wb, deformable=skins, equality=eq, contact=contact, info=info)
