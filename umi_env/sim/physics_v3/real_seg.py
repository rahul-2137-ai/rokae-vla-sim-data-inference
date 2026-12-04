"""The user's real brown box as Tier T with SEGMENTED panels (T014 Part C ladder): real_hinge.py, plus
- each long wall (front, back) split into `wall_strips` vertical strips, every strip on its own bottom-edge hinge spring; the end strips are
  glued to the side walls at the top corners (as in real_hinge), so the middle can bulge in or out;
- the lid split into `lid_strips` strips along its depth, joined by hinge springs parallel to the crease, so it can sag; the tuck hangs on the last strip.
Spring values come from the card's "segments" block (fitted to Tier F: front-wall rim deflection under 5 N, lid free-edge deflection under 1 N).
Everything else (geometry, crease law, contact, skins, 3 x 3 measuring markers per panel) is as in real_hinge.py.
build(...) returns XML pieces (asset, worldbody, deformable (skins only), equality, contact) and an info dict, like real_hinge.build().

T017: build() now makes the segmented box FROM THE ONE-SHEET TIER F GEOMETRY (real_sheet.py, T016), so both boxes have the same shape:
- pieces: bottom, `wall_strips` strips per long wall, 2 side walls, `lid_strips` lid strips, tuck, 2 dust flaps; every sheet vertex belongs to one piece
  (a crease band's first line to the parent piece, its second line to the child piece);
- hinges on the middle line of each crease band; colliders are flat plates (+-t/2) of each piece's vertices, extended in their own plane to the
  middle of every band they touch, so neighbouring plates meet at the edges;
- mass and inertia per piece from the sheet's lumped vertex masses (weighed face masses; the robot scene's name holder taken off the bottom);
- look: ONE outside skin over the whole sheet (the sheet's photo atlas, shared vertices, so no seam can open), one inside skin (kraft) and a
  kraft rim on every free edge; each skin vertex follows its piece.
The T014 construction stays available as build_v1()."""
import json, os
import numpy as np
import real_box, real_hinge
from real_box import val

CARD_S = os.path.join(real_box.PARAMS, "cards", "cardboard_tierT_seg_real_brown_box.json")


def build_v1(box_json=real_box.BOX_JSON, card_json=CARD_S, mass="faces", pos=None, yaw_deg=None, angles=None, prefix="rbox", textures=True, tex_rel=None, open_preset=None,
          wall_strips=3, lid_strips=2, k_wall=None, k_lid=None, **_):
    box = json.load(open(box_json)); card = json.load(open(card_json)); t = val(box["board_thickness"]); limits = open_preset not in (None, "photo")
    if limits: angles = dict(real_box.preset_angles(box, open_preset), **(angles or {})); angles, _ = real_box.fit_lid_above_table(box, angles, t)
    M, D = real_box.geometry(box, angles, lid_raise=t); P = np.array(M.P); a, b, z0, zr = D["a"], D["b"], D["z0"], D["zr"]
    pl = box["placement"]; xy = pos if pos is not None else pl["xy"]; zt = 0.0 if len(xy) < 3 else xy[2]; yaw = np.radians(pl["yaw_deg"] if yaw_deg is None else yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); org = np.array([xy[0], xy[1], zt]); W = P @ Rz.T + org
    fr = val(card["friction"]["board_table"]); faces = box["mass"]["faces"]; seg = card["segments"]
    k_wall = val(seg["wall_strip_stiffness"]) if k_wall is None else k_wall; k_lid = val(seg["lid_seam_stiffness"]) if k_lid is None else k_lid; d_seg = val(seg["damping"])
    def tri_area(T_): return np.linalg.norm(np.cross(P[T_[:, 1]] - P[T_[:, 0]], P[T_[:, 2]] - P[T_[:, 0]]), axis=1) / 2
    area = {n: float(tri_area(p["tris"]).sum()) for n, p in M.panels.items()}
    pmass = {n: (faces[n] if mass == "faces" else val(box["mass"]["total"]) * area[n] / sum(area.values())) for n in M.panels}
    # ---- pieces: (name, panel, parent piece, hinge point, axis, joint kind, rows slice, cols slice)
    lid_ids, tuck_ids = M.panels["lid"]["ids"], M.panels["tuck"]["ids"]
    def splits(n, k): e = np.linspace(0, n - 1, k + 1).round().astype(int); return [(int(e[i]), int(e[i + 1])) for i in range(k)]
    pieces = [("bottom", "bottom", None, (0, 0, z0), None, None, None, None)]
    for w, yw in (("front", -b), ("back", b)):
        nc = M.panels[w]["ids"].shape[1]
        for s, (c0, c1) in enumerate(splits(nc, wall_strips)):
            xc = P[M.panels[w]["ids"][0, c0:c1 + 1]][:, 0].mean(); pieces.append((f"{w}_s{s}", w, "bottom", (xc, yw, z0), (1, 0, 0), "wall_seg", None, (c0, c1)))
    for w, xw in (("side_px", a), ("side_mx", -a)): pieces.append((w, w, "bottom", (xw, 0, z0), (0, 1, 0), "wall", None, None))
    nr = lid_ids.shape[0]; lsp = splits(nr, lid_strips); back_mid = f"back_s{wall_strips // 2}"
    for s, (r0, r1) in enumerate(lsp):
        pieces.append((f"lid_s{s}", "lid", back_mid if s == 0 else f"lid_s{s - 1}", P[lid_ids[r0]].mean(0), (1, 0, 0), "crease_lid" if s == 0 else "lid_seam", (r0, r1), None))
    pieces.append(("tuck", "tuck", f"lid_s{lid_strips - 1}", P[tuck_ids[0]].mean(0), (1, 0, 0), "crease_tuck", None, None))
    for w, xw in (("dust_px", a), ("dust_mx", -a)): pieces.append((w, w, w.replace("dust", "side"), (xw, 0, zr), (0, 1, 0), "crease_" + w, None, None))
    byname = {p[0]: p for p in pieces}
    def sub(pc):
        g = M.panels[pc[1]]["ids"]; r = pc[6]; c = pc[7]
        return g[(slice(r[0], r[1] + 1) if r else slice(None)), (slice(c[0], c[1] + 1) if c else slice(None))]
    def owner(panel, j, i):
        """piece owning grid point (j, i) of a panel (seam points go to the lower-numbered piece)"""
        for pc in pieces:
            if pc[1] != panel: continue
            r, c = pc[6], pc[7]
            if (r is None or r[0] <= j <= r[1]) and (c is None or c[0] <= i <= c[1]): return pc[0]
    # mass per piece: the panel's mass split by triangle area
    pm = {}
    for pc in pieces:
        g = M.panels[pc[1]]["ids"]; T_ = M.panels[pc[1]]["tris"]; ids = set(int(x) for x in sub(pc).ravel())
        inside = np.array([all(int(v) in ids for v in tri) for tri in T_]); pm[pc[0]] = pmass[pc[1]] * float(tri_area(T_[inside]).sum()) / area[pc[1]]
    cz = card["crease"]; kpm, thy, dpm = val(cz["stiffness_per_m"]), val(cz["yield_angle"]), val(cz["damping_per_m"]); wz = card["wall_joint"]
    length = {"crease_lid": float(np.linalg.norm(P[lid_ids[0][-1]] - P[lid_ids[0][0]])), "crease_tuck": float(np.linalg.norm(P[tuck_ids[0][-1]] - P[tuck_ids[0][0]])),
              "crease_dust_px": float(np.ptp(P[M.panels["dust_px"]["ids"][0]][:, 1])), "crease_dust_mx": float(np.ptp(P[M.panels["dust_mx"]["ids"][0]][:, 1]))}
    asset = ""; markers = []; mk_panels = {}; vb = []; marker_owner = []
    for n, p in M.panels.items():                                     # 3 x 3 markers per panel, each on the piece that owns it
        g = p["ids"]; rows = [0, g.shape[0] // 2, g.shape[0] - 1]; cols = [0, g.shape[1] // 2, g.shape[1] - 1]; grid = []
        for j in rows:
            row = []
            for i in cols: k = len(markers); markers.append(int(g[j, i])); marker_owner.append(owner(n, j, i)); row.append(k); vb.append(f"{prefix}_v{k}")
            grid.append(row)
        mk_panels[n] = grid
    def body(pc):
        name, panel, parent, hp, ax, kind = pc[:6]; o = np.asarray(hp, float); par = None if parent is None else np.asarray(byname[parent][3], float)
        g = sub(pc); c00, c01, c10 = P[g[0, 0]], P[g[0, -1]], P[g[-1, 0]]; nv_ = np.cross(c01 - c00, c10 - c00); nv_ /= np.linalg.norm(nv_)
        outline = np.concatenate([P[g[0]], P[g[-1]], P[g[:, 0]], P[g[:, -1]]]) - o; V = np.concatenate([outline + nv_ * t / 2, outline - nv_ * t / 2])
        nonlocal asset; asset += f'<mesh name="{prefix}_m_{name}" vertex="{" ".join("%.6f" % x for x in V.ravel())}"/>\n'
        mk = "".join(f'<body name="{prefix}_v{k}" pos="{(P[markers[k]] - o)[0]:.6f} {(P[markers[k]] - o)[1]:.6f} {(P[markers[k]] - o)[2]:.6f}"/>' for k in range(len(markers)) if marker_owner[k] == name)
        if parent is None:
            w = Rz @ o + org; head = (f'<body name="{prefix}_bottom" pos="{w[0]:.6f} {w[1]:.6f} {w[2]:.6f}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}">'
                                      f'<joint name="{prefix}_free_x" type="slide" axis="1 0 0"/><joint name="{prefix}_free_y" type="slide" axis="0 1 0"/><joint name="{prefix}_free_z" type="slide" axis="0 0 1"/><joint name="{prefix}_free_rot" type="ball"/>')
        else:
            rel = o - par; rng = ""
            if limits and kind in ("crease_lid", "crease_dust_px", "crease_dust_mx"):
                cn = kind[7:]; g_ = M.panels[cn]["ids"]; rng = " " + real_box.crease_range(box, cn, ax, P[g_[1]].mean(0) - P[g_[0]].mean(0), D["angles"]["lid" if cn == "lid" else "dust_flaps"])
            if kind.startswith("crease"): L = length[kind]; jnt = f'<joint name="{prefix}_{kind}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{kpm * L:.6g}" springyield="{thy:g}" damping="{dpm * L:.6g}" armature="1e-6"{rng}/>'
            elif kind == "wall": jnt = f'<joint name="{prefix}_wall_{name}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{val(wz["stiffness"]):g}" damping="{val(wz["damping"]):g}" armature="1e-5"/>'
            elif kind == "wall_seg": jnt = f'<joint name="{prefix}_wall_{name}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{k_wall:.6g}" damping="{d_seg:g}" armature="1e-5"/>'
            else: jnt = f'<joint name="{prefix}_seam_{name}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" stiffness="{k_lid:.6g}" damping="{d_seg:g}" armature="1e-6"/>'
            head = f'<body name="{prefix}_{name}" pos="{rel[0]:.6f} {rel[1]:.6f} {rel[2]:.6f}">{jnt}'
        geom = f'<geom name="{prefix}_g_{name}" type="mesh" mesh="{prefix}_m_{name}" mass="{pm[name]:.6g}" friction="{fr:g} 0.005 0.0001" {real_hinge.CONTACT} group="3" rgba="{real_box.KRAFT}"/>'
        return head + geom + mk + "\n" + "".join(body(c) for c in pieces if c[2] == name) + "</body>\n"
    wb = body(pieces[0])
    eq = ""                                                          # glued corners: the end strips of the long walls tied to the side walls
    for w, sy_ in (("front", -1), ("back", 1)):
        for wx, sx_ in (("side_px", 1), ("side_mx", -1)):
            s = wall_strips - 1 if sx_ > 0 else 0; pc = byname[f"{w}_s{s}"]; p_ = np.array([sx_ * a, sy_ * b, zr]); an = p_ - np.asarray(pc[3], float)
            eq += f'<connect name="{prefix}_corner_{w}_{wx}" body1="{prefix}_{w}_s{s}" body2="{prefix}_{wx}" anchor="{an[0]:.6f} {an[1]:.6f} {an[2]:.6f}" solref="0.004 1"/>\n'
    walls = [p[0] for p in pieces if p[5] in ("wall", "wall_seg")]; lids = [p[0] for p in pieces if p[1] == "lid"]
    contact = "".join(f'<exclude body1="{prefix}_{p}" body2="{prefix}_{q}"/>\n' for i, p in enumerate(walls) for q in walls[i + 1:])
    contact += "".join(f'<exclude body1="{prefix}_{p}" body2="{prefix}_{q}"/>\n' for i, p in enumerate(lids) for q in lids[i + 1:])
    for pc in pieces:                                                # a lid strip's collider meets the back strips at the crease line
        if pc[1] == "lid" and pc[0] == "lid_s0": contact += "".join(f'<exclude body1="{prefix}_lid_s0" body2="{prefix}_{w}"/>\n' for w in walls if w.startswith("back") and w != back_mid)
    # skins: each vertex bound to the piece that owns it
    asset += f'<material name="{prefix}_kraft" rgba="{real_box.KRAFT}" specular="0.05" shininess="0.05"/>\n'; skins = ""
    tex = box["textures"]["faces"] if textures else {}; rel = tex_rel if tex_rel is not None else real_box.TEXDIR
    for f_ in sorted(set(tex.values())):
        tn = os.path.splitext(f_)[0]; asset += f'<texture name="{prefix}_t_{tn}" type="2d" file="{rel}/{tn}.png"/><material name="{prefix}_m_{tn}" texture="{prefix}_t_{tn}" specular="0.05" shininess="0.05"/>\n'
    bq = f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"
    for name, p in M.panels.items():
        g = p["ids"]; ids = [int(i) for i in g.ravel()]; loc = {g_: k for k, g_ in enumerate(ids)}; T_ = p["tris"]; own = {}
        for j in range(g.shape[0]):
            for i in range(g.shape[1]): own.setdefault(owner(name, j, i), []).append(loc[int(g[j, i])])
        bones = ""
        for pn, vids in own.items():
            bp = Rz @ np.asarray(byname[pn][3], float) + org
            bones += f'<bone body="{prefix}_{pn}" bindpos="{bp[0]:.6f} {bp[1]:.6f} {bp[2]:.6f}" bindquat="{bq}" vertid="{" ".join(map(str, vids))}" vertweight="{" ".join(["1"] * len(vids))}"/>'
        verts = " ".join("%.6f %.6f %.6f" % tuple(W[i]) for i in ids); uv = " ".join("%.5f %.5f" % real_box.uvmap(name, *p["uv"][i]) for i in ids)
        out = " ".join(f"{loc[int(x)]} {loc[int(y)]} {loc[int(z)]}" for x, y, z in T_); inn = " ".join(f"{loc[int(x)]} {loc[int(z)]} {loc[int(y)]}" for x, y, z in T_)
        mat = f'{prefix}_m_{os.path.splitext(tex[name])[0]}' if name in tex else f"{prefix}_kraft"
        skins += f'<skin name="{prefix}_out_{name}" material="{mat}" inflate="{t/2:g}" vertex="{verts}" texcoord="{uv}" face="{out}">{bones}</skin>\n'
        skins += f'<skin name="{prefix}_in_{name}" material="{prefix}_kraft" inflate="{t/2:g}" vertex="{verts}" face="{inn}">{bones}</skin>\n'
    info = dict(prefix=prefix, crease="seg", mass_mode=mass, open_preset=open_preset or "photo", built_angles_deg={k: float(v) for k, v in D["angles"].items()}, nvert=len(markers), vertex_bodies=vb,
                total_mass_kg=float(sum(pm.values())), face_mass_kg=pmass, piece_mass_kg=pm, k_wall=k_wall, k_lid=k_lid, wall_strips=wall_strips, lid_strips=lid_strips,
                creases={k[7:]: {"joint": f"{prefix}_{k}", "length_m": L, "stiffness": kpm * L, "yield_angle": thy, "holding_moment_Nm": kpm * L * thy} for k, L in length.items()},
                panels=mk_panels, dims={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items()}, pose=dict(xy=[float(xy[0]), float(xy[1])], z=float(zt), yaw_deg=float(np.degrees(yaw))),
                card=os.path.abspath(card_json), box_json=os.path.abspath(box_json), rest_xyz=W[markers].tolist(),
                panel_bodies={n: f"{prefix}_{owner(n, 0, 0)}" for n in M.panels}, lid_first_strip=[f"{prefix}_lid_s0"])
    return dict(asset=asset, worldbody=wb, deformable=skins, equality=eq, contact=contact, info=info)


def _plane(Q):
    c = Q.mean(0); _, _, vt = np.linalg.svd(Q - c); return c, vt[2]


def build(box_json=real_box.BOX_JSON, card_json=CARD_S, mass="faces", pos=None, yaw_deg=None, angles=None, prefix="rbox", textures=True, tex_rel=None, open_preset=None,
          wall_strips=None, lid_strips=None, k_wall=None, k_lid=None, k_couple=None, crease_k=None, crease_yield=None, holder_kg=0.0, mesh_h=None, wall_rows=None, k_row=None, **_):
    import real_sheet
    box = json.load(open(box_json)); card = json.load(open(card_json)); cardF = json.load(open(real_box.CARD)); t = val(box["board_thickness"])
    seg = card["segments"]; wall_strips = int(seg["wall_strips"]) if wall_strips is None else wall_strips; lid_strips = int(seg["lid_strips"]) if lid_strips is None else lid_strips
    k_wall = val(seg["wall_strip_stiffness"]) if k_wall is None else k_wall; k_lid = val(seg["lid_seam_stiffness"]) if k_lid is None else k_lid; d_seg = val(seg["damping"])
    k_couple = (val(seg["strip_coupling_stiffness"]) if "strip_coupling_stiffness" in seg else 0.0) if k_couple is None else k_couple
    wall_rows = int(seg.get("wall_rows", 1)) if wall_rows is None else wall_rows; k_row = (val(seg["wall_row_stiffness"]) if "wall_row_stiffness" in seg else 0.0) if k_row is None else k_row
    pn = lambda w, k, j: f"{w}_s{k}" if wall_rows == 1 else f"{w}_s{k}r{j}"      # long-wall piece: strip k, row j (T017: rows let the wall bend in height)
    wc, _, rows, tr = real_sheet.card_sheet(cardF)
    S, D = real_sheet.sheet_geometry(box, angles, open_preset, wc, rows, mesh_h, tr); P = np.array(S.P); T = np.array(S.tris); nV = len(P)
    mv, _ = real_sheet.lumped_mass(S, box, mass, holder_kg); G = {k: np.array(v) for k, v in real_sheet.panel_grids(S, D).items()}
    pl = box["placement"]; xy = pos if pos is not None else pl["xy"]; zt = 0.0 if len(xy) < 3 else xy[2]; yaw = np.radians(pl["yaw_deg"] if yaw_deg is None else yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); org = np.array([xy[0], xy[1], zt]); W = P @ Rz.T + org
    fr = val(card["friction"]["board_table"]); cz = card["crease"]; kpm = val(cz["stiffness_per_m"]) if crease_k is None else crease_k
    thy = val(cz["yield_angle"]) if crease_yield is None else crease_yield; dpm = val(cz["damping_per_m"]); wz = card["wall_joint"]
    def splits(n, k): e = np.linspace(0, n - 1, k + 1).round().astype(int); return [(int(e[i]), int(e[i + 1])) for i in range(k)]
    # ---- vertex -> piece
    own = {}
    rsp = None
    for w in ("front", "back"):
        sp = splits(G[w].shape[1], wall_strips); rsp = splits(G[w].shape[0], wall_rows)
        for i in range(G[w].shape[1]):
            k = min((n for n, (c0, c1) in enumerate(sp) if c0 <= i <= c1), key=lambda n: abs(n - (wall_strips - 1) / 2))      # seam columns go to the more central strip (symmetric)
            for jz in range(G[w].shape[0]):
                j = min(n for n, (r0, r1) in enumerate(rsp) if r0 <= jz <= r1)                          # seam rows go to the lower row
                own.setdefault(int(G[w][jz, i]), pn(w, k, j))
    lsp = splits(G["lid"].shape[0], lid_strips)
    for j in range(G["lid"].shape[0]):
        k = next(n for n, (r0, r1) in enumerate(lsp) if r0 <= j <= r1)
        for q in G["lid"][j]: own.setdefault(int(q), f"lid_s{k}")
    for n in ("bottom", "side_px", "side_mx", "tuck", "dust_px", "dust_mx"):
        for q in G[n].ravel(): own.setdefault(int(q), n)
    lab = {}
    for tri, l in zip(S.tris, S.lab):
        for q in tri: lab.setdefault(int(q), []).append(l)
    for q in range(nV):                                               # anything not in a measuring grid: nearest owned vertex with the same face label
        if q in own: continue
        cand = [v for v in own if own[v].split("_s")[0] in lab[q] or own[v] in lab[q]] or list(own)
        own[q] = own[min(cand, key=lambda v: np.linalg.norm(P[v] - P[q]))]
    # ---- pieces: name -> (parent, hinge point, axis, kind, band)
    mid = lambda band, cols=None: (P[band[0]] + P[band[1]]) / 2 if cols is None else (P[band[0][cols]] + P[band[1][cols]]) / 2
    def axis_of(band): v = P[band[0][-1]] - P[band[0][0]]; return v / np.linalg.norm(v)
    B = S.bands; pieces = {"bottom": (None, P[G["bottom"].ravel()].mean(0) * [1, 1, 0] + [0, 0, D["z0"]], None, None, None)}
    for w in ("front", "back"):
        bd = B[f"edge_bottom_{w}"]
        for k, (c0, c1) in enumerate(splits(G[w].shape[1], wall_strips)):
            xs = P[G[w][0, c0:c1 + 1]][:, 0]; cols = [i for i in range(bd.shape[1]) if xs.min() - 1e-9 <= P[bd[1][i]][0] <= xs.max() + 1e-9]
            pieces[pn(w, k, 0)] = ("bottom", mid(bd, cols).mean(0), axis_of(bd), "wall_seg", f"edge_bottom_{w}")
            for j in range(1, wall_rows):
                zr0 = rsp[j][0]; line = G[w][zr0, c0:c1 + 1]; pieces[pn(w, k, j)] = (pn(w, k, j - 1), P[line].mean(0), axis_of(np.array([G[w][zr0]])), "wall_row", None)
    for w in ("side_px", "side_mx"): bd = B[f"edge_bottom_{w}"]; pieces[w] = ("bottom", mid(bd).mean(0), axis_of(bd), "wall", f"edge_bottom_{w}")
    back_mid = pn("back", wall_strips // 2, wall_rows - 1); bd = B["crease_lid"]; pieces["lid_s0"] = (back_mid, mid(bd).mean(0), axis_of(bd), "crease_lid", "crease_lid")
    for k in range(1, lid_strips): r0 = lsp[k][0]; pieces[f"lid_s{k}"] = (f"lid_s{k - 1}", P[G["lid"][r0]].mean(0), axis_of(np.array([G["lid"][r0]])), "lid_seam", None)
    bd = B["crease_tuck"]; pieces["tuck"] = (f"lid_s{lid_strips - 1}", mid(bd).mean(0), axis_of(bd), "crease_tuck", "crease_tuck")
    for n in ("dust_px", "dust_mx"): bd = B["crease_" + n]; pieces[n] = (n.replace("dust", "side"), mid(bd).mean(0), axis_of(bd), "crease_" + n, "crease_" + n)
    names = list(pieces); verts = {n: [q for q in range(nV) if own[q] == n] for n in names}
    # ---- colliders: each piece's flat plate, extended in its own plane to the middle of every band it touches
    asset = ""; pm = {}; com = {}; inert = {}
    for n in names:
        V = P[verts[n]]; c, nrm = _plane(V); ext = []
        for bname, bd in B.items():
            for j in range(bd.shape[1]):
                if own[int(bd[0][j])] == n or own[int(bd[-1][j])] == n:
                    mpt = (P[bd[0][j]] + P[bd[-1][j]]) / 2; ext.append(mpt - ((mpt - c) @ nrm) * nrm)
        Q = np.concatenate([V] + ([np.array(ext)] if ext else [])); Q = Q - ((Q - c) @ nrm)[:, None] * nrm; o = pieces[n][1]
        H = np.concatenate([Q + nrm * t / 2, Q - nrm * t / 2]) - o
        asset += f'<mesh name="{prefix}_m_{n}" vertex="{" ".join("%.6f" % x for x in H.ravel())}"/>\n'
        m_ = mv[verts[n]]; pm[n] = float(m_.sum()); cm = (m_[:, None] * V).sum(0) / pm[n]; r_ = V - cm
        I = sum(mi * ((ri @ ri) * np.eye(3) - np.outer(ri, ri)) for mi, ri in zip(m_, r_)) + 1e-9 * np.eye(3); com[n] = cm - o; inert[n] = I
    # ---- joints
    length = {n: float(np.linalg.norm(P[B[pieces[n][4]][0][-1]] - P[B[pieces[n][4]][0][0]])) for n in names if pieces[n][3] and pieces[n][3].startswith("crease")}
    def joint(n):
        par, o, ax, kind, band = pieces[n]
        if kind.startswith("crease"):
            L = length[n]; rng = ""
            cn = kind[7:]
            if open_preset not in (None, "photo") and cn in ("lid", "dust_px", "dust_mx"):
                g_ = G["lid" if cn == "lid" else cn]; rng = " " + real_box.crease_range(box, cn, ax, P[g_[1]].mean(0) - P[g_[0]].mean(0), D["angles"]["lid" if cn == "lid" else "dust_flaps"])
            return f'<joint name="{prefix}_{kind}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{kpm * L:.6g}" springyield="{thy:g}" damping="{dpm * L:.6g}" armature="1e-6"{rng}/>'
        if kind == "wall": return f'<joint name="{prefix}_wall_{n}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{val(wz["stiffness"]):g}" damping="{val(wz["damping"]):g}" armature="1e-5"/>'
        if kind == "wall_row": return f'<joint name="{prefix}_wall_{n}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{k_row:.6g}" damping="{d_seg:g}" armature="1e-5"/>'
        if kind == "wall_seg": return f'<joint name="{prefix}_wall_{n}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{k_wall:.6g}" damping="{d_seg:g}" armature="1e-5"/>'
        return f'<joint name="{prefix}_seam_{n}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{k_lid:.6g}" damping="{d_seg:g}" armature="1e-6"/>'
    # ---- markers: 3 x 3 per panel (measuring points for the bench tools), each a massless child of its piece
    markers = []; mk_panels = {}; vb = []
    for n_, g in G.items():
        rr = [0, g.shape[0] // 2, g.shape[0] - 1]; cc = [0, g.shape[1] // 2, g.shape[1] - 1]; grid = []
        for j in rr:
            row = []
            for i in cc: row.append(len(markers)); markers.append(int(g[j, i])); vb.append(f"{prefix}_v{len(markers) - 1}")
            grid.append(row)
        mk_panels[n_] = grid
    def body(n):
        par, o, ax, kind, band = pieces[n]
        mk = "".join(f'<body name="{prefix}_v{k}" pos="{(P[q] - o)[0]:.6f} {(P[q] - o)[1]:.6f} {(P[q] - o)[2]:.6f}"/>' for k, q in enumerate(markers) if own[q] == n)
        I = inert[n]; inl = f'<inertial pos="{com[n][0]:.6f} {com[n][1]:.6f} {com[n][2]:.6f}" mass="{pm[n]:.6g}" fullinertia="{I[0,0]:.6g} {I[1,1]:.6g} {I[2,2]:.6g} {I[0,1]:.6g} {I[0,2]:.6g} {I[1,2]:.6g}"/>'
        if par is None:
            w = Rz @ o + org; head = (f'<body name="{prefix}_bottom" pos="{w[0]:.6f} {w[1]:.6f} {w[2]:.6f}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}">'
                                      f'<joint name="{prefix}_free_x" type="slide" axis="1 0 0"/><joint name="{prefix}_free_y" type="slide" axis="0 1 0"/><joint name="{prefix}_free_z" type="slide" axis="0 0 1"/><joint name="{prefix}_free_rot" type="ball"/>')
        else: rel = o - pieces[par][1]; head = f'<body name="{prefix}_{n}" pos="{rel[0]:.6f} {rel[1]:.6f} {rel[2]:.6f}">{joint(n)}'
        geom = f'<geom name="{prefix}_g_{n}" type="mesh" mesh="{prefix}_m_{n}" mass="0" friction="{fr:g} 0.005 0.0001" {contact_attr} group="3" rgba="{real_box.KRAFT}"/>'
        return head + inl + geom + mk + "\n" + "".join(body(c) for c in names if pieces[c][0] == n) + "</body>\n"
    cc = card.get("contact")                                           # T017: the card's contact setting (else the T013 rigid-panel one)
    contact_attr = f'condim="3" solref="{cc["solref"]}" solimp="{cc["solimp"]}"' if cc else real_hinge.CONTACT
    wb = body("bottom")
    # ---- glued corners: the end strips of the long walls tied to the side walls at the top of the vertical corner band
    eq = ""
    for w in ("front", "back"):
        for wx, sx_ in (("side_px", 1), ("side_mx", -1)):
            s_ = wall_strips - 1 if sx_ > 0 else 0; bd = B[f"corner_{w}_{wx}"]; p_ = (P[bd[-1][0]] + P[bd[-1][-1]]) / 2; top = pn(w, s_, wall_rows - 1); an = p_ - pieces[top][1]
            eq += f'<connect name="{prefix}_corner_{w}_{wx}" body1="{prefix}_{top}" body2="{prefix}_{wx}" anchor="{an[0]:.6f} {an[1]:.6f} {an[2]:.6f}" solref="0.004 1"/>\n'
    tendon = ""
    if k_couple > 0:                                                   # optional: neighbouring wall strips resist turning against each other
        for w in ("front", "back"):
            for k in range(wall_strips - 1):
                tendon += (f'<fixed name="{prefix}_couple_{w}_{k}" stiffness="{k_couple:.6g}" springlength="0 0"><joint joint="{prefix}_wall_{pn(w, k, 0)}" coef="1"/>'
                           f'<joint joint="{prefix}_wall_{pn(w, k + 1, 0)}" coef="-1"/></fixed>\n')
    walls = [n for n in names if pieces[n][3] in ("wall", "wall_seg", "wall_row")]; lids = [n for n in names if n.startswith("lid_s")]
    contact = "".join(f'<exclude body1="{prefix}_{p}" body2="{prefix}_{q}"/>\n' for i, p in enumerate(walls) for q in walls[i + 1:])
    contact += "".join(f'<exclude body1="{prefix}_{p}" body2="{prefix}_{q}"/>\n' for i, p in enumerate(lids) for q in lids[i + 1:])
    contact += "".join(f'<exclude body1="{prefix}_lid_s0" body2="{prefix}_{w}"/>\n' for w in walls if w.startswith("back") and w != back_mid)
    # ---- look: one outside skin over the sheet (photo atlas), inside skin and free-edge rim in kraft; each vertex follows its piece
    asset += f'<material name="{prefix}_kraft" rgba="{real_box.KRAFT}" specular="0.05" shininess="0.05"/>\n'; skins = ""
    Nv = np.zeros((nV, 3))
    for a_, b_, c_ in T: Nv[[a_, b_, c_]] += np.cross(P[b_] - P[a_], P[c_] - P[a_])
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True); bq = f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"
    def bones(vlist):
        out = ""
        for n in names:
            ids = [k for k, q in enumerate(vlist) if own[q] == n]
            if ids: bp = Rz @ pieces[n][1] + org; out += f'<bone body="{prefix}_{n}" bindpos="{bp[0]:.6f} {bp[1]:.6f} {bp[2]:.6f}" bindquat="{bq}" vertid="{" ".join(map(str, ids))}" vertweight="{" ".join(["1"] * len(ids))}"/>'
        return out
    Wn = Nv @ Rz.T; allv = list(range(nV))
    if textures:
        ap_ = real_sheet.atlas_path(box, mesh_h); uv = real_sheet.make_atlas(S, D, box, out=ap_); rel = tex_rel if tex_rel is not None else os.path.dirname(real_sheet.ATLAS)
        asset += f'<texture name="{prefix}_t_atlas" type="2d" file="{rel}/{os.path.basename(ap_)}"/><material name="{prefix}_m_atlas" texture="{prefix}_t_atlas" specular="0.05" shininess="0.05"/>\n'
        skins += (f'<skin name="{prefix}_out" material="{prefix}_m_atlas" vertex="{" ".join("%.6f %.6f %.6f" % tuple(p) for p in W + Wn * (t / 2 + 0.0001))}" '
                  f'texcoord="{" ".join("%.5f %.5f" % tuple(q) for q in uv)}" face="{" ".join(f"{a} {b} {c}" for a, b, c in T)}">{bones(allv)}</skin>\n')
    # inside surface (reversed faces) plus the rim: every boundary edge (used by one triangle) gets a quad from the inside to the outside surface
    cnt = {}
    for a_, b_, c_ in T:
        for e in ((a_, b_), (b_, c_), (c_, a_)): cnt[e] = cnt.get(e, 0) + 1
    bnd = [e for e in cnt if (e[1], e[0]) not in cnt]; iv = allv + [q for e in bnd for q in e]; nb = len(bnd)
    pos_in = list(W - Wn * (t / 2 + 0.0001)) + [W[q] + Wn[q] * (t / 2 + 0.0001) for e in bnd for q in e]
    fin = [f"{a} {c} {b}" for a, b, c in T]
    for k, (a_, b_) in enumerate(bnd): oa, ob = nV + 2 * k, nV + 2 * k + 1; fin += [f"{a_} {oa} {ob}", f"{a_} {ob} {b_}"]
    skins += (f'<skin name="{prefix}_in" material="{prefix}_kraft" vertex="{" ".join("%.6f %.6f %.6f" % tuple(p) for p in pos_in)}" face="{" ".join(fin)}">{bones(iv)}</skin>\n')
    crs = {n[6:] if n.startswith("crease") else pieces[n][3][7:]: {"joint": f"{prefix}_{pieces[n][3]}", "length_m": length[n], "stiffness": kpm * length[n], "yield_angle": thy, "holding_moment_Nm": kpm * length[n] * thy}
           for n in names if n in length}
    info = dict(prefix=prefix, crease="seg", seg_version=2, mass_mode=mass, open_preset=open_preset or "photo", built_angles_deg={k: float(v) for k, v in D["angles"].items()}, nvert=len(markers), vertex_bodies=vb,
                total_mass_kg=float(sum(pm.values())), piece_mass_kg=pm, wall_rows=wall_rows, k_row=k_row, k_wall=k_wall, k_lid=k_lid, k_couple=k_couple, crease_k=kpm, crease_yield=thy, wall_strips=wall_strips, lid_strips=lid_strips,
                creases=crs, panels=mk_panels, dims={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items()}, pose=dict(xy=[float(xy[0]), float(xy[1])], z=float(zt), yaw_deg=float(np.degrees(yaw))),
                card=os.path.abspath(card_json), box_json=os.path.abspath(box_json), rest_xyz=W[markers].tolist(), skin_vertices=nV, boundary_edges=nb,
                panel_bodies={n_: f"{prefix}_{own[int(G[n_][0, 0])]}" for n_ in G}, lid_first_strip=[f"{prefix}_lid_s0"])
    return dict(asset=asset, worldbody=wb, deformable=skins, equality=eq, contact=contact, tendon=tendon, info=info)
