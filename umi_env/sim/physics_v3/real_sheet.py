"""The user's real brown box as Tier F built as ONE continuous cardboard sheet with thin creases (`--crease sheet`; T015, geometry revised in T016).

Construction (reports/T016-sheet-crease-geometry.md):
- ONE 2D flex for the whole box (bottom, 4 walls, lid, tuck, 2 dust flaps); every vertex its own body (3 slide joints), so the sheet's bending acts
  across every crease. Material = the card's literature values (young, poisson, thickness, damping, yield), unchanged.
- Every fold is a CREASE BAND of the same board: the box's own edges (4 bottom edges, 4 vertical corners, a triangle at each bottom corner) and
  the lid, tuck and dust-flap folds. A band is `width` wide (card: 2 t = 4 mm), ONE element row, built PRE-DEFORMED at the box type's fold angle
  (stress-free there); a 90 deg fold has the mid-surface radius 2*width/pi = 2.5 mm (inside radius about 1.5 mm). On both sides of every band the
  panel has one row of fixed width (card: transition_row = the band's width), so the crease is independent of the panel mesh.
- Why one row: MuJoCo's flex self-collision skips only element pairs that share a vertex. In a row narrower than about 2 contact radii (= t)
  there are pairs without a shared vertex closer than 2 radii, even in a flat sheet, so such rows collide with themselves at rest
  (experiments/T016-sheet/selfcontact_rule.py). Rows of 2 t leave no such pair up to a 180 deg fold; the contact radius stays t/2.
- Heights (mid-surface): closed, the lid lies at H - t/2 and the dust flaps under it at H - 1.5 t. The side walls' fold lines therefore start at
  H - 1.5 t - r, the back wall's (lid crease) one board thickness higher at H - t/2 - r, and the front wall's free rim is at H - 1.5 t.
  The lid is as wide as the box (one column past the crease on each side).
- Crease softness: the flex_bending row (17 values) of every edge whose two vertices lie in the same crease band (its two boundary lines
  included) is multiplied by alpha^3 (a crushed crease of effective thickness alpha*t; bending ~ t^3). MuJoCo has no per-edge thickness in
  the model file, so the list of crease edges and alpha^3 are stored in the scene as <custom><numeric> data and applied after compiling by
  apply_creases(m) (any loader must call it: bench, build_v3 tools, sheet_loader.install(), run_sim_sheet.py for teleop).
  Yield strain and thickness stay per flex (MuJoCo): a crease yields at the board's curvature 2*eps_y/t.
- Contact: the flex collides with itself (selfcollide), so lid <-> dust flaps, tuck <-> front wall, tuck <-> dust flaps work inside one flex.
- Look: the flex itself is drawn in kraft at radius t/2 (closed surface, board thickness on every free edge, kraft inside); one outside skin over
  the whole sheet (shared vertices, so no seam can open), inflated t/2 + 0.1 mm, textured with a photo atlas laid out as the box's unfolded net
  (the atlas file is rewritten only when its content changes).
build(...) returns XML pieces like real_box.build (asset, worldbody, deformable, equality, contact) plus `custom`, and info."""
import json, os
import numpy as np
import real_box
from real_box import val

ATLAS = os.path.join(real_box.HERE, "boxes", "real_brown_box", "sheet_atlas.png")


class Sheet:
    """vertex table keyed by rounded position, triangles with a label and a net (unfolded) coordinate per vertex"""
    def __init__(self): self.P = []; self.key = {}; self.net = []; self.tris = []; self.lab = []; self.strips = {}; self.bands = {}
    def v(self, p, net):
        k = tuple(np.round(p, 7))
        if k not in self.key: self.key[k] = len(self.P); self.P.append(np.asarray(p, float)); self.net.append(np.asarray(net, float))
        return self.key[k]
    def quad_grid(self, ids, lab, flip=False):
        """ids: 2D array of vertex ids; triangles wound so that the normal points OUTSIDE (flip reverses)"""
        for j in range(ids.shape[0] - 1):
            for i in range(ids.shape[1] - 1):
                a, b, c, d = ids[j, i], ids[j, i + 1], ids[j + 1, i + 1], ids[j + 1, i]
                for tri in ([(a, c, b), (a, d, c)] if flip else [(a, b, c), (a, c, d)]):
                    if len(set(tri)) == 3: self.tris.append(tri); self.lab.append(lab if not callable(lab) else lab(j, i))
    def strip(self, name, ids):
        self.strips.setdefault(name, set()).update(int(i) for i in np.asarray(ids).ravel())
        if np.asarray(ids).ndim == 2: self.bands[name] = np.asarray(ids)        # T017: the band's vertex grid (line 0 = parent side, line 1 = child side)


def samples(lo, hi, h, tr):
    """lo, lo+tr, uniform interior (spacing ~h), hi-tr, hi"""
    n = max(1, int(round((hi - lo - 2 * tr) / h))); return np.concatenate([[lo], np.linspace(lo + tr, hi - tr, n + 1), [hi]])


def arc(P0, u0, n0, phi, s, wc):
    """point at arc length s along a crease strip of arc length wc starting at P0 in direction u0, folding by phi (rad) towards n0"""
    if abs(phi) < 1e-9: return P0 + s * u0
    b = phi * s / wc; R = wc / phi; return P0 + R * (np.sin(b) * u0 + (1 - np.cos(b)) * n0)


def geometry(box, angles, wc, rows, h=None, tr=None):
    """the sheet in the box frame (origin: bottom centre on the table). Returns (Sheet, dims)."""
    t = val(box["board_thickness"]); L, B, H = (val(box["outer"][k]) for k in "LBH"); a, b = (L - t) / 2, (B - t) / 2; z0 = t / 2
    h = h or box["mesh"]["element_size"]; oa = box["open_angles_deg"]; ang = {k: val(oa[k]) for k in ("lid", "dust_flaps", "tuck")}; ang.update(angles or {})
    tr = wc if tr is None else tr; r = 2 * wc / np.pi; xc, yc, zb = a - r, b - r, z0 + r
    # T016 heights (mid-surface). Closed, the lid lies at H - t/2 and the dust flaps under it at H - 1.5 t. A 90 deg crease band rises r, so the
    # side walls' fold lines start at zr = H - 1.5 t - r and the back wall's at ztb = H - t/2 - r (one board thickness higher: the flaps lie
    # under the lid). The front wall's free rim is at zf = H - 1.5 t (its rounded edge touches the closed lid's underside). No extra rows:
    # the walls share the grid Z up to the last line, which each wall has at its own height (top row tr .. tr + r high).
    zr = H - 1.5 * t - r; ztb = H - 0.5 * t - r; zf = H - 1.5 * t
    X, Y, Z = samples(-xc, xc, h, tr), samples(-yc, yc, h, tr), samples(zb, zr, h, tr); Zb = np.concatenate([Z[:-1], [ztb]]); Zf = np.concatenate([Z[:-1], [zf]])
    phis = np.linspace(0, np.pi / 2, rows + 1); S = Sheet()
    # ---- tray: bottom, walls, rounded bottom edges, rounded vertical corners, sphere-octant corner caps
    S.quad_grid(np.array([[S.v((x, y, z0), (x, y)) for x in X] for y in Y]), "bottom", flip=True)
    S.quad_grid(np.array([[S.v((x, -b, z), (x, -yc - wc - (z - zb))) for x in X] for z in Zf]), "front")
    S.quad_grid(np.array([[S.v((x, b, z), (x, yc + wc + (z - zb))) for x in X] for z in Zb]), "back", flip=True)
    S.quad_grid(np.array([[S.v((a, y, z), (xc + wc + (z - zb), y)) for y in Y] for z in Z]), "side_px")
    S.quad_grid(np.array([[S.v((-a, y, z), (-xc - wc - (z - zb), y)) for y in Y] for z in Z]), "side_mx", flip=True)
    for sy, wall in ((-1, "front"), (1, "back")):                     # bottom edges along x
        ids = np.array([[S.v((x, sy * (yc + r * np.sin(p)), zb - r * np.cos(p)), (x, sy * (yc + r * p))) for x in X] for p in phis])
        S.quad_grid(ids, lambda j, i, w=wall: "bottom" if j < (rows + 1) // 2 else w, flip=(sy > 0)); S.strip(f"edge_bottom_{wall}", ids)
    for sx, wall in ((1, "side_px"), (-1, "side_mx")):                # bottom edges along y
        ids = np.array([[S.v((sx * (xc + r * np.sin(p)), y, zb - r * np.cos(p)), (sx * (xc + r * p), y)) for y in Y] for p in phis])
        S.quad_grid(ids, lambda j, i, w=wall: "bottom" if j < (rows + 1) // 2 else w, flip=(sx < 0)); S.strip(f"edge_bottom_{wall}", ids)
    for sx in (1, -1):                                                # vertical corners: phi 0 on the y-wall, 90 on the x-wall
        for sy in (1, -1):
            yw, xw = ("front" if sy < 0 else "back"), ("side_px" if sx > 0 else "side_mx")
            def netc(z, p, sx=sx, sy=sy): rho = wc + (z - zb); return (sx * xc + rho * sx * np.sin(p), sy * yc + rho * sy * np.cos(p))
            Zy = Zf if sy < 0 else Zb                                   # top line: the y-wall's height at phi 0, the side wall's at 90
            def zc(k, p, Zy=Zy): return Z[k] if k < len(Z) - 1 else Zy[-1] + (Z[-1] - Zy[-1]) * p / (np.pi / 2)
            ids = np.array([[S.v((sx * (xc + r * np.sin(p)), sy * (yc + r * np.cos(p)), zc(k, p)), netc(zc(k, p), p)) for p in phis] for k in range(len(Z))])
            S.quad_grid(ids, lambda j, i, yw=yw, xw=xw: yw if i < (rows + 1) // 2 else xw, flip=(sx * sy > 0)); S.strip(f"corner_{yw}_{xw}", ids)
            # sphere octant at the bottom corner: directions to the bottom pole, the y-wall and the x-wall, subdivided (rows) and normalised
            c = np.array([sx * xc, sy * yc, zb]); d0, d1, d2 = np.array([0, 0, -1.0]), np.array([0, sy, 0.0]), np.array([sx, 0, 0.0]); oc = {}
            for i in range(rows + 1):
                for j in range(rows + 1 - i):
                    k = rows - i - j; dv = (k * d0 + i * d1 + j * d2) / rows; dv /= np.linalg.norm(dv); g = np.arccos(np.clip(-dv[2], -1, 1)); hz = np.hypot(dv[0], dv[1])
                    nn = (c[0], c[1]) if hz < 1e-12 else (c[0] + r * g * dv[0] / hz, c[1] + r * g * dv[1] / hz); oc[(i, j)] = S.v(c + r * dv, nn)
            for i in range(rows):
                for j in range(rows - i):
                    tri = [(oc[(i, j)], oc[(i + 1, j)], oc[(i, j + 1)])] + ([(oc[(i + 1, j)], oc[(i + 1, j + 1)], oc[(i, j + 1)])] if j < rows - i - 1 else [])
                    for tt in tri:
                        cen = np.mean([S.P[q] for q in tt], 0) - c; lab = "bottom" if -cen[2] >= max(abs(cen[0]), abs(cen[1])) else (yw if abs(cen[1]) >= abs(cen[0]) else xw)
                        nrm = np.cross(S.P[tt[1]] - S.P[tt[0]], S.P[tt[2]] - S.P[tt[0]]); tt = tt if nrm @ cen > 0 else (tt[0], tt[2], tt[1]); S.tris.append(tt); S.lab.append(lab)
            S.strip(f"corner_{yw}_{xw}", list(oc.values()))
    # ---- lid on the back wall's top edge, tuck on the lid's free edge, dust flaps on the side walls' top edges
    th = np.radians(ang["lid"]); phl = np.pi / 2 - th; u0, n0 = np.array([0, 0, 1.0]), np.array([0, -1.0, 0]); ld = np.cos(phl) * u0 + np.sin(phl) * n0
    lnr = np.array([0, np.sin(th), np.cos(th)])                                                 # lid outer normal (up when closed)
    vb = yc + wc + (ztb - zb); ss = np.linspace(0, wc, rows + 1)
    ids = np.array([[S.v(arc(np.array([x, b, ztb]), u0, n0, phl, s, wc), (x, vb + s)) for x in X] for s in ss]); S.quad_grid(ids, lambda j, i: "back" if j < (rows + 1) // 2 else "lid", flip=True); S.strip("crease_lid", ids)
    Dl = 2 * b - t - 2 * r - 0.0005                                   # closed: the tuck hangs 0.5 mm inside the front wall's inner face
    Pl = arc(np.array([0, b, ztb]), u0, n0, phl, wc, wc); R = samples(0, Dl, h, tr)
    Xl = np.concatenate([[-a], X, [a]])                                # the lid is as wide as the box (one column of width r past the crease on each side)
    S.quad_grid(np.array([[S.v(Pl + np.array([x, 0, 0]) + q * ld, (x, vb + wc + q)) for x in Xl] for q in R]), "lid", flip=True)
    tk = box["tuck_flap"]; Dt = val(tk["depth"]) - wc / 2; tap = val(tk["taper_each_side"]); Xt = X[1:-1]; half = Xt[-1]; pht = np.radians(ang["tuck"])
    Pe = Pl + Dl * ld; vt = vb + wc + Dl
    ids = np.array([[S.v(arc(Pe + np.array([x, 0, 0]), ld, -lnr, pht, s, wc), (x, vt + s)) for x in Xt] for s in ss]); S.quad_grid(ids, lambda j, i: "lid" if j < (rows + 1) // 2 else "tuck", flip=True); S.strip("crease_tuck", ids)
    Pt = arc(Pe, ld, -lnr, pht, wc, wc); td = np.cos(pht) * ld - np.sin(pht) * lnr; Q = samples(0, Dt, max(h / 2, 2 * tr), tr)
    S.quad_grid(np.array([[S.v(Pt + np.array([x * (1 - (tap / half) * q / Dt), 0, 0]) + q * td, (x * (1 - (tap / half) * q / Dt), vt + wc + q)) for x in Xt] for q in Q]), "tuck", flip=True)
    df = box["dust_flaps"]; Dd = val(df["depth"]) - wc / 2; tf, tb = val(df["taper_front"]), val(df["taper_back"]); Yd = Y[1:-1]; ps = np.radians(ang["dust_flaps"]); phd = np.pi / 2 - ps
    Qd = samples(0, Dd, h, tr); ud = zr - zb + wc + xc
    for sx, name in ((1, "dust_px"), (-1, "dust_mx")):
        nin = np.array([-sx, 0, 0.0]); dd = np.cos(phd) * u0 + np.sin(phd) * nin
        ids = np.array([[S.v(arc(np.array([sx * a, y, zr]), u0, nin, phd, s, wc), (sx * (ud + s), y)) for y in Yd] for s in ss])
        S.quad_grid(ids, lambda j, i, n=name: ("side_px" if sx > 0 else "side_mx") if j < (rows + 1) // 2 else n, flip=(sx < 0)); S.strip("crease_" + name, ids)
        Pd = lambda y: arc(np.array([sx * a, y, zr]), u0, nin, phd, wc, wc)
        def yflap(y, q): lo, hi = Yd[0] + tf * q / Dd, Yd[-1] - tb * q / Dd; return lo + (y - Yd[0]) / (Yd[-1] - Yd[0]) * (hi - lo)
        S.quad_grid(np.array([[S.v(Pd(y) + np.array([0, yflap(y, q) - y, 0]) + q * dd, (sx * (ud + wc + q), yflap(y, q))) for y in Yd] for q in Qd]), name, flip=(sx < 0))
    D = dict(a=a, b=b, z0=z0, zr=zr, zf=zf, Zf=Zf, Zb=Zb, t=t, r=r, xc=xc, yc=yc, zb=zb, ztb=ztb, wc=wc, rows=rows, tr=tr, lid_depth=wc + Dl, lid_flat=Dl, tuck_flat=Dt, dust_flat=Dd, X=X, Y=Y, Z=Z, angles=ang,
             lid_dir=ld, lid_normal=lnr, net_lid_start=vb + wc, net_tuck_start=vt + wc, net_dust_start=ud + wc)
    return S, D


def check_orientation(S):
    """every interior edge must be used once in each direction (consistent outward winding); returns (n_bad_edges, n_boundary_edges)"""
    cnt = {}
    for a, b, c in S.tris:
        for e in ((a, b), (b, c), (c, a)): cnt[e] = cnt.get(e, 0) + 1
    bad = sum(1 for (a, b), n in cnt.items() if n > 1 or ((b, a) in cnt and cnt[(b, a)] != 1))
    bnd = sum(1 for (a, b) in cnt if (b, a) not in cnt)
    return bad, bnd


EDGE = 0.02      # T017 R1: the face photos' outer ~1.5 % is dark (box edge / shadow in the photo); the 4 mm corner and edge bands sampled exactly
                 # those pixels (dark band at the vertical corners). Samples are kept 2 % inside every photo; the band then repeats the print next to it.


def make_atlas(S, D, box, out=ATLAS, px_per_m=3000):
    """photo atlas laid out as the unfolded net: each triangle is painted from the photo of its face (label), photo coordinates from the net"""
    from PIL import Image, ImageDraw
    N = np.array(S.net); umin, vmin = N.min(0) - 0.004; umax, vmax = N.max(0) + 0.004; W_, H_ = int((umax - umin) * px_per_m), int((vmax - vmin) * px_per_m)
    labels = ["bottom", "front", "back", "side_px", "side_mx", "lid", "tuck", "dust_px", "dust_mx"]; img = Image.new("L", (W_, H_), 255); dr = ImageDraw.Draw(img)
    topix = lambda u, v: ((u - umin) * px_per_m, (vmax - v) * px_per_m)
    for (a, b, c), lab in zip(S.tris, S.lab): dr.polygon([topix(*S.net[q]) for q in (a, b, c)], fill=labels.index(lab))
    L_ = np.array(img); uu, vv = np.meshgrid(umin + (np.arange(W_) + 0.5) / px_per_m, vmax - (np.arange(H_) + 0.5) / px_per_m)
    t = D["t"]; L, B, H = (val(box["outer"][k]) for k in "LBH"); zb, yc, xc, wc = D["zb"], D["yc"], D["xc"], D["wc"]
    def st(lab):                                                     # (s, t) in [0, 1], photo upright as seen from outside (T013 orientation)
        if lab == "bottom": return (uu + L / 2) / L, (vv + B / 2) / B
        if lab == "front": return (uu + L / 2) / L, (zb - (vv + yc + wc)) / H
        if lab == "back": return (-uu + L / 2) / L, (zb + (vv - yc - wc)) / H
        if lab == "side_px": return (vv + B / 2) / B, (zb + (uu - xc - wc)) / H
        if lab == "side_mx": return (-vv + B / 2) / B, (zb + (-uu - xc - wc)) / H
        if lab == "lid": return (uu + L / 2) / L, 1 - (vv - D["net_lid_start"]) / D["lid_flat"]
        if lab == "tuck": return (uu + L / 2) / L, 1 - (vv - D["net_tuck_start"]) / D["tuck_flat"]
        if lab == "dust_px": return (vv + B / 2) / B, (uu - D["net_dust_start"]) / D["dust_flat"]
        if lab == "dust_mx": return (-vv + B / 2) / B, (-uu - D["net_dust_start"]) / D["dust_flat"]
    rgb = np.zeros((H_, W_, 3), np.uint8); kraft = np.array([158, 120, 82], np.uint8); rgb[:] = kraft; src = os.path.abspath(os.path.join(real_box.PARAMS, "..", box["textures"]["source_photos"]))
    real_box.make_textures(); photos = {}
    for k, lab in enumerate(labels):
        mask = L_ == k
        if not mask.any(): continue
        f = os.path.splitext(box["textures"]["faces"][lab])[0] + ".png"
        if f not in photos: photos[f] = np.array(Image.open(os.path.join(real_box.TEXDIR, f)).convert("RGB"))
        ph = photos[f]; s_, t_ = st(lab); s_ = np.clip(s_[mask], EDGE, 1 - EDGE); t_ = np.clip(t_[mask], EDGE, 1 - EDGE)      # T017 R1: not the photos' dark borders
        rgb[mask] = ph[np.clip(((1 - t_) * (ph.shape[0] - 1)).astype(int), 0, ph.shape[0] - 1), np.clip((s_ * (ph.shape[1] - 1)).astype(int), 0, ph.shape[1] - 1)]
    import io
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="PNG"); data = buf.getvalue()                 # T016: the file is rewritten only when its content changes
    if not (os.path.exists(out) and open(out, "rb").read() == data):
        os.makedirs(os.path.dirname(out), exist_ok=True); tmp = out + ".tmp.png"; open(tmp, "wb").write(data); os.replace(tmp, out)
    uv = np.stack([(N[:, 0] - umin) * px_per_m / W_, (vmax - N[:, 1]) * px_per_m / H_], 1); return uv


def atlas_path(box, mesh_h=None):
    """T017: the atlas depends on the net, so a non-default mesh gets its own file (before, a 40 mm build overwrote the 20 mm scenes' atlas)"""
    h = box["mesh"]["element_size"] if mesh_h is None else mesh_h
    return ATLAS if abs(h - box["mesh"]["element_size"]) < 1e-9 else ATLAS.replace(".png", "_h%d.png" % round(h * 1e3))


def card_sheet(card):
    cs = card["crease_sheet"]; w = val(cs["width"]); tr = cs["transition_row"]["value"]
    return w, val(cs["alpha"]), int(cs["rows"]["value"]), (w / 2 if tr == "width/2" else float(tr))


def sheet_geometry(box, angles, open_preset, wc, rows, mesh_h, tr):
    """the sheet at a box type: --open min|max take the json's preset angles; the lid is lowered in 0.5 deg steps until lid and tuck are 0.5 mm above the table"""
    t = val(box["board_thickness"]); limits = open_preset not in (None, "photo")
    if limits: angles = dict(real_box.preset_angles(box, open_preset), **(angles or {}))
    S, D = geometry(box, angles, wc, rows, mesh_h, tr)
    if limits:
        def low(S_): return min(S_.P[q][2] for tri, l in zip(S_.tris, S_.lab) if l in ("lid", "tuck") for q in tri) - t / 2
        while low(S) < 0.0005 and angles["lid"] > 90:
            angles = dict(angles, lid=angles["lid"] - 0.5); S, D = geometry(box, angles, wc, rows, mesh_h, tr)
    return S, D


def lumped_mass(S, box, mass, holder_kg=0.0):
    """vertex masses: each face's weighed mass over its triangles (band triangles carry the label of their nearer face). holder_kg (T017): the
    robot scene's 1 g name holder rides on the bottom, so its mass is taken off the bottom face and the whole box stays at the weighed total."""
    P = np.array(S.P); T = np.array(S.tris); nV = len(P)
    A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) / 2; faces = dict(box["mass"]["faces"]); faces["bottom"] -= holder_kg; mv = np.zeros(nV); fa = {}
    for k, lab in enumerate(S.lab): fa[lab] = fa.get(lab, 0.0) + A[k]
    for k, lab in enumerate(S.lab):
        rho = faces[lab] / fa[lab] if mass == "faces" else (val(box["mass"]["total"]) - holder_kg) / A.sum()
        for q in T[k]: mv[q] += rho * A[k] / 3
    return mv, fa


def panel_grids(S, D):
    """measuring grids in real_box.build's layout (rows from the crease / bottom to the free edge), for the bench tests and build_v3's name holder"""
    X, Y, Z = D["X"], D["Y"], D["Z"]; key = lambda p: S.key[tuple(np.round(p, 7))]
    panels = {"bottom": [[key((x, y, D["z0"])) for x in X] for y in Y], "front": [[key((x, -D["b"], z)) for x in X] for z in D["Zf"]], "back": [[key((x, D["b"], z)) for x in X] for z in D["Zb"]],
              "side_px": [[key((D["a"], y, z)) for y in Y] for z in Z], "side_mx": [[key((-D["a"], y, z)) for y in Y] for z in Z]}
    for name, lab in (("lid", "lid"), ("tuck", "tuck"), ("dust_px", "dust_px"), ("dust_mx", "dust_mx")):
        ids = sorted({q for tri, l in zip(S.tris, S.lab) if l == lab for q in tri}, key=lambda q: (round(S.net[q][1] if lab in ("lid", "tuck") else abs(S.net[q][0]), 6), S.net[q][0] if lab in ("lid", "tuck") else S.net[q][1]))
        rows_ = {}; start = {"lid": D["net_lid_start"], "tuck": D["net_tuck_start"]}.get(lab, D["net_dust_start"])
        for q in ids:
            k_ = round(S.net[q][1] if lab in ("lid", "tuck") else abs(S.net[q][0]), 6)
            if k_ >= start - 1e-6: rows_.setdefault(k_, []).append(q)              # rows from the flat panel's start (after the strip) to the free edge
        rr = [rows_[k] for k in sorted(rows_)]; lens = [len(x) for x in rr]; n_ = max(set(lens), key=lens.count); rr = [x for x in rr if len(x) == n_]
        panels[name] = [sorted(row, key=lambda q: S.net[q][0] if lab in ("lid", "tuck") else S.net[q][1] * (1 if lab == "dust_px" else -1)) for row in rr]
    return panels


def build(box_json=real_box.BOX_JSON, card_json=real_box.CARD, mass="faces", pos=None, yaw_deg=None, angles=None, prefix="rbox", textures=True, tex_rel=None, open_preset=None,
          mesh_h=None, wc=None, alpha=None, rows=None, selfcollide="auto", tr=None, holder_kg=0.0, **_):
    box = json.load(open(box_json)); card = json.load(open(card_json)); t = val(box["board_thickness"]); w0, a0, r0, t0 = card_sheet(card); tr = t0 if tr is None else tr
    wc = w0 if wc is None else wc; alpha = a0 if alpha is None else alpha; rows = r0 if rows is None else rows
    S, D = sheet_geometry(box, angles, open_preset, wc, rows, mesh_h, tr)
    P = np.array(S.P); T = np.array(S.tris); nV = len(P)
    mv, fa = lumped_mass(S, box, mass, holder_kg)
    xy = pos if pos is not None else box["placement"]["xy"]; yaw = np.radians(box["placement"]["yaw_deg"] if yaw_deg is None else yaw_deg); zt = 0.0 if len(xy) < 3 else xy[2]
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); org = np.array([xy[0], xy[1], zt]); W = P @ Rz.T + org
    vb = [f"{prefix}_v{i}" for i in range(nV)]
    wb = "".join(f'<body name="{vb[i]}" pos="{W[i][0]:.6f} {W[i][1]:.6f} {W[i][2]:.6f}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>'
                 f'<inertial pos="0 0 0" mass="{mv[i]:.4e}" diaginertia="1e-10 1e-10 1e-10"/></body>\n' for i in range(nV))
    E, nu, damp, yld = (val(card[k]) for k in ("young", "poisson", "damping", "yield_bend")); fr = val(card["friction"]["board_table"])
    sref = os.environ.get("T016_SHEET_SOLREF") or card.get("contact_sheet", {}).get("solref", "0.003 1")      # sheet contact (card: contact_sheet.solref; env for tests)
    con = f'condim="3" friction="{fr:g}" solref="{sref}" solimp="0.9999 0.9999 0.001" solmix="1000" selfcollide="{selfcollide}"'
    # crease edges: vertex pairs inside one strip (stored for apply_creases; scaling needs the compiled edge list)
    strips = [sorted(s) for s in S.strips.values()]; pairs = set()
    for s_ in strips:
        ss_ = set(s_)
        for tri in S.tris:
            for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if e[0] in ss_ and e[1] in ss_: pairs.add(tuple(sorted(e)))
    pairs = sorted(pairs)
    # look: atlas + one outside skin
    asset = f'<material name="{prefix}_kraft" rgba="{real_box.KRAFT}" specular="0.05" shininess="0.05"/>\n'; skins = ""
    if textures:
        ap_ = atlas_path(box, mesh_h); uv = make_atlas(S, D, box, out=ap_); rel = tex_rel if tex_rel is not None else os.path.dirname(ATLAS)
        asset += f'<texture name="{prefix}_t_atlas" type="2d" file="{rel}/{os.path.basename(ap_)}"/><material name="{prefix}_m_atlas" texture="{prefix}_t_atlas" specular="0.05" shininess="0.05"/>\n'
        bones = "".join(f'<bone body="{vb[i]}" bindpos="{W[i][0]:.6f} {W[i][1]:.6f} {W[i][2]:.6f}" bindquat="1 0 0 0" vertid="{i}" vertweight="1"/>' for i in range(nV))
        skins = (f'<skin name="{prefix}_out" material="{prefix}_m_atlas" inflate="{t/2 + 0.0001:g}" vertex="{" ".join("%.6f %.6f %.6f" % tuple(p) for p in W)}" '
                 f'texcoord="{" ".join("%.5f %.5f" % tuple(q) for q in uv)}" face="{" ".join(f"{a} {b} {c}" for a, b, c in T)}">{bones}</skin>\n')
        # T017: the inside surface as a skin too (kraft, the same vertices, faces reversed, so it inflates inwards). Skins follow the vertex bodies, so
        # the sim's camera thread (camera_server.py: mj_kinematics only, no flex update) draws the whole box; the flex itself goes to the hidden group 3.
        skins += (f'<skin name="{prefix}_in" material="{prefix}_kraft" inflate="{t/2 + 0.0001:g}" vertex="{" ".join("%.6f %.6f %.6f" % tuple(p) for p in W)}" '
                  f'face="{" ".join(f"{a} {c} {b}" for a, b, c in T)}">{bones}</skin>\n')
    flex = (f'<flex name="{prefix}_sheet" dim="2" radius="{t/2:g}" group="{3 if textures else 0}" material="{prefix}_kraft" rgba="{real_box.KRAFT}" body="{" ".join(vb)}" '
            f'element="{" ".join(f"{a} {b} {c}" for a, b, c in T)}"><contact {con}/>'
            f'<elasticity young="{E:g}" poisson="{nu:g}" thickness="{t:g}" damping="{damp:g}" elastic2d="both" yield="0 {yld:g}"/></flex>\n')
    custom = (f'<numeric name="{prefix}_crease_pairs" data="{" ".join(f"{a} {b}" for a, b in pairs)}"/>'
              f'<numeric name="{prefix}_crease_factor" data="{alpha ** 3:.8g}"/>')
    # measuring grids in real_box.build's layout (rows from the crease / bottom to the free edge), for the bench tests and build_v3's name holder
    panels = panel_grids(S, D)
    info = dict(prefix=prefix, crease="sheet", mass_mode=mass, open_preset=open_preset or "photo", built_angles_deg={k: float(v) for k, v in D["angles"].items()}, nvert=nV, nelem=len(T),
                vertex_bodies=vb, total_mass_kg=float(mv.sum()), face_area_m2={k: float(v) for k, v in fa.items()}, panels={k: [[int(q) for q in row] for row in v] for k, v in panels.items()}, creases={"n_crease_edges": len(pairs), "alpha": alpha, "factor": alpha ** 3, "wc": wc, "rows": rows,
                "strips": {k: len(v) for k, v in S.strips.items()}}, orientation_check=dict(zip(("bad_edges", "boundary_edges"), check_orientation(S))),
                dims={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items()}, pose=dict(xy=[float(xy[0]), float(xy[1])], z=float(zt), yaw_deg=float(np.degrees(yaw))),
                card=os.path.abspath(card_json), box_json=os.path.abspath(box_json), rest_xyz=W.tolist(), panel_bodies={})
    return dict(asset=asset, worldbody=wb, deformable=flex + skins, equality="", contact="", custom=custom, info=info)


def apply_creases(m, prefix="rbox"):
    """multiply the flex_bending row of every crease edge (vertex pairs stored in the model) by alpha^3; returns the number of edges scaled.
    Idempotent per model: a model scaled once is marked in its numeric data."""
    import mujoco
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, prefix + "_crease_pairs")
    if pid < 0: return 0
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, prefix + "_crease_factor"); adr = m.numeric_adr[fid]; fac = float(m.numeric_data[adr])
    if fac < 0: return -1                                            # already applied
    pa = m.numeric_adr[pid]; data = m.numeric_data[pa:pa + m.numeric_size[pid]].astype(int).reshape(-1, 2); want = {tuple(x) for x in data}
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, prefix + "_sheet"); ed = m.flex_edge[m.flex_edgeadr[f]:m.flex_edgeadr[f] + m.flex_edgenum[f]]; n = 0
    for e, (a, b) in enumerate(ed):
        if (min(a, b), max(a, b)) in want: r = m.flex_bendingadr[f] + 17 * e; m.flex_bending[r:r + 17] *= fac; n += 1
    m.numeric_data[adr] = -fac; return n
