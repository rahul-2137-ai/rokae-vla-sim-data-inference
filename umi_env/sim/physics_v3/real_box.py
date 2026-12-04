"""The user's real brown box (tuck-top mailer) as shell cardboard with HINGE creases (T013).

Construction (see reports/T013-real-box-bench.md for the measurements behind each choice):
- Every mesh vertex is its own body in world coordinates (3 slide joints), with mass lumped from the measured face masses.
- Panels are raw MuJoCo flexes (deformable/flex, dim 2, elastic2d both, bending yield; material from the cardboard card):
    tray  = bottom + 4 walls, one continuous flex (glued box body: corners and bottom edges carry bending)
    lid, tuck flap, 2 dust flaps = one flex each
- crease="hinge": neighbouring panels SHARE the vertex bodies on their crease line. No bending is carried across two flexes, so the crease
  is a free hinge line. The crease law comes from a bar pair per crease: bar A (free body) rides on panel A, bar B hangs on A by a hinge
  joint on the crease line with stiffness, springyield (ideal plastic) and damping from the card, per metre of crease; both are tied
  to the panels by connect constraints. Moment plateau = stiffness x yield angle; spring-back = yield angle.
- crease="continuous": everything is ONE flex, creases bend like the flat board (the T008 behaviour; comparison only, cannot close:
  one flex has no self-contact).
- Contact bits (hinge mode): crease neighbours never collide; lid-dust flaps, tuck-tray, tuck-dust flaps do. The lid cannot collide with
  the tray flex (they share the back rim), so small spheres on the front and side rim vertices carry the lid there.
      world/others (1,1); tray (2, 1|8); lid (4, 1|16|32|64); tuck (8, 1|2|16|32); dust +x (16, 1|4|8); dust -x (32, 1|4|8); rim spheres (64, 0)
- Look: two one-sided skins per panel on the vertex bodies: outside = the face photo, inside = plain kraft; each inflated by t/2.
build(...) returns XML pieces (asset, worldbody, deformable, equality, contact) and an info dict with vertex groups."""
import json, os
import numpy as np

def find_params(here):
    """T017: params/ inside the repo (team repo: <repo>/params) or one level above it (this PC: Simulation/params); the first that exists"""
    for up in (3, 4):
        p = os.path.abspath(os.path.join(here, *[".."] * up, "params"))
        if os.path.isdir(p): return p
    return os.path.abspath(os.path.join(here, "..", "..", "..", "..", "params"))


HERE = os.path.dirname(os.path.abspath(__file__)); PARAMS = find_params(HERE)
BOX_JSON = os.path.join(PARAMS, "boxes", "real_brown_box.json"); CARD = os.path.join(PARAMS, "cards", "cardboard_real_brown_box_ASSUMED.json")
TEXDIR = os.path.join(HERE, "boxes", "real_brown_box")
CONTACT = 'condim="3" solref="0.003 1" solimp="0.9999 0.9999 0.001" solmix="1000" selfcollide="none"'      # T006 finding 1, T008 (solmix)
BITS = {"tray": (2, 1 | 8), "lid": (4, 1 | 16 | 32 | 64), "tuck": (8, 1 | 2 | 16 | 32), "dust_px": (16, 1 | 4 | 8), "dust_mx": (32, 1 | 4 | 8)}
KRAFT = "0.62 0.47 0.32 1"


def val(d): return d["value"]


class Mesh:
    """shared vertex table (keyed by rounded position) + per-panel grids"""
    def __init__(self): self.P = []; self.key = {}; self.panels = {}
    def vid(self, p):
        k = tuple(np.round(p, 6))
        if k not in self.key: self.key[k] = len(self.P); self.P.append(np.asarray(p, float))
        return self.key[k]
    def grid(self, name, face, fn, us, vs, flip=False):
        """panel = grid of fn(u, v) -> 3D point; flip reverses the triangle winding so that the stored winding always faces OUTSIDE"""
        ids = np.array([[self.vid(fn(u, v)) for u in us] for v in vs]); tris = []
        for j in range(len(vs) - 1):
            for i in range(len(us) - 1):
                a, b, c, d = ids[j, i], ids[j, i + 1], ids[j + 1, i + 1], ids[j + 1, i]
                tris += [(a, c, b), (a, d, c)] if flip else [(a, b, c), (a, c, d)]
        uv = {int(ids[j, i]): ((us[i] - us[0]) / (us[-1] - us[0]), (vs[j] - vs[0]) / (vs[-1] - vs[0])) for j in range(len(vs)) for i in range(len(us))}
        self.panels[name] = dict(face=face, ids=ids, tris=np.array(tris), uv=uv, us=np.asarray(us), vs=np.asarray(vs))


def geometry(box, angles=None, lid_raise=0.0):
    """mesh of the box in its own frame; angles = {"lid", "dust_flaps", "tuck"} in deg (default: the open angles of the json)"""
    t = val(box["board_thickness"]); L, B, H = (val(box["outer"][k]) for k in "LBH"); a, b = (L - t) / 2, (B - t) / 2; z0, zr = t / 2, H - 1.5 * t
    h = box["mesh"]["element_size"]; dm = box["mesh"]["side_margin"]; oa = box["open_angles_deg"]; ang = {k: val(oa[k]) for k in ("lid", "dust_flaps", "tuck")}; ang.update(angles or {})
    n = max(2, int(round((2 * a - 2 * dm) / h))); X = np.concatenate([[-a], np.linspace(-a + dm, a - dm, n + 1), [a]])
    Y = np.concatenate([[-b], np.linspace(-b + dm, b - dm, max(2, int(round((2 * b - 2 * dm) / h))) + 1), [b]]); Z = np.linspace(z0, zr, max(2, int(round((zr - z0) / h))) + 1); M = Mesh()
    # tray: winding faces outside (bottom: down)
    M.grid("bottom", "bottom", lambda u, v: (u, v, z0), X, Y, flip=True)
    M.grid("front", "front", lambda u, v: (u, -b, v), X, Z)
    M.grid("back", "back", lambda u, v: (u, b, v), X, Z, flip=True)
    M.grid("side_px", "side_px", lambda u, v: (a, u, v), Y, Z)
    M.grid("side_mx", "side_mx", lambda u, v: (-a, u, v), Y, Z, flip=True)
    # lid: hinged on the back rim; theta 0 = closed (pointing -y), 90 = upright
    th = np.radians(ang["lid"]); ld = np.array([0, -np.cos(th), np.sin(th)]); ln = np.array([0, np.sin(th), np.cos(th)]); Dl = 2 * b - t
    R = np.linspace(0, Dl, max(2, int(round(Dl / h))) + 1); c_l = np.array([0, b, zr + lid_raise])           # lid_raise: the lid fold lies one board thickness above the dust-flap folds (hinge creases only)
    M.grid("lid", "lid", lambda u, v: c_l + np.array([u, 0, 0]) + v * ld, X, R, flip=True)
    # tuck flap: on the lid's free edge, between the side margins; phi 0 = in the lid's plane, 90 = folded towards the inside
    ph = np.radians(ang["tuck"]); td = np.cos(ph) * ld - np.sin(ph) * ln; tk = box["tuck_flap"]; Dt = val(tk["depth"]); tap = val(tk["taper_each_side"]); Xt = X[1:-1]; half = Xt[-1]
    S = np.linspace(0, Dt, tk["rows"] + 1)
    M.grid("tuck", "tuck", lambda u, v: c_l + Dl * ld + np.array([u * (1 - (tap / half) * v / Dt), 0, 0]) + v * td, Xt, S, flip=True)
    # dust flaps: on the side rims; psi 0 = folded in (horizontal), 90 = upright
    # The fold line stops side_margin short of both corners (as the tuck does on the lid): a flap that shared the back corner with the
    # lid wedged its corner element against the lid's and levered the lid open (T013 log). Trapezoid: front and back edges tapered.
    ps = np.radians(ang["dust_flaps"]); df = box["dust_flaps"]; Dd = val(df["depth"]); tf, tb = val(df["taper_front"]), val(df["taper_back"]); Q = np.linspace(0, Dd, max(2, int(round(Dd / h))) + 1); Yd = Y[1:-1]
    for sgn, name in ((1, "dust_px"), (-1, "dust_mx")):
        dd = np.array([-sgn * np.cos(ps), 0, np.sin(ps)])
        def yflap(u, v): lo, hi = Yd[0] + tf * v / Dd, Yd[-1] - tb * v / Dd; return lo + (u - Yd[0]) / (Yd[-1] - Yd[0]) * (hi - lo)
        M.grid(name, name, lambda u, v, sgn=sgn, dd=dd: np.array([sgn * a, yflap(u, v), zr]) + v * dd, Yd, Q, flip=(sgn < 0))
        pn = M.panels[name]; pn["uv"] = {int(pn["ids"][j_, i_]): ((yflap(Yd[i_], Q[j_]) + b) / (2 * b), Q[j_] / Dd) for j_ in range(len(Q)) for i_ in range(len(Yd))}     # photo = the flap's bounding rectangle
    dims = dict(a=a, b=b, z0=z0, zr=zr, t=t, lid_depth=Dl, lid_raise=lid_raise, X=X, Y=Y, Z=Z, lid_dir=ld, lid_normal=ln, angles=ang)
    return M, dims


FLEX_OF = {"bottom": "tray", "front": "tray", "back": "tray", "side_px": "tray", "side_mx": "tray", "lid": "lid", "tuck": "tuck", "dust_px": "dust_px", "dust_mx": "dust_mx"}
# crease: (name, panel A (carrier), panel B (turning part), A's row next to the crease, B's row next to the crease) given as index functions on the panel grids
CREASES = {"lid": ("back", "lid"), "tuck": ("lid", "tuck"), "dust_px": ("side_px", "dust_px"), "dust_mx": ("side_mx", "dust_mx")}


def preset_angles(box, name):
    """open-angle preset from the box json: 'photo' -> None (the json's top-level values, T013), 'min' / 'max' -> {lid, dust_flaps, tuck} in deg"""
    if name in (None, "photo"): return None
    p = box["open_angles_deg"]["presets"][name]; return {k: float(p[k]) for k in ("lid", "dust_flaps", "tuck")}


def fit_lid_above_table(box, angles, lid_raise, gap=0.0005):
    """At large lid angles the lid (and the tuck on its free edge) would start inside the table: lower the lid angle in 0.5 deg steps until the
    lowest lid / tuck surface point is `gap` above the table (z = 0). Returns (angles, built lid angle)."""
    ang = dict(angles); t = val(box["board_thickness"])
    while True:
        M, D = geometry(box, ang, lid_raise); P = np.array(M.P); ids = np.concatenate([M.panels["lid"]["ids"].ravel(), M.panels["tuck"]["ids"].ravel()])
        if P[ids, 2].min() - t / 2 >= gap or ang["lid"] <= 90: return ang, ang["lid"]
        ang["lid"] -= 0.5


def crease_range(box, cname, ax, vB, built_deg):
    """joint range (rad, as 'lo hi') that keeps the crease angle within open_angles_deg.limits; sign from the rotation sense of the joint axis"""
    lim = box["open_angles_deg"]["limits"]["lid" if cname == "lid" else "dust_flaps"]; ax = np.asarray(ax, float); vB = np.asarray(vB, float)
    th = np.radians(built_deg)
    if cname == "lid": dopen = np.array([0, np.sin(th), np.cos(th)])
    else: sgn = 1 if cname == "dust_px" else -1; dopen = np.array([sgn * np.sin(th), 0, np.cos(th)])
    s = 1.0 if np.cross(ax, vB) @ dopen > 0 else -1.0; lo, hi = sorted((s * np.radians(lim["min"] - built_deg), s * np.radians(lim["max"] - built_deg)))
    # limit stiffness: MuJoCo's default joint limit (solref 0.02 1, solimp 0.9 0.95) let a 6 g flap overshoot its limit by 30 deg under a
    # 0.16 N.m push (T014 log); with these settings the overshoot is measured in experiments/T014-box-realtime/results/limits_test.json
    return f'range="{lo:.6f} {hi:.6f}" limited="true" solreflimit="0.004 1" solimplimit="0.99 0.999 0.001"'


BAR_KG = 0.0002                                                       # each crease bar body (2 per crease)


def face_masses(box, crease="hinge", holder_kg=0.0):
    """T017: weighed face masses with the parts the model adds elsewhere taken out, so the whole box stays at the weighed total:
    the robot scene's name holder (holder_kg) rides on the bottom; with hinge creases each crease's two bars (2 x 0.2 g) come out of its two faces."""
    f = dict(box["mass"]["faces"]); f["bottom"] -= holder_kg
    if crease == "hinge":
        for pa, pb in CREASES.values(): f[pa] -= BAR_KG; f[pb] -= BAR_KG
    return f


def lumped_mass(M, box, mode, crease="hinge", holder_kg=0.0):
    P = np.array(M.P); m = np.zeros(len(P)); faces = face_masses(box, crease, holder_kg); area = {}
    for name, p in M.panels.items():
        T = p["tris"]; A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) / 2; area[name] = float(A.sum())
    tot_area = sum(area.values())
    for name, p in M.panels.items():
        T = p["tris"]; A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) / 2
        rho = faces[name] / area[name] if mode == "faces" else (val(box["mass"]["total"]) - holder_kg - (2 * BAR_KG * len(CREASES) if crease == "hinge" else 0.0)) / tot_area
        for k in range(3): np.add.at(m, T[:, k], rho * A / 3)
    return m, area


def build(box_json=BOX_JSON, card_json=CARD, crease="hinge", mass="faces", pos=None, yaw_deg=None, angles=None, prefix="rbox", textures=True, tex_rel=None, rim_spheres=True, open_preset=None, mesh_h=None, holder_kg=0.0, **_):
    """open_preset: None/'photo' (T013) or 'min'/'max' (T014: angles from the json presets, lid kept above the table, crease joint limits)"""
    box = json.load(open(box_json)); card = json.load(open(card_json)); t0_ = val(box["board_thickness"]); lr = t0_ if crease == "hinge" else 0.0
    if mesh_h is not None: box["mesh"]["element_size"] = float(mesh_h)        # T014 ladder: coarser shell mesh (the card's Young's modulus is fitted per mesh size)
    built_lid = None; limits = open_preset not in (None, "photo")
    if limits: angles = dict(preset_angles(box, open_preset), **(angles or {})); angles, built_lid = fit_lid_above_table(box, angles, lr)
    M, D = geometry(box, angles, lid_raise=lr); P = np.array(M.P); t = D["t"]
    mv, area = lumped_mass(M, box, mass, crease, holder_kg)
    xy = pos if pos is not None else box["placement"]["xy"]; yaw = np.radians(box["placement"]["yaw_deg"] if yaw_deg is None else yaw_deg); zt = 0.0 if len(xy) < 3 else xy[2]
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); org = np.array([xy[0], xy[1], zt]); W = P @ Rz.T + org
    vb = [f"{prefix}_v{i}" for i in range(len(P))]
    # which vertices carry rim spheres: front and side rims (top row of those walls), except the two back corners (shared with the lid crease line)
    rim = set()
    if rim_spheres and crease == "hinge":
        for n_ in ("front", "side_px", "side_mx"): rim |= {int(i) for i in M.panels[n_]["ids"][-1]}
        rim -= {int(i) for i in M.panels["back"]["ids"][-1]}
    wb = ""
    for i, (p, m_) in enumerate(zip(W, mv)):
        g = f'<geom name="{prefix}_rim{i}" type="sphere" size="{t/2:g}" contype="64" conaffinity="0" mass="0" rgba="0 0 0 0" group="4" solref="0.003 1" solimp="0.9999 0.9999 0.001" solmix="1000"/>' if i in rim else ""
        wb += (f'<body name="{vb[i]}" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>'
               f'<inertial pos="0 0 0" mass="{m_:.4e}" diaginertia="1e-10 1e-10 1e-10"/>{g}</body>\n')
    E, nu, damp, yld = (val(card[k]) for k in ("young", "poisson", "damping", "yield_bend")); fr = val(card["friction"]["board_table"])
    el = f'<elasticity young="{E:g}" poisson="{nu:g}" thickness="{t:g}" damping="{damp:g}" elastic2d="both" yield="0 {yld:g}"/>'
    groups = {"hinge": {}, "continuous": {"all": list(M.panels)}}
    for n_, f_ in FLEX_OF.items(): groups["hinge"].setdefault(f_, []).append(n_)
    deform = ""; flexinfo = {}
    for fname, pans in groups[crease].items():
        ids = sorted({int(i) for n_ in pans for i in M.panels[n_]["ids"].ravel()}); loc = {g: k for k, g in enumerate(ids)}; tris = np.concatenate([M.panels[n_]["tris"] for n_ in pans])
        ct, ca = BITS[fname] if crease == "hinge" else (1, 1)
        deform += (f'<flex name="{prefix}_{fname}" dim="2" radius="{t/2:g}" group="3" rgba="{KRAFT}" body="{" ".join(vb[i] for i in ids)}" element="{" ".join(str(loc[int(i)]) for i in tris.ravel())}">'
                   f'<contact contype="{ct}" conaffinity="{ca}" friction="{fr:g}" {CONTACT}/>{el}</flex>\n')
        flexinfo[fname] = {"vertices": ids, "panels": pans}
    eq = ""; cz = card["crease"]; kpm, thy, dpm = val(cz["stiffness_per_m"]), val(cz["yield_angle"]), val(cz["damping_per_m"]); creases = {}
    if crease == "hinge":
        for cname, (pa, pb) in CREASES.items():
            A_, B_ = M.panels[pa]["ids"], M.panels[pb]["ids"]; line = [int(i) for i in B_[0]]; rowb = [int(i) for i in B_[1]]
            # panel A's row next to the crease: the row of A whose vertices are the line's (the last row for walls and for the lid's free edge), then one in
            ja = next((j for j in range(A_.shape[0]) if set(line) <= set(int(i) for i in A_[j])), None); shared = ja is not None
            if shared: jn = ja - 1 if ja > 0 else ja + 1; cols = [list(A_[ja]).index(i) for i in line]; rowa = [int(A_[jn][c]) for c in cols]; rima = []
            else:                                                     # lid: its fold line is raised above the back rim, so it has its own vertices; the bar carries rim, the row below, and the line
                ja = A_.shape[0] - 1; assert A_.shape[1] == len(line); rima = [int(i) for i in A_[ja]]; rowa = [int(i) for i in A_[ja - 1]]
            p0, p1 = W[line[0]], W[line[-1]]; mid = (p0 + p1) / 2; length = float(np.linalg.norm(p1 - p0)); ax = (p1 - p0) / length; st = [0, len(line) // 2, len(line) - 1]
            # bar A moves freely by 3 slides + 1 ball joint, not a free joint: collect4/episode_v2.py parks every free-jointed body that is
            # not the box or a shoe (T013 log 2026-11-30)
            ba, bb = f"{prefix}_bar_{cname}_a", f"{prefix}_bar_{cname}_b"
            rng = ""                                                  # --open min|max: the crease cannot turn into the outside of its own wall
            if limits and cname != "tuck": rng = " " + crease_range(box, cname, (P[line[-1]] - P[line[0]]), P[rowb].mean(0) - P[line].mean(0), D["angles"]["lid" if cname == "lid" else "dust_flaps"])
            wb += (f'<body name="{ba}" pos="{mid[0]:.6f} {mid[1]:.6f} {mid[2]:.6f}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><joint type="ball"/><inertial pos="0 0 0" mass="{BAR_KG:g}" diaginertia="2e-7 2e-7 2e-7"/>'
                   f'<body name="{bb}" pos="0 0 0"><joint name="{prefix}_crease_{cname}" type="hinge" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" stiffness="{kpm*length:.6g}" springyield="{thy:g}" damping="{dpm*length:.6g}" armature="1e-6"{rng}/>'
                   f'<inertial pos="0 0 0" mass="{BAR_KG:g}" diaginertia="2e-7 2e-7 2e-7"/></body></body>\n')
            def con(body, v, tag): r = W[v] - mid; return f'<connect name="{prefix}_{cname}_{tag}" body1="{body}" body2="{vb[v]}" anchor="{r[0]:.6f} {r[1]:.6f} {r[2]:.6f}" solref="0.002 1" solimp="0.9999 0.9999 0.001"/>\n'
            for k in ((st[0], st[2]) if shared else st): eq += con(ba, line[k], f"l{k}")
            if not shared:
                for k in st: eq += con(ba, rima[k], f"r{k}")
            for k in st: eq += con(ba, rowa[k], f"a{k}") + con(bb, rowb[k], f"b{k}")
            creases[cname] = {"joint": f"{prefix}_crease_{cname}", "length_m": length, "stiffness": kpm * length, "yield_angle": thy, "holding_moment_Nm": kpm * length * thy, "line": line, "row_b": rowb, "row_a": rowa, "carrier": pa, "part": pb}
    # look: one-sided skins, photo outside, kraft inside
    asset = f'<material name="{prefix}_kraft" rgba="{KRAFT}" specular="0.05" shininess="0.05"/>\n'; skins = ""
    tex = box["textures"]["faces"] if textures else {}; rel = tex_rel if tex_rel is not None else TEXDIR
    for f_ in sorted(set(tex.values())):
        tn = os.path.splitext(f_)[0]; asset += f'<texture name="{prefix}_t_{tn}" type="2d" file="{rel}/{tn}.png"/><material name="{prefix}_m_{tn}" texture="{prefix}_t_{tn}" specular="0.05" shininess="0.05"/>\n'
    for name, p in M.panels.items():
        ids = [int(i) for i in p["ids"].ravel()]; loc = {g: k for k, g in enumerate(ids)}; T = p["tris"]
        verts = " ".join("%.6f %.6f %.6f" % tuple(W[i]) for i in ids); bones = "".join(f'<bone body="{vb[i]}" bindpos="{W[i][0]:.6f} {W[i][1]:.6f} {W[i][2]:.6f}" bindquat="1 0 0 0" vertid="{loc[i]}" vertweight="1"/>' for i in ids)
        uv = " ".join("%.5f %.5f" % uvmap(name, *p["uv"][i]) for i in ids)
        out = " ".join(f"{loc[int(a)]} {loc[int(b)]} {loc[int(c)]}" for a, b, c in T); inn = " ".join(f"{loc[int(a)]} {loc[int(c)]} {loc[int(b)]}" for a, b, c in T)
        mat = f'{prefix}_m_{os.path.splitext(tex[name])[0]}' if name in tex else f"{prefix}_kraft"
        skins += f'<skin name="{prefix}_out_{name}" material="{mat}" inflate="{t/2:g}" vertex="{verts}" texcoord="{uv}" face="{out}">{bones}</skin>\n'
        skins += f'<skin name="{prefix}_in_{name}" material="{prefix}_kraft" inflate="{t/2:g}" vertex="{verts}" face="{inn}">{bones}</skin>\n'
    info = dict(prefix=prefix, crease=crease, mass_mode=mass, open_preset=open_preset or "photo", mesh_h=float(box["mesh"]["element_size"]), built_angles_deg={k: float(v) for k, v in D["angles"].items()}, nvert=len(P), vertex_bodies=vb, total_mass_kg=float(mv.sum() + (0.0016 if crease == "hinge" else 0.0)), face_area_m2=area,
                face_mass_kg={n_: float(box["mass"]["faces"][n_] if mass == "faces" else val(box["mass"]["total"]) * area[n_] / sum(area.values())) for n_ in M.panels}, creases=creases, flexes=flexinfo,
                panels={n_: [[int(i) for i in row] for row in p["ids"]] for n_, p in M.panels.items()}, dims={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.items()},
                pose=dict(xy=[float(xy[0]), float(xy[1])], z=float(zt), yaw_deg=float(np.degrees(yaw))), rim_sphere_vertices=sorted(rim), card=os.path.abspath(card_json), box_json=os.path.abspath(box_json),
                rest_xyz=W.tolist())
    return dict(asset=asset, worldbody=wb, deformable=deform + skins, equality=eq, info=info)


# texture orientation per face: (u, v) of the panel grid -> image (s, t). The photos are EXIF-rotated (make_textures applies the tag);
# MuJoCo puts v = 0 at the image top, so every face uses (u', 1 - v') of its upright mapping (checked in renders/).
def uvmap(name, u, v):
    up = {"front": (u, v), "back": (1 - u, v), "side_px": (u, v), "side_mx": (1 - u, v), "lid": (u, 1 - v), "tuck": (u, 1 - v), "bottom": (u, v), "dust_px": (u, v), "dust_mx": (1 - u, v)}[name]
    return (up[0], 1 - up[1])


def make_textures(box_json=BOX_JSON, size=1024):
    """downscaled PNG copies of the face photos (new files in physics_v3/boxes/real_brown_box)"""
    from PIL import Image, ImageOps
    box = json.load(open(box_json)); src = os.path.abspath(os.path.join(PARAMS, "..", box["textures"]["source_photos"])); os.makedirs(TEXDIR, exist_ok=True); out = []
    for f_ in sorted(set(box["textures"]["faces"].values())):
        p = os.path.join(TEXDIR, os.path.splitext(f_)[0] + ".png"); sp = os.path.join(src, f_); out.append(p)
        if os.path.exists(p) and (not os.path.exists(sp) or os.path.getmtime(p) >= os.path.getmtime(sp)): continue        # up to date (or photos not shipped, T017): do not rewrite
        im = ImageOps.exif_transpose(Image.open(sp)).convert("RGB"); w, h = im.size; s = size / max(w, h); im = im.resize((max(1, int(w * s)), max(1, int(h * s))))
        tmp = p + ".tmp.png"; im.save(tmp); os.replace(tmp, p)                               # atomic replace
    return out


if __name__ == "__main__":
    print("\n".join(make_textures())); r = build(); i = r["info"]
    print("vertices", i["nvert"], "total mass kg %.4f" % i["total_mass_kg"], "face masses g", {k: round(v * 1e3, 2) for k, v in i["face_mass_kg"].items()}); print({k: (round(v["length_m"], 4), round(v["holding_moment_Nm"], 4)) for k, v in i["creases"].items()})
