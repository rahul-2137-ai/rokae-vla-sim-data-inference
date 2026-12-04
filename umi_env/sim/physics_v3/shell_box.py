"""Shell-cardboard brown box (Tier F): one MuJoCo 2D flex meshed in the folded box shape.

Construction (T008 decision, see reports/T008-brown-box-shell.md):
- Floor, four walls and four flaps are ONE flex with shared vertices on every fold line, one material. A flex meshed folded
  keeps its folds as the rest shape (experiments/T008-box/logs/exp_fold_rest.log), so corners and creases need no joints.
  Flap angles and the box pose are build inputs.
- The flex is free in world coordinates (no pins). Pinning it to a free rigid body makes MuJoCo's flex stiffness solve
  ill-conditioned and 10x slower (experiments/T008-box/logs/bisect_cond.log), so the box has no rigid part that carries load.
- The old box body with its hinge walls/flaps stays in the model as a collision-free "name holder" (contype 8, conaffinity 0,
  1 g in total), tied to four floor vertices by connect constraints, only so that code which looks parts up by name
  (collect4/episode_v2.py) still resolves and can read the box pose. Its last body is a proxy, so flex contacts (geom id -1,
  i.e. the model's last geom in Python indexing) are attributed to the box.
- No flex self-collision: with it, a flap folded near its wall is pushed away by its own crease elements
  (experiments/T008-box/logs/exp_world_shell.log). So a flap can pass through a wall or another flap.
Collision bits: everything else (1,1); flex (1,1); name holder (8,0) -> the name holder never collides.
Material: params/cards/cardboard_*.json (T006). Contact: solref 0.003 1, solimp 0.9999 0.9999 0.001 (T006 finding 1), solmix 1000 so these win the mix while friction keeps
MuJoCo's default rule (the larger of the two surfaces), as for the hinge box."""
import json, re
import numpy as np

SIDES = {"+x": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), "-x": (np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])),
         "+y": (np.array([0, 1.0, 0]), np.array([-1.0, 0, 0])), "-y": (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]))}
CONTACT_SOLREF, CONTACT_SOLIMP = "0.003 1", "0.9999 0.9999 0.001"


def card_values(path):
    c = json.load(open(path)); g = lambda k: float(c[k]["value"])
    return dict(young=g("young"), poisson=g("poisson"), thickness=g("thickness"), damping=g("damping"), yield_bend=g("yield_bend"),
                areal_density=g("areal_density"), friction=float(c["friction"]["board_table"]["value"]))


def edge_nodes(half, flap_w, h):
    """node coordinates along one wall edge (-half..half): corners, the flap's two ends, uniform in between"""
    if flap_w is None or flap_w / 2 >= half - 1e-9:
        n = max(2, int(round(2 * half / h))); return np.linspace(-half, half, n + 1)
    n = max(2, int(round(flap_w / h))); return np.concatenate([[-half], np.linspace(-flap_w / 2, flap_w / 2, n + 1), [half]])


def mesh(geo, flap_angle_deg, h):
    """returns vertices (n,3) in the box frame, triangles (k,3), groups {name: vertex ids}, board area (m^2)"""
    hx, hy = geo["wall_mid_x"]["value"], geo["wall_mid_y"]["value"]; z0 = geo["wall_base_z"]["value"]; H = geo["wall_height"]["value"]
    flaps = {f["side"]: f for f in geo["flaps"]}
    V, T, groups, idx = [], [], {}, {}
    def vid(key, p):
        if key not in idx: idx[key] = len(V); V.append(np.asarray(p, float))
        return idx[key]
    nz = max(2, int(round(H / h))); zs = np.linspace(z0, z0 + H, nz + 1)
    order = ["+x", "+y", "-x", "-y"]                                 # walls counter-clockwise seen from above
    area = 0.0; widths = {}
    for side in order:
        out, tan = SIDES[side]; half_t = hy if side[1] == "x" else hx; half_n = hx if side[1] == "x" else hy
        f = flaps.get(side); mode = geo["shell_mesh"].get("flap_width_mode", "exact")
        s = edge_nodes(half_t, f["width"] if (f and mode == "exact") else None, h); wall_ids = []
        def wkey(i, k):                                              # corner nodes are shared between neighbouring walls
            p = out * half_n + tan * s[i]
            return ("w", round(p[0], 6), round(p[1], 6), k), np.array([p[0], p[1], zs[k]])
        for k in range(nz + 1):
            for i in range(len(s)): wall_ids.append(vid(*wkey(i, k)))
        for k in range(nz):
            for i in range(len(s) - 1):
                a, b, c, d_ = (vid(*wkey(i, k)), vid(*wkey(i + 1, k)), vid(*wkey(i + 1, k + 1)), vid(*wkey(i, k + 1)))
                T += [(a, b, c), (a, c, d_)]                        # counter-clockwise seen from outside
        groups[side.replace("+", "p").replace("-", "m") + "_wall"] = sorted(set(wall_ids)); area += 2 * half_t * H
        if f:
            ang = np.radians(flap_angle_deg[f["name"]]); nf = max(2, int(round(f["length"] / h))); ls = np.linspace(0, f["length"], nf + 1)
            dirv = np.cos(ang) * np.array([0, 0, 1.0]) + np.sin(ang) * out; fl = []
            rim = [i for i in range(len(s)) if abs(s[i]) <= f["width"] / 2 + 1e-9] if mode == "exact" else (list(range(1, len(s) - 1)) if mode == "one_element" else list(range(len(s))))
            fw = s[rim[-1]] - s[rim[0]]; widths[f["name"]] = float(fw)
            def fkey(i, r):
                if r == 0: return wkey(i, nz)
                p = out * half_n + tan * s[i] + np.array([0, 0, z0 + H]) + dirv * ls[r]; return ("f", side, i, r), p
            for r in range(nf + 1):
                for i in rim: fl.append(vid(*fkey(i, r)))
            for r in range(nf):
                for i in rim[:-1]:
                    a, b, c, d_ = (vid(*fkey(i, r)), vid(*fkey(i + 1, r)), vid(*fkey(i + 1, r + 1)), vid(*fkey(i, r + 1)))
                    T += [(a, b, c), (a, c, d_)]
            groups[f["name"]] = sorted(set(fl)); groups[f["name"] + "_tip"] = [vid(*fkey(i, nf)) for i in rim]
            groups[f["name"] + "_crease"] = [vid(*fkey(i, 0)) for i in rim]; area += fw * f["length"]
    V = np.array(V); groups["pinned"] = [i for i in range(len(V)) if abs(V[i, 2] - z0) < 1e-9]
    groups["rim"] = [i for i in range(len(V)) if abs(V[i, 2] - (z0 + H)) < 1e-9 and any(k[0] == "w" and idx[k] == i for k in idx)]
    return V, np.array(T), groups, area, widths


def ghost(sub, mass):
    """old hinge wall/flap bodies -> collision-free, near-massless, invisible"""
    sub = re.sub(r'(<geom type="mesh" mesh="dyn_[^>]*?)\s*/>', r'\1 rgba="1 1 1 0" />', sub)   # visual meshes cannot follow the shell: kept invisible (physics_v2/test_phys.py reads them)
    def g(mm):
        s = mm.group(0); s = re.sub(r'contype="\d+"', 'contype="8"', s); s = re.sub(r'conaffinity="\d+"', 'conaffinity="0"', s)
        s = re.sub(r'mass="[^"]*"', 'mass="%g"' % mass, s); return re.sub(r'rgba="[^"]*"', 'rgba="0.2 0.8 1 0"', s)
    return re.sub(r"<geom name=[^>]*/>", g, sub)


def add_floor(V, T, geo, h, z):
    """floor panel on the same edge nodes as the walls; returns V, T, floor vertex ids, corner vertex ids"""
    hx, hy = geo["wall_mid_x"]["value"], geo["wall_mid_y"]["value"]; V = list(V); T = [tuple(t) for t in T]
    key = {(round(p[0], 6), round(p[1], 6)): i for i, p in enumerate(V) if abs(p[2] - z) < 1e-9}
    def fid(x, y):
        k = (round(x, 6), round(y, 6))
        if k not in key: key[k] = len(V); V.append(np.array([x, y, z]))
        return key[k]
    xs, ys = edge_nodes(hx, None, h), edge_nodes(hy, None, h)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a, b, c, d_ = fid(xs[i], ys[j]), fid(xs[i + 1], ys[j]), fid(xs[i + 1], ys[j + 1]), fid(xs[i], ys[j + 1]); T += [(a, c, b), (a, d_, c)]
    corners = [fid(sx * hx, sy * hy) for sx in (-1, 1) for sy in (-1, 1)]
    return np.array(V), np.array(T), sorted(key.values()), corners


def shell_block(block, geo, card_path, flap_q, h=None, pose=None):
    """block: the physics_v2 XML of <body name="umi_brown_box">. flap_q: {flap joint name: q rad} (episode spec convention).
    pose: None (pose of the block) or (x, y, yaw_deg). Returns (name-holder body XML, flexcomp XML, equality XML, info)."""
    mat = card_values(card_path); geo = json.loads(json.dumps(geo)); h = h or geo["shell_mesh"]["element_size"]; name = geo["name"]; t = mat["thickness"]
    if geo["shell_mesh"].get("flap_width_mode", "exact") == "exact": pass
    top = geo["wall_base_z"]["value"] + geo["wall_height"]["value"]; geo["wall_base_z"]["value"] = t / 2; geo["wall_height"]["value"] = top - t / 2   # floor mid-surface at t/2: underside on the table
    ang = {f["name"]: f["rest_angle_deg"] + f["sign"] * np.degrees(float(flap_q.get(f["name"], 0.0))) for f in geo["flaps"]}
    V, T, groups, area, widths = mesh(geo, ang, h); groups.pop("pinned")
    V, T, floor_ids, corners = add_floor(V, T, geo, h, t / 2); groups["floor"] = floor_ids
    area += 4 * geo["wall_mid_x"]["value"] * geo["wall_mid_y"]["value"]; HOLDER = 0.001; mass = mat["areal_density"] * area - HOLDER
    mh = re.match(r'<body name="[^"]*" pos="([^"]*)" quat="([^"]*)">\s*<freejoint\s*/>', block); pos = [float(x) for x in mh.group(1).split()]; quat = [float(x) for x in mh.group(2).split()]
    if pose is not None:
        pos = [float(pose[0]), float(pose[1]), pos[2]]; a = np.radians(float(pose[2])) / 2; quat = [float(np.cos(a)), 0.0, 0.0, float(np.sin(a))]
    pq = 'pos="%.6f %.6f %.6f" quat="%.6f %.6f %.6f %.6f"' % (*pos, *quat)
    floor = re.search(rf'<geom name="{name}_w0"[^>]*/>', block).group(0)
    walls = "".join(ghost(mm.group(0), 1e-06) for mm in re.finditer(rf'<body name="{name}_wall\d".*?</body>.*?</body>', block, flags=re.S))
    y = f'yield="0 {mat["yield_bend"]:g}"' if mat["yield_bend"] > 0 else ""
    flex = f"""
    <flexcomp name="{name}_shell" type="direct" dim="2" radius="{t/2:g}" mass="{mass:.6g}" rgba="0.72 0.56 0.38 1" {pq}
              point="{' '.join('%.6f' % x for x in V.ravel())}"
              element="{' '.join(str(int(i)) for i in T.ravel())}">
      <contact condim="3" friction="{mat['friction']:g}" solref="{CONTACT_SOLREF}" solimp="{CONTACT_SOLIMP}" solmix="1000" selfcollide="none"/>
      <elasticity young="{mat['young']:g}" poisson="{mat['poisson']:g}" thickness="{t:g}" elastic2d="both" damping="{mat['damping']:g}" {y}/>
    </flexcomp>"""
    mv = re.search(r'<geom type="mesh" mesh="dyn_' + name + r'"[^>]*/>', block); vis = ghost(mv.group(0), 0) if mv else ""
    holder = f"""<body name="{name}" {pq}>
      <freejoint />
      {vis}
      {ghost(floor, HOLDER)}
      {walls}
      <body name="{name}_wallshell" pos="0 0 {top:g}">
        <joint name="{name}_wallshell" type="hinge" axis="0 0 1" stiffness="100" damping="1" armature="0.001"/>
        <geom name="{name}_shellproxy" type="sphere" size="0.0005" contype="8" conaffinity="0" mass="1e-06" rgba="0 0 0 0"/>
      </body>
    </body>"""
    eq = "".join(f'\n    <connect name="{name}_hold{k}" body1="{name}" body2="{name}_shell_{i}" anchor="{V[i][0]:.6f} {V[i][1]:.6f} {V[i][2]:.6f}" solref="0.004 1" solimp="{CONTACT_SOLIMP}"/>' for k, i in enumerate(corners))
    info = dict(shell=dict(nvert=int(len(V)), nelem=int(len(T)), element_size=h, board_area_m2=area, shell_mass_kg=mass, name_holder_mass_kg=HOLDER + 9e-06,
                           flap_angle_deg=ang, flap_width_m=widths, flap_width_mode=geo["shell_mesh"].get("flap_width_mode", "exact"), pose=dict(pos=pos, quat=quat), material=mat,
                           visual="flex rendered directly (plain colour); the old visual meshes cannot follow the deformation and are kept invisible on the name holder"),
                panels={k: [int(i) for i in v] for k, v in groups.items()})
    return holder, flex, eq, info
