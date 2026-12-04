"""The real shoe box (box 1, a tuck-top mailer) as a bendable cardboard shell, for the ROKAE AR5 scene.

Ported from sim_tests/box_standalone/real_box_v2.py (MuJoCo 4.0.1), where it was tested alone: folding, spring-back,
bending, tip vs slide. Same geometry, measured face masses, material card and photo texture; changed for MuJoCo 4.1 and
for the robot scene:
  - `solmix` is gone from flex <contact> in 4.1. Without it the table's softer contact parameters get mixed in and the
    box creeps (it slid at 0.37 N instead of tipping at 0.95 N). `priority="1"` makes the box's own solref/solimp and
    friction rule its contacts, which gives the 4.0.1 results again (tip at 0.945 N on friction 1.0, slide at 0.687 N
    on 0.45).
  - With priority the box's friction is used on every contact, so it is set to 1.0: the table's value, which is what
    4.0.1 used (the larger of the two). The box's own 0.45 is still unmeasured.
  - Mesh: 40 mm by default instead of 20 mm. In the full robot scene the 20 mm shell costs ~11 ms per 2 ms step while
    it is touched (0.18x real time); 40 mm costs ~2 ms (about real time) and ~0.7 ms while it sleeps. 40 mm folds about
    20 % stiffer (dust flap 1.79 vs 1.46 N m, lid 3.03 vs 2.42 N m). Use mesh=0.02 for the tested accuracy.

The shell needs integrator="discrete" (flex elasticity is not integrated by implicit / implicitfast in 4.1), and that
integrator does not support noslip with a flex, so add_real_box() sets both for the whole scene.

Box frame: x along the 30.5 cm length, y across (the lid is hinged on the +y long wall), z up, the bottom on z = 0.
"""
import os
from collections import defaultdict, deque

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ATLAS = os.path.join(PROJECT, "umi_env", "sim", "real_box", "atlas_box1.png")   # make_atlas.py next to it builds it

NAME = "umi_brown_box"                    # must start with "umi_" (the attach prefix); the flex; its vertex bodies are umi_brown_box_<i>
L, B, H, T = 0.305, 0.180, 0.115, 0.0025  # outside size and board thickness, m (measured)
DUST_LEN, TUCK_DEPTH, TUCK_TIP = 0.080, 0.032, 0.275
OPEN = {"lid": 30.0, "dust_px": 15.0, "dust_mx": 15.0}   # deg, 0 = up, 90 = flat outwards; estimated from photos
FACE_G = {"bottom": 40, "front": 20, "back": 20, "side_px": 10, "side_mx": 10, "lid": 30, "tuck": 6, "dust_px": 6,
          "dust_mx": 6}                   # weighed per face (measurements.json), 148 g
MAT = dict(young=1.3927e9, poisson=0.25, damping=0.001, yield_bend=0.004)        # literature / assumed, see sim_tests
FRICTION = 1.0
MESH = 0.040                              # target element size, m
Z = np.array([0, 0, 1.0])

# texture atlas cells (x0, y0, w, h) in a 3072 px square; must match umi_env/sim/real_box/make_atlas.py
AW = 3072
CELLS = {"lid": (0, 0, 1830, 1080), "bottom": (0, 1080, 1830, 1080), "long": (0, 2160, 1830, 690),
         "tuck": (0, 2850, 1830, 192), "short": (1900, 0, 1080, 690), "dust": (1900, 690, 1080, 480)}
PANEL_CELL = {"bottom": "bottom", "front": "long", "back": "long", "side_px": "short", "side_mx": "short", "lid": "lid",
              "tuck": "tuck", "dust_px": "dust", "dust_mx": "dust"}


def _flap_dir(out, deg):
    a = np.radians(deg)
    return np.cos(a) * Z + np.sin(a) * out


def build_mesh(h=MESH):
    """(vertices, triangles, per-triangle texcoord ids, texcoords, panel of each triangle) in the box frame."""
    Lm, Bm = L - T, B - T                                   # mid-surface: outside size minus one thickness
    z0, zt = T / 2, H - T / 2
    n = lambda d: max(2, int(round(d / h)))
    nx, ny, nz, nd, nt = n(Lm), n(Bm), n(zt - z0), n(DUST_LEN), n(TUCK_DEPTH)
    xs, ys, zs = np.linspace(-Lm / 2, Lm / 2, nx + 1), np.linspace(-Bm / 2, Bm / 2, ny + 1), np.linspace(z0, zt, nz + 1)
    V, key, tri, etc, TC, tp = [], {}, [], [], [], []

    def vid(p):
        k = tuple(np.round(p, 7))
        if k not in key:
            key[k] = len(V)
            V.append(np.array(p, float))
        return key[k]

    def grid(P, name, uv):                # uv(fi, fj) -> (u, v) in 0..1 seen from outside (u right, v up)
        ids = np.array([[vid(P[i, j]) for j in range(P.shape[1])] for i in range(P.shape[0])])
        x0, y0, w, hh = CELLS[PANEL_CELL[name]]
        a, b = P.shape[0] - 1, P.shape[1] - 1
        tid = np.zeros(ids.shape, int)
        for i in range(a + 1):
            for j in range(b + 1):
                u, v = uv(i / a, j / b)
                tid[i, j] = len(TC)
                TC.append(((x0 + (1 - u) * w) / AW, (y0 + v * hh) / AW))   # flex textures are drawn turned 180 deg
        for i in range(a):
            for j in range(b):
                for q in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                    tri.append([ids[c] for c in q])
                    etc.append([tid[c] for c in q])
                    tp.append(name)

    X, Y = np.meshgrid(xs, ys, indexing="ij")
    grid(np.stack([X, Y, np.full_like(X, z0)], -1), "bottom", lambda u, v: (u, v))
    Xw, Zw = np.meshgrid(xs, zs, indexing="ij")
    grid(np.stack([Xw, np.full_like(Xw, -Bm / 2), Zw], -1), "front", lambda u, v: (u, v))
    grid(np.stack([Xw, np.full_like(Xw, Bm / 2), Zw], -1), "back", lambda u, v: (1 - u, v))
    Yw, Zs = np.meshgrid(ys, zs, indexing="ij")
    grid(np.stack([np.full_like(Yw, Lm / 2), Yw, Zs], -1), "side_px", lambda u, v: (u, v))
    grid(np.stack([np.full_like(Yw, -Lm / 2), Yw, Zs], -1), "side_mx", lambda u, v: (1 - u, v))
    dl = _flap_dir(np.array([0, 1.0, 0]), OPEN["lid"])
    grid(np.array([[np.array([x, Bm / 2, zt]) + s * dl for s in np.linspace(0, Bm, ny + 1)] for x in xs]), "lid",
         lambda u, v: (u, 1 - v))
    tip_half = (TUCK_TIP - T) / 2                           # the tuck flap narrows from the fold to its tip
    grid(np.array([[np.array([x * (1 + (tip_half / (Lm / 2) - 1) * u / TUCK_DEPTH), Bm / 2, zt]) + (Bm + u) * dl
                    for u in np.linspace(0, TUCK_DEPTH, nt + 1)] for x in xs]), "tuck", lambda u, v: (u, 1 - v))
    for name, sx in (("dust_px", 1.0), ("dust_mx", -1.0)):
        dd = _flap_dir(np.array([sx, 0, 0]), OPEN[name])
        grid(np.array([[np.array([sx * Lm / 2, y, zt]) + s * dd for s in np.linspace(0, DUST_LEN, nd + 1)] for y in ys]),
             name, (lambda u, v: (u, v)) if sx > 0 else (lambda u, v: (1 - u, v)))
    tri, etc = _orient(tri, etc)
    return np.array(V), tri, etc, np.array(TC), np.array(tp)


def _orient(tri, etc):
    """Consistent triangle orientation over the whole surface; texcoord ids are permuted with their vertices."""
    tri, etc, e2t = [list(t) for t in tri], [list(t) for t in etc], defaultdict(list)
    for k, t in enumerate(tri):
        for i in range(3):
            e2t[frozenset((t[i], t[(i + 1) % 3]))].append(k)
    done = [False] * len(tri)
    for s in range(len(tri)):
        if done[s]:
            continue
        done[s] = True
        q = deque([s])
        while q:
            k = q.popleft()
            t = tri[k]
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                for k2 in e2t[frozenset((a, b))]:
                    if k2 == k or done[k2]:
                        continue
                    t2 = tri[k2]
                    if any((t2[j], t2[(j + 1) % 3]) == (a, b) for j in range(3)):
                        tri[k2] = [t2[0], t2[2], t2[1]]
                        etc[k2] = [etc[k2][0], etc[k2][2], etc[k2][1]]
                    done[k2] = True
                    q.append(k2)
    return np.array(tri), np.array(etc)


def vertex_masses(V, tri, tp):
    """Each panel gets its weighed mass, spread over its triangles; a vertex gets a third of each triangle it is on."""
    A = np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1) / 2
    rho = {p: FACE_G[p] / 1000 / A[tp == p].sum() for p in FACE_G}
    vm = np.zeros(len(V))
    for k, t in enumerate(tri):
        vm[t] += rho[tp[k]] * A[k] / 3
    return vm


def box_spec(mesh=MESH, texture=True):
    """A spec holding only the box (flexcomp in its own frame), ready to attach."""
    V, tri, etc, TC, tp = build_mesh(mesh)
    vm = vertex_masses(V, tri, tp)
    asset = (f'<asset><texture name="{NAME[4:]}_tex" type="2d" file="{ATLAS}"/><material name="{NAME[4:]}_mat" '
             f'texture="{NAME[4:]}_tex" rgba="1 1 1 1" specular="0.15" shininess="0.2"/></asset>') if texture else ""
    xml = f"""<mujoco model="{NAME}">{asset}<worldbody>
  <flexcomp name="{NAME[4:]}" type="direct" dim="2" radius="{T / 2}" mass="{vm.sum():.6g}" rgba="0.72 0.56 0.38 1"
            point="{' '.join('%.6f' % x for x in V.ravel())}" element="{' '.join(str(int(i)) for i in tri.ravel())}">
    <contact priority="1" condim="3" friction="{FRICTION} 0.005 0.0001" solref="0.003 1" solimp="0.9999 0.9999 0.001"
             selfcollide="none"/>
    <elasticity young="{MAT['young']:g}" poisson="{MAT['poisson']}" thickness="{T}" elastic2d="both"
                damping="{MAT['damping']}" yield="0 {MAT['yield_bend']}"/>
  </flexcomp></worldbody></mujoco>"""
    s = mujoco.MjSpec.from_string(xml)       # names without "umi_": attach() adds it as the prefix
    if texture:
        f = s.flexes[0]
        f.texcoord, f.elemtexcoord, f.material = TC.ravel().tolist(), etc.ravel().tolist(), f"{NAME[4:]}_mat"
    for v in range(len(V)):
        s.body(f"{NAME[4:]}_{v}").mass = float(vm[v])
    return s


def add_real_box(spec, pos, yaw, mesh=MESH, texture=True):
    """Add the shell box to `spec` with its bottom centre at `pos` (world), turned by `yaw` (rad) about z, and switch
    the scene to what the shell needs (integrator discrete, no noslip). A body named NAME must not be in the spec."""
    frame = spec.worldbody.add_frame(pos=list(pos), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    spec.attach(box_spec(mesh, texture), frame=frame, prefix="umi_")
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.option.noslip_iterations = 0


def flex_id(m):
    """Index of the box's flex in the model, or -1 if the scene has the rigid box."""
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, NAME)


def points(m, d):
    """World positions of the box's vertices (n x 3); needs mj_flex (or a step / mj_forward) after moving qpos."""
    f = flex_id(m)
    a = m.flex_vertadr[f]
    return d.flexvert_xpos[a:a + m.flex_vertnum[f]]


def bodies(m):
    """Body ids of the box's vertices."""
    f = flex_id(m)
    a = m.flex_vertadr[f]
    return m.flex_vertbodyid[a:a + m.flex_vertnum[f]]
