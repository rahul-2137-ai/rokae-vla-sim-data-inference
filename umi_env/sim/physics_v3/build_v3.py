"""physics_v3 scene builder: the physics_v2 fixed-base scene on integrator="discrete" with noslip 0, and the brown box
either as today's hinge-plate box (Tier T) or as a shell-cardboard box (Tier F, MuJoCo flex shell with bending yield).

  python build_v3.py --box hinge                       -> build_fixed/scene.xml
  python build_v3.py --box shell                       -> build_fixed_shell/scene.xml
  python build_v3.py --box hinge --tierT-card ../../../../params/cards/cardboard_tierT_brown_box.json --out build_fixed_tierT
  python build_v3.py --box shell --flap-angles '{"umi_brown_box_flap0": 1.2}' --out /tmp/x     (per-episode flap angles, rad, joint convention)

Reads physics_v2/build_fixed/scene.xml and never writes into physics_v2. Material values come from cards in params/.
Everything except the option line, the brown box and the home keyframe is copied unchanged."""
import argparse, json, os, re, sys
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "physics_v2", "build_fixed")
def find_params(here):
    """T017: params/ inside the repo (team repo: <repo>/params) or one level above it (this PC: Simulation/params); the first that exists"""
    for up in (3, 4):
        p = os.path.abspath(os.path.join(here, *[".."] * up, "params"))
        if os.path.isdir(p): return p
    return os.path.abspath(os.path.join(here, "..", "..", "..", "..", "params"))


PARAMS = find_params(HERE)


def relpaths(x, base):
    """T017: absolute file paths in the build record become paths relative to the build folder (no PC-specific paths in the repo)"""
    if isinstance(x, dict): return {k: relpaths(v, base) for k, v in x.items()}
    if isinstance(x, list): return [relpaths(v, base) for v in x]
    if isinstance(x, str) and os.path.isabs(x) and os.path.exists(x): return os.path.relpath(x, base)
    return x
SIDE_FILES = ["mjcf", "build_report.json", "reachdb.npz", "scene.json", "texrand_masks.npz"]
BOX = "umi_brown_box"


def set_option(s):
    m_ = re.search(r"<option[^>]*>", s); o = m_.group(0)
    o2 = o.replace('integrator="implicitfast"', 'integrator="discrete"').replace('noslip_iterations="4"', 'noslip_iterations="0"')
    assert 'integrator="discrete"' in o2 and 'noslip_iterations="0"' in o2 and 'timestep="0.002"' in o2, o2
    return s.replace(o, o2)


def box_block(s):
    a = s.index(f'<body name="{BOX}"'); depth = 0; i = a
    for m_ in re.finditer(r"<body\b|</body>", s[a:]):
        depth += 1 if m_.group(0) == "<body" else -1
        if depth == 0: return a, a + m_.end()
    raise ValueError("box body not closed")


def apply_tierT(block, card):
    """Hinge box with crease values from a Tier T card: card["joints"][joint name] = {stiffness, damping, frictionloss, springyield, springref}."""
    def joint(mm):
        j = mm.group(0); c = card["joints"].get(mm.group(1))
        if not c: return j
        for k in ("stiffness", "damping", "frictionloss", "springyield", "springref"):
            v = c.get(k, {}).get("value")
            if v is None: continue
            j = re.sub(rf'\s{k}="[^"]*"', "", j); j = re.sub(r"\s*/>$", f' {k}="{v:.6g}" />', j)
        return j
    return re.sub(rf'<joint name="({BOX}_(?:wall|flap)\d)"[^>]*/>', joint, block)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", choices=("hinge", "shell", "real_shell", "real_hinge", "real_seg"), default="hinge", help="real_shell: the user's real shoe box, Tier F (T013, real_box.py); real_hinge: the same box as Tier T (rigid panels on hinges, real_hinge.py); real_seg: Tier T with segmented long walls and lid (real_seg.py, T014)")
    ap.add_argument("--open", choices=("photo", "min", "max"), default="photo", help="real_shell / real_hinge: open-angle box type from the box json (photo = T013's estimate; min / max = the user's measured range, with crease limits)")
    ap.add_argument("--crease", choices=("hinge", "continuous", "sheet"), default="hinge", help="real_shell: creases as hinges (default), one continuous shell, or sheet = one continuous sheet with crease strips (T015, real_sheet.py; min/max use the T015 robot-scene placement)")
    ap.add_argument("--mass", choices=("faces", "uniform"), default="faces", help="real_shell: weighed mass per face (default) or the total spread evenly")
    ap.add_argument("--real-box-json", default=os.path.join(PARAMS, "boxes", "real_brown_box.json"), help="real_shell: geometry, masses, open angles, textures")
    ap.add_argument("--iterations", type=int, default=None, help="solver iterations (default: scene value; real_shell: 200, see reports/T013)")
    ap.add_argument("--out", default=None, help="output folder (default build_fixed or build_fixed_shell, next to this file)")
    ap.add_argument("--card", default=None, help="cardboard material card (shell box: cardboard_TEMPLATE.json; real_shell: cardboard_real_brown_box_ASSUMED.json)")
    ap.add_argument("--box-json", default=os.path.join(PARAMS, "boxes", "umi_brown_box.json"), help="box geometry")
    ap.add_argument("--flap-angles", default=None, help="JSON {flap joint name: angle rad} overriding the rest angles (shell box)")
    ap.add_argument("--tierT-card", default=None, help="hinge box: crease values from this card")
    ap.add_argument("--shoe", choices=("today", "tierT", "v1"), default="today", help="tierT: jointed per-part shoe from --shoe-card (T007); v1: shoe v1 (T025, shoe_v1.py), ID 59 size and masses from --shoe-card (default params/cards/shoe_ID59_v1.json), visual v4 scaled per axis")
    ap.add_argument("--shoe-visual", choices=("default", "v3", "v4"), default="default", help="visual mesh of the table shoes: default = asset (today's shoe) / v3 (Tier T); v4 = closed from inside (T012). Visual only")
    ap.add_argument("--shoe-card", default=None, help="default: params/cards/shoe_umi_sneaker_ASSUMED.json (tierT) / shoe_ID59_v1.json (v1)")
    ap.add_argument("--mesh", type=float, default=None, help="shell element size, m (default: from the box json)")
    ap.add_argument("--flap-width", choices=("exact", "one_element", "full"), default=None, help="shell: how flap ends meet the mesh (default: from the box json)")
    ap.add_argument("--box-pose", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW_DEG"), help="shell: box pose on the table (default: as in the scene)")
    a = ap.parse_args()
    if a.shoe_card is None: a.shoe_card = os.path.join(PARAMS, "cards", "shoe_ID59_v1.json" if a.shoe == "v1" else "shoe_umi_sneaker_ASSUMED.json")      # T025
    if a.card is None: a.card = os.path.join(PARAMS, "cards", {"real_shell": "cardboard_real_brown_box_ASSUMED.json", "real_hinge": "cardboard_tierT_real_brown_box.json", "real_seg": "cardboard_tierT_seg_real_brown_box.json"}.get(a.box, "cardboard_TEMPLATE.json"))
    out = a.out or os.path.join(HERE, ({"hinge": "build_fixed", "shell": "build_fixed_shell", "real_shell": "build_fixed_real_shell" + {"hinge": "", "continuous": "_continuous", "sheet": "_sheet"}[a.crease] + ("" if a.mass == "faces" else "_uniform"), "real_hinge": "build_fixed_real_hinge" + ("" if a.mass == "faces" else "_uniform"), "real_seg": "build_fixed_real_seg" + ("" if a.mass == "faces" else "_uniform")}[a.box]) + ("_h%g" % (a.mesh * 1e3) if a.box == "real_shell" and a.mesh else "") + ("" if a.open == "photo" or not a.box.startswith("real_") else "_" + a.open) + ("_shoeT" if a.shoe == "tierT" else "_shoev1" if a.shoe == "v1" else "") + ("_vis" + a.shoe_visual if a.shoe_visual != "default" else ""))
    out = os.path.abspath(out); os.makedirs(out, exist_ok=True)
    assert os.path.realpath(out) != os.path.realpath(V2) and "physics_v2" not in os.path.realpath(out)
    s = set_option(open(os.path.join(V2, "scene.xml")).read())
    for f in SIDE_FILES:                                                 # read-only side files: links, not copies
        dst = os.path.join(out, f)
        if not os.path.lexists(dst): os.symlink(os.path.relpath(os.path.join(V2, f), out), dst)
    if os.path.dirname(out) != HERE:                                     # outside physics_v3: relative asset paths must be made absolute
        s = re.sub(r'file="(\.\./[^"]*)"', lambda mm: 'file="%s"' % os.path.normpath(os.path.join(V2, mm.group(1))), s)
        s = re.sub(r'file="(mjcf/[^"]*)"', lambda mm: 'file="%s"' % os.path.normpath(os.path.join(V2, mm.group(1))), s)
    i0, i1 = box_block(s); block = s[i0:i1]; info = {"box": a.box, "source": os.path.realpath(os.path.join(V2, "scene.xml"))}
    if a.box == "hinge":
        if a.tierT_card: block = apply_tierT(block, json.load(open(a.tierT_card))); info["tierT_card"] = os.path.abspath(a.tierT_card)
        s = s[:i0] + block + s[i1:]
    elif a.box in ("real_shell", "real_hinge", "real_seg"):
        # The real box (five flexes on shared vertex bodies, crease bars, skins) replaces the old box. The old box body stays as a
        # collision-free name holder (bits 128/0, 1 g) tied to four bottom corners, so that code which looks the box up by name still works.
        import real_box, shell_box
        mh = re.match(r'<body name="[^"]*" pos="([^"]*)" quat="([^"]*)">', block); pos = [float(x) for x in mh.group(1).split()]; quat = [float(x) for x in mh.group(2).split()]
        yaw = float(np.degrees(2 * np.arctan2(quat[3], quat[0])))
        if a.box_pose is not None: pos[0], pos[1], yaw = a.box_pose
        elif a.box in ("real_shell", "real_hinge", "real_seg") and a.open in ("min", "max"):      # T015 placement (T017: every real box): both box types clear of the robot at the home pose
            pl = json.load(open(a.real_box_json))["placement"]["robot_scene_t015"]; pos[0], pos[1], yaw = pl["xy"][0], pl["xy"][1], pl["yaw_deg"]; info["placed_t015"] = True      # the name holder's keyframe pose must follow (else its connects drag the box back to the old pose)
        ang = json.loads(a.flap_angles) if a.flap_angles else None      # real_shell: {"lid": deg, "dust_flaps": deg, "tuck": deg}
        if a.box == "real_hinge": import real_hinge
        if a.box == "real_seg": import real_seg
        if a.box == "real_shell" and a.crease == "sheet": import real_sheet
        extra = {"mesh_h": a.mesh} if a.box == "real_shell" and a.mesh else {}
        h2 = np.radians(yaw) / 2; pq = 'pos="%.6f %.6f %.6f" quat="%.6f 0 0 %.6f"' % (pos[0], pos[1], pos[2], np.cos(h2), np.sin(h2)); cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        g128 = lambda x: shell_box.ghost(x, 1e-06).replace('contype="8"', 'contype="128"')
        floor = re.search(rf'<geom name="{BOX}_w0"[^>]*/>', block).group(0); walls = "".join(g128(mm.group(0)) for mm in re.finditer(rf'<body name="{BOX}_wall\d".*?</body>.*?</body>', block, flags=re.S))
        mv = re.search(r'<geom type="mesh" mesh="dyn_' + BOX + r'"[^>]*/>', block); vis = shell_box.ghost(mv.group(0), 0) if mv else ""      # old visual mesh, invisible (physics_v2/test_phys.py reads it)
        floor128 = shell_box.ghost(floor, 0.001).replace('contype="8"', 'contype="128"')      # (outside the f-string: Python 3.11)
        holder = (f'<body name="{BOX}" {pq}>\n      <freejoint />\n      {vis}\n      {floor128}\n      {walls}\n'
                  f'      <body name="{BOX}_wallshell" pos="0 0 0.1"><joint name="{BOX}_wallshell" type="hinge" axis="0 0 1" stiffness="100" damping="1" armature="0.001"/>'
                  f'<geom name="{BOX}_shellproxy" type="sphere" size="0.0005" contype="128" conaffinity="0" mass="1e-06" rgba="0 0 0 0"/></body>\n    </body>')
        holder_kg = sum(float(x) for x in re.findall(r'\bmass="([^"]+)"', holder)); extra["holder_kg"] = holder_kg; info["holder_kg"] = holder_kg      # T017: taken off the box's bottom, so box + holder = weighed total
        r = {"real_hinge": lambda *x, **k: real_hinge.build(*x, **k), "real_seg": lambda *x, **k: real_seg.build(*x, **k), "real_shell": (lambda *x, **k: real_sheet.build(*x, **k)) if a.crease == "sheet" else real_box.build}[a.box](a.real_box_json, a.card, crease=a.crease, mass=a.mass, **extra, pos=(pos[0], pos[1], pos[2]), yaw_deg=yaw, angles=ang, open_preset=a.open, tex_rel=os.path.relpath(real_box.TEXDIR, out)); real_box.make_textures(a.real_box_json); ri = r["info"]
        bot = np.array(ri["panels"]["bottom"]); W = np.array(ri["rest_xyz"]); eq = r["equality"]
        for k, i in enumerate((bot[0, 0], bot[0, -1], bot[-1, 0], bot[-1, -1])):
            d_ = W[i] - np.array(pos); loc = (cy * d_[0] + sy * d_[1], -sy * d_[0] + cy * d_[1], d_[2])
            eq += f'<connect name="{BOX}_hold{k}" body1="{BOX}" body2="{ri["vertex_bodies"][i]}" anchor="{loc[0]:.6f} {loc[1]:.6f} {loc[2]:.6f}" solref="0.004 1" solimp="0.9999 0.9999 0.001"/>\n'
        s = s[:i0] + s[i1:]
        k = s.index("</asset>"); s = s[:k] + r["asset"] + "  " + s[k:]
        k = s.index("</worldbody>"); s = s[:k] + r["worldbody"] + "    " + holder + "\n  " + s[k:]
        k = s.index("</equality>"); s = s[:k] + eq + "  " + s[k:]
        if r.get("contact"): k = s.index("</contact>"); s = s[:k] + r["contact"] + "  " + s[k:]
        k = s.index("</worldbody>") + len("</worldbody>"); s = s[:k] + "\n  <deformable>\n" + r["deformable"] + "  </deformable>" + s[k:]
        if r.get("tendon"):                                              # T017 segmented box: optional strip coupling springs
            k = s.index("</tendon>") if "</tendon>" in s else -1
            if k >= 0: s = s[:k] + r["tendon"] + "  " + s[k:]
            else: k = s.index("</equality>") + len("</equality>"); s = s[:k] + "\n  <tendon>\n" + r["tendon"] + "  </tendon>" + s[k:]
        if r.get("custom"): k = s.rindex("</mujoco>"); s = s[:k] + "  <custom>" + r["custom"] + "</custom>\n" + s[k:]      # T015 sheet: crease edges for real_sheet.apply_creases
        info.update(real_box={kk: vv for kk, vv in ri.items() if kk not in ("rest_xyz", "vertex_bodies", "panels", "creases", "flexes")}, panels=ri["panels"], creases=ri["creases"], vertex_bodies=ri["vertex_bodies"], rest_xyz=ri["rest_xyz"], card=os.path.abspath(a.card))
        if "<size" not in s: s = s.replace("<option", '<size memory="2G"/>\n  <option', 1)
        if a.iterations is None and a.box == "real_shell": a.iterations = 400 if a.crease == "sheet" else 200      # T017 R2: the one-sheet box's push test had 1459 solver warnings at 200, 0 at 400 (real time 0.221x -> 0.215x)
    else:
        import shell_box
        geo = json.load(open(a.box_json)); ang = json.loads(a.flap_angles) if a.flap_angles else {}
        geo["shell_mesh"].update({k: v for k, v in (("element_size", a.mesh), ("flap_width_mode", a.flap_width)) if v})
        holder, flex, eq, binfo = shell_box.shell_block(block, geo, a.card, ang, None, a.box_pose)
        s = s[:i0] + s[i1:]                                               # flex + name holder go last in the worldbody: the proxy geom must be the model's last geom
        k = s.index("</worldbody>"); s = s[:k] + flex + "\n    " + holder + "\n  " + s[k:]
        k = s.index("</equality>"); s = s[:k] + eq.lstrip("\n") + "\n  " + s[k:]
        info.update(binfo); info["card"] = os.path.abspath(a.card)
        if "<size" not in s: s = s.replace("<option", '<size memory="1G"/>\n  <option', 1)
    if a.iterations is not None:
        o = re.search(r"<option[^>]*>", s).group(0); o2 = re.sub(r' iterations="\d+"', ' iterations="%d"' % a.iterations, o, count=1) if ' iterations="' in o else o.replace("<option", '<option iterations="%d"' % a.iterations, 1); s = s.replace(o, o2); info["iterations"] = a.iterations
    if a.shoe in ("tierT", "v1"):
        import shoe_tierT, shoe_v1                                          # T025: v1 = shoe_v1.py (scaled per axis and weighed from its card)
        card = json.load(open(a.shoe_card)); info["shoe_card"] = os.path.abspath(a.shoe_card); info["shoes"] = {}; rel = os.path.relpath(os.path.join(HERE, "shoes"), out)
        def span(s, shoe):
            j0 = s.index(f'<body name="{shoe}"'); depth = 0
            for m_ in re.finditer(r"<body\b|</body>", s[j0:]):
                depth += 1 if m_.group(0) == "<body" else -1
                if depth == 0: return j0, j0 + m_.end()
        for shoe in card["model"]["applies_to"]:
            j0, j1 = span(s, shoe)
            if a.shoe == "v1":
                s, blk = shoe_v1.scale_shoe(s, s[j0:j1], shoe, card); j0, j1 = span(s, shoe)
                new, extra, excl, sinfo = shoe_v1.tierT_block(blk, s, card, shoe, rel, visual="v4" if a.shoe_visual == "default" else a.shoe_visual); s = s[:j0] + new + s[j1:]
            else: new, extra, excl, sinfo = shoe_tierT.tierT_block(s[j0:j1], s, card, shoe, rel, visual="v3" if a.shoe_visual == "default" else a.shoe_visual); s = s[:j0] + new + s[j1:]
            k = s.index("</contact>"); s = s[:k] + excl.lstrip("\n") + "\n  " + s[k:]
            k = s.index("</asset>"); s = s[:k] + extra.lstrip("\n") + "\n  " + s[k:]; info["shoes"][shoe] = sinfo
    if a.shoe == "today" and a.shoe_visual != "default":                # today's shoe with a repaired visual: swap the mesh file only
        rel = os.path.relpath(os.path.join(HERE, "shoes"), out); info["shoe_visual"] = a.shoe_visual
        for side in ("L", "R"):
            s, n = re.subn(rf'<mesh name="dyn_umi_sneaker_{side}" file="[^"]*"', f'<mesh name="dyn_umi_sneaker_{side}" file="{rel}/dyn_umi_sneaker_{side}_{a.shoe_visual}.obj"', s); assert n == 1
    # home keyframe by joint name (the flex adds joints, so the qpos layout changes)
    m0 = mujoco.MjModel.from_xml_path(os.path.join(V2, "scene.xml")); q0 = m0.key_qpos[m0.key("home").id]; c0 = m0.key_ctrl[m0.key("home").id]
    nokey = re.sub(r"<keyframe>.*?</keyframe>", "", s, flags=re.S); p = os.path.join(out, "scene.xml"); open(p, "w").write(nokey)
    m = mujoco.MjModel.from_xml_path(p); q = m.qpos0.copy()
    for j in range(m0.njnt):                                              # unnamed joints (free joints) are matched through their body's name
        name = m0.joint(j).name; bname = m0.body(m0.jnt_bodyid[j]).name
        if name: jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        else:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname); jid = int(m.body_jntadr[bid]) if bid >= 0 else -1
        if jid < 0 or m.jnt_type[jid] != m0.jnt_type[j]: continue
        if a.box in ("shell", "real_shell", "real_hinge", "real_seg") and (a.box_pose is not None or info.get("placed_t015")) and bname == BOX: continue      # the name holder starts at the requested pose
        n = {0: 7, 1: 4, 2: 1, 3: 1}[int(m0.jnt_type[j])]; q[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + n] = q0[m0.jnt_qposadr[j]:m0.jnt_qposadr[j] + n]
    key = '<keyframe>\n    <key name="home" qpos="%s" ctrl="%s"/>\n  </keyframe>' % (" ".join("%.6f" % v for v in q), " ".join("%.6f" % v for v in c0))
    s = re.sub(r"<keyframe>.*?</keyframe>", lambda _: key, s, flags=re.S); open(p, "w").write(s)
    m = mujoco.MjModel.from_xml_path(p)
    info.update(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nbody=int(m.nbody), ngeom=int(m.ngeom), nflexvert=int(m.nflexvert), timestep=float(m.opt.timestep),
                integrator=mujoco.mjtIntegrator(m.opt.integrator).name, noslip=int(m.opt.noslip_iterations), box_subtree_mass_kg=float(m.body_subtreemass[m.body(BOX).id]))
    json.dump(relpaths(info, out), open(os.path.join(out, "v3_build.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("panels", "creases", "vertex_bodies", "rest_xyz", "real_box")}, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
