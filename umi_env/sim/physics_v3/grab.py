"""Hand-like mouse pull on the real brown box (T016 view_grab.py method, T017: also the segmented box). Viewer only: no model change.

MuJoCo's own mouse pull (mjv_applyPerturbForce) acts on the ONE selected body with
    force = stiffness * (mass of that body) * (point - mouse point)            stiffness = visual/map/stiffness (100 by default)
A sheet vertex weighs 0.002-0.3 g and a segmented-box strip 5-40 g, so the 148 g box barely moves.

HandGrab replaces it, while a box body is dragged, by a critically damped spring scaled by the WHOLE box's mass:
    F = gain * stiffness * M_box * (mouse point - grabbed point) - 2 * sqrt(gain * stiffness) * M_box * v_grabbed
- one-sheet box (flex vertex bodies): F is spread as pure forces over the vertices within `patch` (30 mm) of the grabbed vertex,
  weights (1 - (r / patch)^2)^2 normalised to 1; v_grabbed is the weighted mean vertex velocity;
- segmented box (rigid pieces on hinges): F acts at the grabbed point of the grabbed piece (force plus its moment about the piece's
  centre of mass); v_grabbed is that point's velocity. The hinges carry it to the rest of the box.
Everything is written to mjData.xfrc_applied of the box bodies (cleared when nothing is dragged). gain 3: 4.4 N at 100 mm offset.
Usage (once per physics step, after viewer.sync()):   grab = HandGrab(m); ...; grab.from_viewer(d, viewer.perturb)
"""
import numpy as np
import mujoco


class HandGrab:
    def __init__(self, m, prefix="rbox", holder="umi_brown_box", gain=3.0, patch=0.03):
        self.m, self.gain, self.patch = m, gain, patch
        names = [m.body(b).name for b in range(m.nbody)]
        self.box = np.array([b for b, n in enumerate(names) if n.startswith(prefix + "_") and m.body_mass[b] > 0], dtype=int)
        hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, holder)
        self.holder = hid
        self.M = float(m.body_mass[self.box].sum() + (m.body_subtreemass[hid] if hid >= 0 else 0.0))
        self.isbox = np.zeros(m.nbody, bool); self.isbox[self.box] = True
        if hid >= 0: self.isbox[hid] = True
        # flex vertex bodies (one-sheet box): every vertex body has 3 world-axis slide joints, no other DOF
        self.flex = np.zeros(m.nbody, bool)
        for f in range(m.nflex):
            vb = m.flex_vertbodyid[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]]
            self.flex[vb[self.isbox[vb]]] = True
        self.vert = np.array([b for b in self.box if self.flex[b]], dtype=int)
        self.vdof = np.array([m.body_dofadr[b] for b in self.vert], dtype=int)
        self.k = gain * float(m.vis.map.stiffness); self.active = False
        self._v6 = np.zeros(6)

    def clear(self, d):
        if self.active:
            d.xfrc_applied[self.box] = 0.0
            if self.holder >= 0: d.xfrc_applied[self.holder] = 0.0
        self.active = False

    def pull(self, d, body, point, ref):
        """pull the box at world `point` (on `body`) towards world `ref`; returns the force (3,)"""
        d.xfrc_applied[self.box] = 0.0
        if self.holder >= 0: d.xfrc_applied[self.holder] = 0.0
        self.active = True
        if self.flex[body]:
            r = np.linalg.norm(d.xpos[self.vert] - point, axis=1); w = np.clip(1 - (r / self.patch) ** 2, 0, None) ** 2
            if w.sum() <= 0: w = (self.vert == body).astype(float)
            w /= w.sum(); vel = np.stack([d.qvel[self.vdof + k] for k in range(3)], 1); v = (w[:, None] * vel).sum(0)
            F = self.k * self.M * (np.asarray(ref) - point) - 2 * np.sqrt(self.k) * self.M * v
            d.xfrc_applied[self.vert, :3] = w[:, None] * F; return F
        if body == self.holder: body = int(self.box[0])                  # the name holder rides on the bottom
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, body, self._v6, 0)
        v = self._v6[3:] + np.cross(self._v6[:3], np.asarray(point) - d.xipos[body])
        F = self.k * self.M * (np.asarray(ref) - point) - 2 * np.sqrt(self.k) * self.M * v
        d.xfrc_applied[body, :3] = F; d.xfrc_applied[body, 3:] = np.cross(np.asarray(point) - d.xipos[body], F); return F

    def from_viewer(self, d, pert):
        """call every physics step after viewer.sync(): replaces MuJoCo's one-body pull on a box body by the hand pull"""
        sel = int(pert.select)
        if sel <= 0 or not self.isbox[sel] or not (pert.active & mujoco.mjtPertBit.mjPERT_TRANSLATE):
            self.clear(d); return None
        point = d.xpos[sel] + d.xmat[sel].reshape(3, 3) @ np.asarray(pert.localpos)
        return self.pull(d, sel, point, np.array(pert.refselpos))
