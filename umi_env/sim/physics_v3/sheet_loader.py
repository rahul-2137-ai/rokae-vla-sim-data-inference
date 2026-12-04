"""Make every MuJoCo load of a one-sheet Tier F scene (real_sheet.py, --crease sheet) apply the crease softness (real_sheet.apply_creases).
MuJoCo's model file cannot hold per-edge bending, so the crease edges are stored in the scene as <custom><numeric> data and must be applied
after compiling. install() wraps mujoco.MjSpec.compile and mujoco.MjModel.from_xml_path / from_xml_string; models without the data are
untouched. Call it before loading, e.g. in experiments/T015-box/run_sim_sheet.py (teleop: the bridge's load_sim compiles through MjSpec)."""
import mujoco
import real_sheet

_installed = []


def install():
    if _installed: return
    oc, ox, os_ = mujoco.MjSpec.compile, mujoco.MjModel.from_xml_path, mujoco.MjModel.from_xml_string
    def compile_(self, *a, **k): m = oc(self, *a, **k); real_sheet.apply_creases(m); return m
    def from_path(*a, **k): m = ox(*a, **k); real_sheet.apply_creases(m); return m
    def from_string(*a, **k): m = os_(*a, **k); real_sheet.apply_creases(m); return m
    mujoco.MjSpec.compile = compile_; mujoco.MjModel.from_xml_path = staticmethod(from_path); mujoco.MjModel.from_xml_string = staticmethod(from_string); _installed.append(True)
