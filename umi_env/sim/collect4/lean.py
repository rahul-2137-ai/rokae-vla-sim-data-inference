"""Physics-only copy of a baked scene: no textures, no visual-only meshes. Same bodies and joints (same qpos layout), so
trajectories simulated with it replay on the full scene. lean_xml(scene_path) -> path of <scene>_lean.xml (cached)."""
import os, re
def lean_xml(scene):
    out = scene.replace(".xml", "_lean.xml")
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(scene): return out
    s = open(scene).read()
    s = re.sub(r'<geom[^>]*type="mesh"[^>]*contype="0"[^>]*/>\s*', "", s)          # baked visual meshes (static room and task objects)
    s = re.sub(r'<geom[^>]*class="vis"[^>]*/>\s*', "", s)                           # robot visual shells (collisions use separate primitives)
    s = re.sub(r'<texture[^>]*/>\s*', "", s); s = re.sub(r'\s+texture="[^"]*"', "", s)
    used = set(re.findall(r'mesh="([^"]+)"', s))
    s = re.sub(r'<mesh name="([^"]+)"[^>]*/>\s*', lambda m_: m_.group(0) if m_.group(1) in used else "", s)
    open(out, "w").write(s); return out
if __name__ == "__main__":
    import sys, time, mujoco, resource
    t = time.time(); p = lean_xml(sys.argv[1]); m = mujoco.MjModel.from_xml_path(p)
    print(p, "load %.2f s" % (time.time() - t), "nq", m.nq, "ngeom", m.ngeom, "nmesh", m.nmesh, "ntex", m.ntex, "RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
