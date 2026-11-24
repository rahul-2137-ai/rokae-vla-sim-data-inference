"""MuJoCo <-> robot_sdk bridge: applies SDK commands to the simulated robot and fills SDK state messages.

Arms and grippers: the model's position servos are turned into torque motors and the bridge applies, every physics step,
    tau = mode * (tau_ff + kp * (q_cmd - q) + kd * (dq_cmd - dq)),   clipped to the motor torque limit.
Until the first command arrives each joint holds its start pose with the model's original gains.
Base: cmd_vel is in the robot frame and is rotated into the sim's world-frame velocity actuators; it times out.
Lift: control_height sets the target of the lift's position servo.
Scenes whose base and lift are welded in place (the default ROKAE AR5 scene) ignore cmd_vel / control_height and
report the fixed pose in base_state.

Robots: 'nero' (AgileX Nero arms, shoe factory: native/scene.xml, constants robot_sdk.robot_config) and
'rokae' (ROKAE AR5 arms, UMI table room: umi_env/sim/physics_v2, constants robot_sdk.rokae_config).
"""
import copy
import math
import os
import threading

import mujoco
import numpy as np

from robot_sdk import robot_config as rc
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import (BaseState_, GripperCmd_, GripperState_, HeightCmd_, LowCmd_,
                                               LowState_, MotorState_)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SCENE = os.path.join(HERE, "..", "native", "scene.xml")                                # Nero arms, shoe factory
ROKAE_SCENE = os.path.join(PROJECT, "umi_env", "sim", "physics_v2", "build_fixed", "scene.xml")   # AR5, fixed base
ROKAE_MOBILE_SCENE = os.path.join(PROJECT, "umi_env", "sim", "physics_v2", "build", "scene.xml")  # AR5, base + lift
DEFAULT_SCENES = {"nero": SCENE, "rokae": ROKAE_SCENE}
LIFT_ZERO_Z = 0.526      # LinearBot: height of the lift body above the robot frame at lift = 0 (same in every scene)
# The 'home' keyframe mirrors the left arm's joint angles onto the right arm, which puts right_joint4 at -1.97 rad,
# outside its range [-1.01, 2.14]: the joint limit snaps it back and the right gripper hits the packing table.
# This right-arm pose (solved by IK) puts the right gripper exactly where the mirror image of the left one is,
# within all joint limits and without contact.
RIGHT_ARM_START = [-2.0444, 0.7444, -0.7606, 1.9703, -2.5133, 0.7002, 0.7507]
_ACTUATORS = [f"left_joint{k}" for k in range(1, 8)] + [f"right_joint{k}" for k in range(1, 8)] + ["left_gripper", "right_gripper"]


# NVIDIA's OpenGL driver draws a mesh with more than ~1M vertices about 30x slower. The baked factory mesh
# vis_props_3 has 1.05M, which made every 640x480 camera image (and every viewer frame) cost ~30 ms instead of ~3 ms.
# Visual-only meshes above this size are therefore split into pieces at load time (same look, no physics change).
MAX_MESH_VERTICES = 300_000
_split_cache = {}


def _split_plan(scene: str):
    """Per oversized visual mesh geom: its placement plus the vertex/face arrays of each piece (cached per file)."""
    key = (os.path.abspath(scene), os.path.getmtime(scene))
    if key in _split_cache:
        return _split_cache[key]
    m0 = mujoco.MjSpec.from_file(scene).compile()
    plan = []
    for g in range(m0.ngeom):
        mid = m0.geom_dataid[g]
        if (m0.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m0.geom_contype[g] or m0.geom_conaffinity[g]
                or m0.mesh_vertnum[mid] <= MAX_MESH_VERTICES):
            continue
        fa, fn = m0.mesh_faceadr[mid], m0.mesh_facenum[mid]
        data = {"vert": (m0.mesh_vert[m0.mesh_vertadr[mid]:][:m0.mesh_vertnum[mid]], m0.mesh_face[fa:fa + fn]),
                "texcoord": (m0.mesh_texcoord[m0.mesh_texcoordadr[mid]:][:m0.mesh_texcoordnum[mid]], m0.mesh_facetexcoord[fa:fa + fn]),
                "normal": (m0.mesh_normal[m0.mesh_normaladr[mid]:][:m0.mesh_normalnum[mid]], m0.mesh_facenormal[fa:fa + fn])}
        n = -(-int(m0.mesh_vertnum[mid]) // MAX_MESH_VERTICES)
        while True:                                       # enough pieces that each stays under the limit
            pieces = []
            for faces in np.array_split(np.arange(fn), n):
                piece = {}
                for kind, (values, face_idx) in data.items():
                    used, local = np.unique(face_idx[faces], return_inverse=True)
                    piece[kind] = (np.array(values[used]).ravel(), local.astype(np.int32).ravel())
                pieces.append(piece)
            if max(len(p["vert"][0]) // 3 for p in pieces) <= MAX_MESH_VERTICES:
                break
            n += 1
        plan.append({"geom": m0.geom(g).name, "mesh": m0.mesh(mid).name, "body": int(m0.geom_bodyid[g]),
                     "body_name": m0.body(m0.geom_bodyid[g]).name,
                     "pos": m0.geom_pos[g].copy(), "quat": m0.geom_quat[g].copy(), "pieces": pieces})
    _split_cache[key] = plan
    return plan


def _apply_split(spec, plan):
    for p in plan:
        g = spec.geom(p["geom"])
        material, rgba, group = g.material, list(g.rgba), g.group
        spec.delete(g)
        if not any(other.meshname == p["mesh"] for other in spec.geoms):
            spec.delete(spec.mesh(p["mesh"]))
        body = spec.worldbody if p["body"] == 0 else spec.body(p["body_name"])
        for k, piece in enumerate(p["pieces"]):
            name = f"{p['mesh']}_part{k}"
            spec.add_mesh(name=name, uservert=piece["vert"][0], userface=piece["vert"][1],
                          usertexcoord=piece["texcoord"][0], userfacetexcoord=piece["texcoord"][1],
                          usernormal=piece["normal"][0], userfacenormal=piece["normal"][1],
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(name=f"{p['geom']}_part{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                          material=material, rgba=rgba, group=group, contype=0, conaffinity=0, mass=0,
                          pos=p["pos"], quat=p["quat"])


def load_sim(scene: str = None, robot: str = "nero"):
    """Load a scene for the robot (default scene per robot) and reset it to the 'home' keyframe.

    nero : physics settings as in native/pack_bimanual.py; the right arm starts at RIGHT_ARM_START.
    rokae: physics settings come from the scene file. MuJoCo's sleeping is switched on and the loose objects are
           left to settle (and fall asleep) before this returns, with the clock then reset to 0.
    """
    if robot not in DEFAULT_SCENES:
        raise ValueError(f"unknown robot {robot!r}; choose one of: {', '.join(DEFAULT_SCENES)}")
    scene = scene or DEFAULT_SCENES[robot]
    spec = mujoco.MjSpec.from_file(scene)
    _apply_split(spec, _split_plan(scene))
    m = spec.compile()
    if robot == "rokae":
        return _prepare_rokae(m)
    m.opt.timestep = 0.002; m.opt.iterations = 50; m.opt.ls_iterations = 20
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10; m.opt.noslip_iterations = 4
    box = m.body("shoebox_001_base").id                 # empty shoebox ~0.25 kg, cardboard-on-ply friction
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == box and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_friction[g][0] = 1.0
    if m.body_mass[box] > 0:
        s = 0.25 / m.body_mass[box]; m.body_mass[box] *= s; m.body_inertia[box] *= s
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    for k, q in enumerate(RIGHT_ARM_START):
        name = f"right_joint{k + 1}"
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
        d.ctrl[m.actuator(name).id] = q
    mujoco.mj_forward(m, d)
    return m, d


def _prepare_rokae(m, settle_max=3.0):
    # The UMI room has 24 loose objects (18 are spare shoe/box variants parked metres away) resting in ~600 contacts,
    # which cost ~6 ms per 2 ms step: a third of real time. Asleep, an object costs nothing; it wakes on the step
    # something awake (a gripper, a pushed shoe) touches it. The flag must be set before any MjData is created.
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    never = sum(1 for t in range(m.ntree) if m.tree_sleep_policy[t] in (mujoco.mjtSleepPolicy.mjSLEEP_AUTO_NEVER,
                                                                         mujoco.mjtSleepPolicy.mjSLEEP_NEVER))
    while d.ntree_awake > never and d.time < settle_max:     # the arms (actuated) never sleep
        mujoco.mj_step(m, d)
    d.time = 0.0
    return m, d


def _has_joint(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0


class SimBridge:
    def __init__(self, m, d, cfg=rc):
        """cfg: the robot's constants module (robot_sdk.robot_config for Nero, robot_sdk.rokae_config for the AR5)."""
        self.m, self.d, self.cfg = m, d, cfg
        names = cfg.JOINT_NAMES + cfg.GRIPPER_JOINT_NAMES      # 16 motors: 14 arm joints, then 2 grippers
        self._qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        self._dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
        self._act = np.array([m.actuator(n).id for n in _ACTUATORS])
        self._tau_max = np.array(list(cfg.JOINT_TAU_MAX) + [cfg.GRIPPER_TAU_MAX] * cfg.NUM_GRIPPER, dtype=float)
        for a, tmax in zip(self._act, self._tau_max):           # position servo -> torque motor (ctrl = N*m)
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_gainprm[a][:] = 0; m.actuator_gainprm[a][0] = 1
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_biasprm[a][:] = 0
            m.actuator_ctrlrange[a] = (-tmax, tmax)
        # command arrays (mode, q, dq, tau, kp, kd) for the 16 motors; start by holding the current pose
        self._kp0 = np.array(list(cfg.JOINT_KP) + [cfg.GRIPPER_KP] * cfg.NUM_GRIPPER, dtype=float)
        self._kd0 = np.array(list(cfg.JOINT_KD) + [cfg.GRIPPER_KD] * cfg.NUM_GRIPPER, dtype=float)
        self._cmd = self._hold_current_pose()
        self._vel = None                                         # (vx, vy, wz, sim time received)
        self._lock = threading.Lock()
        self._pubs = None
        self._subs = []
        self._ignored_topics = set()
        self._height = None                                      # lift target (mobile scenes only)
        # base and lift: a scene may have them welded in place (no joints); then only their pose is reported
        self.mobile = all(_has_joint(m, k) for k in ("base_x", "base_y", "base_yaw", "lift"))
        if self.mobile:
            self._init_base_and_lift()
        else:
            self._robot_body, self._lift_body = m.body("robot").id, m.body("lift").id
        self._height0 = self._height
        self._start = copy.copy(d)                               # the start state, for reset()

    def _hold_current_pose(self):
        """Command arrays (mode, q, dq, tau, kp, kd) for the 16 motors that hold the current pose, default gains."""
        n = len(self._qadr)
        return dict(mode=np.ones(n), q=self.d.qpos[self._qadr].copy(), dq=np.zeros(n), tau=np.zeros(n),
                    kp=self._kp0.copy(), kd=self._kd0.copy())

    def reset(self, time=None):
        """Put the robot and every object back to the start state and hold the start pose, as at launch.

        Commands received before the reset are dropped (a client that keeps publishing takes over again).
        The clock is set to `time` (default: unchanged) rather than back to 0, so state ticks and camera frame ids
        keep counting up. Call it from the thread that steps the physics.
        """
        d = self.d
        t = d.time if time is None else time
        mujoco.mj_copyData(d, self.m, self._start)             # also restores which objects are asleep
        d.time = t
        with self._lock:
            self._cmd = self._hold_current_pose()
            self._vel = None
            self._height = self._height0
        self._mode = self._cmd["mode"]

    def _init_base_and_lift(self):
        m, d, cfg = self.m, self.d, self.cfg
        self._base = {k: m.joint(k).id for k in ("base_x", "base_y", "base_yaw")}
        self._base_q = {k: m.jnt_qposadr[j] for k, j in self._base.items()}
        self._base_v = {k: m.jnt_dofadr[j] for k, j in self._base.items()}
        self._base_act = [m.actuator(k).id for k in ("base_vx", "base_vy", "base_wz")]
        self._lift_q, self._lift_v = m.jnt_qposadr[m.joint("lift").id], m.jnt_dofadr[m.joint("lift").id]
        self._lift_act = m.actuator("lift").id
        self._height = float(d.ctrl[self._lift_act])            # keyframe target until control_height arrives
        # the lift's position servo carries the chest and arm bases (arm links have gravcomp), so without help it
        # sags load/kp (~6 mm); offset its target by that much so the commanded height is the height reached
        lift_body = m.body("lift").id
        load = sum(m.body_mass[b] * (1 - m.body_gravcomp[b]) for b in range(m.nbody) if self._below(b, lift_body))
        self._lift_ff = load * abs(m.opt.gravity[2]) / m.actuator_gainprm[self._lift_act][0]
        m.actuator_ctrlrange[self._lift_act][1] = cfg.HEIGHT_MAX + self._lift_ff

    # ---- commands (called from DDS threads or directly) ---------------------------------------------------------
    def on_low_cmd(self, msg: LowCmd_):
        self._store(msg.motor_cmd, slice(0, self.cfg.NUM_MOTOR))

    def on_gripper_cmd(self, msg: GripperCmd_):
        self._store(msg.motor_cmd, slice(self.cfg.NUM_MOTOR, self.cfg.NUM_MOTOR + self.cfg.NUM_GRIPPER))

    def _store(self, motor_cmds, sl):
        new = {k: np.array([getattr(c, k) for c in motor_cmds], dtype=float) for k in self._cmd}
        if not all(np.all(np.isfinite(v)) for v in new.values()):
            return
        new["mode"] = (new["mode"] != 0).astype(float)
        with self._lock:
            for k, v in new.items():
                self._cmd[k][sl] = v

    def on_cmd_vel(self, msg: Twist_):
        if not self.mobile:
            return self._ignore(self.cfg.TOPIC_CMD_VEL)
        v = (msg.linear.x, msg.linear.y, msg.angular.z)
        if all(math.isfinite(x) for x in v):
            with self._lock:
                self._vel = (*v, self.d.time)

    def on_height(self, msg: HeightCmd_):
        if not self.mobile:
            return self._ignore(self.cfg.TOPIC_CONTROL_HEIGHT)
        if math.isfinite(msg.height):
            with self._lock:
                self._height = min(max(float(msg.height), self.cfg.HEIGHT_MIN), self.cfg.HEIGHT_MAX)

    def _ignore(self, topic):
        with self._lock:
            first = topic not in self._ignored_topics
            self._ignored_topics.add(topic)
        if first:
            print(f"note: this simulation has its base and lift fixed in place, so {topic} is ignored "
                  "(start it with --mobile for a moving base and lift)", flush=True)

    # ---- every physics step --------------------------------------------------------------------------------------
    def apply(self):
        d = self.d
        with self._lock:
            c = {k: v.copy() for k, v in self._cmd.items()}
            vel, height = self._vel, self._height
        q, dq = d.qpos[self._qadr], d.qvel[self._dadr]
        tau = c["mode"] * (c["tau"] + c["kp"] * (c["q"] - q) + c["kd"] * (c["dq"] - dq))
        d.ctrl[self._act] = np.clip(tau, -self._tau_max, self._tau_max)
        self._mode = c["mode"]
        if self.mobile:
            self._apply_base_and_lift(vel, height)

    def _apply_base_and_lift(self, vel, height):
        d, cfg = self.d, self.cfg
        if vel is None or d.time - vel[3] > cfg.CMD_VEL_TIMEOUT:
            vx = vy = wz = 0.0
        else:
            vx, vy, wz = vel[:3]
            speed = math.hypot(vx, vy)
            if speed > cfg.MAX_LINEAR_SPEED:
                vx, vy = vx * cfg.MAX_LINEAR_SPEED / speed, vy * cfg.MAX_LINEAR_SPEED / speed
            wz = min(max(wz, -cfg.MAX_ANGULAR_SPEED), cfg.MAX_ANGULAR_SPEED)
        yaw = d.qpos[self._base_q["base_yaw"]]
        cy, sy = math.cos(yaw), math.sin(yaw)
        d.ctrl[self._base_act] = (cy * vx - sy * vy, sy * vx + cy * vy, wz)
        d.ctrl[self._lift_act] = height + self._lift_ff

    def _below(self, body, ancestor):
        while body != 0:
            if body == ancestor:
                return True
            body = self.m.body_parentid[body]
        return False

    # ---- state ---------------------------------------------------------------------------------------------------
    def _tick(self):
        return int(round(self.d.time * 1000))

    def _motor_states(self, idx):
        d = self.d
        mode = getattr(self, "_mode", self._cmd["mode"])
        return [MotorState_(mode=int(mode[i]), q=float(d.qpos[self._qadr[i]]), dq=float(d.qvel[self._dadr[i]]),
                            ddq=float(d.qacc[self._dadr[i]]), tau_est=float(d.actuator_force[self._act[i]]))
                for i in idx]

    def low_state(self) -> LowState_:
        return LowState_(tick=self._tick(), motor_state=self._motor_states(range(self.cfg.NUM_MOTOR)))

    def gripper_state(self) -> GripperState_:
        n, g = self.cfg.NUM_MOTOR, self.cfg.NUM_GRIPPER
        return GripperState_(tick=self._tick(), motor_state=self._motor_states(range(n, n + g)))

    def base_state(self) -> BaseState_:
        d = self.d
        if not self.mobile:                                      # welded in place: the fixed pose, no motion
            p, R = d.xpos[self._robot_body], d.xmat[self._robot_body]
            return BaseState_(tick=self._tick(), x=float(p[0]), y=float(p[1]), yaw=float(math.atan2(R[3], R[0])),
                              vx=0.0, vy=0.0, wz=0.0, height=float(self.m.body_pos[self._lift_body][2] - LIFT_ZERO_Z),
                              dheight=0.0)
        yaw = float(d.qpos[self._base_q["base_yaw"]])
        vxw, vyw = d.qvel[self._base_v["base_x"]], d.qvel[self._base_v["base_y"]]
        cy, sy = math.cos(yaw), math.sin(yaw)
        return BaseState_(tick=self._tick(), x=float(d.qpos[self._base_q["base_x"]]), y=float(d.qpos[self._base_q["base_y"]]),
                          yaw=yaw, vx=float(cy * vxw + sy * vyw), vy=float(-sy * vxw + cy * vyw),
                          wz=float(d.qvel[self._base_v["base_yaw"]]),
                          height=float(d.qpos[self._lift_q]), dheight=float(d.qvel[self._lift_v]))

    # ---- DDS -----------------------------------------------------------------------------------------------------
    def start_dds(self):
        """Subscribe to the command topics and create the state publishers (call ChannelFactoryInitialize first)."""
        from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
        rc = self.cfg
        for topic, typ, handler in ((rc.TOPIC_LOW_CMD, LowCmd_, self.on_low_cmd),
                                    (rc.TOPIC_GRIPPER_CMD, GripperCmd_, self.on_gripper_cmd),
                                    (rc.TOPIC_CMD_VEL, Twist_, self.on_cmd_vel),
                                    (rc.TOPIC_CONTROL_HEIGHT, HeightCmd_, self.on_height)):
            sub = ChannelSubscriber(topic, typ); sub.Init(handler); self._subs.append(sub)
        self._pubs = []
        for topic, typ, make in ((rc.TOPIC_LOW_STATE, LowState_, self.low_state),
                                 (rc.TOPIC_GRIPPER_STATE, GripperState_, self.gripper_state),
                                 (rc.TOPIC_BASE_STATE, BaseState_, self.base_state)):
            pub = ChannelPublisher(topic, typ); pub.Init(); self._pubs.append((pub, make))

    def publish(self):
        for pub, make in self._pubs:
            pub.Write(make())
