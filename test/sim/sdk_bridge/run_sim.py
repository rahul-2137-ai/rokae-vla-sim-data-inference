"""Run the MuJoCo simulation as a robot that robot_sdk programs can talk to.

    cd test/sim/sdk_bridge
    ../../../.venv/bin/python run_sim.py              # Nero arms in the shoe factory, with the MuJoCo viewer
    ../../../.venv/bin/python run_sim.py --headless   # no window
    ../../../.venv/bin/python run_sim.py --robot rokae            # ROKAE AR5 arms in the UMI table room, real box (segmented)
    ../../../.venv/bin/python run_sim.py --robot rokae --box shell   # ... the real box as one bendable cardboard shell
    ../../../.venv/bin/python run_sim.py --robot rokae --box old     # ... the earlier rigid box
    ../../../.venv/bin/python run_sim.py --robot rokae --mobile   # ... with a moving base and lift
(rokae_sim.sh in the project root runs the ROKAE version.)

Publishes rt/low_state, rt/gripper_state, rt/base_state; listens to rt/low_cmd, rt/gripper_cmd, rt/cmd_vel,
rt/control_height. Default network: DDS domain 1 on the loopback interface (only programs on this machine).
Camera stream (ZeroMQ, tcp://127.0.0.1:5555) at 640x480, 30 fps: head_cam, left_hand_cam, right_hand_cam;
with --robot rokae umi_head_cam (the UMI head camera) instead of head_cam
(view it with robot_sdk_python/example/cam_client.py).
"""
import argparse
import math
import os
import sys
import threading
import time

import mujoco

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk.robot_config import SIM_DOMAIN_ID, SIM_INTERFACE        # the same for every robot
from robot_sdk.camera import DEFAULT_HOST, DEFAULT_PORT, FPS, HEIGHT, WIDTH
from robot_sdk.core.channel import ChannelFactoryInitialize
from camera_server import CAMERAS_BY_ROBOT, CameraServer
import real_box
from sim_bridge import (BOX_TYPES, BOXES, DEFAULT_BOX, DEFAULT_BOX_TYPE, DEFAULT_LAYOUT, DEFAULT_SCENES, PHYSICS_V3,
                        ROKAE_LAYOUTS, ROKAE_MOBILE_SCENE, SEG_ROOT, TABLE_TOP, TABLE_WIDTH, TABLE_WIDTH_BUILT,
                        SimBridge, load_sim, rokae_box_scene)

ROBOT_TITLES = {"nero": "LinearBot + Nero arms (shoe factory)", "rokae": "LinearBot + ROKAE AR5 arms (UMI table room)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=ROBOTS, default="nero",
                    help="nero: Nero arms in the shoe factory (default); rokae: ROKAE AR5 arms in the UMI table room")
    ap.add_argument("--mobile", action="store_true",
                    help="rokae only: the version with a moving base and lift (default: base and lift fixed in place)")
    ap.add_argument("--scene", default=None, help="MuJoCo scene file (default: the robot's scene; overrides --box)")
    ap.add_argument("--layout", choices=list(ROKAE_LAYOUTS), default=DEFAULT_LAYOUT,
                    help="rokae only: where the objects start on the table. box_left (default): the box on the left, "
                         "lengthwise (long side pointing at the robot, lid on its outer side), both shoes together on the "
                         "right; original: the box at the back on the left, across the table, both shoes in front, right "
                         "of the middle; bimanual: the box lengthwise "
                         "at the back, the left shoe in front of it on the left, the right shoe in front of it on the "
                         "right, for both arms")
    rnd = ap.add_argument_group("random shoe starts (rokae only, off by default): with --randomize, at launch and at "
                                "every Backspace in the viewer, each "
                                "shoe starts within --shoe-jitter cm of its layout spot, turned as far as fits on the "
                                "table (up to --shoe-yaw degrees), and the two shoes are swapped half of the time (the "
                                "box stays)")
    rnd.add_argument("--randomize", action="store_true",
                     help="random shoe starts (default: the shoes always start exactly at their layout spots)")
    rnd.add_argument("--no-randomize", action="store_true", help=argparse.SUPPRESS)   # the default now; kept for old scripts
    rnd.add_argument("--shoe-jitter", type=float, default=3.0, help="cm, each way (default %(default)s)")
    rnd.add_argument("--shoe-yaw", type=float, default=180.0,
                     help="degrees, each way (default %(default)s = any direction; e.g. 20 = nearly as laid out)")
    rnd.add_argument("--no-swap", action="store_true", help="never swap the two shoes")
    rnd.add_argument("--seed", type=int, default=None, help="random seed: the same seed gives the same sequence of "
                                                           "tables (default: different every launch)")
    ap.add_argument("--box", choices=BOXES, default=DEFAULT_BOX,
                    help="rokae only, the box on the table (all: the real shoe box, 30.5 x 18 x 11.5 cm, 148 g, photo print, "
                         "except old). seg (default): rigid strips on fitted spring hinges, real time (umi_env/sim/physics_v3, "
                         "from sim_tests). shell: one bendable cardboard shell, flaps fold and spring back (real_box.py). "
                         "old: the earlier rigid box with its flaps folded down. seg and shell run integrator 'discrete' "
                         "without noslip; old runs implicitfast with noslip")
    ap.add_argument("--box-type", choices=BOX_TYPES, default=DEFAULT_BOX_TYPE,
                    help="--box seg: the box's open angles: min (new box, lid 80 deg, default) or max (worn box, lid 220 "
                         "deg, flaps flat: in the bimanual layout the back flap reaches past the table edge)")
    ap.add_argument("--box-mesh", type=float, default=real_box.MESH * 1000,
                    help="--box shell: mesh size in mm (default %(default)g; 20 = as tested in sim_tests, but ~5x slower "
                         "than real time while the box is touched: use with --time-scale 0.2)")
    ap.add_argument("--table-width", type=float, default=TABLE_WIDTH * 100,
                    help="rokae only: the table's size side to side in cm (default %(default)g; as built "
                         f"{TABLE_WIDTH_BUILT * 100:g}); it grows to both sides alike, front to back stays 62 cm")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="sim seconds per wall-clock second (default %(default)s). If the sim cannot keep up it runs as "
                         "fast as it can and prints the speed reached. Robot state and camera frames are stamped in sim time")
    ap.add_argument("--normal-grab", action="store_true",
                    help="viewer: MuJoCo's usual Ctrl+right-drag pull (default: on the real box the pull acts like a hand "
                         "holding the whole box; MuJoCo's own pull is too weak to move it)")
    ap.add_argument("--domain", type=int, default=SIM_DOMAIN_ID, help="DDS domain id (default %(default)s)")
    ap.add_argument("--interface", default=SIM_INTERFACE, help="network interface (default %(default)s)")
    ap.add_argument("--headless", action="store_true", help="run without the viewer window")
    ap.add_argument("--show-ui", action="store_true",
                    help="open the viewer with its option panels (default: only the simulation; "
                         "Tab / Shift+Tab show and hide the left / right panel at any time)")
    ap.add_argument("--state-hz", type=float, default=250.0, help="state publish rate (default %(default)s Hz)")
    ap.add_argument("--fast", action="store_true",
                    help="use the scene's default contact settings (~7x faster, less reliable grasping)")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = run until closed)")
    cam = ap.add_argument_group("camera stream")
    cam.add_argument("--no-cameras", action="store_true", help="do not stream the cameras")
    cam.add_argument("--cam-host", default=DEFAULT_HOST,
                     help="address to serve on (default %(default)s; 0.0.0.0 = reachable from other machines)")
    cam.add_argument("--cam-port", type=int, default=DEFAULT_PORT, help="default %(default)s")
    cam.add_argument("--cam-fps", type=float, default=FPS, help="default %(default)s")
    cam.add_argument("--cam-encoding", choices=("jpeg", "raw"), default="jpeg",
                     help="jpeg (~40 KB/frame, default) or raw RGB (900 KB/frame, lossless)")
    cam.add_argument("--cam-quality", type=int, default=90, help="JPEG quality 1-100 (default %(default)s)")
    cam.add_argument("--cam-shadows", action="store_true",
                     help="render live shadows in the camera images (about 2x slower; the factory's are baked in)")
    args = ap.parse_args()
    if args.mobile and args.robot != "rokae":
        ap.error("--mobile is for --robot rokae (the Nero scene always has a moving base)")
    if args.layout != DEFAULT_LAYOUT and args.robot != "rokae":
        ap.error("--layout is for --robot rokae")
    if args.box != DEFAULT_BOX and args.robot != "rokae":
        ap.error("--box is for --robot rokae")
    if args.time_scale <= 0:
        ap.error("--time-scale must be > 0")
    rc = load_robot_config(args.robot)
    box = args.box if args.robot == "rokae" else None
    if args.mobile and box == "seg":
        box = "old"                  # the segmented box is built for the fixed-base scene only (physics_v3)
        print("note: --mobile has no segmented-box scene; using the earlier box (--box shell also works with --mobile)")
    if args.robot == "rokae" and not args.mobile:
        scene = args.scene or rokae_box_scene(box, args.box_type)
    else:
        scene = args.scene or (ROKAE_MOBILE_SCENE if args.mobile else DEFAULT_SCENES[args.robot])
    time_scale = args.time_scale

    ChannelFactoryInitialize(args.domain, args.interface)
    print(f"loading {ROBOT_TITLES[args.robot]} ...", flush=True)
    m, d = load_sim(scene, robot=args.robot, layout=args.layout, box=box if box == "shell" else None,
                    box_mesh=args.box_mesh / 1000, table_width=args.table_width / 100)
    if args.fast:
        m.opt.noslip_iterations = 0; m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL; m.opt.impratio = 1
    bridge = SimBridge(m, d, rc)
    if args.robot == "rokae" and args.randomize and not args.no_randomize:
        bridge.randomize_shoes(jitter=args.shoe_jitter / 100, yaw=args.shoe_yaw, swap=not args.no_swap, seed=args.seed)
        bridge.reset()                                            # the first random table (the clock stays at 0)
    bridge.start_dds()
    every = max(1, round(1.0 / (args.state_hz * m.opt.timestep)))
    print(f"robot sim running: {ROBOT_TITLES[args.robot]} | robot_sdk config: robot_sdk.{rc.__name__.split('.')[-1]}")
    print(f"  DDS domain {args.domain} on '{args.interface}' | state at {1 / (every * m.opt.timestep):.0f} Hz")
    print(f"  publishes : {rc.TOPIC_LOW_STATE}, {rc.TOPIC_GRIPPER_STATE}, {rc.TOPIC_BASE_STATE}")
    if args.robot == "rokae":
        print(f"  layout    : {args.layout} - " + {
            "box_left": "the box on the left, lengthwise (lid on its outer side), both shoes on the right",
            "original": "the box at the back on the left, across the table, both shoes in front on the right",
            "bimanual": "the box lengthwise at the back, the left shoe in front of it on the left, the right shoe on "
                        "the right"}[args.layout])
        physics = (f"integrator {mujoco.mjtIntegrator(m.opt.integrator).name[6:].lower()}, "
                   f"noslip {m.opt.noslip_iterations}")
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0:
            seg = m.body(SEG_ROOT).id
            grams = (m.body_subtreemass[seg] + m.body_subtreemass[m.body("umi_brown_box").id]) * 1000
            print(f"  box       : the real shoe box, segmented ({args.box_type}: "
                  f"{'new box, lid 80 deg' if args.box_type == 'min' else 'worn box, lid 220 deg'}, {grams:.0f} g); "
                  f"{physics}")
        elif real_box.flex_id(m) >= 0:
            print(f"  box       : the real shoe box, bendable cardboard shell ({args.box_mesh:g} mm mesh, "
                  f"{m.flex_vertnum[real_box.flex_id(m)]} points, {m.body_mass[real_box.bodies(m)].sum() * 1000:.0f} g); "
                  f"{physics}")
        else:
            print(f"  box       : the earlier rigid box with hinged flaps; {physics}")
        top = m.geom(TABLE_TOP).size
        print(f"  table     : {top[0] * 200:.0f} x {top[1] * 200:.0f} cm (side to side x front to back; built "
              f"{TABLE_WIDTH_BUILT * 100:.0f} x {top[1] * 200:.0f})")
        print(f"  scene     : {os.path.relpath(scene)} | sim speed target {time_scale:g}x real time")
        if bridge.randomizer is not None:
            r = bridge.randomizer
            turn = "any direction" if r.yaw >= math.pi - 1e-9 else f"+-{math.degrees(r.yaw):g} deg"
            print(f"  shoes     : random start, +-{r.jitter * 100:g} cm, {turn}"
                  f"{', swapped half of the time' if r.swap else ', never swapped'}"
                  f" (seed {r.seed if r.seed is not None else 'random'}); Backspace in the viewer draws a new table")
            print(f"              now: {r.describe()}")
        else:
            print("  shoes     : always at their layout spots (--randomize for random starts)")
    if bridge.mobile:
        print(f"  listens to: {rc.TOPIC_LOW_CMD}, {rc.TOPIC_GRIPPER_CMD}, {rc.TOPIC_CMD_VEL}, {rc.TOPIC_CONTROL_HEIGHT}")
    else:
        print(f"  listens to: {rc.TOPIC_LOW_CMD}, {rc.TOPIC_GRIPPER_CMD} (base and lift are fixed in this scene: "
              f"{rc.TOPIC_CMD_VEL} and {rc.TOPIC_CONTROL_HEIGHT} are ignored; use --mobile to move them)")
    cams = None
    if not args.no_cameras:
        cams = CameraServer(m, host=args.cam_host, port=args.cam_port, fps=args.cam_fps,
                            encoding=args.cam_encoding, quality=args.cam_quality, shadows=args.cam_shadows,
                            cameras=CAMERAS_BY_ROBOT[args.robot])
        cams.start()
        print(f"  cameras   : {', '.join(rc.CAMERA_NAMES)} | {WIDTH}x{HEIGHT} {args.cam_encoding} "
              f"at {args.cam_fps:g} fps | zmq tcp://{args.cam_host}:{args.cam_port}")
    grab = None
    if not args.headless and not args.normal_grab and args.robot == "rokae":
        if PHYSICS_V3 not in sys.path:
            sys.path.insert(0, PHYSICS_V3)
        from grab import HandGrab                                   # Ctrl+right-drag on the box pulls like a hand
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0:
            grab = HandGrab(m)                                      # pieces rbox_*, name holder umi_brown_box
        elif real_box.flex_id(m) >= 0:
            grab = HandGrab(m, prefix=real_box.NAME, holder="")     # shell vertices umi_brown_box_<i>
        if grab is not None and not grab.box.size:
            grab = None
    if not args.headless:
        print("  viewer    : Backspace puts the robot and objects back at their start pose | "
              "Tab / Shift+Tab show the option panels"
              + (" | Ctrl+right-drag on the box pulls it like a hand" if grab is not None else ""))
    print("  Ctrl+C to stop", flush=True)

    def wait_for_camera():
        """slow motion: before a new camera capture slot begins, let the render thread take the previous capture
        (otherwise frames are dropped: the render thread runs in wall time)"""
        if cams is None or time_scale >= 1.0 or int(d.time * cams.fps + 1e-6) == cams._last_fid:
            return
        t0 = time.perf_counter()
        while cams._new.is_set() and time.perf_counter() - t0 < 1.0:
            time.sleep(0.0005)

    def loop(viewer):
        step, t_wall0, t_sim0, last_sync, last_warn = 0, time.perf_counter(), d.time, 0.0, 0.0
        rep_wall, rep_sim = time.perf_counter(), d.time                # for the achieved-speed report
        t_start_sim = d.time                     # for --duration (t_sim0 is re-based whenever the sim falls behind)
        t_start, last_cam_check = time.perf_counter(), time.perf_counter()
        while viewer is None or viewer.is_running():
            if grab is not None:
                grab.from_viewer(d, viewer.perturb)
            bridge.apply()
            mujoco.mj_step(m, d)
            if cams is not None:
                wait_for_camera()
                cams.maybe_capture(d)
            step += 1
            if step % every == 0:
                bridge.publish()
            now = time.perf_counter()
            if cams is not None and now - last_cam_check > 10 and now - t_start > 5:
                last_cam_check = now
                if cams.fps_sent() < 0.9 * args.cam_fps:
                    print(f"warning: cameras are streaming {cams.fps_sent():.1f} fps, below {args.cam_fps:g} "
                          "(GPU busy? check nvidia-smi)", flush=True)
            if viewer is not None and now - last_sync > 1 / 60:
                # state_only: a full sync also copies the model's render data every frame (30-50 ms for these scenes,
                # with physics blocked meanwhile); the model does not change after the viewer opens
                t_before = d.time
                viewer.sync(state_only=True); last_sync = now
                if d.time < t_before:
                    # the viewer's Reset (Backspace, Reset button or Load key) ran inside sync: it zeroes every joint,
                    # which puts the robot inside the table. Restore the start state instead; the clock keeps counting
                    bridge.reset(time=t_before)
                    if bridge.last_reset is not None:
                        print(f"viewer reset: robot back at its start pose; new table: {bridge.randomizer.describe()}",
                              flush=True)
                    else:
                        print("viewer reset: robot and objects are back at their start pose", flush=True)
            if args.duration and d.time - t_start_sim >= args.duration:
                break
            if time_scale != 1.0 and now - rep_wall >= 10.0:  # achieved speed over the last 10 s of wall time
                achieved = (d.time - rep_sim) / (now - rep_wall)
                if achieved < 0.95 * time_scale:
                    print(f"sim speed: {achieved:.3f}x real time (target {time_scale:g}x): running as fast as it can",
                          flush=True)
                rep_wall, rep_sim = now, d.time
            ahead = (d.time - t_sim0) - time_scale * (now - t_wall0)   # keep sim time at time_scale x wall-clock time
            if ahead > 0.5 * time_scale:                       # the clock jumped: re-base instead of sleeping it off
                t_wall0, t_sim0 = now, d.time
            elif ahead > 0:
                time.sleep(ahead / time_scale)
            elif ahead < -0.25 * time_scale:
                if now - last_warn > 10 and time_scale == 1.0:
                    print("warning: simulation is running slower than real time (try --fast or --headless)", flush=True)
                    last_warn = now
                t_wall0, t_sim0 = now, d.time

    viewer_threads = []
    try:
        if args.headless:
            loop(None)
        else:
            from mujoco import viewer as mj_viewer          # needs a display, so only imported when used
            before = set(threading.enumerate())
            with mj_viewer.launch_passive(m, d, show_left_ui=args.show_ui, show_right_ui=args.show_ui) as viewer:
                viewer_threads = [t for t in threading.enumerate() if t not in before]
                loop(viewer)
    except KeyboardInterrupt:
        pass
    finally:
        # closing the viewer only asks its thread to stop; wait until it has destroyed its window, otherwise
        # glfw's exit hook terminates GLFW underneath it and the process segfaults on exit
        for t in viewer_threads:
            t.join(timeout=5.0)
        if cams is not None:
            cams.stop()
    print("robot sim stopped")


if __name__ == "__main__":
    main()
