"""Run the PICO VR teleop (normally started by data_collection_ws/tele_op.sh):

    python -m pico_teleop [--domain 1] [--interface lo] [--scale 1.0] [--buttons left_menu,right_trigger]

1. The robot moves to the start pose (config.INIT_POSE).
2. On the PICO, open the XRoboToolkit app and connect to this PC's IP (printed at start).
3. Stand facing forward with your hands in front of you, like the robot's grippers.
   Once: hold B, push both hands straight forward as far as you can, release: your full reach becomes the robot's.
4. Hold LEFT MENU and pull the RIGHT TRIGGER: teleop starts. Do it again: it stops and the arms go back to the start
   pose.
   The triggers close the grippers. Ctrl+C quits; the robot keeps holding its last command.
"""
import argparse
import json
import ctypes
import os
import shutil
import socket
import subprocess
import sys
import time

from robot_sdk import rokae_config
from robot_sdk.core.channel import ChannelFactoryInitialize
from pico_teleop import config as C
from pico_teleop.kinematics import ArmKinematics
from pico_teleop.robot import RobotIO
from pico_teleop.teleop import Teleop
from pico_teleop.xr import ComboToggle

ROBOT_STALE = 0.5           # s without robot state before warning


def pc_address():
    """This PC's IPv4 address on its default route: the one to type into the XRoboToolkit app."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))                 # picks the outgoing interface; no packet is sent
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _all_addresses():
    try:
        return subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []


def load_calibration(path):
    """The saved calibration (e.g. {"forward_scale": 1.3}), or {} if there is none."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_calibration(path, **values):
    data = load_calibration(path)
    data.update(values)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def _flush_c_stdout():
    sys.stdout.flush()
    try:
        ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):
        pass


def route_library_output(path):
    """Send what C libraries print to stdout (the XRoboToolkit SDK's connection messages, printed from its own
    threads at any time) to a log file; Python's output keeps going to the terminal. Returns the new sys.stdout."""
    _flush_c_stdout()
    terminal = os.dup(1)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        log = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    except OSError:
        log = os.open(os.devnull, os.O_WRONLY)
    os.dup2(log, 1)
    os.close(log)
    sys.stdout = os.fdopen(terminal, "w", buffering=1)
    return sys.stdout


def _combo_name(buttons):
    return " + ".join(b.replace("_", " ").upper() for b in buttons)


def banner(buttons):
    ip = pc_address()
    others = [a for a in _all_addresses() if a != ip and ":" not in a]
    lines = [
        "=" * 72,
        " PICO VR teleop - ROKAE AR5",
        " 1. Robot: moving to the start pose.",
        f" 2. PICO: open the XRoboToolkit app and connect to this PC:  {ip}",
    ]
    if others:
        lines.append(f"    (other addresses of this PC: {' '.join(others)} - use the one on the PICO's network)")
    lines += [
        " 3. Stand facing forward, hands in front of you like the robot's grippers.",
        f"    Once: calibrate your reach - hold {C.CALIBRATE_BUTTON}, push both hands forward as far as you can, release.",
        f" 4. Press {_combo_name(buttons)} together to start, and again to stop"
        + (" (the arms go back to the start pose)." if C.STOP_ACTION == "home" else "."),
    ]
    if any(b.endswith("_trigger") for b in buttons):
        lines.append("    (press the button first, then pull the trigger: the gripper does not move)")
    lines += [
        "    Triggers close the grippers.  Ctrl+C here quits (the robot holds its pose).",
        "=" * 72,
    ]
    return "\n".join(lines)


def _status(teleop, frame, robot_age, collector=None):
    b = frame.buttons if frame is not None else {}
    pico = "PICO ok" if teleop._stamp_time is not None and teleop.state != "waiting_for_pico" else "no PICO"
    keys = " ".join(name for name in teleop.combo.buttons if b.get(name)) or "-"
    trig = f"{frame.left_trigger:.2f} {frame.right_trigger:.2f}" if frame is not None else "- -"
    robot = "robot ok" if robot_age < ROBOT_STALE else "NO ROBOT STATE"
    data = f" | {collector.status()}" if collector is not None else ""
    return f"[{teleop.state}] {pico} | {robot} | pressed: {keys} | triggers {trig}{data}"


def ask_task_and_dataset(task=None, folder=None, ask=input, out=sys.stdout):
    """The task prompt and the dataset folder for --data: asked in the terminal unless given. A folder that is not
    a dataset yet becomes a new one; Enter makes a new output/<date_time>/. Returns (task, DatasetWriter)."""
    from pico_teleop.dataset import DatasetWriter, default_dataset_folder
    task = (task or "").strip().strip("\"'").strip()
    while not task:
        task = ask("Task prompt - what the robot does in these episodes "
                   "(e.g. pick up the shoe and place it inside the cardboard box):\n> ").strip().strip("\"'").strip()
    while not folder:
        answer = ask("Add the episodes to an existing dataset? Enter its folder (e.g. output/20261123_160512),\n"
                     "or press Enter for a new dataset:\n> ").strip().strip("\"'")
        if not answer:
            folder = default_dataset_folder()
        elif DatasetWriter.is_dataset(answer):
            folder = answer
        elif os.path.isdir(answer) and os.listdir(answer):
            print(f"{answer} is not a dataset (it has no meta/info.json) - enter another folder", file=out)
        elif os.path.exists(answer) and not os.path.isdir(answer):
            print(f"{answer} is a file, not a dataset folder - enter another folder", file=out)
        elif ask(f"{answer} has no dataset yet - start a new dataset there? [Y/n] ").strip().lower() in ("", "y", "yes"):
            folder = answer
    if os.path.exists(folder) and not DatasetWriter.is_dataset(folder) and \
            (not os.path.isdir(folder) or os.listdir(folder)):
        raise SystemExit(f"{folder} is not a dataset (no meta/info.json) and not empty - choose another folder")
    return task, DatasetWriter(folder)


def start_cameras(host, port, cameras=C.DATA_CAMERAS, timeout=5.0):
    """Connect to the robot's camera stream; returns (client, height, width, fps) once every camera has sent."""
    from robot_sdk.camera import FPS, CameraClient
    from pico_teleop.dataset import camera_fps
    cam = CameraClient(host, port, cameras=cameras)
    frames = cam.get_all(timeout=timeout)
    missing = [c for c in cameras if c not in frames]
    if missing:
        cam.close()
        raise SystemExit(f"no images from camera(s) {', '.join(missing)} on tcp://{host}:{port} within {timeout:g} s - "
                         "is the sim (./rokae_sim.sh) running with its cameras?")
    img, header = frames[cameras[0]]
    return cam, img.shape[0], img.shape[1], camera_fps(header, default=FPS)


def data_banner(writer, task, cameras, height, width, fps, new_dataset, buttons):
    where = "a new dataset" if new_dataset else \
        f"{writer.describe()} already; new episodes start at {writer.total_episodes}"
    return "\n".join([
        "-" * 72,
        f" DATA COLLECTION -> {writer.root}",
        f"    ({where})",
        f" task: \"{task}\"",
        f" cameras: {', '.join(cameras)}  {width}x{height} at {fps} fps",
        f" {_combo_name(buttons)}: start / stop the teleop, as usual",
        f" {C.DATA_RECORD_BUTTON} (right controller), while the teleop runs: START RECORDING an episode;"
        f" {C.DATA_RECORD_BUTTON} again: STOP RECORDING and save it",
        f" {C.DATA_DISCARD_BUTTON} while recording: throw the episode away.   Ctrl+C: quit (a recording episode is"
        " thrown away)",
        " Between episodes, put the objects back (Backspace in the sim window resets the scene).",
        "-" * 72,
    ])


def run_loop(robot, xr, teleop, rate=C.RATE, duration=None, out=sys.stdout, recorder=None, calibration_path=None,
             collector=None):
    """Read the PICO, step the teleop and send the commands at `rate` Hz, until Ctrl+C (or for `duration` s)."""
    dt = 1.0 / rate
    live = hasattr(out, "isatty") and out.isatty()
    t_start = next_t = time.monotonic()
    last_event, last_print, robot_lost = None, 0.0, False
    saved_calibrations = teleop.calibration_count
    while duration is None or time.monotonic() - t_start < duration:
        now = time.monotonic()
        frame = xr.read()
        if hasattr(robot, "base_height"):
            teleop.measured_height = robot.base_height()
        t_step = time.perf_counter()
        q, dq, grip = teleop.step(now, frame)
        step_ms = (time.perf_counter() - t_step) * 1e3
        robot.send(q, dq, grip)
        if teleop.base_used and hasattr(robot, "send_base"):
            robot.send_base(*teleop.base_cmd)          # keeps sending (zeros when the sticks rest): the base stops
        if teleop.lift_target is not None and hasattr(robot, "send_height"):
            robot.send_height(teleop.lift_target)
        age = robot.state_age()
        events = []
        if recorder is not None:
            events += [f"[record] {m}" for m in recorder.tick(now, frame, teleop, q, dq, grip, robot, step_ms)]
        if collector is not None:
            events += [f"[data] {m}" for m in collector.tick(now, frame, teleop, q, grip, robot)]
        if teleop.calibration_count != saved_calibrations and calibration_path:
            saved_calibrations = teleop.calibration_count
            save_calibration(calibration_path, forward_scale=round(teleop.forward_scale, 3))
            events.append(f"[calibration] forward scale {teleop.forward_scale:.2f} saved to {calibration_path}")
        if (teleop.state, teleop.message) != last_event:
            last_event = (teleop.state, teleop.message)
            events.append(f"[{teleop.state}] {teleop.message}")
        if (age > ROBOT_STALE) != robot_lost:
            robot_lost = age > ROBOT_STALE
            events.append("WARNING: no robot state - is the sim still running?" if robot_lost else "robot state back")
        for e in events:
            print(("\r\033[K" if live else "") + e, file=out, flush=True)
        if live and now - last_print > 0.2:
            last_print = now
            print("\r\033[K" + _status(teleop, frame, age, collector), end="", file=out, flush=True)
        next_t += dt
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -dt:                              # fell behind: do not try to catch up
            next_t = time.monotonic()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", type=int, default=rokae_config.SIM_DOMAIN_ID, help="DDS domain (default %(default)s)")
    ap.add_argument("--interface", default=rokae_config.SIM_INTERFACE, help="network interface (default %(default)s)")
    ap.add_argument("--scale", type=float, default=C.POS_SCALE,
                    help="gripper metres per metre of hand motion (default %(default)s)")
    ap.add_argument("--buttons", default=",".join(C.START_BUTTONS),
                    help="start/stop combo, comma separated (default %(default)s); also A, B, X, Y, "
                         "left_axis_click, right_axis_click, left_grip, right_grip, left_trigger, right_trigger")
    ap.add_argument("--scale-forward", type=float, default=None,
                    help="extra scale on forward hand motion (default: from the reach calibration in "
                         f"{C.CALIBRATION_FILE}, else 1.0)")
    ap.add_argument("--rate", type=float, default=C.RATE, help="control rate, Hz (default %(default)s)")
    ap.add_argument("--send-rate", type=float, default=C.SEND_RATE,
                    help="joint commands are sent this often (Hz), interpolated between the control ticks "
                         "(default %(default)s; 0 = off: each tick's command is sent once and held)")
    ap.add_argument("--record", nargs="?", const="", default=None, metavar="FOLDER",
                    help="record everything for debugging (default folder: debug_logs/<date_time>); "
                         "press A on the right controller to add a numbered marker")
    ap.add_argument("--sdk-log", default="logs/xrobotoolkit_sdk.log",
                    help="file for the XRoboToolkit SDK's own messages (default %(default)s)")
    data = ap.add_argument_group("dataset for VLA training (LeRobot v2.1)")
    data.add_argument("--data", action="store_true",
                      help="record episodes into a LeRobot v2.1 dataset: asks for the task prompt and the dataset "
                           f"folder (Enter = new {C.DATA_ROOT}/<date_time>/)")
    data.add_argument("--task", default=None, help="with --data: the task prompt (instead of asking)")
    data.add_argument("--dataset", default=None, metavar="FOLDER",
                      help="with --data: the dataset to add to, or a new folder to create (instead of asking)")
    data.add_argument("--cam-host", default="127.0.0.1", help="camera stream host (default %(default)s)")
    data.add_argument("--cam-port", type=int, default=5555, help="camera stream port (default %(default)s)")
    args = ap.parse_args(argv)
    buttons = tuple(b.strip() for b in args.buttons.split(",") if b.strip())
    try:
        ComboToggle(buttons)
    except ValueError as e:
        raise SystemExit(f"--buttons: {e}")
    if args.data and args.record is not None:
        raise SystemExit("--data and --record cannot be used together (both use the A button)")
    if (args.task or args.dataset) and not args.data:
        raise SystemExit("--task and --dataset go with --data")
    try:
        from pico_teleop.xr import XrSource
        import xrobotoolkit_sdk  # noqa: F401
    except ImportError:
        raise SystemExit("xrobotoolkit_sdk is not installed - start the teleop with ./tele_op.sh, which installs it")

    writer = task = None
    if args.data:
        from pico_teleop.dataset import DatasetError
        if shutil.which("ffmpeg") is None:
            raise SystemExit("--data needs ffmpeg (sudo apt install ffmpeg)")
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            raise SystemExit("--data needs pyarrow - start the teleop with ./tele_op.sh --data, which installs it")
        try:
            task, writer = ask_task_and_dataset(args.task, args.dataset)
            writer.lock()
        except (KeyboardInterrupt, EOFError):
            raise SystemExit("\ncancelled")
        except DatasetError as e:
            raise SystemExit(str(e))

    out = route_library_output(args.sdk_log)
    xr = XrSource()
    ChannelFactoryInitialize(args.domain, args.interface)
    robot = RobotIO(rokae_config, send_rate=args.send_rate)
    print(banner(buttons))
    print(f"waiting for the robot state on DDS domain {args.domain} / {args.interface} ...")
    try:
        q, grip = robot.wait_for_state()
    except TimeoutError as e:
        robot.close()
        xr.close()
        raise SystemExit(str(e))
    kin = ArmKinematics()
    collector = cam = None
    if writer is not None:                             # before the Teleop: its move to the start pose is timed
        from pico_teleop.dataset import DataCollector
        new_dataset = not writer.exists
        try:
            cam, height, width, fps = start_cameras(args.cam_host, args.cam_port)
            writer.prepare(C.DATA_CAMERAS, height, width, fps)
        except (SystemExit, DatasetError) as e:
            if cam is not None:
                cam.close()
            writer.close()
            robot.close()
            xr.close()
            raise SystemExit(str(e))
        collector = DataCollector(writer, task, cam, kin, fps, height, width)
        print(data_banner(writer, task, C.DATA_CAMERAS, height, width, fps, new_dataset, buttons))
    fwd = args.scale_forward if args.scale_forward is not None else \
        float(load_calibration(C.CALIBRATION_FILE).get("forward_scale", 1.0))
    print(f"forward scale {fwd:.2f}" + ("" if args.scale_forward is not None else
          f"  (hold {C.CALIBRATE_BUTTON} in 'ready' and push both hands forward as far as you can to calibrate it)"))
    teleop = Teleop(kin, q, grip, now=time.monotonic(), start_buttons=buttons, scale=args.scale,
                    forward_scale=fwd)
    recorder = None
    if args.record is not None:
        from pico_teleop.record import Recorder, default_folder
        folder = args.record or default_folder()
        recorder = Recorder(folder, meta={"robot": "rokae", "domain": args.domain, "interface": args.interface,
                                          "argv": sys.argv[1:]})
        print(f"RECORDING to {folder}/  (press A on the right controller to add a numbered marker)")
    try:
        run_loop(robot, xr, teleop, args.rate, out=out, recorder=recorder, calibration_path=C.CALIBRATION_FILE,
                 collector=collector)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if recorder is not None:
            recorder.close()
            print(f"recording saved: {recorder.folder}/  ->  analyse it: ./tele_op.sh --analyze {recorder.folder}")
        if collector is not None:
            if collector.saving:
                print("[data] waiting for the last episode to be saved ...")
            for m in collector.close():
                print(f"[data] {m}")
            cam.close()
            if writer.total_episodes:
                print(f"[data] dataset {writer.root}: {writer.describe()}")
                print(f"[data] to add more episodes: ./tele_op.sh --data, then enter {os.path.relpath(writer.root)}")
            else:
                print("[data] no episodes saved")
        robot.close()
        xr.close()
        _flush_c_stdout()
    print("teleop stopped - the robot holds its last command")


if __name__ == "__main__":
    main()
