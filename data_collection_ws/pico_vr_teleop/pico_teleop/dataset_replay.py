"""Replay a recorded dataset (./tele_op.sh --data) on the robot: the recorded commands of every episode, in order.

    ./replay.sh --path output/20261123_175545                          every episode, on the sim (DDS domain 1, lo)
    ./replay.sh --path output/20261123_175545 --episodes 0,2-4         only these episodes
    ./replay.sh --path output/20261123_175545 --wait                   Enter before each episode (reset the scene first)
    ./replay.sh --path output/20261123_175545 --speed 0.5              at half speed

For each episode the arms first move smoothly (3 s or more) from where they are to the episode's first command; then
the recorded commands (`action`: 14 arm joints + 2 grippers, 30 per second) are sent at their recorded times,
interpolated to the 100 Hz control rate with a continuous speed (as the teleop sends them). The base and the lift are
driven only if the episode commanded them (the --mobile sim). Between episodes the robot holds for --pause seconds.

The objects in the scene are not reset by the replay: press Backspace in the sim window between episodes (during the
pause, or with --wait before pressing Enter); the next episode then starts from wherever the reset put the robot. After each episode the terminal shows how closely the robot followed the joints
recorded in the dataset. Ctrl+C stops; the robot holds its last command.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from pico_teleop import config as C

ARM_NAMES = [f"{s}_joint{k}" for s in ("left", "right") for k in range(1, 8)]
GRIPPER_NAMES = ["left_gripper", "right_gripper"]
LIFT_MOVES = 0.02             # m: an episode whose lift height changes more than this commanded the lift
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data_collection_ws


def parse_episodes(spec, total):
    """'0,2-4' -> [0, 2, 3, 4] (None = all). Raises ValueError for numbers outside 0..total-1."""
    if not spec:
        return list(range(total))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b) if b else int(a)
        if lo > hi or lo < 0 or hi >= total:
            raise ValueError(f"episode(s) {part} not in this dataset (it has episodes 0 to {total - 1})")
        out += [k for k in range(lo, hi + 1) if k not in out]
    return out


def find_dataset(path):
    """The dataset folder: as given, else relative to data_collection_ws. Raises ValueError if there is none."""
    for p in (path, os.path.join(WS, path)):
        if os.path.isfile(os.path.join(p, "meta", "info.json")):
            return os.path.abspath(p)
    raise ValueError(f"{path} is not a dataset (no meta/info.json) - give the folder ./tele_op.sh --data recorded, "
                     "e.g. output/20261123_175545")


class Dataset:
    """The episodes of a LeRobot v2.1 dataset recorded by ./tele_op.sh --data (read-only)."""

    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "meta", "info.json")) as f:
            self.info = json.load(f)
        with open(os.path.join(root, "meta", "episodes.jsonl")) as f:
            self.episodes = {e["episode_index"]: e for e in (json.loads(line) for line in f if line.strip())}
        self.fps = float(self.info["fps"])
        names = self.info["features"]["action"]["names"]
        missing = [n for n in ARM_NAMES + GRIPPER_NAMES if n not in names]
        if missing:
            raise ValueError(f"{root}: its action has no {', '.join(missing)} - not a dataset of this robot")
        self._arm = [names.index(n) for n in ARM_NAMES]
        self._grip = [names.index(n) for n in GRIPPER_NAMES]

    @property
    def total(self):
        return int(self.info["total_episodes"])

    def load(self, index):
        """{"index", "task", "q" (n x 14), "grip" (n x 2): the commands; "q_rec", "grip_rec": the measured state;
        "base" (n x 4) or None}."""
        import pyarrow.parquet as pq
        path = os.path.join(self.root, self.info["data_path"].format(
            episode_chunk=index // int(self.info["chunks_size"]), episode_index=index))
        table = pq.read_table(path)

        def col(name):
            return np.array(table.column(name).to_pylist(), dtype=float)

        action, state = col("action"), col("observation.state")
        base = col("action.base") if "action.base" in table.column_names else None
        return {"index": index, "task": " / ".join(self.episodes.get(index, {}).get("tasks", ["?"])),
                "q": action[:, self._arm], "grip": action[:, self._grip],
                "q_rec": state[:, self._arm], "grip_rec": state[:, self._grip], "base": base}


def hermite(P, M, f):
    """Position and d/dframe on the cubic Hermite curve through P (n x d, one row per frame, tangents M) at frame f."""
    n = len(P)
    f = min(max(f, 0.0), n - 1.0)
    i = min(int(f), n - 2)
    a = f - i
    a2, a3 = a * a, a * a * a
    p = (2 * a3 - 3 * a2 + 1) * P[i] + (a3 - 2 * a2 + a) * M[i] + (-2 * a3 + 3 * a2) * P[i + 1] + (a3 - a2) * M[i + 1]
    v = (6 * a2 - 6 * a) * P[i] + (3 * a2 - 4 * a + 1) * M[i] + (-6 * a2 + 6 * a) * P[i + 1] + (3 * a2 - 2 * a) * M[i + 1]
    return p, v


def other_commander(cfg, seconds=0.5):
    """True if something else (e.g. ./tele_op.sh) sends arm commands to the robot. Call before sending any."""
    from robot_sdk.core.channel import ChannelSubscriber
    from robot_sdk.idl.robot_msgs.msg.dds_ import LowCmd_
    seen = []
    sub = ChannelSubscriber(cfg.TOPIC_LOW_CMD, LowCmd_)
    sub.Init(lambda msg: seen.append(1))
    time.sleep(seconds)
    sub.Close()
    return bool(seen)


class Player:
    """Sends an episode's commands to the robot at `rate` Hz. robot: RobotIO (or a stand-in with send, arm_q,
    gripper_q, state_age, state_tick and optionally send_base / send_height).

    The episode is played on the robot's own clock (the tick in its state, in ms), not the wall clock: the dataset's
    times are robot times (a frame per camera image of the sim), so a sim running slower than real time gets every
    command at the same robot time as when it was recorded (the replay then simply takes longer). clock: that
    timeline in s (default: the robot's); wall / sleep: pace the sends."""

    def __init__(self, robot, cfg, rate=C.RATE, clock=None, wall=time.monotonic, sleep=time.sleep, out=sys.stdout):
        self.robot, self.cfg, self.rate = robot, cfg, rate
        self.clock = clock if clock is not None else (lambda: robot.state_tick() / 1000.0)
        self.wall, self.sleep, self.out = wall, sleep, out
        lim = np.array(cfg.JOINT_LIMITS)
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        self.live = hasattr(out, "isatty") and out.isatty()
        self.robot_speed = None                        # robot seconds per wall second in the last move / play

    def _ticks(self, duration):
        """Yields the robot time since the start, every 1/rate wall s, until `duration` (the last yield is
        `duration`)."""
        dt = 1.0 / self.rate
        t0, w0 = self.clock(), self.wall()
        next_w = w0
        while True:
            t = min(self.clock() - t0, duration)
            yield t
            if t >= duration:
                self.robot_speed = (self.clock() - t0) / max(self.wall() - w0, 1e-9)
                return
            if self.robot.state_age() > 0.5:
                raise RuntimeError("no robot state for 0.5 s - is the sim still running?")
            next_w += dt
            delay = next_w - self.wall()
            if delay > 0:
                self.sleep(delay)
            elif delay < -dt:                                  # fell behind: do not try to catch up
                next_w = self.wall()

    def _progress(self, text, end=False):
        if self.live or end:
            print(("\r\033[K" if self.live else "") + text, end="\n" if end else "", file=self.out, flush=True)

    def move_to(self, q_to, grip_to):
        """Smoothly from the measured pose to (q_to, grip_to): as fast as the teleop's move to its start pose."""
        q0 = np.array(self.robot.arm_q(), dtype=float)
        g0 = np.array(self.robot.gripper_q(), dtype=float)
        q_to, grip_to = np.asarray(q_to, dtype=float), np.asarray(grip_to, dtype=float)
        T = max(C.INIT_MOVE_MIN_TIME, float(np.max(np.abs(q_to - q0))) / C.INIT_MOVE_SPEED)
        for t in self._ticks(T):
            s = t / T
            a = 0.5 - 0.5 * np.cos(np.pi * s)
            da = 0.5 * np.pi * np.sin(np.pi * s) / T
            self.robot.send(q0 + a * (q_to - q0), da * (q_to - q0), g0 + a * (grip_to - g0))
        return T

    def play(self, ep, fps, speed=1.0, base=True):
        """Send the episode's commands at their recorded times (/ speed). Returns how closely the robot followed the
        recorded state: {"mean_mrad", "max_mrad", "grip_max", "seconds"}."""
        Q, G = ep["q"], ep["grip"]
        n = len(Q)
        M = np.gradient(Q, axis=0) if n > 1 else np.zeros_like(Q)
        T = (n - 1) / fps / speed
        send_base = send_lift = False
        if base and ep.get("base") is not None:
            B = ep["base"]
            send_base = bool(np.abs(B[:, :3]).max() > 1e-6) and hasattr(self.robot, "send_base")
            send_lift = bool(np.ptp(B[:, 3]) > LIFT_MOVES) and hasattr(self.robot, "send_height")
        errs, gerrs, last_print = [], [], -1.0
        for t in self._ticks(T):
            f = t * fps * speed if n > 1 else 0.0
            q, dq = hermite(Q, M, f) if n > 1 else (Q[0], np.zeros(Q.shape[1]))
            i = min(int(f), n - 1)
            a = f - i if i < n - 1 else 0.0
            g = G[i] + a * (G[min(i + 1, n - 1)] - G[i])
            if t >= T:
                dq = np.zeros_like(dq)                         # the end: hold
            self.robot.send(np.clip(q, self.lo, self.hi), dq * fps * speed, g)
            if send_base:
                self.robot.send_base(*ep["base"][i, :3])
            if send_lift:
                self.robot.send_height(ep["base"][i, 3])
            # how far the robot is from where it was at this moment of the recording
            rec = ep["q_rec"][i] + a * (ep["q_rec"][min(i + 1, n - 1)] - ep["q_rec"][i])
            errs.append(np.abs(np.array(self.robot.arm_q(), dtype=float) - rec))
            grec = ep["grip_rec"][i] + a * (ep["grip_rec"][min(i + 1, n - 1)] - ep["grip_rec"][i])
            gerrs.append(np.abs(np.array(self.robot.gripper_q(), dtype=float) - grec))
            if t - last_print >= 0.25 or t >= T:
                last_print = t
                self._progress(f"[replay]   playing {t * speed:5.1f} / {T * speed:5.1f} s")
        if send_base:
            self.robot.send_base(0.0, 0.0, 0.0)
        if self.live:
            print("\r\033[K", end="", file=self.out, flush=True)
        e, ge = np.array(errs), np.array(gerrs)
        return {"mean_mrad": float(e.mean() * 1e3), "max_mrad": float(e.max() * 1e3), "grip_max": float(ge.max()),
                "seconds": T, "base": send_base, "lift": send_lift}


def main(argv=None):
    from robot_sdk import rokae_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", required=True, help="the dataset folder (recorded by ./tele_op.sh --data)")
    ap.add_argument("--episodes", default=None, help="which episodes, e.g. 0,2-4 (default: all, in order)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (default %(default)s = as recorded)")
    ap.add_argument("--wait", action="store_true",
                    help="before each episode, wait for Enter (reset the scene first: Backspace in the sim window)")
    ap.add_argument("--pause", type=float, default=5.0,
                    help="seconds between episodes, to reset the scene (default %(default)s)")
    ap.add_argument("--no-base", action="store_true", help="never drive the base or the lift")
    ap.add_argument("--domain", type=int, default=rokae_config.SIM_DOMAIN_ID, help="DDS domain (default %(default)s)")
    ap.add_argument("--interface", default=rokae_config.SIM_INTERFACE, help="network interface (default %(default)s)")
    args = ap.parse_args(argv)
    if not 0.05 <= args.speed <= 4.0:
        raise SystemExit("--speed must be between 0.05 and 4")
    try:
        ds = Dataset(find_dataset(args.path))
        episodes = parse_episodes(args.episodes, ds.total)
    except ValueError as e:
        raise SystemExit(str(e))
    if not episodes:
        raise SystemExit(f"{ds.root} has no episodes")

    from robot_sdk.core.channel import ChannelFactoryInitialize
    from pico_teleop.robot import RobotIO
    ChannelFactoryInitialize(args.domain, args.interface)
    print(f"dataset {ds.root}: {ds.total} episodes at {ds.fps:g} fps; replaying {len(episodes)}: "
          f"{', '.join(map(str, episodes))}")
    if other_commander(rokae_config):
        raise SystemExit("something else is sending commands to the robot (./tele_op.sh?) - stop it first, "
                         "then start the replay again")
    robot = RobotIO(rokae_config)
    print(f"waiting for the robot state on DDS domain {args.domain} / {args.interface} ...")
    try:
        robot.wait_for_state()
    except TimeoutError as e:
        robot.close()
        raise SystemExit(str(e))
    player = Player(robot, rokae_config)
    done = 0
    try:
        for k, index in enumerate(episodes):
            ep = ds.load(index)
            n = len(ep["q"])
            print(f"[replay] episode {index} ({k + 1}/{len(episodes)}): \"{ep['task']}\" - {n} frames, "
                  f"{(n - 1) / ds.fps / args.speed:.1f} s")
            if n < 2:
                print("[replay]   skipped: fewer than 2 frames")
                continue
            if args.wait:
                input(f"[replay]   reset the scene (Backspace in the sim window), then press Enter to play "
                      f"episode {index} ")
            elif k > 0 and args.pause > 0:                     # the robot holds the last command meanwhile
                print(f"[replay]   episode {index} starts in {args.pause:g} s - press Backspace in the sim window "
                      "now to put the objects back")
                time.sleep(args.pause)
            T = player.move_to(ep["q"][0], ep["grip"][0])
            slow = player.robot_speed is not None and player.robot_speed < 0.9
            note = (f" - the robot (sim) runs at {player.robot_speed:.2f}x real time: the replay follows its clock, "
                    f"so this episode takes ~{(n - 1) / ds.fps / args.speed / player.robot_speed:.0f} s") if slow else ""
            print(f"[replay]   moved to its first pose ({T:.1f} s robot time); playing ...{note}")
            r = player.play(ep, ds.fps, args.speed, base=not args.no_base)
            extra = " (base / lift replayed too)" if r["base"] or r["lift"] else ""
            print(f"[replay]   episode {index} done{extra}: the robot's joints were {r['mean_mrad']:.1f} mrad from "
                  f"the recorded ones on average (max {r['max_mrad']:.0f} mrad), grippers within "
                  f"{r['grip_max']:.2f} rad")
            done += 1
        print(f"[replay] all {done} episode(s) replayed - the robot holds its last pose")
    except KeyboardInterrupt:
        print(f"\n[replay] stopped after {done} episode(s) - the robot holds its last command")
    except (RuntimeError, EOFError) as e:
        print(f"\n[replay] stopped: {e}")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
