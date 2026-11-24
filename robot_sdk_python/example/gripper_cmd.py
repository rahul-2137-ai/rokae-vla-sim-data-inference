"""Open and close the grippers with rt/gripper_cmd (index 0 = left gripper, 1 = right gripper).

    python gripper_cmd.py                 # Nero arms (run_sim.py)
    python gripper_cmd.py --robot rokae   # ROKAE AR5 arms (rokae_sim.sh): closes further, with less force
"""
import argparse
import time

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk import robot_config as rc
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import GripperCmd_, GripperState_
from robot_sdk.utils.thread import RecurrentThread

G = rc.GripperIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=rc.SIM_DOMAIN_ID)
    ap.add_argument("--interface", default=rc.SIM_INTERFACE)
    ap.add_argument("--robot", choices=ROBOTS, default="nero", help="which grippers (default %(default)s)")
    args = ap.parse_args()
    cfg = load_robot_config(args.robot)

    ChannelFactoryInitialize(args.domain, args.interface)
    pub = ChannelPublisher(rc.TOPIC_GRIPPER_CMD, GripperCmd_); pub.Init()
    state = ChannelSubscriber(rc.TOPIC_GRIPPER_STATE, GripperState_); state.Init()

    cmd = GripperCmd_()
    for c in cmd.motor_cmd:
        c.mode, c.kp, c.kd = 1, cfg.GRIPPER_KP, cfg.GRIPPER_KD

    def set_targets(left, right):
        cmd.motor_cmd[G.Left].q = left
        cmd.motor_cmd[G.Right].q = right

    set_targets(cfg.GRIPPER_OPEN, cfg.GRIPPER_OPEN)
    loop = RecurrentThread(interval=0.02, target=lambda: pub.Write(cmd))    # keep sending the current command
    loop.Start()
    OPEN, CLOSED = cfg.GRIPPER_OPEN, cfg.GRIPPER_CLOSED
    for label, left, right in (("open both", OPEN, OPEN), ("close both", CLOSED, CLOSED),
                               ("open left only", OPEN, CLOSED), ("open right only", CLOSED, OPEN),
                               ("open both", OPEN, OPEN)):
        set_targets(left, right)
        time.sleep(1.5)
        s = state.Read(timeout=1.0)
        if s is None:
            raise SystemExit("no rt/gripper_state received - is run_sim.py running on the same domain/interface?")
        print(f"{label:<16} left q = {s.motor_state[G.Left].q:+.3f}   right q = {s.motor_state[G.Right].q:+.3f}   "
              f"(open {OPEN:+.3f}, closed {CLOSED:+.3f})")
    loop.Shutdown()


if __name__ == "__main__":
    main()
