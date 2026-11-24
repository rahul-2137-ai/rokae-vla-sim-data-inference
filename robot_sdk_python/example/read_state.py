"""Print the robot state: arm joints (left arm, then right arm), grippers, mobile base and lift.

    python read_state.py                 # until Ctrl+C
    python read_state.py --seconds 3
    python read_state.py --robot rokae   # ROKAE AR5 arms (rokae_sim.sh)
"""
import argparse
import time

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk import robot_config as rc
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_, GripperState_, LowState_

latest = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=rc.SIM_DOMAIN_ID)
    ap.add_argument("--interface", default=rc.SIM_INTERFACE)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until Ctrl+C)")
    ap.add_argument("--robot", choices=ROBOTS, default="nero", help="which arms (default %(default)s)")
    args = ap.parse_args()
    cfg = load_robot_config(args.robot)

    ChannelFactoryInitialize(args.domain, args.interface)
    subs = []
    for topic, typ in ((rc.TOPIC_LOW_STATE, LowState_), (rc.TOPIC_GRIPPER_STATE, GripperState_),
                       (rc.TOPIC_BASE_STATE, BaseState_)):
        sub = ChannelSubscriber(topic, typ)
        sub.Init(lambda msg, key=topic: latest.__setitem__(key, msg))     # keep only the newest message
        subs.append(sub)

    t_end = time.time() + args.seconds if args.seconds else float("inf")
    try:
        while time.time() < t_end:
            time.sleep(0.5)
            low, grip, base = (latest.get(t) for t in (rc.TOPIC_LOW_STATE, rc.TOPIC_GRIPPER_STATE, rc.TOPIC_BASE_STATE))
            if low is None:
                print("waiting for the robot (is run_sim.py / rokae_sim.sh running on the same domain/interface?)")
                continue
            print(f"\nt = {low.tick / 1000:.3f} s")
            print(f"  {'joint':<10}{'q [rad]':>10}{'dq [rad/s]':>12}{'tau [N*m]':>11}")
            for j in rc.JointIndex:
                s = low.motor_state[j]
                print(f"  {j.name:<10}{s.q:>10.4f}{s.dq:>12.4f}{s.tau_est:>11.2f}")
            if grip is not None:
                for g in rc.GripperIndex:
                    s = grip.motor_state[g]
                    print(f"  gripper {g.name:<6} q = {s.q:+.4f} rad   (open {cfg.GRIPPER_OPEN:+.3f}, closed {cfg.GRIPPER_CLOSED:+.3f})   tau = {s.tau_est:+.2f} N*m")
            if base is not None:
                print(f"  base  x = {base.x:+.3f} m  y = {base.y:+.3f} m  yaw = {base.yaw:+.3f} rad   "
                      f"vx = {base.vx:+.3f}  vy = {base.vy:+.3f} m/s  wz = {base.wz:+.3f} rad/s")
                print(f"  lift  height = {base.height:.3f} m  ({base.dheight:+.3f} m/s)")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
