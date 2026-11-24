"""Drive the mobile base with rt/cmd_vel (robot frame: linear.x forward, linear.y left, angular.z turn left).

The base stops by itself if no cmd_vel arrives for 0.5 s, so commands are re-sent at 20 Hz.
At the sim's start pose the robot faces the packing table, so this example backs away first and then comes back.

    python base_cmd_vel.py
"""
import argparse
import time

from robot_sdk import robot_config as rc
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_
from robot_sdk.utils.thread import RecurrentThread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=rc.SIM_DOMAIN_ID)
    ap.add_argument("--interface", default=rc.SIM_INTERFACE)
    ap.add_argument("--speed", type=float, default=0.1, help="m/s (default %(default)s)")
    args = ap.parse_args()

    ChannelFactoryInitialize(args.domain, args.interface)
    pub = ChannelPublisher(rc.TOPIC_CMD_VEL, Twist_); pub.Init()
    state = ChannelSubscriber(rc.TOPIC_BASE_STATE, BaseState_); state.Init()
    cmd = Twist_()
    loop = RecurrentThread(interval=0.05, target=lambda: pub.Write(cmd))
    loop.Start()

    def show(label):
        s = state.Read(timeout=1.0)
        if s is None:
            raise SystemExit("no rt/base_state received - is run_sim.py running on the same domain/interface?")
        print(f"{label:<14} x = {s.x:+.3f}  y = {s.y:+.3f}  yaw = {s.yaw:+.3f}   vx = {s.vx:+.3f}  vy = {s.vy:+.3f}")

    show("start")
    v = args.speed
    for label, vx, vy in (("backward", -v, 0.0), ("left", 0.0, v), ("right", 0.0, -v), ("forward", v, 0.0)):
        cmd.linear.x, cmd.linear.y, cmd.angular.z = vx, vy, 0.0
        time.sleep(2.0)
        show(label)
    cmd.linear.x = cmd.linear.y = 0.0
    time.sleep(0.5)
    show("stopped")
    loop.Shutdown()


if __name__ == "__main__":
    main()
