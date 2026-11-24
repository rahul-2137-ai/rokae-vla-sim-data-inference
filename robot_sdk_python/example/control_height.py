"""Move the lift with rt/control_height (0 = lowest, 1 m = highest; shoulders are ~0.576 m + height).

At the sim's start pose the grippers are just above the packing table: heights below ~0.75 m push them into it.

    python control_height.py --height 0.95
"""
import argparse
import time

from robot_sdk import robot_config as rc
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_, HeightCmd_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=rc.SIM_DOMAIN_ID)
    ap.add_argument("--interface", default=rc.SIM_INTERFACE)
    ap.add_argument("--height", type=float, default=0.95, help="target lift height in m (default %(default)s)")
    args = ap.parse_args()

    ChannelFactoryInitialize(args.domain, args.interface)
    pub = ChannelPublisher(rc.TOPIC_CONTROL_HEIGHT, HeightCmd_); pub.Init()
    state = ChannelSubscriber(rc.TOPIC_BASE_STATE, BaseState_); state.Init()
    target = min(max(args.height, rc.HEIGHT_MIN), rc.HEIGHT_MAX)

    t0 = time.time()
    while time.time() - t0 < 15.0:
        pub.Write(HeightCmd_(height=target))     # re-sent until reached (the first sample can go out before discovery)
        s = state.Read(timeout=1.0)
        if s is None:
            raise SystemExit("no rt/base_state received - is run_sim.py running on the same domain/interface?")
        print(f"\rheight {s.height:.3f} m -> target {target:.3f} m", end="", flush=True)
        if abs(s.height - target) < 0.005 and abs(s.dheight) < 0.005:
            print("\nreached")
            return
        time.sleep(0.1)
    print("\ntimed out before reaching the target")


if __name__ == "__main__":
    main()
