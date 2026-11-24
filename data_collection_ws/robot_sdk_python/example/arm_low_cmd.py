"""Low-level arm control with rt/low_cmd, in the style of unitree's low-level examples.

Reads the current arm pose from rt/low_state, then (at 500 Hz):
  1. waves both wrists (J7) and swings the left shoulder (J1) for 4 s,
  2. returns to the start pose over 1 s.
Each joint gets   tau = tau_ff + kp * (q - q_now) + kd * (dq - dq_now)   on the robot side.
The wave is scaled down where a joint starts close to its limit.

    python arm_low_cmd.py                 # Nero arms (run_sim.py)
    python arm_low_cmd.py --robot rokae   # ROKAE AR5 arms (rokae_sim.sh)
"""
import argparse
import math
import time

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk import robot_config as rc            # topics, joint order, network defaults: the same for every robot
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import LowCmd_, LowState_
from robot_sdk.utils.thread import RecurrentThread

J = rc.JointIndex
CONTROL_DT = 0.002          # 500 Hz
WAVE_TIME, RETURN_TIME = 4.0, 1.0


class ArmController:
    def __init__(self, cfg=rc):
        self.cfg = cfg                                       # the robot's limits and gains
        self.state = None
        self.q0 = None
        self.t = 0.0
        self.max_err = 0.0
        self.cmd = LowCmd_()
        self.pub = ChannelPublisher(rc.TOPIC_LOW_CMD, LowCmd_); self.pub.Init()
        self.sub = ChannelSubscriber(rc.TOPIC_LOW_STATE, LowState_); self.sub.Init(self.on_state, 10)

    def on_state(self, msg: LowState_):
        self.state = msg

    def wait_for_state(self, timeout=5.0):
        t0 = time.time()
        while self.state is None:
            if time.time() - t0 > timeout:
                raise SystemExit("no rt/low_state received - is run_sim.py running on the same domain/interface?")
            time.sleep(0.01)
        self.q0 = [self.state.motor_state[i].q for i in range(rc.NUM_MOTOR)]

    def targets(self):
        """Target position and velocity for every arm joint at time self.t."""
        q, dq = list(self.q0), [0.0] * rc.NUM_MOTOR
        if self.t < WAVE_TIME:
            f = 0.5                                              # Hz
            ramp = min(self.t / 0.5, 1.0)                        # fade the motion in over 0.5 s
            w = ramp * math.sin(2 * math.pi * f * self.t)
            dw = ramp * 2 * math.pi * f * math.cos(2 * math.pi * f * self.t)
            for joint, amp in ((J.LeftJoint7, 0.5), (J.RightJoint7, 0.5), (J.LeftJoint1, 0.15)):
                lo, hi = self.cfg.JOINT_LIMITS[joint]
                amp = min(amp, 0.8 * min(self.q0[joint] - lo, hi - self.q0[joint]))   # stay inside the limits
                q[joint] += amp * w
                dq[joint] += amp * dw
        return q, dq

    def control_step(self):
        q_target, dq_target = self.targets()
        for i in range(rc.NUM_MOTOR):
            c = self.cmd.motor_cmd[i]
            c.mode = 1
            c.q = q_target[i]
            c.dq = dq_target[i]               # velocity feed-forward: without it the kd term drags behind the motion
            c.tau = 0.0                       # feed-forward torque (gravity is already compensated in the sim)
            c.kp = self.cfg.JOINT_KP[i]
            c.kd = self.cfg.JOINT_KD[i]
            self.max_err = max(self.max_err, abs(self.state.motor_state[i].q - q_target[i]))
        self.pub.Write(self.cmd)
        self.t += CONTROL_DT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=rc.SIM_DOMAIN_ID)
    ap.add_argument("--interface", default=rc.SIM_INTERFACE)
    ap.add_argument("--robot", choices=ROBOTS, default="nero", help="which arms (default %(default)s)")
    args = ap.parse_args()

    ChannelFactoryInitialize(args.domain, args.interface)
    ctrl = ArmController(load_robot_config(args.robot))
    ctrl.wait_for_state()
    print("start pose (left arm, then right arm):", [round(q, 3) for q in ctrl.q0])
    loop = RecurrentThread(interval=CONTROL_DT, target=ctrl.control_step, name="arm_control")
    loop.Start()
    time.sleep(WAVE_TIME + RETURN_TIME)
    loop.Shutdown()
    end = [ctrl.state.motor_state[i].q - ctrl.q0[i] for i in range(rc.NUM_MOTOR)]
    print(f"done | largest tracking error during the motion {ctrl.max_err:.3f} rad | "
          f"largest distance from the start pose now {max(abs(e) for e in end):.4f} rad")


if __name__ == "__main__":
    main()
