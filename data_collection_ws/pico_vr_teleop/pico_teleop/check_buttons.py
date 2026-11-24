"""Show what the PICO sends, live: connection, every button, triggers and controller positions.

    python -m pico_teleop.check_buttons        (the XRoboToolkit PC service must be running; ./tele_op.sh starts it)

Use it to check that the start combo's buttons (LEFT MENU and RIGHT TRIGGER by default; a trigger counts as pressed
when pulled more than half way) light up when pressed. If one never does, pick another combo: ./tele_op.sh --buttons A,X
"""
import sys
import time

from pico_teleop.cli import route_library_output
from pico_teleop.xr import BUTTONS, XrSource


def main():
    route_library_output("logs/xrobotoolkit_sdk.log")    # the SDK's own messages go to the log
    xr = XrSource()
    print(__doc__.strip().splitlines()[0], "  Ctrl+C to quit.\n")
    last_stamp, last_change = 0, None
    try:
        while True:
            f = xr.read()
            now = time.monotonic()
            if f.stamp_ns > 0 and f.stamp_ns != last_stamp:
                last_stamp, last_change = f.stamp_ns, now
            connected = last_change is not None and now - last_change < 0.5
            pressed = " ".join(b for b in BUTTONS if f.buttons[b]) or "-"
            left, right = (" ".join(f"{v:+.2f}" for v in pose[:3]) for pose in (f.left_pose, f.right_pose))
            line = (f"{'PICO connected' if connected else 'PICO NOT connected'} | pressed: {pressed:<24} | "
                    f"triggers {f.left_trigger:.2f} {f.right_trigger:.2f} | left xyz {left} | right xyz {right}")
            print("\r\033[K" + line, end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        xr.close()


if __name__ == "__main__":
    sys.exit(main())
