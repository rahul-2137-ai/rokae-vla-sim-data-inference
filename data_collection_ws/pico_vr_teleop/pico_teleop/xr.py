"""PICO input through XRoboToolkit (xrobotoolkit_sdk): one XrFrame per control tick, and the start/stop combo.

xrobotoolkit_sdk talks to the XRoboToolkit PC service (/opt/apps/roboticsservice), which the XRoboToolkit app on the
PICO connects to. Until the headset connects, the SDK returns a time stamp of 0 and all-zero poses.
"""
from dataclasses import dataclass, field

# button name -> SDK getter. A/B are on the right controller, X/Y on the left (the SDK's primary/secondary buttons).
_BUTTON_GETTERS = {
    "left_menu": "get_left_menu_button", "right_menu": "get_right_menu_button",
    "A": "get_A_button", "B": "get_B_button", "X": "get_X_button", "Y": "get_Y_button",
    "left_axis_click": "get_left_axis_click", "right_axis_click": "get_right_axis_click",
}
BUTTONS = tuple(_BUTTON_GETTERS) + ("left_grip", "right_grip", "left_trigger", "right_trigger")  # analog: pressed above half


@dataclass
class XrFrame:
    stamp_ns: int = 0
    head_pose: list = field(default_factory=lambda: [0.0] * 7)    # [x, y, z, qx, qy, qz, qw], PICO tracking space
    left_pose: list = field(default_factory=lambda: [0.0] * 7)
    right_pose: list = field(default_factory=lambda: [0.0] * 7)
    left_trigger: float = 0.0                                      # 0 released .. 1 fully pulled
    right_trigger: float = 0.0
    buttons: dict = field(default_factory=lambda: {b: False for b in BUTTONS})
    left_axis: list = field(default_factory=lambda: [0.0, 0.0])    # joysticks [x right, y forward], -1..1
    right_axis: list = field(default_factory=lambda: [0.0, 0.0])


class XrSource:
    """Reads the PICO state. `sdk` is the xrobotoolkit_sdk module (or a stand-in with the same functions)."""

    def __init__(self, sdk=None):
        if sdk is None:
            import xrobotoolkit_sdk as sdk
        self.sdk = sdk
        self.sdk.init()

    def read(self):
        s = self.sdk
        buttons = {name: bool(getattr(s, getter)()) for name, getter in _BUTTON_GETTERS.items()}
        buttons["left_grip"] = s.get_left_grip() > 0.5
        buttons["right_grip"] = s.get_right_grip() > 0.5
        left_trigger, right_trigger = float(s.get_left_trigger()), float(s.get_right_trigger())
        buttons["left_trigger"], buttons["right_trigger"] = left_trigger > 0.5, right_trigger > 0.5
        return XrFrame(stamp_ns=int(s.get_time_stamp_ns()), head_pose=list(s.get_headset_pose()),
                       left_pose=list(s.get_left_controller_pose()), right_pose=list(s.get_right_controller_pose()),
                       left_trigger=left_trigger, right_trigger=right_trigger, buttons=buttons,
                       left_axis=list(s.get_left_axis()), right_axis=list(s.get_right_axis()))

    def close(self):
        self.sdk.close()


class ComboToggle:
    """True once each time all the combo's buttons become pressed together; holding them does not repeat."""

    def __init__(self, buttons):
        unknown = [b for b in buttons if b not in BUTTONS]
        if unknown:
            raise ValueError(f"unknown button(s) {unknown}; choose from {', '.join(BUTTONS)}")
        self.buttons = tuple(buttons)
        self._was_down = False

    def update(self, pressed):
        down = all(pressed.get(b, False) for b in self.buttons)
        fired = down and not self._was_down
        self._was_down = down
        return fired
