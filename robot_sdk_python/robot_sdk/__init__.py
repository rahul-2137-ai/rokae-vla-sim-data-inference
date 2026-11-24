"""robot_sdk: publish/subscribe API for the bimanual mobile robot, modelled on unitree_sdk2_python.

Two arm versions share the same topics and messages; their constants live in
    robot_sdk.robot_config   'nero'   AgileX Nero arms (test/sim/native/scene.xml)
    robot_sdk.rokae_config   'rokae'  ROKAE AR5 arms   (umi_env/sim/physics_v2)
"""
import importlib

__version__ = "0.1.0"

ROBOTS = ("nero", "rokae")
_MODULES = {"nero": "robot_config", "rokae": "rokae_config"}


def load_robot_config(name: str = "nero"):
    """The constants module of a robot by name: 'nero' -> robot_config, 'rokae' -> rokae_config."""
    key = str(name).lower()
    if key not in _MODULES:
        raise ValueError(f"unknown robot {name!r}; choose one of: {', '.join(ROBOTS)}")
    return importlib.import_module(f"{__name__}.{_MODULES[key]}")


def __getattr__(attr):                     # `from robot_sdk import rokae_config` without importing it eagerly
    if attr in _MODULES.values():
        return importlib.import_module(f"{__name__}.{attr}")
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
