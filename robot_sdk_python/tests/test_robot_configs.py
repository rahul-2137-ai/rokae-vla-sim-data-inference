import pytest

from robot_sdk import ROBOTS, load_robot_config, robot_config, rokae_config

# names a client can rely on, whichever robot it talks to
COMMON = ["TOPIC_LOW_STATE", "TOPIC_LOW_CMD", "TOPIC_GRIPPER_STATE", "TOPIC_GRIPPER_CMD", "TOPIC_CMD_VEL",
          "TOPIC_CONTROL_HEIGHT", "TOPIC_BASE_STATE", "SIM_DOMAIN_ID", "SIM_INTERFACE", "JointIndex", "NUM_MOTOR",
          "LEFT_ARM", "RIGHT_ARM", "JOINT_NAMES", "JOINT_LIMITS", "JOINT_KP", "JOINT_KD", "JOINT_TAU_MAX",
          "GripperIndex", "NUM_GRIPPER", "GRIPPER_JOINT_NAMES", "GRIPPER_OPEN", "GRIPPER_CLOSED", "GRIPPER_LIMITS",
          "GRIPPER_TAU_MAX", "GRIPPER_KP", "GRIPPER_KD", "MAX_LINEAR_SPEED", "MAX_ANGULAR_SPEED", "CMD_VEL_TIMEOUT",
          "HEIGHT_MIN", "HEIGHT_MAX", "ROBOT_NAME", "CAMERA_NAMES"]


@pytest.mark.parametrize("cfg", [robot_config, rokae_config], ids=["nero", "rokae"])
def test_every_robot_config_has_the_same_names_and_per_joint_lists(cfg):
    missing = [n for n in COMMON if not hasattr(cfg, n)]
    assert missing == []
    for name in ("JOINT_NAMES", "JOINT_LIMITS", "JOINT_KP", "JOINT_KD", "JOINT_TAU_MAX"):
        assert len(getattr(cfg, name)) == cfg.NUM_MOTOR == 14, name
    assert all(lo < hi for lo, hi in cfg.JOINT_LIMITS)
    assert cfg.GRIPPER_LIMITS == (min(cfg.GRIPPER_OPEN, cfg.GRIPPER_CLOSED), max(cfg.GRIPPER_OPEN, cfg.GRIPPER_CLOSED))


def test_both_robots_use_the_same_topics_and_message_layout():
    for name in COMMON:
        if name.startswith("TOPIC_") or name in ("NUM_MOTOR", "NUM_GRIPPER", "JOINT_NAMES", "GRIPPER_JOINT_NAMES"):
            assert getattr(robot_config, name) == getattr(rokae_config, name), name
    assert list(robot_config.JointIndex.__members__.items()) == list(rokae_config.JointIndex.__members__.items())


def test_nero_keeps_its_single_value_gains():
    assert robot_config.JOINT_KP == [robot_config.ARM_KP] * 14
    assert robot_config.JOINT_KD == [robot_config.ARM_KD] * 14
    assert robot_config.JOINT_TAU_MAX == [robot_config.ARM_TAU_MAX] * 14


def test_rokae_ar5_values():
    rc = rokae_config
    assert rc.JOINT_TAU_MAX[:7] == [108.0, 108.0, 66.0, 66.0, 19.0, 19.0, 19.0] == rc.JOINT_TAU_MAX[7:]
    assert rc.JOINT_LIMITS[5] == rc.JOINT_LIMITS[6] == (-0.8727, 0.8727)        # wrist +-50 deg
    assert (rc.GRIPPER_OPEN, rc.GRIPPER_CLOSED, rc.GRIPPER_TAU_MAX) == (-0.436332, 0.08, 2.5)


def test_load_robot_config_by_name():
    assert ROBOTS == ("nero", "rokae")
    assert load_robot_config("nero") is robot_config
    assert load_robot_config("rokae") is rokae_config
    assert load_robot_config("ROKAE") is rokae_config
    with pytest.raises(ValueError, match="nero, rokae"):
        load_robot_config("ur5")


def test_each_robot_lists_the_cameras_its_sim_streams():
    from robot_sdk.camera import CAMERA_NAMES
    assert robot_config.CAMERA_NAMES == ("head_cam", "left_hand_cam", "right_hand_cam") == CAMERA_NAMES
    assert rokae_config.CAMERA_NAMES == ("umi_head_cam", "left_hand_cam", "right_hand_cam")   # UMI head camera
