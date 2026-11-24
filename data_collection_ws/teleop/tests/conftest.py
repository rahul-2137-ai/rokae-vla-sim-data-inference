import pytest

from robot_sdk.core.channel import ChannelFactoryInitialize

TEST_DOMAIN = 57          # same as robot_sdk_python/tests: never the sim's domain 1, and only the first call counts


@pytest.fixture(scope="session", autouse=True)
def dds():
    ChannelFactoryInitialize(TEST_DOMAIN, "lo")
