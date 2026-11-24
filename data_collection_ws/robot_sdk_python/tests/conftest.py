import pytest

from robot_sdk.core.channel import ChannelFactoryInitialize

TEST_DOMAIN = 57          # not the sim's default domain, so tests never talk to a running simulator


@pytest.fixture(scope="session", autouse=True)
def dds():
    ChannelFactoryInitialize(TEST_DOMAIN, "lo")
