import subprocess
import sys
import threading
import time

from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import LowState_


def _keep_writing(pub, sample, stop, period=0.01):
    """Write repeatedly until stopped (samples written before discovery completes are dropped)."""
    while not stop.is_set():
        pub.Write(sample)
        time.sleep(period)


def _wait_for(pred, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _low_state():
    s = LowState_(tick=42)
    s.motor_state[9].q = 0.5
    s.motor_state[13].tau_est = -3.0
    return s


def test_handler_receives_published_low_state():
    got = []
    sub = ChannelSubscriber("rt/test_handler", LowState_); sub.Init(got.append)
    pub = ChannelPublisher("rt/test_handler", LowState_); pub.Init()
    stop = threading.Event(); threading.Thread(target=_keep_writing, args=(pub, _low_state(), stop), daemon=True).start()
    try:
        assert _wait_for(lambda: got)
    finally:
        stop.set()
    s = got[0]
    assert (s.tick, s.motor_state[9].q, s.motor_state[13].tau_est) == (42, 0.5, -3.0)


def test_queued_handler_receives_published_low_state():
    got = []
    sub = ChannelSubscriber("rt/test_queued", LowState_); sub.Init(got.append, 10)
    pub = ChannelPublisher("rt/test_queued", LowState_); pub.Init()
    stop = threading.Event(); threading.Thread(target=_keep_writing, args=(pub, _low_state(), stop), daemon=True).start()
    try:
        assert _wait_for(lambda: got)
    finally:
        stop.set()
    assert got[0].motor_state[9].q == 0.5


def test_read_returns_published_sample():
    sub = ChannelSubscriber("rt/test_read", Twist_); sub.Init()
    pub = ChannelPublisher("rt/test_read", Twist_); pub.Init()
    msg = Twist_(); msg.linear.x = 0.3; msg.angular.z = -0.5
    stop = threading.Event(); threading.Thread(target=_keep_writing, args=(pub, msg, stop), daemon=True).start()
    try:
        got = sub.Read(timeout=3.0)
    finally:
        stop.set()
    assert got is not None and (got.linear.x, got.angular.z) == (0.3, -0.5)


def test_read_returns_none_after_timeout_when_nothing_is_published():
    sub = ChannelSubscriber("rt/test_silent", Twist_); sub.Init()
    t0 = time.time()
    assert sub.Read(timeout=0.2) is None
    assert 0.15 < time.time() - t0 < 1.0


def test_read_returns_the_newest_sample():
    sub = ChannelSubscriber("rt/test_newest", LowState_); sub.Init()
    pub = ChannelPublisher("rt/test_newest", LowState_); pub.Init()
    stop = threading.Event(); threading.Thread(target=_keep_writing, args=(pub, LowState_(tick=1), stop), daemon=True).start()
    try:
        assert sub.Read(timeout=3.0) is not None          # discovery done
    finally:
        stop.set()
    time.sleep(0.05)
    for tick in (2, 3, 4):
        pub.Write(LowState_(tick=tick))
    time.sleep(0.1)
    assert sub.Read(timeout=1.0).tick == 4


def test_closed_subscriber_receives_nothing_more():
    got = []
    sub = ChannelSubscriber("rt/test_close", LowState_); sub.Init(got.append)
    pub = ChannelPublisher("rt/test_close", LowState_); pub.Init()
    stop = threading.Event(); threading.Thread(target=_keep_writing, args=(pub, LowState_(tick=7), stop), daemon=True).start()
    try:
        assert _wait_for(lambda: got)
        sub.Close()
        time.sleep(0.05)
        n = len(got)
        time.sleep(0.2)
    finally:
        stop.set()
    assert len(got) == n


def test_subscriber_whose_handler_object_owns_it_is_freed_without_crashing():
    # node -> subscriber -> DDS reader -> listener -> node.on_msg -> node: a reference cycle that the garbage
    # collector frees in arbitrary order while samples are still arriving
    code = (
        "import gc, time\n"
        "from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber\n"
        "from robot_sdk.idl.robot_msgs.msg.dds_ import LowState_\n"
        "ChannelFactoryInitialize(59, 'lo')\n"
        "class Node:\n"
        "    def __init__(self):\n"
        "        self.got = 0\n"
        "        self.sub = ChannelSubscriber('rt/cycle', LowState_); self.sub.Init(self.on_msg)\n"
        "    def on_msg(self, msg):\n"
        "        self.got += 1\n"
        "pub = ChannelPublisher('rt/cycle', LowState_); pub.Init()\n"
        "total = 0\n"
        "for _ in range(8):\n"
        "    node = Node()\n"
        "    for i in range(40):\n"
        "        pub.Write(LowState_(tick=i)); time.sleep(0.002)\n"
        "    total += node.got\n"
        "    del node; gc.collect()\n"
        "print('received', total)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-500:]
    assert "Exception ignored" not in r.stderr, r.stderr[-800:]     # DDS calling back into a vanished reader
    assert int(r.stdout.split()[-1]) > 0


def test_channel_used_before_factory_initialize_raises_clear_error():
    code = ("from robot_sdk.core.channel import ChannelPublisher\n"
            "from robot_sdk.idl.robot_msgs.msg.dds_ import LowCmd_\n"
            "ChannelPublisher('rt/x', LowCmd_).Init()\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "ChannelFactoryInitialize" in r.stderr
