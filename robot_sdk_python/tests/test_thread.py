import time

from robot_sdk.utils.thread import RecurrentThread


def test_recurrent_thread_calls_target_at_its_interval():
    calls = []
    th = RecurrentThread(interval=0.01, target=lambda: calls.append(time.time()))
    th.Start()
    time.sleep(0.3)
    th.Shutdown()
    assert 22 <= len(calls) <= 32          # 0.3 s / 10 ms = 30 calls, allow scheduler slack


def test_shutdown_stops_further_calls():
    calls = []
    th = RecurrentThread(interval=0.005, target=lambda: calls.append(1))
    th.Start()
    time.sleep(0.05)
    th.Shutdown()
    n = len(calls)
    time.sleep(0.05)
    assert n > 0 and len(calls) == n
