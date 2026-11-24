import threading
import time
from typing import Callable, Optional


class RecurrentThread:
    """Call `target` every `interval` seconds on a background thread (like unitree_sdk2py.utils.thread).
    If a call overruns, the missed ticks are skipped rather than run back to back."""

    def __init__(self, interval: float = 0.002, target: Optional[Callable] = None, name: Optional[str] = None,
                 args=(), kwargs=None):
        self.interval, self.target, self.args, self.kwargs = interval, target, args, kwargs or {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def Start(self):
        self._thread.start()

    def Shutdown(self, timeout: float = 1.0):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.target(*self.args, **self.kwargs)
            next_t += self.interval
            now = time.monotonic()
            if now > next_t + self.interval:
                next_t = now
            self._stop.wait(max(0.0, next_t - now))
