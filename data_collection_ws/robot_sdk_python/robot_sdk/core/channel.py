"""DDS channels with the same API as unitree_sdk2_python:

    ChannelFactoryInitialize(domain_id, network_interface)   # once per process
    pub = ChannelPublisher(topic, MsgType); pub.Init(); pub.Write(msg)
    sub = ChannelSubscriber(topic, MsgType); sub.Init(handler)        # handler(msg) on every sample
    sub = ChannelSubscriber(topic, MsgType); sub.Init(); sub.Read(timeout)   # or poll for the newest sample

Channels stay open until Close() is called or the program exits.
"""
import atexit
import queue
import threading
import time
import traceback
from typing import Callable, Optional

from cyclonedds.core import Listener, Policy, Qos
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.util import duration

_CONFIG_WITH_INTERFACE = """<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS>
  <Domain Id="any">
    <General>
      <Interfaces>
        <NetworkInterface name="{interface}" priority="default" multicast="default"/>
      </Interfaces>
    </General>
  </Domain>
</CycloneDDS>"""

# keep only the newest sample: state and command streams are "latest value wins"
_QOS = Qos(Policy.Reliability.Reliable(duration(milliseconds=10)),
           Policy.History.KeepLast(1),
           Policy.Durability.Volatile)


class _ChannelFactory:
    def __init__(self):
        self.participant = None
        self._domain = None              # keeps the interface configuration alive
        self._topics = {}
        self._lock = threading.Lock()

    def init(self, domain_id: int, interface: Optional[str]) -> bool:
        with self._lock:
            if self.participant is not None:
                return False
            if interface:
                self._domain = Domain(domain_id, _CONFIG_WITH_INTERFACE.format(interface=interface))
            self.participant = DomainParticipant(domain_id)
            return True

    def topic(self, name: str, msg_type) -> Topic:
        if self.participant is None:
            raise RuntimeError("robot_sdk: call ChannelFactoryInitialize(domain_id, network_interface) "
                               "before creating a ChannelPublisher or ChannelSubscriber")
        with self._lock:
            entry = self._topics.get(name)
            if entry is None:
                entry = (Topic(self.participant, name, msg_type, qos=_QOS), msg_type)
                self._topics[name] = entry
            elif entry[1] is not msg_type:
                raise TypeError(f"robot_sdk: topic {name!r} is already used with type {entry[1].__name__}")
            return entry[0]


_factory = _ChannelFactory()


class _Endpoint:
    """A DDS reader/writer plus its listener, kept alive here until closed.

    cyclonedds-python only deletes the C entity when the Python object's refcount reaches zero; if the object is
    freed as part of a reference cycle (e.g. a handler that is a method of the object owning the subscriber) the
    C reader survives and later calls into its freed listener -> segfault. So entities are never left to the
    garbage collector: they are deleted explicitly, the C entity first and the listener after it."""

    def __init__(self, entity, listener=None):
        self.entity, self.listener = entity, listener
        with _open_lock:
            _open_endpoints[id(self)] = self

    def close(self):
        with _open_lock:
            _open_endpoints.pop(id(self), None)
        if self.entity is not None:
            self.entity.__del__()            # dds_delete now, while the listener is still alive
            self.entity = None
        self.listener = None


_open_endpoints = {}
_open_lock = threading.Lock()


@atexit.register
def _close_all_endpoints():
    with _open_lock:
        endpoints = list(_open_endpoints.values())
    for ep in endpoints:
        ep.close()


def ChannelFactoryInitialize(id: int = 0, networkInterface: Optional[str] = None) -> bool:
    """Join DDS domain `id`. `networkInterface` (e.g. "lo", "eth0") pins traffic to one interface; None lets
    CycloneDDS choose. Only the first call in a process has an effect; it returns True, later calls False."""
    return _factory.init(id, networkInterface)


class ChannelPublisher:
    def __init__(self, name: str, type):
        self.name, self.type = name, type
        self._ep = None

    def Init(self):
        self._ep = _Endpoint(DataWriter(_factory.participant, _factory.topic(self.name, self.type), qos=_QOS))

    def Write(self, sample) -> bool:
        if self._ep is None or self._ep.entity is None:
            raise RuntimeError(f"robot_sdk: ChannelPublisher({self.name!r}) is not initialised (call Init())")
        self._ep.entity.write(sample)
        return True

    def Close(self):
        if self._ep is not None:
            self._ep.close()
            self._ep = None


class _Listener(Listener):
    def __init__(self, msg_type, deliver):
        super().__init__()
        self._type, self._deliver = msg_type, deliver

    def on_data_available(self, reader):
        if reader is None:                       # entity already being deleted
            return
        for sample in reader.take(N=64):
            if isinstance(sample, self._type):
                try:
                    self._deliver(sample)
                except Exception:
                    traceback.print_exc()        # a bug in a user handler must not kill the DDS thread


class ChannelSubscriber:
    def __init__(self, name: str, type):
        self.name, self.type = name, type
        self._ep = None
        self._stop = threading.Event()

    def Init(self, handler: Optional[Callable] = None, queueLen: int = 0):
        """handler(msg) is called for every sample. With queueLen > 0 the handler runs on its own thread and up to
        queueLen samples are buffered (the oldest is dropped when full); with 0 it runs on the DDS thread.
        Without a handler, use Read()."""
        listener = None
        if handler is not None:
            if queueLen > 0:
                q = queue.Queue(maxsize=queueLen)
                threading.Thread(target=_drain, args=(q, self._stop, handler), daemon=True,
                                 name=f"robot_sdk:{self.name}").start()
                listener = _Listener(self.type, lambda sample: _put_newest(q, sample))
            else:
                listener = _Listener(self.type, handler)
        reader = DataReader(_factory.participant, _factory.topic(self.name, self.type), qos=_QOS, listener=listener)
        self._ep = _Endpoint(reader, listener)

    def Read(self, timeout: Optional[float] = None):
        """Return the newest sample, waiting up to `timeout` seconds (None = forever); None if nothing arrived."""
        if self._ep is None or self._ep.entity is None:
            raise RuntimeError(f"robot_sdk: ChannelSubscriber({self.name!r}) is not initialised (call Init())")
        reader = self._ep.entity
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            samples = [s for s in reader.take(N=64) if isinstance(s, self.type)]
            if samples:
                return samples[-1]
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.001)

    def Close(self):
        self._stop.set()
        if self._ep is not None:
            self._ep.close()
            self._ep = None


def _put_newest(q: queue.Queue, sample):
    try:
        q.put_nowait(sample)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(sample)


def _drain(q: queue.Queue, stop: threading.Event, handler):
    while not stop.is_set():
        try:
            sample = q.get(timeout=0.1)
        except queue.Empty:
            continue
        try:
            handler(sample)
        except Exception:
            traceback.print_exc()
