"""Opt-in synchronous admission for a trusted, finite set of rooms.

Pass one gate to the host. Bind the room around the host call on its own
worker thread. The host acquires once per generation and releases in finally.
Keep this gate outside the model transport. It holds no conversation data.
"""
import threading
from time import monotonic


class _Scope:
    def __init__(self, gate, name):
        self.gate = gate
        self.name = name
        self._once = threading.Lock()

    def __enter__(self):
        local = self.gate._local
        if hasattr(local, 'scope') or not self._once.acquire(blocking=False):
            raise RuntimeError("nested or reused room scope")
        local.scope = self
        local.owned = False

    def __exit__(self, *exc):
        local = self.gate._local
        if getattr(local, 'scope', None) is not self:
            raise RuntimeError("room scope belongs to another worker")
        if local.owned:
            self.gate.release()
        del local.scope, local.owned


class RoomGate:
    def __init__(self, rooms, *, capacity=1, max_waiting=16):
        if type(max_waiting) is not int or max_waiting < 0:
            raise ValueError("expected a nonnegative queue limit")
        self._max_waiting = max_waiting
        self._queue = []
        if type(capacity) is not int or capacity not in (1, 2):
            raise ValueError("expected one or two active rooms")
        if isinstance(rooms, str):
            raise ValueError("expected a collection of room keys")
        self._rooms = frozenset(rooms)
        if not self._rooms or not all(isinstance(s, str) and s.strip() for s in self._rooms):
            raise ValueError("expected registered room keys")
        self._limit = capacity
        self._local = threading.local()
        self._lock = threading.Condition()
        self._busy = set()

    def room(self, name):
        if not isinstance(name, str) or name not in self._rooms:
            raise ValueError("unregistered room")
        return _Scope(self, name)

    @property
    def waiting(self):
        with self._lock:
            return len(self._queue)

    def _turn(self, ticket):
        # Eligible rooms keep arrival order. Waiters in an already busy
        # room cannot consume a free slot or block a different room.
        if len(self._busy) >= self._limit:
            return False
        return next((t for t in self._queue if t[0] not in self._busy), None) is ticket

    def acquire(self, *, timeout, cancelled=None):
        """An optional threading.Event cancels the wait, never an active generation."""
        if not hasattr(self._local, 'scope') or self._local.owned:
            raise RuntimeError("expected one room scope without a permit")
        if type(timeout) not in (int, float) or not 0 <= timeout <= threading.TIMEOUT_MAX:
            raise ValueError("expected a finite wait in seconds")
        name = self._local.scope.name
        deadline = monotonic() + timeout
        ticket = (name, object())
        with self._lock:
            self._queue.append(ticket)
            try:
                while not self._turn(ticket):
                    left = deadline - monotonic()
                    if len(self._queue) > self._max_waiting or left <= 0:
                        return False
                    if cancelled is not None:
                        if cancelled.is_set():
                            return False
                        left = min(left, .05)
                    self._lock.wait(left)
                if cancelled is not None and cancelled.is_set():
                    return False
                if timeout and monotonic() >= deadline:
                    return False
                self._busy.add(name)
                self._local.owned = True
                return True
            finally:
                self._queue.remove(ticket)
                self._lock.notify_all()

    def release(self):
        if not getattr(self._local, 'owned', False):
            raise RuntimeError("no permit held on this worker")
        with self._lock:
            self._busy.remove(self._local.scope.name)
            self._local.owned = False
            self._lock.notify_all()
