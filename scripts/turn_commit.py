"""Single-process generation and commit for one registered conversation."""
import queue
import threading
from asyncio import CancelledError


class _Turn:
    """A single-consumer result. Abandoning it does not cancel the turn."""

    def __init__(self, slot):
        self._slot = slot
        self._queue = queue.Queue(maxsize=1)
        self._ended = threading.Event()
        self._accepted = False

    @property
    def write_acknowledged(self):
        """True if finish accepted a success, even if cleanup later failed.

        Check after get(). False is not permission to retry a partial write.
        """
        return self._accepted

    def get(self, timeout=None):
        return self._queue.get(timeout=timeout)

    def wait_worker(self, timeout=None):
        return self._ended.wait(timeout)

    def cancel(self):
        """Revoke this turn's write, not the underlying device operation."""
        return self._slot._settle(self, ("err", "cancelled"))


class TurnSlot:
    """Serialize the host's short reads and writes, never inference."""

    def __init__(self):
        self._lock = threading.RLock()
        self._revision = 0
        self._active = None
        self._publishing = False
        self._writing = 0

    def transaction(self):
        """Hold across read, mutation and start, never while waiting for output."""
        return self._lock

    def write(self, store, *args, **kwargs):
        """Invalidate on entry, even for partial writes and synchronous notifications."""
        with self._lock:
            self._revision += 1
            self._writing += 1
            try:
                return store(*args, **kwargs)
            finally:
                self._writing -= 1

    def start(self, generate, finish, release):
        with self._lock:
            if self._active is not None or self._publishing or self._writing:
                raise RuntimeError("room is busy")
            turn = _Turn(self)
            self._active = (turn, self._revision, finish, release)

            def complete(result):
                try:
                    self._settle(turn, result)
                finally:
                    turn._ended.set()

            def work():
                result = ("err", "interrupted")
                try:
                    result = ("ok", generate())
                except (Exception, CancelledError) as exc:
                    result = ("err", type(exc).__name__)
                finally:
                    complete(result)

            try:
                threading.Thread(target=work, daemon=True).start()
            except BaseException as exc:
                complete(("err", type(exc).__name__))
                if not isinstance(exc, (Exception, CancelledError)):
                    raise
            return turn

    def _settle(self, turn, result):
        with self._lock:
            if self._active is None or self._active[0] is not turn:
                return False
            _, revision, finish, release = self._active
            self._active = None
            self._publishing = True
            outcome = ("err", "interrupted")
            try:
                if revision == self._revision:
                    finish(*result)
                    turn._accepted = result[0] == "ok"
                    outcome = result
                else:
                    outcome = ("err", "stale")
            except (Exception, CancelledError) as exc:
                outcome = ("err", type(exc).__name__)
            finally:
                published = ("err", "interrupted")
                try:
                    release()
                    published = outcome
                except (Exception, CancelledError) as exc:
                    published = ("err", type(exc).__name__)
                finally:
                    self._publishing = False
                    turn._queue.put(published)
            return True
