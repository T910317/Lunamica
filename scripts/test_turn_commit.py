"""Verify only public generation and commit behavior."""
from asyncio import CancelledError
import threading
import unittest
from unittest.mock import patch

if __package__:
    from .turn_commit import TurnSlot
else:
    from turn_commit import TurnSlot


class TestCommit(unittest.TestCase):
    def setUp(self):
        self.slot = TurnSlot()
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)
        self.writes = []
        self.releases = []

    def generate(self):
        if not self.gate.wait(3):
            raise TimeoutError()
        return "old"

    def begin(self):
        return self.slot.start(self.generate, lambda s, v: self.writes.append((s, v)),
                               lambda: self.releases.append("free"))

    def test_cancelled_worker_cannot_finish_or_release_a_replacement(self):
        entered = threading.Event()

        def old():
            entered.set()
            return self.generate()

        a = self.slot.start(old, lambda *r: self.writes.append(r),
                            lambda: self.releases.append("a"))
        self.assertTrue(entered.wait(2))
        self.assertTrue(a.cancel())
        self.assertEqual(a.get(timeout=1), ("err", "cancelled"))
        other = threading.Event()
        self.addCleanup(other.set)
        b = self.slot.start(lambda: other.wait(3) and "new", lambda *r: self.writes.append(r),
                            lambda: self.releases.append("b"))
        self.gate.set()
        self.assertTrue(a.wait_worker(2))
        self.assertFalse(a.cancel())
        self.assertEqual(self.releases, ["a"])
        self.assertEqual(self.writes, [("err", "cancelled")])
        other.set()
        self.assertEqual(b.get(timeout=2), ("ok", "new"))
        self.assertFalse(b.cancel())
        self.assertEqual(self.releases, ["a", "b"])
        self.assertEqual(self.writes, [("err", "cancelled"), ("ok", "new")])

    def test_failure_cannot_report_success_or_wedge_a_room(self):
        def fail(*args):
            raise OSError("private details")

        def save(*args):
            self.writes.append(args)

        def release():
            self.releases.append(True)

        for work, commit, clean in ((fail, save, release), (lambda: "reply", fail, release),
                                    (lambda: "reply", save, fail)):
            with self.subTest(commit=commit, clean=clean):
                turn = self.slot.start(work, commit, clean)
                self.assertEqual(turn.get(timeout=.5), ("err", "OSError"))
                self.assertTrue(turn.wait_worker(2))
        self.assertEqual(self.releases, [True, True])
        self.assertEqual(self.writes, [("err", "OSError"), ("ok", "reply")])
        self.gate.set()
        self.assertEqual(self.begin().get(timeout=2), ("ok", "old"))

    def test_no_worker_still_finishes_the_submission(self):
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('no thread')):
            result = self.begin()
        self.assertEqual(result.get(timeout=1), ("err", "RuntimeError"))
        self.assertTrue(result.wait_worker(1))
        self.assertEqual(self.releases, ["free"])
        self.assertEqual(self.writes, [("err", "RuntimeError")])
        self.gate.set()
        self.assertEqual(self.begin().get(timeout=2), ("ok", "old"))

    def test_identical_recreated_room_cannot_receive_old_output(self):
        store = {"same": "old"}
        turn = self.begin()
        with self.slot.transaction():
            self.slot.write(store.pop, "same")
            self.slot.write(store.update, same="old")
        self.assertTrue(turn.cancel())
        self.assertEqual(turn.get(timeout=2), ("err", "stale"))
        self.assertFalse(turn.cancel())
        self.gate.set()
        self.assertTrue(turn.wait_worker(1))
        self.assertEqual(self.writes, [])
        self.assertEqual(self.releases, ["free"])

    def test_busy_room_does_not_prevent_another_room_finishing(self):
        first = self.begin()
        with self.assertRaises(RuntimeError):
            self.begin()
        other = TurnSlot()
        result = other.start(lambda: "second", lambda *r: self.writes.append(r),
                             lambda: self.releases.append("other"))
        self.assertEqual(result.get(timeout=1), ("ok", "second"))
        self.assertEqual(self.releases, ["other"])
        self.gate.set()
        self.assertTrue(first.wait_worker(1))
        self.assertEqual(self.writes, [("ok", "second"), ("ok", "old")])
        self.assertEqual(self.releases, ["other", "free"])

    def test_cancelled_callback_always_releases_and_signals_the_caller(self):
        def cancelled(*args):
            raise CancelledError()

        for index in range(3):
            with self.subTest(index=index):
                calls = []
                callbacks = [lambda: "reply", lambda *r: calls.append(r), lambda: calls.append("free")]
                callbacks[index] = cancelled
                slot = TurnSlot()
                ticket = slot.start(*callbacks)
                self.assertTrue(ticket.wait_worker(.5))
                self.assertEqual(ticket.get(timeout=.5), ("err", "CancelledError"))
                if index != 2:
                    self.assertIn("free", calls)
                self.assertEqual(slot.start(lambda: 1, lambda *a: None, lambda: None).get(timeout=2),
                                 ("ok", 1))

    def test_reentrant_cancel_during_storage_cannot_undo_edit(self):
        turn = self.begin()

        def change():
            self.writes.append("edit")
            turn.cancel()

        self.slot.write(change)
        self.gate.set()
        self.assertTrue(turn.wait_worker(1))
        self.assertEqual(turn.get(timeout=1), ("err", "stale"))
        self.assertEqual(self.writes, ["edit"])

    def test_cleanup_error_is_distinct_from_an_uncommitted_turn(self):
        def release():
            raise OSError("cleanup failed")

        a = self.slot.start(lambda: "answer", lambda *r: self.writes.append(r), release)
        self.assertEqual(a.get(timeout=1), ("err", "OSError"))
        self.assertTrue(a.write_acknowledged)
        b = self.begin()
        b.cancel()
        self.assertEqual(b.get(timeout=1), ("err", "cancelled"))
        self.assertFalse(b.write_acknowledged)

    def test_storage_observer_cannot_start_before_the_write_is_complete(self):
        def persist():
            self.slot.write(lambda: None)
            with self.assertRaises(RuntimeError):
                self.begin()
            raise OSError("partial write")

        with self.assertRaises(OSError):
            self.slot.write(persist)
        self.gate.set()
        self.assertEqual(self.begin().get(timeout=1), ("ok", "old"))

    def test_interrupt_during_launch_propagates_after_cleanup(self):
        with patch.object(threading.Thread, 'start', side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.begin()
        self.assertEqual(self.releases, ["free"])
        self.assertEqual(self.writes, [("err", "KeyboardInterrupt")])
        self.gate.set()
        self.assertEqual(self.begin().get(timeout=1), ("ok", "old"))

    def test_edit_during_inference_rejects_both_storage_and_stream(self):
        result = self.begin()
        with self.slot.transaction():
            self.slot.write(self.writes.append, "edit")
        self.gate.set()
        self.assertEqual(result.get(timeout=3), ("err", "stale"))
        self.assertEqual(self.writes, ["edit"])
        self.assertEqual(self.releases, ["free"])


if __name__ == "__main__":
    unittest.main()
