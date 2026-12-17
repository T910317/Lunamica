"""Exercise admission through the same acquire/release calls as the host."""
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .room_gate import RoomGate
else:
    from room_gate import RoomGate


class TestRoomGate(unittest.TestCase):
    def test_two_different_rooms_but_only_one_call_per_room(self):
        gate = RoomGate(['music', 'garden', 'train'], capacity=2)
        def quick(room):
            with gate.room(room):
                if not gate.acquire(timeout=0):
                    return False
                gate.release()
                return True

        with ThreadPoolExecutor(1) as pool, gate.room('music'):
            self.assertTrue(gate.acquire(timeout=1))
            self.assertTrue(pool.submit(quick, 'garden').result(timeout=2))
            self.assertFalse(pool.submit(quick, 'music').result(timeout=2))
            gate.release()
            self.assertTrue(pool.submit(quick, 'music').result(timeout=2))


    def test_bounds_unbound_and_failures(self):
        for bad in (0, -1, 3, 1.2, True):
            with self.assertRaises(ValueError):
                RoomGate(['a', 'b', 'c'], capacity=bad)
        gate = RoomGate(['a', 'b'])
        with self.assertRaises(RuntimeError):
            gate.acquire(timeout=0)
        with self.assertRaises(RuntimeError):
            gate.release()
        with self.assertRaises(ValueError), gate.room('unknown'):
            pass
        with self.assertRaises(TimeoutError), gate.room('a'):
            self.assertTrue(gate.acquire(timeout=0))
            raise TimeoutError('upstream closed')
        with gate.room('a'):
            self.assertTrue(gate.acquire(timeout=0))
            with self.assertRaises(RuntimeError):
                gate.acquire(timeout=0)
            with self.assertRaises(RuntimeError), gate.room('b'):
                pass
            gate.release()
            with self.assertRaises(RuntimeError):
                gate.release()
            for bad in (None, -1, float('nan'), float('inf'), True):
                with self.assertRaises(ValueError):
                    gate.acquire(timeout=bad)

    def test_capacity_cancellation_and_release_ownership(self):
        gate = RoomGate(['a', 'b', 'c'], capacity=2)
        entered, resume = threading.Event(), threading.Event()
        def slow():
            with gate.room('b'):
                self.assertTrue(gate.acquire(timeout=1))
                entered.set()
                self.assertTrue(resume.wait(timeout=3))
                gate.release()
        def extra(room):
            with gate.room(room):
                with self.assertRaises(RuntimeError):
                    gate.release()
                return gate.acquire(timeout=.01)
        with ThreadPoolExecutor(2) as pool, gate.room('a'):
            self.assertTrue(gate.acquire(timeout=1))
            job = pool.submit(slow)
            try:
                self.assertTrue(entered.wait(timeout=2))
                for room in ('a', 'b', 'c'):
                    self.assertFalse(pool.submit(extra, room).result(timeout=1))
            finally:
                resume.set()
            job.result(timeout=2)
            self.assertTrue(pool.submit(extra, 'c').result(timeout=1))
            self.assertFalse(pool.submit(extra, 'a').result(timeout=1))
            gate.release()


    def test_fifo_skips_busy_room_and_removes_expired_ticket(self):
        gate = RoomGate(['a', 'b', 'c'], capacity=2, max_waiting=3)
        order = []
        def wait_for_count(n):
            deadline = time.monotonic()+2
            while gate.waiting != n and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertEqual(gate.waiting, n)
        def work(key, job, timeout=4):
            with gate.room(key):
                if not gate.acquire(timeout=timeout):
                    return False
                order.append(job)
                gate.release()
                return True

        with ThreadPoolExecutor(5) as pool, gate.room('a'):
            self.assertTrue(gate.acquire(timeout=0))
            first = pool.submit(work, 'a', 1)
            wait_for_count(1)
            self.assertFalse(pool.submit(work, 'a', -1, .03).result(timeout=1))
            second = pool.submit(work, 'a', 2)
            wait_for_count(2)
            self.assertTrue(pool.submit(work, 'b', 0).result(timeout=1))
            third = pool.submit(work, 'a', 3)
            wait_for_count(3)
            self.assertFalse(pool.submit(work, 'a', 4).result(timeout=1))
            self.assertTrue(pool.submit(work, 'c', 5, 0).result(timeout=1))
            gate.release()
            self.assertTrue(all(f.result(timeout=2) for f in (first, second, third)))
        self.assertEqual(order, [0, 5, 1, 2, 3])
        self.assertEqual(gate.waiting, 0)


    def test_wrong_thread_cannot_end_another_room_or_lose_its_own(self):
        gate = RoomGate(['a', 'b'], capacity=2)
        scope = gate.room('a')
        def other():
            with gate.room('b'):
                self.assertTrue(gate.acquire(timeout=0))
                with self.assertRaises(RuntimeError):
                    scope.__exit__(None, None, None)
                gate.release()
        with ThreadPoolExecutor(1) as pool, scope:
            self.assertTrue(gate.acquire(timeout=0))
            pool.submit(other).result(timeout=2)
            gate.release()

    def test_cancel_waiter_does_not_free_owner_or_leave_a_ticket(self):
        gate = RoomGate(['a'], capacity=1)
        stop = threading.Event()
        def waiter():
            with gate.room('a'):
                return gate.acquire(timeout=5, cancelled=stop)
        with ThreadPoolExecutor(1) as pool, gate.room('a'):
            self.assertTrue(gate.acquire(timeout=0))
            job = pool.submit(waiter)
            deadline = time.monotonic()+1
            while not gate.waiting and not job.done() and time.monotonic() < deadline:
                time.sleep(.001)
            stop.set()
            self.assertFalse(job.result(timeout=1))
            self.assertEqual(gate.waiting, 0)
            gate.release()
            self.assertFalse(gate.acquire(timeout=0, cancelled=stop))
            self.assertTrue(gate.acquire(timeout=0))


if __name__ == '__main__':
    unittest.main()
