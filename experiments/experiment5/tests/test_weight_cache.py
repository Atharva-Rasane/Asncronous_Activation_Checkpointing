import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weight_cache import WeightCache


class FakeBackend:
    def __init__(self):
        self.live = {}
        self.events = []
        self.peak_live = 0

    def request(self, group):
        assert group not in self.live
        ticket = object()
        self.live[group] = (ticket, False)
        self.events.append(("request", group))
        self.peak_live = max(self.peak_live, len(self.live))
        return ticket

    def wait(self, ticket):
        group = next(group for group, (handle, _) in self.live.items() if handle is ticket)
        assert not self.live[group][1]
        self.live[group] = (ticket, True)
        self.events.append(("wait", group))

    def release(self, group, ticket):
        assert self.live.pop(group) == (ticket, True)
        self.events.append(("release", group))


class WeightCacheTest(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.cache = WeightCache(self.backend.request, self.backend.wait, self.backend.release)

    def test_prefetches_nonadjacent_groups_under_four_slot_limit(self):
        order = [12, 27, 8, 19, 3, 5]
        self.cache.begin(order)
        self.assertEqual(self.backend.events, [("request", group) for group in order[:4]])
        for group in order:
            with self.cache.use(group):
                self.assertTrue(self.backend.live[group][1])
                self.assertLessEqual(len(self.backend.live), 4)

        self.assertEqual(self.cache.peak_slots, 4)
        self.assertEqual(self.backend.peak_live, 4)
        self.assertEqual([group for kind, group in self.backend.events if kind == "request"], order)
        self.assertEqual(self.backend.live, {})
        self.assertLess(self.backend.events.index(("release", 12)), self.backend.events.index(("request", 3)))

    def test_reuses_group_that_is_still_in_lookahead(self):
        order = [12, 27, 12, 8]
        self.cache.begin(order)
        for group in order:
            with self.cache.use(group):
                pass
        self.assertEqual(self.backend.events.count(("request", 12)), 1)
        self.assertEqual(self.backend.events.count(("wait", 12)), 1)

    def test_order_mismatch_does_not_consume_or_drop_slots(self):
        self.cache.begin([12, 27])
        with self.assertRaisesRegex(RuntimeError, "expected 12"):
            with self.cache.use(27):
                self.fail("An out-of-order consumer must not execute")
        with self.cache.use(12):
            pass
        self.cache.close()
        self.assertEqual(self.backend.live, {})

    def test_consumer_error_drains_and_releases_outstanding_requests(self):
        self.cache.begin([12, 27, 8, 19, 3])
        with self.assertRaisesRegex(ValueError, "bad replay"):
            with self.cache.use(12):
                raise ValueError("bad replay")
        self.assertEqual(self.backend.live, {})
        self.assertNotIn(("request", 3), self.backend.events)
        self.cache.begin([27])
        with self.cache.use(27):
            pass


if __name__ == "__main__":
    unittest.main()
