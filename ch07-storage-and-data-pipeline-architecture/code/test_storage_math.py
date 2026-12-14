"""Check the arithmetic that Chapter 7 prints, so the text cannot drift from the math."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storage_math as sm  # noqa: E402


class Chapter7StorageMathTest(unittest.TestCase):
    def test_checkpoint_is_182_gb(self):
        self.assertAlmostEqual(sm.checkpoint_gb(), 182.0)

    def test_story_read_demand_is_small(self):
        self.assertAlmostEqual(sm.story_read_gb_s(), 0.82, places=2)
        self.assertEqual(sm.story_file_opens_per_s(), 20480)

    def test_checkpoint_burst_beats_steady_reads(self):
        self.assertGreater(sm.checkpoint_burst_gb_s(), 10 * sm.story_read_gb_s())

    def test_stalls_match_chapter(self):
        self.assertEqual(round(sm.stall_seconds_single_writer()), 121)
        self.assertEqual(round(sm.stall_seconds_sharded()), 6)

    def test_young_interval_and_overhead(self):
        self.assertEqual(round(sm.young_interval_seconds(sm.stall_seconds_sharded()) / 60), 14)
        base = sm.overhead_fraction(sm.stall_seconds_single_writer(), 30 * 60.0)
        self.assertAlmostEqual(base, 0.083, places=3)

    def test_overhead_is_minimal_at_young_interval(self):
        cost = 6.0
        best = sm.young_interval_seconds(cost)
        at_best = sm.overhead_fraction(cost, best)
        self.assertLess(at_best, sm.overhead_fraction(cost, best * 0.5))
        self.assertLess(at_best, sm.overhead_fraction(cost, best * 2.0))

    def test_storage_tax_before_and_after(self):
        before = sm.useful_share(sm.STEP_STARVED_S, sm.stall_seconds_single_writer(), 30 * 60.0)
        after = sm.useful_share(sm.STEP_FIXED_S, sm.ASYNC_SNAPSHOT_STALL_S, 10 * 60.0)
        self.assertAlmostEqual(1 - before, 0.427, places=3)
        self.assertAlmostEqual(1 - after, 0.054, places=3)
        self.assertAlmostEqual(sm.gpu_hours_recovered(), 137000, delta=1000)

    def test_lustre_sizing_uses_half_rate_writes(self):
        self.assertAlmostEqual(sm.lustre_tb_for_write(18.2, 500), 72.8, places=1)

    def test_kv_cache_size_per_token_and_sequence(self):
        self.assertEqual(sm.kv_bytes_per_token(), 819200)
        self.assertEqual(sm.kv_bytes_per_token(sm.KV_HEADS_GROUPED), 163840)
        self.assertAlmostEqual(sm.kv_gb(8192), 6.7, places=1)

    def test_grouped_heads_fit_five_times_more_sequences(self):
        self.assertEqual(sm.sequences_in_hbm(8192), 8)
        self.assertEqual(sm.sequences_in_hbm(8192, sm.KV_HEADS_GROUPED), 40)

    def test_loading_beats_recompute_only_when_the_tier_is_fast_enough(self):
        recompute = sm.recompute_ms_per_token()
        self.assertAlmostEqual(recompute, 0.13, places=2)
        self.assertLess(sm.load_ms_per_token(7.0), recompute)  # NVMe, full heads: a near tie
        self.assertGreater(sm.load_ms_per_token(3.0), recompute)  # shared file system, full heads
        self.assertLess(sm.load_ms_per_token(3.0, sm.KV_HEADS_GROUPED), recompute)


if __name__ == "__main__":
    unittest.main()
