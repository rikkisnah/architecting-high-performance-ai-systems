"""Check the arithmetic that Chapter 13 prints, so the text cannot drift from the math."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_math as cm  # noqa: E402


class Chapter13CostMathTest(unittest.TestCase):
    def test_paid_gpu_hour_is_one_sixty(self):
        self.assertAlmostEqual(cm.capex_per_gpu_hour(), 1.00, places=2)
        self.assertAlmostEqual(cm.power_per_gpu_hour(), 0.10, places=2)
        self.assertAlmostEqual(cm.ops_per_gpu_hour(), 0.50, places=2)
        self.assertAlmostEqual(cm.paid_gpu_hour(), 1.60, places=2)

    def test_annual_cost_is_about_seven_million(self):
        self.assertAlmostEqual(cm.annual_cluster_cost() / 1e6, 7.19, places=2)

    def test_useful_share_matches_chapter_7(self):
        self.assertAlmostEqual(cm.job_efficiency_before(), 0.573, places=3)
        self.assertAlmostEqual(cm.job_efficiency_after(), 0.946, places=3)

    def test_price_of_work_halves(self):
        self.assertAlmostEqual(cm.useful_before(), 0.353, places=3)
        self.assertAlmostEqual(cm.useful_after(), 0.791, places=3)
        self.assertAlmostEqual(cm.cost_per_useful_hour(cm.useful_before()), 4.54, places=2)
        self.assertAlmostEqual(cm.cost_per_useful_hour(cm.useful_after()), 2.03, places=2)

    def test_recovery_steps_fall_from_start_to_finish(self):
        costs = [round(c, 2) for _, _, c in cm.recovery_steps()]
        self.assertEqual(costs, [4.54, 2.75, 2.55, 2.03])
        self.assertEqual(costs, sorted(costs, reverse=True))

    def test_bigger_runs_finish_sooner_but_cost_more(self):
        sizes = sorted(cm.SCALING_EFFICIENCY)
        days = [cm.run_days(n) for n in sizes]
        costs = [cm.run_cost(n) for n in sizes]
        self.assertEqual(days, sorted(days, reverse=True))
        self.assertEqual(costs, sorted(costs))
        self.assertAlmostEqual(cm.run_days(512), 29.8, places=1)
        self.assertAlmostEqual(cm.run_cost(2048) / cm.run_cost(512) - 1, 0.216, places=3)

    def test_break_even_held_share(self):
        self.assertAlmostEqual(cm.break_even_held_share(cm.RENT_ON_DEMAND), 0.40, places=2)
        self.assertAlmostEqual(cm.break_even_held_share(cm.RENT_RESERVED), 0.57, places=2)

    def test_owning_was_already_cheaper_per_held_hour(self):
        self.assertAlmostEqual(cm.held_before(), 0.616, places=3)
        self.assertAlmostEqual(cm.held_after(), 0.836, places=3)
        self.assertAlmostEqual(cm.own_cost_per_held_hour(cm.held_before()), 2.60, places=2)
        self.assertAlmostEqual(cm.own_cost_per_held_hour(cm.held_after()), 1.92, places=2)
        self.assertLess(cm.own_cost_per_held_hour(cm.held_before()), cm.RENT_RESERVED)

    def test_run_between_512_and_1024_gpus(self):
        self.assertAlmostEqual(cm.SCALING_EFFICIENCY[1024], 0.83)
        self.assertAlmostEqual(cm.run_days(512) - cm.run_days(1024), 13.7, places=1)
        self.assertAlmostEqual((cm.run_cost(1024) - cm.run_cost(512)) / 1e3, 49.5, places=1)

    def test_four_times_the_servers_needs_four_times_the_power(self):
        self.assertAlmostEqual(cm.it_megawatts(64), 0.65, places=2)
        self.assertAlmostEqual(cm.it_megawatts(256), 2.61, places=2)
        self.assertAlmostEqual(cm.facility_megawatts(256), 3.39, places=2)

    def test_failures_grow_with_gpu_count(self):
        self.assertAlmostEqual(cm.job_mtbf_hours(512), 16.0)
        self.assertAlmostEqual(cm.job_mtbf_hours(2048), 4.0)
        slow = cm.checkpoint_overhead(2048, cm.sm7.stall_seconds_single_writer())
        fast = cm.checkpoint_overhead(2048, cm.sm7.ASYNC_SNAPSHOT_STALL_S)
        self.assertAlmostEqual(slow, 0.130, places=3)
        self.assertAlmostEqual(fast, 0.012, places=3)

    def test_each_step_out_loses_bandwidth(self):
        self.assertGreater(cm.NVLINK_GB_S, cm.NIC_GB_S)
        self.assertGreater(cm.NIC_GB_S, cm.site_link_per_gpu_gb_s())
        self.assertAlmostEqual(cm.site_link_per_gpu_gb_s(), 0.195, places=3)
        self.assertAlmostEqual(cm.fiber_rtt_ms(100), 1.0)
        self.assertAlmostEqual(cm.NVLINK_GB_S / cm.NIC_GB_S, 18.0)
        self.assertAlmostEqual(cm.NIC_GB_S / cm.site_link_per_gpu_gb_s(), 256.0)


if __name__ == "__main__":
    unittest.main()
