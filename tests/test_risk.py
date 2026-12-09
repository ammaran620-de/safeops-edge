import math
import unittest

from edge_engine import (
    MotionState,
    EventDebouncer,
    ZoneDwellTracker,
    point_in_polygon,
    time_to_safety_envelope,
    score_interaction,
)


class SafetyEnvelopeTests(unittest.TestCase):
    def test_closing_tracks_enter_envelope(self):
        worker = MotionState(x_m=0, y_m=0, vx_mps=0, vy_mps=0, track_id="P1")
        forklift = MotionState(x_m=10, y_m=0, vx_mps=-2, vy_mps=0, track_id="F1")
        result = time_to_safety_envelope(worker, forklift, envelope_radius_m=2, horizon_s=10)
        self.assertAlmostEqual(result.distance_m, 10)
        self.assertAlmostEqual(result.time_to_envelope_s, 4.0)
        self.assertAlmostEqual(result.closing_speed_mps, 2.0)
        self.assertFalse(result.currently_inside)

    def test_diverging_tracks_do_not_trigger_future_entry(self):
        subject = MotionState(0, 0, -1, 0)
        equipment = MotionState(5, 0, 1, 0)
        result = time_to_safety_envelope(subject, equipment, 1.5, 10)
        self.assertIsNone(result.time_to_envelope_s)

    def test_already_inside_envelope_is_immediate(self):
        result = time_to_safety_envelope(MotionState(0, 0, 0, 0), MotionState(1, 0, 0, 0), 2)
        self.assertTrue(result.currently_inside)
        self.assertEqual(result.time_to_envelope_s, 0.0)

    def test_invalid_radius_and_horizon_are_rejected(self):
        a, b = MotionState(0, 0, 0, 0), MotionState(1, 0, 0, 0)
        for radius, horizon in ((0, 10), (1, 0), (math.inf, 10), (1, math.nan)):
            with self.subTest(radius=radius, horizon=horizon), self.assertRaises(ValueError):
                time_to_safety_envelope(a, b, radius, horizon)

    def test_non_finite_motion_is_rejected(self):
        with self.assertRaises(ValueError):
            MotionState(0, 0, float("nan"), 0)
        with self.assertRaises(TypeError):
            MotionState(0, 0, True, 0)


class RuleTests(unittest.TestCase):
    def test_weighted_score_is_bounded_and_explainable(self):
        result = score_interaction(proximity=1, closing_velocity=.8, zone_context=.7, persistence=.6, visual_confidence=.9)
        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)
        self.assertEqual(result["interpretation"], "review_priority_not_probability")
        self.assertIn("proximity", result["components"])

    def test_score_rejects_invalid_factor(self):
        with self.assertRaises(ValueError):
            score_interaction(proximity=1.1, closing_velocity=.8, zone_context=.7, persistence=.6, visual_confidence=.9)
        with self.assertRaises(ValueError):
            score_interaction(proximity=float("nan"), closing_velocity=.8, zone_context=.7, persistence=.6, visual_confidence=.9)

    def test_event_debounce_requires_persistence_and_emits_once(self):
        debouncer = EventDebouncer(confirmation_s=1.0, clear_s=.5)
        self.assertFalse(debouncer.update(True, 0.0))
        self.assertFalse(debouncer.update(True, .6))
        self.assertTrue(debouncer.update(True, 1.1))
        self.assertFalse(debouncer.update(True, 1.5))
        self.assertFalse(debouncer.update(False, 2.0))
        self.assertFalse(debouncer.update(False, 2.6))
        self.assertFalse(debouncer.update(True, 3.0))
        self.assertTrue(debouncer.update(True, 4.1))

    def test_event_debouncer_rejects_clock_regression(self):
        debouncer = EventDebouncer(confirmation_s=1.0)
        debouncer.update(True, 2.0)
        with self.assertRaises(ValueError):
            debouncer.update(True, 1.9)

    def test_zero_clear_window_resets_on_first_clear_sample(self):
        debouncer = EventDebouncer(confirmation_s=1.0, clear_s=0.0)
        self.assertFalse(debouncer.update(True, 0.0))
        self.assertTrue(debouncer.update(True, 1.0))
        self.assertFalse(debouncer.update(False, 1.1))
        self.assertFalse(debouncer.update(True, 1.2))

    def test_zone_dwell_emits_once_until_track_exits(self):
        polygon = [(0, 0), (10, 0), (10, 10), (0, 10)]
        tracker = ZoneDwellTracker(polygon, dwell_threshold_s=2.0)
        self.assertFalse(tracker.update("P1", (5, 5), 0.0))
        self.assertFalse(tracker.update("P1", (5, 5), 1.0))
        self.assertTrue(tracker.update("P1", (5, 5), 2.1))
        self.assertFalse(tracker.update("P1", (5, 5), 3.0))
        self.assertFalse(tracker.update("P1", (20, 5), 4.0))
        self.assertFalse(tracker.update("P1", (5, 5), 5.0))

    def test_zone_dwell_rejects_per_track_clock_regression(self):
        tracker = ZoneDwellTracker([(0, 0), (10, 0), (10, 10), (0, 10)], 2.0)
        tracker.update("P1", (5, 5), 3.0)
        with self.assertRaises(ValueError):
            tracker.update("P1", (5, 5), 2.0)

    def test_point_in_polygon_and_boundary(self):
        polygon = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assertTrue(point_in_polygon((5, 5), polygon))
        self.assertFalse(point_in_polygon((15, 5), polygon))
        self.assertTrue(point_in_polygon((0, 5), polygon))
        with self.assertRaises(ValueError):
            point_in_polygon((math.nan, 5), polygon)


if __name__ == "__main__":
    unittest.main()
