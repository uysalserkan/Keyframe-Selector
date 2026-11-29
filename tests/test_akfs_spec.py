"""
Unit verification tests for the frozen AKFS specification (M2 gate).

Covers:
- RP-01: Adaptive sampling (probability-normalized chi-square in [0, 2],
         last-accepted-candidate reference, constant sequence, fail-fast decode).
- RP-04: 32-component PCA marginal entropy budget and clamping/fallback behavior.
- RP-05: ORB/RANSAC geometry aggregation (interior, endpoints, N=1).
- VB-03: Kernel symmetry, PSD guarantee, L_{ii} = q_i^2.
- VB-04: Convex combination preserves visual similarity for distant identical frames
         (contrasted with temporal Hadamard suppression).
- RP-06: MaxGapSet precheck, exact gap compliance |i-j| >= 3, deterministic tie-breaking,
         greedy stall triggering DP GapFill fallback, and explicit infeasibility.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from keyframe_selection.akfs_spec import (
    AKFSSpecConfig,
    aggregate_frame_geometry_scores,
    build_quality_dpp_kernel,
    compute_normalized_grayscale_histogram,
    compute_quality_scores,
    compute_temporal_change_signal,
    estimate_entropy_budget,
    gap_fill_dp,
    l2_normalize_features,
    max_gap_set_size,
    select_adaptive_candidates,
    select_gap_aware_map,
    symmetric_chi_square_distance,
)


class TestAdaptiveSamplingRP01(unittest.TestCase):
    def test_chi_square_bounded_in_zero_two(self):
        img_black = np.zeros((32, 32, 3), dtype=np.uint8)
        img_white = np.full((32, 32, 3), 255, dtype=np.uint8)
        h0 = compute_normalized_grayscale_histogram(img_black)
        h1 = compute_normalized_grayscale_histogram(img_white)
        self.assertAlmostEqual(float(h0.sum()), 1.0, places=10)
        self.assertAlmostEqual(float(h1.sum()), 1.0, places=10)
        d = symmetric_chi_square_distance(h0, h1)
        self.assertGreaterEqual(d, 0.0)
        self.assertLessEqual(d, 2.0)
        self.assertAlmostEqual(d, 2.0, places=6)
        self.assertAlmostEqual(symmetric_chi_square_distance(h0, h0), 0.0, places=10)

    def test_constant_sequence_yields_regular_grid_and_last_frame(self):
        cfg = AKFSSpecConfig(candidate_grid_fps=25.0, hist_threshold=0.25)
        frame = np.full((16, 16, 3), 120, dtype=np.uint8)
        frames = [frame.copy() for _ in range(11)]
        # source_fps=50 -> stride=2 -> grid indices 0,2,4,6,8,10
        cand, dists = select_adaptive_candidates(frames, source_fps=50.0, config=cfg)
        self.assertEqual(cand, [0, 2, 4, 6, 8, 10])
        self.assertTrue(all(d < 1e-9 for d in dists))

    def test_last_accepted_candidate_reference_and_change_trigger(self):
        cfg = AKFSSpecConfig(candidate_grid_fps=25.0, hist_threshold=0.25)
        f_dark = np.full((16, 16, 3), 10, dtype=np.uint8)
        f_bright = np.full((16, 16, 3), 240, dtype=np.uint8)
        # source_fps=100 -> stride=4; frame 2 has huge change vs frame 0 -> accepted!
        frames = [f_dark, f_dark, f_bright, f_bright, f_bright, f_bright]
        cand, _ = select_adaptive_candidates(frames, source_fps=100.0, config=cfg)
        self.assertIn(0, cand)
        self.assertIn(2, cand)  # change triggered
        self.assertIn(4, cand)  # grid
        self.assertIn(5, cand)  # last frame always included

    def test_decode_failure_raises_no_silent_shift(self):
        f = np.zeros((16, 16, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            select_adaptive_candidates([f, None, f], source_fps=25.0)


class TestTemporalAndGeometryRP05(unittest.TestCase):
    def test_temporal_change_and_normalization(self):
        raw = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        X = l2_normalize_features(raw)
        deltas, delta_tilde, nu, cps = compute_temporal_change_signal(X)
        self.assertAlmostEqual(deltas[0], 0.0, places=8)
        self.assertAlmostEqual(deltas[1], 0.0, places=8)
        self.assertAlmostEqual(deltas[2], 1.0, places=6)
        self.assertTrue(np.all((delta_tilde >= 0.0) & (delta_tilde <= 1.0)))
        self.assertGreater(nu, 0.0)
        # index 2 has preceding non-change run length 2 (indices 0, 1) -> valid change point
        self.assertIn(2, cps.tolist())

    def test_geometry_aggregation_endpoints_and_single_frame(self):
        self.assertEqual(aggregate_frame_geometry_scores([], 1).tolist(), [0.0])
        g = aggregate_frame_geometry_scores([0.2, 0.6, 1.0], 4)
        np.testing.assert_allclose(g, [0.2, 0.4, 0.8, 1.0], atol=1e-12)


class TestEntropyBudgetRP04(unittest.TestCase):
    def test_entropy_budget_bounds_and_logging(self):
        rng = np.random.default_rng(42)
        X = l2_normalize_features(rng.normal(size=(80, 64)))
        dt = np.linspace(0.0, 1.0, 80)
        g = np.full(80, 0.5)
        res = estimate_entropy_budget(X, dt, g)
        self.assertGreaterEqual(res.entropy_H, 0.0)
        self.assertLessEqual(res.entropy_H, 1.0)
        self.assertGreaterEqual(res.k_final, 10)
        self.assertLessEqual(res.k_final, 80)
        self.assertIsNone(res.fallback_reason)

    def test_entropy_budget_small_n_fallback(self):
        X = np.ones((1, 8), dtype=np.float64)
        res = estimate_entropy_budget(X, np.array([0.0]), np.array([0.0]))
        self.assertEqual(res.k_final, 1)
        self.assertEqual(res.fallback_reason, "insufficient_candidates_for_pca")


class TestQualityKernelVB03VB04(unittest.TestCase):
    def test_kernel_symmetry_psd_and_diagonal_quality(self):
        rng = np.random.default_rng(7)
        X = l2_normalize_features(rng.normal(size=(30, 32)))
        dt = rng.uniform(0.0, 1.0, size=30)
        g = rng.uniform(0.0, 1.0, size=30)
        q = compute_quality_scores(dt, g)
        t = np.linspace(0.0, 10.0, 30)

        S, L, diag = build_quality_dpp_kernel(X, q, t)
        self.assertLess(diag.max_asymmetry, 1e-12)
        np.testing.assert_allclose(S, S.T, atol=1e-12)
        np.testing.assert_allclose(L, L.T, atol=1e-12)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(S)[0]), -1e-8)
        self.assertGreaterEqual(diag.min_eigval_L, -1e-8)
        np.testing.assert_allclose(np.diag(L), q ** 2, atol=1e-10)

    def test_convex_fusion_preserves_long_range_visual_redundancy_vb04(self):
        # Frame 0 and Frame 19 are visually identical but maximally separated in time.
        rng = np.random.default_rng(123)
        X = l2_normalize_features(rng.normal(size=(20, 16)))
        X[19] = X[0].copy()
        q = np.ones(20, dtype=np.float64)
        t = np.linspace(0.0, 100.0, 20)

        S, _, _ = build_quality_dpp_kernel(X, q, t)
        # Under convex combination S = 0.75 K_v + 0.25 K_t, K_v(0,19) = 1.0 -> S(0,19) >= 0.75
        self.assertGreaterEqual(S[0, 19], 0.75)
        # Under Hadamard product, K_t(0,19) = exp(-1/(2*0.25^2)) = exp(-8) ~ 0.000335 -> suppressed!
        hadamard_sim = np.exp(-1.0 / (2.0 * (0.25 ** 2)))
        self.assertLess(hadamard_sim, 0.001)


class TestDeterministicSelectionRP06(unittest.TestCase):
    def test_max_gap_set_exactness(self):
        # For gap=3: N=1->1, N=3->1, N=4->2 ({0,3}), N=7->3 ({0,3,6})
        self.assertEqual(max_gap_set_size(1, 3), 1)
        self.assertEqual(max_gap_set_size(3, 3), 1)
        self.assertEqual(max_gap_set_size(4, 3), 2)
        self.assertEqual(max_gap_set_size(7, 3), 3)

    def test_infeasible_when_k_exceeds_n_or_gap_capacity(self):
        L = np.eye(6, dtype=np.float64)
        q = np.ones(6, dtype=np.float64)
        out_over_n = select_gap_aware_map(L, q, k=7)
        self.assertFalse(out_over_n.feasible)
        self.assertIn("exceeds_candidates", out_over_n.infeasible_reason or "")

        # N=6, gap=3 -> max valid set size is 2 ({0,3} or {1,4} or {2,5}); K=3 is infeasible
        out_gap = select_gap_aware_map(L, q, k=3)
        self.assertFalse(out_gap.feasible)
        self.assertIn("no_gap_compatible_set", out_gap.infeasible_reason or "")

    def test_deterministic_tie_breaking_quality_then_index(self):
        # Diagonal L with identical gains for indices 0 and 4; index 4 has same L_ii but
        # test pure index tie-break when q is identical.
        L = np.eye(10, dtype=np.float64)
        q = np.ones(10, dtype=np.float64)
        out = select_gap_aware_map(L, q, k=3)
        self.assertTrue(out.feasible)
        self.assertFalse(out.used_fallback)
        # Smallest index wins every tie with gap=3 -> [0, 3, 6]
        self.assertEqual(out.indices.tolist(), [0, 3, 6])

    def test_greedy_stall_triggers_dp_gapfill_fallback(self):
        # N=7, K=3, gap=3 -> ONLY valid 3-set is {0, 3, 6}.
        # Give index 1 the highest diagonal quality so greedy picks 1 first,
        # which blocks 0, 2, 3 -> leaving only {4, 5, 6} (at most 1 more item) -> greedy stalls!
        q = np.array([0.5, 0.99, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        L = np.diag(q ** 2)
        out = select_gap_aware_map(L, q, k=3)
        self.assertTrue(out.feasible)
        self.assertTrue(out.used_fallback)
        self.assertEqual(out.indices.tolist(), [0, 3, 6])
        self.assertTrue(np.all(np.diff(out.indices) >= 3))

    def test_gap_compliance_strictly_at_least_3_no_off_by_one(self):
        # Verify |i - j| == 3 IS allowed (legacy selector had off-by-one requiring >= 4).
        q = np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float64)
        L = np.diag(q ** 2)
        out = select_gap_aware_map(L, q, k=2)
        self.assertTrue(out.feasible)
        self.assertEqual(out.indices.tolist(), [0, 3])
        self.assertEqual(int(out.indices[1] - out.indices[0]), 3)

    def test_dp_gapfill_lexicographic_tie_break(self):
        # N=5, K=2, gap=3 -> valid pairs: (0,3), (0,4), (1,4). Equal q -> (0,3) wins.
        q = np.ones(5, dtype=np.float64)
        res = gap_fill_dp(q, k=2, min_gap=3)
        self.assertIsNotNone(res)
        self.assertEqual(res.tolist(), [0, 3])  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main(verbosity=2)
