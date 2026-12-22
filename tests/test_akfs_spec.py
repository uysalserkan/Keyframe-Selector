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
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from keyframe_selection.akfs_spec import (
    AKFSSpecConfig,
    aggregate_frame_geometry_scores,
    build_quality_dpp_kernel,
    compute_normalized_grayscale_histogram,
    compute_pair_geometry_score,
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

    def test_cholesky_map_matches_bruteforce_slogdet_exactly(self):
        def _bruteforce(L: np.ndarray, q: np.ndarray, k: int, min_gap: int = 3, tol: float = 1e-12):
            n = L.shape[0]
            selected = []
            cur_logdet = 0.0
            for _ in range(k):
                eligible = [i for i in range(n) if all(abs(i - j) >= min_gap for j in selected)]
                if not eligible:
                    return None
                best_idx = -1
                best_gain = -np.inf
                best_q = -np.inf
                best_new = -np.inf
                for idx in eligible:
                    if not selected:
                        val = float(L[idx, idx])
                        if val <= 0.0:
                            continue
                        new_ld = float(np.log(val))
                        gain = new_ld
                    else:
                        sub = L[np.ix_(selected + [idx], selected + [idx])]
                        sign, ld = np.linalg.slogdet(sub)
                        if sign <= 0.0 or not np.isfinite(ld):
                            continue
                        new_ld = float(ld)
                        gain = new_ld - cur_logdet
                    better = (
                        best_idx == -1
                        or gain > best_gain + tol
                        or (abs(gain - best_gain) <= tol and (
                            float(q[idx]) > best_q + tol
                            or (abs(float(q[idx]) - best_q) <= tol and idx < best_idx)
                        ))
                    )
                    if better:
                        best_idx, best_gain, best_q, best_new = idx, gain, float(q[idx]), new_ld
                if best_idx < 0:
                    return None
                selected.append(best_idx)
                cur_logdet = best_new
            return np.sort(np.asarray(selected, dtype=np.int64))

        rng = np.random.default_rng(99)
        for trial in range(5):
            X = l2_normalize_features(rng.normal(size=(25, 16)))
            q = compute_quality_scores(rng.uniform(0, 1, 25), rng.uniform(0, 1, 25))
            _, L, _ = build_quality_dpp_kernel(X, q, np.linspace(0, 10, 25))
            out = select_gap_aware_map(L, q, k=6)
            ref = _bruteforce(L, q, k=6)
            self.assertTrue(out.feasible, f"trial {trial} should be feasible")
            self.assertIsNotNone(ref)
            self.assertEqual(out.indices.tolist(), ref.tolist())  # type: ignore[union-attr]

        # Low-rank PSD kernel (rank 3 < k=5) exercises direct slogdet fallback path
        B = rng.normal(size=(18, 3))
        L_lr = B @ B.T + 1e-13 * np.eye(18)
        q_lr = np.ones(18, dtype=np.float64)
        out_lr = select_gap_aware_map(L_lr, q_lr, k=5)
        ref_lr = _bruteforce(L_lr, q_lr, k=5)
        if ref_lr is None:
            self.assertFalse(out_lr.feasible)
        else:
            self.assertTrue(out_lr.feasible)
            self.assertEqual(out_lr.indices.tolist(), ref_lr.tolist())

    def test_cholesky_map_scales_fast_o_nk2(self):
        rng = np.random.default_rng(7)
        X = l2_normalize_features(rng.normal(size=(250, 32)))
        q = compute_quality_scores(rng.uniform(0, 1, 250), rng.uniform(0, 1, 250))
        _, L, _ = build_quality_dpp_kernel(X, q, np.linspace(0, 50, 250))
        t0 = time.perf_counter()
        out = select_gap_aware_map(L, q, k=50)
        elapsed = time.perf_counter() - t0
        self.assertTrue(out.feasible)
        self.assertEqual(len(out.indices), 50)
        self.assertTrue(np.all(np.diff(out.indices) >= 3))
        self.assertLess(elapsed, 0.5)


class TestOpenCVGeometryAndPipelineIntegration(unittest.TestCase):
    @staticmethod
    def _make_textured_frame(seed: int, shift_x: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        base = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(90):
            x0 = int(rng.integers(10, 280))
            y0 = int(rng.integers(10, 200))
            w = int(rng.integers(12, 35))
            h = int(rng.integers(12, 35))
            col = [int(c) for c in rng.integers(40, 250, size=3)]
            cv2.rectangle(base, (x0, y0), (x0 + w, y0 + h), col, -1)
            cv2.circle(base, (x0 + w // 2, y0 + h // 2), 4, (255, 255, 255), -1)
        if shift_x != 0:
            M = np.float32([[1, 0, shift_x], [0, 1, 2]])
            base = cv2.warpAffine(base, M, (320, 240))
        return base

    def test_pair_geometry_score_opencv_textured_and_degenerate(self):
        img_a = self._make_textured_frame(seed=10, shift_x=0)
        img_b = self._make_textured_frame(seed=10, shift_x=10)
        a_j, n_ratio, inliers = compute_pair_geometry_score(img_a, img_b)
        self.assertGreater(a_j, 0.0)
        self.assertLessEqual(a_j, 1.0)
        self.assertGreaterEqual(n_ratio, 20)
        self.assertGreaterEqual(inliers, 8)

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(compute_pair_geometry_score(blank, blank), (0.0, 0, 0))
        self.assertEqual(compute_pair_geometry_score(img_a, None), (0.0, 0, 0))

    def test_frame_sampler_spec_mode_fail_fast_on_corrupt_file(self):
        from keyframe_selection.config import FrameSamplingConfig
        from keyframe_selection.frame_sampling import FrameSampler

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            cv2.imwrite(str(d / "frame_0000.png"), self._make_textured_frame(1))
            (d / "frame_0001.png").write_bytes(b"not-a-valid-png")
            sampler = FrameSampler(
                FrameSamplingConfig(
                    fps=25.0,
                    use_spec_adaptive=True,
                    fail_on_decode_error=True,
                    parallel_load_frames=False,
                )
            )
            with self.assertRaises(ValueError):
                sampler.load_frames_from_directory(d, video_fps=25.0)

    def test_pipeline_akfs_spec_end_to_end_matches_reference_spec(self):
        from keyframe_selection.config import PipelineConfig
        from keyframe_selection.pipeline import KeyframeSelectionPipeline
        from keyframe_selection.types import EmbeddingBatch
        from keyframe_selection.utils.io import load_config

        repo_root = Path(__file__).resolve().parent.parent
        cfg_dict = load_config(repo_root / "configs" / "config.akfs_spec.yaml")
        cfg = PipelineConfig.from_dict(cfg_dict)
        self.assertEqual(cfg.pipeline_objective, "akfs_spec")
        self.assertFalse(cfg.use_temporal_encoding)
        self.assertEqual(cfg.dpp_kernel.combine_method, "convex")
        self.assertTrue(cfg.selector.use_spec_map)

        rng = np.random.default_rng(2026)
        raw_feats = rng.normal(size=(32, 768)).astype(np.float32)

        class _MockEncoder:
            def encode(self, frame_batch, add_temporal=False):
                assert not add_temporal
                return EmbeddingBatch(
                    embeddings=raw_feats[: len(frame_batch)].copy(),
                    temporal_embeddings=None,
                    timestamps=frame_batch.timestamps,
                    frame_indices=np.array([f.frame_index for f in frame_batch.frames], dtype=np.int64),
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            frames_dir = tmp / "frames"
            out_dir = tmp / "out"
            frames_dir.mkdir()
            imgs = [self._make_textured_frame(seed=100 + i, shift_x=(i % 4) * 6) for i in range(32)]
            for i, img in enumerate(imgs):
                cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), img)

            cfg.save_intermediate = True
            pipeline = KeyframeSelectionPipeline(cfg)
            pipeline._image_encoder = _MockEncoder()  # type: ignore[assignment]
            cv2.setRNGSeed(0)
            res = pipeline.run(frame_dir=frames_dir, output_dir=out_dir)

            self.assertTrue(res.keyframes.feasible)
            # Direct reference computation via akfs_spec
            cands, _ = select_adaptive_candidates(res.frame_batch.images, source_fps=None)  # type: ignore[union-attr]
            X_ref = l2_normalize_features(raw_feats[: len(cands)].astype(np.float32))
            _, dt_ref, _, _ = compute_temporal_change_signal(X_ref)
            cv2.setRNGSeed(0)
            pair_scores = [
                compute_pair_geometry_score(
                    res.frame_batch.images[j],  # type: ignore[union-attr]
                    res.frame_batch.images[j + 1],  # type: ignore[union-attr]
                )[0]
                for j in range(len(cands) - 1)
            ]
            g_ref = aggregate_frame_geometry_scores(pair_scores, len(cands))
            q_ref = compute_quality_scores(dt_ref, g_ref)
            b_ref = estimate_entropy_budget(X_ref, dt_ref, g_ref)
            _, L_ref, _ = build_quality_dpp_kernel(X_ref, q_ref, res.frame_batch.timestamps)  # type: ignore[union-attr]
            out_ref = select_gap_aware_map(L_ref, q_ref, b_ref.k_final)

            self.assertEqual(res.entropy_result.recommended_k, b_ref.k_final)  # type: ignore[union-attr]
            np.testing.assert_allclose(res.embedding_batch.quality_scores, q_ref, atol=1e-7)  # type: ignore[union-attr]
            np.testing.assert_allclose(res.dpp_kernel.kernel, L_ref, atol=1e-6)  # type: ignore[union-attr]
            self.assertEqual(res.keyframes.indices.tolist(), out_ref.indices.tolist())

            # Explicit infeasibility when fixed_k exceeds N
            cfg_inf = PipelineConfig.from_dict(cfg_dict)
            cfg_inf.selector.fixed_k = 200
            pipe_inf = KeyframeSelectionPipeline(cfg_inf)
            pipe_inf._image_encoder = _MockEncoder()  # type: ignore[assignment]
            res_inf = pipe_inf.run(frame_dir=frames_dir, output_dir=tmp / "out_inf")
            self.assertFalse(res_inf.keyframes.feasible)
            self.assertEqual(len(res_inf.keyframes.indices), 0)
            saved_meta = json.loads((tmp / "out_inf" / "keyframes.json").read_text())
            self.assertFalse(saved_meta["feasible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
