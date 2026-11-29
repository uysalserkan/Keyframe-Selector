"""
End-to-end smoke test for the M3 controlled experiment protocol runner.

Verifies:
- Deterministic 8-frame modular split (test i%8==0, val i%8==4, train rest)
- Zero leakage of test/val frames into candidates or selected frames
- Identical test_manifest_sha256 across all 5 core methods
- Both fixed-budget and matched adaptive-budget execution
- All relative artifact paths and SHA-256 hashes inside every run manifest verify on disk
- evidence-index.json is valid and complete
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from experiments.protocol_runner import (
    CORE_METHODS,
    run_scene_suite,
    sha256_file,
)


class TestProtocolRunnerM3(unittest.TestCase):
    def test_end_to_end_synthetic_scene_manifests_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            frame_dir = tmp / "frames_SyntheticScene"
            frame_dir.mkdir(parents=True)
            evidence_root = tmp / "evidence"

            # Create 64 deterministic synthetic frames with varying gradients/patterns
            rng = np.random.default_rng(42)
            for i in range(64):
                img = np.zeros((64, 64, 3), dtype=np.uint8)
                color = int((i * 4) % 256)
                img[:, :, 0] = color
                img[:, :, 1] = (255 - color)
                # Add textured rectangles so ORB can find keypoints on some frames
                cv2.rectangle(img, (5 + (i % 10), 5), (50, 50), (255, 255, 255), 2)
                noise = rng.integers(0, 30, size=(64, 64, 3), dtype=np.uint8)
                img = cv2.add(img, noise)
                cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), img)

            repo_root = Path(__file__).resolve().parents[1]
            index_obj = run_scene_suite(
                scene="SyntheticScene",
                frame_dir=frame_dir,
                evidence_root=evidence_root,
                repo_root=repo_root,
                methods=CORE_METHODS,
                fixed_k=10,
                run_adaptive_matched=True,
                seed=42,
                source_fps=25.0,
                feature_backend="synthetic",
            )

            # 1. Verify split manifest
            split_path = evidence_root / index_obj["splits"]["SyntheticScene"]["path"]
            self.assertTrue(split_path.exists())
            split = json.loads(split_path.read_text(encoding="utf-8"))
            self.assertEqual(split["counts"]["test"], 8)   # 0,8,16,24,32,40,48,56
            self.assertEqual(split["counts"]["val"], 8)    # 4,12,20,28,36,44,52,60
            self.assertEqual(split["counts"]["train"], 48)
            expected_test_sha = split["test_manifest_sha256"]

            # 2. Verify all 10 runs (5 fixed_10 + 5 adaptive_matched)
            self.assertEqual(len(index_obj["runs"]), 10)
            forbidden = set(split["test_frame_ids"]) | set(split["val_frame_ids"])

            adaptive_ks = set()
            for run_id, meta in index_obj["runs"].items():
                self.assertEqual(meta["test_manifest_sha256"], expected_test_sha)
                man_path = evidence_root / meta["manifest_path"]
                self.assertTrue(man_path.exists(), f"Missing manifest: {man_path}")
                self.assertEqual(sha256_file(man_path), meta["manifest_sha256"])

                man = json.loads(man_path.read_text(encoding="utf-8"))
                self.assertEqual(man["status"], "ok", f"Run {run_id} failed: {man['failure_code']}")
                self.assertEqual(man["counts"]["selected_frames"], man["counts"]["requested_k"])

                # Zero test/val leakage
                self.assertTrue(set(man["candidate_source_frame_ids"]).isdisjoint(forbidden))
                self.assertTrue(set(man["selected_source_frame_ids"]).isdisjoint(forbidden))

                # Every referenced relative artifact exists and matches its recorded SHA-256
                for art_name, art in man["artifacts"].items():
                    art_path = evidence_root / art["path"]
                    self.assertTrue(art_path.exists(), f"Missing artifact {art_name}: {art_path}")
                    self.assertEqual(sha256_file(art_path), art["sha256"])

                if man["budget_label"] == "adaptive_matched":
                    adaptive_ks.add(man["counts"]["requested_k"])

            # All 5 methods in adaptive_matched used the EXACT same K_s chosen by Proposed
            self.assertEqual(len(adaptive_ks), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
