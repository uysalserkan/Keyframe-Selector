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
import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from experiments.build_qualitative_panel import build_panel, parse_key_value_arg
from experiments.downstream_colmap_3dgs import (
    build_arg_parser,
    detect_colmap_gpu_flags,
    detect_cuda_arch_list,
    export_qualitative_renders,
    inspect_colmap_sparse_dir,
    patch_diff_gaussian_rasterization_for_modern_cuda,
    patch_gaussian_splatting_reader,
    read_colmap_image_names,
    resolve_data_device,
    update_run_manifest_and_index,
)
from experiments.generate_latex_tables import generate_all_tables
from experiments.protocol_runner import (
    CORE_METHODS,
    create_scene_split_manifest,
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

            # 3. Verify deterministic LaTeX table generation from the verified manifests
            gen_dir = tmp / "generated"
            tables = generate_all_tables(evidence_root, gen_dir)
            self.assertEqual(set(tables.keys()), {"fixed_budget", "adaptive_budget", "ablations", "efficiency", "failures"})
            for tpath in tables.values():
                self.assertTrue(tpath.exists())
                content = tpath.read_text(encoding="utf-8")
                self.assertIn("\\begin{table", content)
                self.assertIn("\\end{table", content)

    def test_canonical_subsampling_and_bounded_test_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            frame_dir = tmp / "raw_scene"
            frame_dir.mkdir()
            ev = tmp / "evidence"
            for i in range(160):
                img = np.full((16, 16, 3), i % 256, dtype=np.uint8)
                cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), img)

            split_manifest, _, _ = create_scene_split_manifest(
                scene="SubScene",
                frame_dir=frame_dir,
                evidence_root=ev,
                source_fps=25.0,
                canonical_max_frames=80,
                max_test_frames=5,
            )
            self.assertEqual(split_manifest["raw_source_frames"], 160)
            self.assertEqual(split_manifest["total_source_frames"], 80)
            self.assertEqual(split_manifest["counts"]["test"], 5)
            self.assertEqual(split_manifest["counts"]["test_unused"], 5)
            self.assertEqual(len(split_manifest["excluded_frame_ids"]), 20)
            tf_file = ev / "splits" / "SubScene" / "test_filenames.txt"
            self.assertTrue(tf_file.exists())
            self.assertEqual(len([ln for ln in tf_file.read_text().splitlines() if ln.strip()]), 5)

    def test_colmap_images_bin_parser_and_sparse_inspection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sparse = Path(tmpdir) / "sparse"
            (sparse / "0").mkdir(parents=True)
            (sparse / "1").mkdir(parents=True)
            (sparse / "0" / "images.bin").write_bytes(struct.pack("<Q", 12) + b"\x00" * 16)
            (sparse / "1" / "images.bin").write_bytes(struct.pack("<Q", 3) + b"\x00" * 16)

            info = inspect_colmap_sparse_dir(sparse)
            self.assertEqual(info["graph_components"], 2)
            self.assertEqual(info["registered_frames"], 12)
            self.assertTrue(str(info["best_model_dir"]).endswith("sparse/0"))

    def test_patch_gaussian_splatting_reader_idempotent(self):
        sample_code = (
            "import os\n"
            "def split_cams(cam_infos, eval, path, llffhold=8):\n"
            "    if eval:\n"
            "        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]\n"
            "        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]\n"
            "    else:\n"
            "        train_cam_infos = cam_infos\n"
            "        test_cam_infos = []\n"
            "    return train_cam_infos, test_cam_infos\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            gs_dir = Path(tmpdir)
            (gs_dir / "scene").mkdir()
            reader = gs_dir / "scene" / "dataset_readers.py"
            reader.write_text(sample_code, encoding="utf-8")

            self.assertTrue(patch_gaussian_splatting_reader(gs_dir))
            self.assertFalse(patch_gaussian_splatting_reader(gs_dir))

            ns = {}
            exec(reader.read_text(encoding="utf-8"), ns)

            class _Cam:
                def __init__(self, name):
                    self.image_path = f"/tmp/images/{name}"
                    self.image_name = Path(name).stem

            cams = [_Cam(f"frame_{i:04d}.png") for i in range(10)]
            data_dir = gs_dir / "undist"
            data_dir.mkdir()
            (data_dir / "test_filenames.txt").write_text("frame_0001.png\nframe_0007.png\n", encoding="utf-8")
            tr, te = ns["split_cams"](cams, True, str(data_dir))
            self.assertEqual([c.image_name for c in te], ["frame_0001", "frame_0007"])
            self.assertEqual(len(tr), 8)

    def test_patch_gaussian_splatting_reader_modern_variant(self):
        modern_code = (
            "import os\n"
            "def split_modern(cam_extrinsics, eval, path, llffhold=8):\n"
            "    if eval:\n"
            "        if \"360\" in path:\n"
            "            llffhold = 8\n"
            "        if llffhold:\n"
            "            cam_names = [cam_extrinsics[cam_id].name for cam_id in cam_extrinsics]\n"
            "            cam_names = sorted(cam_names)\n"
            "            test_cam_names_list = [name for idx, name in enumerate(cam_names) if idx % llffhold == 0]\n"
            "        else:\n"
            "            with open(os.path.join(path, \"sparse/0\", \"test.txt\"), 'r') as file:\n"
            "                test_cam_names_list = [line.strip() for line in file]\n"
            "    else:\n"
            "        test_cam_names_list = []\n"
            "    return test_cam_names_list\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            gs_dir = Path(tmpdir)
            (gs_dir / "scene").mkdir()
            reader = gs_dir / "scene" / "dataset_readers.py"
            reader.write_text(modern_code, encoding="utf-8")

            self.assertTrue(patch_gaussian_splatting_reader(gs_dir))
            self.assertFalse(patch_gaussian_splatting_reader(gs_dir))

            ns = {}
            exec(reader.read_text(encoding="utf-8"), ns)

            class _Extr:
                def __init__(self, name):
                    self.name = name

            extr = {i: _Extr(f"frame_{i:04d}.png") for i in range(16)}
            data_dir = gs_dir / "undist"
            data_dir.mkdir()

            # Without test_filenames.txt -> falls back to llffhold=8 (0, 8)
            te_fallback = ns["split_modern"](extr, True, str(data_dir))
            self.assertEqual(te_fallback, ["frame_0000.png", "frame_0008.png"])

            # With test_filenames.txt -> uses exact common test list
            (data_dir / "test_filenames.txt").write_text("frame_0003.png\nframe_0011.png\n", encoding="utf-8")
            te_common = ns["split_modern"](extr, True, str(data_dir))
            self.assertEqual(te_common, ["frame_0003.png", "frame_0011.png"])

    def test_patch_diff_gaussian_rasterization_for_modern_cuda(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dgr = Path(tmpdir)
            cr = dgr / "cuda_rasterizer"
            cr.mkdir()
            (cr / "rasterizer_impl.h").write_text("#pragma once\n#include <iostream>\n", encoding="utf-8")
            (cr / "forward.h").write_text("#ifndef FORWARD_H_INCLUDED\n#define FORWARD_H_INCLUDED\n", encoding="utf-8")
            (cr / "backward.h").write_text("#ifndef BACKWARD_H_INCLUDED\n#define BACKWARD_H_INCLUDED\n", encoding="utf-8")
            (dgr / "rasterize_points.cu").write_text(
                "float* a = t.contiguous().data<float>();\n"
                "int* b = r.contiguous().data<int>();\n"
                "bool* c = p.contiguous().data<bool>();\n"
                "float* d = s.contiguous().data_ptr<float>();\n",
                encoding="utf-8",
            )

            self.assertTrue(patch_diff_gaussian_rasterization_for_modern_cuda(dgr))
            self.assertFalse(patch_diff_gaussian_rasterization_for_modern_cuda(dgr))

            for hname in ("rasterizer_impl.h", "forward.h", "backward.h"):
                self.assertIn("#include <cstdint>", (cr / hname).read_text(encoding="utf-8"))

            cu_text = (dgr / "rasterize_points.cu").read_text(encoding="utf-8")
            self.assertNotIn(".data<", cu_text)
            self.assertIn(".data_ptr<float>()", cu_text)
            self.assertIn(".data_ptr<int>()", cu_text)
            self.assertIn(".data_ptr<bool>()", cu_text)

    def test_resolve_data_device_auto_and_explicit(self):
        self.assertEqual(resolve_data_device("cpu", total_vram_mb=80000), "cpu")
        self.assertEqual(resolve_data_device("cuda", total_vram_mb=16000), "cuda")
        self.assertEqual(resolve_data_device("auto", total_vram_mb=23034), "cpu")
        self.assertEqual(resolve_data_device("auto", total_vram_mb=15360), "cpu")
        self.assertEqual(resolve_data_device("auto", total_vram_mb=40960), "cuda")

    def test_detect_colmap_gpu_flags_v3_and_v4(self):
        self.assertEqual(
            detect_colmap_gpu_flags("  --FeatureExtraction.use_gpu arg (=1)\n"),
            ("--FeatureExtraction.use_gpu", "--FeatureMatching.use_gpu"),
        )
        self.assertEqual(
            detect_colmap_gpu_flags("  --SiftExtraction.use_gpu arg (=1)\n"),
            ("--SiftExtraction.use_gpu", "--SiftMatching.use_gpu"),
        )

    def test_detect_cuda_arch_list_blackwell_and_ada(self):
        self.assertEqual(detect_cuda_arch_list((12, 0)), "12.0")
        self.assertEqual(detect_cuda_arch_list((8, 9)), "8.9")

    def test_update_run_manifest_and_generate_tables_with_downstream_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            frame_dir = tmp / "frames_Downstream"
            frame_dir.mkdir()
            ev = tmp / "evidence"
            rng = np.random.default_rng(7)
            for i in range(64):
                img = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), img)

            repo_root = Path(__file__).resolve().parents[1]
            index_obj = run_scene_suite(
                scene="DownScene",
                frame_dir=frame_dir,
                evidence_root=ev,
                repo_root=repo_root,
                methods=("proposed",),
                fixed_k=10,
                run_adaptive_matched=False,
                seed=42,
                feature_backend="synthetic",
            )
            run_id = next(iter(index_obj["runs"].keys()))
            update_run_manifest_and_index(
                evidence_root=ev,
                run_id=run_id,
                downstream_result={
                    "executed": True,
                    "success": True,
                    "failure_code": None,
                    "registered_frames": 10,
                    "graph_components": 1,
                    "colmap_wall_time_s": 45.2,
                    "gs_wall_time_s": 360.0,
                    "gs_peak_vram_mb": 6144.0,
                    "test_metrics": {"psnr": 28.45, "ssim": 0.891, "lpips": 0.142, "l1": 0.021},
                },
                colmap_log="colmap ok\n",
                gs_log="3dgs ok\n",
            )
            tables = generate_all_tables(ev, tmp / "gen")
            fixed_tex = tables["fixed_budget"].read_text(encoding="utf-8")
            eff_tex = tables["efficiency"].read_text(encoding="utf-8")
            self.assertIn("28.45", fixed_tex)
            self.assertIn("0.891", fixed_tex)
            self.assertIn("0.142", fixed_tex)
            self.assertIn("0.021", fixed_tex)
            self.assertIn("45.2", eff_tex)
            self.assertIn("360.0", eff_tex)

    def test_read_colmap_image_names_bin_and_txt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Binary images.bin with 2 images (including 2D point payloads)
            bin_path = tmp / "images.bin"
            with bin_path.open("wb") as f:
                f.write(struct.pack("<Q", 2))
                for img_id, name, npts in ((1, "images/frame_0010.jpg", 2), (2, "frame_0002.jpg", 1)):
                    f.write(struct.pack("<I4d3dI", img_id, 1.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 1))
                    f.write(name.encode("utf-8") + b"\x00")
                    f.write(struct.pack("<Q", npts))
                    for p in range(npts):
                        f.write(struct.pack("<ddq", float(p), float(p + 1), -1))

            self.assertEqual(read_colmap_image_names(bin_path), ["frame_0010.jpg", "frame_0002.jpg"])

            txt_path = tmp / "images.txt"
            txt_path.write_text(
                "# Image list with two lines of data per image\n"
                "1 1 0 0 0 0 0 0 1 sub/frame_0008.jpg\n"
                "10.0 20.0 -1\n"
                "2 1 0 0 0 0 0 0 1 frame_0000.jpg\n"
                "\n",
                encoding="utf-8",
            )
            self.assertEqual(read_colmap_image_names(txt_path), ["frame_0008.jpg", "frame_0000.jpg"])

    def test_export_qualitative_renders_aligns_sorted_test_cameras(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            undist = tmp / "undistorted"
            sparse0 = undist / "sparse" / "0"
            sparse0.mkdir(parents=True)
            # 5 held-out frames requested, only 3 registered in unsorted COLMAP order
            (undist / "test_filenames.txt").write_text(
                "frame_0000.jpg\nframe_0008.jpg\nframe_0016.jpg\nframe_0024.jpg\nframe_0032.jpg\n",
                encoding="utf-8",
            )
            # images.bin has 2 training frames + 3 test frames out of order
            with (sparse0 / "images.bin").open("wb") as f:
                entries = [
                    (1, "frame_0024.jpg"),
                    (2, "frame_0001.jpg"),  # training frame
                    (3, "frame_0000.jpg"),
                    (4, "frame_0005.jpg"),  # training frame
                    (5, "frame_0016.jpg"),
                ]
                f.write(struct.pack("<Q", len(entries)))
                for img_id, fname in entries:
                    f.write(struct.pack("<I4d3dI", img_id, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
                    f.write(fname.encode("utf-8") + b"\x00")
                    f.write(struct.pack("<Q", 0))

            gs_out = tmp / "gs_out"
            renders_dir = gs_out / "test" / "ours_30000" / "renders"
            gt_dir = gs_out / "test" / "ours_30000" / "gt"
            renders_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)

            # Sorted registered test stems: frame_0000, frame_0016, frame_0024 -> 00000.png, 00001.png, 00002.png
            for idx, diff in enumerate((0, 10, 20)):
                gt_img = np.full((16, 16, 3), 100, dtype=np.uint8)
                ren_img = np.full((16, 16, 3), 100 + diff, dtype=np.uint8)
                cv2.imwrite(str(gt_dir / f"{idx:05d}.png"), gt_img)
                cv2.imwrite(str(renders_dir / f"{idx:05d}.png"), ren_img)

            (gs_out / "results.json").write_text(json.dumps({"ours_30000": {"PSNR": 25.0}}), encoding="utf-8")
            (gs_out / "per_view.json").write_text(
                json.dumps(
                    {
                        "ours_30000": {
                            "PSNR": {"00000.png": 40.0, "00001.png": 28.1, "00002.png": 22.1},
                            "SSIM": {"00000.png": 0.99, "00001.png": 0.91, "00002.png": 0.80},
                            "LPIPS": {"00000.png": 0.01, "00001.png": 0.12, "00002.png": 0.25},
                        }
                    }
                ),
                encoding="utf-8",
            )

            export_dir = tmp / "exported"
            idx_payload = export_qualitative_renders(
                gs_out_dir=gs_out,
                undistorted_dir=undist,
                export_dir=export_dir,
                iteration=30000,
            )
            self.assertTrue(idx_payload["aligned"])
            self.assertEqual(idx_payload["render_count"], 3)
            self.assertEqual(
                [v["source_filename"] for v in idx_payload["views"]],
                ["frame_0000.jpg", "frame_0016.jpg", "frame_0024.jpg"],
            )
            self.assertAlmostEqual(idx_payload["views"][1]["psnr"], 28.1, places=3)
            self.assertAlmostEqual(idx_payload["views"][1]["ssim"], 0.91, places=3)
            self.assertAlmostEqual(idx_payload["views"][1]["lpips"], 0.12, places=3)
            self.assertAlmostEqual(idx_payload["views"][1]["l1"], 10.0 / 255.0, places=4)
            self.assertTrue((export_dir / "view_index.json").exists())
            self.assertTrue((export_dir / "renders" / "00001.png").exists())
            self.assertTrue((export_dir / "gt" / "00001.png").exists())

    def test_build_qualitative_panel_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            renders_root = tmp / "renders_root"
            methods = ("uniform", "fixed_dpp", "geometry_baseline", "proposed")
            scenes = ("Horse", "Lighthouse")

            for scene in scenes:
                for m_idx, method in enumerate(methods):
                    run_dir = renders_root / scene / method / "adaptive_matched" / "42"
                    (run_dir / "renders").mkdir(parents=True)
                    (run_dir / "gt").mkdir(parents=True)
                    # geometry_baseline drops frame_0000.jpg; all share frame_0008.jpg and frame_0016.jpg
                    srcs = (
                        ["frame_0008.jpg", "frame_0016.jpg"]
                        if method == "geometry_baseline"
                        else ["frame_0000.jpg", "frame_0008.jpg", "frame_0016.jpg"]
                    )
                    views = []
                    for r_idx, src in enumerate(srcs):
                        fname = f"{r_idx:05d}.png"
                        gt_img = np.full((24, 32, 3), 120, dtype=np.uint8)
                        ren_img = np.full((24, 32, 3), 120 + (m_idx * 3), dtype=np.uint8)
                        cv2.imwrite(str(run_dir / "gt" / fname), gt_img)
                        cv2.imwrite(str(run_dir / "renders" / fname), ren_img)
                        # Make frame_0016.jpg have highest spread with proposed near top
                        if src == "frame_0016.jpg":
                            psnr = {"uniform": 24.0, "fixed_dpp": 23.0, "geometry_baseline": 15.0, "proposed": 26.5}[method]
                        else:
                            psnr = 21.0 + m_idx * 0.2
                        views.append(
                            {
                                "render_index": r_idx,
                                "render_filename": fname,
                                "source_filename": src,
                                "psnr": psnr,
                                "ssim": 0.85,
                                "lpips": 0.15,
                                "l1": 0.03 + 0.01 * m_idx,
                            }
                        )
                    (run_dir / "view_index.json").write_text(
                        json.dumps(
                            {
                                "iteration": 30000,
                                "aligned": True,
                                "render_count": len(views),
                                "registered_test_count": len(views),
                                "views": views,
                            }
                        ),
                        encoding="utf-8",
                    )

            out_pdf = tmp / "out" / "qual.pdf"
            out_png = tmp / "out" / "qual.png"
            out_prov = tmp / "out" / "prov.json"
            prov = build_panel(
                renders_root=renders_root,
                scenes=scenes,
                methods=methods,
                budget="adaptive_matched",
                seed=42,
                budget_labels=parse_key_value_arg("Horse=K=51,Lighthouse=K=46"),
                output_pdf=out_pdf,
                output_preview=out_png,
                output_provenance=out_prov,
            )
            self.assertTrue(out_pdf.exists() and out_pdf.stat().st_size > 1000)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)
            self.assertTrue(out_prov.exists())
            self.assertEqual(prov["selected"]["Horse"]["source_filename"], "frame_0016.jpg")
            self.assertEqual(prov["selected"]["Lighthouse"]["source_filename"], "frame_0016.jpg")
            self.assertEqual(set(prov["selected"]["Horse"]["methods"].keys()), set(methods))

    def test_downstream_arg_parser_flags(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--evidence-root", "evidence_v2",
                "--frame-dir", "raws/playground",
                "--scene", "Playground",
                "--gs-repo", "../gaussian-splatting",
                "--colmap-timeout", "2400",
                "--gs-timeout", "7200",
                "--export-renders-dir", "qualitative_renders",
                "--skip-manifest-update",
            ]
        )
        self.assertEqual(args.colmap_timeout, 2400)
        self.assertEqual(args.gs_timeout, 7200)
        self.assertEqual(args.export_renders_dir, Path("qualitative_renders"))
        self.assertTrue(args.skip_manifest_update)


if __name__ == "__main__":
    unittest.main(verbosity=2)
