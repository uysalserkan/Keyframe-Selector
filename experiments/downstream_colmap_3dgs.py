"""
Downstream COLMAP + 3D Gaussian Splatting runner for AKFS Group 3 controlled benchmarks.

Reads verified run manifests produced by `experiments/protocol_runner.py`, executes:
  1. Standalone COLMAP reconstruction on ONLY the selected training frames.
  2. Registration of the scene's predeclared common held-out test frames via
     `colmap image_registrator` into the frozen training sparse model.
  3. `colmap image_undistorter` + official `gaussian-splatting` (`train.py`, `render.py`,
     `metrics.py`) evaluated strictly on `undistorted/test_filenames.txt`.
  4. Manifest, metrics, log, and SHA-256 `evidence-index.json` updates + optional Drive sync.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.protocol_runner import sha256_bytes, sha256_file, write_json_with_hash

PATCH_MARKER = "# AKFS_COMMON_TEST_LIST_PATCH"


def patch_gaussian_splatting_reader(gs_repo_dir: Path) -> bool:
    """
    Idempotently patch official `gaussian-splatting/scene/dataset_readers.py` so that
    when `undistorted/test_filenames.txt` exists and `eval=True`, test_cam_infos are
    partitioned strictly by that fixed common-test list instead of `idx % llffhold == 0`.
    Supports both modern (`test_cam_names_list`) and classic (`train_cam_infos`) variants.
    """
    reader_path = gs_repo_dir / "scene" / "dataset_readers.py"
    if not reader_path.exists():
        raise FileNotFoundError(f"Missing dataset_readers.py at {reader_path}")

    text = reader_path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    modern_pattern = re.compile(
        r"(?P<indent>[ \t]*)if eval:\n"
        r"(?P<eval_body>(?:.*\n)+?)"
        r"(?P=indent)else:\n"
        r"(?P=indent)(?P<sub1>[ \t]+)test_cam_names_list = \[\]"
    )

    def _repl_modern(match: re.Match[str]) -> str:
        ind = match.group("indent")
        sub = match.group("sub1")
        i2 = ind + sub
        i3 = i2 + sub
        eval_body = match.group("eval_body")
        reindented_lines = [
            f"{sub}{ln}" if ln.strip() else ln
            for ln in eval_body.splitlines()
        ]
        reindented_body = "\n".join(reindented_lines)
        return (
            f"{ind}if eval:\n"
            f"{i2}{PATCH_MARKER}\n"
            f"{i2}_akfs_test_list = os.path.join(path, \"test_filenames.txt\")\n"
            f"{i2}if os.path.exists(_akfs_test_list):\n"
            f"{i3}with open(_akfs_test_list, \"r\", encoding=\"utf-8\") as _f:\n"
            f"{i3}{sub}_raw_names = {{ln.strip() for ln in _f if ln.strip()}}\n"
            f"{i3}_raw_stems = {{os.path.splitext(n)[0] for n in _raw_names}}\n"
            f"{i3}test_cam_names_list = [\n"
            f"{i3}{sub}cam_extrinsics[cam_id].name\n"
            f"{i3}{sub}for cam_id in cam_extrinsics\n"
            f"{i3}{sub}if (cam_extrinsics[cam_id].name in _raw_names)\n"
            f"{i3}{sub}or (os.path.basename(cam_extrinsics[cam_id].name) in _raw_names)\n"
            f"{i3}{sub}or (os.path.splitext(os.path.basename(cam_extrinsics[cam_id].name))[0] in _raw_stems)\n"
            f"{i3}]\n"
            f"{i3}if not test_cam_names_list:\n"
            f"{i3}{sub}raise RuntimeError(f\"No common-test cameras matched {{_akfs_test_list}}\")\n"
            f"{i2}else:\n"
            f"{reindented_body}\n"
            f"{ind}else:\n"
            f"{i2}test_cam_names_list = []"
        )

    new_text, n_subs = modern_pattern.subn(_repl_modern, text, count=1)
    if n_subs == 1:
        reader_path.write_text(new_text, encoding="utf-8")
        return True

    classic_pattern = re.compile(
        r"(?P<indent>[ \t]*)if eval:\n"
        r"(?P=indent)(?P<sub1>[ \t]+)train_cam_infos = \[c for idx, c in enumerate\(cam_infos\) if idx % llffhold != 0\]\n"
        r"(?P=indent)(?P=sub1)test_cam_infos = \[c for idx, c in enumerate\(cam_infos\) if idx % llffhold == 0\]\n"
        r"(?P=indent)else:\n"
        r"(?P=indent)(?P=sub1)train_cam_infos = cam_infos\n"
        r"(?P=indent)(?P=sub1)test_cam_infos = \[\]"
    )

    def _repl_classic(match: re.Match[str]) -> str:
        ind = match.group("indent")
        sub = match.group("sub1")
        i2 = ind + sub
        i3 = i2 + sub
        return (
            f"{ind}if eval:\n"
            f"{i2}{PATCH_MARKER}\n"
            f"{i2}_akfs_test_list = os.path.join(path, \"test_filenames.txt\")\n"
            f"{i2}if os.path.exists(_akfs_test_list):\n"
            f"{i3}with open(_akfs_test_list, \"r\", encoding=\"utf-8\") as _f:\n"
            f"{i3}{sub}_test_names = {{ln.strip() for ln in _f if ln.strip()}}\n"
            f"{i3}_test_stems = {{os.path.splitext(n)[0] for n in _test_names}}\n"
            f"{i3}def _is_akfs_test(cam):\n"
            f"{i3}{sub}bn = os.path.basename(cam.image_path)\n"
            f"{i3}{sub}return (bn in _test_names) or (cam.image_name in _test_names) or (cam.image_name in _test_stems)\n"
            f"{i3}train_cam_infos = [c for c in cam_infos if not _is_akfs_test(c)]\n"
            f"{i3}test_cam_infos = [c for c in cam_infos if _is_akfs_test(c)]\n"
            f"{i3}if not test_cam_infos:\n"
            f"{i3}{sub}raise RuntimeError(f\"No common-test cameras matched {{_akfs_test_list}}\")\n"
            f"{i2}else:\n"
            f"{i3}train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]\n"
            f"{i3}test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]\n"
            f"{ind}else:\n"
            f"{i2}train_cam_infos = cam_infos\n"
            f"{i2}test_cam_infos = []"
        )

    new_text, n_subs = classic_pattern.subn(_repl_classic, text, count=1)
    if n_subs != 1:
        raise RuntimeError(f"Could not locate expected `if eval:` block in {reader_path}")

    reader_path.write_text(new_text, encoding="utf-8")
    return True


def patch_diff_gaussian_rasterization_for_modern_cuda(dgr_dir: Path) -> bool:
    """
    Idempotently patch `diff-gaussian-rasterization` for CUDA 13 / GCC 13+ / PyTorch 2.x:
      1. Add `#include <cstdint>` to `cuda_rasterizer/{rasterizer_impl.h,forward.h,backward.h}`.
      2. Replace removed `Tensor::data<T>()` calls in `rasterize_points.cu` with `data_ptr<T>()`.
    """
    changed = False

    header_rel_paths = (
        Path("cuda_rasterizer") / "rasterizer_impl.h",
        Path("cuda_rasterizer") / "forward.h",
        Path("cuda_rasterizer") / "backward.h",
    )
    for rel in header_rel_paths:
        hpath = dgr_dir / rel
        if not hpath.exists():
            continue
        htext = hpath.read_text(encoding="utf-8")
        if "#include <cstdint>" in htext or "#include <stdint.h>" in htext:
            continue
        if "#pragma once" in htext:
            new_htext = htext.replace("#pragma once", "#pragma once\n#include <cstdint>", 1)
        else:
            guard_match = re.search(r"(#define\s+\S+_H_INCLUDED\b[^\n]*\n)", htext)
            if guard_match:
                idx = guard_match.end()
                new_htext = htext[:idx] + "#include <cstdint>\n" + htext[idx:]
            else:
                new_htext = "#include <cstdint>\n" + htext
        if new_htext != htext:
            hpath.write_text(new_htext, encoding="utf-8")
            changed = True

    cu_path = dgr_dir / "rasterize_points.cu"
    if cu_path.exists():
        cutext = cu_path.read_text(encoding="utf-8")
        new_cutext = re.sub(r"\.data<(float|int|bool)>\(\)", r".data_ptr<\1>()", cutext)
        if new_cutext != cutext:
            cu_path.write_text(new_cutext, encoding="utf-8")
            changed = True

    return changed


def read_colmap_images_bin_count(images_path: Path) -> int:
    """Return number of registered images from COLMAP `images.bin` or `images.txt`."""
    if images_path.name == "images.bin" and images_path.exists():
        with images_path.open("rb") as f:
            header = f.read(8)
        if len(header) < 8:
            return 0
        return int(struct.unpack("<Q", header)[0])
    if images_path.name == "images.txt" and images_path.exists():
        lines = [
            ln for ln in images_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        return len(lines) // 2
    return 0


def read_colmap_image_names(images_path: Path) -> List[str]:
    """Return registered image basenames in COLMAP `images.bin` or `images.txt` order."""
    if images_path.name == "images.bin" and images_path.exists():
        names: List[str] = []
        with images_path.open("rb") as f:
            header = f.read(8)
            if len(header) < 8:
                return []
            num_images = int(struct.unpack("<Q", header)[0])
            for _ in range(num_images):
                if len(f.read(64)) < 64:
                    break
                name_bytes = bytearray()
                while True:
                    ch = f.read(1)
                    if not ch or ch == b"\x00":
                        break
                    name_bytes.extend(ch)
                names.append(os.path.basename(name_bytes.decode("utf-8", errors="replace")))
                pts_hdr = f.read(8)
                if len(pts_hdr) < 8:
                    break
                num_pts2d = int(struct.unpack("<Q", pts_hdr)[0])
                f.seek(num_pts2d * 24, os.SEEK_CUR)
        return names
    if images_path.name == "images.txt" and images_path.exists():
        lines = [
            ln.strip()
            for ln in images_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        names = []
        for ln in lines[0::2]:
            parts = ln.split(None, 9)
            if len(parts) >= 10:
                names.append(os.path.basename(parts[9].strip()))
        return names
    return []


def inspect_colmap_sparse_dir(sparse_dir: Path) -> Dict[str, Any]:
    """Inspect numbered COLMAP sparse submodels (`0`, `1`, ...) and pick the largest."""
    if not sparse_dir.exists():
        return {
            "graph_components": 0,
            "best_model_dir": None,
            "registered_frames": 0,
            "per_component_counts": {},
        }

    per_component: Dict[str, int] = {}
    best_name: Optional[str] = None
    best_count = -1

    for sub in sorted(sparse_dir.iterdir()):
        if not sub.is_dir() or not sub.name.isdigit():
            continue
        img_bin = sub / "images.bin"
        img_txt = sub / "images.txt"
        cnt = read_colmap_images_bin_count(img_bin if img_bin.exists() else img_txt)
        per_component[sub.name] = cnt
        if cnt > best_count:
            best_count = cnt
            best_name = sub.name

    return {
        "graph_components": len(per_component),
        "best_model_dir": str(sparse_dir / best_name) if best_name is not None else None,
        "registered_frames": max(0, best_count) if best_name is not None else 0,
        "per_component_counts": per_component,
    }


def compute_test_l1(gs_out_dir: Path, iteration: int = 30000) -> Optional[float]:
    """Compute mean pixel L1 error in [0, 1] across rendered vs GT test views."""
    renders_dir = gs_out_dir / "test" / f"ours_{iteration}" / "renders"
    gt_dir = gs_out_dir / "test" / f"ours_{iteration}" / "gt"
    if not renders_dir.exists() or not gt_dir.exists():
        return None

    render_files = sorted(renders_dir.glob("*.png"))
    if not render_files:
        return None

    l1_vals: List[float] = []
    for r_path in render_files:
        g_path = gt_dir / r_path.name
        if not g_path.exists():
            continue
        r_img = cv2.imread(str(r_path), cv2.IMREAD_COLOR)
        g_img = cv2.imread(str(g_path), cv2.IMREAD_COLOR)
        if r_img is None or g_img is None or r_img.shape != g_img.shape:
            continue
        diff = np.abs(r_img.astype(np.float32) - g_img.astype(np.float32)) / 255.0
        l1_vals.append(float(np.mean(diff)))

    return float(np.mean(l1_vals)) if l1_vals else None


def export_qualitative_renders(
    *,
    gs_out_dir: Path,
    undistorted_dir: Path,
    export_dir: Path,
    iteration: int = 30000,
) -> Dict[str, Any]:
    """Export held-out renders, GT frames, per-view metrics, and sorted COLMAP source filename mapping."""
    renders_dir = gs_out_dir / "test" / f"ours_{iteration}" / "renders"
    gt_dir = gs_out_dir / "test" / f"ours_{iteration}" / "gt"
    if not renders_dir.exists() or not gt_dir.exists():
        raise FileNotFoundError(f"Missing 3DGS test renders or GT directory under {gs_out_dir / 'test'}")

    test_list_path = undistorted_dir / "test_filenames.txt"
    raw_names: set[str] = set()
    raw_stems: set[str] = set()
    if test_list_path.exists():
        raw_names = {ln.strip() for ln in test_list_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        raw_stems = {os.path.splitext(n)[0] for n in raw_names}

    sparse_0 = undistorted_dir / "sparse" / "0"
    reg_names = read_colmap_image_names(sparse_0 / "images.bin")
    if not reg_names:
        reg_names = read_colmap_image_names(sparse_0 / "images.txt")

    matched_test_names = [
        name
        for name in reg_names
        if (name in raw_names) or (os.path.splitext(name)[0] in raw_stems)
    ]
    # Matches official gaussian-splatting `readColmapCameras`: sort camera infos by `image_name` (stem).
    sorted_reg_test = sorted(matched_test_names, key=lambda n: os.path.splitext(n)[0])

    per_view_data: Dict[str, Dict[str, float]] = {}
    per_view_src = gs_out_dir / "per_view.json"
    if per_view_src.exists():
        pv_raw = json.loads(per_view_src.read_text(encoding="utf-8"))
        pv_key = f"ours_{iteration}"
        if pv_key not in pv_raw and pv_raw:
            pv_key = next(iter(pv_raw.keys()))
        if isinstance(pv_raw.get(pv_key), dict):
            per_view_data = pv_raw[pv_key]

    dst_renders = export_dir / "renders"
    dst_gt = export_dir / "gt"
    dst_renders.mkdir(parents=True, exist_ok=True)
    dst_gt.mkdir(parents=True, exist_ok=True)

    for extra_name in ("results.json", "per_view.json"):
        extra_src = gs_out_dir / extra_name
        if extra_src.exists():
            shutil.copy2(extra_src, export_dir / extra_name)

    render_files = sorted(renders_dir.glob("*.png"))
    aligned = bool(render_files) and (len(sorted_reg_test) == len(render_files))

    pv_psnr = per_view_data.get("PSNR", {}) if isinstance(per_view_data.get("PSNR"), dict) else {}
    pv_ssim = per_view_data.get("SSIM", {}) if isinstance(per_view_data.get("SSIM"), dict) else {}
    pv_lpips = per_view_data.get("LPIPS", {}) if isinstance(per_view_data.get("LPIPS"), dict) else {}

    views: List[Dict[str, Any]] = []
    for idx, r_path in enumerate(render_files):
        g_path = gt_dir / r_path.name
        shutil.copy2(r_path, dst_renders / r_path.name)
        if g_path.exists():
            shutil.copy2(g_path, dst_gt / g_path.name)

        l1_val: Optional[float] = None
        computed_psnr: Optional[float] = None
        if g_path.exists():
            r_img = cv2.imread(str(r_path), cv2.IMREAD_COLOR)
            g_img = cv2.imread(str(g_path), cv2.IMREAD_COLOR)
            if r_img is not None and g_img is not None and r_img.shape == g_img.shape:
                r_f = r_img.astype(np.float32) / 255.0
                g_f = g_img.astype(np.float32) / 255.0
                diff = np.abs(r_f - g_f)
                l1_val = float(np.mean(diff))
                mse = float(np.mean(diff * diff))
                computed_psnr = 99.0 if mse <= 1e-12 else float(-10.0 * math.log10(mse))

        psnr_val = float(pv_psnr[r_path.name]) if r_path.name in pv_psnr else computed_psnr
        ssim_val = float(pv_ssim[r_path.name]) if r_path.name in pv_ssim else None
        lpips_val = float(pv_lpips[r_path.name]) if r_path.name in pv_lpips else None

        views.append(
            {
                "render_index": idx,
                "render_filename": r_path.name,
                "source_filename": sorted_reg_test[idx] if aligned else None,
                "psnr": round(psnr_val, 4) if psnr_val is not None else None,
                "ssim": round(ssim_val, 4) if ssim_val is not None else None,
                "lpips": round(lpips_val, 4) if lpips_val is not None else None,
                "l1": round(l1_val, 5) if l1_val is not None else None,
            }
        )

    payload: Dict[str, Any] = {
        "iteration": iteration,
        "aligned": aligned,
        "render_count": len(render_files),
        "registered_test_count": len(sorted_reg_test),
        "views": views,
    }
    (export_dir / "view_index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _run_cmd(
    cmd: Sequence[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout_s: Optional[int] = None,
) -> Tuple[int, str, float]:
    merged_env = os.environ.copy()
    merged_env.setdefault("QT_QPA_PLATFORM", "offscreen")
    if env:
        merged_env.update(env)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, out + f"\n[TIMEOUT after {timeout_s}s]\n", time.perf_counter() - t0


def _symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _query_gpu_peak_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        vals = [float(x.strip()) for x in out.splitlines() if x.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def _query_gpu_total_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        vals = [float(x.strip()) for x in out.splitlines() if x.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def resolve_data_device(data_device: str = "auto", total_vram_mb: Optional[float] = None) -> str:
    """Select 3DGS `--data_device`: use `cpu` on <=24 GB GPUs (L4/T4/RTX 5070 Ti 16GB) to prevent OOM."""
    mode = data_device.strip().lower()
    if mode in ("cpu", "cuda"):
        return mode
    vram = total_vram_mb if total_vram_mb is not None else _query_gpu_total_mb()
    if vram is None or vram < 32000.0:
        return "cpu"
    return "cuda"


def detect_cuda_arch_list(capability: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """
    Return native `TORCH_CUDA_ARCH_LIST` string (e.g. '12.0' for RTX 5070 Ti Blackwell,
    '8.9' for L4/RTX 4090 Ada) to avoid PTX JIT overhead during CUDA extension compilation.
    """
    if capability is not None:
        return f"{capability[0]}.{capability[1]}"
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"{major}.{minor}"
    except Exception:
        pass
    return None


def build_3dgs_submodules_for_current_gpu(gs_repo_dir: Path, use_uv: bool = True) -> Dict[str, Any]:
    """
    Idempotently patch `gaussian-splatting` (`dataset_readers.py` and `diff-gaussian-rasterization`)
    and compile/install `diff-gaussian-rasterization`, `simple-knn`, and `fused-ssim` into the
    active Python environment (using `uv pip` when available) with native `TORCH_CUDA_ARCH_LIST`.
    """
    reader_patched = patch_gaussian_splatting_reader(gs_repo_dir)
    dgr_dir = gs_repo_dir / "submodules" / "diff-gaussian-rasterization"
    dgr_patched = patch_diff_gaussian_rasterization_for_modern_cuda(dgr_dir)

    build_env = os.environ.copy()
    try:
        import torch

        torch_cuda = getattr(torch.version, "cuda", None)
    except Exception:
        torch_cuda = None

    def _nvcc_release(nvcc_path: str) -> Optional[str]:
        try:
            out = subprocess.check_output([nvcc_path, "--version"], stderr=subprocess.STDOUT, text=True, timeout=10)
            m = re.search(r"release\s+(\d+\.\d+)", out)
            return m.group(1) if m else None
        except Exception:
            return None

    # Auto-locate matching CUDA toolkit (e.g. /usr/local/cuda-13.0) when system PATH has an older nvcc (e.g. 12.0)
    if torch_cuda:
        major = torch_cuda.split(".")[0]
        cur_nvcc = shutil.which("nvcc", path=build_env.get("PATH"))
        cur_rel = _nvcc_release(cur_nvcc) if cur_nvcc else None
        if cur_rel != torch_cuda:
            candidates = [
                Path(f"/usr/local/cuda-{torch_cuda}"),
                Path(f"/usr/local/cuda-{major}"),
                Path("/usr/local/cuda"),
            ]
            for cand in candidates:
                nvcc_bin = cand / "bin" / "nvcc"
                if nvcc_bin.exists() and _nvcc_release(str(nvcc_bin)) == torch_cuda:
                    build_env["CUDA_HOME"] = str(cand)
                    build_env["PATH"] = f"{cand / 'bin'}:{build_env.get('PATH', '')}"
                    cur_rel = torch_cuda
                    break
        if cur_rel is not None and not cur_rel.startswith(f"{major}."):
            raise RuntimeError(
                f"Detected nvcc CUDA {cur_rel}, but PyTorch requires CUDA {torch_cuda} "
                f"(RTX 5070 Ti Blackwell sm_120 also requires CUDA 12.8+/13.0).\n"
                f"Install cuda-toolkit-{major}-0 and set CUDA_HOME=/usr/local/cuda-{torch_cuda}, "
                f"then re-run `--setup-3dgs`."
            )

    arch_list = build_env.get("TORCH_CUDA_ARCH_LIST") or detect_cuda_arch_list()
    if arch_list:
        build_env["TORCH_CUDA_ARCH_LIST"] = arch_list
    build_env.setdefault("MAX_JOBS", str(min(8, os.cpu_count() or 4)))

    uv_bin = shutil.which("uv") if use_uv else None
    installed: List[str] = []
    for sub_name in ("diff-gaussian-rasterization", "simple-knn", "fused-ssim"):
        sub_dir = gs_repo_dir / "submodules" / sub_name
        if not sub_dir.exists():
            continue
        for stale in ("build", f"{sub_name.replace('-', '_')}.egg-info"):
            stale_path = sub_dir / stale
            if stale_path.exists():
                shutil.rmtree(stale_path)

        if uv_bin:
            cmd = [
                uv_bin, "pip", "install",
                "--python", sys.executable,
                "--no-build-isolation",
                "--no-deps",
                str(sub_dir),
            ]
        else:
            cmd = [
                sys.executable, "-m", "pip", "install",
                "--no-build-isolation",
                "--no-deps",
                str(sub_dir),
            ]
        rc, out, dt = _run_cmd(cmd, env=build_env, timeout_s=1800)
        if rc != 0:
            raise RuntimeError(f"Failed building {sub_name} (rc={rc}, {dt:.1f}s):\n{out}")
        installed.append(sub_name)

    return {
        "reader_patched": reader_patched,
        "dgr_patched": dgr_patched,
        "torch_cuda_arch_list": build_env.get("TORCH_CUDA_ARCH_LIST"),
        "max_jobs": build_env.get("MAX_JOBS"),
        "installer": "uv" if uv_bin else "pip",
        "installed_submodules": installed,
    }


def _colmap_cmd(base_args: Sequence[str], use_xvfb: bool) -> List[str]:
    if use_xvfb and shutil.which("xvfb-run"):
        return ["xvfb-run", "-a", *base_args]
    return list(base_args)


def detect_colmap_gpu_flags(help_text: Optional[str] = None) -> Tuple[str, str]:
    """
    Detect COLMAP 4.x (`--FeatureExtraction.use_gpu` / `--FeatureMatching.use_gpu`)
    vs COLMAP 3.x (`--SiftExtraction.use_gpu` / `--SiftMatching.use_gpu`).
    """
    if help_text is None:
        try:
            proc = subprocess.run(
                ["colmap", "feature_extractor", "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=15,
            )
            help_text = proc.stdout or ""
        except Exception:
            help_text = ""

    if "--FeatureExtraction.use_gpu" in help_text:
        return "--FeatureExtraction.use_gpu", "--FeatureMatching.use_gpu"
    return "--SiftExtraction.use_gpu", "--SiftMatching.use_gpu"


def run_colmap_and_register_test(
    *,
    frame_dir: Path,
    split_manifest: Dict[str, Any],
    selected_source_ids: Sequence[int],
    work_dir: Path,
    use_gpu: bool = True,
    min_registered: int = 3,
    colmap_timeout_s: int = 1800,
) -> Tuple[Dict[str, Any], str]:
    """
    Run COLMAP on selected training frames, inspect sparse models, register common
    held-out test frames into the frozen best sparse model, and undistort.
    """
    work_dir = work_dir.resolve()
    frame_dir = frame_dir.resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    train_dir = work_dir / "train_images"
    all_dir = work_dir / "all_images"
    sparse_dir = work_dir / "sparse"
    sparse_test_dir = work_dir / "sparse_with_test"
    undist_dir = work_dir / "undistorted"
    train_dir.mkdir(parents=True, exist_ok=True)
    all_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    sparse_test_dir.mkdir(parents=True, exist_ok=True)

    frames_by_id = {int(e["frame_id"]): e for e in split_manifest["frames"]}
    train_names: List[str] = []
    for fid in selected_source_ids:
        fname = frames_by_id[int(fid)]["filename"]
        src = frame_dir / fname
        _symlink_or_copy(src, train_dir / fname)
        _symlink_or_copy(src, all_dir / fname)
        train_names.append(fname)

    test_names: List[str] = []
    for fid in split_manifest["test_frame_ids"]:
        fname = frames_by_id[int(fid)]["filename"]
        src = frame_dir / fname
        _symlink_or_copy(src, all_dir / fname)
        test_names.append(fname)

    db_path = work_dir / "database.db"
    logs: List[str] = []
    total_time = 0.0
    gpu_flag = "1" if use_gpu else "0"
    use_xvfb = bool(shutil.which("xvfb-run") and not os.environ.get("DISPLAY"))
    extract_gpu_flag, match_gpu_flag = detect_colmap_gpu_flags()

    # Step 1: feature_extractor (use xvfb-run on headless hosts so GPU SIFT works; fallback to CPU if needed)
    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "feature_extractor",
                "--database_path", str(db_path),
                "--image_path", str(train_dir),
                "--ImageReader.single_camera", "1",
                "--ImageReader.camera_model", "PINHOLE",
                extract_gpu_flag, gpu_flag,
                "--SiftExtraction.max_num_features", "8192",
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== feature_extractor (rc={rc}, {dt:.2f}s) ===\n{out}")
    if rc != 0 and use_gpu:
        if db_path.exists():
            db_path.unlink()
        gpu_flag = "0"
        use_xvfb = True
        rc, out, dt = _run_cmd(
            _colmap_cmd(
                [
                    "colmap", "feature_extractor",
                    "--database_path", str(db_path),
                    "--image_path", str(train_dir),
                    "--ImageReader.single_camera", "1",
                    "--ImageReader.camera_model", "PINHOLE",
                    extract_gpu_flag, "0",
                    "--SiftExtraction.max_num_features", "8192",
                ],
                use_xvfb=True,
            ),
            timeout_s=colmap_timeout_s,
        )
        total_time += dt
        logs.append(f"=== feature_extractor CPU+xvfb retry (rc={rc}, {dt:.2f}s) ===\n{out}")

    if rc != 0:
        return {
            "success": False,
            "failure_code": "colmap_feature_extraction_failed",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": 0,
            "graph_components": 0,
            "test_registered_frames": 0,
        }, "\n".join(logs)

    # Step 2: exhaustive_matcher
    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "exhaustive_matcher",
                "--database_path", str(db_path),
                match_gpu_flag, gpu_flag,
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== exhaustive_matcher (rc={rc}, {dt:.2f}s) ===\n{out}")
    if rc != 0:
        return {
            "success": False,
            "failure_code": "colmap_matching_failed",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": 0,
            "graph_components": 0,
            "test_registered_frames": 0,
        }, "\n".join(logs)

    # Step 3: mapper
    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "mapper",
                "--database_path", str(db_path),
                "--image_path", str(train_dir),
                "--output_path", str(sparse_dir),
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== mapper (rc={rc}, {dt:.2f}s) ===\n{out}")

    sparse_info = inspect_colmap_sparse_dir(sparse_dir)
    if rc != 0 or sparse_info["best_model_dir"] is None:
        return {
            "success": False,
            "failure_code": "colmap_no_model",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": sparse_info["registered_frames"],
            "graph_components": sparse_info["graph_components"],
            "test_registered_frames": 0,
        }, "\n".join(logs)

    if sparse_info["registered_frames"] < min_registered:
        return {
            "success": False,
            "failure_code": "colmap_low_registration",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": sparse_info["registered_frames"],
            "graph_components": sparse_info["graph_components"],
            "test_registered_frames": 0,
        }, "\n".join(logs)

    # Step 4: Register common held-out test frames into frozen best sparse model
    db_eval_path = work_dir / "database_eval.db"
    shutil.copy2(db_path, db_eval_path)
    test_list_path = work_dir / "test_list.txt"
    test_list_path.write_text("\n".join(test_names) + "\n", encoding="utf-8")

    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "feature_extractor",
                "--database_path", str(db_eval_path),
                "--image_path", str(all_dir),
                "--image_list_path", str(test_list_path),
                "--ImageReader.single_camera", "1",
                "--ImageReader.camera_model", "PINHOLE",
                extract_gpu_flag, gpu_flag,
                "--SiftExtraction.max_num_features", "8192",
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== test feature_extractor (rc={rc}, {dt:.2f}s) ===\n{out}")

    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "exhaustive_matcher",
                "--database_path", str(db_eval_path),
                match_gpu_flag, gpu_flag,
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== test exhaustive_matcher (rc={rc}, {dt:.2f}s) ===\n{out}")

    rc, out, dt = _run_cmd(
        _colmap_cmd(
            [
                "colmap", "image_registrator",
                "--database_path", str(db_eval_path),
                "--input_path", str(sparse_info["best_model_dir"]),
                "--output_path", str(sparse_test_dir),
            ],
            use_xvfb=use_xvfb,
        ),
        timeout_s=colmap_timeout_s,
    )
    total_time += dt
    logs.append(f"=== image_registrator (rc={rc}, {dt:.2f}s) ===\n{out}")

    reg_bin = sparse_test_dir / "images.bin"
    reg_txt = sparse_test_dir / "images.txt"
    total_with_test = read_colmap_images_bin_count(reg_bin if reg_bin.exists() else reg_txt)
    test_registered = max(0, total_with_test - sparse_info["registered_frames"])
    if rc != 0 or test_registered == 0:
        return {
            "success": False,
            "failure_code": "colmap_test_registration_failed",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": sparse_info["registered_frames"],
            "graph_components": sparse_info["graph_components"],
            "test_registered_frames": test_registered,
        }, "\n".join(logs)

    # Step 5: Undistort combined sparse model (and normalize sparse/ -> sparse/0/ for 3DGS)
    undist_cmd = _colmap_cmd(
        [
            "colmap", "image_undistorter",
            "--image_path", str(all_dir),
            "--input_path", str(sparse_test_dir),
            "--output_path", str(undist_dir),
            "--output_type", "COLMAP",
        ],
        use_xvfb=use_xvfb,
    )
    rc, out, dt = _run_cmd(undist_cmd, timeout_s=colmap_timeout_s)
    total_time += dt
    logs.append(f"=== image_undistorter (rc={rc}, {dt:.2f}s) ===\n{out}")
    if rc != 0:
        if undist_dir.exists():
            shutil.rmtree(undist_dir, ignore_errors=True)
        rc, out, dt = _run_cmd(undist_cmd, timeout_s=colmap_timeout_s)
        total_time += dt
        logs.append(f"=== image_undistorter retry (rc={rc}, {dt:.2f}s) ===\n{out}")

    # Fallback for COLMAP 3.8 SIGABRT in PINHOLE copy_file: cameras are already PINHOLE (zero distortion)
    if rc != 0 or not (undist_dir / "images").exists():
        if undist_dir.exists():
            shutil.rmtree(undist_dir, ignore_errors=True)
        (undist_dir / "images").mkdir(parents=True, exist_ok=True)
        (undist_dir / "sparse" / "0").mkdir(parents=True, exist_ok=True)
        for img_path in all_dir.iterdir():
            if img_path.is_file() or img_path.is_symlink():
                _symlink_or_copy(img_path.resolve(), undist_dir / "images" / img_path.name)
        for sp_file in sparse_test_dir.iterdir():
            if sp_file.is_file():
                shutil.copy2(sp_file, undist_dir / "sparse" / "0" / sp_file.name)
        logs.append("=== image_undistorter PINHOLE fallback applied (zero-distortion model) ===")
    else:
        # Ensure sparse/0/ exists (some COLMAP versions write directly into sparse/)
        sparse_root = undist_dir / "sparse"
        sparse_zero = sparse_root / "0"
        if sparse_root.exists() and not sparse_zero.exists():
            sparse_zero.mkdir(parents=True, exist_ok=True)
            for item in list(sparse_root.iterdir()):
                if item.is_file():
                    shutil.move(str(item), str(sparse_zero / item.name))

    if not (undist_dir / "images").exists() or not (undist_dir / "sparse" / "0").exists():
        return {
            "success": False,
            "failure_code": "colmap_undistort_failed",
            "colmap_wall_time_s": round(total_time, 4),
            "registered_frames": sparse_info["registered_frames"],
            "graph_components": sparse_info["graph_components"],
            "test_registered_frames": test_registered,
        }, "\n".join(logs)

    (undist_dir / "test_filenames.txt").write_text("\n".join(test_names) + "\n", encoding="utf-8")

    return {
        "success": True,
        "failure_code": None,
        "colmap_wall_time_s": round(total_time, 4),
        "registered_frames": sparse_info["registered_frames"],
        "graph_components": sparse_info["graph_components"],
        "per_component_counts": sparse_info["per_component_counts"],
        "test_registered_frames": test_registered,
        "total_test_frames": len(test_names),
        "undistorted_dir": str(undist_dir),
    }, "\n".join(logs)


def run_3dgs_train_and_eval(
    *,
    gs_repo_dir: Path,
    undistorted_dir: Path,
    gs_out_dir: Path,
    iterations: int = 30000,
    data_device: str = "auto",
    timeout_s: int = 3600,
) -> Tuple[Dict[str, Any], str]:
    """Run official 3DGS train.py, render.py (--skip_train), and metrics.py."""
    gs_repo_dir = gs_repo_dir.resolve()
    undistorted_dir = undistorted_dir.resolve()
    gs_out_dir = gs_out_dir.resolve()
    patch_gaussian_splatting_reader(gs_repo_dir)
    if gs_out_dir.exists():
        shutil.rmtree(gs_out_dir)
    gs_out_dir.mkdir(parents=True, exist_ok=True)

    resolved_data_device = resolve_data_device(data_device)
    logs: List[str] = []
    total_time = 0.0
    test_iters = sorted({min(7000, iterations), iterations})
    train_cmd = [
        sys.executable, str(gs_repo_dir / "train.py"),
        "-s", str(undistorted_dir),
        "-m", str(gs_out_dir),
        "--eval",
        "--data_device", resolved_data_device,
        "--iterations", str(iterations),
        "--test_iterations", *[str(it) for it in test_iters],
        "--save_iterations", str(iterations),
    ]
    rc, out, dt = _run_cmd(train_cmd, cwd=gs_repo_dir, timeout_s=timeout_s)
    total_time += dt
    peak_vram = _query_gpu_peak_mb()
    logs.append(f"=== 3DGS train.py (data_device={resolved_data_device}, rc={rc}, {dt:.2f}s) ===\n{out}")
    if rc != 0:
        return {
            "success": False,
            "failure_code": "3dgs_train_failed",
            "gs_wall_time_s": round(total_time, 4),
            "gs_peak_vram_mb": peak_vram,
            "data_device": resolved_data_device,
            "test_metrics": {},
        }, "\n".join(logs)

    rc, out, dt = _run_cmd(
        [sys.executable, str(gs_repo_dir / "render.py"), "-m", str(gs_out_dir), "--skip_train", "--iteration", str(iterations)],
        cwd=gs_repo_dir,
        timeout_s=timeout_s,
    )
    total_time += dt
    logs.append(f"=== 3DGS render.py (rc={rc}, {dt:.2f}s) ===\n{out}")
    if rc != 0:
        return {
            "success": False,
            "failure_code": "3dgs_render_failed",
            "gs_wall_time_s": round(total_time, 4),
            "gs_peak_vram_mb": peak_vram,
            "data_device": resolved_data_device,
            "test_metrics": {},
        }, "\n".join(logs)

    rc, out, dt = _run_cmd(
        [sys.executable, str(gs_repo_dir / "metrics.py"), "-m", str(gs_out_dir)],
        cwd=gs_repo_dir,
        timeout_s=timeout_s,
    )
    total_time += dt
    logs.append(f"=== 3DGS metrics.py (rc={rc}, {dt:.2f}s) ===\n{out}")
    results_path = gs_out_dir / "results.json"
    if rc != 0 or not results_path.exists():
        return {
            "success": False,
            "failure_code": "3dgs_metrics_failed",
            "gs_wall_time_s": round(total_time, 4),
            "gs_peak_vram_mb": peak_vram,
            "data_device": resolved_data_device,
            "test_metrics": {},
        }, "\n".join(logs)

    raw_res = json.loads(results_path.read_text(encoding="utf-8"))
    key = f"ours_{iterations}"
    if key not in raw_res and raw_res:
        key = next(iter(raw_res.keys()))
    entry = raw_res.get(key, {})
    l1_val = compute_test_l1(gs_out_dir, iteration=iterations)

    test_metrics = {
        "psnr": float(entry["PSNR"]) if "PSNR" in entry else None,
        "ssim": float(entry["SSIM"]) if "SSIM" in entry else None,
        "lpips": float(entry["LPIPS"]) if "LPIPS" in entry else None,
        "l1": l1_val,
    }
    return {
        "success": True,
        "failure_code": None,
        "gs_wall_time_s": round(total_time, 4),
        "gs_peak_vram_mb": peak_vram,
        "data_device": resolved_data_device,
        "iterations": iterations,
        "test_metrics": test_metrics,
    }, "\n".join(logs)


def update_run_manifest_and_index(
    evidence_root: Path,
    run_id: str,
    downstream_result: Dict[str, Any],
    colmap_log: Optional[str] = None,
    gs_log: Optional[str] = None,
) -> Dict[str, Any]:
    """Update metrics, logs, manifest, and evidence-index.json with fresh SHA-256 hashes."""
    index_path = evidence_root / "evidence-index.json"
    index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    if run_id not in index_obj["runs"]:
        raise KeyError(f"Run {run_id} not found in {index_path}")

    man_rel = Path(index_obj["runs"][run_id]["manifest_path"])
    man_path = evidence_root / man_rel
    man = json.loads(man_path.read_text(encoding="utf-8"))

    scene, method, budget_label, seed_str = man["scene"], man["method"], man["budget_label"], str(man["seed"])
    log_dir = evidence_root / "logs" / scene / method / budget_label / seed_str
    log_dir.mkdir(parents=True, exist_ok=True)

    if colmap_log is not None:
        c_rel = Path("logs") / scene / method / budget_label / seed_str / "colmap.log"
        c_bytes = colmap_log.encode("utf-8")
        (evidence_root / c_rel).write_bytes(c_bytes)
        man["artifacts"]["colmap_log"] = {"path": str(c_rel), "sha256": sha256_bytes(c_bytes)}

    if gs_log is not None:
        g_rel = Path("logs") / scene / method / budget_label / seed_str / "gs.log"
        g_bytes = gs_log.encode("utf-8")
        (evidence_root / g_rel).write_bytes(g_bytes)
        man["artifacts"]["gs_log"] = {"path": str(g_rel), "sha256": sha256_bytes(g_bytes)}

    met_rel = Path(man["artifacts"]["metrics"]["path"])
    met_path = evidence_root / met_rel
    met = json.loads(met_path.read_text(encoding="utf-8"))
    met["downstream_colmap_3dgs"] = downstream_result
    met_sha = write_json_with_hash(met_path, met)
    man["artifacts"]["metrics"]["sha256"] = met_sha

    reg_frames = downstream_result.get("registered_frames")
    man["counts"]["usable_frames"] = man["counts"]["selected_frames"]
    man["counts"]["registered_frames"] = reg_frames
    man["timing"]["colmap_wall_time_seconds"] = downstream_result.get("colmap_wall_time_s")
    man["timing"]["gs_wall_time_seconds"] = downstream_result.get("gs_wall_time_s")
    man["timing"]["gs_peak_vram_mb"] = downstream_result.get("gs_peak_vram_mb")

    if downstream_result.get("executed") and not downstream_result.get("success", False):
        man["status"] = "failed"
        man["failure_code"] = downstream_result.get("failure_code")
    elif downstream_result.get("executed") and downstream_result.get("success", False):
        man["status"] = "ok"
        man["failure_code"] = None

    man_sha = write_json_with_hash(man_path, man)
    index_obj["runs"][run_id]["manifest_sha256"] = man_sha
    index_obj["runs"][run_id]["status"] = man["status"]
    write_json_with_hash(index_path, index_obj)
    return man


def sync_evidence_to_drive(local_evidence_root: Path, drive_evidence_root: Path) -> None:
    """Safely mirror lightweight JSON manifests, metrics, splits, configs, and logs to Drive."""
    drive_evidence_root.mkdir(parents=True, exist_ok=True)
    for item in local_evidence_root.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(local_evidence_root)
        dst = drive_evidence_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dst)


def process_scene_downstream(
    *,
    evidence_root: Path,
    frame_dir: Path,
    scene: str,
    gs_repo_dir: Path,
    work_root: Path,
    drive_sync_root: Optional[Path] = None,
    iterations: int = 30000,
    data_device: str = "auto",
    use_gpu: bool = True,
    skip_completed: bool = True,
    retry_failed: bool = False,
    cleanup_work: bool = True,
    only_runs: Optional[Sequence[str]] = None,
    colmap_timeout_s: int = 1800,
    gs_timeout_s: int = 3600,
    export_renders_dir: Optional[Path] = None,
    skip_manifest_update: bool = False,
) -> List[str]:
    """Execute COLMAP + 3DGS sequentially for all eligible runs of `scene`."""
    index_obj = json.loads((evidence_root / "evidence-index.json").read_text(encoding="utf-8"))
    split_path = evidence_root / index_obj["splits"][scene]["path"]
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))

    eligible_runs: List[Tuple[str, Dict[str, Any]]] = [
        (run_id, meta)
        for run_id, meta in sorted(index_obj["runs"].items())
        if run_id.startswith(f"{scene}/") and (not only_runs or run_id in only_runs)
    ]
    total_runs = len(eligible_runs)
    completed: List[str] = []

    for idx, (run_id, meta) in enumerate(eligible_runs, start=1):
        man = json.loads((evidence_root / meta["manifest_path"]).read_text(encoding="utf-8"))
        met = json.loads((evidence_root / man["artifacts"]["metrics"]["path"]).read_text(encoding="utf-8"))
        ds_prev = met.get("downstream_colmap_3dgs", {})

        already_done = bool(ds_prev.get("executed")) and (bool(ds_prev.get("success")) or not retry_failed)
        if skip_completed and already_done:
            print(f"[SKIP {idx}/{total_runs}] {run_id} already executed (success={ds_prev.get('success')})")
            continue

        if man["status"] == "infeasible":
            print(f"[SKIP {idx}/{total_runs}] {run_id} is selection-infeasible ({man.get('failure_code')})")
            continue

        print(f"[RUN  {idx}/{total_runs}] {run_id} (K={man['counts']['selected_frames']})")
        run_work = work_root / run_id.replace("/", "__")
        colmap_res, colmap_log = run_colmap_and_register_test(
            frame_dir=frame_dir,
            split_manifest=split_manifest,
            selected_source_ids=man["selected_source_frame_ids"],
            work_dir=run_work,
            use_gpu=use_gpu,
            colmap_timeout_s=colmap_timeout_s,
        )

        gs_log: Optional[str] = None
        if not colmap_res["success"]:
            downstream_payload = {
                "executed": True,
                "success": False,
                "failure_code": colmap_res["failure_code"],
                "registered_frames": colmap_res.get("registered_frames", 0),
                "graph_components": colmap_res.get("graph_components", 0),
                "test_registered_frames": colmap_res.get("test_registered_frames", 0),
                "colmap_wall_time_s": colmap_res.get("colmap_wall_time_s"),
                "gs_wall_time_s": None,
                "gs_peak_vram_mb": None,
                "test_metrics": {},
            }
        else:
            gs_out_dir = run_work / "gs_out"
            gs_res, gs_log = run_3dgs_train_and_eval(
                gs_repo_dir=gs_repo_dir,
                undistorted_dir=Path(colmap_res["undistorted_dir"]),
                gs_out_dir=gs_out_dir,
                iterations=iterations,
                data_device=data_device,
                timeout_s=gs_timeout_s,
            )
            if gs_res["success"] and export_renders_dir is not None:
                export_qualitative_renders(
                    gs_out_dir=gs_out_dir,
                    undistorted_dir=Path(colmap_res["undistorted_dir"]),
                    export_dir=export_renders_dir / man["scene"] / man["method"] / man["budget_label"] / str(man["seed"]),
                    iteration=iterations,
                )
            downstream_payload = {
                "executed": True,
                "success": gs_res["success"],
                "failure_code": gs_res["failure_code"],
                "registered_frames": colmap_res["registered_frames"],
                "graph_components": colmap_res["graph_components"],
                "per_component_counts": colmap_res.get("per_component_counts", {}),
                "test_registered_frames": colmap_res["test_registered_frames"],
                "total_test_frames": colmap_res["total_test_frames"],
                "colmap_wall_time_s": colmap_res["colmap_wall_time_s"],
                "gs_wall_time_s": gs_res["gs_wall_time_s"],
                "gs_peak_vram_mb": gs_res["gs_peak_vram_mb"],
                "data_device": gs_res.get("data_device"),
                "iterations": iterations,
                "test_metrics": gs_res["test_metrics"],
            }

        if not skip_manifest_update:
            update_run_manifest_and_index(
                evidence_root=evidence_root,
                run_id=run_id,
                downstream_result=downstream_payload,
                colmap_log=colmap_log,
                gs_log=gs_log,
            )
            completed.append(run_id)
            if drive_sync_root is not None:
                sync_evidence_to_drive(evidence_root, drive_sync_root)
        else:
            completed.append(run_id)
        if cleanup_work and run_work.exists():
            shutil.rmtree(run_work)

        print(
            f"[DONE {idx}/{total_runs}] {run_id}: success={downstream_payload['success']} "
            f"reg={downstream_payload['registered_frames']} "
            f"colmap={downstream_payload['colmap_wall_time_s']}s "
            f"gs={downstream_payload['gs_wall_time_s']}s "
            f"psnr={downstream_payload['test_metrics'].get('psnr')}"
        )

    return completed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AKFS Group 3 downstream COLMAP + 3DGS runner")
    parser.add_argument("--setup-3dgs", action="store_true", help="Patch & compile 3DGS CUDA submodules for the active GPU using uv/pip")
    parser.add_argument("--evidence-root", type=Path, default=None)
    parser.add_argument("--frame-dir", type=Path, default=None)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--gs-repo", required=True, type=Path)
    parser.add_argument("--work-root", type=Path, default=Path("/content/local_work/runs"))
    parser.add_argument("--drive-sync-root", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--data-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-colmap", action="store_true")
    parser.add_argument("--no-skip-completed", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--only-runs", type=str, default=None)
    parser.add_argument("--colmap-timeout", type=int, default=1800, help="Timeout in seconds for each COLMAP subprocess call")
    parser.add_argument("--gs-timeout", type=int, default=3600, help="Timeout in seconds for each 3DGS subprocess call")
    parser.add_argument("--export-renders-dir", type=Path, default=None, help="Directory to save test renders, GT frames, and view_index.json")
    parser.add_argument("--skip-manifest-update", action="store_true", help="Do not overwrite evidence_root manifests, metrics, logs, or index")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.setup_3dgs:
        summary = build_3dgs_submodules_for_current_gpu(args.gs_repo)
        print(json.dumps(summary, indent=2))
        return

    if not args.evidence_root or not args.frame_dir or not args.scene:
        parser.error("--evidence-root, --frame-dir, and --scene are required unless --setup-3dgs is passed.")

    only_runs = [r.strip() for r in args.only_runs.split(",") if r.strip()] if args.only_runs else None
    process_scene_downstream(
        evidence_root=args.evidence_root,
        frame_dir=args.frame_dir,
        scene=args.scene,
        gs_repo_dir=args.gs_repo,
        work_root=args.work_root,
        drive_sync_root=args.drive_sync_root,
        iterations=args.iterations,
        data_device=args.data_device,
        use_gpu=not args.cpu_colmap,
        skip_completed=not args.no_skip_completed,
        retry_failed=args.retry_failed,
        cleanup_work=not args.keep_work,
        only_runs=only_runs,
        colmap_timeout_s=args.colmap_timeout,
        gs_timeout_s=args.gs_timeout,
        export_renders_dir=args.export_renders_dir,
        skip_manifest_update=args.skip_manifest_update,
    )


if __name__ == "__main__":
    main()
