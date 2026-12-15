"""
Controlled experiment protocol runner (M3 — EX-01 through EX-07, RS-01).

Implements the exact artifact and split contract in:
- roadmap/03-controlled-experiment-protocol.md
- roadmap/evidence/README.md

Directory layout produced under --evidence-root:
    evidence-index.json
    splits/{scene}/manifest.json
    configurations/{scene}/{method}/{budget}/{seed}.json
    logs/{scene}/{method}/{budget}/{seed}/selection.log
    metrics/{scene}/{method}/{budget}/{seed}.json
    manifests/{scene}/{method}/{budget}/{seed}.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from keyframe_selection.akfs_spec import (
    AKFSSpecConfig,
    SelectionOutcome,
    aggregate_frame_geometry_scores,
    build_quality_dpp_kernel,
    compute_pair_geometry_score,
    compute_quality_scores,
    compute_temporal_change_signal,
    estimate_entropy_budget,
    l2_normalize_features,
    select_adaptive_candidates,
    select_gap_aware_map,
)

TANK_AND_TEMPLES_INTERMEDIATE_SCENES: Tuple[str, ...] = (
    "Family",
    "Francis",
    "Horse",
    "Lighthouse",
    "M60",
    "Panther",
    "Playground",
    "Train",
)

CORE_METHODS: Tuple[str, ...] = (
    "uniform",
    "kmeans_pca",
    "fixed_dpp",
    "geometry_baseline",
    "proposed",
)

ABLATION_METHODS: Tuple[str, ...] = (
    "ablation_no_adaptive",
    "ablation_q1",
    "ablation_no_geometry",
    "ablation_no_temporal",
    "ablation_hadamard",
)


# ---------------------------------------------------------------------------
# Hashing, JSON, and provenance utilities
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")


def write_json_with_hash(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(obj)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def get_git_revision(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def get_environment_record() -> Dict[str, Any]:
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
    }


# ---------------------------------------------------------------------------
# Canonical split creation (EX-01)
# ---------------------------------------------------------------------------


def create_scene_split_manifest(
    scene: str,
    frame_dir: Path,
    evidence_root: Path,
    source_fps: float = 25.0,
    canonical_max_frames: Optional[int] = None,
    max_test_frames: Optional[int] = None,
) -> Tuple[Dict[str, Any], Path, str]:
    """
    Create deterministic chronological split manifest for a canonical decoded scene folder:
      - optional deterministic uniform subsampling to canonical_max_frames
      - test frames: indices i % 8 == 0 (optionally uniformly subsampled to max_test_frames)
      - val frames:  indices i % 8 == 4
      - train (candidate pool input): all remaining frames
    """
    image_exts = ("*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG")
    frame_paths: List[Path] = []
    for ext in image_exts:
        found = sorted(frame_dir.glob(ext))
        if found:
            frame_paths = found
            break
    if not frame_paths:
        raise FileNotFoundError(f"No decoded frames found in {frame_dir}")

    raw_total_frames = len(frame_paths)
    if canonical_max_frames is not None and canonical_max_frames > 0 and len(frame_paths) > canonical_max_frames:
        sub_idx = np.unique(np.round(np.linspace(0, len(frame_paths) - 1, canonical_max_frames)).astype(int))
        frame_paths = [frame_paths[int(i)] for i in sub_idx]

    inv_fps = 1.0 / source_fps if source_fps > 0 else 0.0
    entries: List[Dict[str, Any]] = []
    raw_test_ids: List[int] = []
    val_ids: List[int] = []
    train_ids: List[int] = []

    for i, path in enumerate(frame_paths):
        if i % 8 == 0:
            partition = "test"
            raw_test_ids.append(i)
        elif i % 8 == 4:
            partition = "val"
            val_ids.append(i)
        else:
            partition = "train"
            train_ids.append(i)

        entries.append(
            {
                "frame_id": i,
                "filename": path.name,
                "timestamp": round(i * inv_fps, 6),
                "partition": partition,
                "sha256": sha256_file(path),
            }
        )

    if max_test_frames is not None and max_test_frames > 0 and len(raw_test_ids) > max_test_frames:
        sel_pos = np.unique(np.round(np.linspace(0, len(raw_test_ids) - 1, max_test_frames)).astype(int))
        test_ids = [raw_test_ids[int(p)] for p in sel_pos]
        test_id_set = set(test_ids)
        for e in entries:
            if e["partition"] == "test" and e["frame_id"] not in test_id_set:
                e["partition"] = "test_unused"
    else:
        test_ids = raw_test_ids

    excluded_ids = sorted(set(raw_test_ids) | set(val_ids))
    test_entries = [e for e in entries if e["partition"] == "test"]
    test_manifest_sha256 = sha256_bytes(canonical_json_bytes(test_entries))

    split_manifest = {
        "protocol_version": "akfs-protocol-v1",
        "scene": scene,
        "source_fps": source_fps,
        "raw_source_frames": raw_total_frames,
        "canonical_max_frames": canonical_max_frames,
        "max_test_frames": max_test_frames,
        "total_source_frames": len(entries),
        "partition_rule": {
            "test": "i % 8 == 0" + (f" (uniform max {max_test_frames})" if max_test_frames else ""),
            "val": "i % 8 == 4",
            "train": "remaining",
        },
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            "test_unused": len(raw_test_ids) - len(test_ids),
        },
        "train_frame_ids": train_ids,
        "val_frame_ids": val_ids,
        "test_frame_ids": test_ids,
        "excluded_frame_ids": excluded_ids,
        "test_manifest_sha256": test_manifest_sha256,
        "frames": entries,
    }

    split_dir = evidence_root / "splits" / scene
    split_dir.mkdir(parents=True, exist_ok=True)
    test_filenames_path = split_dir / "test_filenames.txt"
    test_filenames_path.write_text(
        "\n".join(entries[fid]["filename"] for fid in test_ids) + ("\n" if test_ids else ""),
        encoding="utf-8",
    )

    split_path = split_dir / "manifest.json"
    split_sha256 = write_json_with_hash(split_path, split_manifest)
    return split_manifest, split_path, split_sha256


# ---------------------------------------------------------------------------
# Feature extraction backends (DINOv2 real + deterministic synthetic fallback)
# ---------------------------------------------------------------------------


def extract_features_synthetic(frames_bgr: Sequence[NDArray[np.uint8]], dim: int = 768) -> NDArray[np.float64]:
    """
    Deterministic CPU-only 768-D image descriptor for protocol smoke tests / CI
    when torch/DINOv2 weights are unavailable.
    """
    feats = np.zeros((len(frames_bgr), dim), dtype=np.float64)
    for idx, frame in enumerate(frames_bgr):
        resized = cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
        vec = resized.ravel()  # 16 * 16 * 3 = 768
        feats[idx, : min(dim, len(vec))] = vec[:dim]
    return l2_normalize_features(feats)


def extract_features_dinov2(
    frames_bgr: Sequence[NDArray[np.uint8]],
    model_id: str = "facebook/dinov2-base",
    batch_size: int = 32,
) -> Tuple[NDArray[np.float64], Dict[str, Any]]:
    """Extract L2-normalized CLS features from facebook/dinov2-base (models.tex §III-C)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()

    all_feats: List[NDArray[np.float64]] = []
    with torch.inference_mode():
        for start in range(0, len(frames_bgr), batch_size):
            batch_imgs = [
                Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                for f in frames_bgr[start : start + batch_size]
            ]
            inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
            outputs = model(**inputs)
            cls = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float64)
            all_feats.append(cls)

    raw = np.vstack(all_feats) if all_feats else np.zeros((0, 768), dtype=np.float64)
    meta = {
        "model_id": model_id,
        "device": str(device),
        "batch_size": batch_size,
        "pooling": "cls",
    }
    return l2_normalize_features(raw), meta


# ---------------------------------------------------------------------------
# Deterministic baseline selectors on the shared candidate pool
# ---------------------------------------------------------------------------


def select_uniform(n_candidates: int, k: int) -> SelectionOutcome:
    if k > n_candidates:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason=f"requested_budget_exceeds_candidates (K={k}, N={n_candidates})",
        )
    if k <= 0:
        return SelectionOutcome(feasible=True, indices=np.array([], dtype=np.int64))
    idx = np.unique(np.round(np.linspace(0, n_candidates - 1, k)).astype(np.int64))
    return SelectionOutcome(feasible=True, indices=np.sort(idx), partial_size=len(idx))


def select_kmeans_pca_medoids(
    features: NDArray[np.float64],
    k: int,
    pca_components: int = 32,
    seed: int = 42,
    max_iter: int = 50,
) -> SelectionOutcome:
    """Pure-NumPy deterministic PCA + K-Means++ medoid selector."""
    n = len(features)
    if k > n:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason=f"requested_budget_exceeds_candidates (K={k}, N={n})",
        )
    if k <= 0:
        return SelectionOutcome(feasible=True, indices=np.array([], dtype=np.int64))

    X_centered = features - np.mean(features, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
    n_comp = min(pca_components, vt.shape[0])
    R = X_centered @ vt[:n_comp].T

    rng = np.random.default_rng(seed)
    # Deterministic K-means++ seeding
    centers = np.zeros((k, n_comp), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = R[first]
    dist_sq = np.sum((R - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(dist_sq.sum())
        if total <= 0.0:
            next_idx = c % n
        else:
            probs = dist_sq / total
            next_idx = int(rng.choice(n, p=probs))
        centers[c] = R[next_idx]
        new_dist_sq = np.sum((R - centers[c]) ** 2, axis=1)
        dist_sq = np.minimum(dist_sq, new_dist_sq)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        dmat = np.sum((R[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dmat, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = np.mean(R[mask], axis=0)

    selected: List[int] = []
    for c in range(k):
        mask = np.where(labels == c)[0]
        if len(mask) == 0:
            continue
        dists = np.linalg.norm(R[mask] - centers[c], axis=1)
        selected.append(int(mask[int(np.argmin(dists))]))

    # Replenish deterministically if any empty clusters occurred
    selected_set = set(selected)
    if len(selected_set) < k:
        for i in range(n):
            if i not in selected_set:
                selected_set.add(i)
                if len(selected_set) == k:
                    break

    arr = np.sort(np.asarray(sorted(selected_set), dtype=np.int64))
    return SelectionOutcome(feasible=True, indices=arr, partial_size=len(arr))


def select_geometry_baseline(
    geometry_scores: NDArray[np.float64],
    k: int,
    min_gap: int = 3,
) -> SelectionOutcome:
    """Documented ORB/RANSAC coverage baseline: greedy highest g_i with gap >= min_gap."""
    n = len(geometry_scores)
    if k > n:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason=f"requested_budget_exceeds_candidates (K={k}, N={n})",
        )
    # Use diagonal kernel L = diag(max(eps, g_i)^2) so Algorithm 1's gap/fallback rules apply identically
    q = np.maximum(1e-10, np.asarray(geometry_scores, dtype=np.float64))
    L = np.diag(q ** 2)
    return select_gap_aware_map(L, q, k, config=AKFSSpecConfig(min_gap=min_gap))


# ---------------------------------------------------------------------------
# Single-run execution and manifest writing
# ---------------------------------------------------------------------------


def _prepare_scene_features(
    *,
    frame_dir: Path,
    split_manifest: Dict[str, Any],
    use_adaptive: bool,
    feature_backend: str,
    cfg: AKFSSpecConfig,
) -> Dict[str, Any]:
    """Load train frames, build candidate pool, and compute DINOv2 + ORB/RANSAC once per scene/pool."""
    t0 = time.perf_counter()
    train_entries = [e for e in split_manifest["frames"] if e["partition"] == "train"]
    train_frame_ids = [int(e["frame_id"]) for e in train_entries]
    train_timestamps = np.asarray([float(e["timestamp"]) for e in train_entries], dtype=np.float64)

    train_frames_bgr: List[Optional[NDArray[np.uint8]]] = []
    for entry in train_entries:
        img = cv2.imread(str(frame_dir / entry["filename"]))
        if img is None:
            return {"decode_error": f"decode_failure:{entry['filename']}", "prep_elapsed_s": time.perf_counter() - t0}
        train_frames_bgr.append(img)

    if use_adaptive:
        cand_local_idx, _ = select_adaptive_candidates(
            train_frames_bgr,
            source_fps=float(split_manifest["source_fps"]),
            config=cfg,
        )
    else:
        cand_local_idx = list(range(len(train_frames_bgr)))

    cand_source_ids = [train_frame_ids[i] for i in cand_local_idx]
    cand_frames: List[NDArray[np.uint8]] = [train_frames_bgr[i] for i in cand_local_idx]  # type: ignore[misc]
    cand_timestamps = train_timestamps[cand_local_idx]
    n_cand = len(cand_frames)

    if feature_backend == "dinov2":
        features, encoder_meta = extract_features_dinov2(cand_frames)
    else:
        features = extract_features_synthetic(cand_frames)
        encoder_meta = {"model_id": "synthetic_16x16_rgb_768d", "device": "cpu"}

    _, delta_tilde, nu, change_points = compute_temporal_change_signal(features, config=cfg)
    pair_scores: List[float] = []
    for j in range(max(0, n_cand - 1)):
        a_j, _, _ = compute_pair_geometry_score(cand_frames[j], cand_frames[j + 1], config=cfg)
        pair_scores.append(a_j)
    geom_scores = aggregate_frame_geometry_scores(pair_scores, n_cand)

    return {
        "decode_error": None,
        "cand_source_ids": cand_source_ids,
        "cand_timestamps": cand_timestamps,
        "n_cand": n_cand,
        "features": features,
        "encoder_meta": encoder_meta,
        "delta_tilde": delta_tilde,
        "nu": nu,
        "change_points": change_points,
        "geom_scores": geom_scores,
        "prep_elapsed_s": time.perf_counter() - t0,
    }


def run_single_experiment(
    scene: str,
    method: str,
    budget_label: str,
    requested_k: Optional[int],
    seed: int,
    frame_dir: Path,
    split_manifest: Dict[str, Any],
    split_path: Path,
    split_sha256: str,
    evidence_root: Path,
    repo_root: Path,
    feature_backend: str = "dinov2",
    spec_cfg: Optional[AKFSSpecConfig] = None,
    scene_cache: Optional[Dict[bool, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute one {scene}/{method}/{budget}/{seed} selection run and emit all contract artifacts."""
    cfg = spec_cfg or AKFSSpecConfig()
    run_id = f"{scene}/{method}/{budget_label}/{seed}"

    tracemalloc.start()
    t0 = time.perf_counter()
    log_lines: List[str] = [f"[run_id={run_id}] start"]

    use_adaptive = method != "ablation_no_adaptive"
    if scene_cache is not None and use_adaptive in scene_cache:
        prepared = scene_cache[use_adaptive]
        cache_hit = True
    else:
        prepared = _prepare_scene_features(
            frame_dir=frame_dir,
            split_manifest=split_manifest,
            use_adaptive=use_adaptive,
            feature_backend=feature_backend,
            cfg=cfg,
        )
        if scene_cache is not None:
            scene_cache[use_adaptive] = prepared
        cache_hit = False

    decode_error = prepared["decode_error"]
    if decode_error is not None:
        log_lines.append(f"ERROR: {decode_error}")
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return _write_run_artifacts(
            run_id=run_id,
            scene=scene,
            method=method,
            budget_label=budget_label,
            seed=seed,
            evidence_root=evidence_root,
            repo_root=repo_root,
            split_manifest=split_manifest,
            split_path=split_path,
            split_sha256=split_sha256,
            config_obj=asdict(cfg),
            candidate_source_ids=[],
            selected_source_ids=[],
            requested_k=requested_k or 0,
            status="failed",
            failure_code=decode_error,
            elapsed_s=elapsed,
            peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
            log_lines=log_lines,
            extra_metrics={},
        )

    cand_source_ids: List[int] = prepared["cand_source_ids"]
    cand_timestamps: NDArray[np.float64] = prepared["cand_timestamps"]
    n_cand: int = prepared["n_cand"]
    features: NDArray[np.float64] = prepared["features"]
    encoder_meta: Dict[str, Any] = prepared["encoder_meta"]
    delta_tilde: NDArray[np.float64] = prepared["delta_tilde"]
    nu: float = prepared["nu"]
    change_points: NDArray[np.int64] = prepared["change_points"]
    geom_scores: NDArray[np.float64] = prepared["geom_scores"]
    log_lines.append(f"candidates={n_cand} (adaptive={use_adaptive}, cache_hit={cache_hit})")

    # Budget determination
    budget_diag = estimate_entropy_budget(
        features,
        delta_tilde,
        geom_scores,
        fixed_k=requested_k,
        config=cfg,
    )
    k_target = budget_diag.k_final if requested_k is None else int(requested_k)
    log_lines.append(
        f"budget: H={budget_diag.entropy_H:.4f}, k_raw={budget_diag.k_raw}, k_target={k_target}"
    )

    # Selection dispatch
    kernel_diag_dict: Dict[str, Any] = {}
    if method == "uniform":
        outcome = select_uniform(n_cand, k_target)
    elif method == "kmeans_pca":
        outcome = select_kmeans_pca_medoids(features, k_target, pca_components=cfg.pca_components, seed=seed)
    elif method == "geometry_baseline":
        outcome = select_geometry_baseline(geom_scores, k_target, min_gap=cfg.min_gap)
    elif method in ("fixed_dpp", "ablation_q1"):
        q_ones = np.ones(n_cand, dtype=np.float64)
        _, L, kdiag = build_quality_dpp_kernel(features, q_ones, cand_timestamps, config=cfg)
        kernel_diag_dict = asdict(kdiag)
        outcome = select_gap_aware_map(L, q_ones, k_target, config=cfg)
    elif method == "ablation_no_geometry":
        q = compute_quality_scores(delta_tilde, np.zeros_like(geom_scores), config=cfg)
        _, L, kdiag = build_quality_dpp_kernel(features, q, cand_timestamps, config=cfg)
        kernel_diag_dict = asdict(kdiag)
        outcome = select_gap_aware_map(L, q, k_target, config=cfg)
    elif method == "ablation_no_temporal":
        q = compute_quality_scores(np.zeros_like(delta_tilde), geom_scores, config=cfg)
        _, L, kdiag = build_quality_dpp_kernel(features, q, cand_timestamps, config=cfg)
        kernel_diag_dict = asdict(kdiag)
        outcome = select_gap_aware_map(L, q, k_target, config=cfg)
    elif method == "ablation_hadamard":
        q = compute_quality_scores(delta_tilde, geom_scores, config=cfg)
        # Explicit Hadamard ablation kernel for VB-04
        S_v, _, _ = build_quality_dpp_kernel(features, np.ones(n_cand), None, config=AKFSSpecConfig(visual_weight=1.0, temporal_weight=0.0))
        t_range = float(np.max(cand_timestamps) - np.min(cand_timestamps)) if n_cand > 1 else 0.0
        K_t = (
            np.exp(-((cand_timestamps[:, None] - cand_timestamps[None, :]) ** 2) / (2.0 * ((cfg.temporal_rho * t_range) ** 2)))
            if t_range > 0.0
            else np.eye(n_cand)
        )
        S_had = 0.5 * ((S_v * K_t) + (S_v * K_t).T)
        L = (q[:, None] * S_had) * q[None, :]
        L = 0.5 * (L + L.T)
        kernel_diag_dict = {"fusion": "hadamard", "min_eigval_L": float(np.linalg.eigvalsh(L)[0])}
        outcome = select_gap_aware_map(L, q, k_target, config=cfg)
    elif method in ("proposed", "ablation_no_adaptive"):
        q = compute_quality_scores(delta_tilde, geom_scores, config=cfg)
        _, L, kdiag = build_quality_dpp_kernel(features, q, cand_timestamps, config=cfg)
        kernel_diag_dict = asdict(kdiag)
        outcome = select_gap_aware_map(L, q, k_target, config=cfg)
    else:
        raise ValueError(f"Unknown method: {method}")

    selected_source_ids = [cand_source_ids[int(i)] for i in outcome.indices.tolist()] if outcome.feasible else []
    status = "ok" if outcome.feasible else "infeasible"
    failure_code = None if outcome.feasible else (outcome.infeasible_reason or "selection_infeasible")

    # Sanity check: zero leakage of test, test_unused, or validation frames
    excluded = set(split_manifest.get("excluded_frame_ids", split_manifest["test_frame_ids"] + split_manifest["val_frame_ids"]))
    leaked = set(selected_source_ids) & excluded
    if leaked:
        raise RuntimeError(f"Protocol violation: leaked test/val frames {sorted(leaked)}")

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    log_lines.append(
        f"outcome: status={status}, selected={len(selected_source_ids)}, "
        f"used_fallback={outcome.used_fallback}, elapsed_s={elapsed:.4f}"
    )

    extra_metrics = {
        "encoder": encoder_meta,
        "budget_diagnostics": asdict(budget_diag),
        "kernel_diagnostics": kernel_diag_dict,
        "selection_diagnostics": {
            "feasible": outcome.feasible,
            "used_fallback": outcome.used_fallback,
            "partial_size": outcome.partial_size,
            "psd_failures_logged": outcome.psd_failures_logged,
            "temporal_nu": nu,
            "num_change_points_metadata": len(change_points),
        },
        "downstream_colmap_3dgs": {
            "executed": False,
            "note": "Selection-only stage complete; attach COLMAP/3DGS runner output on GPU host.",
        },
    }

    return _write_run_artifacts(
        run_id=run_id,
        scene=scene,
        method=method,
        budget_label=budget_label,
        seed=seed,
        evidence_root=evidence_root,
        repo_root=repo_root,
        split_manifest=split_manifest,
        split_path=split_path,
        split_sha256=split_sha256,
        config_obj={"spec": asdict(cfg), "method": method, "feature_backend": feature_backend, "seed": seed},
        candidate_source_ids=cand_source_ids,
        selected_source_ids=selected_source_ids,
        requested_k=k_target,
        status=status,
        failure_code=failure_code,
        elapsed_s=elapsed,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        log_lines=log_lines,
        extra_metrics=extra_metrics,
    )


def _write_run_artifacts(
    *,
    run_id: str,
    scene: str,
    method: str,
    budget_label: str,
    seed: int,
    evidence_root: Path,
    repo_root: Path,
    split_manifest: Dict[str, Any],
    split_path: Path,
    split_sha256: str,
    config_obj: Dict[str, Any],
    candidate_source_ids: List[int],
    selected_source_ids: List[int],
    requested_k: int,
    status: str,
    failure_code: Optional[str],
    elapsed_s: float,
    peak_memory_mb: float,
    log_lines: List[str],
    extra_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    rel_cfg = Path("configurations") / scene / method / budget_label / f"{seed}.json"
    rel_log = Path("logs") / scene / method / budget_label / str(seed) / "selection.log"
    rel_met = Path("metrics") / scene / method / budget_label / f"{seed}.json"
    rel_man = Path("manifests") / scene / method / budget_label / f"{seed}.json"
    rel_split = split_path.relative_to(evidence_root)

    cfg_sha = write_json_with_hash(evidence_root / rel_cfg, config_obj)

    log_path = evidence_root / rel_log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_bytes = ("\n".join(log_lines) + "\n").encode("utf-8")
    log_path.write_bytes(log_bytes)
    log_sha = sha256_bytes(log_bytes)

    metrics_obj = {
        "run_id": run_id,
        "status": status,
        "failure_code": failure_code,
        "wall_time_seconds": round(elapsed_s, 6),
        "peak_memory_mb": round(peak_memory_mb, 4),
        **extra_metrics,
    }
    met_sha = write_json_with_hash(evidence_root / rel_met, metrics_obj)

    manifest_obj = {
        "run_id": run_id,
        "protocol_version": "akfs-protocol-v1",
        "source_revision": get_git_revision(repo_root),
        "environment": get_environment_record(),
        "scene": scene,
        "method": method,
        "budget_label": budget_label,
        "seed": seed,
        "status": status,
        "failure_code": failure_code,
        "test_manifest_sha256": split_manifest["test_manifest_sha256"],
        "counts": {
            "source_frames": split_manifest["total_source_frames"],
            "train_pool_frames": split_manifest["counts"]["train"],
            "candidate_frames": len(candidate_source_ids),
            "requested_k": requested_k,
            "selected_frames": len(selected_source_ids),
            "usable_frames": None,
            "registered_frames": None,
        },
        "candidate_source_frame_ids": candidate_source_ids,
        "selected_source_frame_ids": selected_source_ids,
        "timing": {
            "selection_wall_time_seconds": round(elapsed_s, 6),
            "selection_peak_memory_mb": round(peak_memory_mb, 4),
        },
        "artifacts": {
            "split_manifest": {"path": str(rel_split), "sha256": split_sha256},
            "configuration": {"path": str(rel_cfg), "sha256": cfg_sha},
            "selection_log": {"path": str(rel_log), "sha256": log_sha},
            "metrics": {"path": str(rel_met), "sha256": met_sha},
        },
    }
    man_sha = write_json_with_hash(evidence_root / rel_man, manifest_obj)
    manifest_obj["manifest_path"] = str(rel_man)
    manifest_obj["manifest_sha256"] = man_sha
    return manifest_obj


def _load_existing_run_if_valid(
    evidence_root: Path,
    scene: str,
    method: str,
    budget_label: str,
    seed: int,
) -> Optional[Dict[str, Any]]:
    rel_man = Path("manifests") / scene / method / budget_label / f"{seed}.json"
    man_path = evidence_root / rel_man
    if not man_path.exists():
        return None
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for art in man.get("artifacts", {}).values():
            art_path = evidence_root / art["path"]
            if not art_path.exists() or sha256_file(art_path) != art["sha256"]:
                return None
        man["manifest_path"] = str(rel_man)
        man["manifest_sha256"] = sha256_file(man_path)
        return man
    except Exception:
        return None


def run_scene_suite(
    scene: str,
    frame_dir: Path,
    evidence_root: Path,
    repo_root: Path,
    methods: Sequence[str] = CORE_METHODS,
    fixed_k: int = 200,
    run_adaptive_matched: bool = True,
    seed: int = 42,
    source_fps: float = 25.0,
    feature_backend: str = "dinov2",
    canonical_max_frames: Optional[int] = None,
    max_test_frames: Optional[int] = None,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    """Run fixed-budget and matched adaptive-budget matrix for one scene and update evidence-index.json."""
    split_path = evidence_root / "splits" / scene / "manifest.json"
    if skip_existing and split_path.exists():
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        split_sha256 = sha256_file(split_path)
    else:
        split_manifest, split_path, split_sha256 = create_scene_split_manifest(
            scene=scene,
            frame_dir=frame_dir,
            evidence_root=evidence_root,
            source_fps=source_fps,
            canonical_max_frames=canonical_max_frames,
            max_test_frames=max_test_frames,
        )

    runs: List[Dict[str, Any]] = []
    scene_cache: Dict[bool, Dict[str, Any]] = {}

    # 1. Primary fixed-budget runs (K=fixed_k)
    for method in methods:
        existing = _load_existing_run_if_valid(evidence_root, scene, method, f"fixed_{fixed_k}", seed) if skip_existing else None
        if existing is not None:
            runs.append(existing)
            continue
        runs.append(
            run_single_experiment(
                scene=scene,
                method=method,
                budget_label=f"fixed_{fixed_k}",
                requested_k=fixed_k,
                seed=seed,
                frame_dir=frame_dir,
                split_manifest=split_manifest,
                split_path=split_path,
                split_sha256=split_sha256,
                evidence_root=evidence_root,
                repo_root=repo_root,
                feature_backend=feature_backend,
                scene_cache=scene_cache,
            )
        )

    # 2. Adaptive-budget matched runs: Proposed chooses K_s, all comparators match exact K_s
    if run_adaptive_matched and "proposed" in methods:
        prop_adapt = _load_existing_run_if_valid(evidence_root, scene, "proposed", "adaptive_matched", seed) if skip_existing else None
        if prop_adapt is None:
            prop_adapt = run_single_experiment(
                scene=scene,
                method="proposed",
                budget_label="adaptive_matched",
                requested_k=None,
                seed=seed,
                frame_dir=frame_dir,
                split_manifest=split_manifest,
                split_path=split_path,
                split_sha256=split_sha256,
                evidence_root=evidence_root,
                repo_root=repo_root,
                feature_backend=feature_backend,
                scene_cache=scene_cache,
            )
        runs.append(prop_adapt)
        k_s = int(prop_adapt["counts"]["requested_k"])
        for method in methods:
            if method == "proposed":
                continue
            existing = _load_existing_run_if_valid(evidence_root, scene, method, "adaptive_matched", seed) if skip_existing else None
            if existing is not None:
                runs.append(existing)
                continue
            runs.append(
                run_single_experiment(
                    scene=scene,
                    method=method,
                    budget_label="adaptive_matched",
                    requested_k=k_s,
                    seed=seed,
                    frame_dir=frame_dir,
                    split_manifest=split_manifest,
                    split_path=split_path,
                    split_sha256=split_sha256,
                    evidence_root=evidence_root,
                    repo_root=repo_root,
                    feature_backend=feature_backend,
                    scene_cache=scene_cache,
                )
            )

    index_path = evidence_root / "evidence-index.json"
    if index_path.exists():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index_obj = {"protocol_version": "akfs-protocol-v1", "splits": {}, "runs": {}}

    index_obj["splits"][scene] = {
        "path": str(split_path.relative_to(evidence_root)),
        "sha256": split_sha256,
        "test_manifest_sha256": split_manifest["test_manifest_sha256"],
    }
    for r in runs:
        index_obj["runs"][r["run_id"]] = {
            "manifest_path": r["manifest_path"],
            "manifest_sha256": r["manifest_sha256"],
            "status": r["status"],
            "requested_k": r["counts"]["requested_k"],
            "selected_frames": r["counts"]["selected_frames"],
            "test_manifest_sha256": r["test_manifest_sha256"],
        }
    write_json_with_hash(index_path, index_obj)
    return index_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="AKFS M3 controlled experiment protocol runner")
    parser.add_argument("--scene", required=True, help="Scene name (e.g. M60, Train)")
    parser.add_argument("--frame-dir", required=True, type=Path, help="Canonical decoded frame folder")
    parser.add_argument("--evidence-root", required=True, type=Path, help="Output evidence root directory")
    parser.add_argument("--fixed-k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-fps", type=float, default=25.0)
    parser.add_argument("--feature-backend", choices=("dinov2", "synthetic"), default="dinov2")
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated method list overriding CORE_METHODS")
    parser.add_argument("--canonical-max-frames", type=int, default=None)
    parser.add_argument("--max-test-frames", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    base_methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else list(CORE_METHODS)
    methods = base_methods + ([m for m in ABLATION_METHODS if m not in base_methods] if args.include_ablations else [])
    repo_root = Path(__file__).resolve().parents[1]
    run_scene_suite(
        scene=args.scene,
        frame_dir=args.frame_dir,
        evidence_root=args.evidence_root,
        repo_root=repo_root,
        methods=methods,
        fixed_k=args.fixed_k,
        seed=args.seed,
        source_fps=args.source_fps,
        feature_backend=args.feature_backend,
        canonical_max_frames=args.canonical_max_frames,
        max_test_frames=args.max_test_frames,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
