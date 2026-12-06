"""
Frozen, specification-exact implementation of the AKFS pipeline (models.tex Section III).

Implements:
- Adaptive candidate sampling with probability-normalized grayscale histograms,
  symmetric chi-square distance (bounded in [0, 2]), last-accepted-candidate
  reference, regular grid stride, and first/last frame inclusion.
- Cosine temporal-change signal (delta_i) and 85th-percentile normalization (delta_tilde_i).
- ORB + Lowe's ratio test (0.75) + Fundamental-matrix RANSAC geometry validity (a_j, g_i).
- Fixed-weight frame quality score q_i = max(eps, clip(0.65 * delta_tilde_i + 0.35 * g_i, 0, 1)).
- 32-component PCA marginal 50-bin Shannon entropy budget (H, K_raw, K).
- PSD convex-combination visual/temporal kernel S = 0.75 K_v + 0.25 K_t and
  quality-weighted DPP kernel L = diag(q) S diag(q).
- Deterministic gap-aware greedy MAP selection with MaxGapSet feasibility precheck,
  exact-cardinality DP GapFill fallback, declared tie-breaking, and explicit infeasibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

EPS: float = 1e-10
PSD_TOL: float = -1e-8


@dataclass(frozen=True)
class AKFSSpecConfig:
    """Frozen hyperparameters matching models.tex Section III."""

    # Section III-B: Adaptive candidate selection
    candidate_grid_fps: float = 25.0
    hist_bins: int = 256
    hist_threshold: float = 0.25
    epsilon: float = EPS

    # Section III-D: Temporal-change signal
    delta_percentile: float = 85.0
    min_non_change_run: int = 2

    # Section III-E: Geometry validity
    orb_max_keypoints: int = 500
    geometry_downscale: float = 0.5
    lowe_ratio: float = 0.75
    min_ratio_matches: int = 20
    min_ransac_inliers: int = 8
    ransac_threshold_px: float = 1.0
    ransac_confidence: float = 0.99
    inlier_norm_cap: float = 100.0

    # Section III-F: Quality score
    quality_temporal_weight: float = 0.65
    quality_geometry_weight: float = 0.35

    # Section III-G: Entropy-based budget
    pca_components: int = 32
    entropy_bins: int = 50
    budget_geometry_weight: float = 0.35
    k_min: int = 10
    k_max: int = 200

    # Section III-H: Quality-diversity DPP
    temporal_rho: float = 0.25
    visual_weight: float = 0.75
    temporal_weight: float = 0.25
    psd_eig_tolerance: float = PSD_TOL

    # Section III-I: Deterministic MAP selection
    min_gap: int = 3
    logdet_tolerance: float = 1e-12


@dataclass
class KernelDiagnostics:
    sigma_v: float
    timestamp_range: float
    min_eigval_before_jitter: float
    jitter_applied: float
    max_asymmetry: float
    min_eigval_L: float


@dataclass
class BudgetDiagnostics:
    n_candidates: int
    entropy_H: float
    mean_delta: float
    mean_geometry: float
    k_raw: int
    k_final: int
    fallback_reason: Optional[str] = None


@dataclass
class SelectionOutcome:
    feasible: bool
    indices: NDArray[np.int64]
    used_fallback: bool = False
    infeasible_reason: Optional[str] = None
    partial_size: int = 0
    psd_failures_logged: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Section III-B: Adaptive candidate selection
# ---------------------------------------------------------------------------


def compute_normalized_grayscale_histogram(
    frame_bgr: NDArray[np.uint8],
    bins: int = 256,
) -> NDArray[np.float64]:
    """Compute B-bin grayscale intensity histogram normalized to a probability vector."""
    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).ravel().astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return np.zeros(bins, dtype=np.float64)
    return hist / total


def symmetric_chi_square_distance(
    h_ref: NDArray[np.float64],
    h_cur: NDArray[np.float64],
    epsilon: float = EPS,
) -> float:
    """Symmetric chi-square distance Eq. (4); bounded in [0, 2] for probability vectors."""
    num = (h_ref - h_cur) ** 2
    den = h_ref + h_cur + epsilon
    return float(np.sum(num / den))


def select_adaptive_candidates(
    frames_bgr: Sequence[Optional[NDArray[np.uint8]]],
    source_fps: Optional[float] = None,
    config: Optional[AKFSSpecConfig] = None,
) -> Tuple[List[int], List[float]]:
    """
    Adaptive candidate selection (Section III-B).

    - Compares each source frame against the *last accepted candidate* C_{p(i)}.
    - Fails fast with ValueError if any frame is None (no silent index shifting).
    - Always includes the first and last source frames when M >= 1.

    Returns:
        (candidate_source_indices, per_frame_distances)
    """
    cfg = config or AKFSSpecConfig()
    m = len(frames_bgr)
    if m == 0:
        return [], []

    if source_fps is None:
        stride = 1
    else:
        stride = max(1, int(round(source_fps / cfg.candidate_grid_fps)))

    for idx, frame in enumerate(frames_bgr):
        if frame is None:
            raise ValueError(f"Decode failure at source frame index {idx}; no silent index shifting permitted.")

    candidates: List[int] = [0]
    last_hist = compute_normalized_grayscale_histogram(frames_bgr[0], bins=cfg.hist_bins)  # type: ignore[arg-type]
    distances: List[float] = [0.0]

    for i in range(1, m):
        cur_hist = compute_normalized_grayscale_histogram(frames_bgr[i], bins=cfg.hist_bins)  # type: ignore[arg-type]
        d_i = symmetric_chi_square_distance(last_hist, cur_hist, epsilon=cfg.epsilon)
        distances.append(d_i)

        is_grid = (i % stride) == 0
        is_change = d_i >= cfg.hist_threshold
        is_last = i == (m - 1)
        if is_grid or is_change or is_last:
            candidates.append(i)
            last_hist = cur_hist

    return candidates, distances


# ---------------------------------------------------------------------------
# Section III-C & III-D: Feature L2 normalization and temporal-change signal
# ---------------------------------------------------------------------------


def l2_normalize_features(
    raw_features: NDArray[np.floating],
    epsilon: float = EPS,
) -> NDArray[np.float64]:
    """L2-normalize visual features per Eq. (6)."""
    X = np.asarray(raw_features, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + epsilon)


def compute_temporal_change_signal(
    features: NDArray[np.floating],
    config: Optional[AKFSSpecConfig] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], float, NDArray[np.int64]]:
    """
    Compute raw cosine change delta_i (Eq. 7), percentile-normalized delta_tilde_i (Eq. 8),
    scale threshold nu, and metadata-only change points.
    """
    cfg = config or AKFSSpecConfig()
    X = np.asarray(features, dtype=np.float64)
    n = len(X)
    if n == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            cfg.epsilon,
            np.array([], dtype=np.int64),
        )
    if n == 1:
        return (
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            cfg.epsilon,
            np.array([], dtype=np.int64),
        )

    deltas = np.zeros(n, dtype=np.float64)
    dots = np.sum(X[:-1] * X[1:], axis=1)
    deltas[1:] = 1.0 - dots

    nu = float(np.percentile(deltas[1:], cfg.delta_percentile))
    if nu <= 0.0:
        delta_tilde = np.zeros(n, dtype=np.float64)
        nu_out = 0.0
    else:
        delta_tilde = np.minimum(1.0, np.maximum(0.0, deltas) / (nu + cfg.epsilon))
        nu_out = nu

    change_points: List[int] = []
    non_change_run = 0
    for i in range(n):
        if i == 0:
            non_change_run = 1
            continue
        is_change = nu_out > 0.0 and deltas[i] >= nu_out - cfg.epsilon
        if is_change and non_change_run >= cfg.min_non_change_run:
            change_points.append(i)
            non_change_run = 0
        elif not is_change:
            non_change_run += 1
        else:
            non_change_run = 0

    return deltas, delta_tilde, nu_out, np.asarray(change_points, dtype=np.int64)


# ---------------------------------------------------------------------------
# Section III-E: Geometry validity
# ---------------------------------------------------------------------------


def compute_pair_geometry_score(
    frame_a: Optional[NDArray[np.uint8]],
    frame_b: Optional[NDArray[np.uint8]],
    config: Optional[AKFSSpecConfig] = None,
) -> Tuple[float, int, int]:
    """
    Compute adjacent pair geometry score a_j (Eq. 9) using ORB + Lowe's ratio test (0.75)
    + Fundamental-matrix RANSAC.

    Returns:
        (a_j, n_ratio_matches, n_ransac_inliers)
    """
    cfg = config or AKFSSpecConfig()
    if frame_a is None or frame_b is None:
        return 0.0, 0, 0

    try:
        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY) if frame_a.ndim == 3 else frame_a
        gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY) if frame_b.ndim == 3 else frame_b
    except cv2.error:
        return 0.0, 0, 0

    if cfg.geometry_downscale != 1.0:
        ha, wa = gray_a.shape[:2]
        hb, wb = gray_b.shape[:2]
        gray_a = cv2.resize(gray_a, (max(1, int(wa * cfg.geometry_downscale)), max(1, int(ha * cfg.geometry_downscale))))
        gray_b = cv2.resize(gray_b, (max(1, int(wb * cfg.geometry_downscale)), max(1, int(hb * cfg.geometry_downscale))))

    orb = cv2.ORB_create(nfeatures=cfg.orb_max_keypoints)
    kp1, des1 = orb.detectAndCompute(gray_a, None)
    kp2, des2 = orb.detectAndCompute(gray_b, None)
    if des1 is None or des2 is None or len(kp1) < cfg.min_ransac_inliers or len(kp2) < cfg.min_ransac_inliers:
        return 0.0, 0, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2:
            m1, m2 = pair
            if m1.distance < cfg.lowe_ratio * m2.distance:
                good.append(m1)

    n_ratio = len(good)
    if n_ratio < cfg.min_ratio_matches:
        return 0.0, n_ratio, 0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        F, mask = cv2.findFundamentalMat(
            pts1,
            pts2,
            cv2.FM_RANSAC,
            cfg.ransac_threshold_px,
            cfg.ransac_confidence,
        )
    except cv2.error:
        return 0.0, n_ratio, 0

    if F is None or mask is None:
        return 0.0, n_ratio, 0

    inliers = int(mask.ravel().sum())
    if inliers < cfg.min_ransac_inliers:
        return 0.0, n_ratio, inliers

    a_j = min(1.0, float(inliers) / cfg.inlier_norm_cap)
    return a_j, n_ratio, inliers


def aggregate_frame_geometry_scores(pair_scores: Sequence[float], n_candidates: int) -> NDArray[np.float64]:
    """Aggregate adjacent pair scores a_j into per-frame geometry scores g_i (Eq. 10)."""
    if n_candidates <= 0:
        return np.array([], dtype=np.float64)
    if n_candidates == 1:
        return np.array([0.0], dtype=np.float64)
    a = np.asarray(pair_scores, dtype=np.float64)
    if len(a) != n_candidates - 1:
        raise ValueError(f"Expected {n_candidates - 1} pair scores, got {len(a)}")

    g = np.zeros(n_candidates, dtype=np.float64)
    g[0] = a[0]
    g[-1] = a[-1]
    if n_candidates > 2:
        g[1:-1] = 0.5 * (a[:-1] + a[1:])
    return g


# ---------------------------------------------------------------------------
# Section III-F: Quality score
# ---------------------------------------------------------------------------


def compute_quality_scores(
    delta_tilde: NDArray[np.floating],
    geometry_scores: NDArray[np.floating],
    config: Optional[AKFSSpecConfig] = None,
) -> NDArray[np.float64]:
    """Compute positive frame quality scores q_i per Eq. (11)."""
    cfg = config or AKFSSpecConfig()
    dt = np.asarray(delta_tilde, dtype=np.float64)
    g = np.asarray(geometry_scores, dtype=np.float64)
    if len(dt) != len(g):
        raise ValueError("delta_tilde and geometry_scores must have identical length.")
    raw = cfg.quality_temporal_weight * dt + cfg.quality_geometry_weight * g
    return np.maximum(cfg.epsilon, np.clip(raw, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Section III-G: Entropy-based budget
# ---------------------------------------------------------------------------


def estimate_entropy_budget(
    features: NDArray[np.floating],
    delta_tilde: NDArray[np.floating],
    geometry_scores: NDArray[np.floating],
    fixed_k: Optional[int] = None,
    config: Optional[AKFSSpecConfig] = None,
) -> BudgetDiagnostics:
    """
    Compute 32-component PCA marginal 50-bin Shannon entropy H (Eq. 12) and
    clamped adaptive budget K (Eq. 13-14).
    """
    cfg = config or AKFSSpecConfig()
    X = np.asarray(features, dtype=np.float64)
    n = len(X)
    mean_delta = float(np.mean(delta_tilde)) if len(delta_tilde) > 0 else 0.0
    mean_geom = float(np.mean(geometry_scores)) if len(geometry_scores) > 0 else 0.0

    if fixed_k is not None:
        k_final = min(int(fixed_k), n)
        return BudgetDiagnostics(
            n_candidates=n,
            entropy_H=0.0,
            mean_delta=mean_delta,
            mean_geometry=mean_geom,
            k_raw=int(fixed_k),
            k_final=k_final,
            fallback_reason="fixed_budget_configured",
        )

    if n < 2 or X.ndim != 2 or X.shape[1] == 0:
        return BudgetDiagnostics(
            n_candidates=n,
            entropy_H=0.0,
            mean_delta=mean_delta,
            mean_geometry=mean_geom,
            k_raw=0,
            k_final=min(cfg.k_min, n),
            fallback_reason="insufficient_candidates_for_pca",
        )

    try:
        X_centered = X - np.mean(X, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
        n_comp = min(cfg.pca_components, vt.shape[0])
        proj = X_centered @ vt[:n_comp].T
    except np.linalg.LinAlgError:
        return BudgetDiagnostics(
            n_candidates=n,
            entropy_H=0.0,
            mean_delta=mean_delta,
            mean_geometry=mean_geom,
            k_raw=0,
            k_final=min(cfg.k_min, n),
            fallback_reason="pca_svd_failed",
        )

    log_bins = float(np.log(cfg.entropy_bins))
    h_components: List[float] = []
    for c in range(n_comp):
        col = proj[:, c]
        if not np.all(np.isfinite(col)):
            return BudgetDiagnostics(
                n_candidates=n,
                entropy_H=0.0,
                mean_delta=mean_delta,
                mean_geometry=mean_geom,
                k_raw=0,
                k_final=min(cfg.k_min, n),
                fallback_reason="non_finite_pca_component",
            )
        counts, _ = np.histogram(col, bins=cfg.entropy_bins)
        total = counts.sum()
        if total <= 0:
            h_components.append(0.0)
            continue
        probs = counts.astype(np.float64) / float(total)
        probs = probs[probs > 0.0]
        h_c = float(-np.sum(probs * np.log(probs))) / log_bins
        h_components.append(float(np.clip(h_c, 0.0, 1.0)))

    # Mean across all 32 components (if n_comp < 32 due to small N, remaining components have 0 entropy)
    H = float(np.sum(h_components) / float(cfg.pca_components))
    k_raw_float = np.sqrt(float(n)) * H * (1.0 + mean_delta) * (1.0 + cfg.budget_geometry_weight * mean_geom)
    k_raw = int(round(float(k_raw_float)))
    k_final = min(max(k_raw, cfg.k_min), cfg.k_max, n)

    return BudgetDiagnostics(
        n_candidates=n,
        entropy_H=H,
        mean_delta=mean_delta,
        mean_geometry=mean_geom,
        k_raw=k_raw,
        k_final=k_final,
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# Section III-H: Quality-diversity DPP kernel
# ---------------------------------------------------------------------------


def build_quality_dpp_kernel(
    features: NDArray[np.floating],
    quality: NDArray[np.floating],
    timestamps: Optional[NDArray[np.floating]] = None,
    config: Optional[AKFSSpecConfig] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], KernelDiagnostics]:
    """
    Build PSD convex-combination similarity kernel S (Eq. 15-17) and quality-weighted
    DPP kernel L = diag(q) S diag(q) (Eq. 18).
    """
    cfg = config or AKFSSpecConfig()
    X = np.asarray(features, dtype=np.float64)
    q = np.asarray(quality, dtype=np.float64)
    n = len(X)
    if len(q) != n:
        raise ValueError("features and quality must have identical length.")
    if np.any(q <= 0.0):
        raise ValueError("All quality weights q_i must be strictly positive.")

    if n == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, empty, KernelDiagnostics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Pairwise squared Euclidean distances
    sq_norms = np.sum(X * X, axis=1, keepdims=True)
    sq_dist = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (X @ X.T))
    np.fill_diagonal(sq_dist, 0.0)

    tri_idx = np.triu_indices(n, k=1)
    pair_dists = np.sqrt(sq_dist[tri_idx])
    nonzero = pair_dists[pair_dists > 0.0]
    sigma_v = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
    sigma_v = max(sigma_v, cfg.epsilon)

    K_v = np.exp(-sq_dist / (2.0 * (sigma_v ** 2)))

    t_range = 0.0
    if timestamps is not None and len(timestamps) == n:
        t = np.asarray(timestamps, dtype=np.float64)
        t_range = float(np.max(t) - np.min(t)) if n > 1 else 0.0
        if t_range > 0.0:
            t_sq = (t[:, None] - t[None, :]) ** 2
            K_t = np.exp(-t_sq / (2.0 * ((cfg.temporal_rho * t_range) ** 2)))
        else:
            K_t = np.eye(n, dtype=np.float64)
    else:
        K_t = np.eye(n, dtype=np.float64)

    S_raw = cfg.visual_weight * K_v + cfg.temporal_weight * K_t
    max_asym = float(np.max(np.abs(S_raw - S_raw.T)))
    S = 0.5 * (S_raw + S_raw.T)

    eigvals_S = np.linalg.eigvalsh(S)
    min_eig_before = float(eigvals_S[0])
    jitter = 0.0
    if min_eig_before < cfg.psd_eig_tolerance:
        jitter = -min_eig_before + abs(cfg.psd_eig_tolerance)
        S = S + jitter * np.eye(n, dtype=np.float64)

    L = (q[:, None] * S) * q[None, :]
    L = 0.5 * (L + L.T)
    min_eig_L = float(np.linalg.eigvalsh(L)[0])

    diag = KernelDiagnostics(
        sigma_v=sigma_v,
        timestamp_range=t_range,
        min_eigval_before_jitter=min_eig_before,
        jitter_applied=jitter,
        max_asymmetry=max_asym,
        min_eigval_L=min_eig_L,
    )
    return S, L, diag


# ---------------------------------------------------------------------------
# Section III-I: Deterministic gap-aware MAP selection (Algorithm 1)
# ---------------------------------------------------------------------------


def max_gap_set_size(n: int, min_gap: int = 3) -> int:
    """Linear-time MaxGapSet(N, Delta_min) returning maximum gap-compatible set size."""
    if n <= 0:
        return 0
    if min_gap <= 1:
        return n
    count = 0
    last = -min_gap
    for i in range(n):
        if i - last >= min_gap:
            count += 1
            last = i
    return count


def gap_fill_dp(
    quality: NDArray[np.floating],
    k: int,
    min_gap: int = 3,
) -> Optional[NDArray[np.int64]]:
    """
    Deterministic DP fallback GapFill(q, N, K, Delta_min).

    Returns exactly K sorted candidate indices with pairwise gap >= min_gap that maximize
    sum_{i in Y} q_i, breaking ties by lexicographically smallest sorted index tuple.
    """
    q = np.asarray(quality, dtype=np.float64)
    n = len(q)
    if k == 0:
        return np.array([], dtype=np.int64)
    if k > n or max_gap_set_size(n, min_gap) < k:
        return None

    # dp[i][c] = (best_sum, best_tuple) using indices from 0..i-1 choosing c items.
    # For tie-breaking by lexicographically smallest sorted tuple, we compare
    # (sum_val, -tuple) -> higher sum wins, then smaller tuple wins.
    neg_inf = -1e300
    dp_sum: List[List[float]] = [[neg_inf] * (k + 1) for _ in range(n + 1)]
    dp_tup: List[List[Optional[Tuple[int, ...]]]] = [[None] * (k + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp_sum[i][0] = 0.0
        dp_tup[i][0] = ()

    tol = 1e-12
    for i in range(1, n + 1):
        idx = i - 1
        prev_prefix = max(0, i - min_gap)
        for c in range(1, min(k, i) + 1):
            # Option 1: skip idx
            best_s = dp_sum[i - 1][c]
            best_t = dp_tup[i - 1][c]

            # Option 2: take idx (requires c-1 items from 0..prev_prefix-1)
            prev_s = dp_sum[prev_prefix][c - 1]
            prev_t = dp_tup[prev_prefix][c - 1]
            if prev_t is not None:
                cand_s = prev_s + float(q[idx])
                cand_t = prev_t + (idx,)
                if best_t is None or cand_s > best_s + tol:
                    best_s = cand_s
                    best_t = cand_t
                elif abs(cand_s - best_s) <= tol and cand_t < best_t:
                    best_s = cand_s
                    best_t = cand_t

            dp_sum[i][c] = best_s
            dp_tup[i][c] = best_t

    result = dp_tup[n][k]
    if result is None:
        return None
    return np.asarray(result, dtype=np.int64)


def select_gap_aware_map(
    L: NDArray[np.float64],
    quality: NDArray[np.floating],
    k: int,
    config: Optional[AKFSSpecConfig] = None,
) -> SelectionOutcome:
    """
    Algorithm 1: Gap-aware deterministic quality-DPP MAP selection.

    - Checks K > N and MaxGapSet(N, Delta_min) < K upfront.
    - Enforces |i - j| >= Delta_min during eligibility.
    - Tie-breaking: largest Delta(i | Y), then larger q_i, then smaller candidate index.
    - Uses GapFill DP fallback if greedy stalls, and logs fallback usage.
    - Returns temporal-sorted indices only after selection finishes.
    """
    cfg = config or AKFSSpecConfig()
    q = np.asarray(quality, dtype=np.float64)
    n = L.shape[0]
    min_gap = cfg.min_gap

    if k < 0:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason="negative_budget",
        )
    if k == 0:
        return SelectionOutcome(feasible=True, indices=np.array([], dtype=np.int64))
    if k > n:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason=f"requested_budget_exceeds_candidates (K={k}, N={n})",
        )
    if max_gap_set_size(n, min_gap) < k:
        return SelectionOutcome(
            feasible=False,
            indices=np.array([], dtype=np.int64),
            infeasible_reason=f"no_gap_compatible_set (K={k}, N={n}, gap={min_gap})",
        )

    selected: List[int] = []
    current_logdet = 0.0
    stalled = False
    psd_failures = 0

    # Incremental Cholesky / Schur-complement buffers for O(N K^2) greedy MAP:
    # d2[i] stores the conditional marginal variance L_{ii} - ||c_i||_2^2 given Y.
    d2 = np.diag(L).astype(np.float64).copy()
    C = np.zeros((k, n), dtype=np.float64)

    for s in range(k):
        eligible = [
            i for i in range(n)
            if all(abs(i - j) >= min_gap for j in selected)
        ]
        if not eligible:
            stalled = True
            break

        best_idx = -1
        best_gain = -np.inf
        best_q = -np.inf
        best_new_logdet = -np.inf

        for idx in eligible:
            d2_val = float(d2[idx])
            if d2_val > cfg.logdet_tolerance and np.isfinite(d2_val):
                gain = float(np.log(d2_val))
                new_logdet = current_logdet + gain
            else:
                # Direct slogdet fallback when incremental residual hits tolerance
                if not selected:
                    val = float(L[idx, idx])
                    if val <= 0.0 or not np.isfinite(val):
                        psd_failures += 1
                        continue
                    new_logdet = float(np.log(val))
                    gain = new_logdet
                else:
                    test_set = selected + [idx]
                    sub = L[np.ix_(test_set, test_set)]
                    sign, logdet = np.linalg.slogdet(sub)
                    if sign <= 0.0 or not np.isfinite(logdet):
                        psd_failures += 1
                        continue
                    new_logdet = float(logdet)
                    gain = new_logdet - current_logdet

            # Declared deterministic tie order:
            # 1) largest Delta(i | Y), 2) larger q_i, 3) smaller index i
            is_better = False
            if best_idx == -1:
                is_better = True
            elif gain > best_gain + cfg.logdet_tolerance:
                is_better = True
            elif abs(gain - best_gain) <= cfg.logdet_tolerance:
                if float(q[idx]) > best_q + cfg.logdet_tolerance:
                    is_better = True
                elif abs(float(q[idx]) - best_q) <= cfg.logdet_tolerance and idx < best_idx:
                    is_better = True

            if is_better:
                best_idx = idx
                best_gain = gain
                best_q = float(q[idx])
                best_new_logdet = new_logdet

        if best_idx < 0:
            stalled = True
            break

        selected.append(best_idx)
        current_logdet = best_new_logdet

        if s + 1 < k:
            d2_star = float(d2[best_idx])
            if d2_star <= cfg.logdet_tolerance or not np.isfinite(d2_star):
                d2_star = float(np.exp(best_gain))
            if d2_star > 0.0 and np.isfinite(d2_star):
                denom = float(np.sqrt(d2_star))
                if s == 0:
                    e = L[best_idx, :] / denom
                else:
                    e = (L[best_idx, :] - (C[:s, best_idx] @ C[:s, :])) / denom
                C[s, :] = e
                d2 = d2 - e * e
            else:
                # Force direct slogdet fallback on subsequent steps if rank-1 update cannot proceed
                d2[:] = 0.0

    if stalled:
        fallback = gap_fill_dp(q, k, min_gap=min_gap)
        if fallback is None:
            return SelectionOutcome(
                feasible=False,
                indices=np.array([], dtype=np.int64),
                used_fallback=True,
                infeasible_reason="greedy_stalled_and_gapfill_infeasible",
                partial_size=len(selected),
                psd_failures_logged=psd_failures,
            )
        return SelectionOutcome(
            feasible=True,
            indices=np.sort(fallback),
            used_fallback=True,
            partial_size=len(selected),
            psd_failures_logged=psd_failures,
        )

    return SelectionOutcome(
        feasible=True,
        indices=np.sort(np.asarray(selected, dtype=np.int64)),
        used_fallback=False,
        partial_size=len(selected),
        psd_failures_logged=psd_failures,
    )
