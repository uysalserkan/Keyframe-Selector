"""
Configuration dataclasses for all pipeline hyperparameters (H1-H10).

Hyperparameter Reference:
    H1: CLIP model variant
    H2: Frame sampling FPS
    H3: Temporal change threshold τΔ percentile
    H4: Temporal encoding weight α
    H5: Entropy histogram bin count
    H6: Keyframe count scaling factor β
    H7: Feature kernel bandwidth σf
    H8: Temporal kernel bandwidth σt
    H9: DPP sampling mode
    H10: Motion encoding weight γ
"""

from dataclasses import dataclass, field
from typing import Literal, Optional
from pathlib import Path
import yaml


@dataclass
class FrameSamplingConfig:
    """Configuration for frame extraction from video."""
    
    # H2: Frames per second to sample
    fps: float = 1.0
    
    # Adaptive sampling based on scene changes
    adaptive: bool = False
    adaptive_threshold: float = 30.0  # Scene change threshold
    
    # Output settings
    output_format: str = "jpg"
    jpeg_quality: int = 95
    # Parallel cv2.imread when loading a frame directory (see min_frames_for_parallel_load)
    parallel_load_frames: bool = True
    min_frames_for_parallel_load: int = 16
    # Frozen AKFS spec adaptive sampling (L1 prob hist, symmetric chi2, last-accepted ref)
    use_spec_adaptive: bool = False
    hist_bins: int = 256
    epsilon: float = 1e-10
    always_include_first_and_last: bool = False
    fail_on_decode_error: bool = False


@dataclass
class CLIPEncoderConfig:
    """Configuration for CLIP embedding extraction."""
    
    # H1: CLIP model variant
    model_name: str = "ViT-L/14"
    
    # H4: Temporal encoding weight α
    temporal_weight: float = 0.1
    
    # Processing settings
    batch_size: int = 32
    use_fp16: bool = True  # Mixed precision for faster inference
    
    # Device selection (auto-detected if None)
    device: Optional[str] = None


@dataclass
class DINOv3EncoderConfig:
    """Configuration for DINOv3 embedding extraction via Hugging Face Transformers."""
    
    # Model identifier on Hugging Face Hub
    # Options include:
    #   - facebook/dinov2-small, facebook/dinov2-base, facebook/dinov2-large
    #   - facebook/dinov2-giant
    model_id: str = "facebook/dinov2-base"
    
    # Model revision for reproducibility (None = latest)
    revision: Optional[str] = None
    
    # H4: Temporal encoding weight α (same semantics as CLIP)
    temporal_weight: float = 0.1
    
    # Pooling strategy for CLS token extraction
    # Options: "cls" (CLS token), "mean" (mean of patch tokens)
    pooling: Literal["cls", "mean"] = "cls"
    
    # Processing settings
    batch_size: int = 32
    use_fp16: bool = True  # Mixed precision for faster inference on CUDA
    
    # Device selection (auto-detected if None)
    device: Optional[str] = None


@dataclass
class TemporalAnalysisConfig:
    """Configuration for temporal change analysis."""
    
    # H3: Percentile threshold for significant changes
    delta_percentile: float = 90.0
    
    # Smoothing for noisy videos
    use_ema_smoothing: bool = False
    ema_alpha: float = 0.3  # EMA decay factor
    
    # Minimum gap between detected change points
    min_segment_frames: int = 3
    
    # GPU acceleration for delta computation
    use_gpu: bool = True
    # Spec cosine temporal-change metric ("l2" legacy vs "cosine" AKFS spec)
    metric: Literal["l2", "cosine"] = "l2"
    epsilon: float = 1e-10


@dataclass
class EntropyEstimatorConfig:
    """Configuration for content density estimation."""
    
    # H5: Number of histogram bins for entropy calculation
    num_bins: int = 50
    
    # H6: Scaling factor β for keyframe count
    beta: float = 1.0
    
    # PCA dimensionality reduction
    pca_components: int = 32
    
    # Bounds for adaptive K
    k_min: int = 3
    k_max: int = 50
    
    # Numerical stability
    epsilon: float = 1e-10
    
    # GPU acceleration for PCA computation
    use_gpu: bool = True
    
    # Boost K using mean pairwise geometry score (SfM proxy)
    use_geometry_k: bool = False
    geometry_k_weight: float = 0.35
    # Spec 32-component marginal PCA entropy and rounded K
    use_marginal_pca_entropy: bool = False
    round_k: bool = False


@dataclass
class DPPKernelConfig:
    """Configuration for DPP kernel construction."""
    
    # H7: Feature kernel bandwidth σf (None = use median heuristic)
    sigma_f: Optional[float] = None
    
    # H8: Temporal kernel bandwidth σt as fraction of video length
    sigma_t_ratio: float = 0.2
    
    # Kernel combination method
    combine_method: Literal["hadamard", "additive", "convex"] = "hadamard"
    
    # Use GPU for kernel computation
    use_gpu: bool = True
    
    # Semantic vs geometric vs fused feature kernel (requires pairwise geometry when not semantic)
    feature_source: Literal["semantic", "geometric", "fused"] = "semantic"
    # Convex blend for fused: alpha_semantic * K_sem + (1 - alpha_semantic) * K_geo (each PSD-preserving)
    alpha_semantic: float = 0.5
    # Bandwidth for geometric RBF (None = median heuristic on 1 - affinity)
    sigma_geometric: Optional[float] = None
    # Spec convex visual/temporal fusion & quality sandwich L = diag(q) S diag(q)
    visual_weight: float = 0.75
    temporal_weight: float = 0.25
    use_2sigma_sq: bool = False
    psd_eig_tolerance: float = -1e-8
    use_quality_scaling: bool = False


@dataclass
class SelectorConfig:
    """Configuration for keyframe selection."""
    
    # Selection method: dpp, kmeans, hdbscan, or sequential_geometric (needs geometry scores)
    method: Literal["dpp", "kmeans", "hdbscan", "sequential_geometric"] = "dpp"
    
    # === DPP-specific parameters ===
    # H9: DPP sampling mode (only used when method="dpp")
    mode: Literal["sample", "map"] = "sample"  # sample = stochastic, map = deterministic
    
    # === Common parameters ===
    # Override K from entropy estimator (None = use adaptive K)
    # Not used for HDBSCAN (which determines K automatically)
    fixed_k: Optional[int] = None
    
    # Random seed for reproducibility
    seed: int = 42
    
    # Number of samples for stochastic mode (only used when method="dpp" and mode="sample")
    num_samples: int = 1
    
    # Minimum gap between selected frames (prevents temporal clustering)
    # Set to 0 to disable. Applies to all selection methods.
    min_frame_gap: int = 5
    
    # Include detected change points in selection (only used when method="dpp")
    # Ensures scene transitions are captured
    include_change_points: bool = True
    
    # === K-means specific parameters ===
    # Initialization method for K-means
    kmeans_init: Literal["k-means++", "random"] = "k-means++"
    
    # Number of times K-means is run with different initializations
    kmeans_n_init: int = 10
    
    # Maximum number of iterations for K-means
    kmeans_max_iter: int = 300
    
    # GPU acceleration for K-means
    kmeans_use_gpu: bool = True
    
    # === HDBSCAN specific parameters ===
    # Minimum number of samples in a neighborhood for a point to be considered as a core point
    hdbscan_min_cluster_size: int = 2
    
    # Minimum number of samples in a neighborhood for a point to be considered as part of a dense neighborhood
    # If None, defaults to min_cluster_size
    hdbscan_min_samples: Optional[int] = None
    
    # A distance threshold for cluster formation
    hdbscan_cluster_selection_epsilon: float = 0.0
    
    # Method used to select clusters from the cluster hierarchy
    hdbscan_cluster_selection_method: Literal["eom", "leaf"] = "eom"
    
    # GPU acceleration for DPP greedy MAP
    dpp_use_gpu: bool = True
    
    # sequential_geometric: advance when bottleneck edge score >= threshold (parallax proxy)
    sequential_min_score: float = 0.12
    sequential_max_span: int = 45
    
    # Concatenate geometry point features to embeddings for K-means when True
    kmeans_fuse_geometry_features: bool = False
    # Spec gap-aware Cholesky MAP + DP GapFill selector
    use_spec_map: bool = False
    logdet_tolerance: float = 1e-12


@dataclass
class PairwiseGeometryConfig:
    """Two-view geometry proxy on consecutive frames (ORB + fundamental matrix)."""
    
    enabled: bool = False
    n_features: int = 500
    ratio_test: float = 0.75
    ransac_threshold: float = 1.0
    ransac_confidence: float = 0.99
    # Resize grayscale before ORB (1.0 = full resolution)
    downscale: float = 0.5
    # Parallelize consecutive frame-pair ORB/F-matrix (ThreadPoolExecutor)
    parallel_pairs: bool = True
    # Use thread pool only when there are at least this many pairs
    min_pairs_for_parallel: int = 8
    # Spec ORB + Lowe ratio test (knnMatch k=2) + F-RANSAC inlier cap
    use_lowe_ratio: bool = False
    min_ratio_matches: int = 20
    min_ransac_inliers: int = 8
    inlier_norm_cap: float = 100.0


@dataclass
class MotionConfig:
    """Configuration for optional motion awareness."""
    
    # Enable motion encoding
    enabled: bool = False
    
    # H10: Motion encoding weight γ
    gamma: float = 0.1
    
    # Optical flow method
    method: Literal["farneback", "raft"] = "farneback"
    
    # Flow computation settings
    flow_scale: float = 0.5  # Downscale factor for flow computation


@dataclass
class PipelineConfig:
    """Master configuration combining all pipeline stages."""
    
    # Video input
    video_path: Optional[Path] = None
    frame_dir: Optional[Path] = None
    
    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("output"))
    save_intermediate: bool = False
    
    # Encoder backend selection
    encoder_backend: Literal["clip", "dinov3"] = "clip"
    
    # Global device setting (overrides individual component settings)
    # None = auto-detect, "cuda" = GPU, "cpu" = CPU
    device: Optional[str] = None
    
    # Stage configurations
    frame_sampling: FrameSamplingConfig = field(default_factory=FrameSamplingConfig)
    clip_encoder: CLIPEncoderConfig = field(default_factory=CLIPEncoderConfig)
    dinov3_encoder: DINOv3EncoderConfig = field(default_factory=DINOv3EncoderConfig)
    temporal_analysis: TemporalAnalysisConfig = field(default_factory=TemporalAnalysisConfig)
    entropy_estimator: EntropyEstimatorConfig = field(default_factory=EntropyEstimatorConfig)
    dpp_kernel: DPPKernelConfig = field(default_factory=DPPKernelConfig)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    
    # Ablation toggles
    use_temporal_encoding: bool = True
    use_entropy_k: bool = True
    use_temporal_kernel: bool = True
    
    # Pipeline objective presets (semantic = default; geometric_sfm enables pairwise geometry; akfs_spec = frozen spec)
    pipeline_objective: Literal["semantic", "reconstruction", "geometric_sfm", "akfs_spec"] = "semantic"
    
    pairwise_geometry: PairwiseGeometryConfig = field(default_factory=PairwiseGeometryConfig)
    quality_temporal_weight: float = 0.65
    quality_geometry_weight: float = 0.35
    
    # Global settings
    random_seed: int = 42
    verbose: bool = True
    # None = all logical CPUs (see utils.threading_env.resolve_num_threads)
    num_threads: Optional[int] = None
    
    def __post_init__(self):
        """Convert paths to Path objects if needed."""
        if self.video_path is not None and not isinstance(self.video_path, Path):
            self.video_path = Path(self.video_path)
        if self.frame_dir is not None and not isinstance(self.frame_dir, Path):
            self.frame_dir = Path(self.frame_dir)
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)
    
    @classmethod
    def from_akfs_spec(cls, spec_dict: dict) -> "PipelineConfig":
        """Build a PipelineConfig from a frozen config.akfs_spec.yaml dictionary."""
        samp = spec_dict.get("adaptive_sampling", {})
        vis = spec_dict.get("visual_encoder", {})
        temp = spec_dict.get("temporal_change", {})
        geom = spec_dict.get("geometry_validity", {})
        qual = spec_dict.get("quality_score", {})
        ent = spec_dict.get("entropy_budget", {})
        kern = spec_dict.get("dpp_kernel", {})
        sel = spec_dict.get("selector", {})

        return cls(
            encoder_backend="dinov3",
            frame_sampling=FrameSamplingConfig(
                fps=float(samp.get("candidate_grid_fps", 25.0)),
                adaptive=True,
                adaptive_threshold=float(samp.get("hist_threshold", 0.25)),
                use_spec_adaptive=True,
                hist_bins=int(samp.get("hist_bins", 256)),
                epsilon=float(samp.get("epsilon", 1e-10)),
                always_include_first_and_last=bool(samp.get("always_include_first_and_last", True)),
                fail_on_decode_error=bool(samp.get("fail_on_decode_error", True)),
            ),
            dinov3_encoder=DINOv3EncoderConfig(
                model_id=str(vis.get("model_id", "facebook/dinov2-base")),
                pooling=vis.get("pooling", "cls"),
                batch_size=int(vis.get("batch_size", 32)),
                temporal_weight=0.0,
            ),
            temporal_analysis=TemporalAnalysisConfig(
                delta_percentile=float(temp.get("delta_percentile", 85.0)),
                use_ema_smoothing=bool(temp.get("use_ema_smoothing", False)),
                min_segment_frames=int(temp.get("min_non_change_run", 2)),
                metric="cosine",
                epsilon=float(samp.get("epsilon", 1e-10)),
            ),
            pairwise_geometry=PairwiseGeometryConfig(
                enabled=True,
                n_features=int(geom.get("orb_max_keypoints", 500)),
                downscale=float(geom.get("downscale", 0.5)),
                ratio_test=float(geom.get("lowe_ratio", 0.75)),
                min_ratio_matches=int(geom.get("min_ratio_matches", 20)),
                min_ransac_inliers=int(geom.get("min_ransac_inliers", 8)),
                ransac_threshold=float(geom.get("ransac_threshold_px", 1.0)),
                ransac_confidence=float(geom.get("ransac_confidence", 0.99)),
                inlier_norm_cap=float(geom.get("inlier_norm_cap", 100.0)),
                use_lowe_ratio=True,
            ),
            entropy_estimator=EntropyEstimatorConfig(
                num_bins=int(ent.get("entropy_bins", 50)),
                beta=1.0,
                pca_components=int(ent.get("pca_components", 32)),
                k_min=int(ent.get("k_min", 10)),
                k_max=int(ent.get("k_max", 200)),
                use_geometry_k=True,
                geometry_k_weight=float(ent.get("budget_geometry_weight", 0.35)),
                use_marginal_pca_entropy=True,
                round_k=True,
            ),
            dpp_kernel=DPPKernelConfig(
                sigma_t_ratio=float(kern.get("temporal_rho", 0.25)),
                combine_method="convex",
                visual_weight=float(kern.get("visual_weight", 0.75)),
                temporal_weight=float(kern.get("temporal_weight", 0.25)),
                use_2sigma_sq=True,
                psd_eig_tolerance=float(kern.get("psd_eig_tolerance", -1e-8)),
                use_quality_scaling=True,
            ),
            selector=SelectorConfig(
                method="dpp",
                mode="map",
                seed=int(sel.get("random_seed", 42)),
                min_frame_gap=int(sel.get("min_gap", 3)),
                include_change_points=False,
                use_spec_map=True,
            ),
            motion=MotionConfig(enabled=False),
            use_temporal_encoding=bool(vis.get("concatenate_timestamp", False)),
            use_entropy_k=True,
            use_temporal_kernel=True,
            pipeline_objective="akfs_spec",
            quality_temporal_weight=float(qual.get("temporal_weight", 0.65)),
            quality_geometry_weight=float(qual.get("geometry_weight", 0.35)),
            random_seed=int(sel.get("random_seed", 42)),
        )

    @classmethod
    def from_dict(cls, config_dict: dict) -> "PipelineConfig":
        """Create config from a dictionary (e.g., loaded from YAML/JSON)."""
        data = dict(config_dict)
        if "spec_version" in data:
            return cls.from_akfs_spec(data)
        # Extract nested configs
        frame_sampling = FrameSamplingConfig(**data.pop("frame_sampling", {}))
        clip_encoder = CLIPEncoderConfig(**data.pop("clip_encoder", {}))
        dinov3_encoder = DINOv3EncoderConfig(**data.pop("dinov3_encoder", {}))
        temporal_analysis = TemporalAnalysisConfig(**data.pop("temporal_analysis", {}))
        entropy_estimator = EntropyEstimatorConfig(**data.pop("entropy_estimator", {}))
        dpp_kernel = DPPKernelConfig(**data.pop("dpp_kernel", {}))
        selector = SelectorConfig(**data.pop("selector", {}))
        motion = MotionConfig(**data.pop("motion", {}))
        pairwise_geometry = PairwiseGeometryConfig(**data.pop("pairwise_geometry", {}))
        
        return cls(
            frame_sampling=frame_sampling,
            clip_encoder=clip_encoder,
            dinov3_encoder=dinov3_encoder,
            temporal_analysis=temporal_analysis,
            entropy_estimator=entropy_estimator,
            dpp_kernel=dpp_kernel,
            selector=selector,
            motion=motion,
            pairwise_geometry=pairwise_geometry,
            **data,
        )
    
    def to_dict(self) -> dict:
        """Serialize config to dictionary for logging/saving."""
        from dataclasses import asdict
        return asdict(self)
    
    def __str__(self) -> str:
        """Return string representation of config."""
        return yaml.dump(self.to_dict(), indent=4)
