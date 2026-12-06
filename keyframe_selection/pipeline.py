"""
Main pipeline orchestration.

Combines all modules into a cohesive end-to-end keyframe selection pipeline
with support for ablation studies and configurable stages.
"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

import numpy as np

from .akfs_spec import AKFSSpecConfig, compute_quality_scores, l2_normalize_features
from .config import PipelineConfig
from .types import (
    EmbeddingBatch,
    FrameBatch,
    KeyframeResult,
    PipelineResult,
)
from .frame_sampling import FrameSampler
from .temporal_analysis import TemporalDeltaComputer
from .entropy_estimator import EntropyKEstimator
from .dpp_kernel import DPPKernelBuilder
from .selector import DPPSelector
from .motion import MotionEncoder
from .pairwise_geometry import (
    compute_consecutive_fundamental_scores,
    compute_frame_geometry_scores,
    compute_geometry_point_features,
)
from .utils.timing import Timer
from .utils.io import set_global_seed, ensure_dir
from .utils.threading_env import configure_host_threading, get_last_configured_num_threads

if TYPE_CHECKING:
    from .clip_encoder import CLIPTemporalEncoder
    from .dinov3_encoder import DINOv3TemporalEncoder

logger = logging.getLogger(__name__)

# Type alias for image encoders
ImageEncoder = Union["CLIPTemporalEncoder", "DINOv3TemporalEncoder"]


class KeyframeSelectionPipeline:
    """
    End-to-end keyframe selection pipeline.
    
    Orchestrates all stages:
        1. Frame sampling (from video or directory)
        2. Image embedding extraction with temporal encoding (CLIP or DINOv3)
        3. Optional motion feature extraction
        4. Temporal change analysis
        5. Entropy-based K estimation
        6. DPP kernel construction
        7. Diversity-aware subset selection
    
    Supports ablation toggles for:
        - Temporal encoding (H4)
        - Entropy-based adaptive K
        - Temporal kernel in DPP
        - Motion awareness (H10)
    
    Supports multiple encoder backends:
        - "clip": OpenAI CLIP models (default)
        - "dinov3": Meta DINOv2/v3 models via Hugging Face
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Pipeline configuration. Uses defaults if None.
        """
        self.config = config or PipelineConfig()
        if self.config.pipeline_objective == "akfs_spec":
            self._enforce_akfs_spec_flags()
        
        # Set global seed for reproducibility
        set_global_seed(self.config.random_seed)
        
        # Initialize modules lazily
        self._frame_sampler: Optional[FrameSampler] = None
        self._image_encoder: Optional[ImageEncoder] = None
        self._motion_encoder: Optional[MotionEncoder] = None
        self._temporal_analyzer: Optional[TemporalDeltaComputer] = None
        self._entropy_estimator: Optional[EntropyKEstimator] = None
        self._kernel_builder: Optional[DPPKernelBuilder] = None
        self._selector: Optional[DPPSelector] = None

    def _enforce_akfs_spec_flags(self) -> None:
        """Align sub-configs to the frozen AKFS specification when pipeline_objective == 'akfs_spec'."""
        c = self.config
        c.use_temporal_encoding = False
        c.motion = replace(c.motion, enabled=False)
        c.frame_sampling = replace(
            c.frame_sampling,
            adaptive=True,
            use_spec_adaptive=True,
            always_include_first_and_last=True,
            fail_on_decode_error=True,
        )
        c.temporal_analysis = replace(
            c.temporal_analysis,
            metric="cosine",
            use_ema_smoothing=False,
        )
        c.pairwise_geometry = replace(
            c.pairwise_geometry,
            enabled=True,
            use_lowe_ratio=True,
        )
        c.entropy_estimator = replace(
            c.entropy_estimator,
            use_marginal_pca_entropy=True,
            use_geometry_k=True,
            round_k=True,
        )
        c.dpp_kernel = replace(
            c.dpp_kernel,
            combine_method="convex",
            use_2sigma_sq=True,
            use_quality_scaling=True,
        )
        c.selector = replace(
            c.selector,
            method="dpp",
            mode="map",
            use_spec_map=True,
            include_change_points=False,
        )
    
    @property
    def frame_sampler(self) -> FrameSampler:
        if self._frame_sampler is None:
            self._frame_sampler = FrameSampler(self.config.frame_sampling)
        return self._frame_sampler
    
    @property
    def image_encoder(self) -> ImageEncoder:
        """
        Get the image encoder based on config.encoder_backend.
        
        Returns:
            CLIPTemporalEncoder if backend is "clip",
            DINOv3TemporalEncoder if backend is "dinov3".
        """
        if self._image_encoder is None:
            if self.config.encoder_backend == "dinov3":
                from .dinov3_encoder import DINOv3TemporalEncoder

                self._image_encoder = DINOv3TemporalEncoder(self.config.dinov3_encoder)
                logger.info(f"Using DINOv3 encoder: {self.config.dinov3_encoder.model_id}")
            else:
                # Default to CLIP
                from .clip_encoder import CLIPTemporalEncoder

                self._image_encoder = CLIPTemporalEncoder(self.config.clip_encoder)
                logger.info(f"Using CLIP encoder: {self.config.clip_encoder.model_name}")
        return self._image_encoder
    
    @property
    def clip_encoder(self) -> "CLIPTemporalEncoder":
        """
        Get CLIP encoder (for backward compatibility).
        
        Note: Prefer using `image_encoder` property for new code.
        """
        if self.config.encoder_backend != "clip":
            logger.warning(
                "Accessing clip_encoder property but encoder_backend is "
                f"'{self.config.encoder_backend}'. Consider using image_encoder instead."
            )
        if self._image_encoder is None:
            from .clip_encoder import CLIPTemporalEncoder

            self._image_encoder = CLIPTemporalEncoder(self.config.clip_encoder)
        return self._image_encoder  # type: ignore
    
    @property
    def motion_encoder(self) -> MotionEncoder:
        if self._motion_encoder is None:
            self._motion_encoder = MotionEncoder(self.config.motion)
        return self._motion_encoder
    
    @property
    def temporal_analyzer(self) -> TemporalDeltaComputer:
        if self._temporal_analyzer is None:
            self._temporal_analyzer = TemporalDeltaComputer(self.config.temporal_analysis)
        return self._temporal_analyzer
    
    def _entropy_estimator_config(self):
        """Use geometry-aware K boost for geometric_sfm objective when not explicitly disabled."""
        ec = self.config.entropy_estimator
        if self.config.pipeline_objective == "geometric_sfm" and not ec.use_geometry_k:
            return replace(ec, use_geometry_k=True)
        return ec
    
    @property
    def entropy_estimator(self) -> EntropyKEstimator:
        if self._entropy_estimator is None:
            self._entropy_estimator = EntropyKEstimator(self._entropy_estimator_config())
        return self._entropy_estimator
    
    @property
    def kernel_builder(self) -> DPPKernelBuilder:
        if self._kernel_builder is None:
            self._kernel_builder = DPPKernelBuilder(self.config.dpp_kernel)
        return self._kernel_builder
    
    @property
    def selector(self) -> DPPSelector:
        if self._selector is None:
            self._selector = DPPSelector(self.config.selector)
        return self._selector
    
    def run(
        self,
        video_path: Optional[Union[str, Path]] = None,
        frame_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> PipelineResult:
        """
        Run the complete keyframe selection pipeline.
        
        Args:
            video_path: Path to video file (extracts frames).
            frame_dir: Path to directory with pre-extracted frames.
            output_dir: Directory to save results.
        
        Returns:
            PipelineResult with keyframes and intermediate results.
        
        Raises:
            ValueError: If neither video_path nor frame_dir is provided.
        """
        # Resolve paths from config if not provided
        video_path = video_path or self.config.video_path
        frame_dir = frame_dir or self.config.frame_dir
        output_dir = output_dir or self.config.output_dir
        
        if video_path is None and frame_dir is None:
            raise ValueError("Either video_path or frame_dir must be provided")

        configure_host_threading(self.config.num_threads)
        
        timing = {}
        
        # Stage 1: Frame sampling
        with Timer("1_frame_sampling", log=self.config.verbose) as t:
            if video_path is not None:
                frame_batch = self.frame_sampler.sample_video(
                    video_path,
                    output_dir=output_dir / "frames" if output_dir else None,
                )
            else:
                frame_batch = self.frame_sampler.load_frames_from_directory(
                    frame_dir,
                    video_fps=self.config.frame_sampling.fps,
                    max_workers=get_last_configured_num_threads(),
                )
                if self.config.frame_sampling.use_spec_adaptive:
                    frame_batch = self.frame_sampler.sample_frame_batch(frame_batch)
        timing["frame_sampling"] = t.elapsed
        
        logger.info(f"Loaded {len(frame_batch)} frames")
        
        # Stage 2: Image encoding with temporal encoding (CLIP or DINOv3)
        with Timer(f"2_{self.config.encoder_backend}_encoding", log=self.config.verbose) as t:
            embedding_batch = self.image_encoder.encode(
                frame_batch,
                add_temporal=self.config.use_temporal_encoding,
            )
            if self.config.pipeline_objective == "akfs_spec" and len(embedding_batch) > 0:
                embedding_batch.embeddings = l2_normalize_features(embedding_batch.embeddings).astype(np.float32)
                embedding_batch.temporal_embeddings = None
        # Keep timing key as "clip_encoding" for backward compatibility
        timing[f"2_{self.config.encoder_backend}_encoding"] = t.elapsed
        
        # Stage 2b: Optional motion encoding
        if self.config.motion.enabled:
            with Timer("2b_motion_encoding", log=self.config.verbose) as t:
                motion_features = self.motion_encoder.compute_motion_features(frame_batch)
                embedding_batch.motion_features = motion_features
                
                # Augment embeddings with motion if using temporal embeddings
                if embedding_batch.temporal_embeddings is not None:
                    embedding_batch.temporal_embeddings = self.motion_encoder.augment_embeddings(
                        embedding_batch.temporal_embeddings,
                        motion_features,
                    )
                else:
                    embedding_batch.temporal_embeddings = self.motion_encoder.augment_embeddings(
                        embedding_batch.embeddings,
                        motion_features,
                    )
            timing["motion_encoding"] = t.elapsed
        
        # Pairwise geometry (ORB + F-matrix) for geometric_sfm / akfs_spec / fused kernels / sequential selection
        pairwise_cfg = self.config.pairwise_geometry
        if self.config.pipeline_objective in ("geometric_sfm", "akfs_spec") and not pairwise_cfg.enabled:
            pairwise_cfg = replace(pairwise_cfg, enabled=True)
        if pairwise_cfg.enabled and len(frame_batch) >= 2:
            with Timer("2c_pairwise_geometry", log=self.config.verbose) as t:
                scores = compute_consecutive_fundamental_scores(
                    frame_batch,
                    pairwise_cfg,
                    max_workers=get_last_configured_num_threads(),
                )
                embedding_batch.geometry_consecutive_scores = scores
                embedding_batch.geometry_point_features = compute_geometry_point_features(
                    scores,
                    len(frame_batch),
                )
                embedding_batch.geometry_frame_scores = compute_frame_geometry_scores(
                    scores,
                    len(frame_batch),
                )
            timing["pairwise_geometry"] = t.elapsed
        elif self.config.pipeline_objective == "akfs_spec":
            embedding_batch.geometry_frame_scores = np.zeros(len(frame_batch), dtype=np.float64)
        
        # Stage 3: Temporal change analysis
        with Timer("3_temporal_analysis", log=self.config.verbose) as t:
            temporal_result = self.temporal_analyzer.compute(embedding_batch)
        timing["temporal_analysis"] = t.elapsed

        if self.config.pipeline_objective == "akfs_spec" and len(frame_batch) > 0:
            dt = (
                temporal_result.delta_tilde
                if temporal_result.delta_tilde is not None
                else np.zeros(len(frame_batch), dtype=np.float64)
            )
            g_scores = (
                embedding_batch.geometry_frame_scores
                if embedding_batch.geometry_frame_scores is not None
                else np.zeros(len(frame_batch), dtype=np.float64)
            )
            spec_q_cfg = AKFSSpecConfig(
                quality_temporal_weight=self.config.quality_temporal_weight,
                quality_geometry_weight=self.config.quality_geometry_weight,
                epsilon=self.config.frame_sampling.epsilon,
            )
            embedding_batch.quality_scores = compute_quality_scores(dt, g_scores, config=spec_q_cfg)
        
        # Stage 4: K determination (fixed or entropy-based)
        with Timer("4_entropy_estimation", log=self.config.verbose) as t:
            # Skip entropy estimation for HDBSCAN (which determines K automatically)
            if self.config.selector.method == "hdbscan":
                k = None  # Will be ignored by HDBSCAN selector
                entropy_result = None
            elif self.config.selector.fixed_k is not None:
                k = self.config.selector.fixed_k
                entropy_result = None
                logger.info(f"Using fixed K={k}")
            elif self.config.use_entropy_k:
                entropy_result = self.entropy_estimator.estimate(
                    embedding_batch,
                    temporal_result,
                )
                k = entropy_result.recommended_k
            else:
                # Fallback default
                entropy_result = None
                k = 10
        timing["entropy_estimation"] = t.elapsed
        
        logger.info(f"Target keyframe count K={k if k is not None else 'auto (HDBSCAN)'}")
        
        # Stage 5: DPP kernel construction (only if using DPP)
        dpp_kernel = None
        if self.config.selector.method == "dpp":
            with Timer("5_dpp_kernel", log=self.config.verbose) as t:
                dpp_kernel = self.kernel_builder.build(
                    embedding_batch,
                    video_duration=frame_batch.video_duration,
                    use_temporal=self.config.use_temporal_kernel,
                )
            timing["dpp_kernel"] = t.elapsed
        else:
            timing["dpp_kernel"] = 0.0
        
        # Stage 6: Keyframe selection
        with Timer("6_selection", log=self.config.verbose) as t:
            # Pass change points if configured to include them
            change_points = None
            if self.config.selector.include_change_points and temporal_result is not None:
                change_points = temporal_result.change_points
            
            keyframe_result = self.selector.select_from_embeddings(
                embedding_batch,
                dpp_kernel,  # None for kmeans/hdbscan
                k=k,
                change_points=change_points,
            )
        timing["selection"] = t.elapsed
        
        # Add frame paths to result
        if keyframe_result.feasible and len(frame_batch.frames) > 0 and frame_batch.frames[0].path is not None:
            keyframe_result.paths = [
                frame_batch.frames[i].path for i in keyframe_result.indices
            ]
        
        # Save results if output_dir specified
        if output_dir is not None:
            output_dir = ensure_dir(output_dir)
            self._save_results(keyframe_result, frame_batch, output_dir)
        
        # Build final result
        result = PipelineResult(
            keyframes=keyframe_result,
            timing=timing,
            config=self.config.to_dict() if self.config.save_intermediate else None,
        )
        
        if self.config.save_intermediate:
            result.frame_batch = frame_batch
            result.embedding_batch = embedding_batch
            result.temporal_analysis = temporal_result
            result.entropy_result = entropy_result
            result.dpp_kernel = dpp_kernel
        
        logger.info(f"Pipeline complete. Selected {len(keyframe_result)} keyframes.")
        logger.info(Timer.summary())
        
        return result
    
    def _save_results(
        self,
        keyframe_result: KeyframeResult,
        frame_batch: FrameBatch,
        output_dir: Path,
    ) -> None:
        """Save keyframe results to output directory."""
        import shutil
        
        # Create keyframes directory
        keyframes_dir = ensure_dir(output_dir / "keyframes")
        
        # Copy selected frames
        for i, idx in enumerate(keyframe_result.indices):
            frame_data = frame_batch.frames[idx]
            
            if frame_data.path is not None:
                # Copy from original path
                ext = frame_data.path.suffix
                dst = keyframes_dir / f"keyframe_{i:04d}{ext}"
                shutil.copy(frame_data.path, dst)
            else:
                # In-memory only (no extracted path): write from buffer
                import cv2

                from .utils.frame_image import load_frame_bgr

                dst = keyframes_dir / f"keyframe_{i:04d}.jpg"
                cv2.imwrite(str(dst), load_frame_bgr(frame_data))
        
        # Save metadata
        metadata = {
            "selected_indices": keyframe_result.indices.tolist(),
            "timestamps": keyframe_result.timestamps.tolist(),
            "k": len(keyframe_result),
            "total_frames": len(frame_batch),
            "feasible": keyframe_result.feasible,
            "used_fallback": keyframe_result.used_fallback,
            "infeasible_reason": keyframe_result.infeasible_reason,
            "metadata": keyframe_result.metadata,
        }
        
        import json
        with open(output_dir / "keyframes.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved {len(keyframe_result)} keyframes to {keyframes_dir}")


def run_pipeline(
    video_path: Optional[str] = None,
    frame_dir: Optional[str] = None,
    output_dir: str = "output",
    fps: float = 1.0,
    k: Optional[int] = None,
    use_temporal: bool = True,
    use_entropy_k: bool = True,
    use_motion: bool = False,
    model_name: str = "ViT-L/14",
    encoder_backend: str = "clip",
    dinov3_model_id: str = "facebook/dinov2-base",
    seed: int = 42,
) -> PipelineResult:
    """
    Convenience function to run the pipeline with common options.
    
    Args:
        video_path: Path to video file.
        frame_dir: Path to frame directory.
        output_dir: Output directory.
        fps: Frame sampling rate.
        k: Fixed keyframe count (None = adaptive).
        use_temporal: Enable temporal encoding.
        use_entropy_k: Enable entropy-based K.
        use_motion: Enable motion features.
        model_name: CLIP model name (used when encoder_backend="clip").
        encoder_backend: Encoder backend ("clip" or "dinov3").
        dinov3_model_id: DINOv3 model ID (used when encoder_backend="dinov3").
        seed: Random seed.
    
    Returns:
        PipelineResult with selected keyframes.
    """
    from .config import (
        PipelineConfig,
        FrameSamplingConfig,
        CLIPEncoderConfig,
        DINOv3EncoderConfig,
        SelectorConfig,
        MotionConfig,
    )
    
    config = PipelineConfig(
        video_path=Path(video_path) if video_path else None,
        frame_dir=Path(frame_dir) if frame_dir else None,
        output_dir=Path(output_dir),
        encoder_backend=encoder_backend,  # type: ignore
        frame_sampling=FrameSamplingConfig(fps=fps),
        clip_encoder=CLIPEncoderConfig(model_name=model_name),
        dinov3_encoder=DINOv3EncoderConfig(model_id=dinov3_model_id),
        selector=SelectorConfig(fixed_k=k, seed=seed),
        motion=MotionConfig(enabled=use_motion),
        use_temporal_encoding=use_temporal,
        use_entropy_k=use_entropy_k,
        use_temporal_kernel=use_temporal,
        random_seed=seed,
        save_intermediate=False,
    )
    
    pipeline = KeyframeSelectionPipeline(config)
    return pipeline.run()
