# Temporal-Aware CLIP + DPP Keyframe Selection

A research-grade implementation for intelligent keyframe selection from videos using semantic embeddings, temporal analysis, and diversity-optimized subset selection via Determinantal Point Processes (DPP).

## Features

- **Semantic Understanding**: CLIP-based embeddings capture high-level visual semantics
- **Temporal Awareness**: Temporal encoding and change detection for scene understanding
- **Adaptive Selection**: Entropy-based estimation of optimal keyframe count
- **Diversity Optimization**: DPP-based selection ensures non-redundant, representative keyframes
- **Optional Motion Awareness**: Optical flow integration for action-heavy videos
- **Ablation-Friendly**: Modular design with toggleable components for research

## Installation

This project is managed with [uv](https://docs.astral.sh/uv/).

```bash
# Install uv (if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh   # macOS/Linux
# or: pip install uv

# Clone the repository
git clone <repo-url>
cd keyframe-selection-with-clip

# Create the virtual environment and install all dependencies.
# Python is managed by uv too; the pinned version lives in .python-version.
uv sync
```

`uv sync` creates a `.venv` in the repo root and installs exactly the versions
pinned in `uv.lock` (dev/test tools included by default). Run project commands
through `uv run` so they always use that environment:

```bash
uv run python run_pipeline.py --help
```

Optional GPU video decoding: `uv sync --extra video` (installs `decord`).

### GPU stack (CUDA 13)

This project targets **CUDA 13.x** (documented here as **13.0** / `cu130`) for PyTorch and for compiling CUDA extensions (e.g. Gaussian splatting–style submodules). The cu130 setup is **declared in `pyproject.toml`**: the `pytorch-cu130` index is wired into `[[tool.uv.index]]` / `[tool.uv.sources]` and gated to Linux/Windows, so a plain `uv sync` automatically installs **CUDA 13.0 builds of `torch`/`torchvision`** on those platforms. On macOS (PyTorch publishes no CUDA builds there) uv falls back to the PyPI CPU/MPS wheels.

1. **Install the CUDA 13.0 toolkit** from NVIDIA so `nvcc --version` reports 13.0 (toolkit path is often `/usr/local/cuda-13.0`). Your **display driver** must be new enough for that toolkit.
2. **Run `uv sync`** — no extra flags or index URLs are needed; `uv.lock` already pins the cu130 wheels for Linux/Windows.
3. **Before building extensions**, point the compiler at the same toolkit:

   ```bash
   export CUDA_HOME=/usr/local/cuda-13.0
   export PATH="$CUDA_HOME/bin:$PATH"
   ```

**Note:** CUDA 13 builds of PyTorch target **newer GPUs** only (e.g. Turing and later on many Linux builds). Older GPUs may need an older CUDA/PyTorch pair — change the index in `pyproject.toml` (e.g. `cu126`) and re-run `uv lock`.

## Quick Start

### Command Line

```bash
# From pre-extracted frames
uv run python run_pipeline.py --frames ./frames --output ./output

# From video file
uv run python run_pipeline.py --video video.mp4 --output ./output

# With custom settings
uv run python run_pipeline.py --frames ./frames -k 15 --model ViT-B/32 --no-temporal

# Using config file
uv run python run_pipeline.py --config config.example.yaml
```

### Python API

```python
from keyframe_selection import PipelineConfig
from keyframe_selection.pipeline import KeyframeSelectionPipeline

# Basic usage
config = PipelineConfig(frame_dir="./frames")
pipeline = KeyframeSelectionPipeline(config)
result = pipeline.run()

print(f"Selected {len(result.keyframes)} keyframes")
print(f"Indices: {result.keyframes.indices}")
print(f"Timestamps: {result.keyframes.timestamps}")
```

### Modular Usage

```python
from keyframe_selection.frame_sampling import FrameSampler
from keyframe_selection.clip_encoder import CLIPTemporalEncoder
from keyframe_selection.temporal_analysis import TemporalDeltaComputer
from keyframe_selection.entropy_estimator import EntropyKEstimator
from keyframe_selection.dpp_kernel import DPPKernelBuilder
from keyframe_selection.selector import DPPSelector

# Load frames
sampler = FrameSampler()
frame_batch = sampler.load_frames_from_directory("./frames")

# Extract CLIP embeddings
encoder = CLIPTemporalEncoder()
embedding_batch = encoder.encode(frame_batch)

# Temporal analysis
temporal = TemporalDeltaComputer()
temporal_result = temporal.compute(embedding_batch)

# Estimate optimal K
entropy = EntropyKEstimator()
entropy_result = entropy.estimate(embedding_batch, temporal_result)

# Build DPP kernel
kernel_builder = DPPKernelBuilder()
kernel = kernel_builder.build(embedding_batch, frame_batch.video_duration)

# Select diverse keyframes
selector = DPPSelector()
result = selector.select(kernel, k=entropy_result.recommended_k)

print(f"Selected frames: {result.indices}")
```

## Pipeline Overview

```
Video → Frame Sampling → CLIP Encoding → Temporal Analysis
                              ↓
                        Motion (optional)
                              ↓
                    Entropy K Estimation
                              ↓
                    DPP Kernel Construction
                              ↓
                    Diversity-Aware Selection
                              ↓
                        Keyframes
```

## Hyperparameters

| ID | Parameter | Default | Description |
|----|-----------|---------|-------------|
| H1 | `model_name` | ViT-L/14 | CLIP model variant |
| H2 | `fps` | 1.0 | Frame sampling rate |
| H3 | `delta_percentile` | 90 | Percentile threshold for changes |
| H4 | `temporal_weight` | 0.1 | Temporal encoding weight α |
| H5 | `num_bins` | 50 | Entropy histogram bins |
| H6 | `beta` | 1.0 | K scaling factor β |
| H7 | `sigma_f` | auto | Feature kernel bandwidth |
| H8 | `sigma_t_ratio` | 0.2 | Temporal kernel bandwidth ratio |
| H9 | `mode` | sample | DPP sampling mode |
| H10 | `gamma` | 0.1 | Motion encoding weight γ |

## Ablation Studies

Disable specific components for ablation:

```bash
# Disable temporal encoding
uv run python run_pipeline.py --frames ./frames --no-temporal

# Disable entropy-based K (use fixed K)
uv run python run_pipeline.py --frames ./frames -k 10 --no-entropy-k

# Disable temporal kernel in DPP
uv run python run_pipeline.py --frames ./frames --no-temporal-kernel

# Enable motion features
uv run python run_pipeline.py --frames ./frames --enable-motion
```

## Baseline Comparison

```bash
# Run baseline experiments
uv run python experiments/baselines.py --frame-dir ./frames -k 10 --output results.json
```

This compares:
- Uniform sampling
- Random sampling
- CLIP + KMeans
- DPP (ours)
- DPP + Temporal (ours)

## Testing

```bash
# Run all tests
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ --cov=keyframe_selection --cov-report=html
```

## Dependency management (uv)

The dependency source of truth is `pyproject.toml` + `uv.lock`.
`requirements.txt` is a **generated**, pip-compatible export of the lockfile
(useful for Colab/Docker); regenerate it after changing dependencies — do not
edit it by hand.

```bash
uv add <pkg>            # Add a runtime dependency
uv add --dev <pkg>       # Add a dev/test dependency
uv remove <pkg>          # Remove a dependency
uv lock --upgrade        # Re-resolve to the latest compatible versions
uv sync                  # Install exactly what the lockfile pins
uv export --no-hashes --no-emit-project --emit-index-url -o requirements.txt  # Regenerate the pip export
```

Notes:

- CLIP is not published on PyPI; it is pinned to a GitHub commit via `[tool.uv.sources]` in `pyproject.toml`.
- The CUDA 13.0 PyTorch index is configured in `[[tool.uv.index]]` and only applies on Linux/Windows; macOS resolves `torch` from PyPI.
- Optional extras (e.g. GPU video decoding) are installed with `uv sync --extra video`.

## Project Structure

```
keyframe-selection-with-clip/
├── keyframe_selection/          # Main package
│   ├── __init__.py
│   ├── config.py               # Configuration dataclasses
│   ├── types.py                # Type definitions
│   ├── frame_sampling.py       # Frame extraction
│   ├── clip_encoder.py         # CLIP embeddings
│   ├── temporal_analysis.py    # Temporal change detection
│   ├── entropy_estimator.py    # Adaptive K estimation
│   ├── dpp_kernel.py           # DPP kernel construction
│   ├── selector.py             # DPP-based selection
│   ├── motion.py               # Optical flow features
│   ├── pipeline.py             # End-to-end orchestration
│   └── utils/                  # Utilities
├── experiments/                 # Experiment scripts
│   └── baselines.py            # Baseline comparisons
├── tests/                       # Unit tests
├── run_pipeline.py             # CLI entry point
├── config.example.yaml        # Example configuration
├── pyproject.toml             # uv project: dependencies, PyTorch cu130 index, dev group
├── uv.lock                    # Pinned cross-platform lockfile (commit this)
└── .python-version            # Python version uv uses for the venv
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{keyframe_selection_clip_dpp,
  title={Temporal-Aware CLIP + DPP Keyframe Selection},
  year={2024},
  url={https://github.com/your-repo}
}
```

## License

MIT License
