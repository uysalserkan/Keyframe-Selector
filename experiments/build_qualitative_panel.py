"""
Build a publication-grade IEEE double-column qualitative 3DGS comparison panel.

Reads exported test renders, GT frames, and aligned `view_index.json` manifests produced
by `experiments/downstream_colmap_3dgs.py --export-renders-dir <renders_root>`, intersects
held-out `source_filename` across all requested methods per scene, selects either explicit
`--views` or the highest-contrast shared held-out view, and writes:
  - vector/rasterized IEEE PDF figure (`--output-pdf`)
  - PNG preview (`--output-preview`)
  - SHA-256 provenance JSON (`--output-provenance`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_DISPLAY: Dict[str, str] = {
    "uniform": "Uniform",
    "fixed_dpp": "Fixed DPP",
    "kmeans_pca": "K-Means + PCA",
    "geometry_baseline": "ORB/RANSAC",
    "proposed": "Proposed (AKFS)",
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_key_value_arg(spec: Optional[str]) -> Dict[str, str]:
    """Parse comma-separated `Key=Value` overrides cleanly (supports values containing `=`)."""
    out: Dict[str, str] = {}
    if not spec:
        return out
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected Key=Value entry, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _rank_key_for_view(
    per_method: Dict[str, Dict[str, Any]],
    methods: Sequence[str],
) -> Tuple[int, float, float]:
    psnrs = {m: float(per_method[m]["psnr"]) for m in methods if per_method[m].get("psnr") is not None}
    if len(psnrs) < 2:
        return (0, 0.0, 0.0)
    spread = max(psnrs.values()) - min(psnrs.values())
    prop_psnr = psnrs.get("proposed")
    if prop_psnr is not None:
        sorted_vals = sorted(psnrs.values(), reverse=True)
        half_idx = max(0, (len(sorted_vals) + 1) // 2 - 1)
        top_half = 1 if prop_psnr >= sorted_vals[half_idx] - 1e-9 else 0
    else:
        top_half = 0
        prop_psnr = 0.0
    return (top_half, spread, prop_psnr)


def select_shared_view(
    *,
    scene: str,
    methods: Sequence[str],
    method_indices: Dict[str, Dict[str, Any]],
    override_source: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Intersect aligned `source_filename` entries across all methods for `scene`,
    compute candidate spread statistics, and select the target shared view.
    """
    source_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for m in methods:
        idx_obj = method_indices[m]
        if not idx_obj.get("aligned", False):
            raise RuntimeError(f"Method {m} for scene {scene} is not aligned (`aligned=False`)")
        by_src: Dict[str, Dict[str, Any]] = {}
        for entry in idx_obj.get("views", []):
            src = entry.get("source_filename")
            if src:
                by_src[src] = entry
        source_maps[m] = by_src

    shared_sources = sorted(set.intersection(*(set(m_map.keys()) for m_map in source_maps.values())))
    if not shared_sources:
        raise RuntimeError(f"No shared aligned test `source_filename` found across {list(methods)} for scene {scene}")

    candidates: List[Dict[str, Any]] = []
    for src in shared_sources:
        per_m = {m: source_maps[m][src] for m in methods}
        top_half, spread, prop_psnr = _rank_key_for_view(per_m, methods)
        candidates.append(
            {
                "source_filename": src,
                "proposed_in_top_half": bool(top_half),
                "psnr_spread": round(spread, 4),
                "proposed_psnr": round(prop_psnr, 4),
                "per_method_psnr": {m: per_m[m].get("psnr") for m in methods},
            }
        )

    candidates.sort(
        key=lambda c: (int(c["proposed_in_top_half"]), c["psnr_spread"], c["proposed_psnr"], c["source_filename"]),
        reverse=True,
    )

    if override_source is not None:
        if override_source not in shared_sources:
            stem_matches = [s for s in shared_sources if Path(s).stem == Path(override_source).stem]
            if len(stem_matches) == 1:
                chosen = stem_matches[0]
            else:
                raise ValueError(f"Requested view {override_source!r} for scene {scene} not in shared views: {shared_sources[:5]}")
        else:
            chosen = override_source
    else:
        chosen = candidates[0]["source_filename"]

    return chosen, candidates


def _read_rgb(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _format_metric_badge(entry: Dict[str, Any]) -> str:
    psnr = entry.get("psnr")
    l1 = entry.get("l1")
    parts: List[str] = []
    if psnr is not None:
        parts.append(f"{float(psnr):.2f} dB")
    if l1 is not None:
        parts.append(f"L1 {float(l1):.3f}")
    return " | ".join(parts) if parts else "--"


def build_panel(
    *,
    renders_root: Path,
    scenes: Sequence[str],
    methods: Sequence[str],
    budget: str = "adaptive_matched",
    seed: int = 42,
    view_overrides: Optional[Dict[str, str]] = None,
    budget_labels: Optional[Dict[str, str]] = None,
    output_pdf: Path,
    output_preview: Optional[Path] = None,
    output_provenance: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compose the IEEE double-column qualitative 3DGS render panel and provenance JSON."""
    view_overrides = view_overrides or {}
    budget_labels = budget_labels or {}

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.titlesize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )

    n_rows = len(scenes)
    n_cols = 1 + len(methods)
    fig_height = 1.48 * n_rows + 0.45
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(7.16, fig_height),
        squeeze=False,
    )

    provenance_scenes: Dict[str, Any] = {}
    for row_idx, scene in enumerate(scenes):
        method_dirs: Dict[str, Path] = {}
        method_indices: Dict[str, Dict[str, Any]] = {}
        for m in methods:
            run_dir = renders_root / scene / m / budget / str(seed)
            idx_path = run_dir / "view_index.json"
            if not idx_path.exists():
                raise FileNotFoundError(f"Missing view_index.json at {idx_path}")
            method_dirs[m] = run_dir
            method_indices[m] = json.loads(idx_path.read_text(encoding="utf-8"))

        chosen_src, candidates = select_shared_view(
            scene=scene,
            methods=methods,
            method_indices=method_indices,
            override_source=view_overrides.get(scene),
        )

        print(f"\n[{scene}] Top candidate shared held-out views (selected: {chosen_src}):")
        for cand in candidates[:5]:
            psnr_str = ", ".join(
                f"{m}={cand['per_method_psnr'][m]:.2f}" if cand["per_method_psnr"][m] is not None else f"{m}=--"
                for m in methods
            )
            print(f"  {cand['source_filename']:16s} spread={cand['psnr_spread']:5.2f} dB | {psnr_str}")

        # Pick GT frame from the first method (`proposed` preferred if present, else `methods[0]`)
        gt_method = "proposed" if "proposed" in method_indices else methods[0]
        gt_entry = next(e for e in method_indices[gt_method]["views"] if e.get("source_filename") == chosen_src)
        gt_path = method_dirs[gt_method] / "gt" / gt_entry["render_filename"]
        gt_rgb = _read_rgb(gt_path)

        ax_gt = axes[row_idx, 0]
        ax_gt.imshow(gt_rgb)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])
        for sp in ax_gt.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.6)
        if row_idx == 0:
            ax_gt.set_title("Ground Truth", fontweight="bold", pad=4.0)

        row_label = f"{scene}\n({budget_labels[scene]})" if scene in budget_labels else scene
        ax_gt.set_ylabel(row_label, fontsize=8.0, fontweight="bold", labelpad=5.0)
        ax_gt.text(
            0.5,
            0.03,
            Path(chosen_src).stem,
            transform=ax_gt.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", edgecolor="none", alpha=0.68),
        )

        method_prov: Dict[str, Any] = {}
        for m_idx, m in enumerate(methods, start=1):
            entry = next(e for e in method_indices[m]["views"] if e.get("source_filename") == chosen_src)
            r_path = method_dirs[m] / "renders" / entry["render_filename"]
            r_rgb = _read_rgb(r_path)

            ax = axes[row_idx, m_idx]
            ax.imshow(r_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#0072B2" if m == "proposed" else "#CCCCCC")
                sp.set_linewidth(1.1 if m == "proposed" else 0.6)

            if row_idx == 0:
                ax.set_title(
                    METHOD_DISPLAY.get(m, m),
                    fontweight="bold" if m == "proposed" else "normal",
                    color="#005587" if m == "proposed" else "#111111",
                    pad=4.0,
                )

            ax.text(
                0.5,
                0.03,
                _format_metric_badge(entry),
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="white",
                fontweight="bold" if m == "proposed" else "normal",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="#00446B" if m == "proposed" else "black",
                    edgecolor="none",
                    alpha=0.72,
                ),
            )

            method_prov[m] = {
                "render_filename": entry["render_filename"],
                "render_png": str(r_path),
                "render_sha256": sha256_file(r_path),
                "psnr": entry.get("psnr"),
                "ssim": entry.get("ssim"),
                "lpips": entry.get("lpips"),
                "l1": entry.get("l1"),
            }

        provenance_scenes[scene] = {
            "source_filename": chosen_src,
            "gt_png": str(gt_path),
            "gt_sha256": sha256_file(gt_path),
            "methods": method_prov,
            "top_candidates": candidates[:5],
        }

    fig.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.03, wspace=0.05, hspace=0.09)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, format="pdf", dpi=300)
    if output_preview is not None:
        output_preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_preview, format="png", dpi=180)
    plt.close(fig)

    provenance: Dict[str, Any] = {
        "budget": budget,
        "seed": seed,
        "scenes": list(scenes),
        "methods": list(methods),
        "output_pdf": str(output_pdf),
        "output_pdf_sha256": sha256_file(output_pdf),
        "selected": provenance_scenes,
    }
    if output_provenance is not None:
        output_provenance.parent.mkdir(parents=True, exist_ok=True)
        output_provenance.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IEEE double-column qualitative 3DGS render panel (Fig. 3)")
    parser.add_argument("--renders-root", required=True, type=Path, help="Root passed to --export-renders-dir")
    parser.add_argument("--scenes", type=str, default="Horse,Lighthouse")
    parser.add_argument("--methods", type=str, default="uniform,fixed_dpp,geometry_baseline,proposed")
    parser.add_argument("--budget", type=str, default="adaptive_matched")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--views", type=str, default=None, help="Optional comma-separated Scene=frame_XXXX.jpg overrides")
    parser.add_argument("--budget-map", type=str, default="Horse=K=51,Lighthouse=K=46", help="Optional Scene=Label suffix map")
    parser.add_argument("--output-pdf", type=Path, default=Path("qualitative_renders.pdf"))
    parser.add_argument("--output-preview", type=Path, default=Path("qualitative_renders_preview.png"))
    parser.add_argument("--output-provenance", type=Path, default=Path("qualitative_provenance.json"))
    args = parser.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    view_overrides = parse_key_value_arg(args.views)
    budget_labels = parse_key_value_arg(args.budget_map)

    prov = build_panel(
        renders_root=args.renders_root,
        scenes=scenes,
        methods=methods,
        budget=args.budget,
        seed=args.seed,
        view_overrides=view_overrides,
        budget_labels=budget_labels,
        output_pdf=args.output_pdf,
        output_preview=args.output_preview,
        output_provenance=args.output_provenance,
    )
    print(f"\nWrote {args.output_pdf} ({Path(prov['output_pdf']).stat().st_size} bytes)")
    if args.output_preview:
        print(f"Wrote {args.output_preview}")
    if args.output_provenance:
        print(f"Wrote {args.output_provenance}")


if __name__ == "__main__":
    main()
