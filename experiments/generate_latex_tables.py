"""
Deterministic LaTeX table generator from verified evidence manifests.

Reads `evidence-index.json` and all referenced manifests/metrics, verifies SHA-256
integrity, and writes LaTeX tables under `--output-dir` (default: roadmap/generated/):
    fixed_budget.tex
    adaptive_budget.tex
    ablations.tex
    efficiency.tex
    failures.tex
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CORE_METHOD_LABELS: Dict[str, str] = {
    "uniform": "Uniform",
    "kmeans_pca": "K-Means + PCA",
    "fixed_dpp": "Fixed DPP",
    "geometry_baseline": "ORB/RANSAC Baseline",
    "proposed": "Proposed (AKFS)",
}

ABLATION_METHOD_LABELS: Dict[str, str] = {
    "proposed": "Proposed (full)",
    "ablation_no_adaptive": "w/o Adaptive Sampling",
    "ablation_q1": "w/o Quality ($q_i=1$)",
    "ablation_no_geometry": "w/o Geometry ($g_i=0$)",
    "ablation_no_temporal": "w/o Temporal ($\\tilde{\\delta}_i=0$)",
    "ablation_hadamard": "Temporal Hadamard",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_opt(val: Optional[float], digits: int = 2) -> str:
    if val is None:
        return "--"
    return f"{val:.{digits}f}"


def _fmt_int_opt(val: Optional[int]) -> str:
    if val is None:
        return "--"
    return str(int(val))


def _escape_tex(s: str) -> str:
    return s.replace("_", "\\_")


def load_verified_runs(evidence_root: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Load and SHA-256 verify all manifests and metrics referenced by evidence-index.json."""
    index_path = evidence_root / "evidence-index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing evidence-index.json at {index_path}")
    index_obj = json.loads(index_path.read_text(encoding="utf-8"))

    verified: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for run_id, meta in sorted(index_obj.get("runs", {}).items()):
        man_path = evidence_root / meta["manifest_path"]
        if not man_path.exists():
            raise FileNotFoundError(f"Missing manifest for {run_id}: {man_path}")
        if sha256_file(man_path) != meta["manifest_sha256"]:
            raise ValueError(f"Manifest SHA-256 mismatch for {run_id}")
        man = json.loads(man_path.read_text(encoding="utf-8"))

        for art_name, art in man["artifacts"].items():
            art_path = evidence_root / art["path"]
            if not art_path.exists():
                raise FileNotFoundError(f"Missing artifact {art_name} for {run_id}: {art_path}")
            if sha256_file(art_path) != art["sha256"]:
                raise ValueError(f"Artifact {art_name} SHA-256 mismatch for {run_id}")

        met_path = evidence_root / man["artifacts"]["metrics"]["path"]
        met = json.loads(met_path.read_text(encoding="utf-8"))
        verified.append((man, met))

    return verified


def _render_metric_table(
    rows: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    method_labels: Dict[str, str],
    caption: str,
    label: str,
) -> str:
    lines = [
        "% Auto-generated from verified evidence manifests. Do not edit by hand.",
        "\\begin{table*}[t]",
        "    \\centering",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{4.5pt}",
        "    \\begin{tabular}{llccccccc}",
        "        \\hline",
        "        \\textbf{Scene} & \\textbf{Method} & \\textbf{Cand. $N$} & \\textbf{Req. / Sel. $K$} & \\textbf{Reg.} & \\textbf{PSNR $\\uparrow$} & \\textbf{SSIM $\\uparrow$} & \\textbf{LPIPS $\\downarrow$} & \\textbf{L1 $\\downarrow$} \\\\",
        "        \\hline",
    ]
    if not rows:
        lines.append("        \\multicolumn{9}{c}{No matching runs in evidence-index.json.} \\\\")
    else:
        for man, met in rows:
            c = man["counts"]
            ds = met.get("downstream_colmap_3dgs", {})
            test_m = ds.get("test_metrics", {}) if isinstance(ds, dict) else {}
            method_str = method_labels.get(man["method"], _escape_tex(man["method"]))
            scene_str = _escape_tex(man["scene"])
            req_sel = f"{c['requested_k']} / {c['selected_frames']}"
            if man["status"] != "ok":
                req_sel += f" ({_escape_tex(man['status'])})"
            lines.append(
                f"        {scene_str} & {method_str} & {c['candidate_frames']} & {req_sel} & "
                f"{_fmt_int_opt(c.get('registered_frames'))} & "
                f"{_fmt_opt(test_m.get('psnr'), 2)} & "
                f"{_fmt_opt(test_m.get('ssim'), 3)} & "
                f"{_fmt_opt(test_m.get('lpips'), 3)} & "
                f"{_fmt_opt(test_m.get('l1'), 3)} \\\\"
            )
    lines.extend([
        "        \\hline",
        "    \\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def _render_efficiency_table(rows: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> str:
    lines = [
        "% Auto-generated from verified evidence manifests. Do not edit by hand.",
        "\\begin{table}[t]",
        "    \\centering",
        "    \\caption{Selection, COLMAP, and 3DGS runtime and peak memory recorded from verified run manifests.}",
        "    \\label{tab:generated-efficiency}",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{3.5pt}",
        "    \\begin{tabular}{lllrrrr}",
        "        \\hline",
        "        \\textbf{Scene} & \\textbf{Method} & \\textbf{Budget} & \\textbf{Sel. (s)} & \\textbf{COLMAP (s)} & \\textbf{3DGS (s)} & \\textbf{Peak MB} \\\\",
        "        \\hline",
    ]
    for man, _ in rows:
        t = man["timing"]
        lines.append(
            f"        {_escape_tex(man['scene'])} & "
            f"{CORE_METHOD_LABELS.get(man['method'], ABLATION_METHOD_LABELS.get(man['method'], _escape_tex(man['method'])))} & "
            f"{_escape_tex(man['budget_label'])} & "
            f"{t['selection_wall_time_seconds']:.2f} & "
            f"{_fmt_opt(t.get('colmap_wall_time_seconds'), 1)} & "
            f"{_fmt_opt(t.get('gs_wall_time_seconds'), 1)} & "
            f"{t['selection_peak_memory_mb']:.1f} \\\\"
        )
    lines.extend([
        "        \\hline",
        "    \\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def _render_failures_table(rows: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> str:
    failed = [(m, met) for m, met in rows if m["status"] != "ok"]
    lines = [
        "% Auto-generated from verified evidence manifests. Do not edit by hand.",
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\caption{Explicit failure and infeasibility diagnostics recorded across verified runs.}",
        "    \\label{tab:generated-failures}",
        "    \\scriptsize",
        "    \\begin{tabular}{lllll}",
        "        \\hline",
        "        \\textbf{Scene} & \\textbf{Method} & \\textbf{Budget} & \\textbf{Status} & \\textbf{Failure code} \\\\",
        "        \\hline",
    ]
    if not failed:
        lines.append("        \\multicolumn{5}{c}{No failed or infeasible runs recorded.} \\\\")
    else:
        for man, _ in failed:
            lines.append(
                f"        {_escape_tex(man['scene'])} & {_escape_tex(man['method'])} & "
                f"{_escape_tex(man['budget_label'])} & {_escape_tex(man['status'])} & "
                f"{_escape_tex(str(man.get('failure_code') or '--'))} \\\\"
            )
    lines.extend([
        "        \\hline",
        "    \\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def generate_all_tables(evidence_root: Path, output_dir: Path) -> Dict[str, Path]:
    verified = load_verified_runs(evidence_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_rows = [
        (m, met) for m, met in verified
        if m["budget_label"].startswith("fixed_") and m["method"] in CORE_METHOD_LABELS
    ]
    adaptive_rows = [
        (m, met) for m, met in verified
        if m["budget_label"] == "adaptive_matched" and m["method"] in CORE_METHOD_LABELS
    ]
    ablation_rows = [
        (m, met) for m, met in verified
        if m["method"] in ABLATION_METHOD_LABELS
    ]

    outputs = {
        "fixed_budget": output_dir / "fixed_budget.tex",
        "adaptive_budget": output_dir / "adaptive_budget.tex",
        "ablations": output_dir / "ablations.tex",
        "efficiency": output_dir / "efficiency.tex",
        "failures": output_dir / "failures.tex",
    }

    outputs["fixed_budget"].write_text(
        _render_metric_table(
            fixed_rows,
            CORE_METHOD_LABELS,
            "Controlled fixed-budget common-test results generated from verified manifests.",
            "tab:generated-fixed-budget",
        ),
        encoding="utf-8",
    )
    outputs["adaptive_budget"].write_text(
        _render_metric_table(
            adaptive_rows,
            CORE_METHOD_LABELS,
            "Controlled matched adaptive-budget common-test results generated from verified manifests.",
            "tab:generated-adaptive-budget",
        ),
        encoding="utf-8",
    )
    outputs["ablations"].write_text(
        _render_metric_table(
            ablation_rows,
            ABLATION_METHOD_LABELS,
            "One-factor ablation diagnostics generated from verified manifests.",
            "tab:generated-ablations",
        ),
        encoding="utf-8",
    )
    outputs["efficiency"].write_text(_render_efficiency_table(verified), encoding="utf-8")
    outputs["failures"].write_text(_render_failures_table(verified), encoding="utf-8")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from verified AKFS evidence manifests")
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    outputs = generate_all_tables(args.evidence_root, args.output_dir)
    for name, path in outputs.items():
        print(f"generated {name}: {path}")


if __name__ == "__main__":
    main()
