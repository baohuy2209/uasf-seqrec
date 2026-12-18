"""Reproduce appendix masking figures from saved results; no model execution.

Joint masks cover catalog items; single-source masks cover source-available
items. Curves are means and sample SD across seeds 42--44. ID is a separately
trained original-split reference, never an inference-time fallback here.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taimma.paths import resolve_project_path

DATASETS = ("beauty", "sports", "toys")
SEEDS = (42, 43, 44)
RATES = (0.0, 0.2, 0.4, 0.6, 0.8)
MODELS = ("early_CBT", "early_sd")
SOURCES = ("category", "brand", "title")


def _read(path: Path, inputs: dict[str, str]) -> pd.DataFrame:
    raw = path.read_bytes()  # Missing files fail; no synthetic or cached substitute.
    inputs[str(path)] = hashlib.sha256(raw).hexdigest()
    return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")


def aggregate_grid(frame: pd.DataFrame, single_source: bool) -> pd.DataFrame:
    """Require the complete three-seed grid before computing mean/sample SD."""
    groups = ["dataset", "model"] + (["source"] if single_source else []) + ["missing_rate"]
    required = set(groups + ["seed", "ndcg_10"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing result columns: {sorted(missing)}")
    a = frame.copy()
    for col in ("seed", "missing_rate", "ndcg_10"):
        a[col] = pd.to_numeric(a[col], errors="raise")
    if not np.isfinite(a[["seed", "missing_rate", "ndcg_10"]].to_numpy()).all():
        raise ValueError("Non-finite seeds, rates or NDCG values")
    if not a["ndcg_10"].between(0, 1).all():
        raise ValueError("NDCG@10 must be unscaled and in [0, 1]")
    if not a["seed"].isin(SEEDS).all():
        raise ValueError("Only seeds 42, 43, 44 belong to these figures")
    if set(a["dataset"]) != set(DATASETS) or set(a["model"]) != set(MODELS):
        raise ValueError("Expected all three datasets and both Early CBT models")
    if single_source and set(a["source"]) != set(SOURCES):
        raise ValueError("Expected Category, Brand and Title")
    rate_array = a["missing_rate"].to_numpy()
    allowed = np.asarray(RATES)
    distances = np.abs(rate_array[:, None] - allowed)
    if (distances.min(axis=1) > 1e-9).any():
        raise ValueError("Expected masking rates 0, .2, .4, .6, .8")
    a["missing_rate"] = allowed[distances.argmin(axis=1)]
    if a.duplicated(groups + ["seed"]).any():
        raise ValueError("Duplicate dataset/model/source/rate/seed result")
    expected_groups = len(DATASETS) * len(MODELS) * len(RATES) * (len(SOURCES) if single_source else 1)
    sizes = a.groupby(groups, observed=True)["seed"].agg(list)
    if len(sizes) != expected_groups or any(sorted(v) != list(SEEDS) for v in sizes):
        raise ValueError("Incomplete grid: every masking cell requires seeds 42/43/44")
    result = a.groupby(groups, as_index=False, observed=True)["ndcg_10"].agg(mean="mean", sd="std", n_seeds="count")
    return result.sort_values(groups).reset_index(drop=True)


def load_id_reference(
    source_root: Path, appendix_data: Path | None, inputs: dict[str, str]
) -> pd.DataFrame:
    """Use measured three-seed ID means; never embed paper-rounded constants."""
    if appendix_data is not None:
        p = appendix_data / "id_reference.csv"
        a = _read(p, inputs)
        if not {"dataset", "id_mean_ndcg10", "seeds", "split"} <= set(a.columns):
            raise ValueError("ID reference requires dataset, id_mean_ndcg10, seeds, split")
        if a.dataset.duplicated().any() or set(a.dataset) != set(DATASETS):
            raise ValueError("ID reference must contain each of the three datasets once")
        if set(a["split"]) != {"original"} or any(str(v) != "42,43,44" for v in a.seeds):
            raise ValueError("ID reference must use original split and seeds 42,43,44")
    else:
        rows = []
        for ds in DATASETS:
            values = []
            for seed in SEEDS:
                path = source_root / ds / "jobs" / f"id_{seed}" / "completed.json"
                raw = path.read_bytes()
                inputs[str(path)] = hashlib.sha256(raw).hexdigest()
                rec = json.loads(raw)
                spec = rec.get("spec", {})
                if spec.get("kind") != "id" or spec.get("seed") != seed:
                    raise ValueError(f"Unexpected ID specification: {path}")
                value = rec.get("test_ndcg_10")
                if value is None:
                    raise ValueError(f"Missing measured test_ndcg_10: {path}; use --appendix-data with audited id_reference.csv")
                values.append(float(value))
            rows.append({"dataset": ds, "id_mean_ndcg10": float(np.mean(values)), "seeds": "42,43,44", "split": "original"})
        a = pd.DataFrame(rows)
    values = pd.to_numeric(a["id_mean_ndcg10"], errors="raise")
    if not np.isfinite(values).all() or not values.between(0, 1).all():
        raise ValueError("ID reference must be finite and on the unscaled [0, 1] metric scale")
    return a.sort_values("dataset").reset_index(drop=True)


def _export(fig: Any, base: Path) -> dict[str, Any]:
    """Save vector assets, preview, and final rendered axes geometry."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    axes = []
    for ax in fig.axes:
        box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        axes.append({"title": ax.get_title(), "bounds_pt": [v * 72 for v in box.bounds]})
    fig.savefig(base.with_suffix(".pdf"), format="pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(base.with_suffix(".svg"), format="svg", bbox_inches="tight", pad_inches=.02)
    fig.savefig(base.with_suffix(".png"), format="png", dpi=300, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    return {"axes": axes, "files": {ext: base.with_suffix("." + ext).name for ext in ("pdf", "svg", "png")}}


def _plot(summary: pd.DataFrame, ids: pd.DataFrame, output: Path, single_source: bool) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = ids.set_index("dataset")["id_mean_ndcg10"].to_dict()
    style = {"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False}
    with plt.rc_context(style):
        if single_source:
            fig, axes = plt.subplots(3, 3, figsize=(4.8, 5.7), squeeze=False, sharey=True)
            fig.subplots_adjust(left=.13, right=.99, top=.94, bottom=.13, wspace=.20, hspace=.43)
        else:
            fig, row = plt.subplots(1, 3, figsize=(4.8, 2.4), sharey=True)
            axes = np.asarray(row).reshape(3, 1)
            fig.subplots_adjust(left=.12, right=.99, top=.87, bottom=.32, wspace=.20)
        for i, ds in enumerate(DATASETS):
            for j in range(3 if single_source else 1):
                ax = axes[i, j]
                a = summary[summary.dataset.eq(ds)]
                if single_source:
                    a = a[a.source.eq(SOURCES[j])]
                for model, label, color, marker in [("early_CBT", "No SD", "#2363a1", "o"), ("early_sd", "SD", "#cc6522", "s")]:
                    z = a[a.model.eq(model)].sort_values("missing_rate")
                    x, y, sd = z.missing_rate.to_numpy() * 100, z["mean"].to_numpy(), z.sd.to_numpy()
                    ax.plot(x, y, color=color, marker=marker, ms=2.3, lw=1, label=label)
                    ax.fill_between(x, y - sd, y + sd, color=color, alpha=.13, lw=0)
                ax.axhline(refs[ds], color="#444444", ls="--", lw=.8, label="ID-only (3 seeds)")
                title = ds.title() + (" / " + SOURCES[j].title() if single_source else "")
                ax.set_title(title, fontsize=7, pad=4)
                ax.set_xticks([0, 40, 80])
                ax.set_ylim(0, .07 if single_source else .065)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=.18)
                if (single_source and j == 0) or (not single_source and i == 0):
                    ax.set_ylabel("NDCG@10")
                if not single_source or i == 2:
                    ax.set_xlabel("Mask (%)" if single_source else "Joint mask (%)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.54, .015 if single_source else .02), fontsize=7)
        stem = "single_source_masking_with_id" if single_source else "joint_missingness_with_id"
        return _export(fig, output / stem)


def generate_appendix_figures(
    source_root: Path, camera_ready_root: Path, output: Path,
    appendix_data: Path | None = None, figure: str = "all",
) -> dict[str, Any]:
    """Validate all requested inputs before writing any plot; read-only inputs."""
    if figure not in {"all", "joint", "single"}:
        raise ValueError(f"Unknown figure: {figure}")
    inputs: dict[str, str] = {}
    ids = load_id_reference(source_root, appendix_data, inputs)
    requested = [False, True] if figure == "all" else [figure == "single"]
    frames = {}
    for single in requested:
        if single and appendix_data is not None:
            a = _read(appendix_data / "single_source_masking_original.csv", inputs)
        else:
            rows = []
            for ds in DATASETS:
                path = (source_root / ds / "robustness.csv") if single else ((appendix_data if appendix_data is not None else camera_ready_root) / "g3b" / ds / "joint_missingness_by_seed.csv")
                row = _read(path, inputs)
                if "dataset" in row and set(row.dataset) != {ds}:
                    raise ValueError(f"Dataset label mismatch: {path}")
                row["dataset"] = ds
                rows.append(row)
            a = pd.concat(rows, ignore_index=True)
        frames[single] = aggregate_grid(a, single)
    for raw in inputs:
        if Path(raw).resolve().is_relative_to(output.resolve()):
            raise ValueError("Output directory must not contain input files")
    output.mkdir(parents=True, exist_ok=True)
    ids.to_csv(output / "id_reference.csv", index=False)
    results = {}
    for single, summary in frames.items():
        key = "single_source_masking_with_id" if single else "joint_missingness_with_id"
        summary.to_csv(output / f"{key}_data.csv", index=False)
        results[key] = _plot(summary, ids, output, single)
    manifest = {"metric": "test NDCG@10, unscaled [0,1]", "split": "original per-user chronological", "seeds": list(SEEDS), "center": "arithmetic mean", "bands": "sample SD across seeds, ddof=1; not confidence intervals", "joint_seed_note": "Joint SD combines model and mask variation; mask seed equals model seed.", "id_reference": "Separately trained same-seed ID, three-seed mean; no inference-time fallback", "mask_denominators": {"joint": "all catalog items, all C/B/T removed together", "single": "source-available items, one source at a time"}, "input_sha256": inputs, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "figures": results}
    (output / "appendix_figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-root", default="runs/memo0711_v3")
    parser.add_argument("--camera-ready-root", default="runs/camera_ready_20261212")
    parser.add_argument("--appendix-data", help="Optional data/ folder from the Overleaf appendix package")
    parser.add_argument("--output", default="results/appendix_figures")
    parser.add_argument("--figure", choices=["all", "joint", "single"], default="all")
    args = parser.parse_args(argv)
    doc = generate_appendix_figures(resolve_project_path(args.source_run_root), resolve_project_path(args.camera_ready_root), resolve_project_path(args.output), resolve_project_path(args.appendix_data) if args.appendix_data else None, args.figure)
    print(json.dumps(doc, indent=2))
    return 0
