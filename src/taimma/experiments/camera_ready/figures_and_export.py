"""T14, reporting, online appendix, and Zenodo v1.1.0 release-candidate staging/verifier."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

import numpy as np
import pandas as pd

from ..appendix_figures import load_id_reference

from .common import (
    SOURCES,
    atomic_write_bytes,
    atomic_write_csv,
    atomic_write_json,
    read_verified_bytes,
    reject_overlapping_paths,
    safe_path,
    sha256_bytes,
    sha256_file,
)

DATASETS = ("beauty", "sports", "toys")
SEEDS_3 = (42, 43, 44)
RATES = (0.0, 0.2, 0.4, 0.6, 0.8)
LNCS_WIDTH_IN = 4.80  # ~12.2 cm LNCS text width


def _pdf_dimensions_inches(pdf_path: Path) -> tuple[float, float]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    box = reader.pages[0].mediabox
    return float(box.width) / 72.0, float(box.height) / 72.0


def _strip_svg_doctype(svg_bytes: bytes) -> bytes:
    text = svg_bytes.decode("utf-8")
    cleaned = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    return cleaned.encode("utf-8")


def _export_lncs_figure(fig, base_path: Path, min_font_pt: float = 7.0) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    base_path.parent.mkdir(parents=True, exist_ok=True)
    # Check every visible text artist font size >= min_font_pt before saving.
    min_seen = math.inf
    for text_obj in fig.findobj(lambda o: hasattr(o, "get_fontsize") and hasattr(o, "get_text")):
        if str(text_obj.get_text()).strip():
            min_seen = min(min_seen, float(text_obj.get_fontsize()))
    if min_seen < min_font_pt:
        raise ValueError(f"Figure text below {min_font_pt} pt minimum: {min_seen} pt")

    fig.canvas.draw()
    for ext in ("pdf", "svg", "png"):
        out = base_path.with_suffix(f".{ext}")
        fig.savefig(out, format=ext, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
        if ext == "svg":
            out.write_bytes(_strip_svg_doctype(out.read_bytes()))
    plt.close(fig)

    w_in, h_in = _pdf_dimensions_inches(base_path.with_suffix(".pdf"))
    if not (4.30 <= w_in <= 5.05):
        raise ValueError(f"LNCS PDF width out of target ~4.80 in range: {w_in:.3f} in")
    return {
        "pdf": base_path.with_suffix(".pdf").name,
        "svg": base_path.with_suffix(".svg").name,
        "png": base_path.with_suffix(".png").name,
        "pdf_width_in": w_in,
        "pdf_height_in": h_in,
        "pdf_width_cm": w_in * 2.54,
        "min_font_pt": min_seen,
    }


def generate_marginal_effects_figure(g3a_dir: Path, figures_dir: Path) -> dict[str, Any]:
    """Generate LNCS Figure 1 (4.80 in wide, >= 7 pt) from G3a 36 paired-user 95% CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ci_path = Path(g3a_dir) / "marginal_effects_ci.csv"
    if not ci_path.is_file():
        raise FileNotFoundError(f"G3a intervals required for Figure 1: {ci_path}")
    df = pd.read_csv(ci_path)
    if len(df) != 36:
        raise ValueError(f"Expected 36 G3a rows for Figure 1, got {len(df)}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(LNCS_WIDTH_IN, 2.55), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.16, top=0.73, wspace=0.12)
    styles = [
        ("early", "stand_alone", -0.24, "#1F5E7B", "o", "Early: $G_{add}$ (vs. $\\emptyset$ ID-only)"),
        ("early", "conditional", -0.08, "#1F5E7B", "s", r"Early: $G_{\mathrm{LOO}}$ (from CBT)"),
        ("late", "stand_alone", 0.08, "#A35D34", "^", "Late (frozen-ID): $G_{add}$"),
        ("late", "conditional", 0.24, "#A35D34", "D", r"Late (frozen-ID): $G_{\mathrm{LOO}}$"),
    ]
    short_map = {"category": "C", "brand": "B", "title": "T"}
    handles = []
    for idx, (ax, ds) in enumerate(zip(axes, DATASETS)):
        for mech, eff, offset, color, marker, label in styles:
            sub = [
                df[(df["dataset"] == ds) & (df["mechanism"] == mech) & (df["source"] == src) & (df["effect"] == eff)].iloc[0]
                for src in SOURCES
            ]
            y = np.array([float(r["estimate"]) * 100.0 for r in sub])
            lo = np.array([(float(r["estimate"]) - float(r["ci_lower"])) * 100.0 for r in sub])
            hi = np.array([(float(r["ci_upper"]) - float(r["estimate"])) * 100.0 for r in sub])
            h = ax.errorbar(
                np.arange(3) + offset, y, yerr=[lo, hi],
                fmt=marker, ms=3.8, color=color,
                mfc=color if eff == "stand_alone" else "white",
                capsize=1.8, lw=0.9, elinewidth=0.9, label=label,
            )
            if idx == 0:
                handles.append(h)
        ax.axhline(0.0, color="#50585D", lw=0.7, linestyle="--", zorder=0)
        ax.set_xticks([0, 1, 2], [short_map[s] for s in SOURCES], fontsize=7.5)
        ax.set_xlim(-0.48, 2.48)
        ax.set_title(f"({chr(97 + idx)}) {ds.capitalize()}", fontsize=8.0, pad=4)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"$\Delta$ NDCG@10 ($\times 100$)", fontsize=8.0)
    fig.legend(handles, [s[-1] for s in styles], loc="upper center", ncol=2, bbox_to_anchor=(0.53, 0.995), fontsize=7.5, columnspacing=1.0, handletextpad=0.4)

    base = Path(figures_dir) / "fig1_source_effects"
    meta = _export_lncs_figure(fig, base, min_font_pt=7.0)
    data_csv = atomic_write_csv(Path(figures_dir) / "fig1_source_effects_data.csv", df)
    manifest = {
        "figure": "Figure 1",
        "uncertainty": "Paired-user 95% percentile bootstrap CI (B=1,000, seed=42); exploratory, unadjusted",
        "baseline_note": "∅ denotes ID-only; Late denotes frozen-ID residual model",
        "source_csv_sha256": sha256_file(ci_path),
        "figure_data_sha256": sha256_file(data_csv),
        "pdf_sha256": sha256_file(base.with_suffix(".pdf")),
        **meta,
    }
    atomic_write_json(Path(figures_dir) / "fig1_manifest.json", manifest)
    return manifest


def generate_single_source_missingness_figure(
    source_run_root: Path,
    paper_release_root: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate LNCS Figure 2 (4.80 in wide, >= 7 pt) from original 90-row one-source robustness CSVs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg_rows: list[dict[str, Any]] = []
    input_hashes: dict[str, str] = {}
    id_input_hashes: dict[str, str] = {}
    id_reference = load_id_reference(Path(source_run_root), None, id_input_hashes)
    id_means = id_reference.set_index("dataset")["id_mean_ndcg10"].to_dict()
    id_input_hashes = {Path(k).resolve().relative_to(Path(source_run_root).resolve()).as_posix(): v for k, v in id_input_hashes.items()}
    paper_manifest_path = Path(paper_release_root) / "release_manifest.json"
    paper_manifest = json.loads(paper_manifest_path.read_text(encoding="utf-8")) if paper_manifest_path.is_file() else None

    for ds in DATASETS:
        rel_paper = f"run/{ds}/robustness.csv"
        local_rob = Path(source_run_root) / ds / "robustness.csv"
        if local_rob.is_file():
            expected = paper_manifest.get("files", {}).get(rel_paper) if paper_manifest else None
            raw_bytes, prov = read_verified_bytes(local_rob, expected_sha256=expected, allow_lf_restore=True)
            input_hashes[f"{ds}/robustness.csv"] = prov["verified_sha256"]
        elif paper_manifest and rel_paper in paper_manifest.get("files", {}):
            raw_bytes, prov = read_verified_bytes(safe_path(paper_release_root, rel_paper), expected_sha256=paper_manifest["files"][rel_paper], allow_lf_restore=False)
            input_hashes[rel_paper] = prov["verified_sha256"]
        else:
            raise FileNotFoundError(f"Missing original robustness.csv for {ds}")

        import io
        df = pd.read_csv(io.BytesIO(raw_bytes), float_precision="round_trip")
        if len(df) != 90:
            raise ValueError(f"Expected 90 robustness rows for {ds}, got {len(df)}")
        for model in ("early_CBT", "early_sd"):
            for src in SOURCES:
                for rate in RATES:
                    sub = df[(df["model"] == model) & (df["source"] == src) & (np.isclose(df["missing_rate"].astype(float), rate))]
                    if set(sub["seed"].astype(int)) != set(SEEDS_3) or len(sub) != 3:
                        raise ValueError(f"Incomplete seeds in robustness.csv for {ds}/{model}/{src}/{rate}")
                    vals = [float(v) for v in sub["ndcg_10"]]
                    agg_rows.append({
                        "dataset": ds,
                        "model": model,
                        "source": src,
                        "missing_rate": rate,
                        "mean": statistics.mean(vals),
                        "sd": statistics.stdev(vals),
                        "n_seeds": 3,
                    })

    agg_df = pd.DataFrame(agg_rows)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(3, 3, figsize=(LNCS_WIDTH_IN, 4.30), sharey=False)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.11, top=0.90, wspace=0.60, hspace=0.56)

    from matplotlib.ticker import FixedLocator, MultipleLocator, FormatStrFormatter
    panel_y_axes: dict[str, Any] = {}

    for i, ds in enumerate(DATASETS):
        for j, src in enumerate(SOURCES):
            ax = axes[i, j]
            for model, color, style, marker, label in (
                ("early_CBT", "#A35D34", "--", "s", "Early without SD"),
                ("early_sd", "#1F5E7B", "-", "o", "Early with SD"),
            ):
                sub = agg_df[(agg_df["dataset"] == ds) & (agg_df["source"] == src) & (agg_df["model"] == model)].sort_values("missing_rate")
                x = sub["missing_rate"].to_numpy() * 100.0
                y = sub["mean"].to_numpy()
                sd = sub["sd"].to_numpy()
                ax.plot(x, y, style, color=color, marker=marker, ms=2.6, lw=1.1, label=label)
                ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15, linewidth=0)
            ax.axhline(id_means[ds], color="#444444", linestyle="--", linewidth=0.8, label="ID-only (3-seed mean)")
            panel = agg_df[(agg_df["dataset"] == ds) & (agg_df["source"] == src)]
            lower = min(float((panel["mean"] - panel["sd"]).min()), id_means[ds])
            upper = max(float((panel["mean"] + panel["sd"]).max()), id_means[ds])
            span = max(upper - lower, 0.001)
            padding = 0.06 * span
            target_step = (span + 2 * padding) / 5
            magnitude = 10 ** math.floor(math.log10(target_step))
            step = min((v * magnitude for v in (1, 2, 2.5, 4, 5, 10)), key=lambda value: abs(value - target_step))
            ymin = max(0.0, math.floor((lower - padding) / step) * step)
            ymax = math.ceil((upper + padding) / step) * step
            ax.set_ylim(ymin, ymax)
            ticks = np.arange(round(ymin / step), round(ymax / step) + 1) * step
            labelled_ticks = np.linspace(ymin, ymax, 3)
            label_step = (ymax - ymin) / 2
            ax.yaxis.set_major_locator(FixedLocator(labelled_ticks))
            ax.yaxis.set_minor_locator(MultipleLocator(step / 2))
            decimals = max(3, int(math.ceil(-math.log10(label_step))))
            if not np.isclose(label_step * 10**decimals, round(label_step * 10**decimals)):
                decimals += 1
            ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
            panel_y_axes[f"{ds}/{src}"] = {"limits": [ymin, ymax], "major_step": label_step, "minor_step": step / 2, "labelled_ticks": labelled_ticks.tolist(),
                "data_envelope": [lower, upper], "includes_id_reference": True}
            ax.grid(axis="y", which="minor", alpha=0.08)
            ax.set_title(f"({chr(97 + i * 3 + j)}) {ds.capitalize()} / {src.capitalize()}", fontsize=7.5, pad=3)
            ax.set_xticks([0, 20, 40, 60, 80])
            ax.tick_params(labelsize=7.0)
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel("Test NDCG@10", fontsize=7.5)
            if i == 2:
                ax.set_xlabel("Masked (% avail.)", fontsize=7.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.995), fontsize=7.0)

    base = Path(figures_dir) / "fig2_robustness_one_source"
    meta = _export_lncs_figure(fig, base, min_font_pt=7.0)
    data_csv = atomic_write_csv(Path(figures_dir) / "fig2_robustness_data.csv", agg_df)
    id_csv = atomic_write_csv(Path(figures_dir) / "fig2_id_reference.csv", id_reference)
    manifest = {
        "figure": "Figure 2",
        "uncertainty": "Mean ± 1 sample SD across seeds 42, 43, 44",
        "denominator_note": "One-source-at-a-time masking over source-available items (distinct from G3b all-catalog joint masking)",
        "id_reference_note": "Separately trained original-split ID; arithmetic mean over seeds 42,43,44; no fallback",
        "id_reference_means": id_means,
        "id_reference_input_sha256": id_input_hashes,
        "id_reference_csv_sha256": sha256_file(id_csv),
        "shared_y_limits": None,
        "y_scale_note": "Panel-specific truncated y axes include every mean +/- sample SD and the ID-only reference; no interpolation",
        "panel_y_axes": panel_y_axes,
        "input_sha256": input_hashes,
        "figure_data_sha256": sha256_file(data_csv),
        "pdf_sha256": sha256_file(base.with_suffix(".pdf")),
        **meta,
    }
    atomic_write_json(Path(figures_dir) / "fig2_manifest.json", manifest)
    return manifest


def generate_joint_missingness_figure_if_present(g3b_root: Path, figures_dir: Path) -> dict[str, Any] | None:
    """Emit separate G3b joint missingness figure only when measured summaries exist."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = []
    for ds in DATASETS:
        p = Path(g3b_root) / ds / "joint_missingness_summary.csv"
        if p.is_file():
            frames.append(pd.read_csv(p))
    if not frames:
        return None

    df = pd.concat(frames, ignore_index=True)
    avail_ds = [ds for ds in DATASETS if ds in set(df["dataset"])]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(1, len(avail_ds), figsize=(LNCS_WIDTH_IN, 2.35), sharey=False)
    if len(avail_ds) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.78, wspace=0.35)
    for idx, (ax, ds) in enumerate(zip(axes, avail_ds)):
        for model, color, style, marker, label in (
            ("early_CBT", "#A35D34", "--", "s", "Early without SD"),
            ("early_sd", "#1F5E7B", "-", "o", "Early with SD"),
        ):
            sub = df[(df["dataset"] == ds) & (df["model"] == model)].sort_values("missing_rate")
            x = sub["missing_rate"].to_numpy() * 100.0
            y = sub["ndcg10_mean"].to_numpy()
            sd = sub["ndcg10_sd"].to_numpy()
            ax.plot(x, y, style, color=color, marker=marker, ms=2.8, lw=1.1, label=label)
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15, linewidth=0)
        ax.set_title(f"({chr(97 + idx)}) {ds.capitalize()}", fontsize=7.8)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.tick_params(labelsize=7.0)
        ax.set_xlabel("Joint catalog masked (%)", fontsize=7.2)
        if idx == 0:
            ax.set_ylabel("Test NDCG@10", fontsize=7.5)
        ax.grid(alpha=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 0.99), fontsize=7.5)
    base = Path(figures_dir) / "fig_g3b_joint_missingness"
    meta = _export_lncs_figure(fig, base, min_font_pt=7.0)
    data_csv = atomic_write_csv(Path(figures_dir) / "fig_g3b_joint_missingness_data.csv", df)
    manifest = {"figure": "G3b Joint Missingness", "figure_data_sha256": sha256_file(data_csv), "pdf_sha256": sha256_file(base.with_suffix(".pdf")), **meta}
    atomic_write_json(Path(figures_dir) / "fig_g3b_manifest.json", manifest)
    return manifest


def collect_status_matrix(output_root: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build machine-readable status matrix across all required and opt-in packages."""
    out = Path(output_root)
    rows: list[dict[str, Any]] = []

    temporal_audit_complete = (out / "temporal_audit/temporal_audit.csv").is_file()
    rows.append({"package": "temporal-audit", "work_package": "T01", "priority": "required", "status": "COMPLETED" if temporal_audit_complete else "PENDING", "detail": "CPU archival raw-review ordering audit"})

    marginal_effects_complete = (out / "g3a/marginal_effects_ci.csv").is_file()
    rows.append({"package": "g3a", "work_package": "T04", "priority": "required", "status": "COMPLETED" if marginal_effects_complete else "PENDING", "detail": "36 unadjusted paired-user 95% CIs"})

    bootstrap_correction_complete = (out / "corrected_p/test_family_comparisons_corrected.csv").is_file()
    rows.append({"package": "corrected-p", "work_package": "corrected-p", "priority": "required", "status": "COMPLETED" if bootstrap_correction_complete else "PENDING", "detail": "Separate archival finite-bootstrap (b+1)/(B+1) + Holm table"})

    for ds in DATASETS:
        temporal_release_complete = (out / f"g1/{ds}/release/release_complete.json").is_file()
        temporal_split_prepared = (out / f"g1/{ds}/split_manifest.json").is_file()
        missing_title_manifest_path = out / f"g1/{ds}/metadata/missing_title_embeddings.json"
        if temporal_release_complete:
            st, det = "COMPLETED", "Frozen Test release complete"
        elif temporal_split_prepared and (missing_title_manifest_path.parent / "manifest.json").is_file() and (
            missing_title_manifest_path.parent / "title_embeddings.npy"
        ).is_file():
            st, det = "PREPARED_AWAITING_LOCK_AND_FIT", "Split and metadata ready; GPU fit/freeze/release pending"
        elif missing_title_manifest_path.is_file() and json.loads(missing_title_manifest_path.read_text(encoding="utf-8")).get("missing_title_count", 0) > 0:
            cnt = json.loads(missing_title_manifest_path.read_text(encoding="utf-8"))["missing_title_count"]
            st, det = "PREPARED_AWAITING_TITLE_ENCODING", f"{cnt} new train-catalog items require authorized title encoding"
        elif temporal_split_prepared:
            st, det = "INCOMPLETE", "G1 metadata manifest or title embeddings missing"
        else:
            st, det = "PENDING", "Not prepared"
        rows.append({"package": f"g1:{ds}", "work_package": "G1 / T02", "priority": "P1" if ds == "beauty" else "P1_after_beauty", "status": st, "detail": det})

    non_harmful_release_complete = (out / "g3d/beauty/release/release_complete.json").is_file()
    gate_labels_ready = (out / "g3d/beauty/labels/labels_manifest.json").is_file()
    rows.append({
        "package": "g3d:beauty",
        "work_package": "G3d / T07",
        "priority": "P1",
        "status": "COMPLETED" if non_harmful_release_complete else ("PREPARED_AWAITING_FIT" if gate_labels_ready else "BLOCKED_OR_PENDING_DELTAS_AND_WEIGHTS"),
        "detail": "Non-harmful gate supervision on Beauty (requires server EarlySD/ID weights and raw Train-meta delta_ce)",
    })

    for ds in DATASETS:
        joint_missingness_complete = (out / f"g3b/{ds}/joint_missingness_binding.json").is_file()
        rows.append({
            "package": f"g3b:{ds}",
            "work_package": "G3b / T08",
            "priority": "P1",
            "status": "COMPLETED" if joint_missingness_complete else "PENDING_SERVER_WEIGHTS",
            "detail": "Joint item-level missingness inference (requires frozen Early CBT & EarlySD weights)",
        })

    fig_ok = (out / "figures/fig1_manifest.json").is_file() and (out / "figures/fig2_manifest.json").is_file()
    rows.append({"package": "figures", "work_package": "T14", "priority": "required", "status": "COMPLETED" if fig_ok else "PENDING", "detail": "LNCS Figure 1 & Figure 2"})

    sports_comparison_complete = (out / "g2/sports/release/release_complete.json").is_file()
    rows.append({"package": "g2:sports", "work_package": "G2 / T05", "priority": "P2_opt_in", "status": "COMPLETED" if sports_comparison_complete else "DEFERRED_OPT_IN", "detail": "Opt-in 5-seed Sports 7-method Test comparison"})

    sports_brand_shuffle_complete = (out / "g3c/sports/release/release_complete.json").is_file()
    rows.append({"package": "g3c:sports", "work_package": "G3c / T06", "priority": "P3_opt_in", "status": "COMPLETED" if sports_brand_shuffle_complete else "DEFERRED_OPT_IN", "detail": "Opt-in Sports Early CBT Brand-shuffled control"})

    joint_residual_complete = (out / "k4/beauty/release/release_complete.json").is_file()
    rows.append({"package": "k4:beauty", "work_package": "K4 / T10", "priority": "optional_default_off", "status": "COMPLETED" if joint_residual_complete else "DEFERRED_OPT_IN", "detail": "Optional Beauty joint-training seeds 43 & 44"})
    return rows


def generate_reports_and_export(
    repo: Path,
    cfg: dict[str, Any],
    source_run_root: Path,
    paper_release_root: Path,
    output_root: Path,
    export_root: Path,
) -> dict[str, Any]:
    """Generate figures, status matrix, §7.6 handoff, online appendix, and Zenodo v1.1.0 RC export."""
    out = Path(output_root).resolve()
    exp = Path(export_root).resolve()
    reject_overlapping_paths(exp, [out, Path(source_run_root), Path(paper_release_root)])

    figures_dir = out / "figures"
    fig1_manifest = generate_marginal_effects_figure(out / "g3a", figures_dir)
    fig2_manifest = generate_single_source_missingness_figure(source_run_root, paper_release_root, figures_dir)
    fig3_manifest = generate_joint_missingness_figure_if_present(out / "g3b", figures_dir)

    status_rows = collect_status_matrix(out, cfg)
    atomic_write_csv(out / "status_matrix.csv", pd.DataFrame(status_rows))
    atomic_write_json(out / "status_matrix.json", {"packages": status_rows, "original_framing": "F2"})

    # Collect verified CPU measurements for §7.6 & Appendix.
    temporal_audit_document = json.loads((out / "temporal_audit/temporal_audit.json").read_text(encoding="utf-8"))
    marginal_effects_summary = json.loads((out / "g3a/marginal_effects_summary.json").read_text(encoding="utf-8"))
    bootstrap_correction_document = json.loads((out / "corrected_p/test_family_comparisons_corrected.json").read_text(encoding="utf-8"))

    temporal_summary_rows = []
    for ds in DATASETS:
        p = out / f"g1/{ds}/release/summary.csv"
        if p.is_file():
            df = pd.read_csv(p)
            row = {"dataset": ds}
            for m in ("id", "early_CBT", "late_CBT"):
                sub = df[df["model"] == m].iloc[0]
                row[m] = f"{sub['test_ndcg10_mean']:.4f} ± {sub['test_ndcg10_sd']:.4f}"
            temporal_summary_rows.append(row)

    all_required_done = all(
        r["status"] == "COMPLETED" for r in status_rows if not r["priority"].endswith("opt_in") and r["priority"] != "optional_default_off"
    )
    draft_tag = "FINAL_REQUIRED_COMPLETE" if all_required_done else "DRAFT_PENDING_GPU_PACKAGES"

    # §7.6 Handoff (Markdown + LaTeX)
    temporal_table_rows = "\n".join(
        f"{r['dataset'].capitalize()} & {r['id']} & {r['early_CBT']} & {r['late_CBT']} \\\\" for r in temporal_summary_rows
    ) if temporal_summary_rows else "Beauty / Sports / Toys & \\multicolumn{3}{c}{Pending GPU release (see status matrix)} \\\\"

    sec76_tex = (
        f"% TAIMMA §7.6 Post-review sensitivity checks ({draft_tag})\n"
        "% Original F2 framing and Table 5 conclusions remain unchanged.\n"
        "\\subsection{Post-review sensitivity checks}\\label{sec:post_review}\n"
        "We conducted pre-specified post-review sensitivity checks while preserving the locked F2 validation decision.\n"
        f"First, in the archival exploratory RQ1 audit, {temporal_audit_document['manuscript_sentence']}\n"
        f"Across the 36 unadjusted paired-user 95\\% intervals over the 135 Table~2 models, "
        f"{marginal_effects_summary['excludes_zero_count']}/36 intervals exclude zero "
        f"({marginal_effects_summary['strictly_positive_count']} strictly positive, {marginal_effects_summary['strictly_negative_count']} strictly negative; "
        f"reported alongside the corrected finite-bootstrap Holm table, maximum adjusted $p^* = {bootstrap_correction_document['max_holm_p_star']:.3f}$).\n"
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{G1 three-window global temporal sensitivity (Test NDCG@10 mean $\\pm$ sample SD, seeds 42--44).}\n"
        "\\begin{tabular}{lccc}\n\\hline\n"
        "Dataset & ID-only & Early CBT (no SD) & Late CBT (frozen-ID) \\\\\n\\hline\n"
        + temporal_table_rows
        + "\n\\hline\n\\end{tabular}\n\\end{table}\n"
    )
    sec76_md = (
        f"# Section 7.6 Handoff ({draft_tag})\n\n"
        f"- **Original framing:** `F2` (unchanged)\n"
        f"- **T01 Temporal Audit:** {temporal_audit_document['manuscript_sentence']}\n"
        f"- **G3a 36 Paired-User Intervals:** {marginal_effects_summary['excludes_zero_count']}/36 exclude zero "
        f"({marginal_effects_summary['strictly_positive_count']} strictly positive, {marginal_effects_summary['strictly_negative_count']} strictly negative).\n"
        f"- **Corrected Finite-Bootstrap Holm Table:** max adjusted p* = {bootstrap_correction_document['max_holm_p_star']:.6f} "
        f"(all_significant_at_0_05={bootstrap_correction_document['all_significant_at_0_05']}).\n"
        f"- **G1 / G3b / G3d GPU Packages:** {'Complete' if all_required_done else 'Pending RTX 4060 execution; no fabricated numbers.'}\n"
    )

    # Online Appendix LaTeX + Markdown
    marginal_effects_frame = pd.read_csv(out / "g3a/marginal_effects_ci.csv")
    marginal_effects_table_lines = [
        f"{r['dataset'].capitalize()} & {r['mechanism']} & {r['source']} & {r['effect']} & "
        f"{r['estimate']*100:+.4f} & [{r['ci_lower']*100:+.4f}, {r['ci_upper']*100:+.4f}] & {r['ci_status']} \\\\"
        for r in marginal_effects_frame.to_dict("records")
    ]
    bootstrap_correction_frame = pd.read_csv(out / "corrected_p/test_family_comparisons_corrected.csv")
    bootstrap_correction_table_lines = [
        f"{r['baseline'].replace('_', '\\_')} & {r['mean_diff']:+.6f} & {int(r['exceedance_count_b'])} & "
        f"{r['p_star']:.6f} & {r['holm_p_star']:.6f} & {r['decision_at_0_05'].replace('_', ' ')} \\\\"
        for r in bootstrap_correction_frame.to_dict("records")
    ]
    temporal_audit_table_lines = [
        f"{r['dataset'].capitalize()} & {r['users_test_queries']:,} & {r['train_base_items']:,} & "
        f"{r['earlier_count']:,} & {r['equal_count']:,} & {r['strictly_later_count']:,} ({r['strictly_later_pct_all']:.2f}\\%) & {r['oov_count']:,} \\\\"
        for r in temporal_audit_document["datasets"]
    ]
    appendix_tex = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage{booktabs,longtable,graphicx}\n"
        "\\begin{document}\n"
        f"\\title{{TAIMMA Online Appendix ({draft_tag.replace('_', ' ')})}}\n"
        "\\date{2026-12-14}\n\\maketitle\n"
        "\\section{Original Temporal Audit (T01)}\n"
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        "Dataset & Queries & Train items & Earlier & Equal & Strictly later & OOV \\\\\n\\midrule\n"
        + "\n".join(temporal_audit_table_lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\section{36 Unadjusted Paired-User Marginal Intervals (G3a)}\n"
        "\\begin{longtable}{llllrrl}\n\\toprule\n"
        "Dataset & Mech & Source & Effect & Est ($\\times 100$) & 95\\% CI ($\\times 100$) & Status \\\\\n\\midrule\n"
        + "\n".join(marginal_effects_table_lines)
        + "\n\\bottomrule\n\\end{longtable}\n"
        "\\section{Corrected Finite-Bootstrap Holm Table (Separate Archival Correction)}\n"
        "\\begin{tabular}{lrrrrl}\n\\toprule\n"
        "Baseline & Mean diff & $b$ & $p^*$ & Holm $p^*$ & Decision \\\\\n\\midrule\n"
        + "\n".join(bootstrap_correction_table_lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\section{Pending GPU Sensitivity Sections (G1, G3b, G3d, Opt-in G2/G3c/K4)}\n"
        "Pending RTX 4060 execution; consult \\texttt{status\\_matrix.csv} for live completion state.\n"
        "\\end{document}\n"
    )

    handoff_dir = out / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(handoff_dir / "section_7_6_handoff.tex", sec76_tex.encode("utf-8"))
    atomic_write_bytes(handoff_dir / "section_7_6_handoff.md", sec76_md.encode("utf-8"))
    atomic_write_bytes(handoff_dir / "online_appendix.tex", appendix_tex.encode("utf-8"))
    atomic_write_json(handoff_dir / "appendix_build.json", {
        "status": draft_tag,
        "build_command": "pdflatex -interaction=nonstopmode online_appendix.tex",
    })

    # Stage compact Zenodo v1.1.0 release candidate under export_root/release_v1_1_0_rc
    rc_dir = exp / "release_v1_1_0_rc"
    rc_dir.mkdir(parents=True, exist_ok=True)
    files_to_stage: dict[str, Path] = {
        "status_matrix.csv": out / "status_matrix.csv",
        "status_matrix.json": out / "status_matrix.json",
        "temporal_audit/temporal_audit.csv": out / "temporal_audit/temporal_audit.csv",
        "temporal_audit/temporal_audit.json": out / "temporal_audit/temporal_audit.json",
        "g3a/marginal_effects_by_seed.csv": out / "g3a/marginal_effects_by_seed.csv",
        "g3a/marginal_effects_ci.csv": out / "g3a/marginal_effects_ci.csv",
        "g3a/marginal_effects_summary.json": out / "g3a/marginal_effects_summary.json",
        "corrected_p/test_family_comparisons_corrected.csv": out / "corrected_p/test_family_comparisons_corrected.csv",
        "corrected_p/test_family_comparisons_corrected.json": out / "corrected_p/test_family_comparisons_corrected.json",
        "figures/fig1_source_effects.pdf": figures_dir / "fig1_source_effects.pdf",
        "figures/fig1_source_effects.svg": figures_dir / "fig1_source_effects.svg",
        "figures/fig1_source_effects.png": figures_dir / "fig1_source_effects.png",
        "figures/fig1_source_effects_data.csv": figures_dir / "fig1_source_effects_data.csv",
        "figures/fig1_manifest.json": figures_dir / "fig1_manifest.json",
        "figures/fig2_robustness_one_source.pdf": figures_dir / "fig2_robustness_one_source.pdf",
        "figures/fig2_robustness_one_source.svg": figures_dir / "fig2_robustness_one_source.svg",
        "figures/fig2_robustness_one_source.png": figures_dir / "fig2_robustness_one_source.png",
        "figures/fig2_robustness_data.csv": figures_dir / "fig2_robustness_data.csv",
        "figures/fig2_manifest.json": figures_dir / "fig2_manifest.json",
        "handoff/section_7_6_handoff.tex": handoff_dir / "section_7_6_handoff.tex",
        "handoff/section_7_6_handoff.md": handoff_dir / "section_7_6_handoff.md",
        "handoff/online_appendix.tex": handoff_dir / "online_appendix.tex",
    }
    if fig3_manifest is not None:
        for name in ("fig_g3b_joint_missingness.pdf", "fig_g3b_joint_missingness.svg", "fig_g3b_joint_missingness.png", "fig_g3b_joint_missingness_data.csv", "fig_g3b_manifest.json"):
            files_to_stage[f"figures/{name}"] = figures_dir / name
    # Include compact G1/G3b/G3d aggregate summaries if completed.
    for ds in DATASETS:
        for rel_opt in (f"g1/{ds}/split_statistics.csv", f"g1/{ds}/release/summary.csv", f"g1/{ds}/release/paired_contrasts.csv", f"g1/{ds}/release/directional_check.json", f"g3b/{ds}/joint_missingness_summary.csv", f"g3b/{ds}/joint_missingness_diagnostics.csv"):
            p = out / rel_opt
            if p.is_file():
                files_to_stage[rel_opt] = p
    for rel_opt in ("g3d/beauty/labels_by_seed_source.csv", "g3d/beauty/release/gate_summary.csv", "g3d/beauty/release/paired_comparisons.csv", "g3d/beauty/release/gate_alpha_by_seed_source_split.csv"):
        p = out / rel_opt
        if p.is_file():
            files_to_stage[rel_opt] = p

    staged_hashes: dict[str, str] = {}
    for rel, src in sorted(files_to_stage.items()):
        data = src.read_bytes()
        if src.suffix == ".csv" and "temporal_audit" in rel:
            df_ta = pd.read_csv(src)
            if "reviews_path" in df_ta.columns:
                df_ta["reviews_path"] = df_ta["reviews_path"].astype(str).map(
                    lambda s: Path(s).name if (":\\" in s or s.startswith("/")) else s
                )
            data = df_ta.to_csv(index=False, lineterminator="\n").encode("utf-8")
        # Strip private machine paths from JSON summaries if any leaked via provenance.
        if src.suffix == ".json" and "temporal_audit" in rel:
            doc = json.loads(data.decode("utf-8"))
            for r in doc.get("datasets", []):
                r.pop("reviews_path", None)
            data = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if src.suffix == ".json" and "marginal_effects_summary" in rel:
            doc = json.loads(data.decode("utf-8"))
            for item in doc.get("input_provenance", []):
                item.pop("path", None)
            data = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        dest = safe_path(rc_dir, rel)
        atomic_write_bytes(dest, data)
        staged_hashes[rel] = sha256_bytes(data)

    excluded = {
        "excluded_by_policy": [
            "data/raw/* (Amazon 2014 SNAP raw reviews and metadata)",
            "*.pt (model checkpoints)",
            "*.npy / *.npz (title embeddings and probe logits)",
            "*per_user*.csv (user-level prediction/rank/alpha files)",
            "private absolute workstation paths",
        ]
    }
    atomic_write_bytes(rc_dir / "excluded_dependencies.json", (json.dumps(excluded, indent=2) + "\n").encode("utf-8"))
    staged_hashes["excluded_dependencies.json"] = sha256_file(rc_dir / "excluded_dependencies.json")

    base_manifest_sha = sha256_file(Path(paper_release_root) / "release_manifest.json")
    manifest = {
        "schema_version": 1,
        "version": "1.1.0-rc",
        "status": draft_tag,
        "doi_status": "PENDING_DEPOSITION",
        "base_release": {
            "path": "results/paper",
            "version": "1.0.0",
            "release_manifest_sha256": base_manifest_sha,
            "framing": "F2",
        },
        "framing_unchanged": "F2",
        "seeds": {"composition": [42, 43, 44], "beauty_gate": [42, 43, 44, 45, 46]},
        "reproducibility_command": "python scripts/run_camera_ready.py --stage verify-export",
        "files": staged_hashes,
    }
    atomic_write_json(rc_dir / "release_manifest.json", manifest)
    verify_camera_ready_export(rc_dir, paper_release_root)
    return {"rc_dir": str(rc_dir), "status": draft_tag, "files": len(staged_hashes), "fig1": fig1_manifest, "fig2": fig2_manifest}


def verify_camera_ready_export(export_rc_dir: Path, paper_release_root: Path) -> dict[str, Any]:
    """Standalone verifier for the staged Zenodo v1.1.0-rc directory."""
    rc = Path(export_rc_dir).resolve()
    manifest = json.loads((rc / "release_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("framing_unchanged") != "F2":
        raise ValueError("Export manifest altered framing from F2")
    if manifest.get("doi_status") != "PENDING_DEPOSITION":
        raise ValueError("Do not invent a Zenodo DOI before deposition")

    base_manifest = Path(paper_release_root).resolve() / "release_manifest.json"
    if sha256_file(base_manifest) != manifest["base_release"]["release_manifest_sha256"]:
        raise ValueError("Base v1.0.0 release_manifest.json hash mismatch")

    forbidden_substrings = ("per_user", ".pt", ".npy", ".npz", "D:\\", "/home/ubuntu/")
    for rel, expected in manifest["files"].items():
        if any(tok in rel for tok in ("per_user", ".pt", ".npy", ".npz")):
            raise ValueError(f"Forbidden private/heavy artifact in public export: {rel}")
        p = safe_path(rc, rel)
        data = p.read_bytes()
        if sha256_bytes(data) != expected:
            raise ValueError(f"Export file checksum mismatch: {rel}")
        if p.suffix in (".json", ".csv", ".md", ".tex"):
            txt = data.decode("utf-8")
            for bad in ("D:\\", "/home/ubuntu/"):
                if bad in txt:
                    raise ValueError(f"Private path '{bad}' leaked into {rel}")

    return {
        "status": "PASS",
        "version": manifest["version"],
        "release_status": manifest["status"],
        "doi_status": manifest["doi_status"],
        "framing": "F2",
        "files_verified": len(manifest["files"]),
    }
