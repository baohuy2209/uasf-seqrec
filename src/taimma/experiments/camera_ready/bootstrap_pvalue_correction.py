"""Corrected finite-bootstrap p-values (b+1)/(B+1) + Holm step-down as a separate archival table."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .common import (
    atomic_write_csv,
    atomic_write_json,
    corrected_finite_bootstrap_holm,
    parse_and_validate_ranks,
    read_verified_bytes,
    safe_path,
    sha256_file,
)

BEAUTY_SEEDS = (42, 43, 44, 45, 46)


def _unique_b_from_raw_p(raw_p: float, B: int) -> int:
    """Recover integer exceedance count b in [0, B] matching 6-decimal round(b/B, 6) uniquely."""
    matches = [b for b in range(B + 1) if round(b / float(B), 6) == round(float(raw_p), 6)]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous or impossible raw p={raw_p} for B={B}: matches={matches}")
    return matches[0]


def _load_locked_test_ranks_if_available(
    source_run_root: Path,
    release_doc: dict[str, Any],
    family: list[str],
    num_items: Optional[int],
) -> Optional[dict[str, dict[int, pd.DataFrame]]]:
    """Load all 55 Beauty Test rank files when present and verified against release_complete.json."""
    outputs_sha = release_doc.get("outputs_sha256", {})
    groups_path = source_run_root / "beauty/groups.csv"
    if not groups_path.is_file():
        return None
    groups_df = pd.read_csv(groups_path).set_index("user_idx")
    frames: dict[str, dict[int, pd.DataFrame]] = {m: {} for m in ["uasf"] + family}

    try:
        for seed in BEAUTY_SEEDS:
            # Gates
            for mode in ("uasf", "global_gate", "unsupervised", "softmax_null"):
                rel = f"beauty/gates/{mode}_{seed}/per_user_test.csv"
                if rel not in outputs_sha:
                    return None
                p = safe_path(source_run_root, rel)
                if not p.is_file():
                    return None
                raw, _ = read_verified_bytes(p, outputs_sha[rel], allow_lf_restore=True)
                frames[mode][seed] = parse_and_validate_ranks(raw, num_items=num_items, source_label=rel)

            # Standalone/fairness CBTs
            for method, prefix in (
                ("independent_ID", "id"),
                ("early_no_sd", "early_CBT"),
                ("id_plus_meta", "id_plus_meta"),
                ("early_plus_meta", "early_plus_meta"),
            ):
                rel = f"beauty/evaluations/{prefix}_{seed}/CBT_test.csv"
                if rel not in outputs_sha:
                    return None
                p = safe_path(source_run_root, rel)
                if not p.is_file():
                    return None
                raw, _ = read_verified_bytes(p, outputs_sha[rel], allow_lf_restore=True)
                frames[method][seed] = parse_and_validate_ranks(raw, num_items=num_items, source_label=rel)

            # Subset methods from early_sd_{seed}
            sel_path = source_run_root / f"beauty/gate_baselines/{seed}.json"
            if not sel_path.is_file():
                return None
            selection = json.loads(sel_path.read_text(encoding="utf-8"))
            sub_frames: dict[str, pd.DataFrame] = {}
            for lab in ("ID", "C", "B", "T", "CB", "CT", "BT", "CBT"):
                rel = f"beauty/evaluations/early_sd_{seed}/{lab}_test.csv"
                if rel not in outputs_sha:
                    return None
                p = safe_path(source_run_root, rel)
                if not p.is_file():
                    return None
                raw, _ = read_verified_bytes(p, outputs_sha[rel], allow_lf_restore=True)
                sub_frames[lab] = parse_and_validate_ranks(raw, num_items=num_items, source_label=rel)

            frames["all_fixed"][seed] = sub_frames["CBT"]
            frames["global_subset"][seed] = sub_frames[selection["global_subset"]]
            pieces = []
            for gid, rows in groups_df.groupby("test_group_id"):
                lab = selection["groups"].get(str(int(gid)), selection["global_subset"])
                df_sub = sub_frames[lab]
                pieces.append(df_sub[df_sub["user_idx"].isin(rows.index)])
            frames["group_subset"][seed] = (
                pd.concat(pieces, ignore_index=True).sort_values("user_idx").reset_index(drop=True)
            )
    except FileNotFoundError:
        return None
    return frames


def _replay_exceedance_count(
    uasf_frames: dict[int, pd.DataFrame],
    base_frames: dict[int, pd.DataFrame],
    B: int = 1000,
    seed: int = 42,
) -> tuple[int, float]:
    """Mirror evaluation/statistics.py::paired_bootstrap_test exact exceedance count b."""
    a = np.mean([uasf_frames[s]["ndcg@10"].to_numpy(dtype=np.float64) for s in BEAUTY_SEEDS], axis=0)
    b_arr = np.mean([base_frames[s]["ndcg@10"].to_numpy(dtype=np.float64) for s in BEAUTY_SEEDS], axis=0)
    diff = a - b_arr
    observed = float(np.mean(diff))
    n = len(diff)
    rng = np.random.default_rng(seed)
    boot = np.empty(B, dtype=np.float64)
    for idx in range(B):
        boot_idx = rng.choice(n, size=n, replace=True)
        boot[idx] = float(np.mean(diff[boot_idx]))
    centered = boot - observed
    exceedances = int(np.sum(np.abs(centered) >= np.abs(observed)))
    return exceedances, observed


def run_bootstrap_pvalue_correction(
    paper_release_root: Path,
    source_run_root: Path,
    metadata_root: Path,
    output_dir: Path,
    B: int = 1000,
    bootstrap_seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Export separate archival corrected finite-bootstrap p-value table without touching original outputs."""
    paper_root = Path(paper_release_root).resolve()
    source_root = Path(source_run_root).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    release_manifest = json.loads((paper_root / "release_manifest.json").read_text(encoding="utf-8"))
    comp_rel = "run/finalization/test_family_comparisons.json"
    comp_bytes, comp_prov = read_verified_bytes(
        safe_path(paper_root, comp_rel),
        expected_sha256=release_manifest["files"][comp_rel],
        allow_lf_restore=False,
    )
    comp_doc = json.loads(comp_bytes.decode("utf-8"))

    rel_complete_path = safe_path(paper_root, "run/finalization/release_complete.json")
    rel_complete_bytes, _ = read_verified_bytes(
        rel_complete_path,
        expected_sha256=release_manifest["files"]["run/finalization/release_complete.json"],
        allow_lf_restore=False,
    )
    rel_complete = json.loads(rel_complete_bytes.decode("utf-8"))

    family: list[str] = list(comp_doc["family"])
    holm_results: list[dict[str, Any]] = list(comp_doc["holm"]["results"])
    if [r["method_b"] for r in holm_results] != family or len(family) != 10:
        raise ValueError("Original ten-baseline family order mismatch")

    reconstructed_counts = [_unique_b_from_raw_p(r["p_value"], B) for r in holm_results]

    beauty_manifest_path = Path(metadata_root) / "beauty/manifest.json"
    num_items = (
        int(json.loads(beauty_manifest_path.read_text(encoding="utf-8"))["num_catalog_items"])
        if beauty_manifest_path.is_file()
        else None
    )
    replayed_frames = _load_locked_test_ranks_if_available(source_root, rel_complete, family, num_items)

    provenance_mode = "reconstructed_from_raw_p"
    final_counts = list(reconstructed_counts)
    replay_details: dict[str, dict[str, Any]] = {}
    if replayed_frames is not None:
        replayed_counts: list[int] = []
        for idx, method in enumerate(family):
            b_rep, obs_diff = _replay_exceedance_count(
                replayed_frames["uasf"], replayed_frames[method], B=B, seed=bootstrap_seed
            )
            if round(obs_diff, 6) != round(float(holm_results[idx]["mean_diff"]), 6):
                raise ValueError(
                    f"Replayed mean_diff mismatch for {method}: {obs_diff} vs {holm_results[idx]['mean_diff']}"
                )
            if b_rep != reconstructed_counts[idx]:
                raise ValueError(
                    f"Replayed exceedance count b={b_rep} disagrees with reconstructed b={reconstructed_counts[idx]} for {method}"
                )
            replayed_counts.append(b_rep)
            replay_details[method] = {"b_replayed": b_rep, "b_reconstructed": reconstructed_counts[idx], "observed_mean_diff": obs_diff}
        final_counts = replayed_counts
        provenance_mode = "replayed_and_cross_checked"

    holm_corr = corrected_finite_bootstrap_holm(final_counts, B=B, names=family, alpha=alpha)
    rows: list[dict[str, Any]] = []
    for idx, res in enumerate(holm_results):
        rows.append({
            "baseline": res["method_b"],
            "mean_uasf": res["mean_a"],
            "mean_baseline": res["mean_b"],
            "mean_diff": res["mean_diff"],
            "original_raw_p": res["p_value"],
            "original_holm_p": comp_doc["holm"]["p_values_adjusted"][idx],
            "exceedance_count_b": holm_corr["b_counts"][idx],
            "B": B,
            "p_star": holm_corr["p_star"][idx],
            "holm_p_star": holm_corr["holm_p_star"][idx],
            "decision_at_0_05": "reject_null" if holm_corr["significant"][idx] else "fail_to_reject",
            "significant_at_0_05": bool(holm_corr["significant"][idx]),
            "b_provenance": provenance_mode,
        })

    csv_path = atomic_write_csv(out / "test_family_comparisons_corrected.csv", pd.DataFrame(rows))
    summary = {
        "work_package": "corrected-p",
        "training": False,
        "inference": False,
        "original_framing": "F2",
        "provenance_mode": provenance_mode,
        "B": B,
        "bootstrap_seed": bootstrap_seed,
        "alpha": alpha,
        "formula": "p* = (b + 1) / (B + 1); Holm step-down on unrounded p* values",
        "source_file_sha256": comp_prov["verified_sha256"],
        "replay_cross_check": replay_details if replay_details else None,
        "max_holm_p_star": max(holm_corr["holm_p_star"]),
        "all_significant_at_0_05": all(holm_corr["significant"]),
        "rows": rows,
        "outputs_sha256": {"test_family_comparisons_corrected.csv": sha256_file(csv_path)},
    }
    atomic_write_json(out / "test_family_comparisons_corrected.json", summary)
    return summary
