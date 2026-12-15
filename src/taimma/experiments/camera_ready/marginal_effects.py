"""G3a / T04: 36 exploratory unadjusted paired-user 95% CIs from archived 135 Table 2 Test rank CSVs."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
from typing import Any

import pandas as pd

from .common import (
    SOURCES,
    SUBSETS,
    atomic_write_csv,
    atomic_write_json,
    paired_user_bootstrap,
    parse_and_validate_ranks,
    read_verified_bytes,
    safe_path,
    sha256_file,
)

MARGINAL_EFFECT_SEEDS = (42, 43, 44)
MARGINAL_EFFECT_DATASETS = ("beauty", "sports", "toys")
SOURCE_SHORT = {"category": "C", "brand": "B", "title": "T"}
COMPLEMENT_SUBSET = {"category": "BT", "brand": "CT", "title": "CB"}


def _verify_paper_release_file(paper_root: Path, manifest: dict[str, Any], rel: str) -> bytes:
    expected = manifest["files"][rel]
    path = safe_path(paper_root, rel)
    data, _ = read_verified_bytes(path, expected_sha256=expected, allow_lf_restore=False)
    return data


def _expected_sources(subset: str) -> tuple[str, ...]:
    if subset == "ID":
        return ()
    return tuple(s for s in SOURCES if SOURCE_SHORT[s] in subset)


def run_marginal_effects(
    source_run_root: Path,
    paper_release_root: Path,
    metadata_root: Path,
    output_dir: Path,
    reps: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute 36 exploratory paired-user marginal CIs from the 135 archived Table 2 rank CSVs."""
    source_root = Path(source_run_root).resolve()
    paper_root = Path(paper_release_root).resolve()
    meta_root = Path(metadata_root).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    release_manifest = json.loads((paper_root / "release_manifest.json").read_text(encoding="utf-8"))
    freeze_bytes = _verify_paper_release_file(paper_root, release_manifest, "run/freeze.json")
    freeze_doc = json.loads(freeze_bytes.decode("utf-8"))
    comp_bytes = _verify_paper_release_file(paper_root, release_manifest, "tables/source_composition.csv")
    comp_rows = {
        (row["dataset"], row["mechanism"], row["subset"]): (float(row["mean"]), float(row["sd"]), int(row["n_seeds"]))
        for row in csv.DictReader(io.StringIO(comp_bytes.decode("utf-8")))
    }
    if len(comp_rows) != 48:
        raise ValueError(f"Expected 48 source_composition.csv rows, got {len(comp_rows)}")

    rank_frames: dict[tuple[str, str, str, int], pd.DataFrame] = {}
    provenance_files: list[dict[str, Any]] = []
    lf_restored_count = 0

    for dataset in MARGINAL_EFFECT_DATASETS:
        meta_manifest = json.loads((meta_root / dataset / "manifest.json").read_text(encoding="utf-8"))
        num_items = int(meta_manifest["num_catalog_items"])
        cohort_keys: pd.DataFrame | None = None

        for seed in MARGINAL_EFFECT_SEEDS:
            job_specs: list[tuple[str, str, str]] = [("id", "ID", f"id_{seed}")]
            for mech in ("early", "late"):
                for subset in SUBSETS[1:]:
                    job_specs.append((mech, subset, f"{mech}_{subset}_{seed}"))

            for mech, subset, job_name in job_specs:
                comp_rel = f"{dataset}/jobs/{job_name}/completed.json"
                comp_expected = freeze_doc["files"].get(comp_rel)
                if not comp_expected:
                    raise ValueError(f"Missing freeze digest for {comp_rel}")
                comp_data, comp_prov = read_verified_bytes(
                    safe_path(source_root, comp_rel), expected_sha256=comp_expected, allow_lf_restore=True
                )
                if comp_prov["lf_restored"]:
                    lf_restored_count += 1
                provenance_files.append({"relative_path": comp_rel, **comp_prov})

                rec = json.loads(comp_data.decode("utf-8"))
                spec = rec["spec"]
                if int(spec["seed"]) != seed or rec.get("control") is not None:
                    raise ValueError(f"Spec seed/control mismatch in {comp_rel}")
                expected_kind = "id" if subset == "ID" else mech
                if spec["kind"] != expected_kind:
                    raise ValueError(f"Spec kind mismatch in {comp_rel}: {spec['kind']} != {expected_kind}")
                if tuple(spec["sources"]) != _expected_sources(subset):
                    raise ValueError(f"Spec sources mismatch in {comp_rel}: {spec['sources']}")
                if expected_kind == "early" and float(spec.get("source_dropout", 0.0)) != 0.0:
                    raise ValueError(f"Early job in Table 2 must not use source dropout: {comp_rel}")
                if expected_kind == "late" and not bool(spec.get("freeze_id", False)):
                    raise ValueError(f"Late job in Table 2 must use frozen ID: {comp_rel}")

                ckpt_rel = PurePosixPath(rec["checkpoint"])
                rank_in_job = (ckpt_rel.parent / "per_user_test.csv").as_posix()
                artifact_expected = rec["artifacts"].get(rank_in_job)
                if not artifact_expected:
                    raise ValueError(f"Missing per_user_test.csv artifact digest in {comp_rel}")
                rank_rel = f"{dataset}/jobs/{job_name}/{rank_in_job}"
                freeze_rank_expected = freeze_doc["files"].get(rank_rel)
                if freeze_rank_expected and freeze_rank_expected != artifact_expected:
                    raise ValueError(f"Freeze vs completed digest mismatch for {rank_rel}")

                rank_bytes, rank_prov = read_verified_bytes(
                    safe_path(source_root, rank_rel), expected_sha256=artifact_expected, allow_lf_restore=True
                )
                if rank_prov["lf_restored"]:
                    lf_restored_count += 1
                provenance_files.append({"relative_path": rank_rel, **rank_prov})

                df = parse_and_validate_ranks(rank_bytes, num_items=num_items, source_label=rank_rel)
                keys = df[["user_idx", "target_idx"]]
                if cohort_keys is None:
                    cohort_keys = keys
                elif not cohort_keys.equals(keys):
                    raise ValueError(f"Unpaired user/target cohort at {rank_rel}")
                rank_frames[(dataset, mech, subset, seed)] = df

    # Verify all 48 aggregate mean/sd entries against results/paper/tables/source_composition.csv before emitting effects.
    for dataset in MARGINAL_EFFECT_DATASETS:
        for mech in ("early", "late"):
            for subset in SUBSETS:
                src_mech = "id" if subset == "ID" else mech
                seed_vals = [float(rank_frames[(dataset, src_mech, subset, s)]["ndcg@10"].mean()) for s in MARGINAL_EFFECT_SEEDS]
                calc_mean = statistics.mean(seed_vals)
                calc_sd = statistics.stdev(seed_vals)
                exp_mean, exp_sd, exp_n = comp_rows[(dataset, mech, subset)]
                if exp_n != 3 or not math.isclose(calc_mean, exp_mean, rel_tol=0.0, abs_tol=1e-12) or not math.isclose(calc_sd, exp_sd, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(
                        f"Aggregate parity failure for ({dataset}, {mech}, {subset}): "
                        f"calc=({calc_mean}, {calc_sd}) vs published=({exp_mean}, {exp_sd})"
                    )

    by_seed_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    for dataset in MARGINAL_EFFECT_DATASETS:
        for mech in ("early", "late"):
            for source in SOURCES:
                short = SOURCE_SHORT[source]
                comp = COMPLEMENT_SUBSET[source]
                for effect_kind, num_mech, num_sub, den_mech, den_sub in (
                    ("stand_alone", mech, short, "id", "ID"),
                    ("conditional", mech, "CBT", mech, comp),
                ):
                    left = {s: rank_frames[(dataset, num_mech, num_sub, s)] for s in MARGINAL_EFFECT_SEEDS}
                    right = {s: rank_frames[(dataset, den_mech, den_sub, s)] for s in MARGINAL_EFFECT_SEEDS}
                    res = paired_user_bootstrap(left, right, reps=reps, seed=bootstrap_seed, metric="ndcg@10")
                    for s in MARGINAL_EFFECT_SEEDS:
                        l_mean = float(left[s]["ndcg@10"].mean())
                        r_mean = float(right[s]["ndcg@10"].mean())
                        by_seed_rows.append({
                            "dataset": dataset,
                            "mechanism": mech,
                            "source": source,
                            "effect": effect_kind,
                            "numerator_subset": num_sub,
                            "denominator_subset": den_sub,
                            "seed": s,
                            "users": res["users"],
                            "numerator_ndcg10": l_mean,
                            "denominator_ndcg10": r_mean,
                            "delta_ndcg10": l_mean - r_mean,
                        })
                    ci_rows.append({
                        "dataset": dataset,
                        "mechanism": mech,
                        "source": source,
                        "effect": effect_kind,
                        "numerator_subset": num_sub,
                        "denominator_subset": den_sub,
                        "seeds": "42,43,44",
                        "users": res["users"],
                        "estimate": res["estimate"],
                        "seed_sd": res["seed_sd"],
                        "ci_lower": res["ci_lower"],
                        "ci_upper": res["ci_upper"],
                        "ci_status": res["ci_status"],
                        "excludes_zero": bool(res["excludes_zero"]),
                        "bootstrap_reps": reps,
                        "bootstrap_seed": bootstrap_seed,
                        "resampling_unit": res["resampling_unit"],
                        "scope": "exploratory_unadjusted_conditional_on_fitted_models",
                    })

    if len(by_seed_rows) != 108 or len(ci_rows) != 36:
        raise AssertionError(f"Expected 108 seed rows and 36 CI rows, got {len(by_seed_rows)} and {len(ci_rows)}")

    n_strictly_positive = sum(1 for r in ci_rows if r["ci_status"] == "strictly_positive")
    n_strictly_negative = sum(1 for r in ci_rows if r["ci_status"] == "strictly_negative")
    n_includes_zero = sum(1 for r in ci_rows if r["ci_status"] == "includes_zero")
    n_excludes_zero = n_strictly_positive + n_strictly_negative

    by_seed_df = pd.DataFrame(by_seed_rows)
    ci_df = pd.DataFrame(ci_rows)
    by_seed_path = atomic_write_csv(out / "marginal_effects_by_seed.csv", by_seed_df)
    ci_path = atomic_write_csv(out / "marginal_effects_ci.csv", ci_df)

    summary = {
        "work_package": "G3a / T04",
        "training": False,
        "inference": False,
        "scope": "Exploratory unadjusted paired-user 95% percentile intervals conditional on the 135 independently fitted Table 2 models; NOT added to the original Holm family.",
        "source_composition_parity_verified": True,
        "total_jobs_verified": 135,
        "by_seed_rows": len(by_seed_rows),
        "interval_rows": len(ci_rows),
        "excludes_zero_count": n_excludes_zero,
        "strictly_positive_count": n_strictly_positive,
        "strictly_negative_count": n_strictly_negative,
        "includes_zero_count": n_includes_zero,
        "lf_restored_in_memory_count": lf_restored_count,
        "bootstrap": {
            "reps": reps,
            "seed": bootstrap_seed,
            "resampling_unit": "user_with_matched_seeds_averaged",
        },
        "outputs_sha256": {
            "marginal_effects_by_seed.csv": sha256_file(by_seed_path),
            "marginal_effects_ci.csv": sha256_file(ci_path),
        },
        "input_provenance": provenance_files,
    }
    atomic_write_json(out / "marginal_effects_summary.json", summary)
    return summary
