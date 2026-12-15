"""Package orchestration, read-only plan/preflight/audit, and CLI runner for camera-ready 2026-12-12."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from ...paths import PROJECT_ROOT
from .common import (
    atomic_write_json,
    load_camera_ready_config,
    load_archived_job_record,
    read_verified_bytes,
    resolve_runtime_paths,
    safe_path,
    sha256_file,
)
from .bootstrap_pvalue_correction import run_bootstrap_pvalue_correction
from .figures_and_export import DATASETS, collect_status_matrix, generate_reports_and_export, verify_camera_ready_export
from .global_temporal_split import encode_temporal_catalog_titles, fit_global_temporal_models, freeze_global_temporal_experiment, lock_global_temporal_protocol, prepare_global_temporal_dataset, release_global_temporal_test
from .sports_uasf_comparison import freeze_sports_comparison, inventory_sports_foundations, prepare_and_fit_sports_comparison, release_sports_comparison_test
from .marginal_effects import MARGINAL_EFFECT_DATASETS, MARGINAL_EFFECT_SEEDS, run_marginal_effects
from .joint_metadata_missingness import JOINT_MISSINGNESS_MODELS, JOINT_MISSINGNESS_RATES, JOINT_MISSINGNESS_SEEDS, run_joint_metadata_missingness
from .sports_brand_shuffling import fit_sports_brand_shuffle_models, freeze_sports_brand_shuffling, prepare_sports_brand_permutations, release_sports_brand_shuffle_test
from .non_harmful_gating import (
    NON_HARMFUL_GATE_SEEDS,
    _resolve_raw_delta_file,
    fit_non_harmful_gates,
    freeze_non_harmful_gating,
    prepare_non_harmful_gate_labels,
    lock_non_harmful_gate_protocol,
    recover_train_meta_deltas,
    release_non_harmful_gate_test,
)
from .joint_residual_training import fit_additional_joint_residual_models, freeze_joint_residual_training, inspect_joint_residual_comparability, release_joint_residual_test
from .temporal_audit import run_temporal_audit

ALL_PACKAGES = ("temporal-audit", "g3a", "corrected-p", "g1", "g3d", "g3b", "figures", "g2", "g3c", "k4")
DEFAULT_PACKAGES = ("temporal-audit", "g3a", "corrected-p", "g1", "g3d", "g3b", "figures")


def build_plan(cfg: dict[str, Any], paths: dict[str, Path], packages: list[str], datasets: list[str]) -> dict[str, Any]:
    """Read-only execution plan: no model loading, no locks, no file writes."""
    plan_items: dict[str, Any] = {}
    for pkg in packages:
        if pkg == "temporal-audit":
            plan_items[pkg] = {
                "work_package": "T01", "execution": "cpu_only", "datasets": datasets,
                "expected_outputs": ["temporal_audit/temporal_audit.csv", "temporal_audit/temporal_audit.json"],
            }
        elif pkg == "g3a":
            plan_items[pkg] = {
                "work_package": "G3a / T04", "execution": "cpu_only", "datasets": ["beauty", "sports", "toys"],
                "seeds": list(MARGINAL_EFFECT_SEEDS), "jobs_read": 135, "expected_cells": 36,
            }
        elif pkg == "corrected-p":
            plan_items[pkg] = {
                "work_package": "corrected-p", "execution": "cpu_only", "family_size": 10, "B": cfg["statistics"]["bootstrap_reps"],
            }
        elif pkg == "g1":
            plan_items[pkg] = {
                "work_package": "G1 / T02", "execution": "gpu_training_and_release", "datasets": datasets,
                "seeds": list(cfg["g1_defaults"]["seeds"]), "models": list(cfg["g1_defaults"]["models"]),
                "jobs_per_dataset": 9, "total_jobs": 9 * len(datasets),
            }
        elif pkg == "g3d":
            plan_items[pkg] = {
                "work_package": "G3d / T07", "execution": "gpu_gate_training_and_release", "datasets": ["beauty"],
                "seeds": list(NON_HARMFUL_GATE_SEEDS), "gates_to_fit": 5, "s1_retrain": 0,
            }
        elif pkg == "g3b":
            plan_items[pkg] = {
                "work_package": "G3b / T08", "execution": "gpu_inference_only", "datasets": datasets,
                "models": list(JOINT_MISSINGNESS_MODELS), "seeds": list(JOINT_MISSINGNESS_SEEDS), "rates": list(JOINT_MISSINGNESS_RATES),
                "cells_per_dataset": 30, "total_cells": 30 * len(datasets), "gates_to_fit": 0,
            }
        elif pkg == "figures":
            plan_items[pkg] = {
                "work_package": "T14", "execution": "cpu_reporting", "figures": ["fig1_source_effects", "fig2_robustness_one_source"],
            }
        elif pkg == "g2":
            plan_items[pkg] = {
                "work_package": "G2 / T05 (opt-in P2)", "execution": "gpu_opt_in", "datasets": ["sports"],
                "seeds": [42, 43, 44, 45, 46], "methods": 7,
            }
        elif pkg == "g3c":
            plan_items[pkg] = {
                "work_package": "G3c / T06 (opt-in P3)", "execution": "gpu_opt_in", "datasets": ["sports"],
                "seeds": [42, 43, 44], "jobs": 3,
            }
        elif pkg == "k4":
            plan_items[pkg] = {
                "work_package": "K4 / T10 (opt-in default off)", "execution": "gpu_opt_in_default_off", "datasets": ["beauty"],
                "seeds": [43, 44], "jobs": 2,
            }
    return {
        "protocol_version": cfg["protocol_version"],
        "original_framing": cfg["original_framing_locked"],
        "training": False,
        "inference": False,
        "opt_in_packages_excluded_by_default": ["g2", "g3c", "k4"],
        "paths": {k: str(v) for k, v in paths.items()},
        "packages": plan_items,
    }


def preflight_package(
    pkg: str,
    cfg: dict[str, Any],
    paths: dict[str, Path],
    datasets: list[str],
    deltas_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only package-specific dependency check separating present, absent, mismatched, and unnecessary."""
    raw_root = paths["raw_root"]
    meta_root = paths["metadata_root"]
    src_root = paths["source_run_root"]
    paper_root = paths["paper_release_root"]
    diag_root = paths["diagnostics_root"]

    present: list[str] = []
    absent: list[dict[str, str]] = []
    mismatched: list[str] = []
    unnecessary: list[str] = []

    if pkg in ("temporal-audit", "g1"):
        unnecessary.extend(["*.pt checkpoints", "CUDA/torch training weights", "runs/memo0711_v3"])
        for ds in datasets:
            from ...data.ingestion import Amazon2014Ingestor
            from .common import DATASET_KEYS
            manifest_p = meta_root / ds / "manifest.json"
            if not manifest_p.is_file():
                absent.append({"path": f"artifacts/metadata/{ds}/manifest.json", "expected_sha256": "required", "owner": "metadata_pipeline"})
                continue
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            try:
                rev_p, _ = Amazon2014Ingestor(str(raw_root), DATASET_KEYS[ds]).resolve_paths()
                if sha256_file(Path(rev_p)) == manifest["reviews_sha256"]:
                    present.append(f"{ds}:reviews")
                else:
                    mismatched.append(f"{ds}:reviews")
            except FileNotFoundError:
                absent.append({"path": manifest["reviews_file"], "expected_sha256": manifest["reviews_sha256"], "owner": "raw_data"})
            if pkg == "g1":
                for fn in ("cohort_metadata.csv", "metadata.csv", "item_map.csv", "availability_mask.csv", "title_embeddings.npy"):
                    fp = meta_root / ds / fn
                    if not fp.is_file():
                        absent.append({"path": f"artifacts/metadata/{ds}/{fn}", "expected_sha256": manifest["artifact_sha256"].get(fn, ""), "owner": "metadata_pipeline"})
                    else:
                        try:
                            read_verified_bytes(fp, manifest["artifact_sha256"][fn])
                            present.append(f"artifacts/metadata/{ds}/{fn}")
                        except ValueError:
                            mismatched.append(f"artifacts/metadata/{ds}/{fn}")

    elif pkg == "g3a":
        unnecessary.extend(["*.pt checkpoints", "data/raw/*", "CUDA", "G3d inputs"])
        rel_man = paper_root / "release_manifest.json"
        if not rel_man.is_file():
            absent.append({"path": "results/paper/release_manifest.json", "expected_sha256": "required", "owner": "paper_release"})
        else:
            present.append("results/paper/release_manifest.json")
            freeze_doc = json.loads((paper_root / "run/freeze.json").read_text(encoding="utf-8"))
            for ds in MARGINAL_EFFECT_DATASETS:
                for seed in MARGINAL_EFFECT_SEEDS:
                    jobs = [f"id_{seed}"] + [f"{m}_{s}_{seed}" for m in ("early", "late") for s in ("C", "B", "T", "CB", "CT", "BT", "CBT")]
                    for job in jobs:
                        crel = f"{ds}/jobs/{job}/completed.json"
                        cp = src_root / crel
                        if not cp.is_file():
                            absent.append({"path": crel, "expected_sha256": freeze_doc["files"].get(crel, ""), "owner": "server_v3"})
                            continue
                        try:
                            cbytes, _ = read_verified_bytes(cp, freeze_doc["files"].get(crel), allow_lf_restore=True)
                            rec = json.loads(cbytes.decode("utf-8"))
                            rrel = f"{ds}/jobs/{job}/" + (Path(rec["checkpoint"]).parent / "per_user_test.csv").as_posix()
                            rp = src_root / rrel
                            if not rp.is_file():
                                absent.append({"path": rrel, "expected_sha256": freeze_doc["files"].get(rrel, ""), "owner": "server_v3"})
                            else:
                                read_verified_bytes(rp, freeze_doc["files"].get(rrel), allow_lf_restore=True)
                                present.append(rrel)
                        except ValueError:
                            mismatched.append(crel)

    elif pkg == "corrected-p":
        unnecessary.extend(["*.pt checkpoints", "CUDA", "data/raw/*"])
        tf = paper_root / "run/finalization/test_family_comparisons.json"
        if tf.is_file():
            present.append("results/paper/run/finalization/test_family_comparisons.json")
        else:
            absent.append({"path": "results/paper/run/finalization/test_family_comparisons.json", "expected_sha256": "required", "owner": "paper_release"})

    elif pkg == "g3d":
        unnecessary.extend(["Sports/Toys weights", "late checkpoints", "K4"])
        freeze_doc = json.loads((paper_root / "run/freeze.json").read_text(encoding="utf-8")) if (paper_root / "run/freeze.json").is_file() else {}
        ff = freeze_doc.get("files", {})
        for seed in NON_HARMFUL_GATE_SEEDS:
            for prefix in ("early_sd", "id"):
                crel = f"beauty/jobs/{prefix}_{seed}/completed.json"
                cp = src_root / crel
                if not cp.is_file():
                    absent.append({"path": crel, "expected_sha256": ff.get(crel, ""), "owner": "server_v3"})
                else:
                    rec = json.loads(cp.read_text(encoding="utf-8"))
                    wrel = f"beauty/jobs/{prefix}_{seed}/{rec['checkpoint']}"
                    wp = src_root / wrel
                    exp = rec["artifacts"].get(rec["checkpoint"], "")
                    if not wp.is_file():
                        absent.append({"path": wrel, "expected_sha256": exp, "owner": "server_v3"})
                    elif sha256_file(wp) != exp:
                        mismatched.append(wrel)
                    else:
                        present.append(wrel)
            drel = f"beauty/per_seed_s2/early_sd_{seed}/utility_both_labels.csv"
            exp_d = ff.get(drel, "")
            if not exp_d and (src_root / f"beauty/per_seed_s2/early_sd_{seed}/alignment_cache.json").is_file():
                exp_d = json.loads((src_root / f"beauty/per_seed_s2/early_sd_{seed}/alignment_cache.json").read_text(encoding="utf-8")).get("files", {}).get("utility_both_labels.csv", "")
            try:
                _, _, origin = _resolve_raw_delta_file(
                    src_root, paths["output_root"] / "g3d", deltas_root, seed, freeze_doc or None,
                )
            except FileNotFoundError:
                absent.append({"path": drel, "expected_sha256": exp_d, "owner": "server_v3_or_recover"})
            except (ValueError, KeyError, TypeError):
                mismatched.append(drel)
            else:
                present.append(f"{drel} ({origin})")

    elif pkg == "g3b":
        unnecessary.extend(["gate weights", "Train-meta deltas", "K4"])
        frozen = json.loads((paper_root / "run/freeze.json").read_text(encoding="utf-8"))["files"]
        for ds in datasets:
            for seed in JOINT_MISSINGNESS_SEEDS:
                for fam in JOINT_MISSINGNESS_MODELS:
                    job = f"{fam}_{seed}"
                    crel = f"{ds}/jobs/{job}/completed.json"
                    try:
                        rec = load_archived_job_record(src_root, ds, job, frozen)
                    except FileNotFoundError:
                        absent.append({"path": crel, "expected_sha256": frozen.get(crel, ""), "owner": "server_v3"})
                        continue
                    except (ValueError, KeyError):
                        mismatched.append(crel)
                        continue
                    wrel = f"{ds}/jobs/{job}/{rec['checkpoint']}"
                    wp = safe_path(src_root, wrel)
                    exp = rec["artifacts"][rec["checkpoint"]]
                    if not wp.is_file():
                        absent.append({"path": wrel, "expected_sha256": exp, "owner": "server_v3"})
                    elif sha256_file(wp) != exp:
                        mismatched.append(wrel)
                    else:
                        present.append(wrel)

    elif pkg == "figures":
        unnecessary.extend(["*.pt checkpoints", "CUDA", "data/raw/*"])
        for ds in DATASETS:
            rp = src_root / ds / "robustness.csv"
            if rp.is_file():
                present.append(f"{ds}/robustness.csv")
            else:
                absent.append({"path": f"{ds}/robustness.csv", "expected_sha256": "", "owner": "server_v3"})

    elif pkg == "g2":
        inv = inventory_sports_foundations(src_root)
        present.extend(inv["present_foundations"])
        for entry in inv["absent_foundations"]:
            absent.append({"path": entry["path"], "expected_sha256": entry["expected_sha256"], "owner": "server_v3"})
        mismatched.extend(inv["mismatched_foundations"])

    elif pkg == "g3c":
        unnecessary.extend(["Beauty/Toys weights", "gate weights"])
        for seed in (42, 43, 44):
            crel = f"sports/jobs/early_CBT_{seed}/completed.json"
            if (src_root / crel).is_file():
                present.append(crel)
            else:
                absent.append({"path": crel, "expected_sha256": "", "owner": "server_v3"})

    elif pkg == "k4":
        comp = inspect_joint_residual_comparability(diag_root)
        if comp["comparable"]:
            present.append(comp["historical_k4_path"])
        else:
            absent.append({"path": "runs/checkpoint2_20261106/beauty/jobs/K4/completed.json", "expected_sha256": "", "owner": "diagnostics_root"})

    ready = (len(absent) == 0 and len(mismatched) == 0)
    return {
        "package": pkg,
        "status": "READY" if ready else "INCOMPLETE",
        "training": False,
        "inference": False,
        "present_count": len(present),
        "absent": absent,
        "mismatched": mismatched,
        "intentionally_unnecessary": unnecessary,
    }


def audit_camera_ready(cfg: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    """Read-only CPU audit of camera_ready outputs."""
    out = paths["output_root"]
    status_rows = collect_status_matrix(out, cfg)
    checks: dict[str, Any] = {}
    if (out / "temporal_audit/temporal_audit.json").is_file():
        temporal_audit_summary = json.loads((out / "temporal_audit/temporal_audit.json").read_text(encoding="utf-8"))
        checks["temporal_audit"] = {"datasets": len(temporal_audit_summary["datasets"]), "sentence_present": bool(temporal_audit_summary.get("manuscript_sentence"))}
    if (out / "g3a/marginal_effects_summary.json").is_file():
        marginal_effects_summary = json.loads((out / "g3a/marginal_effects_summary.json").read_text(encoding="utf-8"))
        checks["g3a"] = {"intervals": marginal_effects_summary["interval_rows"], "excludes_zero": marginal_effects_summary["excludes_zero_count"], "parity": marginal_effects_summary["source_composition_parity_verified"]}
    if (out / "corrected_p/test_family_comparisons_corrected.json").is_file():
        bootstrap_correction_summary = json.loads((out / "corrected_p/test_family_comparisons_corrected.json").read_text(encoding="utf-8"))
        checks["corrected_p"] = {"family": len(bootstrap_correction_summary["rows"]), "max_holm_p_star": bootstrap_correction_summary["max_holm_p_star"], "provenance_mode": bootstrap_correction_summary["provenance_mode"]}
    # Audit the three CPU analyses only. GPU readiness is tracked separately.
    tables = {
        "temporal_audit": ("temporal_audit.csv", 3),
        "g3a": ("marginal_effects_ci.csv", 36),
        "corrected_p": ("test_family_comparisons_corrected.csv", 10),
    }
    for key, (name, _) in tables.items():
        table = out / key / name
        if key in checks:
            checks[key]["rows"] = len(table.read_text(encoding="utf-8-sig").splitlines()) - 1 if table.is_file() else 0
    passed = (
        all(checks.get(key, {}).get("rows") == rows for key, (_, rows) in tables.items())
        and {row["dataset"] for row in temporal_audit_summary["datasets"]} == set(DATASETS)
        and checks["temporal_audit"]["sentence_present"]
        and checks["g3a"]["intervals"] == 36 and checks["g3a"]["parity"] is True
        and checks["corrected_p"]["family"] == 10
        and 0 < checks["corrected_p"]["max_holm_p_star"] <= 1
    )
    return {
        "status": "PASS" if passed else "INCOMPLETE",
        "scope": "CPU analyses only; see packages for GPU completion",
        "training": False,
        "inference": False,
        "checks": checks,
        "packages": status_rows,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TAIMMA 2027 Camera-Ready Experiment Runner")
    parser.add_argument(
        "--stage",
        choices=(
            "plan", "preflight", "analyze", "prepare", "encode-titles",
            "recover-train-meta-deltas", "lock", "fit", "freeze",
            "release-test", "audit", "report", "verify-export",
        ),
        default="plan",
    )
    parser.add_argument("--package", choices=(*ALL_PACKAGES, "all"), default="all")
    parser.add_argument("--datasets", nargs="+", choices=("beauty", "sports", "toys"), default=["beauty", "sports", "toys"])
    parser.add_argument("--config", default="configs/experiments/camera_ready_20261212.yaml")
    parser.add_argument("--source-root")
    parser.add_argument("--paper-root")
    parser.add_argument("--raw-root")
    parser.add_argument("--metadata-root")
    parser.add_argument("--diagnostics-root")
    parser.add_argument("--deltas-root")
    parser.add_argument("--output")
    parser.add_argument("--export-dir")
    parser.add_argument("--freeze-tag")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--execute-inference", action="store_true")
    parser.add_argument("--execute-title-encoding", action="store_true")
    parser.add_argument("--allow-full-reencode", action="store_true")
    parser.add_argument("--recover-train-meta-deltas", action="store_true")
    parser.add_argument("--allow-cpu-smoke", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_camera_ready_config(args.config)
    paths = resolve_runtime_paths(
        PROJECT_ROOT,
        cfg,
        {
            "raw_root": args.raw_root,
            "metadata_root": args.metadata_root,
            "source_run_root": args.source_root,
            "paper_release_root": args.paper_root,
            "diagnostics_root": args.diagnostics_root,
            "output_root": args.output,
            "export_root": args.export_dir,
        },
    )
    packages = list(DEFAULT_PACKAGES) if args.package == "all" else [args.package]
    out_root = paths["output_root"]

    if args.stage == "plan":
        print(json.dumps(build_plan(cfg, paths, packages, args.datasets), indent=2, ensure_ascii=False))
        return 0

    if args.stage == "preflight":
        d_root = Path(args.deltas_root).resolve() if args.deltas_root else None
        results = [preflight_package(pkg, cfg, paths, args.datasets, d_root) for pkg in packages]
        all_ready = all(r["status"] == "READY" for r in results)
        print(json.dumps({"status": "READY" if all_ready else "INCOMPLETE", "results": results}, indent=2, ensure_ascii=False))
        return 0 if all_ready else 2

    if args.stage == "analyze":
        res: dict[str, Any] = {}
        for pkg in packages:
            if pkg == "temporal-audit":
                res[pkg] = run_temporal_audit(paths["raw_root"], paths["metadata_root"], out_root / "temporal_audit", tuple(args.datasets))
            elif pkg == "g3a":
                res[pkg] = run_marginal_effects(
                    paths["source_run_root"], paths["paper_release_root"], paths["metadata_root"],
                    out_root / "g3a", reps=int(cfg["statistics"]["bootstrap_reps"]), bootstrap_seed=int(cfg["statistics"]["bootstrap_seed"]),
                )
            elif pkg == "corrected-p":
                res[pkg] = run_bootstrap_pvalue_correction(
                    paths["paper_release_root"], paths["source_run_root"], paths["metadata_root"],
                    out_root / "corrected_p", B=int(cfg["statistics"]["bootstrap_reps"]),
                    bootstrap_seed=int(cfg["statistics"]["bootstrap_seed"]), alpha=float(cfg["statistics"]["holm_alpha"]),
                )
            else:
                raise ValueError(f"--stage analyze does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "prepare":
        res = {}
        for pkg in packages:
            if pkg == "g1":
                res[pkg] = [prepare_global_temporal_dataset(ds, paths["raw_root"], paths["metadata_root"], out_root / "g1") for ds in args.datasets]
            elif pkg == "g3d":
                d_root = Path(args.deltas_root).resolve() if args.deltas_root else None
                res[pkg] = prepare_non_harmful_gate_labels(paths["source_run_root"], paths["paper_release_root"], out_root / "g3d", deltas_root=d_root)
            elif pkg == "g3c":
                res[pkg] = prepare_sports_brand_permutations(paths["raw_root"], paths["metadata_root"], out_root / "g3c")
            else:
                raise ValueError(f"--stage prepare does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "encode-titles":
        if args.package != "g1":
            raise ValueError("--stage encode-titles applies only to --package g1")
        res = [
            encode_temporal_catalog_titles(
                ds, paths["raw_root"], paths["metadata_root"], out_root / "g1",
                execute_title_encoding=args.execute_title_encoding, allow_full_reencode=args.allow_full_reencode,
            )
            for ds in args.datasets
        ]
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "recover-train-meta-deltas":
        if args.package != "g3d":
            raise ValueError("--stage recover-train-meta-deltas applies only to --package g3d")
        res = recover_train_meta_deltas(
            paths["source_run_root"], paths["paper_release_root"], paths["raw_root"],
            paths["metadata_root"], out_root / "g3d", cfg,
            execute_inference=args.execute_inference, allow_cpu_smoke=args.allow_cpu_smoke,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "lock":
        res = {}
        for pkg in packages:
            if pkg == "g1":
                res[pkg] = [lock_global_temporal_protocol(ds, paths["raw_root"], out_root / "g1", cfg) for ds in args.datasets]
            elif pkg == "g3d":
                res[pkg] = lock_non_harmful_gate_protocol(paths["source_run_root"], paths["paper_release_root"], out_root / "g3d", cfg)
            else:
                raise ValueError(f"--stage lock does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "fit":
        res = {}
        for pkg in packages:
            if pkg == "g3b":
                raise RuntimeError("G3b has no fit stage; use --stage release-test --package g3b --execute-inference")
            if pkg == "g1":
                res[pkg] = [fit_global_temporal_models(PROJECT_ROOT, ds, paths["raw_root"], out_root / "g1", cfg, args.execute_training, args.allow_cpu_smoke) for ds in args.datasets]
            elif pkg == "g3d":
                res[pkg] = fit_non_harmful_gates(paths["source_run_root"], paths["raw_root"], paths["metadata_root"], out_root / "g3d", cfg, args.execute_training, args.allow_cpu_smoke)
            elif pkg == "g2":
                res[pkg] = prepare_and_fit_sports_comparison(paths["source_run_root"], paths["raw_root"], paths["metadata_root"], out_root / "g2", cfg, args.execute_training, args.allow_cpu_smoke)
            elif pkg == "g3c":
                res[pkg] = fit_sports_brand_shuffle_models(paths["raw_root"], paths["metadata_root"], out_root / "g3c", cfg, args.execute_training, args.allow_cpu_smoke)
            elif pkg == "k4":
                res[pkg] = fit_additional_joint_residual_models(paths["diagnostics_root"], paths["raw_root"], paths["metadata_root"], out_root / "k4", cfg, args.execute_training, args.allow_cpu_smoke)
            else:
                raise ValueError(f"--stage fit does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "freeze":
        if not args.freeze_tag:
            parser.error("--freeze-tag <existing-reviewed-tag> is required for --stage freeze")
        res = {}
        for pkg in packages:
            if pkg == "g1":
                res[pkg] = [freeze_global_temporal_experiment(PROJECT_ROOT, ds, out_root / "g1", args.freeze_tag, Path(cfg["_config_path"])) for ds in args.datasets]
            elif pkg == "g3d":
                res[pkg] = freeze_non_harmful_gating(PROJECT_ROOT, out_root / "g3d", args.freeze_tag, Path(cfg["_config_path"]))
            elif pkg == "g2":
                res[pkg] = freeze_sports_comparison(PROJECT_ROOT, out_root / "g2", args.freeze_tag, Path(cfg["_config_path"]))
            elif pkg == "g3c":
                res[pkg] = freeze_sports_brand_shuffling(PROJECT_ROOT, out_root / "g3c", args.freeze_tag, Path(cfg["_config_path"]))
            elif pkg == "k4":
                res[pkg] = freeze_joint_residual_training(PROJECT_ROOT, out_root / "k4", args.freeze_tag, Path(cfg["_config_path"]))
            else:
                raise ValueError(f"--stage freeze does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "release-test":
        res = {}
        for pkg in packages:
            if pkg == "g1":
                res[pkg] = [release_global_temporal_test(PROJECT_ROOT, ds, paths["raw_root"], out_root / "g1", cfg, args.execute_inference, args.allow_cpu_smoke) for ds in args.datasets]
            elif pkg == "g3d":
                res[pkg] = release_non_harmful_gate_test(PROJECT_ROOT, paths["source_run_root"], paths["paper_release_root"], paths["raw_root"], paths["metadata_root"], out_root / "g3d", cfg, args.execute_inference, args.allow_cpu_smoke)
            elif pkg == "g3b":
                res[pkg] = [run_joint_metadata_missingness(paths["source_run_root"], paths["raw_root"], paths["metadata_root"], out_root / "g3b", ds, cfg, args.execute_inference, args.allow_cpu_smoke, paper_root=paths["paper_release_root"]) for ds in args.datasets]
            elif pkg == "g2":
                res[pkg] = release_sports_comparison_test(PROJECT_ROOT, paths["raw_root"], paths["metadata_root"], out_root / "g2", cfg, args.execute_inference, args.allow_cpu_smoke)
            elif pkg == "g3c":
                res[pkg] = release_sports_brand_shuffle_test(PROJECT_ROOT, paths["source_run_root"], paths["paper_release_root"], paths["raw_root"], paths["metadata_root"], out_root / "g3c", cfg, args.execute_inference, args.allow_cpu_smoke)
            elif pkg == "k4":
                res[pkg] = release_joint_residual_test(PROJECT_ROOT, paths["raw_root"], paths["metadata_root"], out_root / "k4", cfg, args.execute_inference, args.allow_cpu_smoke)
            else:
                raise ValueError(f"--stage release-test does not apply to package '{pkg}'")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "audit":
        out_doc = audit_camera_ready(cfg, paths)
        print(json.dumps(out_doc, indent=2, ensure_ascii=False))
        return 0 if out_doc["status"] == "PASS" else 2

    if args.stage == "report":
        out_doc = generate_reports_and_export(PROJECT_ROOT, cfg, paths["source_run_root"], paths["paper_release_root"], out_root, paths["export_root"])
        print(json.dumps(out_doc, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "verify-export":
        out_doc = verify_camera_ready_export(paths["export_root"] / "release_v1_1_0_rc", paths["paper_release_root"])
        print(json.dumps(out_doc, indent=2, ensure_ascii=False))
        return 0

    return 0
