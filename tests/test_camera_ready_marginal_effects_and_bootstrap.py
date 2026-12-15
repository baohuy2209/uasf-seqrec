"""Tests for G3a 36 paired-user intervals and corrected finite-bootstrap Holm p-values."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taimma.experiments.camera_ready.common import (
    SOURCES,
    SUBSETS,
    classify_ci_against_zero,
    corrected_finite_bootstrap_holm,
    paired_user_bootstrap,
    sha256_bytes,
    sha256_file,
)
from taimma.experiments.camera_ready.bootstrap_pvalue_correction import run_bootstrap_pvalue_correction
from taimma.experiments.camera_ready.marginal_effects import run_marginal_effects
from taimma.experiments.memo0711_final import paired_difference


def test_paired_user_bootstrap_parity_and_zero_touching():
    rng = np.random.default_rng(7)
    left, right = {}, {}
    for seed in (42, 43, 44):
        ranks_a = rng.integers(1, 15, size=25)
        ranks_b = rng.integers(1, 15, size=25)
        targets = np.arange(1, 26)
        left[seed] = pd.DataFrame({
            "user_idx": np.arange(25),
            "target_idx": targets,
            "rank": ranks_a,
            "ndcg@10": [1.0 / math.log2(r + 1) if r <= 10 else 0.0 for r in ranks_a],
        })
        right[seed] = pd.DataFrame({
            "user_idx": np.arange(25),
            "target_idx": targets,
            "rank": ranks_b,
            "ndcg@10": [1.0 / math.log2(r + 1) if r <= 10 else 0.0 for r in ranks_b],
        })

    ours = paired_user_bootstrap(left, right, reps=1000, seed=42)
    orig = paired_difference(left, right, reps=1000)
    assert math.isclose(ours["estimate"], orig["difference"], abs_tol=1e-14)
    assert math.isclose(ours["ci_lower"], orig["ci_lower"], abs_tol=1e-14)
    assert math.isclose(ours["ci_upper"], orig["ci_upper"], abs_tol=1e-14)

    # Constant positive effect: SD across seeds is 0, CI equals constant.
    const_left = {s: pd.DataFrame({"user_idx": [0, 1], "target_idx": [1, 2], "ndcg@10": [0.5, 0.5]}) for s in (42, 43, 44)}
    const_right = {s: pd.DataFrame({"user_idx": [0, 1], "target_idx": [1, 2], "ndcg@10": [0.2, 0.2]}) for s in (42, 43, 44)}
    c_res = paired_user_bootstrap(const_left, const_right, reps=200, seed=42)
    assert math.isclose(c_res["estimate"], 0.3, abs_tol=1e-12)
    assert c_res["seed_sd"] == 0.0
    assert c_res["ci_status"] == "strictly_positive"

    # Zero-touching intervals include zero.
    assert classify_ci_against_zero(0.0, 0.05) == "includes_zero"
    assert classify_ci_against_zero(-0.05, 0.0) == "includes_zero"
    assert classify_ci_against_zero(1e-9, 0.05) == "strictly_positive"
    assert classify_ci_against_zero(-0.05, -1e-9) == "strictly_negative"


def test_corrected_holm_edges_and_replay(tmp_path: Path):
    res = corrected_finite_bootstrap_holm([0, 1, 1000, 1], 1000, ["m0", "m1", "mB", "m1_tie"])
    assert math.isclose(res["p_star"][0], 1.0 / 1001.0, abs_tol=1e-12)
    assert math.isclose(res["p_star"][1], 2.0 / 1001.0, abs_tol=1e-12)
    assert math.isclose(res["p_star"][2], 1.0, abs_tol=1e-12)
    # Holm monotonicity: m0 (rank 0, *4) = 4/1001; m1 (rank 1, *3) = 6/1001; m1_tie (rank 2, *2) -> max(6/1001, 4/1001) = 6/1001
    assert math.isclose(res["holm_p_star"][0], 4.0 / 1001.0, abs_tol=1e-12)
    assert math.isclose(res["holm_p_star"][1], 6.0 / 1001.0, abs_tol=1e-12)
    assert math.isclose(res["holm_p_star"][3], 6.0 / 1001.0, abs_tol=1e-12)
    assert math.isclose(res["holm_p_star"][2], 1.0, abs_tol=1e-12)

    # Synthetic paper release reconstruction test
    paper = tmp_path / "paper"
    (paper / "run/finalization").mkdir(parents=True)
    fam = [f"b{i}" for i in range(10)]
    comp = {
        "family": fam,
        "holm": {
            "results": [{"method_a": "UASF", "method_b": b, "mean_a": 0.05, "mean_b": 0.04, "mean_diff": 0.01, "p_value": 0.001 if i == 8 else 0.0} for i, b in enumerate(fam)],
            "p_values_adjusted": [0.001 if i == 8 else 0.0 for i in range(10)],
        },
    }
    comp_bytes = json.dumps(comp).encode("utf-8")
    rel_bytes = json.dumps({"outputs_sha256": {}}).encode("utf-8")
    (paper / "run/finalization/test_family_comparisons.json").write_bytes(comp_bytes)
    (paper / "run/finalization/release_complete.json").write_bytes(rel_bytes)
    (paper / "release_manifest.json").write_text(json.dumps({
        "files": {
            "run/finalization/test_family_comparisons.json": sha256_bytes(comp_bytes),
            "run/finalization/release_complete.json": sha256_bytes(rel_bytes),
        }
    }), encoding="utf-8")

    out = run_bootstrap_pvalue_correction(paper, tmp_path / "empty_src", tmp_path / "empty_meta", tmp_path / "out_cp")
    assert out["provenance_mode"] == "reconstructed_from_raw_p"
    assert math.isclose(out["max_holm_p_star"], 10.0 / 1001.0, abs_tol=1e-12)


def test_marginal_effects_layout_and_parity_check(tmp_path: Path):
    # Create synthetic 135-rank bundle and verify source_composition parity enforcement.
    src_root = tmp_path / "src_run"
    paper_root = tmp_path / "paper"
    meta_root = tmp_path / "meta"
    (paper_root / "run").mkdir(parents=True)
    (paper_root / "tables").mkdir(parents=True)

    freeze_files = {}
    comp_rows = []
    for ds in ("beauty", "sports", "toys"):
        (meta_root / ds).mkdir(parents=True)
        (meta_root / ds / "manifest.json").write_text('{"num_catalog_items": 10}', encoding="utf-8")
        for seed in (42, 43, 44):
            jobs = [("id", "ID", f"id_{seed}")] + [(m, sub, f"{m}_{sub}_{seed}") for m in ("early", "late") for sub in SUBSETS[1:]]
            for mech, sub, job in jobs:
                jdir = src_root / ds / "jobs" / job / "attempt_001"
                jdir.mkdir(parents=True)
                rank_val = 2 if sub in ("CBT", "B") else 4
                df = pd.DataFrame({
                    "user_idx": [0, 1],
                    "target_idx": [1, 0],
                    "rank": [rank_val, 11],
                    "ndcg@10": [1.0 / math.log2(rank_val + 1), 0.0],
                })
                r_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
                (jdir / "per_user_test.csv").write_bytes(r_bytes)
                r_sha = sha256_bytes(r_bytes)
                freeze_files[f"{ds}/jobs/{job}/attempt_001/per_user_test.csv"] = r_sha
                spec = {
                    "kind": "id" if sub == "ID" else mech,
                    "seed": seed,
                    "sources": [] if sub == "ID" else [s for s in SOURCES if s[0].upper() in sub],
                    "source_dropout": 0.0 if mech == "early" else 0.2,
                    "freeze_id": True,
                }
                c_bytes = json.dumps({"spec": spec, "control": None, "checkpoint": "attempt_001/checkpoint.pt", "artifacts": {"attempt_001/per_user_test.csv": r_sha}}).encode("utf-8")
                (src_root / ds / "jobs" / job / "completed.json").write_bytes(c_bytes)
                freeze_files[f"{ds}/jobs/{job}/completed.json"] = sha256_bytes(c_bytes)
        for mech in ("early", "late"):
            for sub in SUBSETS:
                rv = 2 if sub in ("CBT", "B") else 4
                comp_rows.append({"dataset": ds, "mechanism": mech, "subset": sub, "n_seeds": 3, "mean": 0.5 / math.log2(rv + 1), "sd": 0.0})

    f_bytes = json.dumps({"files": freeze_files}).encode("utf-8")
    c_bytes = pd.DataFrame(comp_rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
    (paper_root / "run/freeze.json").write_bytes(f_bytes)
    (paper_root / "tables/source_composition.csv").write_bytes(c_bytes)
    (paper_root / "release_manifest.json").write_text(json.dumps({
        "files": {"run/freeze.json": sha256_bytes(f_bytes), "tables/source_composition.csv": sha256_bytes(c_bytes)}
    }), encoding="utf-8")

    summary = run_marginal_effects(src_root, paper_root, meta_root, tmp_path / "g3a_out", reps=100, bootstrap_seed=42)
    assert summary["by_seed_rows"] == 108
    assert summary["interval_rows"] == 36
    assert summary["source_composition_parity_verified"] is True

    # Deliberately break source_composition parity -> must fail closed.
    comp_rows[0]["mean"] = 0.999
    bad_bytes = pd.DataFrame(comp_rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
    (paper_root / "tables/source_composition.csv").write_bytes(bad_bytes)
    (paper_root / "release_manifest.json").write_text(json.dumps({
        "files": {"run/freeze.json": sha256_bytes(f_bytes), "tables/source_composition.csv": sha256_bytes(bad_bytes)}
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Aggregate parity failure"):
        run_marginal_effects(src_root, paper_root, meta_root, tmp_path / "g3a_out_bad", reps=100, bootstrap_seed=42)
