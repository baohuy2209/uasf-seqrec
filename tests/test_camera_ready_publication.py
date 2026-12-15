"""Tests for LNCS figures, §7.6 / appendix generation, Zenodo v1.1.0 RC export, and leak/tamper rejection."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from taimma.experiments.camera_ready.common import SOURCES, load_camera_ready_config, sha256_bytes
from taimma.experiments.camera_ready.figures_and_export import generate_reports_and_export, verify_camera_ready_export


def test_figures_export_and_leak_tamper_checks(tmp_path: Path):
    cfg = load_camera_ready_config()
    paper_root = tmp_path / "paper"
    paper_root.mkdir()
    (paper_root / "release_manifest.json").write_text('{"version": "1.0.0"}', encoding="utf-8")

    src_root = tmp_path / "src_run"
    for ds in ("beauty", "sports", "toys"):
        (src_root / ds).mkdir(parents=True)
        rob_rows = [
            {"seed": s, "model": m, "source": src, "missing_rate": r, "ndcg_10": 0.05 - 0.01 * r + 0.001 * (s - 42)}
            for s in (42, 43, 44) for m in ("early_CBT", "early_sd") for src in SOURCES for r in (0.0, 0.2, 0.4, 0.6, 0.8)
        ]
        pd.DataFrame(rob_rows).to_csv(src_root / ds / "robustness.csv", index=False, lineterminator="\n")

    out_root = tmp_path / "out_cr"
    (out_root / "temporal_audit").mkdir(parents=True)
    (out_root / "g3a").mkdir(parents=True)
    (out_root / "corrected_p").mkdir(parents=True)

    (out_root / "temporal_audit/temporal_audit.csv").write_text("dataset,strictly_later_count\nbeauty,10\n", encoding="utf-8")
    (out_root / "temporal_audit/temporal_audit.json").write_text(json.dumps({
        "manuscript_sentence": "Synthetic test audit sentence.",
        "datasets": [{"dataset": "beauty", "users_test_queries": 100, "train_base_items": 50, "earlier_count": 80, "equal_count": 2, "strictly_later_count": 10, "strictly_later_pct_all": 10.0, "oov_count": 8}],
    }), encoding="utf-8")

    marginal_effect_rows = [
        {"dataset": ds, "mechanism": mech, "source": src, "effect": eff, "estimate": 0.002, "seed_sd": 0.0005, "ci_lower": 0.001, "ci_upper": 0.003, "ci_status": "strictly_positive"}
        for ds in ("beauty", "sports", "toys") for mech in ("early", "late") for src in SOURCES for eff in ("stand_alone", "conditional")
    ]
    pd.DataFrame(marginal_effect_rows).to_csv(out_root / "g3a/marginal_effects_ci.csv", index=False, lineterminator="\n")
    pd.DataFrame(marginal_effect_rows[:3]).to_csv(out_root / "g3a/marginal_effects_by_seed.csv", index=False, lineterminator="\n")
    (out_root / "g3a/marginal_effects_summary.json").write_text(json.dumps({
        "excludes_zero_count": 36, "strictly_positive_count": 36, "strictly_negative_count": 0,
    }), encoding="utf-8")

    pd.DataFrame([{"baseline": "all_fixed", "mean_diff": -0.003, "exceedance_count_b": 0, "p_star": 1/1001, "holm_p_star": 10/1001, "decision_at_0_05": "reject_null"}]).to_csv(
        out_root / "corrected_p/test_family_comparisons_corrected.csv", index=False, lineterminator="\n"
    )
    (out_root / "corrected_p/test_family_comparisons_corrected.json").write_text(json.dumps({
        "max_holm_p_star": 10 / 1001, "all_significant_at_0_05": True,
    }), encoding="utf-8")

    exp_root = tmp_path / "export"
    res = generate_reports_and_export(tmp_path, cfg, src_root, paper_root, out_root, exp_root)
    assert 4.30 <= res["fig1"]["pdf_width_in"] <= 5.05
    assert res["fig1"]["min_font_pt"] >= 7.0
    assert 4.30 <= res["fig2"]["pdf_width_in"] <= 5.05
    assert res["fig2"]["min_font_pt"] >= 7.0

    rc_dir = Path(res["rc_dir"])
    v = verify_camera_ready_export(rc_dir, paper_root)
    assert v["status"] == "PASS"
    assert v["doi_status"] == "PENDING_DEPOSITION"

    # Deliberate tamper must fail verification.
    (rc_dir / "status_matrix.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_camera_ready_export(rc_dir, paper_root)
