"""Tests for G3d non-harmful gate labels, column order, monotonicity, and gate signature."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taimma.experiments.camera_ready.non_harmful_gating import (
    NON_HARMFUL_GATE_SEEDS,
    _gate_signature,
    make_non_harmful_labels,
    prepare_non_harmful_gate_labels,
)


def test_make_non_harmful_labels_strict_boundaries():
    eps = 0.25
    deltas = np.array([-0.5, -0.25, -0.249999, 0.0, 0.25, 0.250001], dtype=np.float64)
    y = make_non_harmful_labels(deltas, eps)
    # Equality at -epsilon must be 0.0; strictly above -epsilon must be 1.0.
    assert np.array_equal(y, np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))

    # epsilon = 0 coincides with y_old = 1[delta > 0]
    y_zero = make_non_harmful_labels(deltas, 0.0)
    assert np.array_equal(y_zero, (deltas > 0.0).astype(float))

    with pytest.raises(ValueError):
        make_non_harmful_labels(deltas, -0.1)
    with pytest.raises(ValueError):
        make_non_harmful_labels(np.array([0.1, np.nan]), 0.1)


def test_prepare_non_harmful_gate_labels_column_order_and_signature(tmp_path: Path):
    src = tmp_path / "src"
    paper = tmp_path / "paper"
    pkg = tmp_path / "pkg"
    (src / "beauty/selected_s2").mkdir(parents=True)
    (src / "finalization").mkdir(parents=True)
    (paper / "run").mkdir(parents=True)

    eps = {"category": 0.3, "brand": 0.5, "title": 0.2}
    (src / "beauty/selected_s2/status.json").write_text(json.dumps({"label_choice": "CE", "decision": "GO"}), encoding="utf-8")
    (src / "beauty/selected_s2/e0_e1_CE.json").write_text(json.dumps({
        "qualifying_sources": ["category", "brand", "title"],
        "sources": {s: {"stability": {"epsilon": eps[s], "stability_regime": "contextual"}} for s in ("category", "brand", "title")},
    }), encoding="utf-8")

    pos_rows = []
    for seed in NON_HARMFUL_GATE_SEEDS:
        sdir = src / f"beauty/per_seed_s2/early_sd_{seed}"
        sdir.mkdir(parents=True)
        # Note stored labels.csv header order: user_idx,brand,category,title (different from SOURCES order!)
        deltas_by_src = {
            "category": np.array([-0.3, -0.1, 0.3, 0.5], dtype=np.float64),
            "brand": np.array([-0.5, 0.0, 0.5, 0.8], dtype=np.float64),
            "title": np.array([-0.2, 0.1, 0.2, 0.4], dtype=np.float64),
        }
        old_lbl = pd.DataFrame({
            "user_idx": [0, 1, 2, 3],
            "brand": (deltas_by_src["brand"] > eps["brand"]).astype(float),
            "category": (deltas_by_src["category"] > eps["category"]).astype(float),
            "title": (deltas_by_src["title"] > eps["title"]).astype(float),
        })
        old_lbl.to_csv(sdir / "labels.csv", index=False, lineterminator="\n")

        raw_rows = []
        for u in range(4):
            for s in ("category", "brand", "title"):
                raw_rows.append({"user_idx": u, "source_name": s, "delta_ce": float(deltas_by_src[s][u])})
        pd.DataFrame(raw_rows).to_csv(sdir / "utility_both_labels.csv", index=False, lineterminator="\n")
        for s in ("category", "brand", "title"):
            cnt = int((deltas_by_src[s] > eps[s]).sum())
            pos_rows.append({"seed": seed, "source": s, "contexts": 4, "positive_count": cnt, "positive_fraction": cnt / 4.0})

    pd.DataFrame(pos_rows).to_csv(src / "finalization/positive_labels.csv", index=False, lineterminator="\n")
    man = prepare_non_harmful_gate_labels(src, paper, pkg)
    assert man["label_rule"] == "non_harmful_gt_neg_epsilon"
    summary_df = pd.read_csv(pkg / "beauty/labels_by_seed_source.csv")
    assert len(summary_df) == 15
    assert (summary_df["changed_1_to_0_count"] == 0).all()
    assert (summary_df["equality_at_neg_epsilon_count"] == 1).all()

    # Gate signature changes when rule changes even if all else is identical.
    lock_a = {
        "label_rule": "non_harmful_gt_neg_epsilon",
        "inequality": "delta_ce > -epsilon_m",
        "epsilons": eps,
        "label_hashes_by_seed": man["label_hashes_by_seed"],
        "s1_and_id_hashes": {"42": {"early_sd": "a", "id": "b"}},
        "feature_hashes": {"42": {"train_meta": "c", "val": "d"}},
        "feature_columns": ["feat_log_len"],
        "gate_hyperparameters": {"tau": 1.0},
        "training": {"lr": 0.001},
    }
    lock_b = {**lock_a, "label_rule": "original_gt_pos_epsilon", "inequality": "delta_ce > +epsilon_m"}
    assert _gate_signature(lock_a, 42) != _gate_signature(lock_b, 42)
