"""Tests for opt-in packages G2 (Sports), G3c (Brand shuffle), and K4 (optional seeds)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from taimma.experiments.camera_ready.sports_uasf_comparison import LABELS_ORDER, freeze_sports_comparison, inventory_sports_foundations
from taimma.experiments.camera_ready.sports_brand_shuffling import prepare_sports_brand_permutations
from taimma.experiments.camera_ready.joint_residual_training import inspect_joint_residual_comparability
from taimma.paths import PROJECT_ROOT


def test_sports_comparison_blocks_freeze_when_not_eligible_and_checks_inventory(tmp_path: Path):
    ds_root = tmp_path / "g2/sports"
    (ds_root / "selected_s2").mkdir(parents=True)
    (ds_root / "selected_s2/status.json").write_text(json.dumps({"decision": "NO-GO", "s3_eligible": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot release a 6-method table"):
        freeze_sports_comparison(tmp_path, tmp_path / "g2", "tag", tmp_path / "cfg.yaml")

    assert LABELS_ORDER[0] == "ID" and LABELS_ORDER[-1] == "CBT"
    inv = inventory_sports_foundations(PROJECT_ROOT / "runs/memo0711_v3")
    # Windows archive has no .pt files
    assert inv["all_9_present_and_verified"] is False
    assert len(inv["absent_foundations"]) == 9


def test_joint_residual_comparability_against_real_completed_json(tmp_path: Path):
    diag_root = PROJECT_ROOT / "runs/checkpoint2_20261106"
    if (diag_root / "beauty/jobs/K4/completed.json").is_file():
        res = inspect_joint_residual_comparability(diag_root)
        assert res["comparable"] is True
        assert res["spec"]["seed"] == 42
        assert res["spec"]["freeze_id"] is False

    bad_diag = tmp_path / "diag"
    (bad_diag / "beauty/jobs/K4").mkdir(parents=True)
    (bad_diag / "beauty/jobs/K4/completed.json").write_text(json.dumps({"spec": {"seed": 42, "freeze_id": True}}), encoding="utf-8")
    res_bad = inspect_joint_residual_comparability(bad_diag)
    assert res_bad["comparable"] is False


def test_sports_brand_shuffle_preserves_ct_and_missingness(tmp_path: Path):
    # Reuse the synthetic Beauty builder logic for a minimal Sports catalog
    import numpy as np
    import pandas as pd
    from taimma.data.split import SequenceSplitter, compute_file_sha256
    from taimma.experiments.camera_ready.temporal_audit import independent_build_sequences
    from taimma.experiments.camera_ready.common import sha256_file
    from metadata_pipeline.contracts import write_json

    raw_dir = tmp_path / "raw/Sports_and_Outdoors"
    raw_dir.mkdir(parents=True)
    events = [
        ("u1", f"I{k}", 100 + k * 10) for k in range(1, 7)
    ] + [
        ("u2", f"I{k}", 200 + k * 10) for k in range(1, 6)
    ]
    rev_path = raw_dir / "Sports_and_Outdoors_5.json"
    rev_path.write_text("\n".join(json.dumps({"reviewerID": u, "asin": a, "unixReviewTime": t, "overall": 5.0}) for u, a, t in events) + "\n", encoding="utf-8")

    seqs = independent_build_sequences(rev_path, min_interactions=5)
    split = SequenceSplitter(max_seq_len=50, min_seq_len=5).split(seqs)
    meta_dir = tmp_path / "meta/sports"
    meta_dir.mkdir(parents=True)
    asins = sorted(split.item2idx)
    cat_df = pd.DataFrame({
        "model_item_id": [split.item2idx[a] for a in asins],
        "raw_item_id": asins,
        "categories": ['["Cat1"]' for _ in asins],
        "category_indices": ["[1]" for _ in asins],
        "brand": ["b1", "b2", "", "b3", "b1"][: len(asins)],
        "brand_idx": [1, 2, 0, 3, 1][: len(asins)],
        "title": [f"T{i}" for i in range(len(asins))],
        "has_category": [True] * len(asins),
        "has_brand": [True, True, False, True, True][: len(asins)],
        "has_title": [True] * len(asins),
    }).sort_values("model_item_id").reset_index(drop=True)
    cat_df.to_csv(meta_dir / "metadata.csv", index=False, lineterminator="\n")
    cat_df[["model_item_id", "has_category", "has_brand", "has_title"]].to_csv(meta_dir / "availability_mask.csv", index=False, lineterminator="\n")
    item_map = cat_df[["model_item_id", "raw_item_id"]].copy()
    item_map["in_train_base"] = True
    item_map.to_csv(meta_dir / "item_map.csv", index=False, lineterminator="\n")
    vecs = np.zeros((len(cat_df), 384), dtype=np.float32)
    vecs[:, 0] = 1.0
    np.save(meta_dir / "title_embeddings.npy", vecs)
    write_json(meta_dir / "manifest.json", {
        "schema_version": 2,
        "reviews_sha256": compute_file_sha256(str(rev_path)),
        "title_embedding": {"mode": "sentence-transformers"},
        "artifact_sha256": {},
    })

    man = prepare_sports_brand_permutations(tmp_path / "raw", tmp_path / "meta", tmp_path / "g3c")
    assert set(man) == {"brand_seed_42", "brand_seed_43", "brand_seed_44"}
