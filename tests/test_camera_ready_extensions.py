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
    # A real server may have the entire archive. Test absence on an isolated empty source.
    empty = inventory_sports_foundations(tmp_path / "empty_source")
    assert empty["all_9_present_and_verified"] is False
    assert len(empty["absent_foundations"]) == 9
    assert inv["all_9_present_and_verified"] == (len(inv["present_foundations"]) == 9)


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


@pytest.mark.parametrize("regime,expected", [
    ("contextual", "contextual"), ("soft_supervision", "averaged"), ("group_level", "group"),
])
def test_sports_diagnostics_match_reference_protocol(monkeypatch, regime: str, expected: str) -> None:
    import numpy as np
    import pandas as pd
    from taimma.evaluation import e0_e1_protocol as protocol
    from taimma.experiments.camera_ready.sports_uasf_comparison import _sports_source_diagnostics

    users = np.arange(60)
    delta = np.where(users % 2 == 0, 1., -1.)
    utilities = pd.DataFrame({"user_idx": np.tile(users, 2), "reference_seed": np.repeat([42, 43], len(users)),
                              "delta_ce": np.r_[delta, delta + 0.2]})
    features = pd.DataFrame({"user_idx": users, "feat_a": delta, "feat_log_len": np.log(2 + users),
                             "group_idx": users % 3}).iloc[::-1]
    original = protocol.evaluate_e1_predictability

    def check_e1(**kw):
        assert kw["evaluated_regime"] == expected
        np.testing.assert_allclose(kw["context_features"][:, 0], np.log(2 + users))
        np.testing.assert_allclose(kw["utility_deltas"], delta if regime == "contextual" else delta + 0.1)
        np.testing.assert_array_equal(kw["group_indices"], users % 3)
        return original(**kw)

    monkeypatch.setattr(protocol, "evaluate_e1_predictability", check_e1)
    monkeypatch.setattr(protocol, "compute_noise_threshold_and_stability",
                        lambda *a, **kw: protocol.LabelStabilityResult("title", 0.2, 0.4, 0.01, regime))
    _, e0, e1 = _sports_source_diagnostics("title", utilities, features, "delta_ce", 10, 42)
    assert e0.e0_passed and e1.evaluated_regime == expected
    with pytest.raises(ValueError, match="Incomplete paired"):
        _sports_source_diagnostics("title", utilities.iloc[1:], features, "delta_ce", 10, 42)


def test_sports_checkpoint_only_adoption_and_mismatch_guards(tmp_path, monkeypatch):
    import numpy as np
    from dataclasses import asdict
    from taimma.training.checkpoint2_trainer import ModelSpec
    from taimma.data.split import SequenceSample
    from taimma.experiments.camera_ready import sports_uasf_comparison as sports
    from taimma.experiments.camera_ready.common import canonical_digest, sha256_file
    from taimma.experiments.checkpoint2_protocol import context_signature

    spec = ModelSpec("early", 42)
    source = tmp_path / "old"
    weight = source / "sports/jobs/early_CBT_42/attempt_001/checkpoint.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fixture checkpoint")
    samples = [SequenceSample(0, [1, 2], 3, 2)]
    rec = dict(spec=asdict(spec), checkpoint="attempt_001/checkpoint.pt",
               artifacts={"attempt_001/checkpoint.pt": sha256_file(weight)},
               val_ndcg_10=0.1, best_epoch=1)
    protocol = source / "sports/protocol.lock.json"
    protocol.write_text(json.dumps({"data": {"train_base_sha256": context_signature(samples),
                                            "val_sha256": context_signature(samples)}}))
    frozen = tmp_path / "freeze.json"
    frozen.write_text(json.dumps({"files": {"sports/protocol.lock.json": sha256_file(protocol)}}))
    monkeypatch.setattr(sports, "resolve_project_path", lambda _: frozen)
    monkeypatch.setattr(sports, "load_archived_job_record", lambda *a: rec)
    cfg = {"training": {"epochs": 100, "patience": 20, "batch_size": 256}}
    def adopt(out):
        return sports._fit_or_adopt_job(source, out, "early_CBT_42", spec, samples, samples,
                                       3, {}, {}, cfg, "cpu")
    done = adopt(tmp_path / "new")
    assert done["adopted_from"] == str(weight.parent.parent)
    assert done["checkpoint_sha256"] == sha256_file(weight)
    assert not (weight.parent.parent / "completed.json").exists()
    rec["spec"] = {**asdict(spec), "source_dropout": 0.2}
    with pytest.raises(ValueError, match="spec mismatch"):
        adopt(tmp_path / "wrong")
    rec["spec"] = asdict(spec)
    weight.write_bytes(b"wrong weight")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        adopt(tmp_path / "wrong_weight")
