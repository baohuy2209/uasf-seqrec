"""Tests for T01 temporal audit and G1 three-window global split + metadata rebuild."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taimma.data.ingestion import InteractionSequence
from taimma.experiments.camera_ready.global_temporal_split import build_global_temporal_split, prepare_global_temporal_dataset
from taimma.experiments.camera_ready.temporal_audit import audit_dataset_temporal, independent_build_sequences
from taimma.paths import PROJECT_ROOT
from metadata_pipeline.contracts import write_json


def _write_synthetic_raw_and_meta(root: Path) -> tuple[Path, Path, Path]:
    raw_dir = root / "raw/Beauty"
    raw_dir.mkdir(parents=True)
    # 4 users with consecutive duplicate, same-timestamp ASIN tie, OOV, late item, empty history, truncation
    events = [
        # u1: 6 raw events -> 5 after consecutive repeat removal; I2 appears in train-base at ts=400
        ("u1", "I1", 100), ("u1", "I1", 150), ("u1", "I2", 200), ("u1", "I3", 300), ("u1", "I4", 500), ("u1", "I5", 700),
        # u2: 5 events, test target is I9 (absent from train-base -> OOV in original split); val/test timestamps high
        ("u2", "I2", 120), ("u2", "I1", 250), ("u2", "I3", 600), ("u2", "I6", 800), ("u2", "I9", 950),
        # u3: 5 events; test target I4 has min train-base ts=500 (from u1) vs query ts=450 -> strictly later in T01!
        ("u3", "I1", 110), ("u3", "I3", 220), ("u3", "I2", 330), ("u3", "I4", 440), ("u3", "I4", 450),
        # u4: 5 events all late (>t90), exercises empty history in G1 Test window and same-day tie (ts=960)
        ("u4", "I7", 960), ("u4", "I6", 960), ("u4", "I8", 970), ("u4", "I1", 980), ("u4", "I2", 990),
    ]
    # Note u3 had consecutive I4 at 440 and 450 -> consecutive duplicate removed -> only 4 items -> add I5 at 105
    events.append(("u3", "I5", 105))
    rev_path = raw_dir / "Beauty_5.json"
    rev_path.write_text(
        "\n".join(json.dumps({"reviewerID": u, "asin": a, "unixReviewTime": t, "overall": 5.0}) for u, a, t in events) + "\n",
        encoding="utf-8",
    )
    from taimma.data.split import compute_file_sha256
    rev_sha = compute_file_sha256(str(rev_path))

    # Build minimal valid original schema-v2 metadata for Beauty
    meta_root = root / "meta/beauty"
    meta_root.mkdir(parents=True)
    seqs = independent_build_sequences(rev_path, min_interactions=5)
    from taimma.data.split import SequenceSplitter
    split = SequenceSplitter(max_seq_len=50, min_seq_len=5).split(seqs)
    all_asins = sorted({a for s in seqs for a in s.items})

    cohort_rows = []
    for a in all_asins:
        cohort_rows.append({
            "model_item_id": split.item2idx.get(a, 0),
            "raw_item_id": a,
            "in_train_base": a in split.item2idx,
            "categories": json.dumps(["CatA"]),
            "brand": f"brand_{a}",
            "title": "null" if a == "I1" else ("" if a == "I2" else f"Title {a}"),
            "has_category": True,
            "has_brand": True,
            "has_title": a != "I2",
        })
    cohort_df = pd.DataFrame(cohort_rows)
    cat_df = cohort_df[cohort_df["in_train_base"]].sort_values("model_item_id").reset_index(drop=True)
    cat_df["category_indices"] = "[1]"
    cat_df["brand_idx"] = np.arange(1, len(cat_df) + 1)
    cat_df.drop(columns=["in_train_base"]).to_csv(meta_root / "metadata.csv", index=False, lineterminator="\n")
    cohort_df.to_csv(meta_root / "cohort_metadata.csv", index=False, lineterminator="\n")
    cohort_df[["model_item_id", "raw_item_id", "in_train_base"]].to_csv(meta_root / "item_map.csv", index=False, lineterminator="\n")
    cat_df[["model_item_id", "has_category", "has_brand", "has_title"]].to_csv(meta_root / "availability_mask.csv", index=False, lineterminator="\n")

    vecs = np.zeros((len(cat_df), 384), dtype=np.float32)
    vecs[cat_df["has_title"].to_numpy(), 0] = 1.0
    np.save(meta_root / "title_embeddings.npy", vecs)

    from taimma.experiments.camera_ready.common import sha256_file
    manifest = {
        "schema_version": 2,
        "reviews_sha256": rev_sha,
        "num_catalog_items": len(cat_df),
        "artifact_sha256": {
            fn: sha256_file(meta_root / fn)
            for fn in ("cohort_metadata.csv", "metadata.csv", "item_map.csv", "availability_mask.csv", "title_embeddings.npy")
        },
    }
    write_json(meta_root / "manifest.json", manifest)
    return root / "raw", root / "meta", rev_path


def test_temporal_audit_and_missing_timestamp_rejection(tmp_path: Path):
    raw_root, meta_root, _ = _write_synthetic_raw_and_meta(tmp_path)
    res = audit_dataset_temporal("beauty", raw_root, meta_root)
    assert res["users_test_queries"] == 4
    assert res["earlier_count"] + res["equal_count"] + res["strictly_later_count"] + res["oov_count"] == 4
    assert res["oov_count"] >= 1

    # Missing timestamp must be rejected rather than defaulting to 0.
    bad = tmp_path / "bad.json"
    bad.write_text('{"reviewerID":"u1","asin":"I1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid"):
        independent_build_sequences(bad, min_interactions=1)


def test_global_temporal_split_invariants_and_metadata_reindexing(tmp_path: Path):
    raw_root, meta_root, rev_path = _write_synthetic_raw_and_meta(tmp_path)
    seqs = independent_build_sequences(rev_path, min_interactions=5)
    split, stats = build_global_temporal_split(seqs, max_seq_len=3, min_interactions=5, q_train=0.50, q_val=0.70)

    # Cutoffs must separate strictly; val/test can have differing user counts; empty histories retained.
    assert stats["t80_unix"] < stats["t90_unix"]
    assert stats["test_zero_raw_history"] >= 1
    assert stats["window_user_overlaps"]["val_and_test"] <= stats["val_queries"]
    # Verify no train_meta samples in G1
    assert split.train_meta_samples == []

    # Prepare G1 metadata without mutating original metadata; detect items missing verified title vectors.
    pkg_root = tmp_path / "runs/g1"
    prep = prepare_global_temporal_dataset("beauty", raw_root, meta_root, pkg_root, max_seq_len=3)
    assert prep["missing_titles"]["missing_title_count"] >= 1  # I6/I7/I8 weren't in original Train-base!
    assert (pkg_root / "beauty/split_statistics.csv").is_file()
    staged = pkg_root / "beauty/metadata"
    assert (staged / "missing_title_embeddings.json").is_file()
    meta = pd.read_csv(staged / "metadata.csv", keep_default_na=False).set_index("raw_item_id")
    vectors = np.load(staged / "title_embeddings_partial.npy", allow_pickle=False)
    assert meta.loc["I1", "title"] == "null" and meta.loc["I1", "has_title"]
    assert meta.loc["I2", "title"] == "" and not meta.loc["I2", "has_title"]
    assert vectors[meta.loc["I1", "model_item_id"] - 1, 0] == 1
    assert not vectors[meta.loc["I2", "model_item_id"] - 1].any()
    (pkg_root / "beauty/protocol.lock.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Preserve"):
        prepare_global_temporal_dataset("beauty", raw_root, meta_root, pkg_root)


def test_global_temporal_all_padding_forward_finite():
    import torch
    from taimma.training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model

    attrs = {"category": torch.ones((5, 2), dtype=torch.long), "brand": torch.ones(5, dtype=torch.long), "title": torch.ones((5, 8), dtype=torch.float32)}
    masks = {s: torch.ones(5) for s in attrs}
    x = torch.zeros((2, 6), dtype=torch.long)
    for kind in ("id", "early", "late"):
        spec = ModelSpec(kind, 42)
        adapter = ModelAdapter(build_model(spec, 5, attrs), spec, attrs, masks)
        adapter.model.eval()
        scores = adapter.predict(x)
        assert torch.isfinite(scores).all()
        assert tuple(scores.shape) == (2, 5)
