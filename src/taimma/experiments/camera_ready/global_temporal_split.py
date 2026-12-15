"""G1 / T02: Global three-window temporal sensitivity split, metadata rebuild, and 9-job comparison."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from metadata_pipeline.contracts import SOURCES, check_availability, coverage, flags, read_json, read_table, require, write_json
from metadata_pipeline.loader import load_catalog
from ...data.ingestion import Amazon2014Ingestor, InteractionSequence
from ...data.split import SequenceSample, SplitData, compute_file_sha256
from ..checkpoint2_protocol import validate_catalog_mapping
from .common import (
    DATASET_KEYS,
    atomic_write_csv,
    atomic_write_json,
    canonical_digest,
    create_package_freeze,
    exclusive_lock,
    paired_user_bootstrap,
    parse_and_validate_ranks,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
    verify_locked_env,
    verify_package_freeze,
)
from .temporal_audit import independent_build_sequences

GLOBAL_TEMPORAL_SEEDS = (42, 43, 44)
GLOBAL_TEMPORAL_MODELS = ("id", "early_CBT", "late_CBT")


def _pad_left(seq: list[int], max_seq_len: int) -> list[int]:
    if len(seq) >= max_seq_len:
        return list(seq[-max_seq_len:])
    return [0] * (max_seq_len - len(seq)) + list(seq)


def _utc_iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def _is_valid_title(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def build_global_temporal_split(
    sequences: list[InteractionSequence],
    max_seq_len: int = 50,
    min_interactions: int = 5,
    q_train: float = 0.80,
    q_val: float = 0.90,
) -> tuple[SplitData, dict[str, Any]]:
    """Build deterministic three-window global temporal split from verified 5-core sequences."""
    eligible = [s for s in sequences if len(s.items) >= min_interactions]
    if not eligible:
        raise ValueError("No eligible sequences for G1 split")

    all_ts = sorted(int(ts) for seq in eligible for ts in seq.timestamps)
    if any(ts <= 0 for ts in all_ts):
        raise ValueError("All timestamps must be positive Unix seconds")
    total_events = len(all_ts)
    idx_80 = math.ceil(q_train * total_events) - 1
    idx_90 = math.ceil(q_val * total_events) - 1
    t80 = int(all_ts[idx_80])
    t90 = int(all_ts[idx_90])
    if t80 >= t90:
        raise ValueError(f"Degenerate global cutoffs: t80={t80} >= t90={t90}")

    train_items_set: set[str] = set()
    user2idx: dict[str, int] = {}
    win_event_counts = {"train": 0, "val": 0, "test": 0}
    win_users: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for u_idx, seq in enumerate(eligible):
        user2idx[seq.user_id] = u_idx
        for asin, ts in zip(seq.items, seq.timestamps):
            if ts <= t80:
                train_items_set.add(asin)
                win_event_counts["train"] += 1
                win_users["train"].add(seq.user_id)
            elif ts <= t90:
                win_event_counts["val"] += 1
                win_users["val"].add(seq.user_id)
            else:
                win_event_counts["test"] += 1
                win_users["test"].add(seq.user_id)

    if not train_items_set or win_event_counts["val"] == 0 or win_event_counts["test"] == 0:
        raise ValueError(f"Degenerate G1 window counts: {win_event_counts}")

    sorted_items = sorted(train_items_set)
    item2idx = {asin: idx + 1 for idx, asin in enumerate(sorted_items)}
    idx2item = {idx: asin for asin, idx in item2idx.items()}
    num_items = len(item2idx)

    train_samples: list[SequenceSample] = []
    val_samples: list[SequenceSample] = []
    test_samples: list[SequenceSample] = []
    seen_train_items_per_user: dict[int, set[int]] = {}
    train_events_mapped: list[int] = []
    oov_counts = {"val": 0, "test": 0}
    raw_audit_records: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}

    val_zero_raw_hist = 0
    val_empty_model_hist = 0
    val_truncated = 0
    test_zero_raw_hist = 0
    test_empty_model_hist = 0
    test_truncated = 0

    for seq in eligible:
        u_idx = user2idx[seq.user_id]
        events = list(zip(seq.items, seq.timestamps))
        # Sequence timestamps are already non-decreasing and tie-broken by ASIN; verify strictly.
        for i in range(1, len(events)):
            if events[i][1] < events[i - 1][1]:
                raise ValueError(f"Unsorted timestamps in sequence {seq.user_id}")

        train_ev = [(a, t) for a, t in events if t <= t80]
        val_ev = [(a, t) for a, t in events if t80 < t <= t90]
        test_ev = [(a, t) for a, t in events if t > t90]

        seen_u: set[int] = set()
        for asin, _ in train_ev:
            idx = item2idx[asin]
            train_events_mapped.append(idx)
            seen_u.add(idx)
        seen_train_items_per_user[u_idx] = seen_u

        # Next-item pairs within Train window with strictly earlier history (t < t_target).
        for asin_tgt, ts_tgt in train_ev:
            prior_raw = [a for a, t in train_ev if t < ts_tgt]
            if not prior_raw:
                continue
            mapped_hist = [item2idx[a] for a in prior_raw]
            train_samples.append(
                SequenceSample(
                    user_idx=u_idx,
                    history=_pad_left(mapped_hist, max_seq_len),
                    target=item2idx[asin_tgt],
                    history_len=min(len(mapped_hist), max_seq_len),
                    raw_user_id=seq.user_id,
                    raw_target_asin=asin_tgt,
                )
            )

        # Validation: first event in Val window (minimum (ts, asin)), all strictly earlier history.
        if val_ev:
            tgt_asin, tgt_ts = min(val_ev, key=lambda x: (x[1], x[0]))
            raw_hist = [a for a, t in events if t < tgt_ts]
            mapped_hist = [item2idx.get(a, 0) for a in raw_hist]
            if len(raw_hist) == 0:
                val_zero_raw_hist += 1
            if len(raw_hist) > max_seq_len:
                val_truncated += 1
            padded = _pad_left(mapped_hist, max_seq_len)
            if all(x == 0 for x in padded):
                val_empty_model_hist += 1
            mapped_tgt = item2idx.get(tgt_asin, 0)
            if mapped_tgt == 0:
                oov_counts["val"] += 1
            val_samples.append(
                SequenceSample(
                    user_idx=u_idx,
                    history=padded,
                    target=mapped_tgt,
                    history_len=min(len(mapped_hist), max_seq_len),
                    raw_user_id=seq.user_id,
                    raw_target_asin=tgt_asin,
                )
            )
            raw_audit_records["val"].append({
                "user_idx": u_idx,
                "raw_user_id": seq.user_id,
                "target_ts": int(tgt_ts),
                "raw_target_asin": tgt_asin,
                "mapped_target": int(mapped_tgt),
                "raw_prior_history": raw_hist,
            })

        # Test: first event in Test window, all strictly earlier history (including earlier Val events).
        if test_ev:
            tgt_asin, tgt_ts = min(test_ev, key=lambda x: (x[1], x[0]))
            raw_hist = [a for a, t in events if t < tgt_ts]
            mapped_hist = [item2idx.get(a, 0) for a in raw_hist]
            if len(raw_hist) == 0:
                test_zero_raw_hist += 1
            if len(raw_hist) > max_seq_len:
                test_truncated += 1
            padded = _pad_left(mapped_hist, max_seq_len)
            if all(x == 0 for x in padded):
                test_empty_model_hist += 1
            mapped_tgt = item2idx.get(tgt_asin, 0)
            if mapped_tgt == 0:
                oov_counts["test"] += 1
            test_samples.append(
                SequenceSample(
                    user_idx=u_idx,
                    history=padded,
                    target=mapped_tgt,
                    history_len=min(len(mapped_hist), max_seq_len),
                    raw_user_id=seq.user_id,
                    raw_target_asin=tgt_asin,
                )
            )
            raw_audit_records["test"].append({
                "user_idx": u_idx,
                "raw_user_id": seq.user_id,
                "target_ts": int(tgt_ts),
                "raw_target_asin": tgt_asin,
                "mapped_target": int(mapped_tgt),
                "raw_prior_history": raw_hist,
            })

    split = SplitData(
        train_base_samples=train_samples,
        train_meta_samples=[],
        val_samples=val_samples,
        test_samples=test_samples,
        item2idx=item2idx,
        idx2item=idx2item,
        user2idx=user2idx,
        num_items=num_items,
        num_users=len(user2idx),
        oov_counts=oov_counts,
        seen_train_items_per_user=seen_train_items_per_user,
        train_base_events=train_events_mapped,
    )

    stats = {
        "total_events": int(total_events),
        "total_users": int(len(eligible)),
        "t80_unix": t80,
        "t90_unix": t90,
        "t80_utc": _utc_iso(t80),
        "t90_utc": _utc_iso(t90),
        "quantile_rule": "nearest_rank_ceil",
        "target_rule": "first_in_window",
        "tie_rule": "asin_asc_strictly_earlier_history",
        "boundary_tie_counts": {
            "at_t80": int(sum(1 for t in all_ts if t == t80)),
            "at_t90": int(sum(1 for t in all_ts if t == t90)),
        },
        "window_events": win_event_counts,
        "window_event_fractions": {k: float(v / total_events) for k, v in win_event_counts.items()},
        "train_catalog_items": int(num_items),
        "train_eligible_pairs": int(len(train_samples)),
        "val_queries": int(len(val_samples)),
        "val_oov_targets": int(oov_counts["val"]),
        "val_zero_raw_history": int(val_zero_raw_hist),
        "val_empty_model_history": int(val_empty_model_hist),
        "val_truncated_histories": int(val_truncated),
        "test_queries": int(len(test_samples)),
        "test_oov_targets": int(oov_counts["test"]),
        "test_zero_raw_history": int(test_zero_raw_hist),
        "test_empty_model_history": int(test_empty_model_hist),
        "test_truncated_histories": int(test_truncated),
        "window_user_counts": {k: len(v) for k, v in win_users.items()},
        "window_user_overlaps": {
            "train_and_val": len(win_users["train"] & win_users["val"]),
            "train_and_test": len(win_users["train"] & win_users["test"]),
            "val_and_test": len(win_users["val"] & win_users["test"]),
            "all_three": len(win_users["train"] & win_users["val"] & win_users["test"]),
        },
        "hashes": {
            "raw_events_sha256": canonical_digest(
                [[s.user_id, s.items, s.timestamps] for s in eligible]
            ),
            "item_mapping_sha256": canonical_digest([[i, idx2item[i]] for i in range(1, num_items + 1)]),
            "train_contexts_sha256": canonical_digest(
                [[s.user_idx, s.history, s.target] for s in train_samples]
            ),
            "val_contexts_sha256": canonical_digest(
                [[s.user_idx, s.history, s.target, s.raw_target_asin] for s in val_samples]
            ),
            "test_contexts_sha256": canonical_digest(
                [[s.user_idx, s.history, s.target, s.raw_target_asin] for s in test_samples]
            ),
            "raw_val_audit_sha256": canonical_digest(raw_audit_records["val"]),
            "raw_test_audit_sha256": canonical_digest(raw_audit_records["test"]),
        },
    }
    return split, stats


def _verify_original_metadata_bundle(meta_dir: Path) -> dict[str, Any]:
    manifest = json.loads((meta_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("cohort_metadata.csv", "metadata.csv", "item_map.csv", "availability_mask.csv", "title_embeddings.npy"):
        expected = manifest["artifact_sha256"][name]
        read_verified_bytes(meta_dir / name, expected_sha256=expected, allow_lf_restore=True)
    return manifest


def prepare_global_temporal_dataset(
    dataset: str,
    raw_root: Path,
    orig_metadata_root: Path,
    package_root: Path,
    max_seq_len: int = 50,
    min_interactions: int = 5,
    encoder_name: str = "all-MiniLM-L6-v2",
    title_dim: int = 384,
) -> dict[str, Any]:
    """Prepare G1 split and rebuild train-only catalog/vocabularies without mutating original metadata."""
    if dataset not in DATASET_KEYS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    ds_root = Path(package_root) / dataset
    if any((ds_root / key).exists() for key in ("freeze.json", "protocol.lock.json", "jobs", "metadata/manifest.json")):
        raise FileExistsError(f"Preserve finalized G1 metadata and jobs in {ds_root}; use a fresh --output")
    dataset_key = DATASET_KEYS[dataset]
    orig_meta_dir = Path(orig_metadata_root) / dataset
    orig_manifest = _verify_original_metadata_bundle(orig_meta_dir)

    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key=dataset_key)
    reviews_path_str, _ = ingestor.resolve_paths()
    reviews_path = Path(reviews_path_str)
    actual_reviews_sha = compute_file_sha256(str(reviews_path))
    if actual_reviews_sha != orig_manifest["reviews_sha256"]:
        raise ValueError(f"Raw reviews SHA256 mismatch for {dataset}")

    seqs_ing, _ = ingestor.build_interaction_sequences(min_interactions=min_interactions, include_metadata=False)
    seqs_ind = independent_build_sequences(reviews_path, min_interactions=min_interactions)
    if len(seqs_ing) != len(seqs_ind) or any(
        a.user_id != b.user_id or a.items != b.items or a.timestamps != b.timestamps
        for a, b in zip(seqs_ing, seqs_ind)
    ):
        raise ValueError(f"G1 sequence verification failed for {dataset}")

    split, stats = build_global_temporal_split(seqs_ing, max_seq_len=max_seq_len, min_interactions=min_interactions)

    # Match the original loader: the literal title "null" is distinct from an empty cell.
    cohort_orig = read_table(orig_meta_dir / "cohort_metadata.csv")
    orig_meta_tbl = read_table(orig_meta_dir / "metadata.csv")
    orig_title_arr = np.load(orig_meta_dir / "title_embeddings.npy", allow_pickle=False)
    if orig_title_arr.shape[1] != title_dim:
        raise ValueError(f"Unexpected original title dim {orig_title_arr.shape[1]} != {title_dim}")

    orig_catalog_set = set(orig_meta_tbl["raw_item_id"].astype(str))
    temporal_catalog_items = set(split.item2idx)
    stats["new_vs_original_catalog"] = len(temporal_catalog_items - orig_catalog_set)
    stats["dropped_from_original_catalog"] = len(orig_catalog_set - temporal_catalog_items)

    # Index original verified title embeddings by (raw_item_id, normalized_title_text).
    orig_title_by_asin: dict[str, tuple[str, np.ndarray]] = {}
    for row_idx, row in orig_meta_tbl.iterrows():
        asin = str(row["raw_item_id"])
        txt = str(row["title"]).strip() if isinstance(row["title"], str) else ""
        if bool(row["has_title"]) and txt:
            vec = orig_title_arr[row_idx].astype(np.float32)
            if np.isfinite(vec).all() and abs(float(np.linalg.norm(vec)) - 1.0) <= 1e-3:
                orig_title_by_asin[asin] = (txt, vec)

    # Build cohort rows keyed strictly by raw_item_id.
    cohort_by_asin: dict[str, dict[str, Any]] = {}
    for row in cohort_orig.to_dict("records"):
        asin = str(row["raw_item_id"])
        cats = json.loads(row["categories"]) if isinstance(row["categories"], str) else []
        cats = list(dict.fromkeys(str(x).strip() for x in cats if str(x).strip()))
        brand = str(row["brand"]).strip() if isinstance(row["brand"], str) and str(row["brand"]).strip() else ""
        title = str(row["title"]).strip() if isinstance(row["title"], str) and str(row["title"]).strip() else ""
        cohort_by_asin[asin] = {
            "raw_item_id": asin,
            "categories": cats,
            "brand": brand,
            "title": title,
            "has_category": bool(cats),
            "has_brand": bool(brand),
            "has_title": bool(title),
        }

    all_cohort_asins = sorted({a for s in seqs_ing for a in s.items})
    missing_cohort_asins = [a for a in all_cohort_asins if a not in cohort_by_asin]
    if missing_cohort_asins:
        raise ValueError(f"Original cohort_metadata.csv missing {len(missing_cohort_asins)} cohort ASINs")

    full_rows = []
    for asin in all_cohort_asins:
        rec = cohort_by_asin[asin]
        full_rows.append({
            "model_item_id": int(split.item2idx.get(asin, 0)),
            "raw_item_id": asin,
            "in_train_base": bool(asin in split.item2idx),
            "categories": rec["categories"],
            "brand": rec["brand"],
            "title": rec["title"],
            "has_category": rec["has_category"],
            "has_brand": rec["has_brand"],
            "has_title": rec["has_title"],
        })
    full_df = pd.DataFrame(full_rows)
    catalog_df = full_df[full_df["in_train_base"]].copy().sort_values("model_item_id").reset_index(drop=True)

    cat_vocab = {v: i + 1 for i, v in enumerate(sorted({v for vs in catalog_df["categories"] for v in vs}))}
    brand_vocab = {v: i + 1 for i, v in enumerate(sorted({v for v in catalog_df["brand"] if v}))}
    catalog_df["category_indices"] = catalog_df["categories"].map(lambda vs: json.dumps([cat_vocab[v] for v in vs]))
    catalog_df["brand_idx"] = catalog_df["brand"].map(lambda v: brand_vocab.get(v, 0))
    catalog_df["categories"] = catalog_df["categories"].map(lambda vs: json.dumps(vs, ensure_ascii=False))

    meta_out = ds_root / "metadata"
    meta_out.mkdir(parents=True, exist_ok=True)

    # Reuse verified title vectors ONLY via ASIN + normalized title text; track missing titles explicitly.
    reused_vectors = np.zeros((len(catalog_df), title_dim), dtype=np.float32)
    missing_title_items: list[dict[str, Any]] = []
    reused_count = 0
    for row_idx, row in catalog_df.iterrows():
        asin = str(row["raw_item_id"])
        txt = str(row["title"]).strip()
        if not bool(row["has_title"]):
            continue
        cached = orig_title_by_asin.get(asin)
        if cached is not None and cached[0] == txt:
            reused_vectors[row_idx] = cached[1]
            reused_count += 1
        else:
            missing_title_items.append({
                "model_item_id": int(row["model_item_id"]),
                "raw_item_id": asin,
                "title": txt,
            })

    ds_root.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(ds_root / "split_statistics.csv", pd.DataFrame([{
        "dataset": dataset,
        **{k: v for k, v in stats.items() if not isinstance(v, dict)},
        "train_events_count": stats["window_events"]["train"],
        "val_events_count": stats["window_events"]["val"],
        "test_events_count": stats["window_events"]["test"],
    }]))
    atomic_write_json(ds_root / "split_manifest.json", stats)

    # Save staged metadata tables (without fake/unverified embeddings).
    atomic_write_csv(meta_out / "item_map.csv", full_df[["model_item_id", "raw_item_id", "in_train_base"]])
    atomic_write_csv(meta_out / "metadata.csv", catalog_df.drop(columns=["in_train_base"]))
    cohort_export = full_df.copy()
    cohort_export["categories"] = cohort_export["categories"].map(lambda vs: json.dumps(vs, ensure_ascii=False))
    atomic_write_csv(meta_out / "cohort_metadata.csv", cohort_export)
    atomic_write_csv(meta_out / "availability_mask.csv", catalog_df[["model_item_id", *[f"has_{s}" for s in SOURCES]]])
    write_json(meta_out / "category_vocab.json", cat_vocab)
    write_json(meta_out / "brand_vocab.json", brand_vocab)
    write_json(meta_out / "coverage.json", {
        "dataset": dataset,
        "train_catalog": coverage(catalog_df),
        "all_unique_items_cohort": coverage(full_df),
        "oov_items_count": int(len(full_df) - len(catalog_df)),
    })
    np.save(meta_out / "title_embeddings_partial.npy", reused_vectors)

    missing_report = {
        "dataset": dataset,
        "encoder": encoder_name,
        "title_dim": title_dim,
        "total_catalog_items": len(catalog_df),
        "present_title_items": int(catalog_df["has_title"].sum()),
        "reused_verified_vectors": int(reused_count),
        "missing_title_count": len(missing_title_items),
        "missing_mapping_sha256": canonical_digest(missing_title_items),
        "missing_items": missing_title_items,
        "ready_without_encoding": len(missing_title_items) == 0,
    }
    atomic_write_json(meta_out / "missing_title_embeddings.json", missing_report)

    if len(missing_title_items) == 0:
        _finalize_temporal_metadata_manifest(
            meta_out, dataset, dataset_key, reviews_path, actual_reviews_sha,
            orig_manifest, catalog_df, full_df, reused_vectors, encoder_name,
            title_build_mode="reused_verified_by_asin_and_text",
        )

    return {
        "dataset": dataset,
        "split_stats": stats,
        "missing_titles": missing_report,
        "metadata_dir": str(meta_out),
    }


def _finalize_temporal_metadata_manifest(
    meta_out: Path,
    dataset: str,
    dataset_key: str,
    reviews_path: Path,
    reviews_sha: str,
    orig_manifest: dict[str, Any],
    catalog_df: pd.DataFrame,
    full_df: pd.DataFrame,
    embeddings: np.ndarray,
    encoder_name: str,
    title_build_mode: str,
) -> dict[str, Any]:
    """Validate and finalize schema-v2 G1 metadata directory."""
    if embeddings.dtype != np.float32 or embeddings.shape != (len(catalog_df), 384):
        raise ValueError("G1 title embeddings must be float32 (N, 384)")
    if not np.isfinite(embeddings).all():
        raise ValueError("G1 title embeddings contain non-finite values")
    avail_title = flags(catalog_df["has_title"])
    if np.any(embeddings[~avail_title] != 0):
        raise ValueError("Missing-title rows must have exact zero vectors")
    norms = np.linalg.norm(embeddings[avail_title], axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Available G1 title embeddings must have unit L2 norm")

    np.save(meta_out / "title_embeddings.npy", embeddings)
    manifest = {
        "schema_version": 2,
        "dataset": dataset,
        "dataset_key": dataset_key,
        "split_protocol": "g1_global_three_window",
        "category_policy": "multilabel_without_root",
        "reviews_file": str(reviews_path),
        "reviews_sha256": reviews_sha,
        "orig_metadata_manifest_sha256": canonical_digest(orig_manifest),
        "num_catalog_items": int(len(catalog_df)),
        "num_total_cohort_items": int(len(full_df)),
        "num_oov_items": int(len(full_df) - len(catalog_df)),
        "title_embedding": {
            "path": "title_embeddings.npy",
            "shape": list(embeddings.shape),
            "encoder": encoder_name,
            "mode": "sentence-transformers",
            "dim": int(embeddings.shape[1]),
            "build_mode": title_build_mode,
        },
        "artifact_sha256": {},
    }
    for name in ("item_map.csv", "metadata.csv", "cohort_metadata.csv", "availability_mask.csv", "title_embeddings.npy", "category_vocab.json", "brand_vocab.json", "coverage.json"):
        manifest["artifact_sha256"][name] = sha256_file(meta_out / name)
    write_json(meta_out / "manifest.json", manifest)
    load_catalog(meta_out)
    return manifest


def encode_temporal_catalog_titles(
    dataset: str,
    raw_root: Path,
    orig_metadata_root: Path,
    package_root: Path,
    execute_title_encoding: bool = False,
    allow_full_reencode: bool = False,
    encoder_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 256,
) -> dict[str, Any]:
    """Explicitly authorized title encoding for missing (or full single-encoder) G1 catalog titles."""
    if not execute_title_encoding:
        raise RuntimeError("Title encoding requires explicit --execute-title-encoding")
    ds_root = Path(package_root) / dataset
    meta_out = ds_root / "metadata"
    if any((ds_root / key).exists() for key in ("freeze.json", "protocol.lock.json", "jobs", "metadata/manifest.json")):
        raise FileExistsError(f"Preserve finalized G1 metadata and jobs in {ds_root}; use a fresh --output")
    missing_path = meta_out / "missing_title_embeddings.json"
    if not missing_path.is_file():
        raise FileNotFoundError(f"Run --stage prepare --package g1 --datasets {dataset} first")
    missing_info = json.loads(missing_path.read_text(encoding="utf-8"))
    catalog_df = read_table(meta_out / "metadata.csv")
    full_df = read_table(meta_out / "item_map.csv")
    orig_manifest = _verify_original_metadata_bundle(Path(orig_metadata_root) / dataset)
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key=DATASET_KEYS[dataset])
    reviews_path_str, _ = ingestor.resolve_paths()
    reviews_path = Path(reviews_path_str)
    reviews_sha = compute_file_sha256(str(reviews_path))

    if reviews_sha != orig_manifest["reviews_sha256"]:
        raise ValueError("G1 raw reviews changed since preparation")
    if missing_info["encoder"] != encoder_name or canonical_digest(missing_info["missing_items"]) != missing_info["missing_mapping_sha256"]:
        raise ValueError("G1 encoder or missing title mapping changed since preparation")
    # Reject stale pre-fix staging directories before invoking the encoder.
    original = read_table(Path(orig_metadata_root) / dataset / "cohort_metadata.csv").set_index("raw_item_id")
    aligned = original.loc[catalog_df["raw_item_id"]]
    if not np.array_equal(aligned["title"].to_numpy(), catalog_df["title"].to_numpy()) or not np.array_equal(
        flags(aligned["has_title"]), flags(catalog_df["has_title"])
    ):
        raise ValueError("G1 Title mismatch with original cohort. Re-run prepare before encoding.")
    for item in missing_info["missing_items"]:
        row = catalog_df.iloc[int(item["model_item_id"]) - 1]
        if (row["model_item_id"], row["raw_item_id"], row["title"]) != (
            item["model_item_id"], item["raw_item_id"], item["title"]
        ):
            raise ValueError("G1 missing title row does not match staged catalog")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(encoder_name)
    dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = int(dim_fn())
    require(dim == 384, f"Expected 384-d embeddings, got {dim}")

    if allow_full_reencode:
        embeddings = np.zeros((len(catalog_df), dim), dtype=np.float32)
        valid_idx = [i for i, ok in enumerate(flags(catalog_df["has_title"])) if ok]
        texts = [str(catalog_df.loc[i, "title"]).strip() for i in valid_idx]
        encoded = np.asarray(
            model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True),
            dtype=np.float32,
        )
        embeddings[valid_idx] = encoded
        mode = "full_single_encoder_reencode"
    else:
        embeddings = np.load(meta_out / "title_embeddings_partial.npy", allow_pickle=False).astype(np.float32)
        missing_items = missing_info["missing_items"]
        if missing_items:
            texts = [str(item["title"]).strip() for item in missing_items]
            encoded = np.asarray(
                model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True),
                dtype=np.float32,
            )
            for item, vec in zip(missing_items, encoded):
                embeddings[int(item["model_item_id"]) - 1] = vec
        mode = "reused_plus_encoded_missing"

    manifest = _finalize_temporal_metadata_manifest(
        meta_out, dataset, DATASET_KEYS[dataset], reviews_path, reviews_sha,
        orig_manifest, catalog_df, full_df, embeddings, encoder_name, mode,
    )
    return {"dataset": dataset, "title_build_mode": mode, "manifest_sha256": sha256_file(meta_out / "manifest.json"), "num_catalog_items": manifest["num_catalog_items"]}


def _verify_all_padding_finite(num_items: int, attrs: dict, masks: dict) -> dict[str, bool]:
    """Verify existing all-padding forward is finite and well-defined for ID, Early, and Late models."""
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model

    x = torch.zeros((2, 10), dtype=torch.long)
    out: dict[str, bool] = {}
    for kind in ("id", "early", "late"):
        spec = ModelSpec(kind, 42)
        model = build_model(spec, num_items, attrs)
        adapter = ModelAdapter(model, spec, attrs, masks, device="cpu")
        adapter.model.eval()
        with torch.no_grad():
            scores = adapter.predict(x)
        ok = bool(torch.isfinite(scores).all().item()) and tuple(scores.shape) == (2, num_items)
        if not ok:
            raise RuntimeError(f"All-padding forward is non-finite or malformed for {kind}")
        out[kind] = ok
    return out


def lock_global_temporal_protocol(
    dataset: str,
    raw_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Verify prepared G1 split and metadata and write protocol.lock.json before fitting."""
    ds_root = Path(package_root) / dataset
    meta_out = ds_root / "metadata"
    manifest_path = meta_out / "manifest.json"
    if not manifest_path.is_file():
        missing_path = meta_out / "missing_title_embeddings.json"
        if missing_path.is_file():
            m = json.loads(missing_path.read_text(encoding="utf-8"))
            if m["missing_title_count"] > 0:
                raise RuntimeError(
                    f"G1 {dataset} lacks {m['missing_title_count']} title embeddings; run --stage encode-titles --package g1 --datasets {dataset} --execute-title-encoding first."
                )
        raise FileNotFoundError(f"G1 metadata manifest missing for {dataset}; run prepare first.")

    split_manifest = json.loads((ds_root / "split_manifest.json").read_text(encoding="utf-8"))
    meta_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in meta_manifest["artifact_sha256"].items():
        read_verified_bytes(meta_out / name, expected_sha256=expected, allow_lf_restore=True)

    attrs, masks = load_catalog(meta_out)
    all_padding_checks = _verify_all_padding_finite(meta_manifest["num_catalog_items"], attrs, masks)

    lock_doc = {
        "schema_version": 1,
        "package": "g1",
        "dataset": dataset,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg["_config_sha256"],
        "defaults": cfg["g1_defaults"],
        "training": cfg["training"],
        "split_manifest_sha256": sha256_file(ds_root / "split_manifest.json"),
        "metadata_manifest_sha256": sha256_file(manifest_path),
        "split_hashes": split_manifest["hashes"],
        "all_padding_finite": all_padding_checks,
        "seeds": list(GLOBAL_TEMPORAL_SEEDS),
        "models": list(GLOBAL_TEMPORAL_MODELS),
    }
    lock_path = ds_root / "protocol.lock.json"
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        for k in ("config_sha256", "split_manifest_sha256", "metadata_manifest_sha256", "split_hashes"):
            if existing.get(k) != lock_doc[k]:
                raise ValueError(f"Existing G1 protocol.lock.json differs on {k}")
        return existing
    atomic_write_json(lock_path, lock_doc, overwrite=False)
    return lock_doc


def _reconstruct_global_temporal_split(dataset: str, raw_root: Path, meta_out: Path, cfg: dict[str, Any]) -> tuple[SplitData, dict[str, Any]]:
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key=DATASET_KEYS[dataset])
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split, stats = build_global_temporal_split(seqs, max_seq_len=cfg["training"]["max_seq_len"], min_interactions=5)
    catalog_df = read_table(meta_out / "metadata.csv")
    item_map = read_table(meta_out / "item_map.csv")
    validate_catalog_mapping(catalog_df, item_map, split)
    return split, stats


def fit_global_temporal_models(
    repo: Path,
    dataset: str,
    raw_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_training: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Fit 9 validation-only G1 models per dataset (ID, Early CBT no-SD, frozen-ID Late CBT)."""
    if not execute_training:
        raise RuntimeError("G1 fit requires --execute-training")
    import copy
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate, fit
    from ...training.trainer import set_seed
    from ..checkpoint2 import rank_frame
    from ..logger import ExperimentLogger

    ds_root = Path(package_root) / dataset
    lock_path = ds_root / "protocol.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Run --stage lock --package g1 --datasets {dataset} before fit.")
    if (ds_root / "freeze.json").exists():
        raise RuntimeError(f"G1 {dataset} is frozen; fitting is prohibited.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"

    meta_out = ds_root / "metadata"
    split, stats = _reconstruct_global_temporal_split(dataset, raw_root, meta_out, cfg)
    if stats["hashes"] != lock["split_hashes"]:
        raise ValueError("Reconstructed G1 split hashes disagree with protocol.lock.json")
    attrs, masks = load_catalog(meta_out)
    tr_cfg = cfg["training"]

    completed: dict[str, Any] = {}
    for seed in GLOBAL_TEMPORAL_SEEDS:
        specs = [
            (f"id_{seed}", ModelSpec("id", seed, sources=(), embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), None),
            (f"early_CBT_{seed}", ModelSpec("early", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.0, all_off_probability=0.0, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), None),
            (f"late_CBT_{seed}", ModelSpec("late", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.2, all_off_probability=0.0, source_dropout_mode="batch", freeze_id=True, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), f"id_{seed}"),
        ]
        for job_name, spec, id_dep in specs:
            job_dir = ds_root / "jobs" / job_name
            done_path = job_dir / "completed.json"
            fingerprint = canonical_digest({
                "spec": asdict(spec),
                "train_sha": lock["split_hashes"]["train_contexts_sha256"],
                "val_sha": lock["split_hashes"]["val_contexts_sha256"],
                "lock_sha": sha256_file(lock_path),
                "id_dep": completed[id_dep]["checkpoint_sha256"] if id_dep else None,
            })
            if done_path.is_file():
                rec = json.loads(done_path.read_text(encoding="utf-8"))
                if rec["fingerprint"] != fingerprint:
                    raise ValueError(f"G1 job fingerprint mismatch for {job_name}")
                completed[job_name] = rec
                continue

            with exclusive_lock(job_dir / "execution.lock"):
                attempt = job_dir / f"attempt_{len(list(job_dir.glob('attempt_*'))) + 1:03d}"
                attempt.mkdir(parents=True, exist_ok=True)
                set_seed(seed)
                base_model = None
                pre_id_tensors: dict[str, torch.Tensor] = {}
                id_dep_sha: Optional[str] = None
                if id_dep is not None:
                    id_rec = completed[id_dep]
                    id_dep_sha = id_rec["checkpoint_sha256"]
                    id_ckpt = torch.load(ds_root / "jobs" / id_dep / id_rec["checkpoint"], map_location="cpu", weights_only=True)
                    base_model = build_model(ModelSpec("id", seed, sources=()), split.num_items, attrs)
                    base_model.load_state_dict(id_ckpt["model_state_dict"])
                    pre_id_tensors = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

                model = build_model(spec, split.num_items, attrs, id_model=base_model)
                adapter = ModelAdapter(model, spec, attrs, masks, device=device)

                if id_dep is not None:
                    # Verify initial zero-residual Late scores reproduce ID baseline.
                    adapter.model.eval()
                    init_val = evaluate(adapter, split.val_samples, tr_cfg["batch_size"])
                    id_val = completed[id_dep]["val_ndcg_10"]
                    if abs(init_val.ndcg_10 - id_val) > 1e-9:
                        raise RuntimeError(f"Initial Late CBT ({init_val.ndcg_10}) does not match G1 ID ({id_val})")
                    if adapter.model.id_model.training or any(p.requires_grad for p in adapter.model.id_model.parameters()):
                        raise RuntimeError("Late CBT ID backbone must remain frozen and eval")

                logger = ExperimentLogger(str(job_dir), str(job_dir / "unused.csv"))
                with logger.capture_output(attempt):
                    hist = fit(
                        adapter,
                        split.train_base_samples,
                        split.val_samples,
                        attempt,
                        epochs=tr_cfg["epochs"],
                        patience=tr_cfg["patience"],
                        batch_size=tr_cfg["batch_size"],
                    )
                    if hist.best_epoch < 1:
                        raise RuntimeError("Epoch 0 must never be selected")
                    if id_dep is not None:
                        for k, prev in pre_id_tensors.items():
                            curr = adapter.model.id_model.state_dict()[k].detach().cpu()
                            if not torch.equal(prev, curr):
                                raise RuntimeError(f"Frozen ID tensor changed after fit: {k}")
                    val_res = evaluate(adapter, split.val_samples, tr_cfg["batch_size"])

                rank_frame(val_res).to_csv(attempt / "per_user_val.csv", index=False, lineterminator="\n")
                atomic_write_json(attempt / "history.json", asdict(hist))
                atomic_write_json(attempt / "env.json", env_info)
                ckpt_rel = f"{attempt.name}/checkpoint.pt"
                rec = {
                    "job": job_name,
                    "dataset": dataset,
                    "seed": seed,
                    "spec": asdict(spec),
                    "id_dependency": {"id_job": id_dep, "id_checkpoint_sha256": id_dep_sha} if id_dep else None,
                    "fingerprint": fingerprint,
                    "checkpoint": ckpt_rel,
                    "checkpoint_sha256": sha256_file(attempt / "checkpoint.pt"),
                    "val_ndcg_10": float(val_res.ndcg_10),
                    "val_recall_10": float(val_res.recall_10),
                    "best_epoch": int(hist.best_epoch),
                    "epochs_trained": len(hist.train_losses),
                    "stop_reason": hist.stop_reason,
                    "test_status": "NOT_OPENED",
                    "artifacts": {p.relative_to(job_dir).as_posix(): sha256_file(p) for p in attempt.iterdir() if p.is_file()},
                }
                atomic_write_json(done_path, rec, overwrite=False)
                completed[job_name] = rec
    return {"dataset": dataset, "jobs_completed": len(completed), "jobs": list(completed)}


def freeze_global_temporal_experiment(
    repo: Path,
    dataset: str,
    package_root: Path,
    tag: str,
    config_path: Path,
) -> dict[str, Any]:
    ds_root = Path(package_root) / dataset
    lock_path = ds_root / "protocol.lock.json"
    dep_hashes: dict[str, str] = {}
    for seed in GLOBAL_TEMPORAL_SEEDS:
        for model in GLOBAL_TEMPORAL_MODELS:
            job = f"{model}_{seed}"
            done = ds_root / "jobs" / job / "completed.json"
            if not done.is_file():
                raise FileNotFoundError(f"Cannot freeze G1 {dataset}: missing job {job}")
            rec = json.loads(done.read_text(encoding="utf-8"))
            dep_hashes[job] = rec["checkpoint_sha256"]
    return create_package_freeze(
        repo=repo,
        package_root=ds_root,
        package="g1",
        dataset=dataset,
        protocol_lock_path=lock_path,
        declared_family=list(GLOBAL_TEMPORAL_MODELS),
        seeds=list(GLOBAL_TEMPORAL_SEEDS),
        dependency_hashes=dep_hashes,
        tag=tag,
        config_path=config_path,
    )


def release_global_temporal_test(
    repo: Path,
    dataset: str,
    raw_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Single frozen Test release for G1 per dataset across all 9 jobs."""
    if not execute_inference:
        raise RuntimeError("G1 release-test requires --execute-inference")
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate
    from ..checkpoint2 import rank_frame

    ds_root = Path(package_root) / dataset
    freeze_lock = verify_package_freeze(repo, ds_root, Path(cfg["_config_path"]))
    release_dir = ds_root / "release"
    complete_path = release_dir / "release_complete.json"
    if complete_path.is_file():
        existing = json.loads(complete_path.read_text(encoding="utf-8"))
        for rel, expected in existing["outputs_sha256"].items():
            p = ds_root / rel
            if sha256_file(p) != expected:
                raise ValueError(f"Completed G1 release artifact changed: {rel}")
        return existing

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    meta_out = ds_root / "metadata"
    split, _ = _reconstruct_global_temporal_split(dataset, raw_root, meta_out, cfg)
    attrs, masks = load_catalog(meta_out)
    batch_size = int(cfg["training"]["batch_size"])

    with exclusive_lock(release_dir / "release.lock"):
        release_dir.mkdir(parents=True, exist_ok=True)
        by_seed_rows: list[dict[str, Any]] = []
        test_frames: dict[str, dict[int, pd.DataFrame]] = {m: {} for m in GLOBAL_TEMPORAL_MODELS}

        for seed in GLOBAL_TEMPORAL_SEEDS:
            for model_name in GLOBAL_TEMPORAL_MODELS:
                job = f"{model_name}_{seed}"
                job_dir = ds_root / "jobs" / job
                rec = json.loads((job_dir / "completed.json").read_text(encoding="utf-8"))
                out_csv = release_dir / f"{job}_per_user_test.csv"
                if out_csv.is_file():
                    df = parse_and_validate_ranks(out_csv.read_bytes(), num_items=split.num_items, source_label=str(out_csv))
                else:
                    spec = ModelSpec(**{**rec["spec"], "sources": tuple(rec["spec"]["sources"])})
                    base = None
                    if rec.get("id_dependency"):
                        id_job = rec["id_dependency"]["id_job"]
                        id_rec = json.loads((ds_root / "jobs" / id_job / "completed.json").read_text(encoding="utf-8"))
                        id_ckpt = torch.load(ds_root / "jobs" / id_job / id_rec["checkpoint"], map_location="cpu", weights_only=True)
                        base = build_model(ModelSpec("id", seed, sources=()), split.num_items, attrs)
                        base.load_state_dict(id_ckpt["model_state_dict"])
                    model = build_model(spec, split.num_items, attrs, id_model=base)
                    ckpt = torch.load(job_dir / rec["checkpoint"], map_location="cpu", weights_only=True)
                    model.load_state_dict(ckpt["model_state_dict"])
                    adapter = ModelAdapter(model, spec, attrs, masks, device=device)
                    res = evaluate(adapter, split.test_samples, batch_size)
                    df = rank_frame(res)
                    atomic_write_csv(out_csv, df)

                test_frames[model_name][seed] = df
                by_seed_rows.append({
                    "dataset": dataset,
                    "model": model_name,
                    "seed": seed,
                    "best_epoch": rec["best_epoch"],
                    "val_ndcg_10": rec["val_ndcg_10"],
                    "test_ndcg_10": float(df["ndcg@10"].mean()),
                    "test_recall_10": float(df["recall@10"].mean()),
                    "test_ndcg_20": float(df["ndcg@20"].mean()),
                    "test_recall_20": float(df["recall@20"].mean()),
                    "checkpoint_sha256": rec["checkpoint_sha256"],
                })

        summary_rows = []
        by_seed_df = pd.DataFrame(by_seed_rows)
        for model_name in GLOBAL_TEMPORAL_MODELS:
            sub = by_seed_df[by_seed_df["model"] == model_name]
            summary_rows.append({
                "dataset": dataset,
                "model": model_name,
                "n_seeds": 3,
                "val_ndcg10_mean": float(sub["val_ndcg_10"].mean()),
                "val_ndcg10_sd": float(sub["val_ndcg_10"].std(ddof=1)),
                "test_ndcg10_mean": float(sub["test_ndcg_10"].mean()),
                "test_ndcg10_sd": float(sub["test_ndcg_10"].std(ddof=1)),
                "test_recall10_mean": float(sub["test_recall_10"].mean()),
                "test_recall10_sd": float(sub["test_recall_10"].std(ddof=1)),
                "test_ndcg20_mean": float(sub["test_ndcg_20"].mean()),
                "test_ndcg20_sd": float(sub["test_ndcg_20"].std(ddof=1)),
                "test_recall20_mean": float(sub["test_recall_20"].mean()),
                "test_recall20_sd": float(sub["test_recall_20"].std(ddof=1)),
            })

        early_minus_id = paired_user_bootstrap(
            test_frames["early_CBT"], test_frames["id"], reps=cfg["statistics"]["bootstrap_reps"], seed=cfg["statistics"]["bootstrap_seed"]
        )
        late_minus_id = paired_user_bootstrap(
            test_frames["late_CBT"], test_frames["id"], reps=cfg["statistics"]["bootstrap_reps"], seed=cfg["statistics"]["bootstrap_seed"]
        )
        contrasts = [
            {"dataset": dataset, "contrast": "early_CBT minus id", **early_minus_id},
            {"dataset": dataset, "contrast": "late_CBT minus id", **late_minus_id},
        ]

        early_mean_diff = float(early_minus_id["estimate"])
        late_mean_diff = float(late_minus_id["estimate"])
        early_strict_pos = early_mean_diff > 0.0
        late_strict_neg = late_mean_diff < 0.0
        both_preserved = bool(early_strict_pos and late_strict_neg)
        direction_doc = {
            "dataset": dataset,
            "early_minus_id_mean": early_mean_diff,
            "late_minus_id_mean": late_mean_diff,
            "early_strictly_positive": early_strict_pos,
            "late_strictly_negative": late_strict_neg,
            "both_directions_preserved": both_preserved,
            "supported_statement": (
                f"The direction of both findings is preserved under a global temporal split on {dataset}."
                if both_preserved
                else f"Directional preservation did not strictly hold on {dataset} (early_minus_id={early_mean_diff:.12f}, late_minus_id={late_mean_diff:.12f})."
            ),
        }

        atomic_write_csv(release_dir / "model_by_seed.csv", by_seed_df)
        atomic_write_csv(release_dir / "summary.csv", pd.DataFrame(summary_rows))
        atomic_write_csv(release_dir / "paired_contrasts.csv", pd.DataFrame([
            {
                "dataset": c["dataset"],
                "contrast": c["contrast"],
                "estimate": c["estimate"],
                "seed_sd": c["seed_sd"],
                "ci_lower": c["ci_lower"],
                "ci_upper": c["ci_upper"],
                "ci_status": c["ci_status"],
                "users": c["users"],
            }
            for c in contrasts
        ]))
        atomic_write_json(release_dir / "directional_check.json", direction_doc)

        outputs_sha = {
            p.relative_to(ds_root).as_posix(): sha256_file(p)
            for p in sorted(release_dir.iterdir())
            if p.is_file() and p.name != "release_complete.json" and not p.name.endswith(".lock")
        }
        complete_doc = {
            "status": "COMPLETE",
            "package": "g1",
            "dataset": dataset,
            "freeze_sha256": sha256_file(ds_root / "freeze.json"),
            "environment": env_info,
            "outputs_sha256": outputs_sha,
            "directional_check": direction_doc,
        }
        atomic_write_json(complete_path, complete_doc)
        return complete_doc
