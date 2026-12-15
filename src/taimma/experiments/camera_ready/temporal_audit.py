"""T01: Independently reproduce the original per-user temporal leakage audit on CPU."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ...data.ingestion import Amazon2014Ingestor, InteractionSequence
from ...data.split import SequenceSplitter, compute_file_sha256
from .common import (
    DATASET_KEYS,
    atomic_write_csv,
    atomic_write_json,
    read_verified_bytes,
    sha256_file,
)


def _open_text_dump(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_strict_timestamp(raw_value: Any, source_label: str = "") -> int:
    """Reject missing, boolean, float, or non-positive Unix timestamps."""
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"Missing or invalid boolean timestamp in {source_label}: {raw_value!r}")
    if isinstance(raw_value, int):
        ts = raw_value
    elif isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped or not (stripped.lstrip("-").isdigit()):
            raise ValueError(f"Non-integer timestamp string in {source_label}: {raw_value!r}")
        ts = int(stripped)
    else:
        raise ValueError(f"Unsupported timestamp type in {source_label}: {raw_value!r}")
    if ts <= 0:
        raise ValueError(f"Timestamp must be positive Unix seconds in {source_label}: {ts}")
    return ts


def independent_build_sequences(reviews_path: Path, min_interactions: int = 5) -> list[InteractionSequence]:
    """Independent raw event reconstruction with strict timestamp validation."""
    raw_users: dict[str, list[tuple[str, int, float]]] = {}
    with _open_text_dump(reviews_path) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = ast.literal_eval(line)
            reviewer_id = record.get("reviewerID")
            asin = record.get("asin")
            if not isinstance(reviewer_id, str) or not reviewer_id or not isinstance(asin, str) or not asin:
                raise ValueError(f"Missing reviewerID or asin at line {line_no} of {reviews_path}")
            ts = parse_strict_timestamp(record.get("unixReviewTime"), f"{reviews_path}:{line_no}")
            rating = float(record.get("overall", 1.0))
            raw_users.setdefault(reviewer_id, []).append((asin, ts, rating))

    sequences: list[InteractionSequence] = []
    for user_id, inters in raw_users.items():
        if len(inters) < min_interactions:
            continue
        sorted_inters = sorted(inters, key=lambda x: (x[1], x[0]))
        items: list[str] = []
        timestamps: list[int] = []
        ratings: list[float] = []
        for asin, ts, rating in sorted_inters:
            if not items or items[-1] != asin:
                items.append(asin)
                timestamps.append(ts)
                ratings.append(rating)
        if len(items) >= min_interactions:
            sequences.append(
                InteractionSequence(
                    user_id=user_id,
                    items=items,
                    timestamps=timestamps,
                    ratings=ratings,
                )
            )
    return sequences


def _utc_date(unix_ts: int) -> str:
    return datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).strftime("%Y-%m-%d")


def audit_dataset_temporal(
    dataset: str,
    raw_root: Path,
    metadata_root: Path,
    min_interactions: int = 5,
    max_seq_len: int = 50,
) -> dict[str, Any]:
    """Run T01 temporal audit for one dataset against verified raw reviews and metadata manifest."""
    if dataset not in DATASET_KEYS:
        raise ValueError(f"Unsupported dataset '{dataset}'")
    dataset_key = DATASET_KEYS[dataset]
    meta_dir = Path(metadata_root) / dataset
    manifest_path = meta_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_reviews_sha = manifest["reviews_sha256"]

    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key=dataset_key)
    reviews_path_str, _ = ingestor.resolve_paths()
    reviews_path = Path(reviews_path_str)
    actual_reviews_sha = compute_file_sha256(str(reviews_path))
    if actual_reviews_sha != expected_reviews_sha:
        raise ValueError(
            f"Raw reviews SHA256 mismatch for {dataset}: actual={actual_reviews_sha}, expected={expected_reviews_sha}"
        )

    ingestor_seqs, _ = ingestor.build_interaction_sequences(
        min_interactions=min_interactions, include_metadata=False
    )
    direct_seqs = independent_build_sequences(reviews_path, min_interactions=min_interactions)
    if len(ingestor_seqs) != len(direct_seqs):
        raise ValueError(f"Sequence count mismatch between ingestor and independent parser for {dataset}")
    for seq_a, seq_b in zip(ingestor_seqs, direct_seqs):
        if (
            seq_a.user_id != seq_b.user_id
            or seq_a.items != seq_b.items
            or seq_a.timestamps != seq_b.timestamps
        ):
            raise ValueError(f"Sequence mismatch for user {seq_a.user_id} in {dataset}")

    splitter = SequenceSplitter(max_seq_len=max_seq_len, min_seq_len=min_interactions, protocol="four_segment")
    split = splitter.split(ingestor_seqs)

    # Every Train-base occurrence across all users, including position 0.
    min_train_ts: dict[str, int] = {}
    train_base_events_count = 0
    for seq in ingestor_seqs:
        n = len(seq.items)
        if n < min_interactions:
            continue
        for asin, ts in zip(seq.items[: n - 3], seq.timestamps[: n - 3]):
            train_base_events_count += 1
            prev = min_train_ts.get(asin)
            if prev is None or ts < prev:
                min_train_ts[asin] = ts

    if set(min_train_ts) != set(split.item2idx):
        raise ValueError(f"Train-base item set differs from SequenceSplitter catalog for {dataset}")

    earlier = 0
    equal = 0
    strictly_later = 0
    oov = 0
    all_min_ts: Optional[int] = None
    all_max_ts: Optional[int] = None

    for seq, test_sample in zip(ingestor_seqs, split.test_samples):
        if seq.user_id != test_sample.raw_user_id:
            raise ValueError(f"User ordering mismatch at {seq.user_id} vs {test_sample.raw_user_id}")
        raw_target_asin = seq.items[-1]
        if raw_target_asin != test_sample.raw_target_asin:
            raise ValueError(f"Raw target ASIN mismatch for user {seq.user_id}")
        query_ts = seq.timestamps[-1]
        for ts in seq.timestamps:
            if all_min_ts is None or ts < all_min_ts:
                all_min_ts = ts
            if all_max_ts is None or ts > all_max_ts:
                all_max_ts = ts

        mapped_id = split.item2idx.get(raw_target_asin, 0)
        if mapped_id != test_sample.target:
            raise ValueError(f"Target mapping mismatch for {raw_target_asin}")

        first_train_ts = min_train_ts.get(raw_target_asin)
        if first_train_ts is None:
            if mapped_id != 0:
                raise ValueError(f"Absent ASIN {raw_target_asin} mapped to nonzero ID {mapped_id}")
            oov += 1
        elif first_train_ts < query_ts:
            earlier += 1
        elif first_train_ts == query_ts:
            equal += 1
        else:
            strictly_later += 1

    total_queries = len(ingestor_seqs)
    in_catalog_queries = earlier + equal + strictly_later
    total_events = sum(len(s.items) for s in ingestor_seqs)
    if total_queries != earlier + equal + strictly_later + oov:
        raise AssertionError("Partition counts do not sum to total Test queries")
    if oov != split.oov_counts["test"]:
        raise ValueError(f"OOV count mismatch with SequenceSplitter: {oov} vs {split.oov_counts['test']}")

    # Cross-check against metadata statistics.json if present.
    stats_path = meta_dir / "statistics.json"
    stats_sha: Optional[str] = None
    if stats_path.is_file():
        expected_stats_sha = manifest.get("artifact_sha256", {}).get("statistics.json")
        stats_bytes, stats_prov = read_verified_bytes(stats_path, expected_stats_sha)
        stats_sha = stats_prov["verified_sha256"]
        stats_doc = json.loads(stats_bytes.decode("utf-8"))
        if stats_doc.get("users") != total_queries or stats_doc.get("catalog_train_base_items") != len(min_train_ts):
            raise ValueError(f"Metadata statistics.json disagrees with T01 counts for {dataset}")

    return {
        "dataset": dataset,
        "dataset_key": dataset_key,
        "users_test_queries": int(total_queries),
        "events": int(total_events),
        "train_base_events": int(train_base_events_count),
        "train_base_items": int(len(min_train_ts)),
        "in_catalog_queries": int(in_catalog_queries),
        "earlier_count": int(earlier),
        "equal_count": int(equal),
        "strictly_later_count": int(strictly_later),
        "oov_count": int(oov),
        "earlier_pct_all": float(100.0 * earlier / total_queries),
        "equal_pct_all": float(100.0 * equal / total_queries),
        "strictly_later_pct_all": float(100.0 * strictly_later / total_queries),
        "oov_pct_all": float(100.0 * oov / total_queries),
        "earlier_pct_in_catalog": float(100.0 * earlier / in_catalog_queries),
        "equal_pct_in_catalog": float(100.0 * equal / in_catalog_queries),
        "strictly_later_pct_in_catalog": float(100.0 * strictly_later / in_catalog_queries),
        "min_event_timestamp": int(all_min_ts or 0),
        "max_event_timestamp": int(all_max_ts or 0),
        "min_event_utc": _utc_date(all_min_ts or 0),
        "max_event_utc": _utc_date(all_max_ts or 0),
        "reviews_path": (reviews_path.relative_to(raw_root).as_posix() if reviews_path.is_relative_to(raw_root) else reviews_path.name),
        "reviews_sha256": actual_reviews_sha,
        "manifest_sha256": sha256_file(manifest_path),
        "statistics_sha256": stats_sha,
    }


def run_temporal_audit(
    raw_root: Path,
    metadata_root: Path,
    output_dir: Path,
    datasets: tuple[str, ...] = ("beauty", "sports", "toys"),
) -> dict[str, Any]:
    """Execute T01 across all requested datasets and write CSV, JSON, and manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [audit_dataset_temporal(ds, raw_root, metadata_root) for ds in datasets]
    frame = pd.DataFrame(rows)
    csv_path = atomic_write_csv(out / "temporal_audit.csv", frame)

    parts = [
        f"{r['dataset'].capitalize()} ({r['strictly_later_count']:,}/{r['users_test_queries']:,}, "
        f"{r['strictly_later_pct_all']:.2f}% of all queries; "
        f"{r['strictly_later_pct_in_catalog']:.2f}% of in-catalog queries)"
        for r in rows
    ]
    manuscript_sentence = (
        "Under the per-user four-segment split, the target item's first observed Train-base interaction "
        "occurred strictly later than the query timestamp for "
        + ", ".join(parts)
        + ", using earliest observed Train-base interaction as a retrospective benchmark proxy "
        "rather than product launch or metadata publication date."
    )

    summary = {
        "work_package": "T01",
        "training": False,
        "inference": False,
        "definitions": {
            "split": "Original per-user chronological four-segment split: Train-base 1..n-3, Train-meta n-2, Val n-1, Test n",
            "train_base_proxy": "Minimum unixReviewTime across ALL Train-base events (positions 0..n-4), including position 0",
            "strictly_later": "In-catalog target ASIN whose minimum Train-base timestamp > Test query timestamp (same-day/equal timestamps excluded)",
            "equal": "In-catalog target ASIN whose minimum Train-base timestamp == Test query timestamp",
            "earlier": "In-catalog target ASIN whose minimum Train-base timestamp < Test query timestamp",
            "oov": "Raw target ASIN absent from Train-base catalog (mapped to 0)",
            "limitations": "First observed Train-base review is a retrospective ordering proxy, not product release or metadata publication time; does not measure metric inflation or resolve static metadata snapshot chronology.",
        },
        "datasets": rows,
        "manuscript_sentence": manuscript_sentence,
    }
    json_path = atomic_write_json(out / "temporal_audit.json", summary)
    manifest = {
        "work_package": "T01",
        "training": False,
        "inference": False,
        "outputs": {
            "temporal_audit.csv": sha256_file(csv_path),
            "temporal_audit.json": sha256_file(json_path),
        },
        "inputs": {
            r["dataset"]: {
                "reviews_sha256": r["reviews_sha256"],
                "manifest_sha256": r["manifest_sha256"],
                "statistics_sha256": r["statistics_sha256"],
            }
            for r in rows
        },
    }
    atomic_write_json(out / "audit_manifest.json", manifest)
    return summary
