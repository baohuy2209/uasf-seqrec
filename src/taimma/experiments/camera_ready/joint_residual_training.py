"""K4 / T10 (Optional opt-in, default off): Beauty joint-training seeds 43 and 44 if comparable to seed 42."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import pandas as pd

from metadata_pipeline.loader import load_catalog
from ...data.ingestion import Amazon2014Ingestor
from ...data.split import SequenceSplitter
from ..checkpoint2 import rank_frame
from ..checkpoint2_protocol import context_signature, validate_catalog_mapping
from .common import (
    SOURCES,
    atomic_write_csv,
    atomic_write_json,
    canonical_digest,
    create_package_freeze,
    exclusive_lock,
    sha256_file,
    verify_locked_env,
    verify_package_freeze,
)

JOINT_RESIDUAL_EXTRA_SEEDS = (43, 44)
EXPECTED_JOINT_RESIDUAL_SPEC = {
    "kind": "late",
    "sources": ["category", "brand", "title"],
    "embedding_dim": 64,
    "max_seq_len": 50,
    "dropout": 0.2,
    "source_dropout": 0.2,
    "all_off_probability": 0.2,
    "source_dropout_mode": "sample",
    "freeze_id": False,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
}


def inspect_joint_residual_comparability(diagnostics_root: Path) -> dict[str, Any]:
    """Verify historical K4 seed 42 spec/budget/origin before permitting optional 43/44."""
    joint_training_comparability = Path(diagnostics_root) / "beauty/jobs/K4/completed.json"
    if not joint_training_comparability.is_file():
        return {"comparable": False, "reason": f"Missing historical K4 completed.json: {joint_training_comparability}"}
    rec = json.loads(joint_training_comparability.read_text(encoding="utf-8"))
    spec = rec.get("spec", {})
    mismatches = {k: (v, spec.get(k)) for k, v in EXPECTED_JOINT_RESIDUAL_SPEC.items() if spec.get(k) != v}
    if int(spec.get("seed", -1)) != 42:
        mismatches["seed"] = (42, spec.get("seed"))
    if mismatches:
        return {"comparable": False, "reason": f"Historical K4 spec mismatches: {mismatches}"}
    return {
        "comparable": True,
        "historical_k4_path": str(joint_training_comparability),
        "historical_k4_val_ndcg_10": rec.get("val_ndcg_10"),
        "historical_k4_test_ndcg_10": rec.get("test_ndcg_10"),
        "historical_k4_best_epoch": rec.get("best_epoch"),
        "spec": spec,
    }


def fit_additional_joint_residual_models(
    diagnostics_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_training: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Opt-in only: fit Beauty joint-training seeds 43 and 44 under isolated camera_ready/k4/."""
    if not execute_training:
        raise RuntimeError("K4 fit requires --execute-training")
    comp = inspect_joint_residual_comparability(diagnostics_root)
    if not comp["comparable"]:
        raise RuntimeError(f"K4 comparability check failed: {comp['reason']}")

    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate, fit
    from ...training.trainer import set_seed
    from ..logger import ExperimentLogger

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    ds_root = Path(package_root) / "beauty"
    if (ds_root / "freeze.json").exists():
        raise RuntimeError("K4 package is frozen; fitting prohibited")
    ds_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ds_root / "protocol.lock.json", {"package": "k4", "dataset": "beauty", "seeds": list(JOINT_RESIDUAL_EXTRA_SEEDS), "historical_seed42": comp})

    meta_dir = Path(metadata_root) / "beauty"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Beauty")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=cfg["training"]["max_seq_len"], min_seq_len=5, protocol="four_segment").split(seqs)
    validate_catalog_mapping(pd.read_csv(meta_dir / "metadata.csv"), pd.read_csv(meta_dir / "item_map.csv"), split)
    attrs, masks = load_catalog(meta_dir)
    tr_cfg = cfg["training"]
    historical = json.loads((Path(diagnostics_root) / "beauty/protocol.lock.json").read_text())
    for key in ("epochs", "patience", "batch_size"):
        if historical["config"][key] != tr_cfg[key]:
            raise ValueError(f"K4 historical training budget differs on {key}")
    historical_data = json.loads((Path(diagnostics_root) / "beauty/jobs/K4/attempt_001/config.json").read_text())["data_signature"]
    from ...data.split import compute_file_sha256
    if (historical_data["train_base_sha256"] != context_signature(split.train_base_samples)
            or historical_data["val_sha256"] != context_signature(split.val_samples)
            or historical_data["metadata_manifest_sha256"] != sha256_file(meta_dir / "manifest.json")
            or historical_data["raw_reviews_sha256"] != compute_file_sha256(ingestor.resolve_paths()[0])):
        raise ValueError("K4 historical data/catalog/context mismatch")

    completed = {}
    for seed in JOINT_RESIDUAL_EXTRA_SEEDS:
        spec = ModelSpec("late", seed, sources=SOURCES, embedding_dim=64, max_seq_len=50, dropout=0.2, source_dropout=0.2, all_off_probability=0.2, source_dropout_mode="sample", freeze_id=False, learning_rate=0.001, weight_decay=0.0)
        job_dir = ds_root / "jobs" / f"late_joint_{seed}"
        done_path = job_dir / "completed.json"
        fp = canonical_digest({"spec": asdict(spec), "train_sha": context_signature(split.train_base_samples)})
        if done_path.is_file():
            rec = json.loads(done_path.read_text(encoding="utf-8"))
            if rec.get("fingerprint") != fp or rec.get("spec") != asdict(spec):
                # JSON encodes source tuples as lists.
                if rec.get("fingerprint") != fp or canonical_digest(rec.get("spec")) != canonical_digest(asdict(spec)):
                    raise ValueError(f"K4 completed job configuration mismatch for seed {seed}")
            if sha256_file(job_dir / rec["checkpoint"]) != rec["checkpoint_sha256"]:
                raise ValueError(f"K4 completed checkpoint SHA256 mismatch for seed {seed}")
            completed[seed] = rec
            continue
        with exclusive_lock(job_dir / "execution.lock"):
            attempt = job_dir / "attempt_001"
            attempt.mkdir(parents=True, exist_ok=True)
            set_seed(seed)
            model = build_model(spec, split.num_items, attrs)
            adapter = ModelAdapter(model, spec, attrs, masks, device=device)
            logger = ExperimentLogger(str(job_dir), str(job_dir / "unused.csv"))
            with logger.capture_output(attempt):
                hist = fit(adapter, split.train_base_samples, split.val_samples, attempt, int(tr_cfg["epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]))
                val_res = evaluate(adapter, split.val_samples, int(tr_cfg["batch_size"]))
            atomic_write_csv(attempt / "per_user_val.csv", rank_frame(val_res))
            atomic_write_json(attempt / "env.json", env_info)
            rec = {
                "seed": seed,
                "spec": asdict(spec),
                "fingerprint": fp,
                "checkpoint": "attempt_001/checkpoint.pt",
                "checkpoint_sha256": sha256_file(attempt / "checkpoint.pt"),
                "val_ndcg_10": float(val_res.ndcg_10),
                "best_epoch": int(hist.best_epoch),
            }
            atomic_write_json(done_path, rec, overwrite=False)
            completed[seed] = rec
    return completed


def freeze_joint_residual_training(repo: Path, package_root: Path, tag: str, config_path: Path) -> dict[str, Any]:
    ds_root = Path(package_root) / "beauty"
    deps = {f"late_joint_{s}": json.loads((ds_root / f"jobs/late_joint_{s}/completed.json").read_text())["checkpoint_sha256"] for s in JOINT_RESIDUAL_EXTRA_SEEDS}
    return create_package_freeze(
        repo=repo, package_root=ds_root, package="k4", dataset="beauty",
        protocol_lock_path=ds_root / "protocol.lock.json",
        declared_family=["late_joint"], seeds=list(JOINT_RESIDUAL_EXTRA_SEEDS),
        dependency_hashes=deps, tag=tag, config_path=config_path,
    )


def release_joint_residual_test(
    repo: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    if not execute_inference:
        raise RuntimeError("K4 release-test requires --execute-inference")
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate

    ds_root = Path(package_root) / "beauty"
    verify_package_freeze(repo, ds_root, Path(cfg["_config_path"]))
    release_dir = ds_root / "release"
    complete_path = release_dir / "release_complete.json"
    if complete_path.is_file():
        return json.loads(complete_path.read_text(encoding="utf-8"))

    verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    meta_dir = Path(metadata_root) / "beauty"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Beauty")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=cfg["training"]["max_seq_len"], min_seq_len=5, protocol="four_segment").split(seqs)
    attrs, masks = load_catalog(meta_dir)

    rows = []
    release_dir.mkdir(parents=True, exist_ok=True)
    for seed in JOINT_RESIDUAL_EXTRA_SEEDS:
        rec = json.loads((ds_root / f"jobs/late_joint_{seed}/completed.json").read_text(encoding="utf-8"))
        spec = ModelSpec(**{**rec["spec"], "sources": tuple(rec["spec"]["sources"])})
        model = build_model(spec, split.num_items, attrs)
        ckpt = torch.load(ds_root / f"jobs/late_joint_{seed}" / rec["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        adapter = ModelAdapter(model, spec, attrs, masks, device=device)
        df = rank_frame(evaluate(adapter, split.test_samples, int(cfg["training"]["batch_size"])))
        atomic_write_csv(release_dir / f"late_joint_{seed}_test.csv", df)
        rows.append({"seed": seed, "val_ndcg_10": rec["val_ndcg_10"], "test_ndcg_10": float(df["ndcg@10"].mean()), "origin": "post_review_opt_in"})
    atomic_write_csv(release_dir / "k4_extra_seeds_summary.csv", pd.DataFrame(rows))
    complete_doc = {"status": "COMPLETE", "package": "k4", "rows": rows}
    atomic_write_json(complete_path, complete_doc)
    return complete_doc
