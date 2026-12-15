"""G3c / T06 (P3 opt-in): Sports Early CBT with Brand shuffled during training (seeds 42-44)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metadata_pipeline.build_training_contrasts import generate_shuffled_contrasts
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
    paired_user_bootstrap,
    parse_and_validate_ranks,
    read_verified_bytes,
    safe_path,
    sha256_file,
    verify_locked_env,
    verify_package_freeze,
)

SPORTS_BRAND_SHUFFLE_SEEDS = (42, 43, 44)


def prepare_sports_brand_permutations(
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    max_seq_len: int = 50,
) -> dict[str, Any]:
    """Generate and verify per-seed Brand-only permutations on Sports Train-base catalog."""
    meta_dir = Path(metadata_root) / "sports"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Sports_and_Outdoors")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=max_seq_len, min_seq_len=5, protocol="four_segment").split(seqs)
    meta_df = pd.read_csv(meta_dir / "metadata.csv")
    avail_df = pd.read_csv(meta_dir / "availability_mask.csv")
    validate_catalog_mapping(meta_df, pd.read_csv(meta_dir / "item_map.csv"), split)

    ds_root = Path(package_root) / "sports"
    contrasts_dir = ds_root / "contrasts"
    contrasts_dir.mkdir(parents=True, exist_ok=True)
    # Use generate_shuffled_contrasts then retain Brand-only manifests cleanly.
    full_manifest = generate_shuffled_contrasts(meta_df, avail_df, list(SPORTS_BRAND_SHUFFLE_SEEDS), contrasts_dir)

    orig_attrs, orig_masks = load_catalog(meta_dir)
    brand_manifest: dict[str, Any] = {}
    for seed in SPORTS_BRAND_SHUFFLE_SEEDS:
        perm_path = contrasts_dir / "shuffled" / f"perm_brand_seed_{seed}.csv"
        shuf_attrs, shuf_masks = load_catalog(meta_dir, permutation_files={"brand": perm_path})
        import torch
        if not torch.equal(shuf_attrs["category"], orig_attrs["category"]) or not torch.equal(shuf_attrs["title"], orig_attrs["title"]):
            raise AssertionError("Brand shuffle modified Category or Title tensors")
        for s in SOURCES:
            if not torch.equal(shuf_masks[s], orig_masks[s]):
                raise AssertionError(f"Brand shuffle modified mask for {s}")
        # Verify Brand marginal frequencies are strictly preserved.
        orig_vals, orig_cnts = torch.unique(orig_attrs["brand"], return_counts=True)
        shuf_vals, shuf_cnts = torch.unique(shuf_attrs["brand"], return_counts=True)
        if not torch.equal(orig_vals, shuf_vals) or not torch.equal(orig_cnts, shuf_cnts):
            raise AssertionError("Brand shuffle altered marginal frequency distribution")
        brand_manifest[f"brand_seed_{seed}"] = full_manifest[f"brand_seed_{seed}"]

    atomic_write_json(ds_root / "brand_permutations_manifest.json", brand_manifest)
    atomic_write_json(ds_root / "protocol.lock.json", {
        "schema_version": 1,
        "package": "g3c",
        "dataset": "sports",
        "seeds": list(SPORTS_BRAND_SHUFFLE_SEEDS),
        "control": "brand_shuffled_during_training_only",
        "brand_permutations": brand_manifest,
    })
    return brand_manifest


def fit_sports_brand_shuffle_models(
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_training: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    if not execute_training:
        raise RuntimeError("G3c fit requires --execute-training")
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate, fit
    from ...training.trainer import set_seed
    from ..logger import ExperimentLogger

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    ds_root = Path(package_root) / "sports"
    if (ds_root / "freeze.json").exists():
        raise RuntimeError("G3c is frozen; fitting prohibited")
    meta_dir = Path(metadata_root) / "sports"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Sports_and_Outdoors")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=cfg["training"]["max_seq_len"], min_seq_len=5, protocol="four_segment").split(seqs)
    tr_cfg = cfg["training"]

    completed = {}
    for seed in SPORTS_BRAND_SHUFFLE_SEEDS:
        perm_path = ds_root / f"contrasts/shuffled/perm_brand_seed_{seed}.csv"
        shuf_attrs, shuf_masks = load_catalog(meta_dir, permutation_files={"brand": perm_path})
        spec = ModelSpec("early", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.0, all_off_probability=0.0, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"])
        job_dir = ds_root / "jobs" / f"early_CBT_brand_shuffled_{seed}"
        done_path = job_dir / "completed.json"
        fp = canonical_digest({"spec": asdict(spec), "perm_sha": sha256_file(perm_path), "train_sha": context_signature(split.train_base_samples)})
        if done_path.is_file():
            rec = json.loads(done_path.read_text(encoding="utf-8"))
            if rec["fingerprint"] != fp:
                raise ValueError(f"G3c job fingerprint mismatch at seed {seed}")
            completed[seed] = rec
            continue
        with exclusive_lock(job_dir / "execution.lock"):
            attempt = job_dir / "attempt_001"
            attempt.mkdir(parents=True, exist_ok=True)
            set_seed(seed)
            model = build_model(spec, split.num_items, shuf_attrs)
            adapter = ModelAdapter(model, spec, shuf_attrs, shuf_masks, device=device)
            logger = ExperimentLogger(str(job_dir), str(job_dir / "unused.csv"))
            with logger.capture_output(attempt):
                hist = fit(adapter, split.train_base_samples, split.val_samples, attempt, int(tr_cfg["epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]))
                val_res = evaluate(adapter, split.val_samples, int(tr_cfg["batch_size"]))
            atomic_write_csv(attempt / "per_user_val.csv", rank_frame(val_res))
            atomic_write_json(attempt / "env.json", env_info)
            rec = {
                "seed": seed,
                "spec": asdict(spec),
                "perm_sha256": sha256_file(perm_path),
                "fingerprint": fp,
                "checkpoint": "attempt_001/checkpoint.pt",
                "checkpoint_sha256": sha256_file(attempt / "checkpoint.pt"),
                "val_ndcg_10": float(val_res.ndcg_10),
                "best_epoch": int(hist.best_epoch),
            }
            atomic_write_json(done_path, rec, overwrite=False)
            completed[seed] = rec
    return completed


def freeze_sports_brand_shuffling(repo: Path, package_root: Path, tag: str, config_path: Path) -> dict[str, Any]:
    ds_root = Path(package_root) / "sports"
    deps = {f"early_CBT_brand_shuffled_{s}": json.loads((ds_root / f"jobs/early_CBT_brand_shuffled_{s}/completed.json").read_text())["checkpoint_sha256"] for s in SPORTS_BRAND_SHUFFLE_SEEDS}
    return create_package_freeze(
        repo=repo, package_root=ds_root, package="g3c", dataset="sports",
        protocol_lock_path=ds_root / "protocol.lock.json",
        declared_family=["early_CBT_brand_shuffled"], seeds=list(SPORTS_BRAND_SHUFFLE_SEEDS),
        dependency_hashes=deps, tag=tag, config_path=config_path,
    )


def release_sports_brand_shuffle_test(
    repo: Path,
    source_run_root: Path,
    paper_release_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    if not execute_inference:
        raise RuntimeError("G3c release-test requires --execute-inference")
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model, evaluate

    ds_root = Path(package_root) / "sports"
    verify_package_freeze(repo, ds_root, Path(cfg["_config_path"]))
    release_dir = ds_root / "release"
    complete_path = release_dir / "release_complete.json"
    if complete_path.is_file():
        return json.loads(complete_path.read_text(encoding="utf-8"))

    verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    meta_dir = Path(metadata_root) / "sports"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Sports_and_Outdoors")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=cfg["training"]["max_seq_len"], min_seq_len=5, protocol="four_segment").split(seqs)
    freeze_doc = json.loads((Path(paper_release_root) / "run/freeze.json").read_text(encoding="utf-8"))

    with exclusive_lock(release_dir / "release.lock"):
        release_dir.mkdir(parents=True, exist_ok=True)
        shuf_frames: dict[int, pd.DataFrame] = {}
        auth_frames: dict[int, pd.DataFrame] = {}
        seed_rows = []
        for seed in SPORTS_BRAND_SHUFFLE_SEEDS:
            perm_path = ds_root / f"contrasts/shuffled/perm_brand_seed_{seed}.csv"
            shuf_attrs, shuf_masks = load_catalog(meta_dir, permutation_files={"brand": perm_path})
            rec = json.loads((ds_root / f"jobs/early_CBT_brand_shuffled_{seed}/completed.json").read_text(encoding="utf-8"))
            spec = ModelSpec(**{**rec["spec"], "sources": tuple(rec["spec"]["sources"])})
            model = build_model(spec, split.num_items, shuf_attrs)
            ckpt = torch.load(ds_root / f"jobs/early_CBT_brand_shuffled_{seed}" / rec["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            adapter = ModelAdapter(model, spec, shuf_attrs, shuf_masks, device=device)
            if not torch.equal(adapter.attrs["brand"], shuf_attrs["brand"].to(device)):
                raise AssertionError("Adapter did not retain shuffled Brand tensors after reload")
            s_df = rank_frame(evaluate(adapter, split.test_samples, int(cfg["training"]["batch_size"])))
            atomic_write_csv(release_dir / f"early_CBT_brand_shuffled_{seed}_test.csv", s_df)
            shuf_frames[seed] = s_df

            # Verified archived authentic Sports early_CBT_{seed}.
            auth_comp_rel = f"sports/jobs/early_CBT_{seed}/completed.json"
            auth_comp = json.loads(read_verified_bytes(safe_path(source_run_root, auth_comp_rel), freeze_doc["files"][auth_comp_rel])[0].decode("utf-8"))
            auth_rank_rel = f"sports/jobs/early_CBT_{seed}/" + (Path(auth_comp["checkpoint"]).parent / "per_user_test.csv").as_posix()
            auth_bytes, _ = read_verified_bytes(safe_path(source_run_root, auth_rank_rel), freeze_doc["files"][auth_rank_rel])
            a_df = parse_and_validate_ranks(auth_bytes, num_items=split.num_items)
            auth_frames[seed] = a_df
            seed_rows.append({
                "seed": seed,
                "authentic_test_ndcg10": float(a_df["ndcg@10"].mean()),
                "brand_shuffled_test_ndcg10": float(s_df["ndcg@10"].mean()),
                "shuffled_minus_authentic": float(s_df["ndcg@10"].mean() - a_df["ndcg@10"].mean()),
            })

        ci_doc = paired_user_bootstrap(shuf_frames, auth_frames, reps=cfg["statistics"]["bootstrap_reps"], seed=cfg["statistics"]["bootstrap_seed"])
        atomic_write_csv(release_dir / "g3c_by_seed.csv", pd.DataFrame(seed_rows))
        atomic_write_json(release_dir / "g3c_paired_ci.json", {
            "contrast": "shuffled_minus_authentic",
            "dataset": "sports",
            "model": "early_CBT_no_sd",
            "source": "brand",
            **ci_doc,
        })
        complete_doc = {
            "status": "COMPLETE",
            "package": "g3c",
            "outputs_sha256": {
                p.relative_to(ds_root).as_posix(): sha256_file(p)
                for p in sorted(release_dir.iterdir())
                if p.is_file() and p.name != "release_complete.json" and not p.name.endswith(".lock")
            },
        }
        atomic_write_json(complete_path, complete_doc)
        return complete_doc
