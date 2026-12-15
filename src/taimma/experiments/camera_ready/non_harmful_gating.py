"""G3d / T07: Non-harmful gate supervision y = 1[delta_ce > -epsilon] on Beauty (seeds 42-46)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...data.ingestion import Amazon2014Ingestor
from ...data.split import SequenceSplitter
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

NON_HARMFUL_GATE_SEEDS = (42, 43, 44, 45, 46)
EXPECTED_FEATURE_COUNT = 83
ORIGINAL_TEST_ANCHORS = {
    "uasf": 0.052261,
    "all_fixed": 0.055508,
    "early_plus_meta": 0.061401,
}


def make_non_harmful_labels(deltas: Any, epsilon: float) -> np.ndarray:
    """Compute non-harmful gate labels 1[delta > -epsilon] with strict inequality and epsilon >= 0."""
    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("deltas must be a non-empty 1D array")
    if not np.isfinite(values).all():
        raise ValueError("deltas must be strictly finite")
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and nonnegative")
    return (values > -float(epsilon)).astype(np.float64)


def _load_verified_source_file(source_root: Path, rel: str, freeze_doc: Optional[dict[str, Any]] = None) -> bytes:
    expected = freeze_doc["files"].get(rel) if freeze_doc else None
    data, _ = read_verified_bytes(safe_path(source_root, rel), expected_sha256=expected, allow_lf_restore=True)
    return data


def _load_expected_freeze(source_root: Path, paper_root: Path) -> Optional[dict[str, Any]]:
    paper_freeze = paper_root / "run/freeze.json"
    if paper_freeze.is_file():
        return json.loads(paper_freeze.read_text(encoding="utf-8"))
    src_freeze = source_root / "freeze.json"
    if src_freeze.is_file():
        return json.loads(src_freeze.read_text(encoding="utf-8"))
    return None


def _verify_s1_and_id_checkpoints(source_root: Path, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    recs = {}
    for prefix in ("early_sd", "id"):
        job = f"{prefix}_{seed}"
        comp_path = source_root / f"beauty/jobs/{job}/completed.json"
        if not comp_path.is_file():
            raise FileNotFoundError(f"Missing completed.json for {job}: {comp_path}")
        rec = json.loads(comp_path.read_text(encoding="utf-8"))
        ckpt_rel = rec["checkpoint"]
        ckpt_path = safe_path(comp_path.parent, ckpt_rel)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint .pt on disk for {job}: {ckpt_path}")
        expected_sha = rec["artifacts"][ckpt_rel]
        if sha256_file(ckpt_path) != expected_sha:
            raise ValueError(f"Checkpoint SHA256 mismatch for {job}: {ckpt_path}")
        recs[prefix] = {"rec": rec, "checkpoint_path": ckpt_path, "sha256": expected_sha}
    return recs["early_sd"], recs["id"]


def _load_beauty_split_and_catalog(raw_root: Path, metadata_root: Path, max_seq_len: int = 50):
    from metadata_pipeline.loader import load_catalog
    from ..checkpoint2_protocol import validate_catalog_mapping

    meta_dir = Path(metadata_root) / "beauty"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Beauty")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=max_seq_len, min_seq_len=5, protocol="four_segment").split(seqs)
    split.train_meta_samples = [s for s in split.train_meta_samples if s.target > 0]
    validate_catalog_mapping(pd.read_csv(meta_dir / "metadata.csv"), pd.read_csv(meta_dir / "item_map.csv"), split)
    attrs, masks = load_catalog(meta_dir)
    return split, attrs, masks


def _load_separate_id_adapter(source_root: Path, seed: int, num_items: int, attrs: dict, masks: dict, device: str):
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model
    from ..memo0711 import SeparateID

    sd_info, id_info = _verify_s1_and_id_checkpoints(source_root, seed)
    sd_spec = ModelSpec(**{**sd_info["rec"]["spec"], "sources": tuple(sd_info["rec"]["spec"]["sources"])})
    id_spec = ModelSpec(**{**id_info["rec"]["spec"], "sources": tuple(id_info["rec"]["spec"]["sources"])})

    sd_model = build_model(sd_spec, num_items, attrs)
    sd_ckpt = torch.load(sd_info["checkpoint_path"], map_location="cpu", weights_only=True)
    sd_model.load_state_dict(sd_ckpt["model_state_dict"])

    id_model = build_model(id_spec, num_items, attrs)
    id_ckpt = torch.load(id_info["checkpoint_path"], map_location="cpu", weights_only=True)
    id_model.load_state_dict(id_ckpt["model_state_dict"])

    sd_adapter = ModelAdapter(sd_model, sd_spec, attrs, masks, device=device)
    id_adapter = ModelAdapter(id_model, id_spec, attrs, masks, device=device)
    sd_adapter.model.eval()
    id_adapter.model.eval()
    for p in sd_adapter.model.parameters():
        p.requires_grad = False
    for p in id_adapter.model.parameters():
        p.requires_grad = False
    return SeparateID(sd_adapter, id_adapter), sd_info["sha256"], id_info["sha256"]


def recover_train_meta_deltas(
    source_run_root: Path,
    paper_release_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Explicitly authorized Train-meta-only recovery via collect_ablations on verified frozen EarlySD."""
    if not execute_inference:
        raise RuntimeError("recover-train-meta-deltas requires --execute-inference")
    import torch
    from ...evaluation.checkpoint2_utility import collect_ablations

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    source_root = Path(source_run_root).resolve()
    paper_root = Path(paper_release_root).resolve()
    freeze_doc = _load_expected_freeze(source_root, paper_root)

    e0_e1_bytes = _load_verified_source_file(source_root, "beauty/selected_s2/e0_e1_CE.json", freeze_doc)
    e0_e1 = json.loads(e0_e1_bytes.decode("utf-8"))
    epsilons = {s: float(e0_e1["sources"][s]["stability"]["epsilon"]) for s in SOURCES}

    split, attrs, masks = _load_beauty_split_and_catalog(raw_root, metadata_root, cfg["training"]["max_seq_len"])
    recovery_dir = Path(package_root) / "beauty/recovered_deltas"
    recovery_dir.mkdir(parents=True, exist_ok=True)
    recovered_summary: dict[str, Any] = {}

    for seed in NON_HARMFUL_GATE_SEEDS:
        sep_adapter, sd_sha, _ = _load_separate_id_adapter(source_root, seed, split.num_items, attrs, masks, device)
        frame, _ = collect_ablations(
            sep_adapter,
            split.train_meta_samples,
            split,
            batch_size=int(cfg["training"]["batch_size"]),
            include_features=False,
            availability_aware=False,
            allow_oov=False,
        )
        # Verify row-for-row against archived labels.csv.
        orig_labels_bytes = _load_verified_source_file(
            source_root, f"beauty/per_seed_s2/early_sd_{seed}/labels.csv", freeze_doc
        )
        orig_labels = pd.read_csv(io.BytesIO(orig_labels_bytes), float_precision="round_trip").sort_values("user_idx").reset_index(drop=True)
        piv = frame.pivot(index="user_idx", columns="source_name", values="delta_ce").reset_index().sort_values("user_idx").reset_index(drop=True)
        if not np.array_equal(piv["user_idx"].to_numpy(), orig_labels["user_idx"].to_numpy()):
            raise ValueError(f"Recovered Train-meta user_idx differs from archived labels.csv at seed {seed}")
        for s in SOURCES:
            y_rec = (piv[s].to_numpy(dtype=np.float64) > epsilons[s]).astype(np.float64)
            y_orig = orig_labels[s].to_numpy(dtype=np.float64)
            if not np.array_equal(y_rec, y_orig):
                raise ValueError(f"Recovered Train-meta delta_ce disagrees with archived labels.csv at seed {seed}, source {s}")
        out_csv = recovery_dir / f"early_sd_{seed}_utility_both_labels.csv"
        atomic_write_csv(out_csv, frame)
        recovered_summary[f"early_sd_{seed}"] = {
            "path": str(out_csv),
            "sha256": sha256_file(out_csv),
            "early_sd_sha256": sd_sha,
            "rows": len(frame),
        }

    atomic_write_json(recovery_dir / "recovery_manifest.json", {
        "environment": env_info,
        "recovered_at_utc": pd.Timestamp.utcnow().isoformat(),
        "parity_with_archived_labels_verified": True,
        "seeds": recovered_summary,
    })
    return recovered_summary


def _resolve_raw_delta_file(
    source_root: Path,
    package_root: Path,
    deltas_root: Optional[Path],
    seed: int,
    freeze_doc: Optional[dict[str, Any]],
) -> tuple[pd.DataFrame, str, str]:
    """Locate and verify per-seed raw Train-meta delta_ce CSV; never substitute OOF or binary labels."""
    candidates: list[tuple[Path, Optional[str], str]] = []
    if deltas_root is not None:
        candidates.append((Path(deltas_root) / f"beauty/per_seed_s2/early_sd_{seed}/utility_both_labels.csv", None, "explicit_deltas_root"))
        candidates.append((Path(deltas_root) / f"early_sd_{seed}/utility_both_labels.csv", None, "explicit_deltas_root"))
    rel_src = f"beauty/per_seed_s2/early_sd_{seed}/utility_both_labels.csv"
    cache_path = source_root / f"beauty/per_seed_s2/early_sd_{seed}/alignment_cache.json"
    expected_sha = freeze_doc["files"].get(rel_src) if freeze_doc else None
    if expected_sha is None and cache_path.is_file():
        expected_sha = json.loads(cache_path.read_text(encoding="utf-8")).get("files", {}).get("utility_both_labels.csv")
    candidates.append((source_root / rel_src, expected_sha, "source_run_archive"))

    rec_path = Path(package_root) / f"beauty/recovered_deltas/early_sd_{seed}_utility_both_labels.csv"
    candidates.append((rec_path, None, "explicitly_recovered_train_meta"))

    for path, exp_sha, origin in candidates:
        if path.is_file():
            if origin == "explicitly_recovered_train_meta":
                recovery = json.loads((path.parent / "recovery_manifest.json").read_text(encoding="utf-8"))
                if recovery.get("parity_with_archived_labels_verified") is not True:
                    raise ValueError("Recovered delta parity has not been verified")
                exp_sha = recovery["seeds"][f"early_sd_{seed}"]["sha256"]
            elif origin == "explicit_deltas_root":
                exp_sha = expected_sha
            raw_bytes, prov = read_verified_bytes(path, expected_sha256=exp_sha, allow_lf_restore=True)
            df = pd.read_csv(io.BytesIO(raw_bytes), float_precision="round_trip")
            required = {"user_idx", "source_name", "delta_ce"}
            if not required.issubset(df.columns):
                raise ValueError(f"Delta CSV missing required columns {required}: {path}")
            if (df.empty or df.duplicated(["user_idx", "source_name"]).any()
                    or df["user_idx"].isna().any() or set(df["source_name"]) != set(SOURCES)
                    or len(df) != len(SOURCES) * df["user_idx"].nunique()
                    or not np.isfinite(df["delta_ce"].to_numpy(dtype=float)).all()):
                raise ValueError(f"Incomplete or invalid Train-meta deltas: {path}")
            return df, prov["verified_sha256"], origin

    raise FileNotFoundError(
        f"Missing raw Train-meta delta_ce file for seed {seed} ({source_root / rel_src}). "
        f"Expected SHA256={expected_sha}. Provide --deltas-root with verified server archive or run "
        f"--stage recover-train-meta-deltas --package g3d --execute-inference."
    )


def prepare_non_harmful_gate_labels(
    source_run_root: Path,
    paper_release_root: Path,
    package_root: Path,
    deltas_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Verify original labels/positive_labels parity and compute y_new = 1[delta_ce > -epsilon]."""
    source_root = Path(source_run_root).resolve()
    paper_root = Path(paper_release_root).resolve()
    freeze_doc = _load_expected_freeze(source_root, paper_root)

    status_doc = json.loads(_load_verified_source_file(source_root, "beauty/selected_s2/status.json", freeze_doc).decode("utf-8"))
    if status_doc.get("label_choice") != "CE" or status_doc.get("decision") != "GO":
        raise ValueError(f"Expected Beauty selected_s2 CE/GO, got {status_doc}")
    e0_e1_bytes = _load_verified_source_file(source_root, "beauty/selected_s2/e0_e1_CE.json", freeze_doc)
    e0_e1 = json.loads(e0_e1_bytes.decode("utf-8"))
    epsilons = {s: float(e0_e1["sources"][s]["stability"]["epsilon"]) for s in SOURCES}

    pos_bytes = _load_verified_source_file(source_root, "finalization/positive_labels.csv", freeze_doc)
    pos_df = pd.read_csv(io.BytesIO(pos_bytes), float_precision="round_trip")
    pos_lookup = {(int(r["seed"]), str(r["source"])): r for r in pos_df.to_dict("records")}

    ds_root = Path(package_root) / "beauty"
    labels_dir = ds_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    label_hashes: dict[str, str] = {}

    for seed in NON_HARMFUL_GATE_SEEDS:
        delta_df, delta_sha, delta_origin = _resolve_raw_delta_file(source_root, package_root, deltas_root, seed, freeze_doc)
        orig_bytes = _load_verified_source_file(source_root, f"beauty/per_seed_s2/early_sd_{seed}/labels.csv", freeze_doc)
        orig_df = pd.read_csv(io.BytesIO(orig_bytes), float_precision="round_trip").sort_values("user_idx").reset_index(drop=True)
        if orig_df["user_idx"].duplicated().any():
            raise ValueError(f"Duplicate user_idx in archived labels.csv for seed {seed}")

        if len(delta_df) != 3 * len(orig_df):
            raise ValueError(f"Expected 3*N rows in raw delta file for seed {seed}, got {len(delta_df)}")
        if delta_df.duplicated(["user_idx", "source_name"]).any():
            raise ValueError(f"Duplicate (user_idx, source_name) in raw delta file for seed {seed}")

        piv = delta_df.pivot(index="user_idx", columns="source_name", values="delta_ce")
        piv = piv.reindex(orig_df["user_idx"].to_numpy())
        for s in SOURCES:
            if s not in piv.columns or not np.isfinite(piv[s].to_numpy(dtype=np.float64)).all():
                raise ValueError(f"Missing or non-finite delta_ce for seed {seed}, source {s}")

        out_df = pd.DataFrame({"user_idx": orig_df["user_idx"].to_numpy(dtype=np.int64)})
        for s in SOURCES:
            d_arr = piv[s].to_numpy(dtype=np.float64)
            eps = epsilons[s]
            y_old = (d_arr > eps).astype(np.float64)
            stored_old = orig_df[s].to_numpy(dtype=np.float64)
            if not np.array_equal(y_old, stored_old):
                raise ValueError(f"Reconstructed y_old disagrees with archived labels.csv for seed {seed}, source {s}")

            pos_rec = pos_lookup[(seed, s)]
            if int(pos_rec["contexts"]) != len(y_old) or int(pos_rec["positive_count"]) != int(y_old.sum()):
                raise ValueError(f"positive_labels.csv count mismatch for seed {seed}, source {s}")

            y_new = make_non_harmful_labels(d_arr, eps)
            if np.any(y_new < y_old):
                raise AssertionError(f"Monotonicity violation y_new < y_old at seed {seed}, source {s}")

            changed_0_to_1 = int(np.sum((y_old == 0.0) & (y_new == 1.0)))
            changed_1_to_0 = int(np.sum((y_old == 1.0) & (y_new == 0.0)))
            eq_neg_eps = int(np.sum(d_arr == -eps))
            in_changed_band = int(np.sum((d_arr > -eps) & (d_arr <= eps)))
            out_df[s] = y_new

            summary_rows.append({
                "seed": seed,
                "source": s,
                "epsilon": eps,
                "contexts": len(d_arr),
                "old_positive_count": int(y_old.sum()),
                "old_positive_fraction": float(y_old.mean()),
                "new_positive_count": int(y_new.sum()),
                "new_positive_fraction": float(y_new.mean()),
                "changed_0_to_1_count": changed_0_to_1,
                "changed_1_to_0_count": changed_1_to_0,
                "equality_at_neg_epsilon_count": eq_neg_eps,
                "band_neg_eps_to_pos_eps_count": in_changed_band,
                "delta_source_origin": delta_origin,
                "delta_file_sha256": delta_sha,
            })

        # Keep column ordering explicit: user_idx, category, brand, title
        label_path = labels_dir / f"non_harmful_labels_seed_{seed}.csv"
        atomic_write_csv(label_path, out_df[["user_idx", "category", "brand", "title"]])
        label_hashes[str(seed)] = sha256_file(label_path)

    sum_df = pd.DataFrame(summary_rows)
    sum_path = atomic_write_csv(ds_root / "labels_by_seed_source.csv", sum_df)
    manifest = {
        "package": "g3d",
        "dataset": "beauty",
        "label_rule": "non_harmful_gt_neg_epsilon",
        "inequality": "delta_ce > -epsilon_m",
        "epsilons": epsilons,
        "e0_e1_ce_sha256": sha256_bytes_safe(e0_e1_bytes),
        "label_hashes_by_seed": label_hashes,
        "labels_by_seed_source_sha256": sha256_file(sum_path),
    }
    atomic_write_json(labels_dir / "labels_manifest.json", manifest)
    return manifest


def sha256_bytes_safe(data: bytes) -> str:
    from .common import sha256_bytes
    return sha256_bytes(data)


def lock_non_harmful_gate_protocol(
    source_run_root: Path,
    paper_release_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Lock non-harmful label rule, features, scaler policy, and S1/ID checkpoint hashes before fitting."""
    source_root = Path(source_run_root).resolve()
    paper_root = Path(paper_release_root).resolve()
    ds_root = Path(package_root) / "beauty"
    labels_manifest_path = ds_root / "labels/labels_manifest.json"
    if not labels_manifest_path.is_file():
        raise FileNotFoundError("Run --stage prepare --package g3d first")
    labels_manifest = json.loads(labels_manifest_path.read_text(encoding="utf-8"))
    freeze_doc = _load_expected_freeze(source_root, paper_root)

    s1_hashes: dict[str, dict[str, str]] = {}
    feature_hashes: dict[str, dict[str, str]] = {}
    ordered_feature_cols: Optional[list[str]] = None

    for seed in NON_HARMFUL_GATE_SEEDS:
        sd_info, id_info = _verify_s1_and_id_checkpoints(source_root, seed)
        s1_hashes[str(seed)] = {"early_sd": sd_info["sha256"], "id": id_info["sha256"]}
        feat_pair = {}
        for part in ("train_meta", "val"):
            rel = f"beauty/gate_features/early_sd_{seed}/{part}.csv"
            raw_bytes = _load_verified_source_file(source_root, rel, freeze_doc)
            df = pd.read_csv(io.BytesIO(raw_bytes), float_precision="round_trip")
            cols = sorted(c for c in df.columns if c.startswith("feat_"))
            if len(cols) != EXPECTED_FEATURE_COUNT:
                raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} feat_* columns in {rel}, got {len(cols)}")
            if ordered_feature_cols is None:
                ordered_feature_cols = cols
            elif ordered_feature_cols != cols:
                raise ValueError(f"Feature column mismatch in {rel}")
            feat_pair[part] = sha256_bytes_safe(raw_bytes)
        feature_hashes[str(seed)] = feat_pair

    lock_doc = {
        "schema_version": 1,
        "package": "g3d",
        "dataset": "beauty",
        "label_rule": "non_harmful_gt_neg_epsilon",
        "inequality": "delta_ce > -epsilon_m",
        "epsilons": labels_manifest["epsilons"],
        "e0_e1_ce_sha256": labels_manifest["e0_e1_ce_sha256"],
        "label_hashes_by_seed": labels_manifest["label_hashes_by_seed"],
        "s1_and_id_hashes": s1_hashes,
        "feature_hashes": feature_hashes,
        "feature_columns": ordered_feature_cols,
        "gate_hyperparameters": cfg["gate"],
        "training": cfg["training"],
        "seeds": list(NON_HARMFUL_GATE_SEEDS),
        "config_sha256": cfg["_config_sha256"],
    }
    lock_path = ds_root / "protocol.lock.json"
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if canonical_digest({k: v for k, v in existing.items() if k != "locked_at_utc"}) != canonical_digest(lock_doc):
            raise ValueError("Existing G3d protocol.lock.json differs from current specification")
        return existing
    lock_doc["locked_at_utc"] = pd.Timestamp.utcnow().isoformat()
    atomic_write_json(lock_path, lock_doc, overwrite=False)
    return lock_doc


def _gate_signature(lock_doc: dict[str, Any], seed: int) -> str:
    return canonical_digest({
        "package": "g3d",
        "seed": seed,
        "label_rule": lock_doc["label_rule"],
        "inequality": lock_doc["inequality"],
        "epsilons": lock_doc["epsilons"],
        "label_sha256": lock_doc["label_hashes_by_seed"][str(seed)],
        "s1_and_id": lock_doc["s1_and_id_hashes"][str(seed)],
        "features": lock_doc["feature_hashes"][str(seed)],
        "feature_columns": lock_doc["feature_columns"],
        "gate_hyperparameters": lock_doc["gate_hyperparameters"],
        "training": lock_doc["training"],
    })


def fit_non_harmful_gates(
    source_run_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_training: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Fit 5 new non-harmful contextual gates on Beauty Train-meta with frozen S1 & independent ID."""
    if not execute_training:
        raise RuntimeError("G3d fit requires --execute-training")
    import torch
    from ...training.selective_fusion import SelectiveGate, feature_matrix, gate_evaluate, train_gate
    from ...training.trainer import set_seed
    from ..checkpoint2 import rank_frame

    ds_root = Path(package_root) / "beauty"
    lock_path = ds_root / "protocol.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run --stage lock --package g3d first")
    if (ds_root / "freeze.json").exists():
        raise RuntimeError("G3d is frozen; gate fitting is prohibited")
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"

    source_root = Path(source_run_root).resolve()
    e0_e1 = json.loads((source_root / "beauty/selected_s2/e0_e1_CE.json").read_text(encoding="utf-8"))
    qualifying = list(e0_e1["qualifying_sources"])
    regimes = {s: e0_e1["sources"][s]["stability"]["stability_regime"] for s in qualifying}

    split, attrs, masks = _load_beauty_split_and_catalog(raw_root, metadata_root, cfg["training"]["max_seq_len"])
    columns = list(lock_doc["feature_columns"])
    gate_cfg = cfg["gate"]
    tr_cfg = cfg["training"]

    completed: dict[int, Any] = {}
    for seed in NON_HARMFUL_GATE_SEEDS:
        gate_dir = ds_root / "gates" / f"uasf_non_harmful_{seed}"
        done_path = gate_dir / "completed.json"
        sig = _gate_signature(lock_doc, seed)
        if done_path.is_file():
            rec = json.loads(done_path.read_text(encoding="utf-8"))
            if rec["signature"] != sig:
                raise ValueError(f"G3d gate signature mismatch at seed {seed}")
            completed[seed] = rec
            continue

        train_feats = pd.read_csv(source_root / f"beauty/gate_features/early_sd_{seed}/train_meta.csv")
        val_feats = pd.read_csv(source_root / f"beauty/gate_features/early_sd_{seed}/val.csv")
        labels_df = pd.read_csv(ds_root / f"labels/non_harmful_labels_seed_{seed}.csv")

        # Verify Train-meta scaling parity against original gate.pt if present.
        _, mean_chk, scale_chk = feature_matrix(
            train_feats.set_index("user_idx").loc[[s.user_idx for s in split.train_meta_samples]].reset_index(),
            columns,
        )
        orig_gate_done = source_root / f"beauty/gates/uasf_{seed}/completed.json"
        if orig_gate_done.is_file():
            orig_rec = json.loads(orig_gate_done.read_text(encoding="utf-8"))
            orig_pt = orig_gate_done.parent / orig_rec["attempt"] / "gate.pt"
            if orig_pt.is_file():
                orig_state = torch.load(orig_pt, map_location="cpu", weights_only=True)
                if orig_state["feature_columns"] != columns or not np.allclose(orig_state["feature_mean"], mean_chk, atol=1e-10) or not np.allclose(orig_state["feature_scale"], scale_chk, atol=1e-10):
                    raise ValueError(f"Scaler or feature column mismatch vs original gate.pt at seed {seed}")

        with exclusive_lock(gate_dir / "execution.lock"):
            attempt = gate_dir / f"attempt_{len(list(gate_dir.glob('attempt_*'))) + 1:03d}"
            attempt.mkdir(parents=True, exist_ok=True)
            set_seed(seed)
            sep_adapter, sd_sha, id_sha = _load_separate_id_adapter(source_root, seed, split.num_items, attrs, masks, device)
            pre_sd = {k: v.detach().cpu().clone() for k, v in sep_adapter.adapter.model.state_dict().items()}
            pre_id = {k: v.detach().cpu().clone() for k, v in sep_adapter.fallback.model.state_dict().items()}

            gate = SelectiveGate(
                len(columns),
                mode="contextual",
                regimes=regimes,
                hidden_dim=int(gate_cfg["hidden_dim"]),
                tau=float(gate_cfg["tau"]),
                kappa=float(gate_cfg["kappa"]),
            )
            gate, mean, scale, hist = train_gate(
                sep_adapter,
                gate,
                split.train_meta_samples,
                split.val_samples,
                train_feats,
                val_feats,
                labels_df,
                columns,
                attempt,
                epochs=int(tr_cfg["epochs"]),
                patience=int(tr_cfg["patience"]),
                batch_size=int(tr_cfg["batch_size"]),
                lr=float(tr_cfg["learning_rate"]),
                lambda_util=float(gate_cfg["lambda_util"]),
                lambda_sparse=float(gate_cfg["lambda_sparse"]),
                qualified_sources=qualifying,
            )

            for k, v in pre_sd.items():
                if not torch.equal(v, sep_adapter.adapter.model.state_dict()[k].detach().cpu()):
                    raise RuntimeError(f"Frozen EarlySD weight changed during G3d gate training: {k}")
            for k, v in pre_id.items():
                if not torch.equal(v, sep_adapter.fallback.model.state_dict()[k].detach().cpu()):
                    raise RuntimeError(f"Frozen fallback ID weight changed during G3d gate training: {k}")

            val_res = gate_evaluate(sep_adapter, gate, split.val_samples, val_feats, columns, mean, scale, int(tr_cfg["batch_size"]))
            atomic_write_csv(attempt / "per_user_val.csv", rank_frame(val_res))

            # Validation alpha summary (gate-only CPU/device pass).
            val_alpha_df, val_alpha_sum = _compute_gate_alpha(gate, val_feats, columns, mean, scale, seed, "val", device)
            atomic_write_csv(attempt / "val_alpha_per_user.csv", val_alpha_df)
            atomic_write_json(attempt / "val_alpha_summary.json", val_alpha_sum)
            atomic_write_json(attempt / "env.json", env_info)

            rec = {
                "package": "g3d",
                "seed": seed,
                "label_rule": "non_harmful_gt_neg_epsilon",
                "signature": sig,
                "attempt": attempt.name,
                "best_epoch": int(np.argmax([h["val_ndcg_10"] for h in hist])) + 1,
                "val_ndcg_10": float(val_res.ndcg_10),
                "val_recall_10": float(val_res.recall_10),
                "early_sd_sha256": sd_sha,
                "id_sha256": id_sha,
                "artifacts": {p.relative_to(gate_dir).as_posix(): sha256_file(p) for p in attempt.iterdir() if p.is_file()},
            }
            atomic_write_json(done_path, rec, overwrite=False)
            completed[seed] = rec
    return {"package": "g3d", "gates_completed": len(completed), "seeds": list(completed)}


def _compute_gate_alpha(gate, features_df: pd.DataFrame, columns: list[str], mean, scale, seed: int, split_name: str, device: str):
    import torch
    from ...training.selective_fusion import feature_matrix

    if features_df["user_idx"].duplicated().any():
        raise ValueError(f"Duplicate users in {split_name} features")
    x = feature_matrix(features_df, columns, np.asarray(mean), np.asarray(scale))[0]
    gate.eval()
    with torch.no_grad():
        alpha, beta = gate(
            torch.tensor(x, device=device),
            torch.tensor(features_df["group_idx"].to_numpy(), dtype=torch.long, device=device),
            torch.ones(len(features_df), 3, device=device),
            threshold=True,
        )
    a = alpha.detach().cpu().numpy()
    b = beta.detach().cpu().numpy()
    all_off = (a == 0.0).all(axis=1)
    rows = []
    for i, u in enumerate(features_df["user_idx"]):
        rows.append({
            "seed": seed,
            "split": split_name,
            "user_idx": int(u),
            "all_off": bool(all_off[i]),
            "beta_category": float(b[i, 0]),
            "beta_brand": float(b[i, 1]),
            "beta_title": float(b[i, 2]),
            "alpha_category": float(a[i, 0]),
            "alpha_brand": float(a[i, 1]),
            "alpha_title": float(a[i, 2]),
        })
    summaries = []
    for j, src in enumerate(SOURCES):
        summaries.append({
            "seed": seed,
            "split": split_name,
            "source": src,
            "contexts": int(len(features_df)),
            "mean_beta": float(b[:, j].mean()),
            "mean_alpha": float(a[:, j].mean()),
            "median_alpha": float(np.median(a[:, j])),
            "p10_alpha": float(np.quantile(a[:, j], 0.1)),
            "p90_alpha": float(np.quantile(a[:, j], 0.9)),
            "source_off_fraction": float((a[:, j] == 0.0).mean()),
            "all_off_count": int(all_off.sum()),
            "all_off_fraction": float(all_off.mean()),
        })
    return pd.DataFrame(rows), summaries


def freeze_non_harmful_gating(repo: Path, package_root: Path, tag: str, config_path: Path) -> dict[str, Any]:
    ds_root = Path(package_root) / "beauty"
    dep_hashes: dict[str, str] = {}
    for seed in NON_HARMFUL_GATE_SEEDS:
        done = ds_root / "gates" / f"uasf_non_harmful_{seed}" / "completed.json"
        if not done.is_file():
            raise FileNotFoundError(f"Missing G3d gate for seed {seed}")
        rec = json.loads(done.read_text(encoding="utf-8"))
        dep_hashes[f"gate_{seed}"] = rec["artifacts"][f"{rec['attempt']}/gate.pt"]
    return create_package_freeze(
        repo=repo,
        package_root=ds_root,
        package="g3d",
        dataset="beauty",
        protocol_lock_path=ds_root / "protocol.lock.json",
        declared_family=["uasf_non_harmful"],
        seeds=list(NON_HARMFUL_GATE_SEEDS),
        dependency_hashes=dep_hashes,
        tag=tag,
        config_path=config_path,
    )


def release_non_harmful_gate_test(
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
    """Single frozen Test release for G3d Beauty variant + comparison against archived original UASF."""
    if not execute_inference:
        raise RuntimeError("G3d release-test requires --execute-inference")
    import torch
    from ...training.selective_fusion import SelectiveGate, gate_evaluate
    from ..checkpoint2 import rank_frame

    ds_root = Path(package_root) / "beauty"
    verify_package_freeze(repo, ds_root, Path(cfg["_config_path"]))
    release_dir = ds_root / "release"
    complete_path = release_dir / "release_complete.json"
    if complete_path.is_file():
        existing = json.loads(complete_path.read_text(encoding="utf-8"))
        for rel, exp in existing["outputs_sha256"].items():
            if sha256_file(ds_root / rel) != exp:
                raise ValueError(f"G3d release artifact modified: {rel}")
        return existing

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    source_root = Path(source_run_root).resolve()
    paper_root = Path(paper_release_root).resolve()
    rel_complete = json.loads((source_root / "finalization/release_complete.json").read_text(encoding="utf-8"))
    e0_e1 = json.loads((source_root / "beauty/selected_s2/e0_e1_CE.json").read_text(encoding="utf-8"))
    regimes = {s: e0_e1["sources"][s]["stability"]["stability_regime"] for s in e0_e1["qualifying_sources"]}
    split, attrs, masks = _load_beauty_split_and_catalog(raw_root, metadata_root, cfg["training"]["max_seq_len"])
    gate_cfg = cfg["gate"]
    batch_size = int(cfg["training"]["batch_size"])

    with exclusive_lock(release_dir / "release.lock"):
        release_dir.mkdir(parents=True, exist_ok=True)
        metrics_rows: list[dict[str, Any]] = []
        alpha_rows: list[dict[str, Any]] = []
        variant_val: dict[int, pd.DataFrame] = {}
        variant_test: dict[int, pd.DataFrame] = {}
        orig_test: dict[int, pd.DataFrame] = {}
        orig_val: dict[int, pd.DataFrame] = {}

        for seed in NON_HARMFUL_GATE_SEEDS:
            gate_dir = ds_root / "gates" / f"uasf_non_harmful_{seed}"
            rec = json.loads((gate_dir / "completed.json").read_text(encoding="utf-8"))
            attempt_dir = gate_dir / rec["attempt"]
            val_df = parse_and_validate_ranks((attempt_dir / "per_user_val.csv").read_bytes(), num_items=split.num_items)
            variant_val[seed] = val_df

            # Verify Test features against original release_complete.json.
            tf_rel = f"beauty/gate_features/early_sd_{seed}/test.csv"
            tf_bytes, _ = read_verified_bytes(
                safe_path(source_root, tf_rel),
                expected_sha256=rel_complete["outputs_sha256"][tf_rel],
                allow_lf_restore=True,
            )
            test_feats = pd.read_csv(io.BytesIO(tf_bytes), float_precision="round_trip")

            gate_pt = torch.load(attempt_dir / "gate.pt", map_location=device, weights_only=True)
            cols = list(gate_pt["feature_columns"])
            gate = SelectiveGate(len(cols), "contextual", regimes, int(gate_cfg["hidden_dim"]), float(gate_cfg["tau"]), float(gate_cfg["kappa"]))
            gate.load_state_dict(gate_pt["model_state_dict"])
            gate.to(device)

            out_test_csv = release_dir / f"uasf_non_harmful_{seed}_per_user_test.csv"
            if out_test_csv.is_file():
                test_df = parse_and_validate_ranks(out_test_csv.read_bytes(), num_items=split.num_items)
            else:
                sep_adapter, _, _ = _load_separate_id_adapter(source_root, seed, split.num_items, attrs, masks, device)
                res = gate_evaluate(sep_adapter, gate, split.test_samples, test_feats, cols, np.array(gate_pt["feature_mean"]), np.array(gate_pt["feature_scale"]), batch_size)
                test_df = rank_frame(res)
                atomic_write_csv(out_test_csv, test_df)
            variant_test[seed] = test_df

            # Archived original UASF Val and Test ranks.
            orig_test_rel = f"beauty/gates/uasf_{seed}/per_user_test.csv"
            orig_test_bytes, _ = read_verified_bytes(
                safe_path(source_root, orig_test_rel),
                expected_sha256=rel_complete["outputs_sha256"][orig_test_rel],
                allow_lf_restore=True,
            )
            orig_test[seed] = parse_and_validate_ranks(orig_test_bytes, num_items=split.num_items)

            orig_val_path = source_root / f"beauty/gates/uasf_{seed}/per_user_val.csv"
            if orig_val_path.is_file():
                orig_val[seed] = parse_and_validate_ranks(orig_val_path.read_bytes(), num_items=split.num_items)

            # Alpha distributions (val + test for variant).
            val_alpha_sum = json.loads((attempt_dir / "val_alpha_summary.json").read_text(encoding="utf-8"))
            alpha_rows.extend([{"model": "uasf_non_harmful", **r} for r in val_alpha_sum])
            test_alpha_df, test_alpha_sum = _compute_gate_alpha(gate, test_feats, cols, gate_pt["feature_mean"], gate_pt["feature_scale"], seed, "test", device)
            atomic_write_csv(release_dir / f"uasf_non_harmful_{seed}_test_alpha_per_user.csv", test_alpha_df)
            alpha_rows.extend([{"model": "uasf_non_harmful", **r} for r in test_alpha_sum])

            metrics_rows.append({
                "seed": seed,
                "method": "uasf_non_harmful",
                "val_ndcg10": float(val_df["ndcg@10"].mean()),
                "val_recall10": float(val_df["recall@10"].mean()),
                "test_ndcg10": float(test_df["ndcg@10"].mean()),
                "test_recall10": float(test_df["recall@10"].mean()),
            })
            metrics_rows.append({
                "seed": seed,
                "method": "uasf_original",
                "val_ndcg10": float(orig_val[seed]["ndcg@10"].mean()) if seed in orig_val else None,
                "val_recall10": float(orig_val[seed]["recall@10"].mean()) if seed in orig_val else None,
                "test_ndcg10": float(orig_test[seed]["ndcg@10"].mean()),
                "test_recall10": float(orig_test[seed]["recall@10"].mean()),
            })

        # Add archived original validation alpha for context.
        orig_alpha_path = paper_root / "run/finalization/validation_alpha_summary.csv"
        if orig_alpha_path.is_file():
            orig_alpha_df = pd.read_csv(orig_alpha_path)
            for r in orig_alpha_df.to_dict("records"):
                alpha_rows.append({
                    "model": "uasf_original",
                    "seed": int(r["seed"]),
                    "split": "val",
                    "source": r["source"],
                    "contexts": int(r["users"]),
                    "mean_beta": float(r["mean_beta"]),
                    "mean_alpha": float(r["mean_alpha"]),
                    "median_alpha": float(r["median_alpha"]),
                    "p10_alpha": float(r["p10_alpha"]),
                    "p90_alpha": float(r["p90_alpha"]),
                    "source_off_fraction": float(r["source_off_fraction"]),
                    "all_off_count": int(round(float(r["all_off_fraction"]) * int(r["users"]))),
                    "all_off_fraction": float(r["all_off_fraction"]),
                })

        metrics_df = pd.DataFrame(metrics_rows)
        summary_rows = []
        for method in ("uasf_non_harmful", "uasf_original"):
            sub = metrics_df[metrics_df["method"] == method]
            summary_rows.append({
                "method": method,
                "n_seeds": 5,
                "val_ndcg10_mean": float(sub["val_ndcg10"].mean()) if sub["val_ndcg10"].notna().all() else None,
                "val_ndcg10_sd": float(sub["val_ndcg10"].std(ddof=1)) if sub["val_ndcg10"].notna().all() else None,
                "test_ndcg10_mean": float(sub["test_ndcg10"].mean()),
                "test_ndcg10_sd": float(sub["test_ndcg10"].std(ddof=1)),
                "test_recall10_mean": float(sub["test_recall10"].mean()),
                "test_recall10_sd": float(sub["test_recall10"].std(ddof=1)),
            })

        paired_test = paired_user_bootstrap(
            variant_test, orig_test, reps=cfg["statistics"]["bootstrap_reps"], seed=cfg["statistics"]["bootstrap_seed"]
        )
        paired_rows = [{"split": "test", "contrast": "uasf_non_harmful minus uasf_original", **paired_test}]
        if len(orig_val) == len(NON_HARMFUL_GATE_SEEDS):
            paired_val = paired_user_bootstrap(
                variant_val, orig_val, reps=cfg["statistics"]["bootstrap_reps"], seed=cfg["statistics"]["bootstrap_seed"]
            )
            paired_rows.append({"split": "val", "contrast": "uasf_non_harmful minus uasf_original", **paired_val})

        atomic_write_csv(release_dir / "gate_metrics_by_seed.csv", metrics_df)
        atomic_write_csv(release_dir / "gate_summary.csv", pd.DataFrame(summary_rows))
        atomic_write_csv(release_dir / "gate_alpha_by_seed_source_split.csv", pd.DataFrame(alpha_rows))
        atomic_write_csv(release_dir / "paired_comparisons.csv", pd.DataFrame([
            {
                "split": r["split"],
                "contrast": r["contrast"],
                "estimate": r["estimate"],
                "seed_sd": r["seed_sd"],
                "ci_lower": r["ci_lower"],
                "ci_upper": r["ci_upper"],
                "ci_status": r["ci_status"],
                "users": r["users"],
            }
            for r in paired_rows
        ]))

        outputs_sha = {
            p.relative_to(ds_root).as_posix(): sha256_file(p)
            for p in sorted(release_dir.iterdir())
            if p.is_file() and p.name != "release_complete.json" and not p.name.endswith(".lock")
        }
        complete_doc = {
            "status": "COMPLETE",
            "package": "g3d",
            "dataset": "beauty",
            "original_framing_unchanged": "F2",
            "freeze_sha256": sha256_file(ds_root / "freeze.json"),
            "environment": env_info,
            "archived_context_anchors": ORIGINAL_TEST_ANCHORS,
            "outputs_sha256": outputs_sha,
        }
        atomic_write_json(complete_path, complete_doc)
        return complete_doc
