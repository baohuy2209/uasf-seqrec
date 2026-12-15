"""G3b / T08: Joint item-level metadata missingness (inference-only across Beauty, Sports, Toys)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metadata_pipeline.loader import load_catalog
from ...data.ingestion import Amazon2014Ingestor
from ...data.split import SequenceSplitter
from ...paths import resolve_project_path
from ..checkpoint2 import rank_frame
from ..checkpoint2_protocol import context_signature, validate_catalog_mapping
from ..memo0711_robustness import tensor_sha
from .common import (
    DATASET_KEYS,
    SOURCES,
    atomic_write_csv,
    atomic_write_json,
    canonical_digest,
    load_archived_job_record,
    exclusive_lock,
    parse_and_validate_ranks,
    read_verified_bytes,
    safe_path,
    sha256_file,
    verify_locked_env,
)

JOINT_MISSINGNESS_SEEDS = (42, 43, 44)
JOINT_MISSINGNESS_MODELS = ("early_CBT", "early_sd")
JOINT_MISSINGNESS_RATES = (0.0, 0.2, 0.4, 0.6, 0.8)


def make_joint_item_mask(
    original: dict[str, Any],
    rate: float,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame, str]:
    """Select round(rate * N) catalog rows via ONE shared permutation across C, B, and T."""
    import torch

    if not 0.0 <= float(rate) <= 1.0:
        raise ValueError(f"Invalid missingness rate: {rate}")
    for s in SOURCES:
        if s not in original:
            raise ValueError(f"Missing original mask for source '{s}'")
    lengths = {len(original[s]) for s in SOURCES}
    if len(lengths) != 1:
        raise ValueError(f"Original masks have inconsistent catalog lengths: {lengths}")
    num_items = next(iter(lengths))
    if num_items < 1:
        raise ValueError("Catalog must be non-empty")

    perm = np.random.default_rng(int(seed)).permutation(num_items)
    perm_digest = canonical_digest(perm.tolist())
    k_select = int(round(float(rate) * num_items))
    selected = np.zeros(num_items, dtype=bool)
    if k_select > 0:
        selected[perm[:k_select]] = True

    active: dict[str, torch.Tensor] = {}
    table_cols: dict[str, Any] = {
        "model_item_id": np.arange(1, num_items + 1, dtype=np.int64),
        "selected_for_joint_mask": selected.astype(np.int64),
    }
    for s in SOURCES:
        base = original[s].detach().cpu().numpy().reshape(-1)
        if not np.isfinite(base).all() or not np.isin(base, [0, 1]).all():
            raise ValueError(f"Original availability mask for {s} must be binary")
        base_bool = base > 0
        eff_bool = base_bool & (~selected)
        if np.any(eff_bool & (~base_bool)):
            raise AssertionError("Effective mask resurrected naturally missing metadata")
        active[s] = torch.tensor(eff_bool.astype(np.float32), dtype=torch.float32)
        table_cols[f"original_{s}"] = base_bool.astype(np.int64)
        table_cols[f"effective_{s}"] = eff_bool.astype(np.int64)

    return active, pd.DataFrame(table_cols), perm_digest


def probe_joint_adapter(
    adapter,
    ids,
    intended: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """Verify BOTH history encode_context and candidate score_full_catalog receive exact joint masks."""
    import torch
    from ...training.multimodal_trainer import gather_source_sequences

    adapter.model.eval()
    ids_dev = ids.to(adapter.device)
    model = adapter.model
    prev_masks = {s: v.clone() for s, v in adapter.masks.items()}
    intended_dev = {s: v.to(adapter.device) for s, v in intended.items()}

    # Always disable SeparateID fallback for G3b missingness (no fallback on missing metadata).
    prev_fallback = getattr(adapter, "use_id_fallback", None)
    if prev_fallback is not None:
        adapter.use_id_fallback = False

    calls = {"history": 0, "candidate": 0}
    observed: dict[str, Any] = {}
    original_encode = model.encode_context
    original_score = model.score_full_catalog
    had_encode = "encode_context" in model.__dict__
    had_score = "score_full_catalog" in model.__dict__

    def _check_equal(actual, expected, label: str):
        if actual is None or actual.shape != expected.shape or not torch.equal(actual, expected):
            raise ValueError(f"G3b effective mask/tensor mismatch at {label}")

    try:
        adapter.masks = intended_dev
        expected_history = gather_source_sequences(ids_dev, adapter.attrs, adapter.masks)
        idx = (ids_dev - 1).clamp(min=0)

        def encode(*args, **kwargs):
            calls["history"] += 1
            for src in SOURCES:
                exp_mask = intended_dev[src][idx] * (ids_dev > 0)
                _check_equal(kwargs.get(f"{src}_mask"), exp_mask, f"history {src}_mask")
                field = {"category": "category_ids", "brand": "brand_ids", "title": "title_features"}[src]
                _check_equal(kwargs.get(field), expected_history[src], f"history {field}")
                observed[f"history_{src}_mask_sha256"] = tensor_sha(kwargs[f"{src}_mask"])
                observed[f"history_{src}_values_sha256"] = tensor_sha(kwargs[field])
            return original_encode(*args, **kwargs)

        def score(*args, **kwargs):
            calls["candidate"] += 1
            for src in SOURCES:
                _check_equal(kwargs.get(f"catalog_{src}_mask"), intended_dev[src], f"candidate catalog_{src}_mask")
                observed[f"candidate_{src}_mask_sha256"] = tensor_sha(kwargs[f"catalog_{src}_mask"])
            return original_score(*args, **kwargs)

        model.encode_context = encode
        model.score_full_catalog = score
        with torch.no_grad():
            scores = adapter.predict(ids_dev, adapter.weights(len(ids_dev)))
        if calls != {"history": 1, "candidate": 1}:
            raise ValueError(f"Expected 1 history and 1 candidate call, observed {calls}")
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite logits observed in G3b probe")
        return {
            "calls": calls,
            "effective_mask_verified": True,
            "input_sha256": tensor_sha(ids_dev),
            "logits_sha256": tensor_sha(scores),
            "shape": list(scores.shape),
            **observed,
        }, scores.detach().cpu().numpy().copy()
    finally:
        if had_encode:
            model.encode_context = original_encode
        elif "encode_context" in model.__dict__:
            delattr(model, "encode_context")
        if had_score:
            model.score_full_catalog = original_score
        elif "score_full_catalog" in model.__dict__:
            delattr(model, "score_full_catalog")
        adapter.masks = prev_masks
        if prev_fallback is not None:
            adapter.use_id_fallback = prev_fallback


def _select_probe_batch(samples, attrs, masks, selected_mask: np.ndarray, batch_size: int):
    """Select a deterministic batch containing at least one selected history item when possible."""
    from ...training.checkpoint2_trainer import batches

    first_batch = None
    for b in batches(samples, attrs, masks, batch_size):
        if first_batch is None:
            first_batch = b
        if not np.any(selected_mask):
            return b
        seq_np = b["item_seqs"].numpy()
        valid = seq_np > 0
        if np.any(valid & selected_mask[(seq_np - 1).clip(min=0)]):
            return b
    return first_batch


def _load_early_adapter(
    source_root: Path, dataset: str, job: str, attrs: dict, masks: dict, device: str,
    frozen: dict[str, str] | None = None,
):
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model

    job_dir = source_root / dataset / "jobs" / job
    rec = load_archived_job_record(source_root, dataset, job, frozen)
    ckpt_rel = rec["checkpoint"]
    ckpt_path = safe_path(job_dir, ckpt_rel)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint .pt for {dataset}/{job}: {ckpt_path}")
    exp_sha = rec["artifacts"][ckpt_rel]
    if sha256_file(ckpt_path) != exp_sha:
        raise ValueError(f"Checkpoint SHA256 mismatch for {dataset}/{job}")
    spec = ModelSpec(**{**rec["spec"], "sources": tuple(rec["spec"]["sources"])})
    if spec.kind != "early" or spec.seed != int(job.rsplit("_", 1)[1]) or tuple(spec.sources) != SOURCES:
        raise ValueError(f"Unexpected frozen Early specification for {dataset}/{job}")
    model = build_model(spec, len(masks["category"]), attrs)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "spec" in ckpt and canonical_digest(ckpt["spec"]) != canonical_digest(rec["spec"]):
        raise ValueError(f"Checkpoint specification mismatch for {dataset}/{job}")
    model.load_state_dict(ckpt["model_state_dict"])
    adapter = ModelAdapter(model, spec, attrs, masks, device=device)
    adapter.model.eval()
    return adapter, exp_sha, rec


def _zero_rate_reference(
    source_root: Path, frozen: dict[str, str], dataset: str, job: str,
    checkpoint_sha: str, contexts_sha: str, num_items: int,
) -> tuple[pd.DataFrame, str]:
    """Use archived clean ranks or the same checkpoint's verified zero-mask evidence."""
    job_rel = f"{dataset}/jobs/{job}"

    def verified(relative: str) -> bytes:
        if not frozen.get(relative):
            raise ValueError(f"Missing freeze binding for {relative}")
        path = safe_path(source_root, relative)
        if path.is_file():
            return read_verified_bytes(path, frozen[relative])[0]
        archive = resolve_project_path("configs/experiments/camera_ready_v3_zero_references.zip")
        with zipfile.ZipFile(archive) as bundle:
            try:
                raw = bundle.read(relative)
            except KeyError as exc:
                raise FileNotFoundError(f"No archived zero-mask reference for {relative}") from exc
        from .common import sha256_bytes
        if sha256_bytes(raw) != frozen[relative]:
            raise ValueError(f"Bundled zero-mask reference SHA256 mismatch: {relative}")
        return raw

    rec = load_archived_job_record(source_root, dataset, job, frozen)
    checkpoint = rec["checkpoint"]
    if frozen.get(f"{job_rel}/{checkpoint}") != checkpoint_sha:
        raise ValueError(f"Checkpoint differs from frozen model for {dataset}/{job}")
    direct = f"{job_rel}/{(Path(checkpoint).parent / 'per_user_test.csv').as_posix()}"
    if frozen.get(direct):
        return parse_and_validate_ranks(verified(direct), num_items, direct), direct

    # Memo 0711 identifies an Early model by both checkpoint hashes, even at full weight.
    seed = int(job.rsplit("_", 1)[1])
    id_job = f"{dataset}/jobs/id_{seed}"
    id_rec = load_archived_job_record(source_root, dataset, f"id_{seed}", frozen)
    fallback_sha = frozen.get(f"{id_job}/{id_rec['checkpoint']}")
    if not fallback_sha:
        raise ValueError(f"Unbound ID fallback for {dataset}/{job}")
    expected_model = canonical_digest(dict(early=checkpoint_sha, fallback=fallback_sha, policy="separate_ID_0711"))
    for source in SOURCES:
        prefix = f"{dataset}/robustness_evidence_v3/{job}/{source}_0.00"
        relative = f"{prefix}/per_user_test.csv"
        if relative not in frozen:
            continue
        try:
            manifest = json.loads(verified(f"{prefix}/manifest.json"))
        except FileNotFoundError:
            continue
        signature = manifest["signature"]
        expected = dict(job=job, seed=seed, source=source, missing_rate=0.0,
                        contexts_sha256=contexts_sha, model=expected_model)
        if any(signature.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Zero-mask evidence signature mismatch: {prefix}")
        if manifest["files"].get(relative.split("/", 1)[1]) != frozen.get(relative):
            raise ValueError(f"Zero-mask rank binding mismatch: {relative}")
        return parse_and_validate_ranks(verified(relative), num_items, relative), relative
    raise FileNotFoundError(f"No archived zero-mask reference for {dataset}/{job}")


def _check_zero_rate(actual: pd.DataFrame, reference: pd.DataFrame, origin: str) -> None:
    """Require the same users, targets and exact ranks, including misses and OOV."""
    cols = ["user_idx", "target_idx", "rank"]
    observed = actual.sort_values("user_idx")[cols].to_numpy()
    if not np.array_equal(observed, reference[cols].to_numpy()):
        raise ValueError(f"G3b rate 0.0 user/target/rank mismatch against {origin}")


def run_joint_metadata_missingness(
    source_run_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    dataset: str,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
    paper_root: Path | None = None,
) -> dict[str, Any]:
    """Run G3b joint item-level metadata missingness for one dataset (6 models × 5 rates = 30 cells)."""
    if not execute_inference:
        raise RuntimeError("G3b requires --execute-inference (no fitting stage exists)")
    import torch
    from ...training.checkpoint2_trainer import evaluate

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    source_root = Path(source_run_root).resolve()
    meta_dir = Path(metadata_root) / dataset
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key=DATASET_KEYS[dataset])
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=cfg["training"]["max_seq_len"], min_seq_len=5, protocol="four_segment").split(seqs)
    validate_catalog_mapping(pd.read_csv(meta_dir / "metadata.csv"), pd.read_csv(meta_dir / "item_map.csv"), split)
    attrs, orig_masks_t = load_catalog(meta_dir)
    original_masks = {s: orig_masks_t[s].detach().cpu().clone() for s in SOURCES}

    ds_root = Path(package_root) / dataset
    ds_root.mkdir(parents=True, exist_ok=True)
    samples = split.test_samples
    histories = np.asarray([s.history for s in samples], dtype=np.int64)
    targets = np.asarray([s.target for s in samples], dtype=np.int64)
    batch_size = int(cfg["training"]["batch_size"])
    rates = [float(r) for r in cfg["g3b"]["missing_rates"]]
    contexts_sha = context_signature(samples)
    freeze_path = paper_root / "run/freeze.json" if paper_root else source_root / "freeze.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))["files"]
    reference_paths: dict[str, str] = {}

    with exclusive_lock(ds_root / "g3b.lock"):
        mask_cache: dict[tuple[int, float], tuple[dict[str, Any], pd.DataFrame, str, str, str]] = {}
        for seed in JOINT_MISSINGNESS_SEEDS:
            for rate in rates:
                active, mask_df, perm_digest = make_joint_item_mask(original_masks, rate, seed)
                mask_rel = f"masks/joint_seed_{seed}_rate_{rate:.2f}.csv"
                mask_path = ds_root / mask_rel
                if not mask_path.exists():
                    atomic_write_csv(mask_path, mask_df)
                else:
                    saved = pd.read_csv(mask_path)
                    if not saved.equals(mask_df):
                        raise ValueError(f"Saved joint mask disagrees with deterministic mask: {mask_path}")
                mask_sig = canonical_digest({s: active[s].numpy().tolist() for s in SOURCES})
                mask_cache[(seed, rate)] = (active, mask_df, perm_digest, mask_rel, mask_sig)

        by_seed_rows: list[dict[str, Any]] = []
        diag_rows: list[dict[str, Any]] = []
        evidence_hashes: dict[str, str] = {}

        for seed in JOINT_MISSINGNESS_SEEDS:
            for family in JOINT_MISSINGNESS_MODELS:
                job = f"{family}_{seed}"
                adapter, ckpt_sha, rec = _load_early_adapter(source_root, dataset, job, attrs, original_masks, device, frozen)
                cases_info: dict[float, tuple[dict[str, Any], pd.DataFrame, dict[str, Any], np.ndarray]] = {}
                reference, origin = _zero_rate_reference(
                    source_root, frozen, dataset, job, ckpt_sha, contexts_sha, split.num_items
                )
                reference_paths[job] = origin
                zero_scores = None
                zero_probe = None

                # Deterministic probe batch chosen using the 80% mask so affected items are covered.
                _, mask_df_80, _, _, _ = mask_cache[(seed, 0.8)]
                probe_batch = _select_probe_batch(
                    samples, adapter.attrs, adapter.masks, mask_df_80["selected_for_joint_mask"].to_numpy(bool), batch_size
                )
                probe_ids = probe_batch["item_seqs"]

                for rate in rates:
                    active, mask_df, perm_digest, mask_rel, mask_sig = mask_cache[(seed, rate)]
                    evidence_hashes[mask_rel] = sha256_file(ds_root / mask_rel)
                    case_dir = ds_root / "cases" / job / f"rate_{rate:.2f}"
                    marker = case_dir / "manifest.json"
                    sig = {
                        "package": "g3b",
                        "dataset": dataset,
                        "job": job,
                        "seed": seed,
                        "family": family,
                        "rate": rate,
                        "checkpoint_sha256": ckpt_sha,
                        "contexts_sha256": contexts_sha,
                        "permutation_digest": perm_digest,
                        "mask_sha256": mask_sig,
                    }

                    if marker.is_file():
                        saved_rec = json.loads(marker.read_text(encoding="utf-8"))
                        if saved_rec["signature"] != sig:
                            raise ValueError(f"G3b case signature changed: {marker}")
                        ranks_df = parse_and_validate_ranks(
                            (case_dir / "per_user_test.csv").read_bytes(), num_items=split.num_items
                        )
                        probe_doc = json.loads((case_dir / "probe.json").read_text(encoding="utf-8"))
                        probe_scores = np.load(case_dir / "probe_logits.npy", allow_pickle=False)
                        if rate == 0.0:
                            _check_zero_rate(ranks_df, reference, origin)
                            zero_scores = probe_scores
                            zero_probe = probe_doc
                    else:
                        case_dir.mkdir(parents=True, exist_ok=True)
                        probe_doc, probe_scores = probe_joint_adapter(adapter, probe_ids, active)
                        probe_doc["user_indices"] = [int(u) for u in probe_batch["user_indices"]]
                        if rate == 0.0:
                            zero_scores = probe_scores
                            zero_probe = probe_doc
                        if rate == 0.8:
                            if zero_scores is None:
                                raise RuntimeError("Rate 0.0 must precede 0.8")
                            delta = np.abs(probe_scores.astype(np.float64) - zero_scores.astype(np.float64))
                            probe_doc["versus_zero"] = {
                                "logits_zero_sha256": zero_probe["logits_sha256"],
                                "logits_l1": float(delta.sum()),
                                "logits_max_abs": float(delta.max()),
                                "changed_logits": int(np.count_nonzero(delta)),
                            }

                        prev_masks = {s: v.clone() for s, v in adapter.masks.items()}
                        try:
                            adapter.masks = {s: active[s].to(adapter.device) for s in SOURCES}
                            eval_res = evaluate(adapter, samples, batch_size=batch_size)
                        finally:
                            adapter.masks = prev_masks

                        ranks_df = rank_frame(eval_res)
                        if rate == 0.0:
                            _check_zero_rate(ranks_df, reference, origin)

                        atomic_write_csv(case_dir / "per_user_test.csv", ranks_df)
                        atomic_write_json(case_dir / "probe.json", probe_doc)
                        np.save(case_dir / "probe_logits.npy", probe_scores.astype(np.float32))

                        selected = mask_df["selected_for_joint_mask"].to_numpy(bool)
                        valid_tok = histories > 0
                        idx_tok = np.maximum(histories - 1, 0)
                        affected_tok = valid_tok & selected[idx_tok]
                        in_cat_targets = targets > 0
                        selected_targets = in_cat_targets & selected[np.maximum(targets - 1, 0)]
                        counts = {
                            "catalog_items": len(mask_df),
                            "selected_items": int(selected.sum()),
                            "nominal_rate": float(rate),
                            "realized_item_fraction": float(selected.mean()),
                            "history_tokens": int(valid_tok.sum()),
                            "affected_history_tokens": int(affected_tok.sum()),
                            "affected_history_token_fraction": float(affected_tok.sum() / max(1, int(valid_tok.sum()))),
                            "contexts": len(samples),
                            "contexts_with_affected_history": int(affected_tok.any(axis=1).sum()),
                            "in_catalog_targets": int(in_cat_targets.sum()),
                            "oov_targets": int((~in_cat_targets).sum()),
                            "selected_in_catalog_targets": int(selected_targets.sum()),
                        }
                        for s in SOURCES:
                            orig_s = mask_df[f"original_{s}"].to_numpy(int)
                            eff_s = mask_df[f"effective_{s}"].to_numpy(int)
                            counts[f"{s}_orig_avail"] = int(orig_s.sum())
                            counts[f"{s}_eff_avail"] = int(eff_s.sum())
                            counts[f"{s}_newly_masked"] = int((orig_s - eff_s).sum())

                        saved_rec = {
                            "signature": sig,
                            "counts": counts,
                            "ndcg_10": float(ranks_df["ndcg@10"].mean()),
                            "recall_10": float(ranks_df["recall@10"].mean()),
                            "files": {
                                (case_dir / "per_user_test.csv").relative_to(ds_root).as_posix(): sha256_file(case_dir / "per_user_test.csv"),
                                (case_dir / "probe.json").relative_to(ds_root).as_posix(): sha256_file(case_dir / "probe.json"),
                                (case_dir / "probe_logits.npy").relative_to(ds_root).as_posix(): sha256_file(case_dir / "probe_logits.npy"),
                            },
                        }
                        atomic_write_json(marker, saved_rec, overwrite=False)

                    evidence_hashes.update(saved_rec["files"])
                    evidence_hashes[marker.relative_to(ds_root).as_posix()] = sha256_file(marker)
                    cases_info[rate] = (saved_rec, ranks_df, probe_doc, probe_scores)
                    by_seed_rows.append({
                        "dataset": dataset,
                        "model": family,
                        "seed": seed,
                        "missing_rate": rate,
                        "ndcg_10": saved_rec["ndcg_10"],
                        "recall_10": saved_rec["recall_10"],
                        "checkpoint_sha256": ckpt_sha,
                        "permutation_digest": perm_digest,
                        "mask_sha256": mask_sig,
                        **saved_rec["counts"],
                    })

                rec0, df0, _, _ = cases_info[0.0]
                rec80, df80, probe80, _ = cases_info[0.8]
                vzero = probe80["versus_zero"]
                changed_users = int(np.count_nonzero(df0["rank"].to_numpy() != df80["rank"].to_numpy()))
                diag_rows.append({
                    "dataset": dataset,
                    "job": job,
                    "model": family,
                    "seed": seed,
                    "changed_rank_users_0_vs_80": changed_users,
                    "ndcg_delta_80_minus_0": float(rec80["ndcg_10"] - rec0["ndcg_10"]),
                    "logits_changed_0_vs_80": int(vzero["changed_logits"]),
                    "logits_max_abs_0_vs_80": float(vzero["logits_max_abs"]),
                    "history_mask_verified": bool(probe80["effective_mask_verified"]),
                    "candidate_mask_verified": bool(probe80["effective_mask_verified"]),
                    "status": "VERIFIED_EFFECT" if vzero["changed_logits"] > 0 else "REVIEW_REQUIRED",
                })

        by_seed_df = pd.DataFrame(by_seed_rows)
        summary_rows: list[dict[str, Any]] = []
        for family in JOINT_MISSINGNESS_MODELS:
            base0 = float(by_seed_df[(by_seed_df["model"] == family) & (by_seed_df["missing_rate"] == 0.0)]["ndcg_10"].mean())
            for rate in rates:
                sub = by_seed_df[(by_seed_df["model"] == family) & (by_seed_df["missing_rate"] == rate)]
                mean_val = float(sub["ndcg_10"].mean())
                sd_val = float(sub["ndcg_10"].std(ddof=1))
                summary_rows.append({
                    "dataset": dataset,
                    "model": family,
                    "missing_rate": rate,
                    "n_seeds": 3,
                    "ndcg10_mean": mean_val,
                    "ndcg10_sd": sd_val,
                    "delta_from_0": mean_val - base0,
                    "recall10_mean": float(sub["recall_10"].mean()),
                    "recall10_sd": float(sub["recall_10"].std(ddof=1)),
                })

        summary_df = pd.DataFrame(summary_rows)
        atomic_write_csv(ds_root / "joint_missingness_by_seed.csv", by_seed_df)
        atomic_write_csv(ds_root / "joint_missingness_summary.csv", summary_df)
        atomic_write_csv(ds_root / "joint_missingness_diagnostics.csv", pd.DataFrame(diag_rows))
        atomic_write_json(ds_root / "joint_missingness_binding.json", {
            "package": "g3b",
            "dataset": dataset,
            "training": False,
            "inference": True,
            "environment": env_info,
            "rows": len(by_seed_df),
            "summary_rows": len(summary_df),
            "zero_rate_references": reference_paths,
            "evidence_sha256": evidence_hashes,
        })
        return {"dataset": dataset, "rows": len(by_seed_df), "summary_rows": len(summary_df)}
