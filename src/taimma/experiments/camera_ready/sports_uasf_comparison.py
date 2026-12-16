"""G2 / T05 (P2 opt-in): Independent Sports 5-seed post-review comparison of 7 methods (Test-only public table)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from metadata_pipeline.loader import load_catalog
from metadata_pipeline.user_grouping import apply_group_rules
from ...data.ingestion import Amazon2014Ingestor
from ...data.split import SequenceSplitter
from ...paths import resolve_project_path
from ..checkpoint2 import rank_frame
from ..checkpoint2_protocol import (
    SOURCE_ORDER,
    SUBSETS,
    choose_utility_label,
    context_signature,
    group_contexts,
    validate_catalog_mapping,
)
from ..checkpoint2 import subset_name
from .common import (
    SOURCES,
    atomic_write_csv,
    atomic_write_json,
    canonical_digest,
    load_archived_job_record,
    corrected_finite_bootstrap_holm,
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

SPORTS_COMPARISON_SEEDS = (42, 43, 44, 45, 46)
SPORTS_COMPARISON_BASELINES = (
    "all_fixed",
    "group_subset",
    "independent_ID",
    "early_no_sd",
    "id_plus_meta",
    "early_plus_meta",
)
SPORTS_COMPARISON_METHODS = SPORTS_COMPARISON_BASELINES + ("uasf",)
LABELS_ORDER = ("ID", "C", "B", "T", "CB", "CT", "BT", "CBT")


def _load_sports_split_and_catalog(raw_root: Path, metadata_root: Path, max_seq_len: int = 50):
    meta_dir = Path(metadata_root) / "sports"
    ingestor = Amazon2014Ingestor(str(raw_root), dataset_key="Sports_and_Outdoors")
    seqs, _ = ingestor.build_interaction_sequences(min_interactions=5, include_metadata=False)
    split = SequenceSplitter(max_seq_len=max_seq_len, min_seq_len=5, protocol="four_segment").split(seqs)
    split.train_meta_samples = [s for s in split.train_meta_samples if s.target > 0]
    validate_catalog_mapping(pd.read_csv(meta_dir / "metadata.csv"), pd.read_csv(meta_dir / "item_map.csv"), split)
    attrs, masks = load_catalog(meta_dir)
    return split, attrs, masks


def inventory_sports_foundations(source_run_root: Path) -> dict[str, Any]:
    """Inventory Sports 42-44 foundations in source_run_root for G2 reuse vs missing blocks."""
    source_root = Path(source_run_root).resolve()
    present = []
    absent = []
    mismatched = []
    for seed in (42, 43, 44):
        for prefix in ("id", "early_CBT", "early_sd"):
            job = f"{prefix}_{seed}"
            comp = source_root / "sports/jobs" / job / "completed.json"
            try:
                rec = load_archived_job_record(source_root, "sports", job)
            except FileNotFoundError:
                absent.append({"path": f"sports/jobs/{job}/completed.json", "expected_sha256": ""})
                continue
            except (ValueError, KeyError):
                mismatched.append(f"sports/jobs/{job}/completed.json")
                continue
            ckpt_rel = rec["checkpoint"]
            exp_sha = rec.get("artifacts", {}).get(ckpt_rel, "")
            ckpt_path = safe_path(comp.parent, ckpt_rel)
            if not ckpt_path.is_file():
                absent.append({"path": f"sports/jobs/{job}/{ckpt_rel}", "expected_sha256": exp_sha})
            elif sha256_file(ckpt_path) != exp_sha:
                mismatched.append(f"sports/jobs/{job}/{ckpt_rel}")
            else:
                present.append(f"sports/jobs/{job}/{ckpt_rel}")
    return {
        "present_foundations": present,
        "absent_foundations": absent,
        "mismatched_foundations": mismatched,
        "all_9_present_and_verified": len(present) == 9 and not absent and not mismatched,
    }


def _load_or_fit_sports_groups(source_run_root: Path, ds_root: Path, split) -> tuple[pd.DataFrame, dict[str, Any]]:
    src_csv = Path(source_run_root) / "sports/groups.csv"
    src_json = Path(source_run_root) / "sports/groups.json"
    if src_csv.is_file() and src_json.is_file():
        groups_df = pd.read_csv(src_csv)
        rules_doc = json.loads(src_json.read_text(encoding="utf-8"))
    else:
        groups_df, rules_doc = group_contexts(split)
    atomic_write_csv(ds_root / "groups.csv", groups_df)
    atomic_write_json(ds_root / "groups.json", rules_doc)
    return groups_df, rules_doc


def _adapter_from_ckpt(spec, ckpt_path: Path, num_items: int, attrs, masks, device: str, id_ckpt_path: Optional[Path] = None):
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model
    from ..memo0711 import SeparateID

    model = build_model(spec, num_items, attrs)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    adapter = ModelAdapter(model, spec, attrs, masks, device=device)
    adapter.model.eval()
    if id_ckpt_path is not None:
        id_spec = ModelSpec("id", spec.seed, sources=(), embedding_dim=spec.embedding_dim, max_seq_len=spec.max_seq_len, dropout=spec.dropout)
        id_model = build_model(id_spec, num_items, attrs)
        id_ckpt = torch.load(id_ckpt_path, map_location="cpu", weights_only=True)
        id_model.load_state_dict(id_ckpt["model_state_dict"])
        id_adapter = ModelAdapter(id_model, id_spec, attrs, masks, device=device)
        id_adapter.model.eval()
        return SeparateID(adapter, id_adapter)
    return adapter


def _fit_or_adopt_job(
    source_root: Path,
    ds_root: Path,
    job_name: str,
    spec,
    train_samples,
    val_samples,
    num_items: int,
    attrs,
    masks,
    cfg: dict[str, Any],
    device: str,
    allow_reuse_42_44: bool = True,
) -> dict[str, Any]:
    import torch
    from ...training.checkpoint2_trainer import ModelAdapter, build_model, evaluate, fit
    from ...training.trainer import set_seed
    from ..logger import ExperimentLogger

    job_dir = ds_root / "jobs" / job_name
    done_path = job_dir / "completed.json"
    tr_cfg = cfg["training"]
    fingerprint = canonical_digest({
        "spec": asdict(spec),
        "train_sha": context_signature(train_samples),
        "val_sha": context_signature(val_samples),
        "training": tr_cfg,
    })
    if done_path.is_file():
        rec = json.loads(done_path.read_text(encoding="utf-8"))
        if rec["fingerprint"] != fingerprint:
            raise ValueError(f"G2 job fingerprint mismatch: {job_name}")
        return rec

    # Reuse only verified 42..44 standard foundations if present in source_run_root.
    if allow_reuse_42_44 and spec.seed in (42, 43, 44) and not job_name.endswith("_plus_meta_42") and "plus_meta" not in job_name:
        src_dir = source_root / "sports/jobs" / job_name
        # Frozen v3 metadata can be recovered even when the server retained only .pt files.
        srec = load_archived_job_record(source_root, "sports", job_name)
        if srec:
            if canonical_digest(srec["spec"]) != canonical_digest(asdict(spec)):
                raise ValueError(f"Archived Sports spec mismatch for {job_name}")
            protocol_path = source_root / "sports/protocol.lock.json"
            frozen = json.loads(resolve_project_path("results/paper/run/freeze.json").read_text())["files"]
            raw, _ = read_verified_bytes(protocol_path, frozen["sports/protocol.lock.json"])
            data = json.loads(raw)["data"]
            if data["train_base_sha256"] != context_signature(train_samples) or data["val_sha256"] != context_signature(val_samples):
                raise ValueError(f"Archived Sports train/validation contexts differ for {job_name}")
            ckpt_rel = srec["checkpoint"]
            ckpt_path = safe_path(src_dir, ckpt_rel)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing archived Sports .pt weight for {job_name}: {ckpt_path}")
            if sha256_file(ckpt_path) != srec["artifacts"][ckpt_rel]:
                raise ValueError(f"Archived Sports .pt SHA256 mismatch for {job_name}")
            # Copy checkpoint + val ranks locally under ds_root/jobs/{job_name}
            dest_attempt = job_dir / "adopted_001"
            dest_attempt.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(ckpt_path, dest_attempt / "checkpoint.pt")
            val_src = ckpt_path.parent / "per_user_val.csv"
            if val_src.is_file():
                shutil.copy2(val_src, dest_attempt / "per_user_val.csv")
            rec = {
                "job": job_name,
                "adopted_from": str(src_dir),
                "spec": asdict(spec),
                "fingerprint": fingerprint,
                "checkpoint": "adopted_001/checkpoint.pt",
                "checkpoint_sha256": sha256_file(dest_attempt / "checkpoint.pt"),
                "val_ndcg_10": float(srec["val_ndcg_10"]),
                "best_epoch": int(srec["best_epoch"]),
                "test_status": "NOT_OPENED",
            }
            atomic_write_json(done_path, rec, overwrite=False)
            return rec

    with exclusive_lock(job_dir / "execution.lock"):
        attempt = job_dir / f"attempt_{len(list(job_dir.glob('attempt_*'))) + 1:03d}"
        attempt.mkdir(parents=True, exist_ok=True)
        set_seed(spec.seed)
        model = build_model(spec, num_items, attrs)
        adapter = ModelAdapter(model, spec, attrs, masks, device=device)
        logger = ExperimentLogger(str(job_dir), str(job_dir / "unused.csv"))
        with logger.capture_output(attempt):
            hist = fit(adapter, train_samples, val_samples, attempt, int(tr_cfg["epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]))
            val_res = evaluate(adapter, val_samples, int(tr_cfg["batch_size"]))
        atomic_write_csv(attempt / "per_user_val.csv", rank_frame(val_res))
        atomic_write_json(attempt / "history.json", asdict(hist))
        rec = {
            "job": job_name,
            "adopted_from": None,
            "spec": asdict(spec),
            "fingerprint": fingerprint,
            "checkpoint": f"{attempt.name}/checkpoint.pt",
            "checkpoint_sha256": sha256_file(attempt / "checkpoint.pt"),
            "val_ndcg_10": float(val_res.ndcg_10),
            "best_epoch": int(hist.best_epoch),
            "test_status": "NOT_OPENED",
        }
        atomic_write_json(done_path, rec, overwrite=False)
        return rec


def _sports_source_diagnostics(
    source: str, utilities: pd.DataFrame, features: pd.DataFrame,
    column: str, reps: int, seed: int,
) -> tuple[Any, Any, Any]:
    """Apply the same reference-seed and feature conventions as run_e0_e1_evaluation."""
    from ...evaluation.e0_e1_protocol import (
        check_e0_heterogeneity, compute_noise_threshold_and_stability, evaluate_e1_predictability,
    )

    paired = utilities.pivot(index="user_idx", columns="reference_seed", values=column)
    if set(paired.columns) != {42, 43} or not np.isfinite(paired.to_numpy()).all():
        raise ValueError(f"Incomplete paired Sports references for {source}")
    aligned = features.set_index("user_idx", verify_integrity=True)
    if not paired.index.sort_values().equals(aligned.index.sort_values()):
        raise ValueError("Sports utility and feature users differ")
    aligned = aligned.loc[paired.index]
    columns = ["feat_log_len"] + sorted(c for c in aligned if c.startswith("feat_") and c != "feat_log_len")
    lengths = np.rint(np.exp(aligned["feat_log_len"].to_numpy()))
    users = paired.index.tolist()
    d1, d2 = paired[42].to_numpy(), paired[43].to_numpy()
    stability = compute_noise_threshold_and_stability(
        d1, d2, source_name=source, user_indices=users, n_bootstrap=reps, seed=seed,
    )
    regime = {"contextual": "contextual", "soft_supervision": "averaged", "group_level": "group"}[
        stability.stability_regime
    ]
    deltas = d1 if regime == "contextual" else (d1 + d2) / 2
    e0 = check_e0_heterogeneity(
        deltas=deltas, epsilon=stability.epsilon, sequence_lengths=lengths,
        source_name=source, user_indices=users, n_bootstrap=reps, seed=seed,
    )
    e1 = evaluate_e1_predictability(
        context_features=aligned[columns].to_numpy(), utility_deltas=deltas, user_indices=users,
        epsilon=stability.epsilon, source_name=source, n_splits=5, n_bootstrap=reps, seed=seed,
        evaluated_regime=regime, group_indices=aligned["group_idx"].to_numpy(),
    )
    return stability, e0, e1


def prepare_and_fit_sports_comparison(
    source_run_root: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_training: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    """Fit Sports G2 validation models, S2/E0/E1, and original-regime UASF gates if eligible."""
    if not execute_training:
        raise RuntimeError("G2 fit requires --execute-training")
    import torch
    from ...evaluation.checkpoint2_utility import collect_ablations
    from ...evaluation.e0_e1_protocol import evaluate_supervisor_decision, make_utility_labels
    from ...training.checkpoint2_trainer import ModelSpec, evaluate
    from ...training.selective_fusion import SelectiveGate, gate_evaluate, train_gate
    from ...training.trainer import set_seed
    from ..checkpoint2_protocol import aligned_rank_matrix

    env_info = verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    source_root = Path(source_run_root).resolve()
    ds_root = Path(package_root) / "sports"
    if (ds_root / "freeze.json").exists():
        raise RuntimeError("G2 Sports is frozen; fitting prohibited")
    ds_root.mkdir(parents=True, exist_ok=True)

    split, attrs, masks = _load_sports_split_and_catalog(raw_root, metadata_root, cfg["training"]["max_seq_len"])
    groups_df, rules_doc = _load_or_fit_sports_groups(source_root, ds_root, split)
    tr_cfg = cfg["training"]
    gate_cfg = cfg["gate"]
    plus_meta_samples = split.train_base_samples + split.train_meta_samples

    # 1. Standard & +Meta foundations (seeds 42..46)
    jobs: dict[str, Any] = {}
    for seed in SPORTS_COMPARISON_SEEDS:
        for job_name, spec, samples in (
            (f"id_{seed}", ModelSpec("id", seed, sources=(), embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), split.train_base_samples),
            (f"early_CBT_{seed}", ModelSpec("early", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.0, all_off_probability=0.0, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), split.train_base_samples),
            (f"early_sd_{seed}", ModelSpec("early", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.2, all_off_probability=0.2, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), split.train_base_samples),
            (f"id_plus_meta_{seed}", ModelSpec("id", seed, sources=(), embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), plus_meta_samples),
            (f"early_plus_meta_{seed}", ModelSpec("early", seed, sources=SOURCES, embedding_dim=tr_cfg["embedding_dim"], max_seq_len=tr_cfg["max_seq_len"], dropout=tr_cfg["dropout"], source_dropout=0.0, all_off_probability=0.0, learning_rate=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"]), plus_meta_samples),
        ):
            jobs[job_name] = _fit_or_adopt_job(
                source_root, ds_root, job_name, spec, samples, split.val_samples,
                split.num_items, attrs, masks, cfg, device, allow_reuse_42_44=True,
            )

    # 2. Validation subset selection on frozen early_sd_{seed} (all-off -> independent_ID)
    for seed in SPORTS_COMPARISON_SEEDS:
        sd_rec = jobs[f"early_sd_{seed}"]
        id_rec = jobs[f"id_{seed}"]
        sd_spec = ModelSpec(**{**sd_rec["spec"], "sources": tuple(sd_rec["spec"]["sources"])})
        sep = _adapter_from_ckpt(
            sd_spec, ds_root / "jobs" / f"early_sd_{seed}" / sd_rec["checkpoint"], split.num_items, attrs, masks, device,
            id_ckpt_path=ds_root / "jobs" / f"id_{seed}" / id_rec["checkpoint"],
        )
        sub_dir = ds_root / "val_subsets" / f"seed_{seed}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        val_frames: dict[str, pd.DataFrame] = {}
        for sub_tuple in SUBSETS:
            lab = subset_name(sub_tuple)
            csv_p = sub_dir / f"{lab}_val.csv"
            if csv_p.is_file():
                val_frames[lab] = parse_and_validate_ranks(csv_p.read_bytes(), num_items=split.num_items)
            else:
                # IndependentEvaluator inside checkpoint2_trainer.evaluate handles enabled=() via SeparateID
                with torch.no_grad():
                    from ...evaluation.evaluator import IndependentEvaluator
                    from ...training.checkpoint2_trainer import batches
                    ev = IndependentEvaluator(split.num_items, mask_policy="input_history_strict")
                    recs = []
                    for b in batches(split.val_samples, sep.attrs, sep.masks, int(tr_cfg["batch_size"])):
                        w = sep.weights(b["item_seqs"].size(0), sub_tuple)
                        r = ev.evaluate_ranks(sep.predict(b["item_seqs"], w), b["targets"].tolist(), b["user_indices"], histories=b["item_seqs"].tolist())
                        recs.extend(r.per_user_records)
                    df = rank_frame(ev.result_from_records(recs))
                atomic_write_csv(csv_p, df)
                val_frames[lab] = df
        names, users, mat = aligned_rank_matrix(val_frames, split.val_samples)
        g_arr = groups_df.set_index("user_idx").loc[users, "val_group_id"].to_numpy(int)
        # Enforce LABELS_ORDER for tie-breaking
        ordered_idx = [names.index(lab) for lab in LABELS_ORDER]
        mat_ord = mat[:, ordered_idx]
        global_lab = LABELS_ORDER[int(np.argmax(mat_ord.mean(axis=0)))]
        group_choices = {str(int(gid)): LABELS_ORDER[int(np.argmax(mat_ord[g_arr == gid].mean(axis=0)))] for gid in np.unique(g_arr)}
        atomic_write_json(ds_root / "gate_baselines" / f"{seed}.json", {
            "global_subset": global_lab,
            "groups": group_choices,
            "test_used": False,
            "selection_rule": "argmax mean val NDCG@10 with LABELS_ORDER tie-break",
        })

    # 3. Sports-specific S2 and E0/E1 on independent early_sd_42 and early_sd_43
    s2_dir = ds_root / "selected_s2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    ref_utilities = []
    ref_val = []
    fixed_features = None
    for ref_seed in (42, 43):
        sd_rec = jobs[f"early_sd_{ref_seed}"]
        id_rec = jobs[f"id_{ref_seed}"]
        sd_spec = ModelSpec(**{**sd_rec["spec"], "sources": tuple(sd_rec["spec"]["sources"])})
        sep = _adapter_from_ckpt(
            sd_spec, ds_root / "jobs" / f"early_sd_{ref_seed}" / sd_rec["checkpoint"], split.num_items, attrs, masks, device,
            id_ckpt_path=ds_root / "jobs" / f"id_{ref_seed}" / id_rec["checkpoint"],
        )
        u_df, f_df = collect_ablations(sep, split.train_meta_samples, split, int(tr_cfg["batch_size"]), include_features=(fixed_features is None), allow_oov=False)
        if fixed_features is None:
            f_df["group_idx"] = apply_group_rules(np.rint(np.exp(f_df["feat_log_len"])), f_df["feat_history_tail_ratio"], rules_doc["rules"])[2]
            fixed_features = f_df
        u_df = u_df.merge(fixed_features, on=["context_id", "user_idx"], validate="many_to_one")
        ref_utilities.append(u_df)
        v_df, _ = collect_ablations(sep, split.val_samples, split, int(tr_cfg["batch_size"]), include_features=False, allow_oov=True)
        ref_val.append(v_df)

    util_all = pd.concat(ref_utilities, ignore_index=True)
    val_all = pd.concat(ref_val, ignore_index=True)
    val_all["ndcg_diff"] = val_all["ndcg_full"] - val_all["ndcg_without"]
    ce_means = util_all.groupby("source_name")["delta_ce"].mean().to_dict()
    rank_means = util_all.groupby("source_name")["delta_rank"].mean().to_dict()
    val_diffs = val_all.groupby("source_name")["ndcg_diff"].mean().to_dict()
    label_choice = choose_utility_label(ce_means, rank_means, val_diffs)
    atomic_write_csv(s2_dir / "utility_both_labels.csv", util_all)
    atomic_write_csv(s2_dir / "features_train_meta.csv", fixed_features)

    s2_status = {
        "package": "g2",
        "dataset": "sports",
        "label_choice": label_choice,
        "decision": "UNRESOLVED",
        "s3_eligible": False,
        "test_used": False,
    }
    if label_choice in ("CE", "LOG_RANK"):
        col = "delta_ce" if label_choice == "CE" else "delta_rank"
        stab_res, heterogeneity_results, predictability_results = {}, {}, {}
        for src in SOURCES:
            stab_res[src], heterogeneity_results[src], predictability_results[src] = _sports_source_diagnostics(
                src, util_all[util_all["source_name"] == src], fixed_features, col,
                int(cfg["statistics"]["bootstrap_reps"]), int(cfg["statistics"]["bootstrap_seed"]),
            )
        report = evaluate_supervisor_decision(stab_res, heterogeneity_results, predictability_results)
        report_dict = {
            "decision": report.decision,
            "rationale": report.rationale,
            "qualifying_sources": report.qualifying_sources,
            "gating_regime": report.gating_regime,
            "recommended_regime_by_source": report.recommended_regime_by_source,
            "sources": {
                s: {
                    "stability": asdict(stab_res[s]),
                    "e0": asdict(heterogeneity_results[s]),
                    "e1": asdict(predictability_results[s]),
                }
                for s in SOURCES
            },
        }
        atomic_write_json(s2_dir / f"e0_e1_{label_choice}.json", report_dict)
        s2_status["decision"] = report.decision
        s2_status["s3_eligible"] = report.decision in ("GO", "CONDITIONAL")
        s2_status["qualifying_sources"] = report.qualifying_sources
        s2_status["regimes"] = report.recommended_regime_by_source

    atomic_write_json(s2_dir / "status.json", s2_status)

    # 4. Fit original-regime UASF gates on Sports ONLY if GO or CONDITIONAL.
    if s2_status["s3_eligible"]:
        regimes = s2_status["regimes"]
        qualifying = list(s2_status["qualifying_sources"])
        feat_cols = sorted(c for c in fixed_features.columns if c.startswith("feat_"))
        col = "delta_ce" if label_choice == "CE" else "delta_rank"
        for seed in SPORTS_COMPARISON_SEEDS:
            sd_rec = jobs[f"early_sd_{seed}"]
            id_rec = jobs[f"id_{seed}"]
            sd_spec = ModelSpec(**{**sd_rec["spec"], "sources": tuple(sd_rec["spec"]["sources"])})
            sep = _adapter_from_ckpt(
                sd_spec, ds_root / "jobs" / f"early_sd_{seed}" / sd_rec["checkpoint"], split.num_items, attrs, masks, device,
                id_ckpt_path=ds_root / "jobs" / f"id_{seed}" / id_rec["checkpoint"],
            )
            _, tm_feats = collect_ablations(sep, split.train_meta_samples, split, int(tr_cfg["batch_size"]), include_features=True, allow_oov=False)
            tm_feats["group_idx"] = apply_group_rules(np.rint(np.exp(tm_feats["feat_log_len"])), tm_feats["feat_history_tail_ratio"], rules_doc["rules"])[2]
            _, val_feats = collect_ablations(sep, split.val_samples, split, int(tr_cfg["batch_size"]), include_features=True, allow_oov=True)
            val_feats["group_idx"] = apply_group_rules(np.rint(np.exp(val_feats["feat_log_len"])), val_feats["feat_history_tail_ratio"], rules_doc["rules"])[2]
            atomic_write_csv(ds_root / "gate_features" / f"early_sd_{seed}_train_meta.csv", tm_feats)
            atomic_write_csv(ds_root / "gate_features" / f"early_sd_{seed}_val.csv", val_feats)

            seed_raw, _ = collect_ablations(sep, split.train_meta_samples, split, int(tr_cfg["batch_size"]), include_features=False, allow_oov=False)
            piv = seed_raw.pivot(index="user_idx", columns="source_name", values=col)
            labels_df = pd.DataFrame({"user_idx": piv.index.to_numpy()})
            for s in SOURCES:
                eps = float(report_dict["sources"][s]["stability"]["epsilon"])
                if s in qualifying:
                    reg = regimes[s]
                    if reg == "soft_supervision":
                        # Use averaged 42/43 utility when soft_supervision
                        avg_piv = util_all[util_all["source_name"] == s].groupby("user_idx")[col].mean().reindex(piv.index).to_numpy()
                        labels_df[s] = make_utility_labels(avg_piv, eps, float(gate_cfg["soft_label_temperature"]))
                    else:
                        labels_df[s] = make_utility_labels(piv[s].to_numpy(), eps, None)
                else:
                    labels_df[s] = 0.0

            gate_dir = ds_root / "gates" / f"uasf_{seed}"
            if not (gate_dir / "completed.json").is_file():
                set_seed(seed)
                attempt = gate_dir / "attempt_001"
                attempt.mkdir(parents=True, exist_ok=True)
                gate = SelectiveGate(len(feat_cols), "contextual", regimes, int(gate_cfg["hidden_dim"]), float(gate_cfg["tau"]), float(gate_cfg["kappa"]))
                gate, mean, scale, hist = train_gate(
                    sep, gate, split.train_meta_samples, split.val_samples, tm_feats, val_feats,
                    labels_df, feat_cols, attempt, int(tr_cfg["epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]),
                    lr=float(tr_cfg["learning_rate"]), lambda_util=float(gate_cfg["lambda_util"]),
                    lambda_sparse=float(gate_cfg["lambda_sparse"]), qualified_sources=qualifying,
                )
                val_res = gate_evaluate(sep, gate, split.val_samples, val_feats, feat_cols, mean, scale, int(tr_cfg["batch_size"]))
                atomic_write_csv(attempt / "per_user_val.csv", rank_frame(val_res))
                atomic_write_json(gate_dir / "completed.json", {
                    "seed": seed,
                    "attempt": attempt.name,
                    "best_epoch": int(np.argmax([h["val_ndcg_10"] for h in hist])) + 1,
                    "val_ndcg_10": float(val_res.ndcg_10),
                    "artifacts": {p.relative_to(gate_dir).as_posix(): sha256_file(p) for p in attempt.iterdir() if p.is_file()},
                }, overwrite=False)

    atomic_write_json(ds_root / "protocol.lock.json", {
        "schema_version": 1,
        "package": "g2",
        "dataset": "sports",
        "seeds": list(SPORTS_COMPARISON_SEEDS),
        "methods": list(SPORTS_COMPARISON_METHODS),
        "environment": env_info,
        "s2_status": s2_status,
        "config_sha256": cfg["_config_sha256"],
    })
    return {"package": "g2", "dataset": "sports", "s2_status": s2_status}


def freeze_sports_comparison(repo: Path, package_root: Path, tag: str, config_path: Path) -> dict[str, Any]:
    ds_root = Path(package_root) / "sports"
    s2_status = json.loads((ds_root / "selected_s2/status.json").read_text(encoding="utf-8"))
    if not s2_status.get("s3_eligible"):
        raise RuntimeError(
            f"G2 Sports UASF not eligible (decision={s2_status.get('decision')}); "
            "cannot release a 6-method table as completed 7-method G2."
        )
    deps: dict[str, str] = {}
    for seed in SPORTS_COMPARISON_SEEDS:
        for prefix in ("id", "early_CBT", "early_sd", "id_plus_meta", "early_plus_meta"):
            rec = json.loads((ds_root / "jobs" / f"{prefix}_{seed}/completed.json").read_text(encoding="utf-8"))
            deps[f"{prefix}_{seed}"] = rec["checkpoint_sha256"]
        g_rec = json.loads((ds_root / "gates" / f"uasf_{seed}/completed.json").read_text(encoding="utf-8"))
        deps[f"uasf_{seed}"] = g_rec["artifacts"][f"{g_rec['attempt']}/gate.pt"]
    return create_package_freeze(
        repo=repo,
        package_root=ds_root,
        package="g2",
        dataset="sports",
        protocol_lock_path=ds_root / "protocol.lock.json",
        declared_family=list(SPORTS_COMPARISON_METHODS),
        seeds=list(SPORTS_COMPARISON_SEEDS),
        dependency_hashes=deps,
        tag=tag,
        config_path=config_path,
        extra_metadata={"s2_status": s2_status, "holm_family": list(SPORTS_COMPARISON_BASELINES)},
    )


def release_sports_comparison_test(
    repo: Path,
    raw_root: Path,
    metadata_root: Path,
    package_root: Path,
    cfg: dict[str, Any],
    execute_inference: bool = False,
    allow_cpu_smoke: bool = False,
) -> dict[str, Any]:
    if not execute_inference:
        raise RuntimeError("G2 release-test requires --execute-inference")
    import torch
    from ...evaluation.checkpoint2_utility import collect_ablations
    from ...evaluation.evaluator import IndependentEvaluator
    from ...evaluation.statistics import paired_bootstrap_test
    from ...training.checkpoint2_trainer import ModelSpec, batches, evaluate
    from ...training.selective_fusion import SelectiveGate, gate_evaluate

    ds_root = Path(package_root) / "sports"
    verify_package_freeze(repo, ds_root, Path(cfg["_config_path"]))
    release_dir = ds_root / "release"
    complete_path = release_dir / "release_complete.json"
    if complete_path.is_file():
        return json.loads(complete_path.read_text(encoding="utf-8"))

    verify_locked_env(cfg["environment"], allow_cpu_smoke=allow_cpu_smoke)
    device = "cuda" if torch.cuda.is_available() and not allow_cpu_smoke else "cpu"
    split, attrs, masks = _load_sports_split_and_catalog(raw_root, metadata_root, cfg["training"]["max_seq_len"])
    groups_df = pd.read_csv(ds_root / "groups.csv").set_index("user_idx")
    rules_doc = json.loads((ds_root / "groups.json").read_text(encoding="utf-8"))
    s2_status = json.loads((ds_root / "selected_s2/status.json").read_text(encoding="utf-8"))
    batch_size = int(cfg["training"]["batch_size"])
    gate_cfg = cfg["gate"]

    with exclusive_lock(release_dir / "release.lock"):
        release_dir.mkdir(parents=True, exist_ok=True)
        test_frames: dict[str, dict[int, pd.DataFrame]] = {m: {} for m in SPORTS_COMPARISON_METHODS}
        for seed in SPORTS_COMPARISON_SEEDS:
            id_rec = json.loads((ds_root / f"jobs/id_{seed}/completed.json").read_text(encoding="utf-8"))
            id_ckpt = ds_root / f"jobs/id_{seed}" / id_rec["checkpoint"]
            for method, prefix in (
                ("independent_ID", "id"),
                ("early_no_sd", "early_CBT"),
                ("id_plus_meta", "id_plus_meta"),
                ("early_plus_meta", "early_plus_meta"),
            ):
                rec = json.loads((ds_root / f"jobs/{prefix}_{seed}/completed.json").read_text(encoding="utf-8"))
                spec = ModelSpec(**{**rec["spec"], "sources": tuple(rec["spec"]["sources"])})
                adapter = _adapter_from_ckpt(spec, ds_root / f"jobs/{prefix}_{seed}" / rec["checkpoint"], split.num_items, attrs, masks, device)
                df = rank_frame(evaluate(adapter, split.test_samples, batch_size))
                atomic_write_csv(release_dir / f"{method}_{seed}_test.csv", df)
                test_frames[method][seed] = df

            sd_rec = json.loads((ds_root / f"jobs/early_sd_{seed}/completed.json").read_text(encoding="utf-8"))
            sd_spec = ModelSpec(**{**sd_rec["spec"], "sources": tuple(sd_rec["spec"]["sources"])})
            sep = _adapter_from_ckpt(sd_spec, ds_root / f"jobs/early_sd_{seed}" / sd_rec["checkpoint"], split.num_items, attrs, masks, device, id_ckpt_path=id_ckpt)
            selection = json.loads((ds_root / f"gate_baselines/{seed}.json").read_text(encoding="utf-8"))
            needed_subsets = {"CBT"} | set(selection["groups"].values()) | {selection["global_subset"]}
            sub_test: dict[str, pd.DataFrame] = {}
            ev = IndependentEvaluator(split.num_items, mask_policy="input_history_strict")
            for lab in sorted(needed_subsets):
                sub_t = () if lab == "ID" else tuple(s for s in SOURCE_ORDER if s[0].upper() in lab)
                recs = []
                with torch.no_grad():
                    for b in batches(split.test_samples, sep.attrs, sep.masks, batch_size):
                        w = sep.weights(b["item_seqs"].size(0), sub_t)
                        r = ev.evaluate_ranks(sep.predict(b["item_seqs"], w), b["targets"].tolist(), b["user_indices"], histories=b["item_seqs"].tolist())
                        recs.extend(r.per_user_records)
                sub_test[lab] = rank_frame(ev.result_from_records(recs))
            test_frames["all_fixed"][seed] = sub_test["CBT"]
            pieces = []
            for gid, rows in groups_df.groupby("test_group_id"):
                lab = selection["groups"].get(str(int(gid)), selection["global_subset"])
                pieces.append(sub_test[lab][sub_test[lab]["user_idx"].isin(rows.index)])
            test_frames["group_subset"][seed] = pd.concat(pieces, ignore_index=True).sort_values("user_idx").reset_index(drop=True)

            # UASF Test
            _, test_feats = collect_ablations(sep, split.test_samples, split, batch_size, include_features=True, allow_oov=True)
            test_feats["group_idx"] = apply_group_rules(np.rint(np.exp(test_feats["feat_log_len"])), test_feats["feat_history_tail_ratio"], rules_doc["rules"])[2]
            g_rec = json.loads((ds_root / f"gates/uasf_{seed}/completed.json").read_text(encoding="utf-8"))
            g_pt = torch.load(ds_root / f"gates/uasf_{seed}" / g_rec["attempt"] / "gate.pt", map_location=device, weights_only=True)
            cols = list(g_pt["feature_columns"])
            gate = SelectiveGate(len(cols), "contextual", s2_status["regimes"], int(gate_cfg["hidden_dim"]), float(gate_cfg["tau"]), float(gate_cfg["kappa"]))
            gate.load_state_dict(g_pt["model_state_dict"])
            gate.to(device)
            u_df = rank_frame(gate_evaluate(sep, gate, split.test_samples, test_feats, cols, np.array(g_pt["feature_mean"]), np.array(g_pt["feature_scale"]), batch_size))
            atomic_write_csv(release_dir / f"uasf_{seed}_test.csv", u_df)
            test_frames["uasf"][seed] = u_df

        # Align users before both the paired intervals and the bootstrap p-values.
        from ..checkpoint2_protocol import aligned_rank_matrix
        for seed in SPORTS_COMPARISON_SEEDS:
            frames = {m: test_frames[m][seed] for m in SPORTS_COMPARISON_METHODS}
            aligned_rank_matrix(frames, split.test_samples)
            for method, frame in frames.items():
                test_frames[method][seed] = frame.sort_values("user_idx").reset_index(drop=True)

        # Test-only public table and separate 6-comparison Holm family.
        table_rows = []
        for method in SPORTS_COMPARISON_METHODS:
            vals10 = [float(test_frames[method][s]["ndcg@10"].mean()) for s in SPORTS_COMPARISON_SEEDS]
            rec10 = [float(test_frames[method][s]["recall@10"].mean()) for s in SPORTS_COMPARISON_SEEDS]
            table_rows.append({
                "dataset": "sports",
                "method": method,
                "split": "test",
                "n_seeds": 5,
                "test_ndcg10_mean": float(np.mean(vals10)),
                "test_ndcg10_sd": float(np.std(vals10, ddof=1)),
                "test_recall10_mean": float(np.mean(rec10)),
                "test_recall10_sd": float(np.std(rec10, ddof=1)),
            })
        atomic_write_csv(release_dir / "table_g2_sports_test.csv", pd.DataFrame(table_rows))

        reps = int(cfg["statistics"]["bootstrap_reps"])
        bseed = int(cfg["statistics"]["bootstrap_seed"])
        paired_rows = []
        b_counts = []
        for base in SPORTS_COMPARISON_BASELINES:
            ci_res = paired_user_bootstrap(test_frames["uasf"], test_frames[base], reps=reps, seed=bseed)
            paired_rows.append({"baseline": base, **ci_res})
            a_arr = np.mean([test_frames["uasf"][s]["ndcg@10"].to_numpy() for s in SPORTS_COMPARISON_SEEDS], axis=0)
            b_arr = np.mean([test_frames[base][s]["ndcg@10"].to_numpy() for s in SPORTS_COMPARISON_SEEDS], axis=0)
            bt = paired_bootstrap_test(a_arr, b_arr, method_b_name=base, n_bootstrap=reps, seed=bseed)
            b_counts.append(int(round(bt.p_value * reps)))
        holm_doc = corrected_finite_bootstrap_holm(b_counts, reps, list(SPORTS_COMPARISON_BASELINES), alpha=0.05)
        atomic_write_csv(release_dir / "g2_paired_comparisons.csv", pd.DataFrame([
            {"baseline": r["baseline"], "estimate": r["estimate"], "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"], "ci_status": r["ci_status"]}
            for r in paired_rows
        ]))
        atomic_write_json(release_dir / "g2_family_comparisons.json", {
            "package": "g2",
            "dataset": "sports",
            "family_size": 6,
            "separate_from_beauty_family": True,
            **holm_doc,
        })
        complete_doc = {
            "status": "COMPLETE",
            "package": "g2",
            "dataset": "sports",
            "methods": list(SPORTS_COMPARISON_METHODS),
            "outputs_sha256": {
                p.relative_to(ds_root).as_posix(): sha256_file(p)
                for p in sorted(release_dir.iterdir())
                if p.is_file() and p.name != "release_complete.json" and not p.name.endswith(".lock")
            },
        }
        atomic_write_json(complete_path, complete_doc)
        return complete_doc
