"""Auditable G3b joint item-level metadata missingness evaluation.

Post-review sensitivity check (inference-only, no retraining):
- Selects a single deterministic permutation of all catalog items using a fixed
  mask seed and takes nested prefixes of size round(r * N) across rates r.
- Simultaneously masks Category, Brand, and Title for selected catalog items in
  both history encoding and candidate scoring while preserving natural missingness.
- Reports catalog-level and actual query-level missingness statistics.
- Explicitly framed as joint item-level metadata missingness (not unseen-item cold-start).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .checkpoint2_protocol import sha, digest, write_json, context_signature
from .memo0711_robustness import (
    SEEDS,
    MODELS,
    SOURCES,
    _array,
    _checked,
    _record_file,
    _verify_files,
    probe_adapter,
    tensor_sha,
)

VERSION = 1
DEFAULT_MASK_SEED = 20261212
EVIDENCE_DIR = 'joint_missingness_v1'


def make_joint_mask(original, rate, mask_seed=DEFAULT_MASK_SEED):
    """Nested prefix mask over ALL catalog items, applied jointly to C/B/T.

    Unlike single-source missingness (which samples r% of originally available
    items per source), r here is the fraction of the entire Train-base catalog.
    Natural missingness is strictly preserved: effective = original * (1 - selected).
    """
    if not 0.0 <= float(rate) <= 1.0:
        raise ValueError('Invalid missing rate')
    for source in SOURCES:
        if source not in original:
            raise ValueError('Missing required source in availability masks: ' + source)
    bases = {}
    n_items = None
    for source in SOURCES:
        base = np.asarray(_array(original[source])).reshape(-1)
        if not len(base) or not np.isfinite(base).all() or not np.isin(base, [0, 1]).all():
            raise ValueError('Availability must be a nonempty binary vector: ' + source)
        if n_items is None:
            n_items = len(base)
        elif len(base) != n_items:
            raise ValueError('Catalog availability length mismatch across sources')
        bases[source] = base.astype(int)

    order = np.random.default_rng(int(mask_seed)).permutation(n_items)
    selected = np.zeros(n_items, dtype=bool)
    selected[order[:round(float(rate) * n_items)]] = True

    active = {s: v.clone() for s, v in original.items()}
    cols = dict(model_item_id=np.arange(1, n_items + 1), selected_for_mask=selected.astype(int))
    for source in SOURCES:
        active[source][selected] = 0
        eff = _array(active[source]).reshape(-1).astype(int)
        cols[f'original_available_{source}'] = bases[source]
        cols[f'effective_available_{source}'] = eff
        cols[f'newly_masked_{source}'] = (bases[source] - eff).astype(int)

    table = pd.DataFrame(cols)
    return active, table


def compute_joint_counts(original, active, table, histories, targets):
    """Compute catalog-level and actual query-level missingness diagnostics."""
    n_items = len(table)
    selected = table['selected_for_mask'].to_numpy(dtype=bool)
    selected_count = int(selected.sum())

    valid = histories > 0
    indices = np.maximum(histories - 1, 0)
    total_tokens = int(valid.sum())
    selected_hist = selected[indices] & valid
    selected_tokens = int(selected_hist.sum())
    contexts = int(len(histories))
    contexts_any = int(selected_hist.any(axis=1).sum())
    has_valid = valid.any(axis=1)
    contexts_all = int((has_valid & (~valid | selected_hist).all(axis=1)).sum())

    targets_arr = np.asarray(targets, dtype=np.int64)
    in_catalog = targets_arr > 0
    in_catalog_count = int(in_catalog.sum())
    masked_targets = int(selected[targets_arr[in_catalog] - 1].sum()) if in_catalog_count else 0

    counts = dict(
        catalog_items=n_items,
        selected_catalog_items=selected_count,
        selected_catalog_fraction=selected_count / n_items if n_items else 0.0,
        contexts=contexts,
        history_tokens=total_tokens,
        selected_history_tokens=selected_tokens,
        selected_history_token_rate=selected_tokens / total_tokens if total_tokens else 0.0,
        contexts_with_any_selected_history=contexts_any,
        contexts_with_any_selected_history_rate=contexts_any / contexts if contexts else 0.0,
        contexts_with_all_selected_history=contexts_all,
        contexts_with_all_selected_history_rate=contexts_all / contexts if contexts else 0.0,
        in_catalog_targets=in_catalog_count,
        masked_in_catalog_targets=masked_targets,
        masked_in_catalog_target_rate=masked_targets / in_catalog_count if in_catalog_count else 0.0,
        candidate_masked_positions=selected_count * contexts,
    )

    total_newly_masked_items = 0
    for source in SOURCES:
        orig_arr = _array(original[source]).reshape(-1).astype(int)
        eff_arr = _array(active[source]).reshape(-1).astype(int)
        orig_avail = int(orig_arr.sum())
        eff_avail = int(eff_arr.sum())
        newly = orig_avail - eff_avail
        total_newly_masked_items += newly

        orig_hist = int((orig_arr[indices] * valid).sum())
        eff_hist = int((eff_arr[indices] * valid).sum())
        newly_hist = orig_hist - eff_hist

        counts[f'original_available_{source}'] = orig_avail
        counts[f'effective_available_{source}'] = eff_avail
        counts[f'newly_masked_{source}'] = newly
        counts[f'effective_catalog_coverage_{source}'] = eff_avail / n_items if n_items else 0.0
        counts[f'original_available_history_tokens_{source}'] = orig_hist
        counts[f'effective_available_history_tokens_{source}'] = eff_hist
        counts[f'newly_masked_history_tokens_{source}'] = newly_hist
        counts[f'effective_history_missing_rate_{source}'] = (
            1.0 - (eff_hist / total_tokens) if total_tokens else 0.0
        )

    counts['total_newly_masked_source_entries'] = total_newly_masked_items
    return counts


def _diagnostic(job, seed, family, cases):
    a, b = cases[0.0], cases[0.8]
    if not np.array_equal(a[1][['user_idx', 'target_idx']].to_numpy(), b[1][['user_idx', 'target_idx']].to_numpy()):
        raise ValueError('Unpaired joint missingness ranks')
    if a[2]['input_sha256'] != b[2]['input_sha256'] or a[2]['user_indices'] != b[2]['user_indices']:
        raise ValueError('Logit probe contexts differ between zero and 80 percent')
    changed = int(np.count_nonzero(a[1]['rank'].to_numpy() != b[1]['rank'].to_numpy()))
    flat = max(c[0]['ndcg_10'] for c in cases.values()) - min(c[0]['ndcg_10'] for c in cases.values()) <= 1e-14
    probe = b[2]
    logits = probe['versus_zero']
    if logits['logits_zero_sha256'] != a[2]['logits_sha256']:
        raise ValueError('Zero-vs-80 logit comparison uses a different baseline')
    if (
        logits['changed_logits'] < 0
        or logits['changed_logits'] > np.prod(probe['shape'])
        or logits['logits_max_abs'] < 0
        or logits['logits_l1'] < 0
    ):
        raise ValueError('Invalid logit comparison statistics')
    if bool(logits['changed_logits']) != bool(logits['logits_max_abs']) or logits['logits_l1'] < logits['logits_max_abs']:
        raise ValueError('Inconsistent logit comparison statistics')
    no_effective_removal = b[0]['counts']['total_newly_masked_source_entries'] == 0
    pending = bool(not no_effective_removal and not logits['changed_logits'])
    status = (
        'NOT_APPLICABLE_NO_EFFECTIVE_REMOVAL' if no_effective_removal else
        'REVIEW_REQUIRED' if pending else
        'VERIFIED_EFFECT_FLAT_METRIC' if flat else
        'VERIFIED_EFFECT'
    )
    reason = (
        'No originally available source entries were removed at the configured rate' if no_effective_removal else
        'Identical probe logits despite effective joint masking require an explanation' if pending else
        'Joint C/B/T mask reached both scoring stages; metric flatness is reported without claiming immunity'
    )
    rank_file = lambda c: next(p for p in c[0]['files'] if p.endswith('per_user_test.csv'))
    return dict(
        case_id=f'{job}/joint_cbt',
        seed=seed,
        model=family,
        changed_rank_users_0_vs_80=changed,
        identical_rank_files_0_vs_80=a[0]['files'][rank_file(a)] == b[0]['files'][rank_file(b)],
        ndcg_delta_80_minus_0=b[0]['ndcg_10'] - a[0]['ndcg_10'],
        flat_metric_curve=flat,
        history_mask_verified=bool(probe.get('effective_mask_verified')),
        candidate_mask_verified=bool(probe.get('effective_mask_verified')),
        logits_changed_0_vs_80=int(logits['changed_logits']),
        logits_max_abs_0_vs_80=float(logits['logits_max_abs']),
        status=status,
        reason=reason,
    )


def summarize_joint_results(frame):
    """Aggregate per-seed G3b results to mean +/- SD and relative degradation vs r=0."""
    df = frame.copy()
    zero = df[df['missing_rate'] == 0.0][['seed', 'model', 'ndcg_10']].rename(columns={'ndcg_10': 'ndcg_10_clean'})
    merged = df.merge(zero, on=['seed', 'model'], how='left')
    merged['rel_degradation_pct'] = np.where(
        merged['ndcg_10_clean'] > 0,
        (merged['ndcg_10_clean'] - merged['ndcg_10']) / merged['ndcg_10_clean'] * 100.0,
        0.0,
    )
    rows = []
    for (model, rate), grp in merged.groupby(['model', 'missing_rate'], sort=True):
        ddof = 1 if len(grp) > 1 else 0
        row = dict(
            model=model,
            missing_rate=float(rate),
            n_seeds=int(len(grp)),
            ndcg_10_mean=float(grp['ndcg_10'].mean()),
            ndcg_10_sd=float(grp['ndcg_10'].std(ddof=ddof)),
            recall_10_mean=float(grp['recall_10'].mean()),
            recall_10_sd=float(grp['recall_10'].std(ddof=ddof)),
            ndcg_20_mean=float(grp['ndcg_20'].mean()),
            ndcg_20_sd=float(grp['ndcg_20'].std(ddof=ddof)),
            recall_20_mean=float(grp['recall_20'].mean()),
            recall_20_sd=float(grp['recall_20'].std(ddof=ddof)),
            rel_degradation_pct_mean=float(grp['rel_degradation_pct'].mean()),
            rel_degradation_pct_sd=float(grp['rel_degradation_pct'].std(ddof=ddof)),
            selected_catalog_fraction=float(grp['selected_catalog_fraction'].iloc[0]),
            selected_history_token_rate=float(grp['selected_history_token_rate'].iloc[0]),
            contexts_with_any_selected_history_rate=float(grp['contexts_with_any_selected_history_rate'].iloc[0]),
            contexts_with_all_selected_history_rate=float(grp['contexts_with_all_selected_history_rate'].iloc[0]),
            masked_in_catalog_target_rate=float(grp['masked_in_catalog_target_rate'].iloc[0]),
        )
        for source in SOURCES:
            row[f'effective_catalog_coverage_{source}'] = float(grp[f'effective_catalog_coverage_{source}'].iloc[0])
            row[f'effective_history_missing_rate_{source}'] = float(grp[f'effective_history_missing_rate_{source}'].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def run_joint_missingness(run, key, mask_seed=DEFAULT_MASK_SEED):
    """Evaluate frozen early_CBT and early_sd checkpoints under joint C/B/T missingness."""
    from ..training.checkpoint2_trainer import batches, evaluate
    from .checkpoint2 import rank_frame

    run.foundation(key, SEEDS)
    run.guard(inference=True)
    data = run.dataset(key)
    samples = data['split'].test_samples
    if not len(samples):
        raise ValueError('No test contexts available for joint missingness evaluation')

    root = run.output / key
    root.mkdir(parents=True, exist_ok=True)
    original = {s: v.detach().cpu().clone() for s, v in data['masks'].items()}
    contexts = context_signature(samples)
    histories = np.asarray([s.history for s in samples], dtype=np.int64)
    targets = np.asarray([s.target for s in samples], dtype=np.int64)
    rates = sorted(map(float, run.config['missing_rates']))
    if len(set(rates)) != len(rates) or 0.0 not in rates or 0.8 not in rates:
        raise ValueError('Unique missing rates must include 0.0 and 0.8')

    mask_seed = int(mask_seed)
    rows, diagnostics, files = [], [], {}
    mask_cache = {}
    for rate in rates:
        active, table = make_joint_mask(original, rate, mask_seed=mask_seed)
        relative = f'{EVIDENCE_DIR}/masks/joint_{mask_seed}_{rate:.2f}.csv'
        path = root / relative
        _record_file(path, lambda p, t=table: t.to_csv(p, index=False, lineterminator='\n'))
        saved = pd.read_csv(path)
        if not saved.equals(table):
            raise ValueError('Saved joint effective mask differs from deterministic mask')
        files[relative] = sha(path)
        counts = compute_joint_counts(original, active, table, histories, targets)
        mask_cache[rate] = (active, table, relative, counts)

    for seed in SEEDS:
        for family in MODELS:
            job = f'{family}_{seed}'
            model_hash = run.model_hash(key, job)
            adapter = None
            cases = {}
            zero_scores = None
            for rate in rates:
                active, table, mask_rel, counts = mask_cache[rate]
                mask_signature = digest({s: _array(v).tolist() for s, v in active.items()})
                relative = f'{EVIDENCE_DIR}/{job}/joint_{rate:.2f}'
                folder = root / relative
                marker = folder / 'manifest.json'
                signature = dict(
                    evaluation_version=VERSION,
                    protocol='joint_item_level_metadata_missingness',
                    model=model_hash,
                    job=job,
                    seed=int(seed),
                    mask_seed=mask_seed,
                    missing_rate=rate,
                    contexts_sha256=contexts,
                    data=data['signature'],
                    mask_sha256=mask_signature,
                    mask_file_sha256=files[mask_rel],
                    batch_size=run.config['batch_size'],
                )
                if marker.exists():
                    rec = json.loads(marker.read_text(encoding='utf-8'))
                    if rec['signature'] != signature:
                        raise ValueError('Joint missingness case signature changed')
                    _verify_files(root, rec['files'])
                else:
                    if adapter is None:
                        adapter = run.load_job(key, job)
                    adapter.model.eval()
                    batch = next(iter(batches(samples, adapter.attrs, adapter.masks, run.config['batch_size'])))
                    ids = batch['item_seqs']
                    if rate == 0.8 and zero_scores is None:
                        _, zero_scores = probe_adapter(adapter, ids, original)
                    probe, scores = probe_adapter(adapter, ids, active)
                    probe.update(
                        user_indices=list(map(int, batch['user_indices'])),
                        target_indices=list(map(int, batch['targets'].tolist())),
                    )
                    if rate == 0.0:
                        zero_scores = scores
                    if rate == 0.8:
                        delta = np.abs(scores.astype(np.float64) - zero_scores.astype(np.float64))
                        probe['versus_zero'] = dict(
                            logits_l1=float(delta.sum()),
                            logits_max_abs=float(delta.max()),
                            changed_logits=int(np.count_nonzero(delta)),
                            logits_zero_sha256=tensor_sha(zero_scores),
                        )
                    result = evaluate(adapter, samples, run.config['batch_size'])
                    f = rank_frame(result)
                    folder.mkdir(parents=True, exist_ok=True)
                    ranks = folder / 'per_user_test.csv'
                    f.to_csv(ranks, index=False, lineterminator='\n')
                    probe_path = folder / 'probe.json'
                    write_json(probe_path, probe)
                    case_files = {
                        mask_rel: files[mask_rel],
                        ranks.relative_to(root).as_posix(): sha(ranks),
                        probe_path.relative_to(root).as_posix(): sha(probe_path),
                    }
                    if rate == 0.8:
                        columns = np.linspace(0, scores.shape[1] - 1, min(8, scores.shape[1]), dtype=int)
                        paired = pd.DataFrame([
                            dict(
                                user_idx=int(u),
                                model_item_id=int(c + 1),
                                logit_zero=float(zero_scores[i, c]),
                                logit_80=float(scores[i, c]),
                                difference=float(scores[i, c] - zero_scores[i, c]),
                                candidate_joint_masked=int(table['selected_for_mask'].iloc[c]),
                            )
                            for i, u in enumerate(batch['user_indices'])
                            for c in columns
                        ])
                        paired_path = folder / 'paired_logit_probe.csv'
                        paired.to_csv(paired_path, index=False, lineterminator='\n')
                        case_files[paired_path.relative_to(root).as_posix()] = sha(paired_path)
                    rec = dict(
                        signature=signature,
                        counts=counts,
                        ndcg_10=float(f['ndcg@10'].mean()),
                        recall_10=float(f['recall@10'].mean()),
                        ndcg_20=float(f['ndcg@20'].mean()),
                        recall_20=float(f['recall@20'].mean()),
                        files=case_files,
                    )
                    write_json(marker, rec)

                files.update(rec['files'])
                files[marker.relative_to(root).as_posix()] = sha(marker)
                ranks_path = folder / 'per_user_test.csv'
                f = pd.read_csv(ranks_path)
                cases[rate] = (rec, f, json.loads((folder / 'probe.json').read_text(encoding='utf-8')))
                rows.append(
                    dict(
                        dataset=key,
                        seed=int(seed),
                        mask_seed=mask_seed,
                        model=family,
                        missing_rate=rate,
                        ndcg_10=rec['ndcg_10'],
                        recall_10=rec['recall_10'],
                        ndcg_20=rec['ndcg_20'],
                        recall_20=rec['recall_20'],
                        model_sha256=model_hash,
                        mask_sha256=mask_signature,
                        mask_file_sha256=files[mask_rel],
                        rank_sha256=sha(ranks_path),
                        probe_sha256=sha(folder / 'probe.json'),
                        case_manifest=marker.relative_to(root).as_posix(),
                        **rec['counts'],
                    )
                )
            diagnostics.append(_diagnostic(job, int(seed), family, cases))

    df_rows = pd.DataFrame(rows)
    summary_path = root / 'joint_missingness.csv'
    df_rows.to_csv(summary_path, index=False, lineterminator='\n')

    agg_path = root / 'joint_missingness_summary.csv'
    summarize_joint_results(df_rows).to_csv(agg_path, index=False, lineterminator='\n')

    diag_path = root / 'joint_missingness_diagnostics.csv'
    pd.DataFrame(diagnostics).to_csv(diag_path, index=False, lineterminator='\n')

    files['joint_missingness_diagnostics.csv'] = sha(diag_path)
    files['joint_missingness_summary.csv'] = sha(agg_path)
    write_json(
        root / 'joint_missingness_binding.json',
        dict(
            evaluation_version=VERSION,
            protocol='joint_item_level_metadata_missingness',
            sha256=sha(summary_path),
            rows=len(rows),
            data=data['signature'],
            contexts_sha256=contexts,
            evidence_sha256=files,
            context_count=len(samples),
            context_keys_sha256=digest([[int(s.user_idx), int(s.target)] for s in samples]),
            models={f'{m}_{s}': run.model_hash(key, f'{m}_{s}') for s in SEEDS for m in MODELS},
            source_sha256=sha(Path(__file__)),
            rates=rates,
            seeds=list(SEEDS),
            mask_seed=mask_seed,
            families=list(MODELS),
            sources=list(SOURCES),
        ),
    )
    return inspect_joint_evidence(root)


def inspect_joint_evidence(root, expected=None):
    """Pure CPU artifact audit for G3b; never loads checkpoints or runs inference."""
    root = Path(root)
    binding = json.loads((root / 'joint_missingness_binding.json').read_text(encoding='utf-8'))
    if binding.get('evaluation_version') != VERSION:
        raise ValueError('Joint missingness requires evidence v1')
    if binding.get('protocol') != 'joint_item_level_metadata_missingness':
        raise ValueError('Unexpected joint missingness protocol identifier')
    if binding.get('source_sha256') != sha(Path(__file__)):
        raise ValueError('Joint missingness implementation changed')
    if sha(root / 'joint_missingness.csv') != binding['sha256']:
        raise ValueError('Joint missingness summary changed')
    _verify_files(root, binding['evidence_sha256'])

    frame = pd.read_csv(root / 'joint_missingness.csv')
    keys = {(int(s), m, float(r)) for s in binding['seeds'] for m in binding['families'] for r in binding['rates']}
    actual = set(zip(frame.seed.astype(int), frame.model, frame.missing_rate.astype(float)))
    if actual != keys or len(frame) != len(keys) or len(frame) != binding['rows'] or not np.isfinite(frame.ndcg_10).all():
        raise ValueError('Incomplete joint missingness coverage')
    if expected:
        for name, value in expected.items():
            if binding.get(name) != value:
                raise ValueError('Joint missingness binding mismatch: ' + name)

    # Verify nestedness across rates for the saved catalog masks
    masks_by_rate = {}
    case_groups = {}
    for row in frame.to_dict('records'):
        if row['case_manifest'] not in binding['evidence_sha256']:
            raise ValueError('Unbound joint case manifest')
        rec = json.loads(_checked(root, row['case_manifest']).read_text(encoding='utf-8'))
        if any(binding['evidence_sha256'].get(p) != h for p, h in rec['files'].items()):
            raise ValueError('Unbound joint case artifact')
        for name in ['evaluation_version', 'protocol', 'data', 'contexts_sha256', 'mask_seed']:
            if rec['signature'][name] != binding[name]:
                raise ValueError('Joint case does not belong to aggregate binding: ' + name)

        mask_rel = next(p for p in rec['files'] if '/masks/' in p)
        table = pd.read_csv(_checked(root, mask_rel))
        if not np.array_equal(table.model_item_id, np.arange(1, len(table) + 1)):
            raise ValueError('Invalid saved joint item IDs')
        selected = table['selected_for_mask'].to_numpy()
        if not np.isin(selected, [0, 1]).all():
            raise ValueError('Invalid selected_for_mask values')
        if int(selected.sum()) != round(float(row['missing_rate']) * len(table)):
            raise ValueError('Saved joint catalog mask count disagrees with rate')
        masks_by_rate[float(row['missing_rate'])] = selected

        for source in SOURCES:
            orig = table[f'original_available_{source}'].to_numpy()
            eff = table[f'effective_available_{source}'].to_numpy()
            newly = table[f'newly_masked_{source}'].to_numpy()
            if not np.isin(orig, [0, 1]).all() or not np.isin(eff, [0, 1]).all():
                raise ValueError('Invalid binary source availability in saved joint mask')
            expected_eff = orig * (1 - selected)
            if not np.array_equal(eff, expected_eff) or not np.array_equal(newly, orig - eff):
                raise ValueError('Joint mask altered natural missingness for ' + source)

        count = rec['counts']
        probe_rel = next(p for p in rec['files'] if p.endswith('/probe.json'))
        probe = json.loads(_checked(root, probe_rel).read_text(encoding='utf-8'))
        if not probe.get('effective_mask_verified') or probe.get('calls') != dict(history=1, candidate=1):
            raise ValueError('Both scoring masks not verified for joint missingness')
        if rec['signature']['job'] != f"{row['model']}_{row['seed']}" or rec['signature']['model'] != row['model_sha256']:
            raise ValueError('Joint case model identity mismatch')
        if row['model_sha256'] != binding['models'][rec['signature']['job']]:
            raise ValueError('Joint case model differs from checkpoint binding')
        for name, value in count.items():
            if not np.isclose(row[name], value, rtol=0, atol=1e-12):
                raise ValueError('Summary count differs from case evidence: ' + name)

        ranks_rel = next(p for p in rec['files'] if p.endswith('/per_user_test.csv'))
        ranks = pd.read_csv(_checked(root, ranks_rel))
        required = ['user_idx', 'target_idx', 'rank', 'ndcg@10']
        if not all(c in ranks for c in required) or len(ranks) != count['contexts'] or len(ranks) != binding['context_count'] or ranks.user_idx.duplicated().any():
            raise ValueError('Invalid or duplicate joint missingness user/context count')
        if digest(ranks[['user_idx', 'target_idx']].astype(int).values.tolist()) != binding['context_keys_sha256']:
            raise ValueError('Rank user/target sequence differs from test contexts')
        ndcg = np.where(
            (ranks.target_idx > 0) & (ranks['rank'] >= 1) & (ranks['rank'] <= min(10, count['catalog_items'])),
            1.0 / np.log2(1.0 + np.maximum(ranks['rank'], 1)),
            0.0,
        )
        if not np.allclose(ndcg, ranks['ndcg@10'], rtol=0, atol=1e-14) or not np.isclose(float(ndcg.mean()), row['ndcg_10'], rtol=0, atol=1e-14):
            raise ValueError('Joint missingness metrics disagree with saved ranks')
        if float(row['missing_rate']) == 0.8:
            pair_rel = next((p for p in rec['files'] if p.endswith('/paired_logit_probe.csv')), None)
            if pair_rel is None:
                raise ValueError('Missing paired logit probe at 80%')
            paired = pd.read_csv(_checked(root, pair_rel))
            if not np.isfinite(paired[['logit_zero', 'logit_80', 'difference']].to_numpy()).all() or not np.allclose(
                paired.logit_80 - paired.logit_zero, paired.difference, rtol=1e-6, atol=1e-7
            ):
                raise ValueError('Invalid paired logit values')

        case_groups.setdefault((int(row['seed']), row['model']), {})[float(row['missing_rate'])] = (rec, ranks, probe)

    sorted_rates = sorted(masks_by_rate)
    for r_lo, r_hi in zip(sorted_rates, sorted_rates[1:]):
        if np.any(masks_by_rate[r_lo] > masks_by_rate[r_hi]):
            raise ValueError(f'Joint catalog masks are not nested between {r_lo} and {r_hi}')

    diagnostic = pd.read_csv(root / 'joint_missingness_diagnostics.csv')
    computed = pd.DataFrame([_diagnostic(f'{m}_{s}', s, m, cases) for (s, m), cases in case_groups.items()])
    try:
        pd.testing.assert_frame_equal(
            diagnostic.sort_values('case_id').reset_index(drop=True),
            computed.sort_values('case_id').reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-14,
        )
    except AssertionError as exc:
        raise ValueError('Joint diagnostic claims disagree with actual case evidence') from exc

    pending = diagnostic.loc[diagnostic.status == 'REVIEW_REQUIRED', 'case_id'].tolist()
    return dict(
        status='REVIEW_REQUIRED' if pending else 'PASS',
        pending_cases=pending,
        rows=len(frame),
        evaluation_version=VERSION,
        protocol='joint_item_level_metadata_missingness',
        mask_seed=binding['mask_seed'],
    )


def validate_joint_missingness(run, key, mask_seed=DEFAULT_MASK_SEED):
    data = run.dataset(key)
    expected = dict(
        data=data['signature'],
        contexts_sha256=context_signature(data['split'].test_samples),
        context_count=len(data['split'].test_samples),
        context_keys_sha256=digest([[int(s.user_idx), int(s.target)] for s in data['split'].test_samples]),
        seeds=list(SEEDS),
        mask_seed=int(mask_seed),
        families=list(MODELS),
        sources=list(SOURCES),
        rates=sorted(map(float, run.config['missing_rates'])),
        models={f'{m}_{s}': run.model_hash(key, f'{m}_{s}') for s in SEEDS for m in MODELS},
    )
    result = inspect_joint_evidence(run.output / key, expected)
    if result['status'] != 'PASS':
        raise ValueError('Joint missingness requires review: ' + ', '.join(result['pending_cases']))
    return result


def plot_joint_missingness(csv_by_dataset, output_pdf):
    """Render an LNCS-width (12.2 cm, >=7.5 pt) 1x3 joint missingness figure."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

    blue = (0.1372549, 0.4156863, 0.5450981)
    brown = (0.6392157, 0.4156863, 0.2588235)
    grid_color = '#b8bcc0'
    cm_to_in = 1.0 / 2.54

    labels = {'beauty': '(a) Beauty', 'sports': '(b) Sports', 'toys': '(c) Toys'}
    datasets = [k for k in ['beauty', 'sports', 'toys'] if k in csv_by_dataset]
    if not datasets:
        raise ValueError('No dataset CSVs provided for joint missingness plot')

    fig, axes = plt.subplots(1, len(datasets), figsize=(12.2 * cm_to_in, 4.9 * cm_to_in))
    if len(datasets) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.125, right=0.985, top=0.77, bottom=0.22, wspace=0.35)

    for idx, (ax, key) in enumerate(zip(axes, datasets)):
        df = pd.read_csv(csv_by_dataset[key])
        agg = summarize_joint_results(df)
        ax.grid(True, color=grid_color, linewidth=0.5, alpha=0.6, zorder=0)
        for model, color, ls, marker in [
            ('early_CBT', brown, (0, (3.2, 1.8)), 's'),
            ('early_sd', blue, '-', 'o'),
        ]:
            sub = agg[agg['model'] == model].sort_values('missing_rate')
            xs = sub['missing_rate'].to_numpy() * 100.0
            ys = sub['ndcg_10_mean'].to_numpy()
            sd = sub['ndcg_10_sd'].to_numpy()
            ax.fill_between(xs, ys - sd, ys + sd, color=color, alpha=0.14, linewidth=0, zorder=1)
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.2, marker=marker, ms=3.0, zorder=3)
        ax.set_title(labels.get(key, key), fontsize=8.2, pad=4.0)
        ax.set_xlim(-4.0, 84.0)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xticklabels(['0', '20', '40', '60', '80'], fontsize=7.5)
        ax.tick_params(axis='y', labelsize=7.5, pad=2.0, length=2.8)
        ax.tick_params(axis='x', pad=2.0, length=2.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if idx == 0:
            ax.set_ylabel('Test NDCG@10', fontsize=8.0, labelpad=4.0)

    fig.supxlabel('Jointly masked catalog items (%)', fontsize=8.0, x=0.555, y=0.04)
    handles = [
        Line2D([0], [0], color=brown, linestyle=(0, (3.2, 1.8)), lw=1.2, marker='s', ms=3.0, label='Without source dropout'),
        Line2D([0], [0], color=blue, linestyle='-', lw=1.2, marker='o', ms=3.0, label='With source dropout'),
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.555, 0.985),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        handletextpad=0.45,
        columnspacing=1.6,
    )
    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf)
    plt.close(fig)
    return output_pdf
