"""G3b post-review runner: joint item-level metadata missingness (inference-only).

Default --stage plan never trains or runs inference. Evaluates frozen early_CBT
and early_sd checkpoints across nested catalog-wide prefixes where C, B, and T
are masked simultaneously in both history and candidate representations while
preserving natural missingness. Never framed as true unseen-item cold-start.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from taimma.experiments.joint_missingness import (
    DEFAULT_MASK_SEED,
    inspect_joint_evidence,
    plot_joint_missingness,
    run_joint_missingness,
)


def resolve_input_roots(repo, config, args):
    saved = {}
    reuse = getattr(args, 'reuse_memo', None)
    if reuse:
        protocol = Path(repo) / reuse / 'beauty/protocol.lock.json'
        if protocol.is_file():
            saved = json.loads(protocol.read_text(encoding='utf-8'))['config'].get('input_roots', {})
    defaults = dict(
        early='runs/checkpoint2_full_20261106',
        late='runs/checkpoint2_late_20261106',
        diagnostics='runs/checkpoint2_20261106',
    )
    return {
        key: str((Path(repo) / (getattr(args, key + '_root', None) or saved.get(key) or config.get('input_roots', {}).get(key) or value)).resolve())
        for key, value in defaults.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['plan', 'run', 'audit', 'plot'], default='plan')
    p.add_argument('--datasets', nargs='+', choices=['beauty', 'sports', 'toys'], default=['beauty', 'sports', 'toys'])
    p.add_argument('--config', default='configs/experiments/memo0711.yaml')
    p.add_argument('--early-root')
    p.add_argument('--late-root')
    p.add_argument('--diagnostics-root')
    p.add_argument('--reuse-memo', help='Existing memo run directory to resolve input_roots; never overwritten')
    p.add_argument('--output', default='runs/g3b_joint_missingness')
    p.add_argument('--mask-seed', type=int, default=DEFAULT_MASK_SEED)
    p.add_argument('--execute-inference', action='store_true')
    p.add_argument('--figure-out', default='results/g3b_joint_missingness.pdf')
    a = p.parse_args()

    if a.stage == 'plan':
        print(
            json.dumps(
                dict(
                    task='G3b',
                    protocol='joint_item_level_metadata_missingness',
                    training=False,
                    inference_only=True,
                    datasets=a.datasets,
                    models=['early_CBT', 'early_sd'],
                    seeds=[42, 43, 44],
                    rates=[0.0, 0.2, 0.4, 0.6, 0.8],
                    mask_seed=a.mask_seed,
                    mask_definition='Nested prefix of round(r * N_catalog) items from one fixed catalog permutation; masks C/B/T simultaneously in history and candidate scoring while preserving natural missingness.',
                    framing_note='Report both catalog-level r and actual query-level missingness; do not describe as true unseen-item cold-start.',
                    output=a.output,
                ),
                indent=2,
            )
        )
        return 0

    output = (ROOT / a.output).resolve()

    if a.stage == 'audit':
        results = {key: inspect_joint_evidence(output / key) for key in a.datasets}
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0 if all(v['status'] == 'PASS' for v in results.values()) else 2

    if a.stage == 'plot':
        csvs = {key: output / key / 'joint_missingness.csv' for key in a.datasets}
        missing = [str(pth) for pth in csvs.values() if not pth.is_file()]
        if missing:
            raise FileNotFoundError('Missing joint_missingness.csv files: ' + ', '.join(missing))
        out_pdf = plot_joint_missingness(csvs, (ROOT / a.figure_out).resolve())
        print(json.dumps(dict(figure=str(out_pdf), datasets=a.datasets), indent=2))
        return 0

    if not a.execute_inference:
        p.error('--stage run requires --execute-inference on the locked RTX 4060 host; inspect --stage plan first')

    import yaml
    from contextlib import ExitStack
    from taimma.experiments.memo0711 import Memo0711
    from taimma.experiments.checkpoint2 import exclusive

    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding='utf-8'))
    cfg['input_roots'] = resolve_input_roots(ROOT, cfg, a)
    if not Path(cfg['input_roots']['early']).is_dir():
        raise FileNotFoundError('Wrong early input root; not a request to retrain: ' + cfg['input_roots']['early'])

    run = Memo0711(ROOT, cfg, a.output, execute_training=False, execute_inference=True)
    if a.reuse_memo:
        run.adopt_memo((ROOT / a.reuse_memo).resolve(), a.datasets)

    summary = {}
    with ExitStack() as stack:
        for key in sorted(set(a.datasets)):
            stack.enter_context(exclusive(run.output / key / 'g3b_execution.lock'))
        for key in a.datasets:
            summary[key] = run_joint_missingness(run, key, mask_seed=a.mask_seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
