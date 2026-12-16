# TAIMMA 2027 Paper 219 — Camera-Ready Experiment Extension

This extension implements the **12 December 2026** supervisor-approved post-review sensitivity checks and archival statistical corrections without altering the locked `F2` validation decision, historical `results/paper/` (`v1.0.0`), or `runs/memo0711_v3/`.

- **Authoritative config:** `configs/experiments/camera_ready_20261212.yaml`
- **Entry point:** `scripts/run_camera_ready.py`
- **Private runtime root:** `runs/camera_ready_20261212/<package>/<dataset>/`
- **Compact public staging export:** `results/camera_ready_20261212/release_v1_1_0_rc/`

## Optional K4 and G2 inputs

K4 requires the original seed-42 completed.json from runs/checkpoint2_20261106/beauty/jobs/K4/.
Keep this original record when transferring the diagnostic archive. Extra seeds train jointly from scratch, as in the historical K4.
G2 reuses nine Sports ID, Early CBT and EarlySD checkpoints for seeds 42-44.
Missing completed records can be read from the bundled frozen v3 metadata. Keep sports/protocol.lock.json with the archive so adoption verifies identical training and validation contexts. Use the original checkpoints under runs/memo0711_v3, not G1 global-split models.
A failed preflight does not authorize fitting. Run preflight and fit with &&.

## Non-Negotiable Rules
1. Original `F2` decision and `results/paper/` (`v1.0.0`) remain untouched.
2. Default `--stage plan` and `--stage preflight` are read-only and never fit or run inference.
3. Title embedding encoding requires `--execute-title-encoding`; training requires `--execute-training`; inference/Test release requires `--execute-inference`; Test release additionally requires `--stage freeze --freeze-tag <existing-reviewed-tag>` on a clean Git checkout.
4. Opt-in packages (`g2`, `g3c`, `k4`) are excluded from `--package all` by default and must be requested explicitly.

## Quick Commands (CPU vs Server GPU)

### 1. Windows / Local CPU (Read-Only Checks, Tests, & Archival CPU Work)
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -B scripts/paper_results.py verify
.\.venv\Scripts\python.exe -m pytest tests/test_camera_ready_*.py -q

.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage plan
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage preflight --package temporal-audit
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage preflight --package g3a
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage preflight --package corrected-p

.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage analyze --package temporal-audit
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage analyze --package g3a
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage analyze --package corrected-p

.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage prepare --package g1 --datasets beauty sports toys
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage audit
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage report
.\.venv\Scripts\python.exe scripts/run_camera_ready.py --stage verify-export
```

### Server checks before any GPU work

Use the original raw files, metadata and private v3 archive. A Git checkout alone does not contain them.
Check from the project root in the intended Python environment.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -B -m metadata_pipeline.validate --dataset all --raw_root data/raw --verify-raw-hash
python -B scripts/paper_results.py verify
python -B scripts/run_camera_ready.py --stage preflight --package g1 --datasets beauty sports toys
python -B scripts/run_camera_ready.py --stage preflight --package g3b --datasets beauty sports toys
python -B scripts/run_camera_ready.py --stage preflight --package g3d --datasets beauty
python -B -c "from taimma.experiments.camera_ready.common import load_camera_ready_config, verify_locked_env; print(verify_locked_env(load_camera_ready_config()['environment']))"
```

- G1 preflight checks original inputs. Re-run prepare on any old partial G1 Sports staging directory before encoding. A literal Title such as `null` stays available as in the original catalog. An empty cell stays missing. Use a fresh `--output` consistently across stages for any finalized or locked dataset.
- G3b accepts a checkpoint-only v3 jobs directory. Missing completed.json is read from configs/experiments/camera_ready_v3_job_records.json, bound byte-for-byte to results/paper/run/freeze.json. Existing records and checkpoint SHA-256 are still verified. Keep the checkpoint at its original attempt path. G3b requires frozen weights and the matching original per-user test ranks. Preserve `robustness_evidence_v3` for jobs without a direct rank file. The zero-mask check covers both new and resumed cases.
- G3d can use the five archived Train-meta delta files or the explicit recovery stage with original checkpoints. Preserve the recovery manifest. The CPU audit covers the three CPU analyses only. Check each GPU package separately.

### 2. Server GPU Workflow (RTX 4060, `runs/memo0711_v3` with `.pt` weights)
```bash
cd /home/ubuntu/projects/uasf-seqrec
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

# G1 Beauty (mandatory P1) — repeat for sports toys after Beauty checks pass
python scripts/run_camera_ready.py --stage prepare --package g1 --datasets beauty
python -u scripts/run_camera_ready.py --stage encode-titles --package g1 --datasets beauty --execute-title-encoding
python scripts/run_camera_ready.py --stage lock --package g1 --datasets beauty
python -u scripts/run_camera_ready.py --stage fit --package g1 --datasets beauty --execute-training
# Commit & create reviewed Git tag before freeze:
# git tag -a taimma-cr-g1-beauty-20261215 -m "Freeze G1 Beauty validation"
python scripts/run_camera_ready.py --stage freeze --package g1 --datasets beauty --freeze-tag <reviewed-tag>
python -u scripts/run_camera_ready.py --stage release-test --package g1 --datasets beauty --execute-inference

# G3b Joint Missingness (inference-only across beauty sports toys)
python scripts/run_camera_ready.py --stage preflight --package g3b
python -u scripts/run_camera_ready.py --stage release-test --package g3b --datasets beauty sports toys --execute-inference

# G3d Non-Harmful Gate on Beauty (seeds 42-46)
python scripts/run_camera_ready.py --stage preflight --package g3d
# Only if utility_both_labels.csv is absent locally/on server:
# python -u scripts/run_camera_ready.py --stage recover-train-meta-deltas --package g3d --execute-inference
python scripts/run_camera_ready.py --stage prepare --package g3d
python scripts/run_camera_ready.py --stage lock --package g3d
python -u scripts/run_camera_ready.py --stage fit --package g3d --execute-training
python scripts/run_camera_ready.py --stage freeze --package g3d --freeze-tag <reviewed-tag>
python -u scripts/run_camera_ready.py --stage release-test --package g3d --execute-inference

# Final reporting & export verification
python scripts/run_camera_ready.py --stage audit
python scripts/run_camera_ready.py --stage report
python scripts/run_camera_ready.py --stage verify-export
```
