# TAIMMA 2027 Paper 219 — Camera-Ready Experiment Extension

This extension implements the **12 December 2026** supervisor-approved post-review sensitivity checks and archival statistical corrections without altering the locked `F2` validation decision, historical `results/paper/` (`v1.0.0`), or `runs/memo0711_v3/`.

- **Authoritative config:** `configs/experiments/camera_ready_20261212.yaml`
- **Entry point:** `scripts/run_camera_ready.py`
- **Private runtime root:** `runs/camera_ready_20261212/<package>/<dataset>/`
- **Compact public staging export:** `results/camera_ready_20261212/release_v1_1_0_rc/`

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
