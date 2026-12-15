"""Shared provenance, path-safety, atomic I/O, rank validation, bootstrap, and freeze helpers."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
from typing import Any, Iterable, Optional
import uuid

import numpy as np
import pandas as pd
import yaml

from ...paths import resolve_project_path

TEXT_SUFFIXES = frozenset({
    ".csv", ".json", ".txt", ".md", ".yaml", ".yml", ".tex", ".py", ".log", ".cff"
})
DATASET_KEYS = {
    "beauty": "Beauty",
    "sports": "Sports_and_Outdoors",
    "toys": "Toys_and_Games",
}
SOURCES = ("category", "brand", "title")
SUBSETS = ("ID", "C", "B", "T", "CB", "CT", "BT", "CBT")


def safe_path(root: Path, relative: str) -> Path:
    """Resolve a strictly relative POSIX path under `root`, rejecting traversal or absolute paths."""
    root_resolved = Path(root).resolve()
    part = PurePosixPath(relative)
    if (
        not relative
        or not part.parts
        or part.is_absolute()
        or ".." in part.parts
        or "\\" in relative
        or ":" in relative
    ):
        raise ValueError(f"Unsafe relative path: {relative}")
    resolved = (root_resolved / relative).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes declared root ({root_resolved}): {relative}")
    return resolved


def reject_overlapping_paths(destination: Path, sources: Iterable[Path]) -> None:
    """Refuse outputs equal to, nested inside, or containing any source archive."""
    dest = Path(destination).resolve()
    for src in sources:
        s = Path(src).resolve()
        if dest == s or dest.is_relative_to(s) or s.is_relative_to(dest):
            raise ValueError(f"Output path {dest} overlaps source archive {s}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(payload.encode("utf-8"))


def read_verified_bytes(
    path: Path,
    expected_sha256: Optional[str] = None,
    allow_lf_restore: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Read file bytes, accepting in-memory CRLF->LF restoration for text files ONLY if digest matches."""
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Missing artifact: {target}")
    raw = target.read_bytes()
    raw_hash = sha256_bytes(raw)
    if expected_sha256 is None:
        return raw, {
            "path": str(target),
            "raw_sha256": raw_hash,
            "verified_sha256": raw_hash,
            "expected_sha256": None,
            "lf_restored": False,
        }
    if raw_hash == expected_sha256:
        return raw, {
            "path": str(target),
            "raw_sha256": raw_hash,
            "verified_sha256": raw_hash,
            "expected_sha256": expected_sha256,
            "lf_restored": False,
        }
    is_text = target.suffix.lower() in TEXT_SUFFIXES
    if allow_lf_restore and is_text:
        lf_bytes = raw.replace(b"\r\n", b"\n")
        lf_hash = sha256_bytes(lf_bytes)
        if lf_hash == expected_sha256:
            return lf_bytes, {
                "path": str(target),
                "raw_sha256": raw_hash,
                "verified_sha256": lf_hash,
                "expected_sha256": expected_sha256,
                "lf_restored": True,
            }
    raise ValueError(
        f"SHA256 mismatch for {target}: raw={raw_hash}, expected={expected_sha256}"
    )


def atomic_write_bytes(path: Path, data: bytes, overwrite: bool = True) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {target}")
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


def atomic_write_json(path: Path, value: Any, overwrite: bool = True) -> Path:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    return atomic_write_bytes(path, payload, overwrite=overwrite)


def atomic_write_csv(path: Path, frame: pd.DataFrame, overwrite: bool = True) -> Path:
    csv_text = frame.to_csv(index=False, lineterminator="\n")
    return atomic_write_bytes(path, csv_text.encode("utf-8"), overwrite=overwrite)


@contextmanager
def exclusive_lock(lock_path: Path):
    lock = Path(lock_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError(
            f"Exclusive lock exists at {lock}; verify no active writer is running before removing."
        ) from exc
    try:
        handle.write(json.dumps({"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}))
        handle.close()
        yield lock
    finally:
        if lock.exists():
            lock.unlink()


def reviewed_git_state(
    repo: Path,
    tag: Optional[str] = None,
    require_clean: bool = True,
    allowed_untracked_prefix: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect Git commit, cleanliness, and optional existing tag (never creates tags)."""
    repo_resolved = Path(repo).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_resolved, text=True).strip()
    raw = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=repo_resolved,
    )
    prefix_str = None
    if allowed_untracked_prefix is not None:
        rel = Path(allowed_untracked_prefix).resolve().relative_to(repo_resolved).as_posix()
        prefix_str = rel.rstrip("/") + "/"
    unexpected: list[str] = []
    allowed_runtime: list[str] = []
    for entry in raw.decode("utf-8").split("\0"):
        if not entry:
            continue
        status, rel_path = entry[:2], entry[3:]
        if status == "??" and prefix_str and rel_path.startswith(prefix_str):
            allowed_runtime.append(rel_path)
        else:
            unexpected.append(entry)
    if require_clean and unexpected:
        raise RuntimeError(
            "Clean reviewed Git working tree required before freeze/execution; unexpected changes:\n"
            + "\n".join(unexpected)
        )
    if tag is not None:
        if not tag.strip():
            raise ValueError("Freeze tag must be non-empty")
        try:
            tag_commit = subprocess.check_output(
                ["git", "rev-parse", f"{tag}^{{commit}}"], cwd=repo_resolved, text=True
            ).strip()
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"Reviewed freeze tag does not exist: {tag}") from exc
        if tag_commit != commit:
            raise ValueError(f"Freeze tag {tag} points to {tag_commit}, not current HEAD {commit}")
    return {
        "commit": commit,
        "tag": tag,
        "dirty": bool(unexpected),
        "unexpected_changes": unexpected,
        "allowed_untracked_runtime": allowed_runtime,
    }


def verify_locked_env(expected_env: dict[str, Any], allow_cpu_smoke: bool = False) -> dict[str, Any]:
    """Enforce the locked RTX 4060 environment for real GPU training/inference."""
    import torch

    actual = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn"):
        actual[pkg] = importlib.metadata.version(pkg)

    if allow_cpu_smoke:
        return actual

    mismatches: dict[str, tuple[Any, Any]] = {}
    if not torch.cuda.is_available():
        mismatches["cuda"] = ("available", "unavailable")
    gpu_sub = str(expected_env.get("gpu_contains", "RTX 4060"))
    if gpu_sub not in actual["gpu"]:
        mismatches["gpu"] = (gpu_sub, actual["gpu"])
    for key in ("python", "torch", "numpy", "scipy", "scikit-learn", "pandas"):
        if key in expected_env and str(expected_env[key]) != str(actual.get(key)):
            mismatches[key] = (expected_env[key], actual.get(key))
    if mismatches:
        raise RuntimeError(f"Locked environment mismatch (do not auto-upgrade): {mismatches}")
    return actual


def parse_and_validate_ranks(
    data_bytes: bytes,
    num_items: Optional[int] = None,
    source_label: str = "",
) -> pd.DataFrame:
    """Parse per-user rank CSV with round-trip float precision and strict invariant checks."""
    frame = pd.read_csv(io.BytesIO(data_bytes), float_precision="round_trip")
    frame = frame.rename(columns={c: c.lower() for c in frame.columns})
    required = {"user_idx", "target_idx", "rank", "ndcg@10"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"Missing or empty required rank columns in {source_label}")
    if frame["user_idx"].duplicated().any():
        raise ValueError(f"Duplicate user_idx rows in {source_label}")

    users = frame["user_idx"].to_numpy(dtype=np.int64)
    targets = frame["target_idx"].to_numpy(dtype=np.int64)
    ranks = frame["rank"].to_numpy(dtype=np.int64)
    stored_ndcg = frame["ndcg@10"].to_numpy(dtype=np.float64)
    if np.any(users < 0) or np.any(targets < 0) or np.any(ranks < 1):
        raise ValueError(f"Invalid user/target/rank bounds in {source_label}")
    if num_items is not None:
        if np.any(ranks > num_items + 1):
            raise ValueError(f"Rank exceeds N+1 ({num_items + 1}) in {source_label}")
        oov = targets == 0
        if np.any(oov & (ranks != num_items + 1)):
            raise ValueError(f"OOV target_idx=0 must have rank N+1 ({num_items + 1}) in {source_label}")
    if not np.isfinite(stored_ndcg).all():
        raise ValueError(f"Non-finite ndcg@10 values in {source_label}")
    oov = targets == 0
    if np.any(oov & (stored_ndcg != 0.0)):
        raise ValueError(f"OOV target_idx=0 must have zero ndcg@10 in {source_label}")
    calc = np.where((targets > 0) & (ranks <= 10), 1.0 / np.log2(1.0 + ranks.astype(np.float64)), 0.0)
    if not np.allclose(stored_ndcg, calc, rtol=0.0, atol=1e-12):
        max_err = float(np.max(np.abs(stored_ndcg - calc)))
        raise ValueError(f"Stored ndcg@10 disagrees with target ranks (max_err={max_err}) in {source_label}")
    return frame.sort_values("user_idx").reset_index(drop=True)


def load_archived_job_record(
    source_root: Path, dataset: str, job: str, frozen: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve original v3 job metadata without modifying a checkpoint-only archive."""
    relative = f"{dataset}/jobs/{job}/completed.json"
    path = safe_path(source_root, relative)
    if frozen is None:
        freeze_path = resolve_project_path("results/paper/run/freeze.json")
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))["files"]
    expected = frozen.get(relative)
    if path.is_file():
        record_bytes, _ = read_verified_bytes(path, expected_sha256=expected)
    else:
        if not expected:
            raise ValueError(f"No frozen completed record binding for {relative}")
        archive = resolve_project_path("configs/experiments/camera_ready_v3_job_records.json")
        records = json.loads(archive.read_text(encoding="utf-8"))["records"]
        if relative not in records:
            raise FileNotFoundError(f"Missing completed.json and bundled v3 record for {relative}")
        record_bytes = records[relative].encode("utf-8")
        if sha256_bytes(record_bytes) != expected:
            raise ValueError(f"Bundled completed record SHA256 mismatch for {relative}")
    record = json.loads(record_bytes)
    checkpoint_relative = f"{dataset}/jobs/{job}/{record['checkpoint']}"
    safe_path(source_root, checkpoint_relative)
    expected_weight = frozen.get(checkpoint_relative)
    if expected_weight and record["artifacts"].get(record["checkpoint"]) != expected_weight:
        raise ValueError(f"Checkpoint binding differs from frozen archive for {relative}")
    return record


def classify_ci_against_zero(ci_lower: float, ci_upper: float) -> str:
    """Zero-touching intervals are explicitly classified as includes_zero."""
    if ci_lower > 0.0:
        return "strictly_positive"
    if ci_upper < 0.0:
        return "strictly_negative"
    return "includes_zero"


def paired_user_bootstrap(
    left_frames: dict[int, pd.DataFrame],
    right_frames: dict[int, pd.DataFrame],
    reps: int = 1000,
    seed: int = 42,
    metric: str = "ndcg@10",
) -> dict[str, Any]:
    """Compute paired-user percentile CI matching memo0711_final.paired_difference."""
    if not left_frames or set(left_frames) != set(right_frames):
        raise ValueError("Paired bootstrap requires matching non-empty seed maps")
    if reps < 1:
        raise ValueError("Bootstrap replicates must be positive")
    seeds = sorted(left_frames)
    seed_diffs: list[np.ndarray] = []
    per_seed_means: dict[int, float] = {}
    left_seed_means: dict[int, float] = {}
    right_seed_means: dict[int, float] = {}
    keys_ref: Optional[np.ndarray] = None

    for s in seeds:
        a = left_frames[s].sort_values("user_idx").reset_index(drop=True)
        b = right_frames[s].sort_values("user_idx").reset_index(drop=True)
        ka = a[["user_idx", "target_idx"]].to_numpy(dtype=np.int64)
        kb = b[["user_idx", "target_idx"]].to_numpy(dtype=np.int64)
        if not np.array_equal(ka, kb):
            raise ValueError(f"Paired (user_idx, target_idx) mismatch at seed {s}")
        if keys_ref is not None and not np.array_equal(keys_ref, ka):
            raise ValueError(f"Cohort differs across seeds at seed {s}")
        keys_ref = ka
        va = a[metric].to_numpy(dtype=np.float64)
        vb = b[metric].to_numpy(dtype=np.float64)
        diff_s = va - vb
        seed_diffs.append(diff_s)
        left_seed_means[s] = float(va.mean())
        right_seed_means[s] = float(vb.mean())
        per_seed_means[s] = float(diff_s.mean())

    user_delta = np.mean(np.stack(seed_diffs, axis=0), axis=0)
    n_users = len(user_delta)
    rng = np.random.default_rng(seed)
    boot = np.empty(reps, dtype=np.float64)
    for idx_rep in range(reps):
        sample_idx = rng.integers(n_users, size=n_users)
        boot[idx_rep] = float(user_delta[sample_idx].mean())
    ci_lower, ci_upper = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    seed_mean_arr = np.asarray([per_seed_means[s] for s in seeds], dtype=np.float64)
    seed_sd = float(np.std(seed_mean_arr, ddof=1)) if len(seeds) > 1 else 0.0
    left_arr = np.asarray([left_seed_means[s] for s in seeds], dtype=np.float64)
    right_arr = np.asarray([right_seed_means[s] for s in seeds], dtype=np.float64)
    return {
        "estimate": float(user_delta.mean()),
        "seed_sd": seed_sd,
        "left_mean": float(left_arr.mean()),
        "left_sd": float(np.std(left_arr, ddof=1)) if len(seeds) > 1 else 0.0,
        "right_mean": float(right_arr.mean()),
        "right_sd": float(np.std(right_arr, ddof=1)) if len(seeds) > 1 else 0.0,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_status": classify_ci_against_zero(ci_lower, ci_upper),
        "excludes_zero": ci_lower > 0.0 or ci_upper < 0.0,
        "users": int(n_users),
        "seeds": seeds,
        "per_seed_means": per_seed_means,
        "resamples": int(reps),
        "bootstrap_seed": int(seed),
        "resampling_unit": "user_with_matched_seeds_averaged",
    }


def corrected_finite_bootstrap_holm(
    b_counts: list[int],
    B: int,
    names: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute p* = (b + 1) / (B + 1) and Holm step-down on unrounded corrected raw values."""
    if len(b_counts) != len(names) or not names:
        raise ValueError("Names and exceedance counts must align and be non-empty")
    if B < 1:
        raise ValueError("B must be positive")
    for name, b in zip(names, b_counts):
        if not isinstance(b, (int, np.integer)) or b < 0 or b > B:
            raise ValueError(f"Invalid exceedance count b={b} for {name} (B={B})")
    p_star = [(int(b) + 1.0) / (float(B) + 1.0) for b in b_counts]
    m = len(p_star)
    # Stable sort preserves order on tied raw p* values.
    indexed = sorted(enumerate(p_star), key=lambda item: item[1])
    holm_p = [0.0] * m
    sig = [False] * m
    cum_max = 0.0
    for rank_idx, (orig_idx, raw_val) in enumerate(indexed):
        adj = min(raw_val * float(m - rank_idx), 1.0)
        cum_max = max(cum_max, adj)
        holm_p[orig_idx] = cum_max
        sig[orig_idx] = bool(cum_max < alpha)
    return {
        "family": list(names),
        "B": int(B),
        "alpha": float(alpha),
        "b_counts": [int(b) for b in b_counts],
        "p_star": p_star,
        "holm_p_star": holm_p,
        "significant": sig,
    }


def load_camera_ready_config(config_path: str | Path = "configs/experiments/camera_ready_20261212.yaml") -> dict[str, Any]:
    path = resolve_project_path(config_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def resolve_runtime_paths(
    repo: Path,
    cfg: dict[str, Any],
    overrides: Optional[dict[str, Optional[str]]] = None,
) -> dict[str, Path]:
    overrides = overrides or {}
    defaults = cfg["paths"]
    resolved: dict[str, Path] = {}
    for key in ("raw_root", "metadata_root", "source_run_root", "paper_release_root", "diagnostics_root", "output_root", "export_root"):
        raw_val = overrides.get(key) or defaults[key]
        p = Path(raw_val).expanduser()
        resolved[key] = p.resolve() if p.is_absolute() else (Path(repo).resolve() / p).resolve()
    reject_overlapping_paths(
        resolved["output_root"],
        [resolved["raw_root"], resolved["metadata_root"], resolved["source_run_root"], resolved["paper_release_root"]],
    )
    reject_overlapping_paths(
        resolved["export_root"],
        [resolved["raw_root"], resolved["metadata_root"], resolved["source_run_root"], resolved["paper_release_root"], resolved["output_root"]],
    )
    return resolved


def code_and_config_hashes(repo: Path, config_path: Path) -> dict[str, str]:
    repo_resolved = Path(repo).resolve()
    tracked: list[Path] = [Path(config_path).resolve()]
    pkg_dir = repo_resolved / "src/taimma/experiments/camera_ready"
    if pkg_dir.is_dir():
        tracked.extend(sorted(p for p in pkg_dir.rglob("*.py")))
    cli = repo_resolved / "scripts/run_camera_ready.py"
    if cli.is_file():
        tracked.append(cli)
    out: dict[str, str] = {}
    for p in tracked:
        rel = p.relative_to(repo_resolved).as_posix()
        data = p.read_bytes().replace(b"\r\n", b"\n")
        out[rel] = sha256_bytes(data)
    return out


def create_package_freeze(
    repo: Path,
    package_root: Path,
    package: str,
    dataset: str,
    protocol_lock_path: Path,
    declared_family: list[str],
    seeds: list[int],
    dependency_hashes: dict[str, str],
    tag: str,
    config_path: Path,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Create an immutable package+dataset freeze before Test release."""
    freeze_path = package_root / "freeze.json"
    if freeze_path.exists():
        return verify_package_freeze(repo, package_root, config_path)
    if list(package_root.glob("*.lock")):
        raise RuntimeError(f"Active lock detected under {package_root}; cannot freeze.")
    git_info = reviewed_git_state(
        repo,
        tag=tag,
        require_clean=True,
        allowed_untracked_prefix=package_root,
    )
    if not protocol_lock_path.is_file():
        raise FileNotFoundError(f"Missing protocol.lock.json before freeze: {protocol_lock_path}")
    protocol_hash = sha256_file(protocol_lock_path)
    files: dict[str, str] = {}
    for p in sorted(package_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(package_root).as_posix()
        if rel == "freeze.json" or rel.startswith("release/") or rel.endswith(".lock"):
            continue
        if p.suffix in (".pt", ".json", ".csv", ".npy"):
            files[rel] = sha256_file(p)
    record = {
        "freeze_version": 1,
        "package": package,
        "dataset": dataset,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256": protocol_hash,
        "declared_family": list(declared_family),
        "seeds": list(seeds),
        "dependency_hashes": dependency_hashes,
        "code_and_config_sha256": code_and_config_hashes(repo, config_path),
        "git": git_info,
        "files": files,
        "extra": extra_metadata or {},
    }
    atomic_write_json(freeze_path, record, overwrite=False)
    return record


def verify_package_freeze(repo: Path, package_root: Path, config_path: Path) -> dict[str, Any]:
    freeze_path = package_root / "freeze.json"
    if not freeze_path.is_file():
        raise RuntimeError(f"Missing freeze.json under {package_root}; run --stage freeze first.")
    lock = json.loads(freeze_path.read_text(encoding="utf-8"))
    if lock.get("freeze_version") != 1:
        raise ValueError("Unsupported camera-ready freeze version")
    current_code = code_and_config_hashes(repo, config_path)
    if current_code != lock["code_and_config_sha256"]:
        raise ValueError("Code or config changed after freeze")
    git_info = reviewed_git_state(
        repo,
        tag=lock["git"]["tag"],
        require_clean=True,
        allowed_untracked_prefix=package_root,
    )
    if git_info["commit"] != lock["git"]["commit"]:
        raise ValueError("Git HEAD changed after freeze")
    for rel, expected in lock["files"].items():
        p = safe_path(package_root, rel)
        if not p.is_file() or sha256_file(p) != expected:
            raise ValueError(f"Frozen file missing or modified: {rel}")
    return lock
