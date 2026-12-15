"""Tests for guards, path safety, CRLF provenance, opt-in isolation, and freeze checks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from taimma.experiments.camera_ready.common import (
    create_package_freeze,
    read_verified_bytes,
    reject_overlapping_paths,
    safe_path,
    sha256_bytes,
    verify_package_freeze,
)
from taimma.experiments.camera_ready.runner import main as cli_main


def test_path_safety_and_overlap(tmp_path: Path):
    with pytest.raises(ValueError):
        safe_path(tmp_path, "../escape.txt")
    with pytest.raises(ValueError):
        safe_path(tmp_path, "/abs/path.txt")
    with pytest.raises(ValueError):
        safe_path(tmp_path, "sub\\win.txt")
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(ValueError):
        reject_overlapping_paths(src / "nested", [src])


def test_read_verified_bytes_crlf_and_binary(tmp_path: Path):
    lf = b"a,b\n1,2\n"
    expected = sha256_bytes(lf)
    text_file = tmp_path / "sample.csv"
    text_file.write_bytes(lf.replace(b"\n", b"\r\n"))

    restored, prov = read_verified_bytes(text_file, expected_sha256=expected, allow_lf_restore=True)
    assert restored == lf
    assert prov["lf_restored"] is True
    assert prov["raw_sha256"] != expected

    # Binary files must never be LF-normalized.
    bin_file = tmp_path / "weights.pt"
    bin_file.write_bytes(lf.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError):
        read_verified_bytes(bin_file, expected_sha256=expected, allow_lf_restore=True)

    # Single-byte tamper must fail.
    text_file.write_bytes(b"a,b\r\n1,3\r\n")
    with pytest.raises(ValueError):
        read_verified_bytes(text_file, expected_sha256=expected, allow_lf_restore=True)


def test_cli_plan_excludes_opt_in_and_enforces_execution_flags(capsys):
    rc = cli_main(["--stage", "plan"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["training"] is False
    assert doc["inference"] is False
    for opt in ("g2", "g3c", "k4"):
        assert opt not in doc["packages"]

    with pytest.raises(RuntimeError):
        cli_main(["--stage", "fit", "--package", "g1", "--datasets", "beauty"])
    with pytest.raises(RuntimeError):
        cli_main(["--stage", "fit", "--package", "g3b", "--datasets", "beauty", "--execute-training"])
    with pytest.raises(RuntimeError):
        cli_main(["--stage", "encode-titles", "--package", "g1", "--datasets", "beauty"])
    with pytest.raises(RuntimeError):
        cli_main(["--stage", "release-test", "--package", "g3b", "--datasets", "beauty"])


def test_freeze_and_tamper_detection(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    cfg_path = repo / "cfg.yaml"
    cfg_path.write_text("protocol_version: test\n", encoding="utf-8")
    subprocess.run(["git", "add", "cfg.yaml"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "tag", "v-test"], cwd=repo, check=True)

    pkg_root = repo / "runs/g1/beauty"
    pkg_root.mkdir(parents=True)
    lock_p = pkg_root / "protocol.lock.json"
    lock_p.write_text('{"ok": true}\n', encoding="utf-8")
    art = pkg_root / "jobs/id_42/metrics.csv"
    art.parent.mkdir(parents=True)
    art.write_text("x\n1\n", encoding="utf-8")

    create_package_freeze(
        repo=repo,
        package_root=pkg_root,
        package="g1",
        dataset="beauty",
        protocol_lock_path=lock_p,
        declared_family=["id"],
        seeds=[42],
        dependency_hashes={"id_42": "abc"},
        tag="v-test",
        config_path=cfg_path,
    )
    verify_package_freeze(repo, pkg_root, cfg_path)

    # Modifying a frozen file must fail verification.
    art.write_text("x\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen file missing or modified"):
        verify_package_freeze(repo, pkg_root, cfg_path)


def test_empty_cpu_audit_is_incomplete(tmp_path: Path) -> None:
    from taimma.experiments.camera_ready.runner import audit_camera_ready
    result = audit_camera_ready({}, {"output_root": tmp_path})
    assert result["status"] == "INCOMPLETE"


def test_recovered_delta_preflight_and_integrity(tmp_path: Path) -> None:
    from taimma.experiments.camera_ready.runner import preflight_package
    paths = {name: tmp_path / name for name in (
        "output_root", "raw_root", "metadata_root", "source_run_root", "paper_release_root", "diagnostics_root"
    )}
    recovered = paths["output_root"] / "g3d/beauty/recovered_deltas"
    recovered.mkdir(parents=True)
    raw = b"user_idx,source_name,delta_ce\n1,category,0.2\n1,brand,0.1\n1,title,0.0\n"
    delta = recovered / "early_sd_42_utility_both_labels.csv"
    delta.write_bytes(raw)
    (recovered / "recovery_manifest.json").write_text(json.dumps({
        "parity_with_archived_labels_verified": True, "seeds": {"early_sd_42": {"sha256": sha256_bytes(raw)}}
    }), encoding="utf-8")
    result = preflight_package("g3d", {}, paths, ["beauty"])
    assert result["present_count"] == 1 and result["status"] == "INCOMPLETE"
    delta.write_bytes(raw + b"unexpected")
    result = preflight_package("g3d", {}, paths, ["beauty"])
    assert result["mismatched"] == ["beauty/per_seed_s2/early_sd_42/utility_both_labels.csv"]
