"""Tests for G3b joint item-level metadata missingness masks, bias zeroing, and broken wrapper detection."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from taimma.experiments.camera_ready.joint_metadata_missingness import make_joint_item_mask, probe_joint_adapter
from taimma.training.checkpoint2_trainer import ModelAdapter, ModelSpec, build_model


def test_make_joint_item_mask_nested_and_no_resurrection():
    original = {
        "category": torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
        "brand": torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]),
        "title": torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    }
    prev_selected = np.zeros(10, dtype=bool)
    for rate in (0.0, 0.2, 0.4, 0.6, 0.8):
        active, table, _ = make_joint_item_mask(original, rate, seed=42)
        sel = table["selected_for_joint_mask"].to_numpy(bool)
        assert sel.sum() == round(rate * 10)
        # Strictly nested across rates
        assert np.all(prev_selected <= sel)
        prev_selected = sel
        # Naturally absent rows stay 0; all 3 sources share exact selected set
        for s in ("category", "brand", "title"):
            assert torch.equal(active[s], torch.tensor(table[f"effective_{s}"].to_numpy(np.float32)))
            assert np.all(table[f"effective_{s}"].to_numpy() <= table[f"original_{s}"].to_numpy())


def test_probe_joint_adapter_detects_broken_wrapper_and_zeroes_title_bias():
    attrs = {
        "category": torch.tensor([[1], [2], [1], [2], [1]], dtype=torch.long),
        "brand": torch.tensor([1, 2, 1, 2, 1], dtype=torch.long),
        "title": torch.ones((5, 8), dtype=torch.float32),
    }
    masks = {s: torch.ones(5, dtype=torch.float32) for s in attrs}
    spec = ModelSpec("early", 42)
    model = build_model(spec, 5, attrs)
    # Give title_projection a non-zero bias to verify masking zeroes output including bias.
    with torch.no_grad():
        model.title_projection.bias.fill_(5.0)

    contrib_zero = model.compute_source_contributions(
        category_ids=attrs["category"],
        brand_ids=attrs["brand"],
        title_features=attrs["title"],
        category_mask=torch.zeros(5),
        brand_mask=torch.zeros(5),
        title_mask=torch.zeros(5),
        item_shape=(5,),
    )
    assert torch.equal(contrib_zero, torch.zeros_like(contrib_zero))

    adapter = ModelAdapter(model, spec, attrs, masks)
    ids = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)
    intended, _, _ = make_joint_item_mask(masks, 0.8, seed=42)
    probe, scores = probe_joint_adapter(adapter, ids, intended)
    assert probe["effective_mask_verified"] is True
    assert probe["calls"] == {"history": 1, "candidate": 1}
    # Original masks restored on adapter
    assert torch.equal(adapter.masks["category"], masks["category"])

    # Broken wrapper hiding candidate mask must raise ValueError and still restore adapter state.
    orig_predict = adapter.predict
    def broken_predict(x, weights=None):
        orig_score = model.score_full_catalog
        model.score_full_catalog = lambda ctx, **kw: orig_score(ctx, **{**kw, "catalog_brand_mask": torch.ones_like(kw["catalog_brand_mask"])})
        try:
            return orig_predict(x, weights)
        finally:
            model.score_full_catalog = orig_score

    adapter.predict = broken_predict
    with pytest.raises(ValueError, match="candidate catalog_brand_mask"):
        probe_joint_adapter(adapter, ids, intended)
    assert torch.equal(adapter.masks["brand"], masks["brand"])


def test_zero_mask_reference_fallback_and_strict_parity(tmp_path) -> None:
    import json
    import pandas as pd
    from taimma.experiments.camera_ready.common import canonical_digest, sha256_bytes
    from taimma.experiments.camera_ready.joint_metadata_missingness import _zero_rate_reference, _check_zero_rate

    frozen = {}

    def add(rel: str, data: bytes) -> None:
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        frozen[rel] = sha256_bytes(data)

    job = "sports/jobs/early_sd_42"
    for directory, sha in [(job, "early"), ("sports/jobs/id_42", "id")]:
        add(directory + "/completed.json", json.dumps({"checkpoint": "checkpoint.pt", "artifacts": {"checkpoint.pt": sha}}).encode())
        frozen[directory + "/checkpoint.pt"] = sha
    args = (tmp_path, frozen, "sports", "early_sd_42", "early", "contexts", 12)
    with pytest.raises(FileNotFoundError, match="No archived"):
        _zero_rate_reference(*args)
    prefix = "robustness_evidence_v3/early_sd_42/brand_0.00"
    csv = prefix + "/per_user_test.csv"
    ranks = pd.DataFrame(dict(user_idx=[1, 2], target_idx=[3, 0], rank=[1, 13]))
    ranks["ndcg@10"] = [1., 0.]
    raw = ranks.to_csv(index=False).encode()
    add("sports/" + csv, raw)
    signature = dict(job="early_sd_42", seed=42, source="brand", missing_rate=0.,
                     contexts_sha256="contexts", model=canonical_digest(
                         dict(early="early", fallback="id", policy="separate_ID_0711")))
    add("sports/" + prefix + "/manifest.json", json.dumps({
        "signature": signature, "files": {csv: sha256_bytes(raw)},
    }).encode())
    ref, origin = _zero_rate_reference(*args)
    assert origin == "sports/" + csv
    _check_zero_rate(ranks.iloc[::-1], ref, origin)
    for column in ("user_idx", "target_idx", "rank"):
        wrong = ranks.copy()
        wrong.loc[0, column] += 2
        with pytest.raises(ValueError, match="mismatch"):
            _check_zero_rate(wrong, ref, origin)
    with pytest.raises(ValueError, match="signature mismatch"):
        _zero_rate_reference(*args[:-2], "stale", 12)
    add(job + "/per_user_test.csv", raw)
    assert _zero_rate_reference(*args)[1] == job + "/per_user_test.csv"
    (tmp_path / job / "per_user_test.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        _zero_rate_reference(*args)


def test_checkpoint_only_archive_loads_without_creating_completed(tmp_path, monkeypatch) -> None:
    import json
    from dataclasses import asdict
    from taimma.experiments.camera_ready import common
    from taimma.experiments.camera_ready.joint_metadata_missingness import _load_early_adapter
    from taimma.experiments.camera_ready.runner import preflight_package

    attrs = {"category": torch.ones((5, 1), dtype=torch.long),
             "brand": torch.ones(5, dtype=torch.long), "title": torch.ones((5, 8))}
    masks = {s: torch.ones(5) for s in attrs}
    spec = ModelSpec("early", 42)
    model = build_model(spec, 5, attrs)
    weight = tmp_path / "beauty/jobs/early_CBT_42/attempt_001/checkpoint.pt"
    weight.parent.mkdir(parents=True)
    torch.save({"spec": asdict(spec), "model_state_dict": model.state_dict()}, weight)
    relative = "beauty/jobs/early_CBT_42/completed.json"
    checkpoint = "attempt_001/checkpoint.pt"
    raw = json.dumps({"checkpoint": checkpoint, "spec": asdict(spec),
                      "artifacts": {checkpoint: common.sha256_file(weight)}})
    frozen = {relative: common.sha256_bytes(raw.encode()),
              relative.replace("completed.json", checkpoint): common.sha256_file(weight)}
    archive = tmp_path / "records.json"
    archive.write_text(json.dumps({"records": {relative: raw}}), encoding="utf-8")
    monkeypatch.setattr(common, "resolve_project_path", lambda _: archive)
    adapter, digest, _ = _load_early_adapter(tmp_path, "beauty", "early_CBT_42", attrs, masks, "cpu", frozen)
    assert digest == common.sha256_file(weight)
    assert not (weight.parent.parent / "completed.json").exists()
    with torch.no_grad():
        assert torch.isfinite(adapter.predict(torch.tensor([[0, 1, 2]]))).all()

    paper = tmp_path / "paper"
    (paper / "run").mkdir(parents=True)
    (paper / "run/freeze.json").write_text(json.dumps({"files": frozen}), encoding="utf-8")
    paths = {k: tmp_path for k in ("raw_root", "metadata_root", "source_run_root", "diagnostics_root")}
    paths["paper_release_root"] = paper
    preflight = preflight_package("g3b", {}, paths, ["beauty"])
    assert preflight["present_count"] == 1
    assert relative not in preflight["mismatched"]
    assert preflight["status"] == "INCOMPLETE"
    weight.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="Checkpoint SHA256"):
        _load_early_adapter(tmp_path, "beauty", "early_CBT_42", attrs, masks, "cpu", frozen)
    archive.write_text(json.dumps({"records": {relative: raw + " "}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Bundled completed record SHA256"):
        common.load_archived_job_record(tmp_path, "beauty", "early_CBT_42", frozen)
    # A corrupt existing completed.json must never be silently replaced by the fallback.
    (weight.parent.parent / "completed.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        common.load_archived_job_record(tmp_path, "beauty", "early_CBT_42", frozen)
    with pytest.raises(ValueError, match="Unsafe"):
        common.load_archived_job_record(tmp_path, "../beauty", "early_CBT_42", frozen)


@pytest.mark.parametrize("dataset,n", [("beauty", 11998), ("sports", 18132), ("toys", 11766)])
@pytest.mark.parametrize("family", ["early_CBT", "early_sd"])
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_empty_server_archive_uses_frozen_zero_reference(tmp_path, dataset, n, family, seed) -> None:
    import json
    import zipfile
    from taimma.paths import resolve_project_path
    from taimma.experiments.camera_ready.common import load_archived_job_record
    from taimma.experiments.camera_ready.joint_metadata_missingness import _zero_rate_reference

    frozen = json.loads(resolve_project_path("results/paper/run/freeze.json").read_text())["files"]
    job = f"{family}_{seed}"
    rec = load_archived_job_record(tmp_path, dataset, job, frozen)
    sha = rec["artifacts"][rec["checkpoint"]]
    with zipfile.ZipFile(resolve_project_path("configs/experiments/camera_ready_v3_zero_references.zip")) as z:
        manifest = f"{dataset}/robustness_evidence_v3/{job}/brand_0.00/manifest.json"
        context = json.loads(z.read(manifest))["signature"]["contexts_sha256"] if manifest in z.namelist() else "direct"
    ref, origin = _zero_rate_reference(tmp_path, frozen, dataset, job, sha, context, n)
    assert len(ref) == {"beauty": 22363, "sports": 35598, "toys": 19412}[dataset]
    assert not list(tmp_path.rglob("*"))
