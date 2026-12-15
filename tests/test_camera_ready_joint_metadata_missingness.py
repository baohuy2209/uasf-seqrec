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
