# Release title

v1.1.0 — Camera-Ready Experimental Extension and Figure Generation

## Zenodo title

Useful or Redundant? A Controlled Study of Item Metadata in Sequential Recommendation — Research Code

## Description

Camera-ready source update for **Useful or Redundant? A Controlled Study of Item Metadata in Sequential Recommendation**.

This release extends the experimental implementation for studying Category, Brand, and Title information on Amazon Reviews 2014 Beauty, Sports and Outdoors, and Toys and Games. It preserves the original locked F2 decision and the historical summary evidence in `results/paper/`.

Included:

- SASRec-based ID-only, early-addition fusion, frozen-ID residual late fusion, source dropout, and utility-supervised selective fusion (UASF) implementations.
- Original source-composition experiments, shuffled/random metadata controls, and single-source missingness evaluation.
- Camera-ready experiment runners for global temporal splitting; marginal-effect confidence intervals; corrected comparison statistics; joint item-level metadata missingness; non-harmful utility gate labels; an independent post-review Sports comparison; Sports Brand shuffling during training; and additional joint residual-training seeds.
- Figure-generation utilities for the manuscript and online appendix, including measured ID-only reference lines and provenance records for exported figures.
- Original frozen validation/Test summaries, provenance manifests, and a standalone summary checksum verifier.
- Environment specifications, experiment configurations, reproduction documentation, and software citation metadata.

Verify the original included summary bundle from the repository root:

```bash
python scripts/paper_results.py verify
```

The summary verifier requires no raw data, checkpoints, GPU, or model inference. It verifies the original `results/paper/` bundle; it does not independently verify every camera-ready experiment output.

Raw Amazon data, item-level metadata, embedding arrays, model checkpoints, full execution archives, and local test suites are excluded from this source archive. The camera-ready implementation is included; outputs in ignored runtime/export directories are not automatically included by GitHub releases. Supplementary numerical evidence and the online appendix are intended for a separate Zenodo record.

**License:** MIT for original source code; third-party materials retain their respective terms. See `THIRD_PARTY_NOTICES.md`.

## Notes

If you use this research software, please cite the DOI for the exact archived code version used.

## Maintainer checklist (not part of the public description)

- Suggested version: v1.1.0. This file is a draft; no tag, commit, push, or publication has been created.
- Confirm the final release version in README.md, pyproject.toml, and CITATION.cff; they currently identify v1.0.0.
- tests/ has been removed from the Git index but remains on the local machine. Prior commits/releases retain their historical tests.
- The existing CI workflow still calls `python -m pytest tests -q`. Resolve this explicitly before publishing a checkout without tests; this task did not change CI.
- README.md still describes the historical v1.0.0 scope and public test commands; update it consistently before release.
- Confirm all intended camera-ready code and plotting files are committed before creating the release tag.
- Check the generated GitHub source archive contents. No additional camera-ready result CSVs were staged by this task.
- Publish the supplementary record separately, then add its actual DOI to this description. Do not invent a DOI or claim publication before it exists.
- Preserve the original results/paper manifests and frozen version fields unchanged.
