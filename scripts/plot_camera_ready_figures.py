"""Export final manuscript Figures 1/2 from saved results only."""
from pathlib import Path
import sys
import argparse
import json
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from taimma.paths import resolve_project_path
from taimma.experiments.camera_ready.figures_and_export import generate_marginal_effects_figure, generate_single_source_missingness_figure

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g3a-dir", default="runs/camera_ready_20261212/g3a")
    parser.add_argument("--source-run-root", default="runs/memo0711_v3")
    parser.add_argument("--paper-release-root", default="results/paper")
    parser.add_argument("--output", default="results/manuscript_figures_final")
    args = parser.parse_args()
    out = resolve_project_path(args.output)
    inputs = [resolve_project_path(args.g3a_dir), resolve_project_path(args.source_run_root), resolve_project_path(args.paper_release_root)]
    if any(root == out or root.is_relative_to(out) or out.is_relative_to(root) for root in inputs):
        raise ValueError("Output must be separate from result inputs")
    doc = {"figure1": generate_marginal_effects_figure(inputs[0], out), "figure2": generate_single_source_missingness_figure(inputs[1], inputs[2], out)}
    for old, new in [("fig1_source_effects", "source_effects"), ("fig2_robustness_one_source", "robustness_three_datasets")]:
        for ext in ("pdf", "svg", "png"):
            shutil.copy2(out / (old + "." + ext), out / (new + "." + ext))
    print(json.dumps(doc, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
