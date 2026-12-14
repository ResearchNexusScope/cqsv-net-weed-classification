"""Regenerate the full metrics report for a saved run directory.

Reads the per-split prediction archive written by ``scripts/run_dense_hybrid.py``
(or the legacy ``paired_predictions.npz``) and emits the complete metric suite:
confusion matrices, per-class precision/recall/F1/specificity, macro/weighted
averages, ROC-AUC, PR-AUC (average precision), MCC, Cohen's kappa, log loss,
a CSV per-class table and ROC/PR/confusion-matrix PNGs.

Examples
--------
    python scripts/report_metrics.py --run-dir runs/final-deepweeds-q12-s0
    python scripts/report_metrics.py --run-dir runs/final-acre-q12-s0 --prefix acre_test
    python scripts/report_metrics.py --predictions out/preds.npz --class-names crop weed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.metrics import write_metrics_report  # noqa: E402


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float64 so probabilities sum to one for log loss."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _find_predictions(run_dir: Path, prefix: str | None) -> tuple[Path, str]:
    candidates: list[Path] = []
    if prefix:
        candidates.append(run_dir / f"{prefix}_predictions.npz")
    candidates.extend(sorted(run_dir.glob("*_predictions.npz")))
    candidates.append(run_dir / "paired_predictions.npz")
    for candidate in candidates:
        if candidate.exists():
            used = candidate.stem.replace("_predictions", "")
            return candidate, prefix or used
    raise FileNotFoundError(
        f"no predictions archive found in {run_dir}; looked for *_predictions.npz "
        "and paired_predictions.npz"
    )


def _extract(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with np.load(npz_path, allow_pickle=True) as data:
        keys = set(data.files)
        labels = data["labels"] if "labels" in keys else data["y_true"]
        predictions = data["predictions"] if "predictions" in keys else data["model"]
        scores = None
        for name in ("probabilities", "probs", "scores", "y_score"):
            if name in keys:
                scores = np.asarray(data[name], dtype=float)
                break
        if scores is None and "logits" in keys:
            scores = _softmax(np.asarray(data["logits"], dtype=float))
    return (
        np.asarray(labels).astype(int).ravel(),
        np.asarray(predictions).astype(int).ravel(),
        None if scores is None else np.asarray(scores, dtype=float),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="run directory holding a predictions archive")
    parser.add_argument("--predictions", type=Path, help="explicit predictions .npz path")
    parser.add_argument("--prefix", help="output prefix and/or archive prefix")
    parser.add_argument("--class-names", nargs="+", help="ordered class display names")
    parser.add_argument("--positive-label", type=int, default=1,
                        help="class id used for the headline ROC-AUC/PR-AUC (default 1)")
    parser.add_argument("--output-dir", type=Path,
                        help="where to write the report (default: the run directory)")
    args = parser.parse_args(argv)

    if args.predictions:
        npz_path = args.predictions
        default_prefix = args.predictions.stem.replace("_predictions", "")
    elif args.run_dir:
        npz_path, default_prefix = _find_predictions(args.run_dir, args.prefix)
    else:
        parser.error("provide --run-dir or --predictions")

    output_dir = args.output_dir or (args.run_dir if args.run_dir else npz_path.parent)
    prefix = args.prefix or default_prefix

    labels, predictions, scores = _extract(npz_path)
    class_names = args.class_names
    if class_names is None:
        n_classes = int(max(labels.max(), predictions.max())) + 1
        class_names = ["non-weed", "weed"] if n_classes == 2 else [str(i) for i in range(n_classes)]
        if len(class_names) != n_classes:
            class_names = [str(i) for i in range(n_classes)]

    result = write_metrics_report(
        output_dir,
        labels,
        predictions,
        y_score=scores,
        class_names=class_names,
        prefix=prefix,
        positive_label=args.positive_label,
        title=f"{prefix} ({npz_path.name})",
    )
    metrics = result["metrics"]
    print(f"wrote report for {npz_path} -> {output_dir}")
    print(
        f"accuracy={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}  "
        f"mcc={metrics['mcc']:.4f}  kappa={metrics['cohens_kappa']:.4f}  "
        f"roc_auc={metrics['roc_auc']}  pr_auc={metrics['pr_auc']}"
    )
    for key, path in result["paths"].items():
        if path:
            print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
