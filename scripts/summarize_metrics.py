"""Summarise one or more run directories into a single Markdown report.

Each run directory must contain a ``metrics.json`` written by
``scripts/run_dense_hybrid.py`` (or any file with the same shape: ``dataset``,
``split``, ``config``, ``metrics`` and optionally ``paired_plantnet_rbf``).

Examples
--------
    python scripts/summarize_metrics.py --run-dir runs/final-deepweeds-hybrid-q10-s0
    python scripts/summarize_metrics.py --run-dir runs/final-deepweeds-hybrid-q10-s0 \
        --run-dir runs/final-acre-hybrid-q10-s0 --output runs/METRICS_REPORT.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing metrics.json in {run_dir}")
    payload = json.loads(path.read_text(encoding="utf8"))
    if "metrics" not in payload:
        raise ValueError(f"{path} has no 'metrics' block; run the metrics writer first")
    payload["_run_dir"] = str(run_dir)
    return payload


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _summary_table(runs: list[dict]) -> list[str]:
    header = (
        "| Dataset | Split | Qubits | n | Accuracy | Balanced acc. | Macro P | Macro R | "
        "Macro F1 | ROC-AUC | PR-AUC | MCC | Kappa | Log loss |"
    )
    divider = "|" + "---|" * 14
    rows = [header, divider]
    for run in runs:
        m = run["metrics"]
        cfg = run.get("config", {})
        rows.append(
            "| {dataset} | {split} | {qubits} | {n} | {acc} | {bal} | {p} | {r} | {f1} | "
            "{roc} | {pr} | {mcc} | {kappa} | {ll} |".format(
                dataset=run.get("dataset", "?"),
                split=run.get("split", "?"),
                qubits=cfg.get("qubits", "-"),
                n=m.get("n_samples", "-"),
                acc=_fmt(m.get("accuracy")),
                bal=_fmt(m.get("balanced_accuracy")),
                p=_fmt(m.get("precision_macro")),
                r=_fmt(m.get("recall_macro")),
                f1=_fmt(m.get("f1_macro")),
                roc=_fmt(m.get("roc_auc")),
                pr=_fmt(m.get("pr_auc")),
                mcc=_fmt(m.get("mcc")),
                kappa=_fmt(m.get("cohens_kappa")),
                ll=_fmt(m.get("log_loss")),
            )
        )
    return rows


def _per_class_section(run: dict) -> list[str]:
    lines = [
        "### {} - {} per class".format(run.get("dataset", "?"), run.get("split", "?")),
        "",
        "| Class | Support | Precision | Recall | F1 | Specificity | NPV | IoU |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in run["metrics"].get("per_class", []):
        lines.append(
            "| {name} | {support} | {p} | {r} | {f1} | {spec} | {npv} | {iou} |".format(
                name=row["class_name"],
                support=row["support"],
                p=_fmt(row["precision"]),
                r=_fmt(row["recall"]),
                f1=_fmt(row["f1"]),
                spec=_fmt(row["specificity"]),
                npv=_fmt(row["negative_predictive_value"]),
                iou=_fmt(row["iou"]),
            )
        )
    return lines


def _confusion_section(run: dict) -> list[str]:
    names = run["metrics"].get("class_names", [])
    cm = run["metrics"].get("confusion_matrix", [])
    lines = [
        "### {} - {} confusion matrix".format(run.get("dataset", "?"), run.get("split", "?")),
        "",
        "| True \\ Predicted | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for name, row in zip(names, cm):
        lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in row) + " |")
    return lines


def _paired_section(runs: list[dict]) -> list[str]:
    rows = [
        "| Dataset | Split | Hybrid acc. | PlantNet-RBF acc. | Difference (pp) | Fixed | Broken |",
        "|---|---|---|---|---|---|---|",
    ]
    any_row = False
    for run in runs:
        paired = run.get("paired_plantnet_rbf")
        if not paired:
            continue
        any_row = True
        rows.append(
            "| {dataset} | {split} | {hyb} | {rbf} | {diff} | {fixed} | {broken} |".format(
                dataset=run.get("dataset", "?"),
                split=run.get("split", "?"),
                hyb=_fmt(run["metrics"].get("accuracy")),
                rbf=_fmt(paired.get("accuracy")),
                diff=_fmt(paired.get("difference_points"), digits=2),
                fixed=paired.get("fixed"),
                broken=paired.get("broken"),
            )
        )
    return rows if any_row else []


def build_report(runs: list[dict]) -> str:
    lines = ["# CQSV-Net classification metrics", ""]
    lines.append(
        "All scores use the repository's frozen 70/20/10 grouped split. "
        "Accuracy, precision, recall and F1 are fractions in [0, 1]; "
        "difference is in percentage points."
    )
    lines += ["", "## Summary", ""] + _summary_table(runs)
    paired = _paired_section(runs)
    if paired:
        lines += ["", "## Paired comparison against the PlantNet-RBF control", ""] + paired
    for run in runs:
        lines += [""] + _per_class_section(run) + [""] + _confusion_section(run)
    lines += ["", "## Artifacts", ""]
    for run in runs:
        lines.append(f"- `{run['_run_dir']}`")
        artifacts = run.get("metric_artifacts", {})
        for key in sorted(artifacts):
            value = artifacts[key]
            if value:
                lines.append(f"  - {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True,
                        help="run directory containing metrics.json (repeatable)")
    parser.add_argument("--output", type=Path, default=Path("runs/METRICS_REPORT.md"),
                        help="Markdown output path (default: runs/METRICS_REPORT.md)")
    args = parser.parse_args(argv)

    runs = [_load(path) for path in args.run_dir]
    report = build_report(runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf8")
    print(f"wrote {args.output} from {len(runs)} run(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
