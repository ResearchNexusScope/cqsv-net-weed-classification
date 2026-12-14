"""Tests for the standalone metrics post-processor (``scripts/report_metrics.py``)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import report_metrics


def _write_predictions(path: Path) -> None:
    labels = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    predictions = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    logits = np.array([
        [2.0, 0.5], [0.2, 2.5], [0.4, 1.6], [0.1, 2.0],
        [1.5, 0.3], [2.2, 0.1], [0.3, 1.8], [1.9, 0.2],
    ], dtype=np.float32)
    np.savez_compressed(path, labels=labels, predictions=predictions, logits=logits)


def test_post_processor_writes_full_report(tmp_path):
    predictions = tmp_path / "deepweeds_test_predictions.npz"
    _write_predictions(predictions)
    out = tmp_path / "report"

    code = report_metrics.main([
        "--predictions", str(predictions),
        "--class-names", "non-weed", "weed",
        "--output-dir", str(out),
    ])
    assert code == 0

    payload = json.loads((out / "deepweeds_test.json").read_text(encoding="utf8"))
    assert payload["n_samples"] == 8
    assert payload["confusion_matrix"] == [[3, 1], [1, 3]]
    assert payload["score_available"] is True
    assert payload["roc_auc"] is not None
    assert payload["pr_auc"] is not None
    assert len(payload["per_class"]) == 2
    assert (out / "deepweeds_test_confusion_matrix.png").exists()
    assert (out / "deepweeds_test_confusion_matrix_normalized.png").exists()
    assert (out / "deepweeds_test_roc.png").exists()
    assert (out / "deepweeds_test_pr.png").exists()
    assert (out / "deepweeds_test_per_class.csv").exists()


def test_post_processor_discovers_archive_in_run_dir(tmp_path):
    _write_predictions(tmp_path / "acre_test_predictions.npz")
    assert report_metrics.main(["--run-dir", str(tmp_path)]) == 0
    assert (tmp_path / "acre_test.json").exists()


def test_summarizer_combines_runs(tmp_path):
    from scripts import summarize_metrics

    for name, dataset in (("deepweeds", "DeepWeeds"), ("acre", "ACRE Crop-Weed Dataset")):
        run = tmp_path / name
        run.mkdir()
        labels = np.array([0, 1, 0, 1])
        predictions = np.array([0, 1, 1, 1])
        archive = run / f"{name}_test_predictions.npz"
        np.savez_compressed(archive, labels=labels, predictions=predictions)
        assert report_metrics.main([
            "--predictions", str(archive), "--output-dir", str(run),
        ]) == 0
        payload = json.loads((run / f"{name}_test.json").read_text(encoding="utf8"))
        (run / "metrics.json").write_text(
            json.dumps({
                "dataset": dataset,
                "split": "test",
                "config": {"qubits": 10},
                "metrics": payload,
            }),
            encoding="utf8",
        )

    out = tmp_path / "REPORT.md"
    assert summarize_metrics.main([
        "--run-dir", str(tmp_path / "deepweeds"),
        "--run-dir", str(tmp_path / "acre"),
        "--output", str(out),
    ]) == 0
    text = out.read_text(encoding="utf8")
    assert "DeepWeeds" in text and "ACRE Crop-Weed Dataset" in text
    assert text.count("confusion matrix") == 2
