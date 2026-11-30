"""Compare predictions on identical photos. Use fitted checkpoints for recipe selection."""
import argparse
import json
from pathlib import Path

import numpy as np


def load_manifest(directory):
    return json.loads((directory / "fitted.json").read_text())


def validation_loss(manifest):
    """Choose common regularization using classical controls only; every arm uses this recipe."""
    return float(np.mean([run["history"]["selected_val_loss"] for run in manifest["runs"]
                          if run["arm"] in ("classical", "replacement")]))


def describe(probabilities, labels, names):
    positive = labels > 0
    weed = probabilities[:, 1:].sum(1) > probabilities[:, 0]
    correct = weed == positive
    species = probabilities.argmax(1)
    sensitivity = float(weed[positive].mean())
    specificity = float((~weed[~positive]).mean())
    by_species = {}
    for i, name in enumerate(names):
        mask = labels == i
        by_species[name] = dict(n=int(mask.sum()), binary_correct=int(correct[mask].sum()),
                                species_correct=int((species[mask] == i).sum()))
    return dict(binary_correct=int(correct.sum()), binary_accuracy=float(correct.mean()),
                n=int(len(labels)), sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2, species_accuracy=float((species == labels).mean()),
                by_species=by_species), correct


def paired(target, baseline, day):
    """Image-weighted paired difference, resampling whole dates in both arms together."""
    dates, inverse, counts = np.unique(day, return_inverse=True, return_counts=True)
    delta = target.astype(int) - baseline.astype(int)
    by_day = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(713)
    samples = rng.integers(len(dates), size=(20000, len(dates)))
    bootstrap = 100 * by_day[samples].sum(1) / counts[samples].sum(1)
    return dict(fixed=int((delta > 0).sum()), broken=int((delta < 0).sum()),
                difference_points=float(100 * delta.mean()),
                date_bootstrap_95_points=np.quantile(bootstrap, [.025, .975]).tolist(),
                dates=len(dates))


def aligned_rows(path, ids, labels):
    with np.load(path, allow_pickle=False) as p:
        id_key = "ids" if "ids" in p else "sample_ids"
        lookup = {v: i for i, v in enumerate(p[id_key])}
        if len(ids) != len(lookup) or len(ids) != len(p[id_key]) or set(ids) != set(lookup):
            raise ValueError("Comparison test IDs differ")
        order = [lookup[k] for k in ids]
        np.testing.assert_array_equal(p["labels"][order], labels > 0)
        return {key: p[key][order] for key in p.files if key not in (id_key, "labels")}


def analyze(directories, reference, rbf, historical=None):
    manifests = [load_manifest(d) for d in directories]
    seeds, names = manifests[0]["seeds"], manifests[0]["names"]
    recipes = [m.get("recipe", "standard") for m in manifests]
    if len(recipes) != len(set(recipes)):
        raise ValueError("Each supplied recipe must be distinct")
    losses = {name: validation_loss(m) for name, m in zip(recipes, manifests)}
    primary = min(losses, key=losses.get)
    with np.load(directories[0] / "predictions.npz", allow_pickle=False) as sample:
        ids, labels, dates = sample["ids"], sample["labels"], sample["day"]
    result = dict(seeds=seeds, common_recipe=primary, selection_classical_val_loss=losses,
                  positive_photos=int((labels > 0).sum()), negative_photos=int((labels == 0).sum()),
                  n=len(ids), test_dates=len(set(dates)), recipes={})

    def extract(directory, arms):
        m = load_manifest(directory)
        for field in ("names", "seeds", "ids_by_split", "cache_sha256", "parquet_sha256"):
            if m[field] != manifests[0][field]:
                raise ValueError(f"Unmatched comparison: {field}")
        with np.load(directory / "predictions.npz", allow_pickle=False) as p:
            for key, expected in (("ids", ids), ("labels", labels), ("day", dates)):
                np.testing.assert_array_equal(p[key], expected)
            records, correctness = {}, {}
            for arm in arms:
                rows = np.stack([p[f"{arm}-{s}"] for s in seeds])
                if not np.isfinite(rows).all() or not np.allclose(rows.sum(2), 1, atol=2e-6):
                    raise ValueError(f"Invalid probabilities for {arm}")
                records[arm], correctness[arm] = describe(rows.mean(0), labels, names)
                records[arm]["single_seed_correct"] = [
                    describe(row, labels, names)[0]["binary_correct"] for row in rows
                ]
            return records, correctness

    additional, extra_correct = {}, {}
    if reference:
        additional, extra_correct = extract(reference, ["dense"])
    if rbf:
        p = aligned_rows(rbf, ids, labels)
        correct = p["binary" if "binary" in p else "rbf"] == (labels > 0)
        additional["rbf"] = dict(n=len(ids), binary_correct=int(correct.sum()),
                                 binary_accuracy=float(correct.mean()))
        extra_correct["rbf"] = correct

    for name, directory in zip(recipes, directories):
        arms = ("hybrid", "replacement", "classical", "product", "off", "zero")
        records, correct = extract(directory, arms)
        comparisons = {k: paired(correct["hybrid"], b, dates)
                       for k, b in {**correct, **extra_correct}.items() if k != "hybrid"}
        result["recipes"][name] = dict(models=records, hybrid_minus_control=comparisons)
    result["reference_models"] = additional
    if historical:
        old = aligned_rows(historical, ids, labels)
        result["seed0_vs_historical_binary"] = {}
        directory = directories[recipes.index(primary)]
        with np.load(directory / "predictions.npz") as p:
            for arm in ("hybrid", "classical", "replacement"):
                m, correct = describe(p[f"{arm}-0"], labels, names)
                original = old[arm] == (labels > 0)
                result["seed0_vs_historical_binary"][arm] = dict(
                    old_correct=int(original.sum()), revised_correct=m["binary_correct"],
                    comparison=paired(correct, original, dates))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rbf", type=Path)
    parser.add_argument("--historical", type=Path, help="Archived binary-only seed-zero predictions")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.directories, args.reference, args.rbf, args.historical)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
