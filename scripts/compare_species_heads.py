"""Compare frozen-PlantNet heads on DeepWeeds. Fit and score in separate calls.

Example: python scripts/compare_species_heads.py fit --cache CACHE.npz
  --parquet train-00000-of-00001.parquet --output day-run
Use the same paths with 'score'. The optional --folds reproduction-package JSON
selects its published image split zero instead of a new capture-day split.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qmlpipe import fresh_hybrid as hybrid


def capture_split(dates, labels):
    unique, inverse = np.unique(dates, return_inverse=True)
    hist = np.zeros((len(unique), 9), dtype=int)
    np.add.at(hist, (inverse, labels), 1)
    # Group stratification uses label counts only. No features, predictions or
    # fitted model participate in assigning a date to a split.
    target = np.array([.7, .2, .1])[:, None] * hist.sum(0)
    rng = np.random.default_rng(413)
    best = np.inf
    chosen = None
    for _ in range(2500):
        order = rng.permutation(len(unique))
        cumulative = hist[order].sum(1).cumsum()
        cuts = np.searchsorted(cumulative, len(labels) * np.array([.7, .9])) + 1
        parts = np.split(order, cuts)
        counts = np.array([hist[group].sum(0) for group in parts])
        loss = np.mean(np.square((counts - target) / target))
        # Parkinsonia occurs on just two dates in this release. Require each
        # class in training and testing, then maximise validation coverage.
        loss += 10 * np.count_nonzero(counts[1] == 0)
        if np.all(counts[[0, 2]] > 0) and loss < best:
            chosen, best = parts, loss
    if chosen is None:
        raise ValueError("Cannot form date-disjoint training and test sets covering all species")
    return {k: np.flatnonzero(np.isin(inverse, groups))
            for k, groups in zip(("train", "val", "test"), chosen)}


def inputs(args):
    with np.load(args.cache, allow_pickle=False) as data:
        if str(data["dataset"]).lower() != "deepweeds" or str(data["backbone"]).lower() != "plantnet":
            raise ValueError("Expected a DeepWeeds frozen PlantNet feature cache")
        x, ids, binary = data["features"], data["sample_ids"].astype(str), data["labels"]
    if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
        raise ValueError("Expected finite 512-dimensional PlantNet features")
    table = pq.ParquetFile(args.parquet).read(columns=["species", "image.path"]).to_pylist()
    names = ["Negative"] + sorted({v["species"] for v in table} - {"Negative"})
    if len(names) != 9 or len(table) != len(x) or len(ids) != len(table) or len(set(ids)) != len(table):
        raise ValueError("Expected all nine DeepWeeds classes and one cache row per photo")
    lookup = {f"dw_{i:06d}": row for i, row in enumerate(table)}
    y = np.array([names.index(lookup[key]["species"]) for key in ids])
    filenames = [lookup[key]["image"]["path"] for key in ids]
    if any(not re.fullmatch(r"\d{8}-\d{6}-\d+\.jpg", name, re.I) for name in filenames):
        raise ValueError("Unrecognised capture timestamp in photo filename")
    days = np.array([name[:8] for name in filenames])
    if not np.array_equal(binary, y > 0):
        raise ValueError("Parquet species and cached binary labels differ")
    if args.folds:
        groups = json.loads(args.folds.read_text())["0"]["groups"]
        by_id = {k: i for i, k in enumerate(ids)}
        split = {s: np.array([by_id[k] for k in groups[s]]) for s in ("train", "val", "test")}
    else:
        split = capture_split(days, y)
    if not np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(len(x))):
        raise ValueError("Split does not partition the feature cache")
    return x, y, ids, days, names, split


def identity(args, ids, split):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(cache_sha256=digest(args.cache), parquet_sha256=digest(args.parquet),
                ids_by_split={k: ids[v].tolist() for k,v in split.items()})


def probabilities(logits):
    return torch.from_numpy(logits).softmax(1).numpy()


def fit(args, x, y, ids, days, names, split):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = identity(args, ids, split)
    manifest.update(names=names, qubits=args.qubits, seeds=args.seeds, recipe=args.recipe,
                    selection="minimum binary validation cross-entropy per arm and seed",
                    split="published image 0" if args.folds else "date-disjoint 413",
                    dates={k: sorted(set(days[v])) for k,v in split.items()},
                    torch_version=str(torch.__version__), runs=[])
    (args.output / "protocol.json").write_text(json.dumps(manifest, indent=2))
    for seed in args.seeds:
        for arm in args.arms:
            reference = arm == "dense"
            cfg = dict(arm="hybrid" if reference else arm,
                       embedding="dense_angle" if reference else "pauli_reupload",
                       qubits=args.qubits, layers=2,
                       n_classes=9, select_binary_weed=True, class_weight="none", seed=seed,
                       torch_device=args.device, epochs=args.epochs, validation_patience=5,
                       batch_size=args.batch_size, max_batches_per_epoch=0)
            if args.recipe == "regularized":
                cfg.update(feature_mixup=0.3, feature_dropout=0.15)
            train, val = split["train"], split["val"]
            model, hist = hybrid.train_hybrid_from_features(x[train], y[train], x[val], y[val], cfg, seed)
            run = f"{arm}-{seed}"
            torch.save({"config":cfg, "weights":model.state_dict()}, args.output / (run+".pt"))
            manifest["runs"].append(dict(id=run, arm=arm, seed=seed, history=hist))
            print(run, "epoch", hist["selected_epoch"]+1, "validation loss",hist["selected_val_loss"],flush=True)
    (args.output / "fitted.json").write_text(json.dumps(manifest, indent=2))


def score(args, x, y, ids, days, names, split):
    manifest = json.loads((args.output / "fitted.json").read_text())
    current = identity(args, ids, split)
    if any(manifest[k] != v for k,v in current.items()) or manifest["names"] != names:
        raise ValueError("Scoring inputs differ from fit")
    output = args.output / "predictions.npz"
    if output.exists():
        raise FileExistsError(output)
    test = split["test"]
    pred = dict(ids=ids[test], labels=y[test], day=days[test])
    for run in manifest["runs"]:
        ck = torch.load(args.output / (run["id"]+".pt"), map_location="cpu", weights_only=True)
        config = ck["config"]
        if (config["seed"] != run["seed"] or config["qubits"] != manifest["qubits"]
                or config["arm"] != ("hybrid" if run["arm"] == "dense" else run["arm"])):
            raise ValueError(f"Checkpoint identity mismatch for {run['id']}")
        model = hybrid.build_hybrid_model(config, x.shape[1], len(names)).to(args.device)
        model.load_state_dict(ck["weights"])
        pred[run["id"]] = probabilities(hybrid._predict_logits(model, x[test], args.batch_size))
        if run["arm"] == "hybrid":
            model.qnn.entangle = False
            pred[f"off-{run['seed']}"] = probabilities(hybrid._predict_logits(model, x[test], args.batch_size))
            with torch.no_grad():
                model.classifier.weight[:, model.hidden_dim:] = 0
            pred[f"zero-{run['seed']}"] = probabilities(hybrid._predict_logits(model, x[test], args.batch_size))
    summary = {}
    arms = list(dict.fromkeys(run["arm"] for run in manifest["runs"]))
    if "hybrid" in arms:
        arms.extend(("off", "zero"))
    for arm in arms:
        rows = [pred[f"{arm}-{seed}"] for seed in manifest["seeds"]]
        prob = np.mean(rows, axis=0)
        truth = y[test] > 0
        def binary_correct(p):
            return int(np.sum((p[:, 1:].sum(1) > p[:, 0]) == truth))
        summary[arm] = dict(correct=binary_correct(prob), n=len(test),
                            species_correct=int(np.sum(prob.argmax(1) == y[test])),
                            individual_correct=[binary_correct(row) for row in rows])
    with output.open("xb") as stream:
        np.savez_compressed(stream, **pred)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary),flush=True)


def score_kernel(args, x, y, ids, days, names, split):
    from experiments.fresh_protocol import _make_estimator

    manifest = json.loads((args.output / "fitted.json").read_text())
    if any(manifest[k] != v for k, v in identity(args, ids, split).items()):
        raise ValueError("Kernel inputs differ from the neural experiment")
    output = args.output / "rbf.npz"
    if output.exists():
        raise FileExistsError(output)
    train, test = split["train"], split["test"]
    kernel = _make_estimator("rbf", 0)
    kernel.fit(x[train], y[train] > 0)
    np.savez_compressed(output, ids=ids[test], labels=y[test] > 0, binary=kernel.predict(x[test]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "score", "rbf"])
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--qubits", type=int, choices=range(5,21), default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--recipe", choices=["standard", "regularized"], default="standard")
    parser.add_argument("--arms", nargs="+", choices=["classical", "replacement", "product", "hybrid", "dense"],
                        default=["classical", "replacement", "product", "hybrid"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.arms)) != len(args.arms)):
        parser.error("Use positive epochs and batch size, distinct arms and distinct seeds")
    torch.set_num_threads(2)
    data = inputs(args)
    {"fit": fit, "score": score, "rbf": score_kernel}[args.stage](args, *data)


if __name__ == "__main__":
    main()
