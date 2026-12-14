"""Correct, reusable classification metrics and run summaries.

The original paper's Table 5 labels precision/recall as IoU. These functions
compute IoU as TP/(TP+FP+FN) and return every number needed to reproduce it.

All public helpers return plain Python scalars, lists and dicts (or numpy
arrays only where the established API requires one, e.g. ``BinaryMetrics.confusion``);
every returned value is JSON-serialisable after at most a ``.tolist()`` call.
No dataset-specific numbers are embedded in this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    get_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

# statsmodels is an optional diagnostics dependency (it is not pinned in
# requirements.txt). Import it lazily and degrade gracefully if unavailable.
try:  # pragma: no cover - depends on the installed environment
    from statsmodels.stats.multitest import multipletests as _sm_multipletests

    _HAS_STATSMODELS = True
except ImportError:  # pragma: no cover - depends on the installed environment
    _sm_multipletests = None
    _HAS_STATSMODELS = False


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float | None
    iou_class0: float
    iou_class1: float
    macro_iou: float
    confusion: np.ndarray
    support: int


def iou_from_counts(tp: int, fp: int, fn: int) -> float:
    """Intersection over union for one class.

    Formula: ``IoU = TP / (TP + FP + FN)`` from integer confusion counts.
    Unitless and in [0, 1]; returns ``0.0`` when the denominator is zero.
    Returns a plain Python ``float``.
    """
    denom = tp + fp + fn
    return float(tp / denom) if denom else 0.0


def binary_metrics(y_true, y_pred, y_prob=None, positive_label: int = 1) -> BinaryMetrics:
    """Compute the binary classification metric suite from hard labels.

    Per-class IoU uses ``TP/(TP+FP+FN)`` (class 0 treats TN as its TP).
    ``accuracy``, ``precision``, ``recall``, ``f1`` and ``auc`` are unitless
    fractions in [0, 1]; ``auc`` is ``None`` when undefined. ``support`` is
    the integer sample count. ``confusion`` is a 2x2 numpy int array with
    layout ``[[TN, FP], [FN, TP]]``; call ``.tolist()`` for a JSON list.
    Returns a :class:`BinaryMetrics` of Python scalars plus that numpy array.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    tn, fp, fn, tp = cm.ravel()
    auc = None
    if y_prob is not None:
        prob = np.asarray(y_prob)
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, prob))

    iou0 = iou_from_counts(tn, fn, fp)  # class 0 treats negatives as positives
    iou1 = iou_from_counts(tp, fp, fn)
    return BinaryMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auc=auc,
        iou_class0=iou0,
        iou_class1=iou1,
        macro_iou=float(np.mean([iou0, iou1])),
        confusion=cm,
        support=int(len(y_true)),
    )


def mean_std(values) -> tuple[float, float]:
    """Sample mean and sample standard deviation (``ddof=1``).

    Formulas: ``mean = sum(x)/n`` and
    ``std = sqrt(sum((x-mean)**2)/(n-1))`` (Bessel-corrected). Units are
    those of the input. Returns two Python ``float`` values; for ``n == 1``
    the standard deviation is ``0.0``.
    """
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap 95% confidence interval for the mean.

    Resamples ``values`` with replacement ``n_boot`` times from a
    ``numpy`` Generator seeded by ``seed``, takes each resample mean and
    returns the 2.5th and 97.5th percentiles. Units match the input; the
    result is deterministic for a fixed seed. Returns two Python floats
    ``(ci95_low, ci95_high)``.
    """
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_t_test(a, b) -> dict:
    """Two-sided paired t-test plus Cohen's ``dz`` effect size.

    ``t_statistic`` and ``p_value`` come from ``scipy.stats.ttest_rel``.
    Effect size ``dz = mean(a-b) / std(a-b, ddof=1)`` is unitless;
    ``mean_difference`` is in the units of ``a``/``b``. Raises ``ValueError``
    unless the vectors are equal length with ``n >= 2``. Returns a dict of
    Python floats and an integer ``n`` (all JSON-serialisable).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired_t_test needs two equal-length vectors with n >= 2")
    diff = a - b
    t_stat, p_value = stats.ttest_rel(a, b)
    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) else 0.0
    return {
        "mean_difference": float(diff.mean()),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "cohens_dz": dz,
        "n": int(len(a)),
    }


def summarize_runs(name: str, values, seed: int = 42) -> dict:
    """Summarise repeated run scores without collapsing them to one number.

    Reports ``n`` (int), ``mean`` and ``std`` (sample, ``ddof=1``, in the
    input units) and a percentile-bootstrap 95% CI (``ci95_low``,
    ``ci95_high``, same units). Returns a JSON-serialisable dict of Python
    scalars.
    """
    mean, sd = mean_std(values)
    lo, hi = bootstrap_ci(values, seed=seed)
    return {"model": name, "n": len(values), "mean": mean, "std": sd, "ci95_low": lo, "ci95_high": hi}


def log_loss(y_true, y_prob) -> float:
    """Binary cross-entropy (log loss) in nats per sample.

    Formula: ``-(1/n) * sum_i [y_i*ln(p_i) + (1-y_i)*ln(1-p_i)]``, where
    ``p_i`` is the predicted probability of the positive class. Delegates to
    ``sklearn.metrics.log_loss`` with labels ``{0, 1}``; accepts a 1-D vector
    of positive-class probabilities or a 2-D ``(n, 2)`` probability array.
    Unitless and in [0, inf); lower is better. Returns a plain Python float.
    """
    y_true = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype=float)
    if prob.ndim == 1:
        prob = np.column_stack([1.0 - prob, prob])
    return float(sk_log_loss(y_true, prob, labels=[0, 1]))


def grouped_kfold_scores(estimator_factory, X, y, groups, config) -> dict:
    """Leak-free k-fold scores using ``GroupKFold`` with disjoint groups.

    ``estimator_factory`` is a zero-argument callable returning a fresh
    scikit-learn-style estimator. ``groups`` labels experimental units (for
    example a source photograph); each group is held out in exactly one test
    fold, so no group is ever shared between folds. ``config`` may be a dict
    or an object and supplies ``n_splits`` (default 5) and, optionally,
    ``scoring`` (a sklearn scorer name; default is the estimator's own
    ``score`` method). Every fold fits on the training groups and is scored
    on the held-out test groups.

    Returns a JSON-serialisable dict: ``fold_scores`` (list of floats in the
    score's units), ``mean`` and ``std`` (sample, ``ddof=1``, same units),
    ``n_splits`` (int), and ``fold_test_groups`` (list of lists of group
    labels in each test fold) so a leakage assertion can verify disjointness.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    def _get(name, default):
        if isinstance(config, dict):
            return config.get(name, default)
        return getattr(config, name, default)

    n_splits = int(_get("n_splits", 5))
    scoring = _get("scoring", None)
    scorer = get_scorer(scoring) if scoring else None

    fold_scores: list[float] = []
    fold_test_groups: list[list] = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        estimator = estimator_factory()
        estimator.fit(X[train_idx], y[train_idx])
        score = scorer(estimator, X[test_idx], y[test_idx]) if scorer else estimator.score(X[test_idx], y[test_idx])
        fold_scores.append(float(score))
        fold_test_groups.append(
            [g.item() if hasattr(g, "item") else g for g in groups[test_idx]]
        )

    mean, std = mean_std(fold_scores)
    return {
        "fold_scores": fold_scores,
        "mean": mean,
        "std": std,
        "n_splits": n_splits,
        "fold_test_groups": fold_test_groups,
    }


def multipletests(pvals, alpha: float = 0.05, method: str = "holm") -> dict:
    """Convenience wrapper for statsmodels multiple-comparison correction.

    ``pvals`` is a sequence of raw p-values (unitless, in [0, 1]), ``alpha``
    the family-wise/FDR level and ``method`` any method accepted by
    ``statsmodels.stats.multitest.multipletests`` (e.g. ``"holm"``,
    ``"bonferroni"``, ``"fdr_bh"``). When statsmodels is importable the call
    is delegated to it and the result returned as Python lists of bools and
    floats. When it is not installed the function *skips cleanly*: it never
    raises and instead returns ``available=False`` with ``reject`` and
    ``pvals_corrected`` set to ``None`` plus a ``reason`` string. All fields
    are JSON-serialisable.
    """
    p = [float(v) for v in pvals]
    result = {
        "available": bool(_HAS_STATSMODELS),
        "method": str(method),
        "alpha": float(alpha),
        "pvals": p,
        "reject": None,
        "pvals_corrected": None,
        "reason": None,
    }
    if not _HAS_STATSMODELS:
        result["reason"] = "statsmodels is not installed; correction skipped"
        return result
    reject, pvals_corrected, _, _ = _sm_multipletests(p, alpha=alpha, method=method)
    result["reject"] = [bool(v) for v in reject]
    result["pvals_corrected"] = [float(v) for v in pvals_corrected]
    return result


def calibration_summary(y_true, y_prob, n_bins: int = 10) -> dict:
    """Brier score and equal-width reliability bins for binary probabilities.

    ``p`` is the predicted probability of the positive class (a 1-D vector,
    or the second column of a 2-D ``(n, 2)`` array). Brier score =
    ``mean((p - y)**2)`` in squared-probability units, in [0, 1] (lower is
    better). Expected calibration error (ECE) =
    ``sum_b (n_b/n) * |mean(y in b) - mean(p in b)|`` over ``n_bins``
    equal-width bins on [0, 1], in probability units. Each reliability bin
    carries its bounds, integer count, mean predicted probability and mean
    observed fraction of positives (``None`` for an empty bin). Uses numpy
    only, so it adds no hard dependency. Returns a JSON-serialisable dict.
    """
    y = np.asarray(y_true).astype(int).ravel()
    prob = np.asarray(y_prob, dtype=float)
    p = prob[:, 1].astype(float) if prob.ndim == 2 else prob.astype(float)
    p = p.ravel()
    if p.shape[0] != y.shape[0]:
        raise ValueError("y_true and y_prob must have the same number of samples")
    n = int(y.shape[0])

    brier = float(np.mean((p - y) ** 2)) if n else 0.0

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    reliability = []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (p >= lo) & (p < hi)
        if hi == edges[-1]:  # include the exact upper endpoint in the last bin
            in_bin = in_bin | (p == 1.0)
        count = int(in_bin.sum())
        if count:
            mean_pred = float(p[in_bin].mean())
            mean_obs = float(y[in_bin].mean())
            ece += (count / n) * abs(mean_obs - mean_pred)
        else:
            mean_pred = None
            mean_obs = None
        reliability.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": count,
                "mean_predicted": mean_pred,
                "mean_observed": mean_obs,
            }
        )
    return {
        "brier_score": brier,
        "ece": float(ece),
        "n_bins": int(n_bins),
        "n_samples": n,
        "reliability": reliability,
    }


def _plain(value):
    """Convert numpy scalars/arrays into JSON-serialisable Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _probability_matrix(y_score, n_classes: int) -> np.ndarray:
    """Return an ``(n, n_classes)`` probability matrix from flexible input."""
    prob = np.asarray(y_score, dtype=float)
    if prob.ndim == 1:
        if n_classes != 2:
            raise ValueError("multi-class scores must be a 2-D probability matrix")
        prob = np.column_stack([1.0 - prob, prob])
    prob = np.atleast_2d(prob)
    if prob.shape[1] != n_classes:
        raise ValueError(
            f"score matrix has {prob.shape[1]} columns but {n_classes} classes are present"
        )
    if not np.all(np.isfinite(prob)):
        raise ValueError("scores contain NaN or infinite values")
    return prob


def classification_metrics(
    y_true,
    y_pred,
    y_score=None,
    class_names=None,
    positive_label: int = 1,
) -> dict:
    """Comprehensive binary/multi-class metric suite.

    Unlike :func:`binary_metrics`, this helper reports the full set of
    classification diagnostics requested for the DeepWeeds/Acre runs:

    * overall accuracy and balanced accuracy;
    * macro, weighted and micro precision/recall/F1;
    * per-class precision, recall (sensitivity), F1, specificity, NPV and support;
    * the raw and row-normalised confusion matrix;
    * ROC-AUC and PR-AUC (average precision), per class and macro/weighted;
    * Matthews correlation coefficient (MCC), Cohen's kappa and log loss;
    * an sklearn ``classification_report`` in dict form.

    ``y_score`` may be a 1-D positive-class probability vector (binary) or an
    ``(n, n_classes)`` probability matrix. AUC/PR-AUC/log-loss are only computed
    when ``y_score`` is supplied and the relevant class is present. Every value
    is JSON-serialisable.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty array")

    present = np.unique(np.concatenate([y_true, y_pred]))
    if present.min() < 0:
        raise ValueError("labels must be non-negative integers")
    n_classes = int(present.max()) + 1
    labels = list(range(n_classes))
    if class_names is None:
        class_names = [str(i) for i in labels]
    if len(class_names) != n_classes:
        raise ValueError("class_names length must equal the number of classes")

    cm = sk_confusion_matrix(y_true, y_pred, labels=labels).astype(int)
    total = int(cm.sum())
    row_tot = cm.sum(axis=1)
    col_tot = cm.sum(axis=0)
    tp = np.diag(cm).astype(float)
    fp = col_tot - tp
    fn = row_tot - tp
    tn = total - tp - fp - fn

    def _ratio(num, den):
        return float(num / den) if den else 0.0

    precision_pc, recall_pc, f1_pc, support_pc = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class = []
    for k, name in enumerate(class_names):
        per_class.append(
            {
                "class_id": int(k),
                "class_name": str(name),
                "precision": float(precision_pc[k]),
                "recall": float(recall_pc[k]),
                "f1": float(f1_pc[k]),
                "specificity": _ratio(tn[k], tn[k] + fp[k]),
                "negative_predictive_value": _ratio(tn[k], tn[k] + fn[k]),
                "support": int(support_pc[k]),
                "true_positive": int(tp[k]),
                "false_positive": int(fp[k]),
                "false_negative": int(fn[k]),
                "true_negative": int(tn[k]),
                "iou": _ratio(tp[k], tp[k] + fp[k] + fn[k]),
            }
        )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="micro", zero_division=0
    )

    cm_normalized = np.divide(
        cm,
        row_tot[:, None],
        out=np.zeros_like(cm, dtype=float),
        where=row_tot[:, None] != 0,
    )

    result = {
        "n_samples": total,
        "n_classes": n_classes,
        "class_names": [str(name) for name in class_names],
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro_p),
        "recall_macro": float(macro_r),
        "f1_macro": float(macro_f1),
        "precision_weighted": float(weighted_p),
        "recall_weighted": float(weighted_r),
        "f1_weighted": float(weighted_f1),
        "precision_micro": float(micro_p),
        "recall_micro": float(micro_r),
        "f1_micro": float(micro_f1),
        "cohens_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "per_class": per_class,
        "roc_auc": None,
        "pr_auc": None,
        "log_loss": None,
        "brier_score": None,
        "score_available": False,
        "per_class_roc_auc": [None] * n_classes,
        "per_class_pr_auc": [None] * n_classes,
        "roc_auc_macro": None,
        "roc_auc_weighted": None,
        "pr_auc_macro": None,
        "pr_auc_weighted": None,
    }

    if y_score is not None:
        prob = _probability_matrix(y_score, n_classes)
        result["score_available"] = True
        roc_pc: list[float | None] = []
        pr_pc: list[float | None] = []
        supports = support_pc.astype(float)
        for k in range(n_classes):
            binary_true = (y_true == k).astype(int)
            if binary_true.min() == binary_true.max():
                roc_pc.append(None)
                pr_pc.append(None)
                continue
            roc_pc.append(float(roc_auc_score(binary_true, prob[:, k])))
            pr_pc.append(float(average_precision_score(binary_true, prob[:, k])))
        result["per_class_roc_auc"] = roc_pc
        result["per_class_pr_auc"] = pr_pc

        def _average(values, weights=None):
            pairs = [(v, (weights[i] if weights is not None else 1.0))
                     for i, v in enumerate(values) if v is not None]
            if not pairs:
                return None
            denom = sum(w for _, w in pairs)
            return float(sum(v * w for v, w in pairs) / denom) if denom else None

        result["roc_auc_macro"] = _average(roc_pc)
        result["roc_auc_weighted"] = _average(roc_pc, supports)
        result["pr_auc_macro"] = _average(pr_pc)
        result["pr_auc_weighted"] = _average(pr_pc, supports)
        if 0 <= positive_label < n_classes:
            result["roc_auc"] = roc_pc[positive_label]
            result["pr_auc"] = pr_pc[positive_label]
        try:
            result["log_loss"] = float(sk_log_loss(y_true, prob, labels=labels))
        except ValueError:
            result["log_loss"] = None
        if n_classes == 2:
            result["brier_score"] = float(np.mean((prob[:, 1] - y_true) ** 2))

    report = None
    try:
        from sklearn.metrics import classification_report as _sk_report

        report = _sk_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[str(name) for name in class_names],
            output_dict=True,
            zero_division=0,
        )
        report = {key: ({k: _plain(v) for k, v in val.items()} if isinstance(val, dict) else _plain(val))
                  for key, val in report.items()}
    except Exception:  # pragma: no cover - defensive; report is optional
        report = None
    result["classification_report"] = report
    return result


def plot_confusion_matrix(
    confusion,
    class_names,
    path,
    *,
    title: str = "Confusion matrix",
    normalize: bool = False,
    cmap: str = "Blues",
) -> str:
    """Render a confusion-matrix heatmap to ``path`` and return the path.

    ``confusion`` is a ``(n, n)`` integer or float array. When ``normalize`` is
    true each row is rescaled to sum to one so per-class recall is directly
    visible. Imports matplotlib lazily and forces the headless ``Agg`` backend
    so it is safe on a server.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    cm = np.asarray(confusion, dtype=float)
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row, out=np.zeros_like(cm), where=row != 0)
    fig, ax = plt.subplots(figsize=(max(4, 0.7 * len(class_names) + 2),
                                    max(4, 0.7 * len(class_names) + 1.5)))
    image = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0 if cm.size else 0.0
    integral = np.allclose(cm, np.round(cm))
    if integral and not normalize:
        fmt, display = "d", np.round(cm).astype(int)
    else:
        fmt, display = ".2f", cm
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(display[i, j], fmt), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_classification_curves(
    y_true,
    y_score,
    class_names,
    out_prefix,
    *,
    positive_label: int = 1,
) -> dict:
    """Write ROC and precision-recall curve PNGs and return their paths.

    ``y_score`` is a 1-D positive-class probability vector or an ``(n, k)``
    probability matrix. Curves are drawn one-vs-rest for every class that has
    both positive and negative examples. Requires matplotlib only.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    y_true = np.asarray(y_true).astype(int).ravel()
    n_classes = len(class_names)
    prob = _probability_matrix(y_score, n_classes)

    roc_path = f"{out_prefix}_roc.png"
    pr_path = f"{out_prefix}_pr.png"

    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(n_classes):
        binary_true = (y_true == k).astype(int)
        if binary_true.min() == binary_true.max():
            continue
        fpr, tpr, _ = roc_curve(binary_true, prob[:, k])
        auc_value = roc_auc_score(binary_true, prob[:, k])
        ax.plot(fpr, tpr, label=f"{class_names[k]} (AUC {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="One-vs-rest ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(n_classes):
        binary_true = (y_true == k).astype(int)
        if binary_true.min() == binary_true.max():
            continue
        precision, recall, _ = precision_recall_curve(binary_true, prob[:, k])
        ap = average_precision_score(binary_true, prob[:, k])
        ax.plot(recall, precision, label=f"{class_names[k]} (AP {ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="One-vs-rest precision-recall curves")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"roc_curve": roc_path, "pr_curve": pr_path}


def _sanitize(value):
    """Recursively replace non-finite floats with ``None`` for strict JSON."""
    if isinstance(value, dict):
        return {key: _sanitize(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(val) for val in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_metrics_report(
    out_dir,
    y_true,
    y_pred,
    y_score=None,
    class_names=None,
    *,
    prefix: str = "metrics",
    positive_label: int = 1,
    title: str | None = None,
) -> dict:
    """Compute and persist the complete metrics report for one split.

    Writes, under ``out_dir``:

    * ``<prefix>.json`` — the full :func:`classification_metrics` dict;
    * ``<prefix>_per_class.csv`` — one row per class;
    * ``<prefix>_classification_report.txt`` — sklearn text report;
    * ``<prefix>_confusion_matrix.png`` and ``<prefix>_confusion_matrix_normalized.png``;
    * ``<prefix>_roc.png`` and ``<prefix>_pr.png`` when scores are supplied.

    Returns ``{"metrics": {...}, "paths": {...}}``. All files are additive and
    never modify existing artifacts.
    """
    import csv
    import json
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_pred_arr = np.asarray(y_pred).astype(int).ravel()
    if class_names is None:
        n_classes = int(max(y_true_arr.max(), y_pred_arr.max())) + 1
        class_names = [str(i) for i in range(n_classes)]
    class_names = [str(name) for name in class_names]

    metrics = classification_metrics(
        y_true_arr,
        y_pred_arr,
        y_score=y_score,
        class_names=class_names,
        positive_label=positive_label,
    )
    metrics = _sanitize(metrics)

    json_path = out / f"{prefix}.json"
    json_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")

    csv_path = out / f"{prefix}_per_class.csv"
    with csv_path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics["per_class"][0].keys()))
        writer.writeheader()
        writer.writerows(metrics["per_class"])

    from sklearn.metrics import classification_report as _sk_report

    text_path = out / f"{prefix}_classification_report.txt"
    text_path.write_text(
        _sk_report(
            y_true_arr,
            y_pred_arr,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        ),
        encoding="utf8",
    )

    label = title or prefix
    raw_png = out / f"{prefix}_confusion_matrix.png"
    norm_png = out / f"{prefix}_confusion_matrix_normalized.png"
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, raw_png,
                          title=f"{label} — confusion matrix")
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, norm_png,
                          title=f"{label} — normalised confusion matrix", normalize=True)

    paths = {
        "metrics_json": str(json_path),
        "per_class_csv": str(csv_path),
        "classification_report_txt": str(text_path),
        "confusion_matrix_png": str(raw_png),
        "confusion_matrix_normalized_png": str(norm_png),
        "roc_curve_png": None,
        "pr_curve_png": None,
    }
    if y_score is not None:
        curves = plot_classification_curves(
            y_true_arr, y_score, class_names, str(out / prefix), positive_label=positive_label
        )
        paths["roc_curve_png"] = curves["roc_curve"]
        paths["pr_curve_png"] = curves["pr_curve"]
    return {"metrics": metrics, "paths": paths}


def _self_test() -> None:
    """Run the built-in synthetic smoke test for the legacy metric helpers.

    Uses the fixed 10-sample confusion fixture (6 TP, 1 FP, 2 FN, 1 TN);
    prints a one-line pass message and returns ``None``.
    """
    # Synthetic 10-sample case: 6 TP, 1 FP, 2 FN, 1 TN.
    y_true = np.array([1] * 8 + [0] * 2)
    y_pred = np.array([1] * 6 + [0] * 2 + [1] + [0])
    m = binary_metrics(y_true, y_pred)
    assert m.confusion.tolist() == [[1, 1], [2, 6]], m.confusion
    assert abs(m.iou_class1 - 6 / 9) < 1e-9, m.iou_class1
    assert abs(m.iou_class0 - 1 / 4) < 1e-9, m.iou_class0
    assert summarize_runs("demo", [0.8, 0.9, 1.0])["mean"] == 0.9
    print("metrics self-test passed:", m.confusion.tolist(), round(m.macro_iou, 4))


if __name__ == "__main__":
    _self_test()
