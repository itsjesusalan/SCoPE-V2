from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from scope import SCoPEPredictor

from .eval import Report, predictions_to_report


@dataclass
class FoldResult:
    fold: int
    score: float
    report: Report


@dataclass
class TrialResult:
    params: dict[str, Any]
    mean_score: float  # métrica sobre la muestra completa (θ̂)
    std_score: float  # np.std de las réplicas jackknife, ddof=0
    se: float  # SE jackknife por grupos
    report: Report | None = None
    results: list[FoldResult] = field(default_factory=list)


def jackknife_se(std: float, n_splits: int) -> float:
    """Delete-a-group jackknife SE a partir de np.std (ddof=0)."""
    return float(np.sqrt(n_splits - 1) * std)


def _get_metric(report: Report, metric: str) -> float:
    value = report.get(metric)
    if value is None:
        raise KeyError(f"Metric '{metric}' is missing or None in the report.")
    return float(value)


def _scope_run_(
    fold_idx: int,
    eval_idx: np.ndarray,
    predictions: list,
    y: np.ndarray,
    metric: str,
) -> FoldResult:

    report = predictions_to_report(
        predictions=[predictions[i] for i in eval_idx],
        y_true=y[eval_idx].tolist(),
    )

    return FoldResult(fold=fold_idx, score=_get_metric(report, metric), report=report)


def grid_search(
    queries: list[str],
    supports: list[dict],
    y_true: list[int],
    param_grid: dict[str, list],
    metric: str = "balanced_accuracy",
    n_splits: int = 5,
    random_seed: int = 42,
) -> list[TrialResult]:
    if not (len(queries) == len(supports) == len(y_true)):
        raise ValueError("queries, supports and y_true must have the same length.")

    y = np.asarray(y_true)
    indices = np.arange(len(queries))

    keys = list(param_grid.keys())
    combos = list(product(*param_grid.values()))
    results: list[TrialResult] = []

    print(f"Grid search: {metric} over {len(combos)} combinations of {keys}")

    # Grupos del jackknife: cada réplica = todos los datos menos un grupo
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    splits = list(kfold.split(indices, y))

    pbar = tqdm(combos, desc="Grid search", unit="trial")

    for combo in pbar:
        params = dict(zip(keys, combo))
        model = SCoPEPredictor(**params)

        predictions = list(model.predict(queries=queries, supports=supports))

        full_report = predictions_to_report(predictions=predictions, y_true=y.tolist())

        fold_results = [
            _scope_run_(
                fold_idx=k,
                eval_idx=eval_idx,
                predictions=predictions,
                y=y,
                metric=metric,
            )
            for k, (eval_idx, _) in enumerate(splits)
        ]

        std = float(np.std([fr.score for fr in fold_results]))

        trial = TrialResult(
            params=params,
            mean_score=_get_metric(full_report, metric),
            std_score=std,
            se=jackknife_se(std, n_splits),
            report=full_report,
            results=fold_results,
        )

        results.append(trial)
        pbar.set_postfix({metric: f"{trial.mean_score:.4f} ± {trial.se:.4f} (SE)"})

    results.sort(key=lambda r: r.mean_score - r.se, reverse=True)

    return results
