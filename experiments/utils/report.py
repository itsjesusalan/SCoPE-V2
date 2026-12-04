import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .eval import NumpyEncoder


class _ReportEncoder(NumpyEncoder):
    """numpy → listas/escalares; cualquier otro objeto desconocido → str."""

    def default(self, o: Any) -> Any:
        try:
            return super().default(o)
        except TypeError:
            return str(o)


def _serialize_value(v: Any) -> Any:
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if hasattr(v, "item"):  # escalares numpy
        return v.item()
    return str(v)


def serialize_param_space(param_space: dict) -> dict:
    result: dict[str, Any] = {}
    for key, val in param_space.items():
        if isinstance(val, (list, tuple)):
            result[key] = [_serialize_value(v) for v in val]
        elif hasattr(val, "dist") and hasattr(
            val, "args"
        ):  # distribución congelada de scipy
            result[key] = {
                "distribution": val.dist.name,
                "args": [_serialize_value(a) for a in val.args],
                "kwds": {k: _serialize_value(v) for k, v in val.kwds.items()},
            }
        else:
            result[key] = str(val)
    return result


def _score(trial: Any) -> float:
    return trial.mean_score if hasattr(trial, "mean_score") else trial.score


def _reports(trial: Any) -> list[dict]:
    items = trial.fold_results if hasattr(trial, "fold_results") else trial.results
    return [
        r.report if isinstance(r.report, dict) else asdict(r.report)
        for r in items
        if r is not None and r.report is not None
    ]


def save_search_results(
    results: list,
    path: str | Path,
    metric: str = "balanced_accuracy",
    param_space: dict | None = None,
) -> Path:
    """Guarda los trials en el orden recibido (el ranking lo decide la búsqueda)."""
    if not results:
        raise ValueError("results is empty; nothing to save.")

    trials = [
        {
            "rank": i + 1,
            "score": _score(trial),
            "std_score": getattr(trial, "std_score", None),
            "se": getattr(trial, "se", None),
            "params": trial.params,
            "full_report": getattr(trial, "report", None),
            "reports": _reports(trial),
        }
        for i, trial in enumerate(results)
    ]

    data = {
        "metric": metric,
        "n_trials": len(results),
        "param_space": serialize_param_space(param_space or {}),
        "best": {k: trials[0][k] for k in ("score", "std_score", "se", "params")},
        "trials": trials,
    }

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = directory / f"search_report_{stamp}.json"

    with open(filepath, "w") as fh:
        json.dump(data, fh, indent=4, cls=_ReportEncoder)

    print(f"Saved {len(results)} trials → {filepath}")
    return filepath
