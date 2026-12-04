import numpy as np

from .compression.matrix import _compressor_indexes, _dissimilarity_indexes
from .model import _SCoPE
from .prediction import ScOPEPrediction


class SCoPEPredictor(_SCoPE):
    def __init__(
        self,
        compressors: list[str],
        join_string: str = " ",
        class_weights: dict[int, float] | None = None,
        dissimilarity_metrics: list[str] | None = None,
    ):
        super().__init__(
            compressors=compressors,
            join_string=join_string,
            dissimilarity_metric_names=dissimilarity_metrics,
            class_weights=class_weights,
        )

        self._comxdis = [
            f"{c} | {m}"
            for c in sorted(
                self._dissimilarity_matrix.compressor_names,
                key=lambda x: _compressor_indexes[x],
            )
            for m in sorted(
                self._dissimilarity_matrix.dissimilarity_metric_names,
                key=lambda x: _dissimilarity_indexes[x],
            )
        ]

    def _predict(
        self,
        dissimilarity_matrix: dict[str, np.ndarray],
    ) -> ScOPEPrediction:

        cluster_keys = [k for k in dissimilarity_matrix if "Cluster" in k]
        classes = [int(k.rsplit("_", 1)[-1]) for k in cluster_keys]
        base: np.ndarray = dissimilarity_matrix["SCoPE_Base"]

        score_values = np.stack(
            [
                np.absolute(
                    (dissimilarity_matrix[k]["dm"] - base) / (1 - base)
                ).flatten()
                for k in cluster_keys
            ],
            axis=1,
        )  # (n_predictores, n_clases)

        row_min = score_values.min(axis=1, keepdims=True)
        is_min = np.isclose(score_values, row_min)
        votes_frac = (is_min / is_min.sum(axis=1, keepdims=True)).sum(axis=0)

        votes_pct = votes_frac / score_values.shape[0]

        best = np.flatnonzero(np.isclose(votes_frac, votes_frac.max()))
        if len(best) == 1:
            winner = best[0]
            final_pct = votes_pct
        else:
            w = 1 / np.maximum(score_values, 1e-12)
            inv_pct = (w / w.sum(axis=1, keepdims=True)).mean(axis=0)
            winner = best[np.argmax(inv_pct[best])]
            final_pct = inv_pct

        return ScOPEPrediction(
            predicted_class=classes[winner],
            dissimilarity_matrix=dissimilarity_matrix,
            scores={cls: score_values[:, j].tolist() for j, cls in enumerate(classes)},
            votes={cls: float(v) for cls, v in zip(classes, votes_frac)},
            votes_percent={cls: float(p) for cls, p in zip(classes, final_pct)},
            comxdis=self._comxdis,
        )
