from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .compression import DissimilarityMatrix
from .prediction import Prediction


class _SCoPE(ABC):
    def __init__(
        self,
        compressors: list[str],
        join_string: str = " ",
        class_weights: dict[int, float] | None = None,
        dissimilarity_metric_names: list[str] | None = None,
    ):
        if dissimilarity_metric_names is None:
            dissimilarity_metric_names = ["ncd", "cdm"]

        self._dissimilarity_matrix = DissimilarityMatrix(
            compressor_names=compressors,
            dissimilarity_metric_names=dissimilarity_metric_names,
            join_string=join_string,
        )
        self._class_weights = class_weights

    def predict(
        self,
        supports: list[dict[int | str, list[str]]] | dict[int | str, list[str]],
        queries: list[str] | str,
    ) -> list[Prediction]:
        dissimilarity_matrices = self._dissimilarity_matrix(
            queries=queries,
            supports=supports,
        )

        predictions = [
            self._predict(dissimilarity_matrix=dissimilarity_matrix)
            for dissimilarity_matrix in dissimilarity_matrices
        ]

        return predictions

    @abstractmethod
    def _predict(
        self,
        dissimilarity_matrix: dict[str, np.ndarray],
    ) -> Any: ...
