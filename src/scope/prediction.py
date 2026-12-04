from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    predicted_class: int
    dissimilarity_matrix: dict[str, np.ndarray]
    comxdis: list[str]


@dataclass(frozen=True)
class ScOPEPrediction(Prediction):
    scores: dict[int, list[float]]
    votes: dict[int, float]
    votes_percent: dict[int, float]
