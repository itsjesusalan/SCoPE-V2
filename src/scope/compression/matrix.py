"""
SCoPE
Dissimilarity Matrix
Jesus Alan Hernandez Galvan
"""

import time
from abc import ABC, abstractmethod
from functools import cache
from itertools import combinations
from typing import Any

import numpy as np

from .compressors import compute_compression
from .metrics import _cdm, _clm, _ncd

_compressor_indexes = {
    "gzip": 0,
    "bz2": 1,
    "zlib": 2,
    "lzma": 3,
}

_dissimilarity_indexes = {"ncd": 0, "cdm": 1, "clm": 2}

_dissimilarity_fns = {
    "ncd": lambda c_x1, c_x2, c_x1x2: _ncd(c_x1, c_x2, c_x1x2),
    "cdm": lambda c_x1, c_x2, c_x1x2: _cdm(c_x1, c_x2, c_x1x2),
    "clm": lambda c_x1, c_x2, c_x1x2: _clm(c_x1, c_x2, c_x1x2),
}


@cache
def _compute_compression_size(sequence: str | bytes, compressor: str) -> int:

    if len(sequence) == 0:
        raise ValueError(f"WARNING: Empty sequence for compression with {compressor}")

    compressed_sequence = compute_compression(
        sequence=sequence,
        compressor=compressor,
    )
    return len(compressed_sequence)


class DissimilarityMatrixBase(ABC):
    cluster_key: str = "SCoPE_Cluster_"
    sample_key: str = "SCoPE_Sample_"

    @staticmethod
    def _validate_compressor_names(compressor_names):
        invalid_compressors = [
            c for c in compressor_names if c not in _compressor_indexes
        ]
        if invalid_compressors:
            raise ValueError(
                f"Invalid compressor(s): {', '.join(invalid_compressors)}. "
                f"Valid options are: {', '.join(_compressor_indexes.keys())}"
            )

    @staticmethod
    def _validate_metric_names(compression_metric_names):
        invalid_metrics = [
            m for m in compression_metric_names if m not in _dissimilarity_indexes
        ]
        if invalid_metrics:
            raise ValueError(
                f"Invalid compression metric(s): {', '.join(invalid_metrics)}. "
                f"Valid options are: {', '.join(_dissimilarity_indexes)}"
            )

    @staticmethod
    def _validate_join_str_value(join_string):
        if not isinstance(join_string, str):
            raise TypeError(
                f"Invalid join string: {join_string}. join_string must be a string object."
            )

    def _validate_args(self, compressor_names, compression_metric_names, join_string):
        self._validate_compressor_names(compressor_names)
        self._validate_metric_names(compression_metric_names)
        self._validate_join_str_value(join_string)

    def __init__(
        self,
        compressor_names: str | list[str] = "gzip",
        dissimilarity_metric_names: str | list[str] = "ncd",
        join_string: str = " ",
    ):
        if compressor_names == "all":
            compressor_names = list(_compressor_indexes.keys())
        if dissimilarity_metric_names == "all":
            dissimilarity_metric_names = list(_dissimilarity_indexes.keys())

        if isinstance(compressor_names, str):
            compressor_names = [compressor_names]

        if isinstance(dissimilarity_metric_names, str):
            dissimilarity_metric_names = [dissimilarity_metric_names]

        self._validate_args(compressor_names, dissimilarity_metric_names, join_string)

        self.dissimilarity_metric_names = set(sorted(dissimilarity_metric_names))
        self.compressor_names = set(sorted(compressor_names))
        self.join_string = join_string

        self._total_compressors = len(_compressor_indexes)
        self._total_metrics = len(_dissimilarity_indexes)

        self._n_compressors = len(self.compressor_names)
        self._n_metrics = len(self.dissimilarity_metric_names)

        self._index_compressors: list = [
            _compressor_indexes[c] for c in self.compressor_names
        ]
        self._index_metrics: list = [
            _dissimilarity_indexes[m] for m in self.dissimilarity_metric_names
        ]

    base_key: str = "SCoPE_Base"

    @abstractmethod
    def _compute_base(self, query: str) -> np.ndarray:
        raise NotImplementedError()

    @abstractmethod
    def _compute_sigma(self, support: list[str]) -> np.ndarray:
        raise NotImplementedError()

    @abstractmethod
    def _compute_one(
        self, query: str, support: list[str], base: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError()

    def _compute_matrix(
        self,
        query: str,
        supports: dict[int | str, list[str]],
    ) -> dict[str, Any]:
        start_ = time.perf_counter()

        _output: dict[str, Any] = {}

        base: np.ndarray = self._compute_base(query=query)
        _output[self.base_key] = base

        for k, v in supports.items():
            _output[f"{self.cluster_key}{k}"] = {
                "dm": self._compute_one(query=query, support=v, base=base),
                "sigma": self._compute_sigma(support=v),
            }

        end_ = time.perf_counter()

        output_time = end_ - start_
        _output["DM_Time"] = output_time
        return _output

    def __call__(
        self,
        queries: list[str] | str,
        supports: list[dict[int | str, list[str]]] | dict[int | str, list[str]],
    ) -> list[dict[str, Any]]:

        if not isinstance(queries, (list, str)):
            raise TypeError(
                f"'queries' must be a string or list of strings. "
                f"Got {type(queries)} instead."
            )

        if not isinstance(supports, (list, dict)):
            raise TypeError("'supports' must be a dictionary or list of dictionaries. ")

        if isinstance(queries, str):
            queries = [queries]

        if isinstance(supports, dict):
            supports = [supports]

        if len(queries) != len(supports):
            raise ValueError(
                f"'samples' and 'kw_samples' must have the same length "
                f"(got {len(queries)} and {len(supports)})."
            )

        result = [
            self._compute_matrix(query, support)
            for query, support in zip(queries, supports)
        ]

        return result

    def to_dict(self):
        return {
            k: v
            for k, v in self.__dict__.items()
            if not callable(v) and not k.startswith("_")
        }


class DissimilarityMatrixV1(DissimilarityMatrixBase):
    def __init__(
        self,
        compressor_names: str | list[str] = "gzip",
        dissimilarity_metric_names: str | list[str] = "ncd",
        join_string: str = " ",
    ):
        super().__init__(
            compressor_names=compressor_names,
            dissimilarity_metric_names=dissimilarity_metric_names,
            join_string=join_string,
        )

    def _score(self, x1: str, x2: str, compressor: str, metric: str) -> float:
        c_x1: float = _compute_compression_size(x1, compressor)
        c_x2: float = _compute_compression_size(x2, compressor)
        c_x1x2: float = min(
            _compute_compression_size(f"{x1}{self.join_string}{x2}", compressor),
            _compute_compression_size(f"{x2}{self.join_string}{x1}", compressor),
        )
        return _dissimilarity_fns[metric](c_x1=c_x1, c_x2=c_x2, c_x1x2=c_x1x2)

    def _compute_base(self, query: str) -> np.ndarray:

        _output: np.ndarray = np.full(
            shape=(self._total_compressors, self._total_metrics, 1),
            fill_value=np.nan,
        )

        for compressor in self.compressor_names:
            c_i: int = _compressor_indexes[compressor]

            for metric in self.dissimilarity_metric_names:
                m_i = _dissimilarity_indexes[metric]
                _output[c_i, m_i, 0] = self._score(query, query, compressor, metric)

        result = _output[~np.isnan(_output)]

        return result.reshape(self._n_compressors, self._n_metrics, 1)

    def _compute_sigma(self, support: list[str]) -> np.ndarray:

        pairs = list(combinations(support, 2))

        if not pairs:
            return np.full((self._n_compressors, self._n_metrics, 1), np.nan)

        _output: np.ndarray = np.full(
            shape=(self._total_compressors, self._total_metrics, len(pairs)),
            fill_value=np.nan,
        )

        for pi, (s_i, s_j) in enumerate(pairs):
            for compressor in self.compressor_names:
                c_i: int = _compressor_indexes[compressor]

                for metric in self.dissimilarity_metric_names:
                    m_i = _dissimilarity_indexes[metric]
                    _output[c_i, m_i, pi] = self._score(s_i, s_j, compressor, metric)

        result = _output[~np.isnan(_output)].reshape(
            self._n_compressors, self._n_metrics, len(pairs)
        )

        return result.mean(axis=-1, keepdims=True)

    def _compute_one(
        self, query: str, support: list[str], base: np.ndarray
    ) -> np.ndarray:

        support = sorted(support, key=len, reverse=True)

        _output: np.ndarray = np.full(
            shape=(self._total_compressors, self._total_metrics, len(support) + 1),
            fill_value=np.nan,
        )

        for si, x1 in enumerate(support):
            for compressor in self.compressor_names:
                c_i: int = _compressor_indexes[compressor]

                for metric in self.dissimilarity_metric_names:
                    m_i = _dissimilarity_indexes[metric]
                    _output[c_i, m_i, si] = self._score(x1, query, compressor, metric)
        nan_mask_matrix = ~np.isnan(_output)

        result = _output[nan_mask_matrix]

        result_matrix = result.reshape(
            self._n_compressors, self._n_metrics, len(support)
        )

        return result_matrix
