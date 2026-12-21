"""
SCoPE
Sampling
Jesus Alan Hernandez Galvan
"""

import warnings
from collections.abc import Generator

import numpy as np


class SampleGenerator:
    """Builds one class-balanced support set per query.

    By default supports are drawn from the same array as the queries, with the
    query itself excluded. Passing ``pool_x``/``pool_y`` instead draws every
    support from a separate reference partition, which is what keeps a query
    and the molecules it is scored against in disjoint partitions.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        seed: int = 42,
        pool_x: np.ndarray | None = None,
        pool_y: np.ndarray | None = None,
    ):
        self.seed = seed
        rng = np.random.RandomState(seed)

        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have the same number of samples.")

        if y.ndim > 1:
            y = np.argmax(y, axis=1)

        if (pool_x is None) != (pool_y is None):
            raise ValueError("pool_x and pool_y must be provided together.")

        self.external_pool = pool_x is not None

        if self.external_pool:
            if pool_x.shape[0] != pool_y.shape[0]:  # type: ignore[union-attr]
                raise ValueError("pool_x and pool_y must have the same length.")
            if pool_y.ndim > 1:  # type: ignore[union-attr]
                pool_y = np.argmax(pool_y, axis=1)
        else:
            pool_x, pool_y = x, y

        self._pool_x = pool_x
        self._pool_y = pool_y

        self.unique_classes = np.unique(pool_y)
        self.class_counts = {
            cls: int(np.sum(pool_y == cls)) for cls in self.unique_classes
        }

        missing = set(np.unique(y)) - set(self.unique_classes)
        if missing:
            raise ValueError(
                f"Classes {sorted(missing)} appear among the queries but not in "
                f"the support pool; no support set can be built for them."
            )

        indices_order = np.arange(len(x))
        rng.shuffle(indices_order)

        min_class_size = min(self.class_counts.values())
        # with an external pool the query is not part of it, so nothing is lost
        self._available_samples_per_class = min_class_size - (
            0 if self.external_pool else 1
        )
        self._indices_order = indices_order
        self._x = x
        self._y = y
        self._num_samples = None

    def sampling(
        self, num_samples: int
    ) -> Generator[tuple[int, str, int, dict[int, list[str]]]]:
        if num_samples <= 0:
            raise ValueError("num_samples must be greater than 0.")

        if num_samples > self._available_samples_per_class:
            warnings.warn(
                f"Requested {num_samples} samples, but the smallest class of the "
                f"support pool has only {self._available_samples_per_class} available "
                f"samples. num_samples will be set to {self._available_samples_per_class}.",
                UserWarning,
            )
            num_samples = self._available_samples_per_class

        self._num_samples = num_samples
        return iter(self)

    def __iter__(self) -> Generator[tuple[int, str, int, dict[int, list[str]]]]:
        for index in range(self._x.shape[0]):
            sample_to_predict, expected_label, current_kw_samples = self.__getitem__(
                index
            )
            yield index, sample_to_predict, expected_label, current_kw_samples

    def __getitem__(self, idx: int) -> tuple[str, int, dict[int, list[str]]]:
        if self._x is None or self._y is None:
            raise ValueError("Sampling must be performed before accessing samples.")
        if idx >= len(self._indices_order):
            raise IndexError("Index out of range.")

        pos: int = self._indices_order[idx]

        expected_label: int = int(self._y[pos])
        sample_to_predict: str = self._x[pos]

        local_rng = np.random.RandomState(self.seed + idx)

        current_kw_samples: dict = {int(cls): [] for cls in sorted(self.unique_classes)}
        for cls in sorted(self.unique_classes):
            mask = np.where(self._pool_y == cls)[0]

            if self.external_pool:
                # the query cannot be its own support even if the same string
                # occurs in the reference partition
                mask = mask[self._pool_x[mask] != sample_to_predict]
            else:
                mask = mask[mask != pos]

            if len(mask) < self._num_samples:
                raise ValueError(
                    f"Class {int(cls)} has {len(mask)} usable support candidates, "
                    f"fewer than the {self._num_samples} requested."
                )

            sampled_indices = local_rng.choice(
                mask, size=self._num_samples, replace=False
            )

            current_kw_samples[int(cls)] = sorted(self._pool_x[sampled_indices].tolist())

        return sample_to_predict, expected_label, current_kw_samples

    def __len__(self) -> int:
        return len(self._indices_order)
