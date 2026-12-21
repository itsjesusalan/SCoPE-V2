from collections import Counter

import deepchem as dc
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from scope import SampleGenerator

from .smiles import standardize_dataset
from .splits import make_splits

MOLNET_LOADERS = {
    "bbbp": dc.molnet.load_bbbp,
    "bace": dc.molnet.load_bace_classification,
    "clintox": dc.molnet.load_clintox,
}


def validate_dataset(xs: list, kws: list, name: str, pool: set[str] | None = None):
    print(f"\nValidating {name} dataset...")
    assert len(xs) == len(set(xs)), f"{name}: queries duplicated"
    for x, kw in zip(xs, kws):
        for supports in kw.values():
            assert x not in supports, f"{name}: query is in support values"
            if pool is not None:
                assert set(supports) <= pool, (
                    f"{name}: supports drawn from outside the reference pool"
                )
    if pool is not None:
        assert not (set(xs) & pool), f"{name}: queries overlap the reference pool"
    print(f"{name} dataset is valid.")


def load_dataset(
    dataset_name: str,
    smiles_column: str,
    label_columns: str | list[str],
    min_length: int = 1,
    split_type: str = "scaffold",
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    random_seed: int = 42,
    balanced: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load a MoleculeNet dataset and partition it into (reference, search, test).

    ``reference`` is the pool every support set is drawn from; ``search`` and
    ``test`` only ever provide queries.
    """

    if dataset_name.lower() not in MOLNET_LOADERS:
        raise ValueError(
            f"Dataset '{dataset_name}' no soportado. Opciones: {list(MOLNET_LOADERS)}"
        )

    tasks, datasets, _ = MOLNET_LOADERS[dataset_name.lower()](
        featurizer=dc.feat.DummyFeaturizer(),
        splitter=None,
        transformers=[],
    )
    ds = datasets[0]
    data = pd.DataFrame({smiles_column: ds.ids})
    for i, task in enumerate(tasks):
        data[task] = ds.y[:, i].astype(int)

    data["smiles_std"] = data[smiles_column].apply(standardize_dataset)

    label_columns = [label_columns] if isinstance(label_columns, str) else label_columns
    cols_to_drop = set(data.columns) - {"smiles_std"}

    filtered_dataset = (
        data.dropna(subset=["smiles_std"])
        .loc[lambda df: df["smiles_std"].str.len() >= min_length]
        .drop_duplicates(subset=["smiles_std"], keep="first")
        .reset_index(drop=True)
    )

    filtered_dataset["target"] = filtered_dataset.groupby(
        label_columns, sort=False
    ).ngroup()

    label_map = (
        filtered_dataset.drop_duplicates("target")
        .set_index("target")[label_columns]
        .to_dict(orient="index")
    )

    filtered_dataset = filtered_dataset.drop(columns=cols_to_drop)

    print("\nDataset Summary")
    print("\nLabel Mapping Reference:")
    for target_id, original_vals in label_map.items():
        print(f"ID {target_id} -> {original_vals}")
    print(f"Molecules after filtering: {len(filtered_dataset)}")

    reference, search, test = make_splits(
        dataframe=filtered_dataset,
        smiles_column="smiles_std",
        target_column="target",
        split_type=split_type,
        fractions=fractions,
        random_seed=random_seed,
        balanced=balanced,
    )

    return reference, search, test


def build_dataset_by_sample(
    dataframe: pd.DataFrame,
    sample_sizes: list,
    random_seed: int = 42,
    pool: pd.DataFrame | None = None,
) -> tuple[dict, dict, dict]:

    x_, y_ = dataframe["smiles_std"].values, dataframe["target"].values
    pool_x = pool["smiles_std"].values if pool is not None else None
    pool_y = pool["target"].values if pool is not None else None

    gen = SampleGenerator(
        x=x_, y=y_, seed=random_seed, pool_x=pool_x, pool_y=pool_y
    )

    all_x = {sample: [] for sample in sample_sizes}
    all_y = {sample: [] for sample in sample_sizes}
    all_kw = {sample: [] for sample in sample_sizes}

    for sample in sample_sizes:
        for index, x_i, y_i, kw_i in gen.sampling(num_samples=sample):
            all_x[sample].append(x_i)
            all_y[sample].append(y_i)
            all_kw[sample].append(kw_i)

    pool_set = set(pool_x.tolist()) if pool_x is not None else None
    for s in sample_sizes:
        validate_dataset(
            xs=all_x[s], kws=all_kw[s], name=f"fixed k={s}", pool=pool_set
        )

    print("\nSampling Dataset Summary")
    for s in sample_sizes:
        n_samples = len(all_x[s])
        class_dist = Counter([int(y) for y in all_y[s]])
        print(f"Size {s:2d}: {n_samples:4d} samples | Class Dist: {dict(class_dist)}")

    return all_x, all_y, all_kw


def build_dataset_variable(
    dataframe: pd.DataFrame,
    sample_sizes: list,
    random_seed: int = 42,
    pool: pd.DataFrame | None = None,
) -> tuple[list, list, list]:
    x_, y_ = dataframe["smiles_std"].values, dataframe["target"].values
    pool_x = pool["smiles_std"].values if pool is not None else None
    pool_y = pool["target"].values if pool is not None else None

    all_x, all_y, all_kw = [], [], []
    rng = np.random.default_rng(random_seed)

    n_total = x_.shape[0]
    possible_sizes = np.arange(min(sample_sizes), max(sample_sizes) + 1)

    sampling_sizes = np.tile(
        possible_sizes, int(np.ceil(n_total / len(possible_sizes)))
    )[:n_total]
    rng.shuffle(sampling_sizes)

    generator = SampleGenerator(
        seed=random_seed,
        x=x_,
        y=y_,
        pool_x=pool_x,
        pool_y=pool_y,
    )

    for idx, support_size in enumerate(sampling_sizes):
        generator.sampling(num_samples=int(support_size))
        x_e, y_e, kw = generator[idx]
        all_x.append(x_e)
        all_y.append(y_e)
        all_kw.append(kw)

    indices = rng.permutation(len(all_x))
    all_x = [all_x[i] for i in indices]
    all_y = [all_y[i] for i in indices]
    all_kw = [all_kw[i] for i in indices]

    print("\nVariable Dataset Summary")
    print(f"Total samples: {len(all_x)}")
    print(f"Count per class: {Counter([int(y) for y in all_y])}")
    print(
        f"Sizes distribution: {Counter([len(list(kw.values())[0]) for kw in all_kw])}"
    )

    validate_dataset(
        xs=all_x,
        kws=all_kw,
        name="variable",
        pool=set(pool_x.tolist()) if pool_x is not None else None,
    )

    return all_x, all_y, all_kw
