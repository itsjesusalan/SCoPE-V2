"""
SCoPE
Dataset partitioning: random and Bemis-Murcko scaffold splits.

The pipeline needs three disjoint partitions:

    reference  the pool every support set is drawn from (the analogue of a
               training set: it is the only labelled data the predictor uses)
    search     queries used for hyper-parameter selection
    test       queries used once, for the reported results

Queries never draw supports from their own partition, so the scaffold split
below separates what the predictor actually compares: a test molecule and the
support molecules it is scored against.
"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

_SPLIT_TYPES = ("random", "scaffold")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str | None:
    """Bemis-Murcko scaffold of a SMILES string, or None if RDKit cannot parse it."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "RDKit is required for the scaffold split. "
            "Install it with: uv sync --group experiments"
        ) from exc

    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol, includeChirality=include_chirality
    )


def _scaffold_groups(
    smiles: list[str], scaffold_fn=murcko_scaffold
) -> tuple[list[list[int]], int]:
    """Index groups sharing a scaffold, largest first. Unparsable molecules form
    singleton groups so that they are never silently dropped."""
    groups: dict[str, list[int]] = defaultdict(list)
    n_unparsed = 0

    for i, smi in enumerate(smiles):
        key = scaffold_fn(smi)
        if key is None:
            n_unparsed += 1
            key = f"__unparsed__{i}"
        groups[key].append(i)

    ordered = sorted(groups.values(), key=lambda idx: (-len(idx), idx[0]))

    return ordered, n_unparsed


def _fill(
    groups: list[list[int]], n: int, fractions: tuple[float, float, float]
) -> list[list[int]]:
    """Assign whole scaffold groups to the three partitions, largest group
    first, following the MoleculeNet/DeepChem convention: fill the reference
    pool, then the search split, then the test split.

    Groups are never split, so a partition overshoots its target rather than
    separating two molecules that share a scaffold.
    """
    ref_cutoff = fractions[0] * n
    search_cutoff = (fractions[0] + fractions[1]) * n

    reference: list[int] = []
    search: list[int] = []
    test: list[int] = []

    for group in groups:
        if len(reference) + len(group) > ref_cutoff:
            if len(reference) + len(search) + len(group) > search_cutoff:
                test.extend(group)
            else:
                search.extend(group)
        else:
            reference.extend(group)

    return [reference, search, test]


def scaffold_split(
    dataframe: pd.DataFrame,
    smiles_column: str,
    fractions: tuple[float, float, float],
    scaffold_fn=murcko_scaffold,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic Bemis-Murcko scaffold split: no scaffold appears in more
    than one partition, and the largest scaffold families go to the reference
    pool."""
    smiles = dataframe[smiles_column].tolist()
    groups, n_unparsed = _scaffold_groups(smiles, scaffold_fn=scaffold_fn)

    n = len(smiles)
    buckets = _fill(groups, n, fractions)

    if n_unparsed:
        print(
            f"Scaffold split: {n_unparsed} SMILES could not be parsed by RDKit "
            f"and were treated as singleton scaffolds."
        )
    print(f"Scaffold split: {len(groups)} distinct scaffolds over {n} molecules.")

    return tuple(
        dataframe.iloc[sorted(idx)].reset_index(drop=True) for idx in buckets
    )  # type: ignore[return-value]


def random_split(
    dataframe: pd.DataFrame,
    target_column: str,
    fractions: tuple[float, float, float],
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified random split into reference, search and test partitions."""
    from sklearn.model_selection import train_test_split

    f_ref, f_search, f_test = fractions

    reference, rest = train_test_split(
        dataframe,
        test_size=f_search + f_test,
        random_state=random_seed,
        stratify=dataframe[target_column],
    )
    search, test = train_test_split(
        rest,
        test_size=f_test / (f_search + f_test),
        random_state=random_seed,
        stratify=rest[target_column],
    )

    return (
        reference.reset_index(drop=True),
        search.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def make_splits(
    dataframe: pd.DataFrame,
    smiles_column: str,
    target_column: str,
    split_type: str = "scaffold",
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    random_seed: int = 42,
    scaffold_fn=murcko_scaffold,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition into (reference, search, test) and report the class balance."""
    if split_type not in _SPLIT_TYPES:
        raise ValueError(
            f"Unknown split type '{split_type}'. Options are: {_SPLIT_TYPES}"
        )

    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}.")

    if split_type == "scaffold":
        parts = scaffold_split(
            dataframe, smiles_column, fractions, scaffold_fn=scaffold_fn
        )
    else:
        parts = random_split(dataframe, target_column, fractions, random_seed)

    print(f"\nPartitions ({split_type} split)")
    for name, part in zip(("reference", "search", "test"), parts):
        counts = Counter(part[target_column])
        total = len(part)
        balance = {int(k): f"{v} ({100 * v / total:.1f}%)" for k, v in sorted(counts.items())}
        print(f"  {name:10s} n={total:5d}  {balance}")

    return parts
