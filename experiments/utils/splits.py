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


def _assign_deterministic(
    groups: list[list[int]], n: int, fractions: tuple[float, float, float]
) -> list[list[int]]:
    """MoleculeNet/DeepChem assignment: largest family first, fill the
    reference pool, then the search split, then the test split.

    Groups are never split, so a partition overshoots its target rather than
    separating two molecules that share a scaffold. The first families that no
    longer fit the reference pool go straight to the test split, and because
    large scaffold families tend to share a label, that split can end up
    with very few, or no, molecules of the minority class.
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


def _assign_stratified(
    groups: list[list[int]],
    targets: np.ndarray,
    n: int,
    fractions: tuple[float, float, float],
) -> list[list[int]]:
    """Scaffold assignment that also tracks the class distribution.

    Each scaffold family is placed whole, largest first, into the partition
    whose per-class counts are left closest to their targets. No scaffold is
    ever shared between partitions, so the split is as strict as the
    deterministic one; what changes is that the minority class is distributed
    across the three partitions instead of landing wherever the size-only
    ordering happens to send it.
    """
    classes = np.unique(targets)
    totals = {c: int(np.sum(targets == c)) for c in classes}

    goals = [{c: max(f * totals[c], 1e-9) for c in classes} for f in fractions]
    counts = [{c: 0 for c in classes} for _ in fractions]
    buckets: list[list[int]] = [[] for _ in fractions]

    for group in groups:
        grp = {c: int(np.sum(targets[group] == c)) for c in classes}

        # place the family where its members are proportionally most needed
        scores = []
        for i in range(len(fractions)):
            need = sum(
                grp[c] * max(0.0, 1.0 - counts[i][c] / goals[i][c]) for c in classes
            )
            scores.append(need)

        best = int(np.argmax(scores))
        buckets[best].extend(group)
        for c in classes:
            counts[best][c] += grp[c]

    return buckets


def _repair_missing_classes(
    buckets: list[list[int]],
    group_of: dict[int, int],
    groups: list[list[int]],
    targets: np.ndarray,
) -> list[list[int]]:
    """Last resort: if a partition ended up without a class, move one whole
    scaffold family that contains it from the partition holding the most.

    Families are still never split, so the scaffold guarantee holds; the size
    targets move by one family.
    """
    classes = np.unique(targets)

    for i, bucket in enumerate(buckets):
        for c in classes:
            if np.any(targets[bucket] == c):
                continue

            donors = [
                (j, b) for j, b in enumerate(buckets)
                if j != i and int(np.sum(targets[b] == c)) > 1
            ]
            if not donors:
                continue
            j, donor = max(donors, key=lambda jb: int(np.sum(targets[jb[1]] == c)))

            candidates = {
                group_of[idx] for idx in donor if targets[idx] == c
            }
            # the smallest family carrying the class disturbs the sizes least
            g = min(candidates, key=lambda k: len(groups[k]))
            moved = groups[g]

            buckets[j] = [idx for idx in buckets[j] if idx not in set(moved)]
            buckets[i] = buckets[i] + list(moved)
            print(
                f"  repair: moved scaffold family of {len(moved)} molecule(s) "
                f"carrying class {int(c)} into partition {i}."
            )

    return buckets


def scaffold_split(
    dataframe: pd.DataFrame,
    smiles_column: str,
    fractions: tuple[float, float, float],
    target_column: str = "target",
    scaffold_fn=murcko_scaffold,
    balanced: bool = True,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bemis-Murcko scaffold split: no scaffold appears in more than one
    partition, and the largest scaffold families go to the reference pool."""
    smiles = dataframe[smiles_column].tolist()
    groups, n_unparsed = _scaffold_groups(smiles, scaffold_fn=scaffold_fn)

    n = len(smiles)
    if balanced:
        buckets = _assign_stratified(
            groups, dataframe[target_column].to_numpy(), n, fractions
        )
    else:
        buckets = _assign_deterministic(groups, n, fractions)

    group_of = {idx: gi for gi, grp in enumerate(groups) for idx in grp}
    buckets = _repair_missing_classes(
        buckets, group_of, groups, dataframe[target_column].to_numpy()
    )

    if n_unparsed:
        print(
            f"Scaffold split: {n_unparsed} SMILES could not be parsed by RDKit "
            f"and were treated as singleton scaffolds."
        )
    print(
        f"Scaffold split ({'class-stratified' if balanced else 'deterministic'}): "
        f"{len(groups)} distinct scaffolds over {n} molecules."
    )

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
    balanced: bool = True,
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
            dataframe,
            smiles_column,
            fractions,
            target_column=target_column,
            scaffold_fn=scaffold_fn,
            balanced=balanced,
            random_seed=random_seed,
        )
    else:
        parts = random_split(dataframe, target_column, fractions, random_seed)

    print(f"\nPartitions ({split_type} split)")
    for name, part in zip(("reference", "search", "test"), parts):
        counts = Counter(part[target_column])
        total = len(part)
        balance = {int(k): f"{v} ({100 * v / total:.1f}%)" for k, v in sorted(counts.items())}
        print(f"  {name:10s} n={total:5d}  {balance}")

    _check_partitions(parts, dataframe[target_column], split_type)

    return parts


def _check_partitions(parts, all_targets, split_type: str) -> None:
    """A partition missing a class makes AUC-ROC undefined and MCC zero, so it
    is reported as an error rather than silently producing nan metrics."""
    expected = set(np.unique(all_targets))

    for name, part in zip(("reference", "search", "test"), parts):
        present = set(np.unique(part.iloc[:, part.columns.get_loc("target")]))
        missing = expected - present
        if missing:
            raise ValueError(
                f"The '{name}' partition of the {split_type} split contains no "
                f"molecule of class(es) {sorted(missing)}. AUC-ROC would be "
                f"undefined. Try balanced=True (the default for the scaffold "
                f"split), a different seed, or larger query fractions."
            )
        if len(part) < 2:
            raise ValueError(f"The '{name}' partition has {len(part)} molecules.")
