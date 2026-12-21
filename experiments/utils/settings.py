import os
import tomllib


class ExperimentSettings:
    def __init__(self, cfg):
        self.study_name: str = cfg["study_name"]
        self.sample_sizes: list[int] = cfg["sample_sizes"]
        self.random_seed: int = cfg["random_seed"]


class OptimizationSettings:
    def __init__(self, cfg):
        self.metric: str = cfg["metric"]
        self.n_splits: int = cfg["n_splits"]


class SplitSettings:
    """How the dataset is partitioned into reference / search / test.

    type: "scaffold" (Bemis-Murcko, recommended for BACE and BBBP) or
          "random" (stratified, recommended for ClinTox).
    fractions: (reference, search, test); the reference partition is the pool
          every support set is drawn from.
    """

    def __init__(self, cfg):
        self.type: str = cfg.get("type", "scaffold")
        self.fractions: tuple[float, float, float] = tuple(
            cfg.get("fractions", [0.8, 0.1, 0.1])
        )
        # scaffold only: class-stratified family assignment (see splits.py)
        self.balanced: bool = cfg.get("balanced", True)


class DatasetSettings:
    def __init__(self, cfg):
        self.dataset_name: str = cfg["dataset_name"]
        self.smiles_column: str = cfg["smiles_column"]
        self.label_column: list[str] | str = cfg["label_column"]
        self.min_length: int = cfg["min_length"]


class GetSettings:
    def __init__(self, settings_file: str):
        with open(settings_file, "rb") as f:
            config = tomllib.load(f)

        self.experiment = ExperimentSettings(config["experiment"])
        self.dataset = DatasetSettings(config["dataset"])
        self.optimization = OptimizationSettings(config["optimization"])
        self.split = SplitSettings(config.get("split", {}))

        results_path = os.path.join(
            config["paths"]["results_path"],
            f"{self.experiment.study_name}_{self.split.type}",
        )
        self.results_path = results_path
        self.plots_path = os.path.join(results_path, "plots")
        self.optimization_path = os.path.join(results_path, "search_results")

        for path in [results_path, self.plots_path, self.optimization_path]:
            os.makedirs(path, exist_ok=True)
