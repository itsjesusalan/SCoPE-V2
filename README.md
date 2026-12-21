# SCoPE (Support Compression-based Prediction Engine)

**Authors:** Jesus Alan Hernandez Galvan, Abimael Guzman Pando

SCoPE is a Python library and experimentation toolkit for classifying sequences (text, SMILES strings, etc.) with **compression-based dissimilarity metrics** such as NCD, CDM and CLM, computed with standard compressors (gzip, bz2, zlib, lzma). **It is a training-free model**: there are no learned weights. To classify a query, SCoPE compares it against a small labeled *support set* for each class and lets many compressor/metric "predictors" vote for the class the query is closest to.

## 🧠 How does the prediction work?

A prediction takes two inputs:

- a **query** (the sequence to classify), and
- a **support set**: a dictionary mapping each class label to a list of example sequences, e.g. `{0: [...], 1: [...]}`.

The pipeline has three stages: build the dissimilarity matrix, normalize it into scores, and vote.

```mermaid
flowchart TD
    classDef input fill:#f9f9f9,stroke:#333,stroke-width:2px,color:#000;
    classDef process fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef metric fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000;
    classDef decision fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;
    classDef output fill:#fce4ec,stroke:#c2185b,stroke-width:3px,color:#000;

    In([Query + Support set per class]):::input

    subgraph Compression["1. Dissimilarity Matrix"]
        Base["Base: query vs. itself<br/>d(q, q)"]:::process
        DM["Per class: query vs. each support<br/>d(s_i, q)"]:::process
        Comp["For every compressor × metric<br/>(gzip, bz2, zlib, lzma) × (NCD, CDM, CLM)"]:::process
    end

    subgraph Scoring["2. Normalized Scores"]
        Score["score = | (d(s_i, q) − d(q, q)) / (1 − d(q, q)) |"]:::metric
        Pred["One predictor per<br/>compressor × metric × support sample"]:::metric
    end

    subgraph Voting["3. Ensemble Voting"]
        Vote["Each predictor votes for the class<br/>with the lowest score (ties split)"]:::decision
        Tie["Tie between classes?<br/>Break it with inverse-score weights"]:::decision
    end

    Out(((Predicted class + votes))):::output

    In --> Base
    In --> DM
    DM -.-> Comp
    Base -.-> Comp
    Base --> Score
    DM --> Score
    Score --> Pred
    Pred --> Vote
    Vote --> Tie
    Tie --> Out
```

### 1. Dissimilarity Matrix

<p align="center">
  <img src="assets/diagrams/dissimilarity_matrix.svg" alt="Construction of the dissimilarity matrix: the base d(q, q) is computed once, then for each class k and each support sample x_i, the query q and x_i are compressed separately and concatenated with every compressor, every metric is computed, and the result fills one tensor D_k of shape |C| × |M| × |S_k| per class" width="100%">
</p>

*(a) The query and the support set of each class. (b) The base compares the query with itself, `d(q, q)`; then, for every class and every support sample, each compressor × metric pair produces one dissimilarity. (c) The result is the base `B` of shape `(n_compressors, n_metrics)` plus one tensor per class with shape `(n_compressors, n_metrics, n_supports)`.*

`DissimilarityMatrix` measures how much information two sequences share by comparing their compressed sizes. For two sequences `x1`, `x2` and a compressor `C`:

- `C(x1)`, `C(x2)` are the compressed sizes of each sequence.
- `C(x1x2)` is the compressed size of the concatenation, joined by `join_string` (a space by default). Both orders are tried and the smaller size is kept, so the score is symmetric.

These sizes feed one of three dissimilarity metrics:

| Metric | Formula |
|---|---|
| **NCD** (Normalized Compression Distance) | `(C(x1x2) − min(C(x1), C(x2))) / max(C(x1), C(x2))` |
| **CDM** (Compression-based Dissimilarity Measure) | `C(x1x2) / (C(x1) + C(x2))` |
| **CLM** | `2 − 1 / CDM` |

For each query, the matrix contains:

- **Base** (`SCoPE_Base`): the dissimilarity of the query with itself, `d(q, q)`, for every compressor/metric pair. It captures the compressor's own overhead on that particular query and is used as a reference point.
- **One block per class** (`SCoPE_Cluster_<label>`):
  - `dm`: an array of shape `(n_compressors, n_metrics, n_supports)` with the dissimilarity between the query and each support sample of that class (supports are ordered from longest to shortest).
  - `sigma`: the mean pairwise dissimilarity *within* the support set of that class (intra-class spread). It is computed and returned for analysis.

Compressed sizes are cached, so sequences that are reused across queries and supports are only compressed once.

### 2. Normalized Scores

<p align="center">
  <img src="assets/diagrams/predictor.svg" alt="Prediction: each class tensor is normalised against the base d(q, q), every compressor × metric × support position becomes a predictor that votes for its lowest-score class, and the class with most votes is predicted" width="100%">
</p>

*(a) The base `d(q, q)` and the per-class tensors from step 1. (b) Each entry is normalized against the base; every compressor × metric × support position is a predictor that votes for the class with the lowest score. (c) Votes are counted per class; ties are broken with inverse-score weights. The numbers in this figure are illustrative.*

The raw dissimilarities are rescaled against the query's own base value, so that `0` means "as similar to the query as the query is to itself":

```
score = | (d(s_i, q) − d(q, q)) / (1 − d(q, q)) |
```

Every combination of **compressor × metric × support position** acts as an independent predictor. With 2 compressors, 2 metrics and 10 supports per class, there are 40 predictors, each producing one score per class.

### 3. Ensemble Voting

- Each predictor votes for the class with the **lowest score**. If several classes tie for that predictor, the vote is split equally among them.
- The class with the most votes is the prediction. `votes_percent` reports each class's share of the votes.
- If two or more classes tie on votes, the tie is broken with **inverse-score weights**: for each predictor, the scores are inverted and normalized into a distribution over classes, then averaged across predictors. The tied class with the highest average weight wins, and `votes_percent` reports those weights instead.

The result is a `ScOPEPrediction` object with:

| Field | Description |
|---|---|
| `predicted_class` | The winning class label |
| `scores` | Per-class list of normalized scores, one per predictor |
| `votes` | Per-class vote count (can be fractional due to ties) |
| `votes_percent` | Per-class vote share, usable as a probability-like score (e.g. for AUC-ROC) |
| `dissimilarity_matrix` | The full matrix described above |
| `comxdis` | Labels of the compressor/metric combinations, e.g. `"gzip \| ncd"` |

## 🧪 Experiments

The `experiments/` folder reproduces the evaluation on three MoleculeNet datasets loaded through DeepChem: **ClinTox** (`CT_TOX`), **BACE** (`Class`) and **BBBP** (`p_np`). Each dataset is configured in `experiments/settings/<dataset>.toml`.

### Protocol

1. **Data preparation.** SMILES strings shorter than 30 characters are discarded and duplicates are removed.
2. **Split.** The data is partitioned into three disjoint sets, configured per dataset in `[split]`:
   - **reference** (default 80%) — the pool every support set is drawn from. It is the only labelled data the predictor uses at inference.
   - **search** (10%) — queries used for the parameter search.
   - **test** (10%) — queries used once, for the reported results.

   A query never draws supports from its own partition, so a test molecule and the support molecules it is scored against always come from different partitions. The split is **scaffold** (Bemis–Murcko) for BACE and BBBP, and **stratified random** for ClinTox, following the MoleculeNet recommendation for each dataset.

   The scaffold split places each scaffold family whole, so no scaffold is ever shared between partitions. By default it is *class-stratified*: each family goes to the partition where its molecules are proportionally most needed, which keeps the minority class present in all three partitions. Set `balanced = false` for the plain DeepChem ordering (largest family first, reference pool first); on an imbalanced dataset that ordering can leave the test split without a single minority-class molecule, which makes AUC-ROC undefined. Either way the run aborts with an explicit error rather than reporting `nan`. Set `type = "random"` or `type = "scaffold"` in the dataset's TOML to run either; results are written to `results/<dataset>_<split type>/`.
3. **Support sizes.** Experiments are run with fixed support sizes of **3, 5, 8, 10, 15, 17 and 20** samples per class, plus a **variable** setting in which each query gets a support size between 3 and 20.
4. **Parameter search.** A grid search runs over every non-empty subset of compressors `{bz2, zlib, gzip}` and every non-empty subset of metrics `{ncd, cdm, clm}` (7 × 7 = 49 configurations). Each configuration is scored on the search split, its standard error is estimated with a 5-group stratified jackknife, and configurations are ranked by `score − SE` to favor configurations that are both strong and stable.
5. **Test.** The best configuration is evaluated once on the test set, reporting AUC-ROC, macro F1, balanced accuracy, MCC and confusion matrices.

### Running

```bash
uv sync --group experiments
cd experiments

uv run python experiments.py   # search + test for every dataset and support size
uv run python aggregate.py     # merge all reports into results/consolidated_experiments.json
uv run python analysis.py      # cross-experiment plots in results/plots_analisis/<dataset>/
```

Results are written to `experiments/results/<dataset>/`: search and evaluation reports go in `search_results/<support size>/`, and per-experiment plots in `plots/<support size>/`.

## 🛠️ Project Structure

```
src/scope/
├── compression/
│   ├── compressors/     # gzip, bz2, zlib and lzma wrappers
│   ├── matrix.py        # DissimilarityMatrix (base, per-class dm and sigma)
│   └── metrics.py       # NCD, CDM and CLM
├── model.py             # Abstract SCoPE model (matrix → prediction)
├── scope.py             # SCoPEPredictor: normalized scores + ensemble voting
├── prediction.py        # Prediction / ScOPEPrediction dataclasses
└── sampling.py          # SampleGenerator for building support sets

experiments/
├── settings/            # Per-dataset TOML configuration (bace, bbbp, clintox)
├── utils/               # Dataset loading, grid search, evaluation, plots
├── experiments.py       # Search + test pipeline
├── aggregate.py         # Consolidates all reports into one JSON
└── analysis.py          # Cross-experiment analysis plots
```

## 📊 Results

For every dataset, the best support size was selected on the search set (MCC − SE ranking), not on the test set. **k = 20 samples per class** was the best choice for all three datasets.

| Dataset | Best k | Compressors | Metrics | Test AUC-ROC | Test MCC | Test F1 | Balanced Acc. |
|---|---|---|---|---|---|---|---|
| ClinTox | 20 | bz2 | NCD, CDM, CLM | **0.965** | 0.552 | 0.740 | 0.895 |
| BBBP | 20 | gzip | CDM | **0.825** | 0.492 | 0.746 | 0.741 |
| BACE | 20 | gzip | NCD | **0.638** | 0.202 | 0.588 | 0.599 |

### ClinTox

![ClinTox test performance](assets/clintox_final_test_evaluation.png)

### BBBP

![BBBP test performance](assets/bbbp_final_test_evaluation.png)

### BACE

![BACE test performance](assets/bace_final_test_evaluation.png)


## 🔍 Example: how a single prediction is made

The figure below shows one ClinTox test molecule (true class 0) classified with `bz2 | cdm` and 8 support samples per class, which gives 8 predictors.

- **(a)** For each predictor, the adjusted dissimilarity score of the query against each class. The filled dot is the class that predictor votes for: the one with the lowest score.
- **(b)** The final vote count. Seven of the eight predictors vote for class 0, so SCoPE predicts **class 0** with 88% of the votes.

![Prediction example](assets/example_prediction.png)
