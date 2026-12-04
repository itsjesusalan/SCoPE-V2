import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(
    style="whitegrid",
    rc={
        "axes.facecolor": "#FCFCFC",
        "figure.facecolor": "#FFFFFF",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    },
)

DATASET_LABELS = {
    "clintox": "ClinTox",
    "bace": "BACE",
    "bbbp": "BBBP",
}


def pretty_dataset(name: str) -> str:
    return DATASET_LABELS.get(str(name).lower(), str(name).upper())


METRIC_LABELS = {
    "auc_roc": "AUC-ROC",
    "f1": "Macro F1",
    "f1_score": "Macro F1",
    "balanced_accuracy": "Balanced accuracy",
    "mcc": "MCC",
    "fp_rate": "False positive rate",
    "fn_rate": "False negative rate",
}

METRIC_ORDER = ["auc_roc", "balanced_accuracy", "f1_score", "mcc"]

# The search reports name metrics with the keys used by utils/eval.py
# ("f1", "mcc", ...); the evaluation DataFrame renames "f1" to "f1_score".
SEARCH_TO_EVAL_METRIC = {"f1": "f1_score"}


def eval_column(metric: str) -> str:
    return SEARCH_TO_EVAL_METRIC.get(metric, metric)


def native_metric_of(df_search) -> str:
    """Metric used by the grid search (e.g. "mcc"), read from the reports."""
    metrics = df_search["native_metric"].dropna().unique()
    if len(metrics) == 0:
        return "balanced_accuracy"
    if len(metrics) > 1:
        print(f"Warning: mixed search metrics {list(metrics)}; using '{metrics[0]}'.")
    return str(metrics[0])


def auto_ylim(lo: float, hi: float, floor: float = -1.0, ceil: float = 1.0):
    """
    y-limits that zoom into the data. MCC can be negative, so the lower bound
    is clamped at 0 only when the data is non-negative.
    """
    pad = max(0.03, 0.15 * (hi - lo))
    bottom = lo - pad if lo < 0 else max(0.0, lo - pad)
    return (max(floor, bottom), min(ceil, hi + pad))


SAMPLE_ORDER: list[str] = []
SAMPLE_POS: dict[str, float] = {}
SAMPLE_FIXED: list[str] = []
SAMPLE_SPECIAL: list[str] = []
GAP = 1.6


def set_sample_order(*dfs):
    global SAMPLE_ORDER, SAMPLE_POS, SAMPLE_FIXED, SAMPLE_SPECIAL
    vals = set()
    for d in dfs:
        if not d.empty:
            vals |= set(d["samples"].astype(str))
    nums = sorted((v for v in vals if v.isdigit()), key=int)
    others = sorted(v for v in vals if not v.isdigit())

    SAMPLE_FIXED, SAMPLE_SPECIAL = nums, others
    SAMPLE_ORDER = nums + others

    SAMPLE_POS = {s: float(i) for i, s in enumerate(nums)}
    for j, s in enumerate(others):
        SAMPLE_POS[s] = len(nums) - 1 + GAP + j


def _divider_x():
    if not SAMPLE_FIXED or not SAMPLE_SPECIAL:
        return None
    return (SAMPLE_POS[SAMPLE_FIXED[-1]] + SAMPLE_POS[SAMPLE_SPECIAL[0]]) / 2


def set_sample_axis(ax, divider: bool = True):
    ticks = [SAMPLE_POS[s] for s in SAMPLE_ORDER]
    ax.set_xticks(ticks)
    ax.set_xticklabels(SAMPLE_ORDER)
    ax.set_xlim(min(ticks) - 0.5, max(ticks) + 0.5)

    xd = _divider_x()
    if divider and xd is not None:
        ax.axvline(xd, color="0.65", linewidth=1.0, linestyle=(0, (4, 4)), zorder=0)


def split_fixed_special(df):
    is_special = df["samples"].astype(str).isin(SAMPLE_SPECIAL)
    return df[~is_special], df[is_special]


MARKER_CYCLE = ["o", "s", "^", "D"]
LINESTYLE_CYCLE = ["-", (0, (5, 1.5)), (0, (1, 1.2)), (0, (4, 1.2, 1, 1.2))]


def series_styles(labels):
    """Paleta 'flare', marcadores y estilos de línea comunes para todas las figuras."""
    palette = dict(zip(labels, sns.color_palette("flare", max(len(labels), 1))))
    if len(labels) == 1:
        palette = {labels[0]: sns.color_palette("flare", 3)[1]}
    markers = dict(zip(labels, MARKER_CYCLE))
    linestyles = dict(zip(labels, LINESTYLE_CYCLE))
    return palette, markers, linestyles


def draw_dodged_series(
    ax,
    df_long,
    labels,
    dodge: float = 0.09,
    std_col: str | None = None,
):
    """
    Dibuja cada serie de df_long (columnas: x, Value, Metric[, std_col]):
    línea sobre los k numéricos + puntos sueltos para los especiales (p. ej. 'variable').
    Si std_col está presente, añade banda ±std (numéricos) y barras de error (especiales).
    """
    palette, markers, linestyles = series_styles(labels)
    offsets = {
        label: (i - (len(labels) - 1) / 2) * dodge for i, label in enumerate(labels)
    }
    fixed, special = split_fixed_special(df_long)

    for label in labels:
        dx = offsets[label]
        color = palette[label]
        sub = fixed[fixed["Metric"] == label].sort_values("x")
        sp = special[special["Metric"] == label]

        if std_col is not None and not sub.empty:
            ax.fill_between(
                sub["x"] + dx,
                sub["Value"] - sub[std_col],
                sub["Value"] + sub[std_col],
                color=color,
                alpha=0.22,
                linewidth=0,
                zorder=1,
            )
        if std_col is not None and not sp.empty:
            ax.errorbar(
                sp["x"] + dx,
                sp["Value"],
                yerr=sp[std_col],
                fmt="none",
                ecolor=color,
                elinewidth=1.2,
                capsize=3,
                alpha=0.6,
                zorder=2,
            )

        ax.plot(
            sub["x"] + dx,
            sub["Value"],
            marker=markers[label],
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=1.8,
            linestyle=linestyles[label],
            color=color,
            label=label,
            zorder=3,
        )
        ax.plot(
            sp["x"] + dx,
            sp["Value"],
            marker=markers[label],
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linestyle="none",
            color=color,
            zorder=3,
        )


def finish_single_axis_figure(
    fig, ax, title: str, ylabel: str, ylim, out_path: str, legend: bool = True
):
    set_sample_axis(ax)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Support-set size $k$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    if legend:
        handles, lab = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            lab,
            fontsize=9,
            ncol=min(len(lab), 4),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            frameon=False,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _latest_reports(root_dir: str, prefix: str) -> list[Path]:
    """
    Newest "<prefix>_<timestamp>.json" in each folder. Re-running an experiment
    adds a new report next to the old one; keeping only the newest avoids
    duplicated rows (which would also break the pivots below).
    """
    latest: dict[Path, Path] = {}
    for path in Path(root_dir).rglob(f"{prefix}_*.json"):
        current = latest.get(path.parent)
        if current is None or path.name > current.name:
            latest[path.parent] = path
    return sorted(latest.values())


def _dataset_and_samples(path: Path) -> tuple[str, str] | None:
    """<results>/<dataset>/search_results/<samples>/<report>.json -> (dataset, samples)."""
    parts = path.parts
    if "search_results" not in parts:
        return None
    i = parts.index("search_results")
    if i == 0 or i + 1 >= len(parts) - 1:
        return None
    return parts[i - 1], parts[i + 1]  # samples is always a str ("3", "variable")


def parse_all_reports_comprehensive(root_dir):
    search_records = []
    eval_records = []

    for file_path in _latest_reports(root_dir, "search_report"):
        location = _dataset_and_samples(file_path)
        if location is None:
            continue
        dataset, samples = location

        try:
            report = json.loads(file_path.read_text())
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        native_metric = report.get("metric", "balanced_accuracy")

        for trial in report.get("trials", []):
            params = trial.get("params", {})
            compressors = "+".join(sorted(params.get("compressors", [])))
            metrics = "+".join(sorted(params.get("dissimilarity_metrics", [])))

            search_records.append(
                {
                    "dataset": dataset,
                    "samples": samples,
                    "rank": trial.get("rank"),
                    "native_metric": native_metric,
                    "score": trial.get("score"),
                    "std_score": trial.get("std_score"),
                    "se": trial.get("se"),
                    "compressors": compressors,
                    "metrics": metrics,
                }
            )

    for file_path in _latest_reports(root_dir, "evaluation_report"):
        location = _dataset_and_samples(file_path)
        if location is None:
            continue
        dataset, samples = location

        try:
            report = json.loads(file_path.read_text())
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        record = {
            "dataset": dataset,
            "samples": samples,
            "auc_roc": report.get("auc_roc"),
            "f1_score": report.get("f1"),
            "balanced_accuracy": report.get("balanced_accuracy"),
            "mcc": report.get("mcc"),
            "fp_rate": None,
            "fn_rate": None,
        }

        # FP/FN rates are only defined for binary tasks (2x2 confusion matrix).
        cm = report.get("confusion_matrix")
        if cm is not None and len(cm) == 2 and all(len(row) == 2 for row in cm):
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            record["fp_rate"] = fp / (tn + fp) if (tn + fp) > 0 else 0.0
            record["fn_rate"] = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        eval_records.append(record)

    df_search = pd.DataFrame(search_records)
    df_eval = pd.DataFrame(eval_records)
    if not df_search.empty:
        df_search["rank"] = pd.to_numeric(df_search["rank"])
        for col in ["score", "std_score", "se"]:
            df_search[col] = pd.to_numeric(df_search[col], errors="coerce")
    if not df_eval.empty:
        df_eval = df_eval.apply(
            lambda c: (
                pd.to_numeric(c, errors="coerce")
                if c.name not in ("dataset", "samples")
                else c
            )
        )

    return df_search, df_eval


def plot_learning_curve(
    df_search,
    output_dir: str,
    dataset_name: str,
    figsize: tuple = (7.2, 4.6),
    ylim: tuple | str | None = "auto",
):
    best_trials = df_search[df_search["rank"] == 1].copy()
    if best_trials.empty:
        return

    # The search ranks configurations by score - SE (jackknife), so the band
    # shows ±1 SE. Older reports without "se" fall back to std_score.
    if best_trials["se"].notna().any():
        band, band_name = best_trials["se"], "jackknife SE"
    else:
        band, band_name = best_trials["std_score"], "std"
        print(f"[{dataset_name}] Warning: no 'se' in the search reports, using std.")
    band = band.fillna(0)

    if ylim == "auto":
        ylim = auto_ylim(
            float((best_trials["score"] - band).min()),
            float((best_trials["score"] + band).max()),
        )

    metric_key = str(best_trials["native_metric"].iloc[0])
    metric_label = METRIC_LABELS.get(metric_key, metric_key)
    label = f"Best validation {metric_label} (±1 {band_name})"

    best_trials["x"] = best_trials["samples"].astype(str).map(SAMPLE_POS)
    best_trials["Value"] = best_trials["score"]
    best_trials["std"] = band
    best_trials["Metric"] = label

    fig, ax = plt.subplots(figsize=figsize)
    draw_dodged_series(ax, best_trials, [label], dodge=0.0, std_col="std")

    finish_single_axis_figure(
        fig,
        ax,
        title=f"{pretty_dataset(dataset_name)} — parameter-search validation vs support-set size",
        ylabel=f"Validation score ({metric_label})",
        ylim=ylim,
        out_path=os.path.join(output_dir, "validation_learning_curve.png"),
    )


def plot_final_test_metrics(
    df_eval,
    output_dir: str,
    dataset_name: str,
    figsize: tuple = (7.2, 4.6),
    layout: str = "single",
    ylim: tuple | str | None = "auto",
    chance_line: bool = False,
    dodge: float = 0.09,
):
    if df_eval.empty:
        return

    value_vars = [m for m in METRIC_ORDER if m in df_eval.columns]
    df_long = df_eval.melt(
        id_vars=["samples"],
        value_vars=value_vars,
        var_name="metric",
        value_name="Value",
    )
    df_long["x"] = df_long["samples"].astype(str).map(SAMPLE_POS)
    df_long["Metric"] = df_long["metric"].map(METRIC_LABELS)
    df_long = df_long.sort_values("x")

    if ylim == "auto":
        ylim = auto_ylim(float(df_long["Value"].min()), 1.0)

    labels = [METRIC_LABELS[m] for m in value_vars]
    palette, _, _ = series_styles(labels)

    title = f"{pretty_dataset(dataset_name)} — test performance vs support-set size"

    if layout == "single":
        fig, ax = plt.subplots(figsize=figsize)
        draw_dodged_series(ax, df_long, labels, dodge=dodge)

        if chance_line:
            ax.axhline(
                0.5,
                color="0.45",
                linewidth=1.0,
                linestyle=":",
                zorder=0,
                label="Chance (AUC-ROC, bal. acc.)",
            )

        finish_single_axis_figure(
            fig,
            ax,
            title=title,
            ylabel="Test score",
            ylim=ylim,
            out_path=os.path.join(output_dir, "final_test_evaluation.png"),
        )
        return

    ncol = 2
    nrow = -(-len(labels) // ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=figsize, sharex=True, sharey=True, squeeze=False
    )

    for ax, label in zip(axes.flat, labels):
        sub = df_long[df_long["Metric"] == label].sort_values("x")
        fixed, special = split_fixed_special(sub)
        ax.plot(
            fixed["x"],
            fixed["Value"],
            marker="o",
            markersize=5,
            linewidth=2.0,
            color=palette[label],
            zorder=3,
        )
        ax.plot(
            special["x"],
            special["Value"],
            marker="o",
            markersize=6,
            linestyle="none",
            color=palette[label],
            zorder=3,
        )
        set_sample_axis(ax)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(label, fontsize=11)

    for ax in list(axes.flat)[len(labels) :]:
        ax.set_visible(False)

    for ax in axes[-1]:
        ax.set_xlabel("Support-set size $k$", fontsize=11)
    for row in axes:
        row[0].set_ylabel("Test score", fontsize=11)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "final_test_evaluation.png"), dpi=300)
    plt.close(fig)


def plot_validation_vs_test(
    df_search,
    df_eval,
    output_dir: str,
    dataset_name: str,
    target_metric: str | None = None,
    figsize: tuple = (7.2, 4.6),
    ylim: tuple | str | None = "auto",
    dodge: float = 0.09,
):
    if df_search.empty or df_eval.empty:
        return

    # Compare the same metric on both sides: by default, the one the search
    # optimized (e.g. MCC), read from the search reports.
    if target_metric is None:
        target_metric = native_metric_of(df_search)
    if target_metric != native_metric_of(df_search):
        print(
            f"[{dataset_name}] Warning: validation scores are "
            f"{native_metric_of(df_search)}, test scores are {target_metric}."
        )

    test_metric_col = eval_column(target_metric)
    if test_metric_col not in df_eval.columns:
        return

    metric_label = METRIC_LABELS.get(target_metric, target_metric)
    val_label = "Parameter-search validation"
    test_label = "Final test"

    val_best = df_search[df_search["rank"] == 1][["samples", "score"]].rename(
        columns={"score": val_label}
    )
    test_results = df_eval[["samples", test_metric_col]].rename(
        columns={test_metric_col: test_label}
    )

    merged = pd.merge(val_best, test_results, on=["samples"])
    if merged.empty:
        return

    df_long = merged.melt(
        id_vars=["samples"],
        value_vars=[val_label, test_label],
        var_name="Metric",
        value_name="Value",
    )
    df_long["x"] = df_long["samples"].astype(str).map(SAMPLE_POS)
    df_long = df_long.sort_values("x")

    if ylim == "auto":
        ylim = auto_ylim(float(df_long["Value"].min()), float(df_long["Value"].max()))

    fig, ax = plt.subplots(figsize=figsize)
    draw_dodged_series(ax, df_long, [val_label, test_label], dodge=dodge)

    finish_single_axis_figure(
        fig,
        ax,
        title=f"{pretty_dataset(dataset_name)} — generalization gap: validation vs test",
        ylabel=f"Score ({metric_label})",
        ylim=ylim,
        out_path=os.path.join(output_dir, "search_vs_test_gap.png"),
    )


def plot_error_rates_evolution(
    df_eval,
    output_dir: str,
    dataset_name: str,
    figsize: tuple = (7.2, 4.6),
    ylim: tuple | None = (-0.03, 1.0),
    dodge: float = 0.09,
):
    if df_eval.empty:
        return

    value_vars = [
        m for m in ["fp_rate", "fn_rate"] if df_eval.get(m, pd.Series()).notna().any()
    ]
    if not value_vars:
        return
    df_long = df_eval.melt(
        id_vars=["samples"],
        value_vars=value_vars,
        var_name="metric",
        value_name="Value",
    )
    df_long["x"] = df_long["samples"].astype(str).map(SAMPLE_POS)
    df_long["Metric"] = df_long["metric"].map(METRIC_LABELS)
    df_long = df_long.sort_values("x")

    labels = [METRIC_LABELS[m] for m in value_vars]

    fig, ax = plt.subplots(figsize=figsize)
    draw_dodged_series(ax, df_long, labels, dodge=dodge)

    finish_single_axis_figure(
        fig,
        ax,
        title=f"{pretty_dataset(dataset_name)} — test error rates vs support-set size",
        ylabel="Error rate",
        ylim=ylim,
        out_path=os.path.join(output_dir, "test_error_rates.png"),
    )


def plot_stability_scatter(
    df_search, output_dir: str, dataset_name: str, figsize: tuple = (9, 5.5)
):
    viable_df = df_search
    if viable_df.empty:
        return

    # Same uncertainty the search uses for ranking (score - SE).
    y_col = "se" if viable_df["se"].notna().any() else "std_score"
    y_label = "Jackknife standard error (SE)" if y_col == "se" else "Standard deviation"

    metric_key = native_metric_of(viable_df)
    metric_label = METRIC_LABELS.get(metric_key, metric_key)

    local_order = [s for s in SAMPLE_ORDER if s in set(viable_df["samples"])]

    plt.figure(figsize=figsize)
    sns.scatterplot(
        data=viable_df,
        x="score",
        y=y_col,
        hue="samples",
        hue_order=local_order,
        size="samples",
        size_order=local_order,
        palette=sns.color_palette("flare", len(local_order)),
        alpha=0.7,
        sizes=(40, 200),
    )

    plt.title(
        f"[{pretty_dataset(dataset_name)}] Optimizer Stability: Validation Score vs Uncertainty",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel(f"Parameter Search Validation Score ({metric_label})", fontsize=11)
    plt.ylabel(y_label, fontsize=11)
    plt.legend(title="Sample Size", loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "optimizer_stability_scatter.png"), dpi=300)
    plt.close()


def plot_compressor_metric_heatmap(
    df_search, output_dir: str, dataset_name: str, figsize: tuple = (10, 6.5)
):
    viable_df = df_search
    if viable_df.empty:
        return

    pivot_table = viable_df.pivot_table(
        values="score", index="compressors", columns="metrics", aggfunc="mean"
    )

    # Order subsets by size, then name: bz2, gzip, zlib, bz2+gzip, ...
    def subset_key(name: str):
        return (name.count("+"), name)

    pivot_table = pivot_table.reindex(
        index=sorted(pivot_table.index, key=subset_key),
        columns=sorted(pivot_table.columns, key=subset_key),
    )

    metric_key = native_metric_of(viable_df)
    metric_label = METRIC_LABELS.get(metric_key, metric_key)

    dynamic_width = max(figsize[0], pivot_table.shape[1] * 1.3 + 2)
    dynamic_height = max(figsize[1], pivot_table.shape[0] * 0.8 + 2)

    plt.figure(figsize=(dynamic_width, dynamic_height))

    sns.heatmap(
        pivot_table,
        annot=True,
        fmt=".3f",
        cmap="flare",
        linewidths=0.5,
        square=False,
        cbar_kws={"label": f"Mean Validation {metric_label}", "shrink": 0.8},
    )

    plt.title(
        f"[{pretty_dataset(dataset_name)}] Synergy Matrix: Compressor vs Metric Interaction (Parameter Search)",
        fontsize=12,
        fontweight="bold",
        pad=20,
    )

    plt.xlabel("Dissimilarity Metrics", fontsize=11, labelpad=10)
    plt.ylabel("Compressor Pipelines", fontsize=11, labelpad=10)

    plt.xticks(rotation=45, ha="right", rotation_mode="anchor")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "compressor_metric_synergy_heatmap.png"), dpi=300
    )
    plt.close()


def plot_global_top_parameters_census(
    df_search, output_dir: str, figsize: tuple = (10, 6)
):
    best_configs = df_search[df_search["rank"] == 1].copy()
    if best_configs.empty:
        return

    best_configs["combo"] = (
        best_configs["compressors"] + "\n(" + best_configs["metrics"] + ")"
    )
    counts = best_configs["combo"].value_counts().reset_index()
    counts.columns = ["Configuration", "Count"]

    calculated_height = max(figsize[1], len(counts) * 0.7 + 2)
    plt.figure(figsize=(figsize[0], calculated_height))

    sns.barplot(
        data=counts,
        x="Count",
        y="Configuration",
        hue="Configuration",
        palette="flare_r",
        legend=False,
        edgecolor=".2",
        width=0.8,
    )

    plt.title(
        "Global Parameter Census: Most Frequent Rank-1 Configs (Search Parameters)",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Number of Wins (Across all Datasets & Samples)", fontsize=11)
    plt.ylabel("Configuration (Compressor + Metric)", fontsize=11)
    plt.gca().xaxis.get_major_locator().set_params(integer=True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "global_top_parameters_census.png"), dpi=300)
    plt.close()


def plot_best_param_matrix(
    df_search,
    output_dir: str,
    target_metric: str | None = None,
    figsize: tuple = (14, 6),
):
    best_configs = df_search[df_search["rank"] == 1].copy()
    if best_configs.empty:
        return

    if target_metric is None:
        target_metric = native_metric_of(best_configs)
    target_metric = METRIC_LABELS.get(target_metric, target_metric)

    best_configs["label"] = (
        best_configs["compressors"]
        + "\n"
        + best_configs["metrics"]
        + "\n"
        + best_configs["score"].map(lambda x: f"({x:.3f})")
    )

    label_pivot = best_configs.pivot(index="dataset", columns="samples", values="label")
    score_pivot = best_configs.pivot(index="dataset", columns="samples", values="score")

    cols = [s for s in SAMPLE_ORDER if s in score_pivot.columns]
    label_pivot = label_pivot.reindex(columns=cols)
    score_pivot = score_pivot.reindex(columns=cols)

    matrix_df = label_pivot.fillna("N/A")
    score_pivot = score_pivot.fillna(0)

    calculated_height = max(figsize[1], len(matrix_df.index) * 1.8 + 2)
    plt.figure(figsize=(figsize[0], calculated_height))

    sns.heatmap(
        score_pivot,
        annot=matrix_df.values,
        fmt="",
        cmap="flare",
        linewidths=0.8,
        cbar_kws={"label": f"Search Validation Score ({target_metric})"},
        annot_kws={"fontsize": 9, "fontweight": "medium"},
    )

    plt.title(
        f"Optimal Parameter Landscape: Rank 1 Combinations ({target_metric})",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Number of Samples", fontsize=11)
    plt.ylabel("Datasets", fontsize=11)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "optimal_parameter_landscape_matrix.png"), dpi=300
    )
    plt.close()


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")

    ROOT_DATA_DIR = "./results"
    BASE_OUTPUT_DIR = os.path.join(ROOT_DATA_DIR, "plots_analisis")
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

    df_search_all, df_eval_all = parse_all_reports_comprehensive(ROOT_DATA_DIR)
    set_sample_order(df_search_all, df_eval_all)

    datasets_search = (
        df_search_all["dataset"].unique() if not df_search_all.empty else []
    )
    datasets_eval = df_eval_all["dataset"].unique() if not df_eval_all.empty else []
    all_datasets = sorted(set(datasets_search) | set(datasets_eval))

    if not all_datasets:
        print(f"No valid reports found under '{ROOT_DATA_DIR}'.")
    else:
        if not df_search_all.empty:
            plot_global_top_parameters_census(df_search_all, BASE_OUTPUT_DIR)
            plot_best_param_matrix(df_search_all, BASE_OUTPUT_DIR)

        for current_dataset in all_datasets:
            dataset_plot_dir = os.path.join(BASE_OUTPUT_DIR, current_dataset)
            os.makedirs(dataset_plot_dir, exist_ok=True)

            df_search = (
                df_search_all[df_search_all["dataset"] == current_dataset]
                if not df_search_all.empty
                else pd.DataFrame()
            )
            df_eval = (
                df_eval_all[df_eval_all["dataset"] == current_dataset]
                if not df_eval_all.empty
                else pd.DataFrame()
            )

            if not df_search.empty:
                plot_learning_curve(df_search, dataset_plot_dir, current_dataset)
                plot_stability_scatter(df_search, dataset_plot_dir, current_dataset)
                plot_compressor_metric_heatmap(
                    df_search, dataset_plot_dir, current_dataset
                )

            if not df_eval.empty:
                plot_final_test_metrics(df_eval, dataset_plot_dir, current_dataset)
                plot_error_rates_evolution(df_eval, dataset_plot_dir, current_dataset)

            if not df_search.empty and not df_eval.empty:
                plot_validation_vs_test(
                    df_search, df_eval, dataset_plot_dir, current_dataset
                )
