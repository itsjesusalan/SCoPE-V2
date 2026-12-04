import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scope.prediction import ScOPEPrediction


def plot_dissimilarity_matrix(
    dissimilarity_matrix: dict[str, Any],
    cmap: str = "flare",
    show: bool = False,
    save_path: str | Path | None = None,
):
    cluster_keys = [k for k in dissimilarity_matrix if "Cluster" in k]
    sample = dissimilarity_matrix[cluster_keys[0]]
    base = np.asarray(dissimilarity_matrix["SCoPE_Base"], dtype=float)

    n_compressors, n_metrics, _ = sample["dm"].shape

    n_rows = n_metrics * n_compressors
    n_columns = len(cluster_keys)

    fig, ax = plt.subplots(
        nrows=n_rows,
        ncols=n_columns,
        figsize=(n_columns * 6, n_rows * 4.5),
        layout="tight",
    )
    fig.set_layout_engine(layout="tight", w_pad=3)

    if n_rows == 1 and n_columns == 1:
        ax = np.array([[ax]])
    elif n_rows == 1:
        ax = ax[np.newaxis, :]
    elif n_columns == 1:
        ax = ax[:, np.newaxis]

    def build_column(key, compressor_idx, metric_idx):
        cluster = dissimilarity_matrix[key]
        support_data = np.asarray(cluster["dm"], dtype=float)[
            compressor_idx, metric_idx
        ]
        sigma = np.asarray(cluster["sigma"], dtype=float)[compressor_idx, metric_idx, 0]
        query = base[compressor_idx, metric_idx, 0]
        return np.concatenate([support_data, [sigma, query]])[:, np.newaxis]

    row_vmins = {}
    row_vmaxs = {}

    row_idx = 0
    for metric_idx in range(n_metrics):
        for comp_idx in range(n_compressors):
            row_data = np.concatenate(
                [
                    build_column(key, comp_idx, metric_idx).ravel()
                    for key in cluster_keys
                ]
            )
            row_vmins[row_idx] = np.nanmin(row_data)
            row_vmaxs[row_idx] = np.nanmax(row_data)
            row_idx += 1

    row_idx = 0
    for metric_idx in range(n_metrics):
        for compressor_idx in range(n_compressors):
            vmin = row_vmins[row_idx]
            vmax = row_vmaxs[row_idx]

            for class_idx, key in enumerate(cluster_keys):
                combined_heatmap = build_column(key, compressor_idx, metric_idx)
                n_support = combined_heatmap.shape[0] - 2
                labels = [f"Support {n}" for n in range(n_support)] + ["Sigma", "Query"]
                class_label = key.split("Cluster_")[-1]

                current_ax = ax[row_idx, class_idx]

                sns.heatmap(
                    combined_heatmap,
                    mask=np.isnan(combined_heatmap),
                    vmin=vmin,
                    vmax=vmax,
                    cmap=cmap,
                    cbar=True,
                    cbar_kws={
                        "label": "Metric Dissimilarity",
                        "format": "%0.2f",
                        "pad": 0.07,
                        "fraction": 0.1,
                        "shrink": 0.85,
                    },
                    xticklabels=False,
                    yticklabels=labels,
                    ax=current_ax,
                )
                current_ax.axhline(n_support, color="white", linewidth=4)

                cbar = current_ax.collections[0].colorbar
                cbar.set_label("Metric Dissimilarity", labelpad=15)

                current_ax.tick_params(
                    axis="both", labelsize=9, labelcolor="#666666", length=0
                )
                current_ax.tick_params(axis="y", rotation=0)
                current_ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                current_ax.set_title(
                    f"Class {class_label}  ·  Metric {metric_idx}  |  Compressor {compressor_idx}",
                    fontsize=9,
                    color="#666666",
                )

            row_idx += 1

    if show:
        plt.show()
    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_auc_roc(
    report: dict,
    title: str = "ROC Curve",
    figsize: tuple[int, int] = (10, 5),
    save_path: str | Path | None = None,
    show: bool = False,
    cmap: str = "flare",
):
    fpr = report.get("fpr")
    tpr = report.get("tpr")
    auc_roc = report.get("auc_roc")

    if fpr is None or tpr is None:
        raise ValueError(
            "ROC curve is only available for binary classification reports."
        )

    fpr = np.asarray(fpr)
    tpr = np.asarray(tpr)

    cmap_object = sns.color_palette(cmap, as_cmap=True)
    CURVE_COLOR = cmap_object(0.5)

    fig, ax = plt.subplots(figsize=figsize, layout="tight")

    ax.fill_between(fpr, tpr, color=CURVE_COLOR, alpha=0.12, linewidth=0, zorder=2)
    ax.plot(
        fpr,
        tpr,
        color=CURVE_COLOR,
        linewidth=2.2,
        marker="o" if len(fpr) <= 20 else None,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=f"AUC = {auc_roc:.3f}",
        zorder=3,
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#bbbbbb", linewidth=0.8, zorder=1)

    ax.set_xlabel("False positive rate", fontsize=9, color="#444444")
    ax.set_ylabel("True positive rate", fontsize=9, color="#444444")

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(axis="x", labelsize=8, direction="out")
    ax.tick_params(axis="y", labelsize=8, direction="out")
    ax.grid(alpha=0.2, linewidth=0.6, color="gray")
    ax.set_axisbelow(True)

    ax.legend(loc="lower right", fontsize=9, framealpha=0.3)

    fig.suptitle(title, fontsize=13)

    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)


def plot_confusion_matrix(
    confusion_matrix,
    normalize: bool = False,
    labels=None,
    cmap: str = "flare",
    figsize: tuple[int, int] = (6, 6),
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
    show: bool = False,
):
    cm = np.asarray(confusion_matrix)
    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=figsize, layout="tight")

    image = ax.imshow(cm, cmap=cmap)

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7, labelcolor="#888888")
    cbar.outline.set_visible(False)

    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9, labelcolor="#666666", length=0)
    ax.tick_params(axis="y", labelsize=9, labelcolor="#666666", length=0)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"Class {l}" for l in labels], fontsize=9)
    ax.set_yticklabels([f"Class {l}" for l in labels], fontsize=9)

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_value = f"{cm[i, j]:.2f}" if normalize else str(int(cm[i, j]))
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(
                j, i, text_value, ha="center", va="center", color=color, fontsize=11
            )

    fig.suptitle(title, fontsize=13)

    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)


def plot_classifier(
    prediction: ScOPEPrediction,
    title: str = "SCoPE Classifier",
    figsize: tuple[float, float] | None = None,
    cmap: str = "flare",
    save_path: str | Path | None = None,
    show: bool = False,
):
    classes = list(prediction.scores)
    n_classes = len(classes)
    score_values = np.column_stack([prediction.scores[c] for c in classes])
    n_predictors = score_values.shape[0]

    n_comb = len(prediction.comxdis)
    per_comb = max(n_predictors // n_comb, 1) if n_comb else 1
    if per_comb == 1 and n_comb == n_predictors:
        row_labels = list(prediction.comxdis)
    else:
        row_labels = [
            f"{prediction.comxdis[i // per_comb]}  ·  {i % per_comb}"
            if i // per_comb < n_comb
            else f"Predictor {i}"
            for i in range(n_predictors)
        ]

    row_min = score_values.min(axis=1, keepdims=True)
    is_min = np.isclose(score_values, row_min)
    tied = is_min.sum(axis=1) > 1
    shares = is_min / is_min.sum(axis=1, keepdims=True)

    colors = sns.color_palette(cmap, n_colors=max(n_classes, 2))[:n_classes]
    GRID_COLOR = "#e6e6e6"

    if figsize is None:
        figsize = (12, max(4.2, 0.4 * n_predictors + 2.8))

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [2.2, 1]},
        layout="tight",
    )

    y = np.arange(n_predictors)[::-1]
    for i in range(n_predictors):
        row = score_values[i]
        ax1.plot([row.min(), row.max()], [y[i]] * 2, color=GRID_COLOR, lw=2, zorder=1)
        for j in range(n_classes):
            dy = (j - (n_classes - 1) / 2) * 0.22 if tied[i] else 0
            ax1.scatter(
                row[j],
                y[i] + dy,
                s=55,
                zorder=3,
                facecolor=colors[j] if is_min[i, j] else "white",
                edgecolor=colors[j],
                linewidth=1.8,
            )
        if tied[i]:
            ax1.annotate(
                "tie",
                (row.max(), y[i]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#666666",
            )

    ax1.set_yticks(y, row_labels)
    ax1.set_ylim(-0.7, n_predictors - 0.3)
    ax1.set_xlabel("Adjusted dissimilarity score", fontsize=9, color="#444444")
    ax1.set_title(
        "(a) Per-predictor decision", loc="left", fontsize=10, color="#444444"
    )
    ax1.grid(axis="x", alpha=0.2, linewidth=0.6, color="gray")
    ax1.set_axisbelow(True)

    clean = (shares * ~tied[:, None]).sum(axis=0)
    from_ties = (shares * tied[:, None]).sum(axis=0)
    votes = np.array([prediction.votes[c] for c in classes])
    pct = np.array([prediction.votes_percent[c] for c in classes])
    winner = classes.index(prediction.predicted_class)

    x = np.arange(n_classes)
    ax2.bar(x, clean, width=0.55, color=colors, edgecolor="white", linewidth=1.5)
    ax2.bar(
        x,
        from_ties,
        bottom=clean,
        width=0.55,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="white",
        linewidth=1.5,
    )

    y_top = n_predictors * 1.15
    for j in range(n_classes):
        ax2.text(
            j,
            votes[j] + 0.02 * y_top,
            f"{votes[j]:g}  ({pct[j]:.0%})",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#444444",
            fontweight="bold" if j == winner else None,
        )

    ax2.set_xticks(
        x,
        [
            f"Class {c}" + ("\n(predicted)" if j == winner else "")
            for j, c in enumerate(classes)
        ],
    )
    ax2.set_ylim(0, y_top)
    ax2.set_ylabel("Votes", fontsize=9, color="#444444")
    ax2.set_title(
        f"(b) Fractional voting ({n_predictors} predictors)",
        loc="left",
        fontsize=10,
        color="#444444",
    )
    ax2.grid(axis="y", alpha=0.2, linewidth=0.6, color="gray")
    ax2.set_axisbelow(True)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="both", labelsize=8, labelcolor="#666666", length=0)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markersize=7,
            markerfacecolor=colors[j],
            markeredgecolor=colors[j],
            label=f"Class {c}",
        )
        for j, c in enumerate(classes)
    ] + [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor="#666666",
            markeredgewidth=1.8,
            label="no vote (filled = vote)",
        ),
        Patch(facecolor="#666666", label="clean wins"),
        Patch(
            facecolor="#666666",
            alpha=0.45,
            hatch="//",
            edgecolor="white",
            label="shared vote (tie)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)


def plot_correct_predictions_by_class(
    predictions: list[ScOPEPrediction],
    y_true,
    cmap: str = "flare",
    figsize: tuple[float, float] | None = None,
    n_per_class: int = 3,
    save_dir: str | Path | None = None,
    show: bool = False,
):
    y_true = np.asarray(y_true)

    selected_by_class: dict[int, list[tuple[int, ScOPEPrediction]]] = {}
    for index, prediction in enumerate(predictions):
        true_class = int(y_true[index])
        if true_class != int(prediction.predicted_class):
            continue
        selected = selected_by_class.setdefault(true_class, [])
        if len(selected) < n_per_class:
            selected.append((index, prediction))

    out_dir = Path(save_dir) if save_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for class_label, selected_predictions in selected_by_class.items():
        for local_index, (prediction_index, prediction) in enumerate(
            selected_predictions, start=1
        ):
            classifier_path = None

            if out_dir is not None:
                stem = (
                    f"correct_prediction_class_{class_label}_"
                    f"{local_index}_sample_{prediction_index}"
                )
                classifier_path = out_dir / f"{stem}_classifier.png"

            plot_classifier(
                prediction=prediction,
                title=f"Sample {prediction_index}  ·  True class {class_label}",
                figsize=figsize,
                cmap=cmap,
                save_path=classifier_path,
                show=show,
            )
