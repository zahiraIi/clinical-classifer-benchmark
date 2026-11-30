"""Build every report table and figure from the benchmark results (no model fitting).

Usage: python src/report.py [results_dir] [output_dir]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "datahub_results/results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "report_assets")
FIGURES, TABLES = OUT / "figures", OUT / "tables"

# One fixed colour and marker per classifier (colour is never the only cue).
STYLE = {
    "rf": ("Random forest", "#257de0", "o"),
    "xgboost": ("XGBoost", "#f47230", "s"),
    "svm": ("SVM (RBF)", "#00b894", "^"),
    "knn": ("kNN", "#f2a600", "D"),
    "logreg": ("Logistic regression", "#ee7fac", "v"),
    "mlp": ("MLP", "#008a17", "P"),
    "lightgbm": ("LightGBM", "#6a4ce2", "X"),
    "tabicl": ("TabICLv2", "#ec4647", "*"),
}
DATASETS = {"cdc": "CDC Diabetes", "mi": "MI Complications", "support2": "SUPPORT2",
            "sepsis": "Sepsis Survival", "diabetes130": "Diabetes 130-US"}
# Hyperparameter shown on (x, y) of each cross-validation heatmap.
CV_AXES = {"rf": ("min_samples_leaf", "max_features"), "xgboost": ("n_estimators", "learning_rate"),
           "svm": ("gamma", "C"), "knn": ("n_neighbors", "weights"), "logreg": ("C", "penalty"),
           "mlp": ("width", "depth"), "lightgbm": ("n_estimators", "learning_rate")}
CV_EXAMPLE = ("support2", 80)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#d9534f", "#eeeeec", "#257de0"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#7fb0ec", "#0d3f7a"])
GREY = "#666666"
KEYS = ["dataset", "classifier", "train_pct"]


def load():
    grid = pd.read_csv(RESULTS / "main_grid.csv")
    cv = pd.read_csv(RESULTS / "cv_results.csv")
    summary = pd.read_csv(RESULTS / "dataset_summary.csv")
    grid = grid[grid.classifier.isin(STYLE)]  # TabPFN has only pilot runs: excluded
    runs = grid.groupby(KEYS).repeat.nunique()
    expected = len(STYLE) * len(DATASETS) * grid.train_pct.nunique()
    assert len(runs) == expected and (runs == 3).all(), f"incomplete grid:\n{runs[runs != 3]}"
    baseline = dict(zip(summary.dataset, summary.majority_baseline))
    return grid, cv, summary, baseline


# ---- tables --------------------------------------------------------------------------------------
def markdown(frame):
    rows = [list(map(str, frame.columns)), ["---"] * len(frame.columns)]
    rows += [list(map(str, r)) for r in frame.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def save_table(name, frame):
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(markdown(frame))


def ordered(frame):
    """Rows in the fixed classifier order, columns in the fixed dataset order, readable names."""
    frame = frame.reindex(index=list(STYLE), columns=list(DATASETS))
    frame.index = [STYLE[c][0] for c in frame.index]
    return frame.rename(columns=DATASETS).rename_axis("Classifier").reset_index()


def mean_std(grid, metric):
    stats = grid.groupby(KEYS)[metric].agg(["mean", "std"])
    return stats.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)


def ranks(grid, metric="test_acc"):
    """Rank classifiers (1 = best, ties averaged) on a mean test score per dataset and split."""
    means = grid.groupby(KEYS, as_index=False)[metric].mean()
    means["rank"] = means.groupby(["dataset", "train_pct"])[metric].rank(ascending=False)
    return means


def build_tables(grid, cv, summary):
    save_table("dataset_summary", summary)
    for metric in ("test_acc", "test_auc", "test_balanced_acc", "test_brier"):
        text = mean_std(grid, metric)
        for pct in sorted(grid.train_pct.unique()):
            save_table(f"{metric}_{pct}", ordered(text.xs(pct, level="train_pct").unstack("dataset")))

    # Required by the course: training, cross-validation and test accuracy, averaged over trials.
    parts = grid.groupby(KEYS)[["train_acc", "cv_acc", "test_acc"]].mean().round(4).reset_index()
    save_table("train_cv_test", parts)

    for name, metric in (("ranks_auc", "test_auc"), ("ranks", "test_acc")):
        placed = ranks(grid, metric)
        per_dataset = placed.pivot_table(index=["train_pct", "classifier"], columns="dataset", values="rank")
        per_dataset["average"] = per_dataset.mean(axis=1)
        save_table(name, per_dataset.sort_values(["train_pct", "average"]).round(2).reset_index())

    split = placed.pivot_table(index=["dataset", "classifier"], columns="train_pct", values="test_acc")
    split["change_20_to_80"] = split[80] - split[20]
    save_table("split_effect", split.round(4).reset_index())

    def most_common(values):
        value, count = Counter(values).most_common(1)[0]
        return f"{value} ({count}/{len(values)})"

    chosen = grid[grid.best_params.notna() & (grid.best_params != "{}")]
    save_table("hyperparameters", chosen.groupby(KEYS).best_params.agg(
        lambda s: most_common(list(s))).reset_index())

    # How often cross-validation accuracy cannot separate settings (ties go to the first listed).
    run = KEYS + ["repeat"]
    tied = np.isclose(cv.cv_val_acc, cv.groupby(run).cv_val_acc.transform("max"), rtol=0, atol=1e-12)
    ties = cv.assign(tied=tied).groupby(run).tied.mean().groupby(["dataset", "classifier"]).mean()
    save_table("cv_tied_share", ties.mul(100).round(1).rename("pct_settings_tied_best").reset_index())

    seconds = grid.groupby(["classifier", "train_pct"])[
        ["tune_seconds", "refit_seconds", "predict_seconds", "total_seconds"]].mean()
    save_table("runtime", seconds.round(2).reset_index())


# ---- figures -------------------------------------------------------------------------------------
def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def annotate(ax, values, image, fmt, size=8):
    """Write each heatmap value in black or white, whichever reads on its cell."""
    for (i, j), v in np.ndenumerate(values):
        if np.isnan(v):
            continue
        r, g, b, _ = image.cmap(image.norm(v if fmt else 0))
        dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.55
        ax.text(j, i, fmt(i, j), ha="center", va="center", fontsize=size,
                color="white" if dark else "black")


def legend(fig, **kw):
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", markersize=8 if m == "*" else 6, label=n)
               for n, c, m in STYLE.values()]
    fig.legend(handles=handles, frameon=False, **kw)


def fig_heatmaps(grid, baseline):
    means = grid.groupby(KEYS).test_acc.mean()
    gain = means - means.index.get_level_values("dataset").map(baseline).to_numpy()
    norm = TwoSlopeNorm(0, vmin=-gain.abs().max(), vmax=gain.abs().max())
    for pct in sorted(grid.train_pct.unique()):
        acc, diff = (s.xs(pct, level="train_pct").unstack("dataset")
                     .reindex(index=list(STYLE), columns=list(DATASETS)).to_numpy() for s in (means, gain))
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        image = ax.imshow(diff, cmap=DIVERGING, norm=norm, aspect="auto")
        annotate(ax, diff, image, lambda i, j: f"{acc[i, j]:.3f}", 9)
        ax.set_xticks(range(len(DATASETS)),
                      [f"{n}\nbaseline {baseline[d]:.3f}" for d, n in DATASETS.items()], fontsize=8)
        ax.set_yticks(range(len(STYLE)), [s[0] for s in STYLE.values()], fontsize=9)
        ax.set_title(f"Mean test accuracy, {pct}% training split", fontsize=11)
        fig.colorbar(image, ax=ax, label="Accuracy minus majority-class baseline", shrink=0.85)
        save(fig, f"fig1_heatmap_{pct}")


def fig_ranks(grid):
    placed = ranks(grid)
    splits = sorted(placed.train_pct.unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(11, 3.8))
    for ax, pct in zip(axes, splits):
        average = placed[placed.train_pct == pct].groupby("classifier")["rank"].mean().sort_values()
        for row, (name, value) in enumerate(average.items()):
            label, colour, marker = STYLE[name]
            ax.hlines(row, 1, value, color=colour, lw=2)
            ax.plot(value, row, marker=marker, color=colour, ms=11 if marker == "*" else 7)
            ax.text(value + 0.25, row, f"{value:.1f}", va="center", fontsize=8)
        ax.set_yticks(range(len(average)), [STYLE[n][0] for n in average.index], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(1, len(STYLE) + 0.5)
        ax.set_title(f"{pct}% training split", fontsize=10)
        ax.set_xlabel("Average rank (1 = best)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig2_average_rank")


def panels():
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    axes[-1].axis("off")
    return fig, axes


def fig_split_effect(grid, baseline):
    stats = grid.groupby(KEYS).test_acc.agg(["mean", "std"])
    splits = sorted(grid.train_pct.unique())
    fig, axes = panels()
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for k, (name, (_, colour, marker)) in enumerate(STYLE.items()):
            s = stats.loc[(dataset, name)].loc[splits]
            x = np.arange(len(splits)) + (k - (len(STYLE) - 1) / 2) * 0.09
            ax.errorbar(x, s["mean"], yerr=s["std"], color=colour, marker=marker, ls="", elinewidth=1,
                        capsize=2, ms=9 if marker == "*" else 5)
        ax.axhline(baseline[dataset], color=GREY, ls="--", lw=1)
        ax.set_xticks(range(len(splits)), [f"{p}%" for p in splits])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training split", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test accuracy (mean ± std, 3 repeats)", fontsize=9)
    legend(fig, loc="center", bbox_to_anchor=(0.83, 0.27), fontsize=10)
    axes[-1].text(0.5, 0.05, "Dashed line: majority-class baseline.\nY-axis scales differ between panels.",
                  ha="center", fontsize=9, color=GREY, transform=axes[-1].transAxes)
    fig.tight_layout()
    save(fig, "fig3_accuracy_vs_split")


def fig_cv(grid, cv):
    dataset, pct = CV_EXAMPLE
    for stem, names in (("fig4a_cv_trees", ("rf", "xgboost", "lightgbm")),
                        ("fig4b_cv_others", ("svm", "knn", "logreg", "mlp"))):
        cv_figure(grid, cv, dataset, pct, stem, names)


def cv_figure(grid, cv, dataset, pct, stem, names):
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 2.5 * len(names)))
    for row, name in zip(axes, names):
        x, y = CV_AXES[name]
        part = cv[(cv.dataset == dataset) & (cv.train_pct == pct) & (cv.classifier == name)]
        params = pd.DataFrame([json.loads(p) for p in part.params], index=part.index)
        picked = pd.DataFrame([json.loads(p) for p in grid[
            (grid.dataset == dataset) & (grid.train_pct == pct) & (grid.classifier == name)].best_params])
        fixed = {c: picked[c].mode()[0] for c in params.columns if c not in (x, y)}
        keep = np.logical_and.reduce([params[c] == v for c, v in fixed.items()] + [np.ones(len(part), bool)])
        table = pd.concat([params[keep], part[keep][["cv_train_acc", "cv_val_acc"]]], axis=1)
        table[y] = table[y].astype(str) if table[y].dtype == object else table[y]
        pivots = [table.pivot_table(index=y, columns=x, values=v)
                  for v in ("cv_train_acc", "cv_val_acc")]
        values = np.stack([p.to_numpy() for p in pivots])
        low, high = np.nanmin(values), np.nanmax(values)
        note = ", ".join(f"{k}={v}" for k, v in fixed.items())
        for ax, p, kind in zip(row, pivots, ("training", "validation")):
            image = ax.imshow(p.to_numpy(), cmap=SEQUENTIAL, vmin=low, vmax=high, aspect="auto")
            annotate(ax, p.to_numpy(), image, lambda i, j, p=p: f"{p.iat[i, j]:.3f}", 8)
            ax.set_xticks(range(p.shape[1]), p.columns)
            ax.set_yticks(range(p.shape[0]), p.index)
            ax.set_xlabel(x, fontsize=9)
            ax.set_ylabel(y, fontsize=9)
            ax.set_title(f"{STYLE[name][0]}: {kind} accuracy" + (f"\n({note})" if note else ""), fontsize=9)
    fig.suptitle(f"Cross-validation accuracy by hyperparameter: {DATASETS[dataset]}, {pct}% split "
                 "(mean of 3 repeats; each row shares one color scale)", fontsize=11, y=1.0)
    fig.tight_layout()
    save(fig, stem)


def fig_train_test(grid):
    pct = grid.train_pct.max()
    means = grid[grid.train_pct == pct].groupby(["dataset", "classifier"])[["train_acc", "test_acc"]].mean()
    fig, axes = panels()
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for row, (name, (_, colour, _marker)) in enumerate(STYLE.items()):
            train, test = means.loc[(dataset, name)]
            ax.hlines(row, test, train, color=colour, lw=2, alpha=0.5)
            ax.plot(train, row, "o", mfc="white", mec=colour, mew=1.8, ms=7)
            ax.plot(test, row, "o", color=colour, ms=7)
        ax.set_yticks(range(len(STYLE)), [s[0] for s in STYLE.values()], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Accuracy", fontsize=9)
        ax.grid(axis="x", alpha=0.25)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GREY, mfc=f, label=t)
               for f, t in (("white", "Training accuracy"), (GREY, "Test accuracy"))]
    axes[-1].legend(handles=handles, loc="center", frameon=False)
    fig.suptitle(f"Training vs. test accuracy, {pct}% split (mean of 3 repeats)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig6_train_vs_test")


def fig_calibration(grid, bins=10):
    pct = grid.train_pct.max()
    fig, axes = panels()
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        top = 0.0
        for name, (_, colour, marker) in STYLE.items():
            saved = [np.load(RESULTS / f"predictions/{dataset}__{name}__{pct}__{r}.npz") for r in range(3)]
            prob = np.concatenate([s["prob"] for s in saved])
            y = np.concatenate([s["y"] for s in saved])
            groups = np.array_split(np.argsort(prob, kind="stable"), bins)  # equal-count bins
            xs, ys = [prob[g].mean() for g in groups], [y[g].mean() for g in groups]
            ax.plot(xs, ys, color=colour, marker=marker, lw=1.5, ms=7 if marker == "*" else 4)
            top = max(top, *xs, *ys)
        ax.plot([0, top * 1.05], [0, top * 1.05], color=GREY, ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Mean predicted probability", fontsize=9)
        ax.set_ylabel("Observed positive rate", fontsize=9)
        ax.grid(alpha=0.25)
    legend(fig, loc="center", bbox_to_anchor=(0.83, 0.28), fontsize=10)
    axes[-1].text(0.5, 0.02, f"{pct}% split, 3 repeats pooled, {bins} equal-count bins.\n"
                  "Dashed line: perfect calibration.", ha="center", fontsize=9, color=GREY,
                  transform=axes[-1].transAxes)
    fig.tight_layout()
    save(fig, "fig_calibration")


def fig_scaling():
    """Figure 5 and its table; skipped until the scaling results have been downloaded."""
    if not (RESULTS / "scaling.csv").exists():
        return
    runs = pd.read_csv(RESULTS / "scaling.csv")
    runs = runs.reindex(columns=runs.columns.union(
        ["test_acc", "test_auc", "train_seconds", "predict_seconds", "gpu_peak_gb", "majority_baseline"]))
    measured = ["test_acc", "test_auc", "train_seconds", "predict_seconds", "gpu_peak_gb", "torch_peak_gb"]
    table = runs.groupby(["model", "train_rows", "status"])[
        [c for c in measured if c in runs]].mean().round(4)
    table.insert(0, "repeats", runs.groupby(["model", "train_rows", "status"]).size())
    save_table("scaling", table.reset_index().astype(object).fillna(""))

    styles = {"xgboost_gpu": ("XGBoost (GPU)", STYLE["xgboost"][1], "s", "-"),
              "xgboost_cpu": ("XGBoost (CPU)", STYLE["xgboost"][1], "o", "--"),
              "rf": ("Random forest (CPU)", STYLE["rf"][1], "^", "-"),
              "tabicl": ("TabICLv2 (GPU)", STYLE["tabicl"][1], "*", "-")}
    plots = [("test_acc", "Test accuracy", False), ("test_auc", "Test ROC AUC", False),
             ("train_seconds", "Training time (s)", True),
             ("predict_seconds", "Prediction time on the test set (s)", True),
             ("gpu_peak_gb", "Peak GPU memory (GiB)", False)]
    fig, axes = panels()
    for ax, (metric, title, log) in zip(axes, plots):
        for model, (name, colour, marker, line) in styles.items():
            s = runs[(runs.model == model) & (runs.status == "ok")].groupby("train_rows")[metric]
            mean = s.mean().dropna()
            if len(mean):  # bars span the smallest to the largest repeat
                spread = [mean - s.min().loc[mean.index], s.max().loc[mean.index] - mean]
                ax.errorbar(mean.index, mean, yerr=np.clip(spread, 0, None), color=colour,
                            marker=marker, ls=line, capsize=2, label=name, ms=9 if marker == "*" else 5)
        if metric == "test_acc":
            ax.axhline(runs.majority_baseline.dropna().mean(), color=GREY, ls=":", lw=1)
        ax.set_xscale("log")
        sizes = sorted(runs.train_rows.unique())
        ax.set_xticks(sizes, [f"{n / 1000:g}K" for n in sizes], fontsize=7, rotation=45)
        ax.minorticks_off()
        if log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training rows (log scale)", fontsize=9)
        ax.grid(alpha=0.25)
    limits = runs[runs.status != "ok"].groupby(["model", "status"]).train_rows.min()
    notes = [f"{styles[m][0]}: {status} first hit at {rows:,} rows" for (m, status), rows in limits.items()]
    axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center", frameon=False)
    axes[-1].text(0.5, 0.05, "\n".join(notes + ["Dotted line: majority-class baseline."]), ha="center",
                  fontsize=9, color=GREY, transform=axes[-1].transAxes)
    fig.suptitle("Scaling on the full CDC Diabetes data (fixed test set)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig5_scaling")


def main():
    for folder in (FIGURES, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    grid, cv, summary, baseline = load()
    build_tables(grid, cv, summary)
    fig_heatmaps(grid, baseline)
    fig_ranks(grid)
    fig_split_effect(grid, baseline)
    fig_cv(grid, cv)
    fig_train_test(grid)
    fig_calibration(grid)
    fig_scaling()
    print(f"{len(grid)} runs -> {len(list(FIGURES.glob('*.png')))} figures, "
          f"{len(list(TABLES.glob('*.csv')))} tables in {OUT}")


if __name__ == "__main__":
    main()
