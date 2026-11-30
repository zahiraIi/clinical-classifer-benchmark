"""Subgroup differences on Diabetes 130-US, computed from saved test predictions (no fitting).

Usage: python src/fairness.py [results_dir] [processed_data_dir] [output_dir]

Two decision rules are reported because almost no patient reaches a 0.5 predicted risk:
  default - flag a patient when the predicted probability exceeds 0.5
  top     - flag the highest-risk share of test patients equal to the training readmission rate
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import report

ROOT = report.ROOT
RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "datahub_results/results")
DATA = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "data/processed")
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else ROOT / "report_assets")
DATASET, SPLIT, REPEATS = "diabetes130", 80, 3
BEST = 3             # classifiers with the best average accuracy rank at this split
SMALL = 30           # groups averaging fewer positive test cases than this are flagged
AGE_GROUPS = {"[0-10)": "under 40", "[10-20)": "under 40", "[20-30)": "under 40",
              "[30-40)": "under 40", "[40-50)": "40-59", "[50-60)": "40-59", "[60-70)": "60-79",
              "[70-80)": "60-79", "[80-90)": "80+", "[90-100)": "80+"}


def best_classifiers():
    ranks = pd.read_csv(OUT / "tables/ranks.csv")
    return ranks[ranks.train_pct == SPLIT].nsmallest(BEST, "average").classifier.tolist()


def demographics(table):
    return pd.DataFrame({"race": table.race.fillna("Missing"),
                         "gender": table.gender.fillna("Missing"),
                         "age": table.age.map(AGE_GROUPS).fillna("Missing")})


def measure(y, prob):
    """Metrics of one group in one repeat. `top` flags are decided on the whole test set."""
    flagged = {"default": prob.default, "top": prob.top}
    positive = y == 1
    out = {"n": len(y), "positives": int(positive.sum()),
           "auc": roc_auc_score(y, prob.p) if 0 < positive.sum() < len(y) else np.nan}
    for rule, flag in flagged.items():
        out[f"accuracy_{rule}"] = np.mean(flag.to_numpy() == positive)
        out[f"fnr_{rule}"] = np.mean(~flag.to_numpy()[positive]) if positive.any() else np.nan
        out[f"flagged_{rule}"] = flag.mean()
    return out


def compute(models):
    table = pd.read_parquet(DATA / f"{DATASET}.parquet")
    splits = np.load(DATA / f"{DATASET}_splits.npz")
    people, rows = demographics(table), []
    for model in models:
        for repeat in range(REPEATS):
            saved = np.load(RESULTS / f"predictions/{DATASET}__{model}__{SPLIT}__{repeat}.npz")
            train, test = (splits[f"{SPLIT}_{repeat}_{side}"] for side in ("train", "test"))
            y = table["__y__"].to_numpy()[test]
            assert np.array_equal(y, saved["y"]), "predictions do not match these data splits"
            p = pd.Series(saved["prob"])
            share = table["__y__"].to_numpy()[train].mean()  # chosen without test labels
            top = np.zeros(len(p), bool)
            top[np.argsort(-p.to_numpy(), kind="stable")[:round(share * len(p))]] = True
            scores = pd.DataFrame({"p": p, "default": p > 0.5, "top": top})
            group_of = people.iloc[test].reset_index(drop=True)
            for attribute in ["all", *group_of.columns]:
                labels = group_of[attribute] if attribute != "all" else pd.Series("all", p.index)
                for group, index in labels.groupby(labels).groups.items():
                    rows.append({"classifier": model, "repeat": repeat, "attribute": attribute,
                                 "group": group, **measure(y[index], scores.loc[index])})
    return pd.DataFrame(rows)


def figure(raw, models):
    metrics = [("auc", "ROC AUC"), ("fnr_top", "False negative rate\n(top-risk rule)"),
               ("accuracy_top", "Accuracy (top-risk rule)")]
    attributes = ["race", "gender", "age"]
    sizes = raw[raw.classifier == models[0]].groupby(["attribute", "group"])[["n", "positives"]].mean()
    # Only groups with enough positive cases are plotted; the table keeps every group.
    shown = {a: [g for g in sizes.loc[a].index if sizes.loc[(a, g), "positives"] >= SMALL]
             for a in attributes}
    fig, axes = plt.subplots(len(attributes), len(metrics), figsize=(12, 9),
                             gridspec_kw={"height_ratios": [len(shown[a]) for a in attributes]})
    for row, attribute in zip(axes, attributes):
        for ax, (metric, title) in zip(row, metrics):
            for k, model in enumerate(models):
                name, colour, marker = report.STYLE[model]
                s = raw[(raw.classifier == model) & (raw.attribute == attribute)].groupby(
                    "group")[metric].agg(["mean", "std"]).loc[shown[attribute]]
                y = np.arange(len(s)) + (k - 1) * 0.2
                ax.errorbar(s["mean"], y, xerr=s["std"], color=colour, marker=marker, ls="", capsize=2,
                            elinewidth=1, ms=9 if marker == "*" else 5, label=name)
            labels = [f"{'African American' if g == 'AfricanAmerican' else g}\n(n={sizes.loc[(attribute, g), 'n']:.0f})" for g in shown[attribute]]
            ax.set_yticks(range(len(labels)), labels if ax is row[0] else [], fontsize=8)
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.grid(axis="x", alpha=0.25)
            ax.set_title(f"{title}: {attribute}", fontsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(models), frameon=False)
    fig.suptitle(f"Diabetes 130-US by subgroup, {SPLIT}% split (mean ± std over {REPEATS} repeats; "
                 f"groups with fewer than {SMALL} positive test cases not plotted)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    report.FIGURES = OUT / "figures"
    report.save(fig, "fig7_fairness")


def main():
    models = best_classifiers()
    raw = compute(models)
    summary = raw.groupby(["attribute", "group", "classifier"]).mean(numeric_only=True)
    summary = summary.drop(columns="repeat").round(6).reset_index()
    summary["small_sample"] = summary.positives < SMALL
    report.TABLES = OUT / "tables"
    report.save_table("fairness", summary)
    figure(raw, models)
    print("classifiers:", models)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
