"""Fill the report tables from report_assets/tables and convert to Word.

Usage: python report/build_report.py        (needs pandoc; overwrites report/draft.docx)
"""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "report_assets/tables"
DATASETS = {"cdc": "CDC Diabetes", "mi": "MI Complications", "support2": "SUPPORT2",
            "sepsis": "Sepsis Survival", "diabetes130": "Diabetes 130-US"}
MODELS = {"rf": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "svm": "SVM (RBF)",
          "knn": "kNN", "logreg": "Logistic reg.", "mlp": "MLP", "tabicl": "TabICLv2"}
SHORT = {"max_features": "mf", "min_samples_leaf": "leaf", "n_estimators": "trees",
         "learning_rate": "lr", "max_depth": "depth", "subsample": "sub", "bagging_fraction": "bag",
         "num_leaves": "leaves", "n_neighbors": "k", "weight_decay": "wd"}


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def markdown(header, rows, align, widths):
    """Pipe table; dash counts set the relative column widths pandoc uses for long tables."""
    rule = [("-" * w) + (":" if a == "r" else "") for a, w in zip(align, widths)]
    lines = [header, rule, *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def data_table():
    t = read("dataset_summary")
    rows = [[DATASETS[r.dataset], r.stage[2:], f"{r.rows_used:,}", r.features,
             f"{r.pct_positive:.1f}%", f"{r.majority_baseline:.3f}"] for r in t.itertuples()]
    return markdown(["Dataset", "Stage", "Rows", "Features", "Positive", "Majority"], rows,
                    "llrrrr", [18, 20, 8, 9, 9, 9])


def metric_table(name):
    t = read(name)
    t["Classifier"] = t.Classifier.replace("Logistic regression", "Logistic reg.")
    cells = t.map(lambda v: v.replace(" ± ", " ±") if isinstance(v, str) and "±" in v else v)
    return markdown(list(t.columns), cells.values.tolist(), "l" + "r" * 5, [14] + [14] * 5)


def split_rows():
    t = pd.read_csv(HERE.parent / "datahub_results/results/main_grid.csv")  # unrounded
    t = t[t.classifier.isin(MODELS)]
    mean = (t.groupby(["classifier", "dataset", "train_pct"]).test_acc.mean()
            .groupby(["classifier", "train_pct"]).mean().unstack())
    return "\n".join(f"| {MODELS[m]} | " + " | ".join(f"{v:.4f}" for v in mean.loc[m]) + " |"
                     for m in MODELS)


def fairness_rows():
    t = read("fairness")
    t = t[(t.attribute != "all") & ~t.small_sample]
    out = []
    for (attribute, group), g in t.groupby(["attribute", "group"], sort=False):
        label = {"AfricanAmerican": "African American"}.get(group, group)
        label = f"Age {label}" if attribute == "age" else label
        out.append(f"| {label} | {g.n.iloc[0]:.0f} | {g.positives.iloc[0]:.0f} | "
                   f"{g.auc.min():.3f} to {g.auc.max():.3f} |")
    return "\n".join(out)


def scaling_rows():
    t = read("scaling")
    ok = t[t.status == "ok"].set_index(["train_rows", "model"])
    out = []
    for rows in sorted(t.train_rows.unique()):
        cells = [f"{rows:,}"]
        for column, digits in (("test_auc", 4), ("predict_seconds", 2)):
            for model in ("rf", "xgboost_gpu", "tabicl"):
                done = (rows, model) in ok.index
                places = 0 if column == "predict_seconds" and model == "tabicl" else digits
                cells.append(f"{float(ok.loc[(rows, model), column]):.{places}f}" if done else "n/a")
        cells.append(f"{float(ok.loc[(rows, 'tabicl'), 'gpu_peak_gb']):.1f}"
                     if (rows, "tabicl") in ok.index else "n/a")
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def setting(text):
    found = re.match(r"(\{.*\}) \((\d/3)\)", str(text))
    if not found:
        return "defaults"
    params = json.loads(found[1])
    return ", ".join(f"{SHORT.get(k, k)}={v}" for k, v in params.items()) + f" ({found[2]})"


def appendix():
    scores, params = read("train_cv_test"), read("hyperparameters")
    t = scores.merge(params, on=["dataset", "classifier", "train_pct"], how="left")
    parts = []
    for number, (key, title) in enumerate(DATASETS.items(), 1):
        rows = []
        for model, name in MODELS.items():
            for r in t[(t.dataset == key) & (t.classifier == model)].sort_values(
                    "train_pct").itertuples():
                rows.append([name, f"{r.train_pct}%", f"{r.train_acc:.4f}", f"{r.cv_acc:.4f}",
                             f"{r.test_acc:.4f}", setting(r.best_params)])
        table = markdown(["Classifier", "Split", "Train", "Valid.", "Test", "Selected setting"],
                         rows, "lrrrrl", [14, 6, 8, 8, 8, 44])
        parts.append(f"## A.{number} {title}\n\n{table}\n\n: Table A{number}. {title}.")
    return "\n\n".join(parts)


def main():
    text = (HERE / "draft_source.md").read_text()
    fill = {"TABLE_DATA": data_table(), "TABLE_ACC80": metric_table("test_acc_80"),
            "TABLE_AUC80": metric_table("test_auc_80"), "ROWS_SPLIT": split_rows(),
            "ROWS_FAIR": fairness_rows(), "ROWS_SCALE": scaling_rows(),
            "APPENDIX": appendix()}
    for key, value in fill.items():
        text = text.replace("{{" + key + "}}", value)
    assert "{{" not in text, "unfilled placeholder"
    (HERE / "draft.md").write_text(text)
    for target, extra in (("draft.docx", []),
                          ("draft.pdf", ["--pdf-engine=tectonic", "-V", "geometry:margin=1in",
                                         "-V", "fontsize=11pt",
                                         # captions carry their own numbers, as Word shows them
                                         "-V", "header-includes=\\usepackage[labelformat=empty]{caption}"
                                         "\\usepackage{etoolbox}\\AtBeginEnvironment{longtable}{\\small}"])):
        subprocess.run(["pandoc", "draft.md", "-o", target, *extra], cwd=HERE, check=True)
    body = text.split("# References")[0]
    words = [w for line in body.splitlines() if not line.startswith(("|", "!", "---"))
             for w in line.split() if re.search(r"\w", w)]
    print(f"words before references, excluding tables and figures: {len(words)}")


if __name__ == "__main__":
    main()
