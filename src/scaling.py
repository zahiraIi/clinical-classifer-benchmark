"""Scaling experiment on the full CDC data: accuracy, time and GPU memory as training rows grow.

Usage:  python src/scaling.py all                      (run everything; safe to re-run)
        python src/scaling.py one MODEL ROWS REPEAT    (one measurement, used internally)

Each measurement runs in its own process, so memory readings are clean and an out-of-memory error
or time limit cannot stop the experiment. Those outcomes are recorded as data points, and larger
sizes are then skipped for that model.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import data
import models
import run

OUT = data.ROOT / "results/scaling"
SETTINGS = {
    "sizes": [1000, 5000, 10000, 25000, 50000, 100000, None],  # None = every non-test row
    "test_rows": 50000,
    "repeats": 3,
    "timeout_minutes": 30,
    "models": ["xgboost_gpu", "xgboost_cpu", "rf", "tabicl"],
    # Held fixed at every size: a setting selected on the 80% CDC split of the main grid.
    "xgboost": {"max_depth": 3, "learning_rate": 0.03, "subsample": 1.0, "n_estimators": 100},
    "rf": {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200},
    **data.CFG.get("scaling", {}),
}
GPU_MODELS = {"xgboost_gpu", "tabicl"}
OUT_OF_MEMORY = 3  # exit code of a measurement that ran out of memory


def load():
    """Features, target, and the fixed test rows shared by every measurement."""
    table = pd.read_parquet(data.OUT / "cdc_full.parquet")
    y = table.pop("__y__").to_numpy()
    pool, test = train_test_split(range(len(y)), test_size=SETTINGS["test_rows"], stratify=y,
                                  random_state=data.SEED)
    return table, y, pool, test


def measure(name, rows, repeat):
    """Fit on `rows` training rows and predict the fixed test set."""
    import torch
    ctx, seed = run.context(), data.SEED + repeat
    X, y, pool, test = load()
    train = pool
    if rows < len(pool):
        train, _ = train_test_split(pool, train_size=rows, stratify=y[pool], random_state=seed)
    Xa, ya, Xb, yb = X.iloc[train], y[train], X.iloc[test], y[test]
    block = None

    if name == "tabicl":
        clock = time.perf_counter()
        classifier = run.foundation("tabicl", [], seed, ctx).fit(Xa, ya)
        train_seconds = time.perf_counter() - clock
        clock = time.perf_counter()
        pred, score, block = run.predict_in_blocks(
            classifier, Xb, data.CFG["models"]["tabicl"]["predict_block"])
    else:
        family = name.split("_")[0]
        if name == "xgboost_cpu":
            ctx = {**ctx, "device": "cpu"}
        params = dict(SETTINGS[family])
        trees = params.pop("n_estimators")
        Xa, Xb = Xa.to_numpy("float32"), Xb.to_numpy("float32")
        clock = time.perf_counter()
        predict = next(models.staged(family, params, Xa, ya, [trees], seed, ctx, ctx["cpus"]))[1]
        train_seconds = time.perf_counter() - clock
        clock = time.perf_counter()
        pred, score = predict(Xb)
    predict_seconds = time.perf_counter() - clock

    result = run.metrics(pred, score, score, yb)
    torch_peak = (torch.cuda.max_memory_allocated() / 2**30
                  if name == "tabicl" and ctx["device"] == "cuda" else None)
    return {**result, "train_seconds": train_seconds, "predict_seconds": predict_seconds,
            "torch_peak_gb": torch_peak, "predict_block": block, "test_rows": len(yb),
            "majority_baseline": float(max(yb.mean(), 1 - yb.mean()))}


def one(name, rows, repeat, target):
    try:
        Path(target).write_text(json.dumps(measure(name, rows, repeat)))
    except Exception as error:
        traceback.print_exc()
        text = f"{type(error).__name__}: {error}".lower()
        sys.exit(OUT_OF_MEMORY if "outofmemory" in text or "out of memory" in text
                 or isinstance(error, MemoryError) else 1)


def watched(command, timeout):
    """Run a measurement while sampling GPU memory. Returns (exit code or None, peak GiB used)."""
    with tempfile.NamedTemporaryFile("w+") as samples:
        sampler, before = None, None
        if shutil.which("nvidia-smi"):
            query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]
            before = float(subprocess.check_output(query, text=True))
            sampler = subprocess.Popen([*query, "-lms", "100"], stdout=samples)
        try:
            code = subprocess.run(command, timeout=timeout).returncode
        except subprocess.TimeoutExpired:  # the child has been killed
            code = None
        finally:
            if sampler:
                sampler.terminate()
                sampler.wait()
        samples.seek(0)
        used = [float(line) for line in samples.read().split() if line.replace(".", "").isdigit()]
    return code, (max(used) - before) / 1024 if used else None


def collect():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    if rows:
        frame = pd.DataFrame(rows).sort_values(["model", "train_rows", "repeat"])
        frame.to_csv(data.ROOT / "results/scaling.csv", index=False)


def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    _, y, pool, _ = load()
    sizes = [n or len(pool) for n in SETTINGS["sizes"]]
    limit = {}  # model -> smallest size that ran out of memory or time
    for p in OUT.glob("*.json"):
        saved = json.loads(p.read_text())
        if saved["status"] != "ok":
            limit[saved["model"]] = min(saved["train_rows"], limit.get(saved["model"], len(y)))
    # All sizes for one repeat come first, so a partial run is already a complete curve.
    for repeat in range(SETTINGS["repeats"]):
        for rows in sizes:
            for name in SETTINGS["models"]:
                path = OUT / f"{name}__{rows}__{repeat}.json"
                label = f"repeat {repeat}  {rows:>7} rows  {name:12s}"
                if path.exists():
                    print(label, "cached", flush=True)
                    continue
                if rows >= limit.get(name, rows + 1):
                    print(label, "skipped (a smaller or equal size hit the limit)", flush=True)
                    continue
                part = path.with_suffix(".part")
                part.unlink(missing_ok=True)
                code, peak = watched(
                    [sys.executable, __file__, "one", name, str(rows), str(repeat), str(part)],
                    SETTINGS["timeout_minutes"] * 60)
                if code not in (0, OUT_OF_MEMORY, None):
                    print(label, f"FAILED (exit code {code}); see the traceback above", flush=True)
                    continue
                status = {0: "ok", OUT_OF_MEMORY: "out of memory", None: "time limit"}[code]
                result = json.loads(part.read_text()) if code == 0 else {}
                record = {"model": name, "train_rows": rows, "repeat": repeat, "status": status,
                          "gpu_peak_gb": peak if name in GPU_MODELS else None, **result}
                part.write_text(json.dumps(record))
                part.replace(path)
                if code != 0:
                    limit[name] = rows
                    print(label, status.upper(), flush=True)
                else:
                    print(label, f"acc {record['test_acc']:.4f} auc {record['test_auc']:.4f} "
                          f"train {record['train_seconds']:.1f}s predict {record['predict_seconds']:.1f}s",
                          flush=True)
                collect()
    collect()
    print("Scaling finished: results/scaling.csv")


if __name__ == "__main__":
    if sys.argv[1] == "all":
        run_all()
    else:
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
