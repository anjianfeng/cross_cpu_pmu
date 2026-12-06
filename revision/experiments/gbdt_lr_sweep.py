#!/usr/bin/env python3
"""Extended held-out GBDT learning-rate sensitivity analysis (33 features)."""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_phase import FEATS_RICH_ALL, mape, prep, program_totals
from holdout_eval import TEST
from load_aggregated import load_aggregated



def main():
    t0 = time.time()
    df = load_aggregated("rich")
    train = df[~df.program.isin(TEST)]
    test = df[df.program.isin(TEST)]
    names = sorted(test.program.unique())
    totals = program_totals(df)
    true = np.array([totals.loc[p, "arm"] for p in names])
    x86 = {p: test.loc[test.program == p, "x86_cycles"].values for p in names}
    Xtr, Xte = prep(train, test, FEATS_RICH_ALL)
    test_program = test.program.values
    ytr = train.y.values

    def aggregate(pred_phase):
        ratio = 10 ** pred_phase
        pred = {p: float((x86[p] * ratio[test_program == p]).sum()) for p in names}
        return np.array([pred[p] for p in names])

    rows = []
    for n_est in (200, 300, 500):
        for depth in (3, 4, 5):
            for lr in (0.01, 0.02, 0.03, 0.05, 0.1, 0.2):
                start = time.time()
                model = GradientBoostingRegressor(
                    n_estimators=n_est, max_depth=depth, learning_rate=lr,
                    subsample=0.8, random_state=0)
                model.fit(Xtr, ytr)
                score = mape(true, aggregate(model.predict(Xte)))
                row = {"n_estimators": n_est, "max_depth": depth,
                       "learning_rate": lr, "mape": float(score)}
                rows.append(row)
                print(f"{n_est}/{depth}/{lr:.2f}: MAPE={score:.4f}%", flush=True)
    csv_path = os.path.join(OUT, "gbdt_lr_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"n_configurations": len(rows), "by_learning_rate": {}}
    for lr in sorted({r["learning_rate"] for r in rows}):
        group = [r for r in rows if r["learning_rate"] == lr]
        scores = np.array([r["mape"] for r in group])
        best = min(group, key=lambda r: r["mape"])
        summary["by_learning_rate"][str(lr)] = {
            "mean": float(scores.mean()), "sd": float(scores.std(ddof=1)),
            "min": float(scores.min()), "max": float(scores.max()),
            "best_config": best,
        }
    summary["best"] = min(rows, key=lambda r: r["mape"])
    summary["original_best"] = min(
        (r for r in rows if r["learning_rate"] in (0.03, 0.05, 0.1)),
        key=lambda r: r["mape"])
    summary["elapsed_seconds"] = time.time() - t0
    with open(os.path.join(OUT, "gbdt_lr_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
