#!/usr/bin/env python3
"""Quantify H3 on the same 30 query programs under matched LOPO and held-out."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_phase import FEATS_ALL, prep
from holdout_eval import MIBENCH, POLYBENCH, SDVBS, SPEC, TEST
from load_aggregated import load_aggregated


def suite(program):
    if program in POLYBENCH:
        return "PolyBench"
    if program in MIBENCH:
        return "MiBench"
    if program in SDVBS:
        return "SD-VBS"
    if program in SPEC:
        return "SPEC"
    return "LLVM"


def protocol_rows(df, protocol, k, jobs):
    test_programs = sorted(p for p in df.program.unique() if p in TEST)
    rows = []
    for i, program in enumerate(test_programs, 1):
        te = df[df.program == program]
        if protocol == "held-out":
            tr = df[~df.program.isin(TEST)]
        else:
            tr = df[df.program != program]
        Xtr, Xte = prep(tr, te, FEATS_ALL)
        nn = NearestNeighbors(n_neighbors=min(k, len(tr)), algorithm="brute",
                              metric="euclidean", n_jobs=jobs)
        nn.fit(Xtr)
        distances, indices = nn.kneighbors(Xte)
        neighbor_programs = tr.program.values[indices]
        same_suite = np.array([
            np.mean([suite(p) == suite(program) for p in neighbors])
            for neighbors in neighbor_programs
        ])
        distinct_programs = np.array([len(np.unique(neighbors))
                                      for neighbors in neighbor_programs])
        rows.append({
            "protocol": protocol,
            "program": program,
            "suite": suite(program),
            "n_queries": len(te),
            "median_nn1_distance": float(np.median(distances[:, 0])),
            "median_knn_distance": float(np.median(distances[:, -1])),
            "median_same_suite_fraction": float(np.median(same_suite)),
            "median_distinct_programs": float(np.median(distinct_programs)),
        })
        print(f"{protocol}: {i}/{len(test_programs)} {program}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    t0 = time.time()
    df = load_aggregated("rich")
    rows = protocol_rows(df, "matched-LOPO", args.k, args.jobs)
    rows += protocol_rows(df, "held-out", args.k, args.jobs)
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "density_per_program.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = ["median_nn1_distance", "median_knn_distance",
               "median_same_suite_fraction", "median_distinct_programs"]
    summary = {"n_programs": df.program.nunique(), "n_query_programs": len(rows) // 2,
               "n_features": len(FEATS_ALL), "k": args.k, "protocols": {}}
    for protocol in ("matched-LOPO", "held-out"):
        selected = [r for r in rows if r["protocol"] == protocol]
        summary["protocols"][protocol] = {}
        for metric in metrics:
            values = np.array([r[metric] for r in selected])
            summary["protocols"][protocol][metric] = {
                "median": float(np.median(values)),
                "q25": float(np.percentile(values, 25)),
                "q75": float(np.percentile(values, 75)),
                "mean": float(values.mean()),
            }
    summary["elapsed_seconds"] = time.time() - t0
    with open(os.path.join(args.out, "density_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    plot_metrics = [("median_nn1_distance", "1st-NN distance"),
                    ("median_knn_distance", "kth-NN distance"),
                    ("median_distinct_programs", "Distinct programs")]
    protocols = ["matched-LOPO", "held-out"]
    for ax, (metric, ylabel) in zip(axes, plot_metrics):
        data = [[r[metric] for r in rows if r["protocol"] == p] for p in protocols]
        ax.boxplot(data, tick_labels=["Matched\nLOPO", "Held-out"], showmeans=True)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Local-neighborhood diagnostics ({len(FEATS_ALL)} features, k={args.k})")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_density.png"), dpi=220,
                bbox_inches="tight")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
