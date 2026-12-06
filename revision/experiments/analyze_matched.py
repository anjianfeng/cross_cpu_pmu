#!/usr/bin/env python3
"""Program-level paired bootstrap for the matched two-protocol comparison."""
import csv
import json
import os
import sys

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
OPENLAB = os.path.abspath(os.path.join(OUT, "..", ".."))
sys.path.insert(0, os.path.join(OPENLAB, "scripts"))
from analyze_phase import program_totals
from load_aggregated import load_aggregated
N_BOOT = 5000
SEED = 0


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    draws = values[indices].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci95": [float(np.percentile(draws, 2.5)),
                     float(np.percentile(draws, 97.5))],
            "positive_fraction": float(np.mean(draws > 0)),
            "n_boot": N_BOOT, "seed": SEED}


def main():
    with open(os.path.join(OUT, "matched_lopo_per_program.csv")) as f:
        rows = list(csv.DictReader(f))
    arrays = {key: np.array([float(r[key]) for r in rows])
              for key in ("ape_heldout18", "ape_heldout33",
                          "ape_lopo18", "ape_lopo33")}
    heldout_gain = arrays["ape_heldout18"] - arrays["ape_heldout33"]
    lopo_gain = arrays["ape_lopo18"] - arrays["ape_lopo33"]
    result = {
        "n_programs": len(rows),
        "heldout_mape": {"base18": float(arrays["ape_heldout18"].mean()),
                         "rich33": float(arrays["ape_heldout33"].mean())},
        "matched_lopo_mape": {"base18": float(arrays["ape_lopo18"].mean()),
                              "rich33": float(arrays["ape_lopo33"].mean())},
        "heldout_gain": bootstrap(heldout_gain),
        "matched_lopo_gain": bootstrap(lopo_gain),
        "matched_cross_protocol_asymmetry": bootstrap(heldout_gain - lopo_gain),
    }
    lopo_path = os.path.join(OUT, "lopo_same_source.csv")
    if os.path.exists(lopo_path):
        with open(lopo_path) as f:
            lopo_rows = list(csv.DictReader(f))
        base = {r["program"]: float(r["ape"]) for r in lopo_rows
                if r["model"] == "gbdt" and r["feats"] == "18"}
        rich = {r["program"]: float(r["ape"]) for r in lopo_rows
                if r["model"] == "gbdt" and r["feats"] == "33"}
        programs = sorted(set(base) & set(rich))
        base_ape = np.array([base[p] for p in programs])
        rich_ape = np.array([rich[p] for p in programs])
        result["full_lopo_same_source"] = {
            "n_programs": len(programs),
            "base18_mape": float(base_ape.mean()),
            "rich33_mape": float(rich_ape.mean()),
            "paired_gain": bootstrap(base_ape - rich_ape),
        }
    rich_df = load_aggregated("rich")
    totals = program_totals(rich_df)
    ratios = (totals.arm / totals.x86).to_numpy()
    result["ratio_audit_rich159"] = {
        "n_programs": len(ratios),
        "mean": float(ratios.mean()),
        "median": float(np.median(ratios)),
        "cv_ddof1": float(ratios.std(ddof=1) / ratios.mean()),
        "min": float(ratios.min()), "max": float(ratios.max()),
        "p05": float(np.percentile(ratios, 5)),
        "p95": float(np.percentile(ratios, 95)),
        "min_program": str((totals.arm / totals.x86).idxmin()),
        "max_program": str((totals.arm / totals.x86).idxmax()),
        "examples": {p: float((totals.arm / totals.x86)[p])
                     for p in ("spec_lbm", "gemm", "2mm", "susan", "aes",
                               "seidel-2d") if p in totals.index},
    }
    with open(os.path.join(OUT, "matched_protocol_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
