#!/usr/bin/env python3
"""Nested leave-one-suite-out validation for base18 versus rich33.

Outer folds: five complete benchmark suites.
Inner folds: five suite-stratified, program-grouped folds within each outer
training pool. No phase from an outer test suite enters inner tuning.

The inner objective is program-level MAPE after aggregating phase predictions
with measured x86 phase cycles. Base18 and rich33 are tuned separately over
54 GBDT configurations. Final outer models use seed=0 and subsample=0.8.
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

EXPERIMENT_DIR = Path(__file__).resolve().parent
ROOT = EXPERIMENT_DIR.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_phase import FEATS_ALL, FEATS_RICH_ALL, LINEAR_FEATS, EPS
from holdout_eval import MIBENCH, POLYBENCH, SDVBS, SPEC

SUITES = ["PolyBench", "MiBench", "SD-VBS", "SPEC", "LLVM"]
FEATURES = {"base18": FEATS_ALL, "rich33": FEATS_RICH_ALL}
N_ESTIMATORS = [200, 300, 500]
DEPTHS = [3, 4, 5]
LEARNING_RATES = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2]
CONFIGS = [(n, d, lr) for n in N_ESTIMATORS for d in DEPTHS
           for lr in LEARNING_RATES]
DATA = None


def suite_of(program):
    if program in POLYBENCH:
        return "PolyBench"
    if program in MIBENCH:
        return "MiBench"
    if program in SDVBS:
        return "SD-VBS"
    if program in SPEC:
        return "SPEC"
    return "LLVM"


def config_dict(index, cfg):
    n, d, lr = cfg
    return {"config_index": index, "n_estimators": n, "max_depth": d,
            "learning_rate": lr}


def make_model(cfg, seed=0):
    n, d, lr = cfg
    return GradientBoostingRegressor(
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.8, random_state=seed)


def transformed(df, feats):
    X = df[feats].to_numpy(dtype=np.float64, copy=True)
    for j, feature in enumerate(feats):
        if feature not in LINEAR_FEATS:
            X[:, j] = np.log10(np.abs(X[:, j]) + EPS)
    return X


def standardize(X, train_idx, test_idx):
    mu = X[train_idx].mean(axis=0)
    sd = X[train_idx].std(axis=0) + 1e-9
    return (X[train_idx] - mu) / sd, (X[test_idx] - mu) / sd


def inner_assignments(train_programs, suites, seed, n_splits):
    """Suite-stratified program folds; all phases of a program stay together."""
    assignment = {}
    for suite_index, suite in enumerate(SUITES):
        programs = sorted(p for p in train_programs if suites[p] == suite)
        if not programs:
            continue
        rng = np.random.default_rng(seed + suite_index)
        shuffled = np.asarray(programs, dtype=object)[rng.permutation(len(programs))]
        for j, program in enumerate(shuffled):
            assignment[program] = j % n_splits
    return assignment


def program_ape(val_idx, val_programs, pred_y, x86_cycles, true_arm):
    pred_cycles = x86_cycles[val_idx] * np.power(10.0, pred_y)
    apes = []
    for program in val_programs:
        mask = DATA["programs"][val_idx] == program
        pred = float(pred_cycles[mask].sum())
        apes.append(abs(pred - true_arm[program]) / true_arm[program] * 100.0)
    return np.asarray(apes)


def prepare_data(seed, inner_folds):
    path = ROOT / "data" / "phase_rich.csv.gz"
    df = pd.read_csv(path)
    programs = df["program"].to_numpy()
    program_names = sorted(df["program"].unique().tolist())
    suites = {p: suite_of(p) for p in program_names}
    counts = {s: sum(suites[p] == s for p in program_names) for s in SUITES}
    expected = {"PolyBench": 30, "MiBench": 15, "SD-VBS": 8,
                "SPEC": 7, "LLVM": 99}
    if counts != expected:
        raise ValueError(f"Unexpected suite counts: {counts}; expected {expected}")
    phase_counts = df.groupby("program").size()
    if not (phase_counts == 100).all():
        raise ValueError("Every program must have exactly 100 phases")
    required = set(FEATS_RICH_ALL + ["program", "x86_cycles", "arm_cycles", "y"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not np.isfinite(df[list(required - {"program"})].to_numpy()).all():
        raise ValueError("Non-finite feature or label values")
    if (df[["x86_cycles", "arm_cycles"]].to_numpy() <= 0).any():
        raise ValueError("Cycle counts must be positive")

    true_arm = df.groupby("program")["arm_cycles"].sum().to_dict()
    x86_cycles = df["x86_cycles"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    X = {name: transformed(df, feats) for name, feats in FEATURES.items()}
    cache = {}
    assignments = {}
    for outer in SUITES:
        test_programs = sorted(p for p in program_names if suites[p] == outer)
        train_programs = sorted(p for p in program_names if suites[p] != outer)
        test_set = set(test_programs)
        train_idx = np.flatnonzero(np.isin(programs, train_programs))
        test_idx = np.flatnonzero(np.isin(programs, test_programs))
        assignment = inner_assignments(train_programs, suites, seed, inner_folds)
        assignments[outer] = assignment
        if set(assignment) != set(train_programs):
            raise AssertionError("Incomplete inner assignment")
        if test_set & set(assignment):
            raise AssertionError("Outer test program leaked into inner tuning")
        fold_cache = []
        seen_validation = []
        for fold in range(inner_folds):
            val_programs = sorted(p for p in train_programs if assignment[p] == fold)
            fit_programs = sorted(p for p in train_programs if assignment[p] != fold)
            fit_idx = np.flatnonzero(np.isin(programs, fit_programs))
            val_idx = np.flatnonzero(np.isin(programs, val_programs))
            if set(val_programs) & set(fit_programs):
                raise AssertionError("Program leaked between inner train and validation")
            seen_validation.extend(val_programs)
            for feature_set in FEATURES:
                Xtr, Xval = standardize(X[feature_set], fit_idx, val_idx)
                fold_cache.append({
                    "outer": outer, "feature_set": feature_set, "fold": fold,
                    "Xtr": Xtr, "ytr": y[fit_idx], "Xval": Xval,
                    "val_idx": val_idx, "val_programs": val_programs,
                    "n_fit_programs": len(fit_programs),
                })
        if sorted(seen_validation) != train_programs:
            raise AssertionError("Inner CV does not validate each training program once")
        for feature_set in FEATURES:
            Xtr, Xte = standardize(X[feature_set], train_idx, test_idx)
            cache[(outer, feature_set)] = {
                "folds": [f for f in fold_cache
                          if f["outer"] == outer and f["feature_set"] == feature_set],
                "Xtr": Xtr, "ytr": y[train_idx], "Xte": Xte,
                "test_idx": test_idx, "test_programs": test_programs,
                "train_programs": train_programs,
                "train_idx": train_idx,
            }
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"df": df, "programs": programs, "program_names": program_names,
            "suites": suites, "counts": counts, "true_arm": true_arm,
            "x86_cycles": x86_cycles, "y": y, "cache": cache,
            "assignments": assignments, "data_path": str(path),
            "data_sha256": sha256}


def inner_task(task):
    outer, feature_set, config_index, cfg = task
    started = time.time()
    fold_mapes = []
    all_apes = []
    for fold in DATA["cache"][(outer, feature_set)]["folds"]:
        model = make_model(cfg)
        model.fit(fold["Xtr"], fold["ytr"])
        pred = model.predict(fold["Xval"])
        apes = program_ape(fold["val_idx"], fold["val_programs"], pred,
                           DATA["x86_cycles"], DATA["true_arm"])
        fold_mapes.append(float(apes.mean()))
        all_apes.extend(apes.tolist())
    row = {"outer_suite": outer, "feature_set": feature_set,
           **config_dict(config_index, cfg),
           "inner_mape": float(np.mean(all_apes)),
           "n_inner_programs": len(all_apes),
           "elapsed_s": time.time() - started}
    for j, value in enumerate(fold_mapes, 1):
        row[f"inner_fold_{j}_mape"] = value
    return row


def bootstrap_indices(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def intervals(base_ape, rich_ape, n_boot, seed):
    base_ape = np.asarray(base_ape, dtype=float)
    rich_ape = np.asarray(rich_ape, dtype=float)
    idx = bootstrap_indices(len(base_ape), n_boot, seed)
    base_boot = base_ape[idx].mean(axis=1)
    rich_boot = rich_ape[idx].mean(axis=1)
    gain = base_ape - rich_ape
    gain_boot = gain[idx].mean(axis=1)
    return {
        "base_mape": float(base_ape.mean()),
        "base_ci_lo": float(np.percentile(base_boot, 2.5)),
        "base_ci_hi": float(np.percentile(base_boot, 97.5)),
        "rich_mape": float(rich_ape.mean()),
        "rich_ci_lo": float(np.percentile(rich_boot, 2.5)),
        "rich_ci_hi": float(np.percentile(rich_boot, 97.5)),
        "gain_pp": float(gain.mean()),
        "gain_ci_lo": float(np.percentile(gain_boot, 2.5)),
        "gain_ci_hi": float(np.percentile(gain_boot, 97.5)),
        "gain_positive_fraction": float(np.mean(gain_boot > 0)),
    }


def fmt_config(row):
    return (f"{int(row['n_estimators'])}/{int(row['max_depth'])}/"
            f"{row['learning_rate']:g}")


def write_tables(fold_summary, per_program, selected, aggregate, output, args):
    def ci(value, lo, hi, digits=2):
        return f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

    lines = [
        "# Nested LOSO Results", "",
        "Five outer suite-disjoint folds; five suite-stratified program-grouped inner folds; "
        "54 GBDT configurations; base18 and rich33 tuned separately. "
        "MAPE is computed after phase-to-program aggregation. Intervals use 5000 "
        "program-level bootstrap resamples (seed=0). Marginal MAPE intervals and "
        "paired gain intervals are computed separately; no CI endpoints are subtracted.", "",
        "## Outer-fold performance", "",
        "| Outer test suite | n | Base18 MAPE % [95% CI] | Rich33 MAPE % [95% CI] | Paired gain pp [95% CI] | Positive fraction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in fold_summary.iterrows():
        lines.append(
            f"| {r['outer_suite']} | {int(r['n_programs'])} | "
            f"{ci(r['base_mape'], r['base_ci_lo'], r['base_ci_hi'])} | "
            f"{ci(r['rich_mape'], r['rich_ci_lo'], r['rich_ci_hi'])} | "
            f"{ci(r['gain_pp'], r['gain_ci_lo'], r['gain_ci_hi'])} | "
            f"{r['gain_positive_fraction']:.4f} |")
    lines += ["", "## Aggregates", "",
              "| Aggregation | n | Base18 MAPE % | Rich33 MAPE % | Gain pp | Uncertainty |",
              "|---|---:|---:|---:|---:|---|"]
    for r in aggregate:
        if r["aggregation"] == "Pooled outer predictions":
            uncertainty = (f"Base CI [{r['base_ci_lo']:.2f}, {r['base_ci_hi']:.2f}]; "
                           f"rich CI [{r['rich_ci_lo']:.2f}, {r['rich_ci_hi']:.2f}]; "
                           f"gain CI [{r['gain_ci_lo']:.2f}, {r['gain_ci_hi']:.2f}]")
        else:
            uncertainty = f"Fold SD: base {r['base_sd']:.2f}, rich {r['rich_sd']:.2f}, gain {r['gain_sd']:.2f}"
        lines.append(f"| {r['aggregation']} | {r['n']} | {r['base_mape']:.4f} | "
                     f"{r['rich_mape']:.4f} | {r['gain_pp']:+.4f} | {uncertainty} |")
    lines += ["", "## Inner-selected configurations", "",
              "Configuration notation: n_estimators/max_depth/learning_rate.", "",
              "| Outer test suite | Base18 configuration | Base18 inner MAPE % | Rich33 configuration | Rich33 inner MAPE % |",
              "|---|---:|---:|---:|---:|"]
    for outer in SUITES:
        b = selected[(selected.outer_suite == outer) & (selected.feature_set == "base18")].iloc[0]
        r = selected[(selected.outer_suite == outer) & (selected.feature_set == "rich33")].iloc[0]
        lines.append(f"| {outer} | {fmt_config(b)} | {b.inner_mape:.4f} | "
                     f"{fmt_config(r)} | {r.inner_mape:.4f} |")
    lines += ["", "## Interpretation boundaries", "",
              "Outer test suites never enter inner tuning. The five outer training sets overlap, "
              "so folds are not independent experimental replicates. Pooled intervals describe "
              "program-level resampling variability conditional on this fixed benchmark collection; "
              "they are not confidence intervals over new hardware, new suites, or random suite draws.",
              "The macro aggregate weights all five suites equally; the pooled aggregate weights each "
              "of the 159 programs equally and is therefore dominated by the 99 LLVM programs.", ""]
    (output / "nested_loso_results.md").write_text("\n".join(lines))

    tex = [
        "% Auto-generated by nested_loso.py", "\\begin{table*}[htbp]", "\\centering",
        "\\caption{Nested leave-one-suite-out validation. Base18 and rich33 are tuned separately "
        "using five inner program-grouped folds. Marginal MAPE intervals and paired gain intervals "
        "use 5000 program-level bootstrap resamples (seed=0).}",
        "\\label{tab:nested-loso}", "\\small", "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Outer test suite & $n$ & Base18 MAPE (\\%) & Rich33 MAPE (\\%) & Gain (pp) & Positive fraction \\\\",
        "\\midrule",
    ]
    for _, r in fold_summary.iterrows():
        tex.append(f"{r['outer_suite']} & {int(r['n_programs'])} & "
                   f"{r['base_mape']:.2f} [{r['base_ci_lo']:.2f}, {r['base_ci_hi']:.2f}] & "
                   f"{r['rich_mape']:.2f} [{r['rich_ci_lo']:.2f}, {r['rich_ci_hi']:.2f}] & "
                   f"{r['gain_pp']:+.2f} [{r['gain_ci_lo']:+.2f}, {r['gain_ci_hi']:+.2f}] & "
                   f"{r['gain_positive_fraction']:.4f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", "",
            "\\begin{table}[htbp]", "\\centering",
            "\\caption{Inner-selected GBDT configurations (n\\_estimators/depth/learning rate).}",
            "\\label{tab:nested-loso-configs}", "\\small", "\\begin{tabular}{lll}", "\\toprule",
            "Outer test suite & Base18 & Rich33 \\\\", "\\midrule"]
    for outer in SUITES:
        b = selected[(selected.outer_suite == outer) & (selected.feature_set == "base18")].iloc[0]
        r = selected[(selected.outer_suite == outer) & (selected.feature_set == "rich33")].iloc[0]
        tex.append(f"{outer} & {fmt_config(b)} ({b.inner_mape:.2f}\\%) & "
                   f"{fmt_config(r)} ({r.inner_mape:.2f}\\%) \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (output / "nested_loso_tables.tex").write_text("\n".join(tex))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=str(EXPERIMENT_DIR))
    parser.add_argument("--limit-configs", type=int, default=0,
                        help="Debug only: use the first N configurations")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configs = CONFIGS[:args.limit_configs] if args.limit_configs else CONFIGS
    global DATA
    DATA = prepare_data(args.seed, args.inner_folds)
    print(f"Data: {len(DATA['program_names'])} programs, {len(DATA['df'])} phases; "
          f"suites={DATA['counts']}", flush=True)
    print(f"Grid: {len(configs)} configurations; inner folds={args.inner_folds}; "
          f"jobs={args.jobs}; planned inner fits="
          f"{len(SUITES) * len(FEATURES) * len(configs) * args.inner_folds}", flush=True)

    inner_path = output / "nested_loso_inner_cv.csv"
    existing = pd.read_csv(inner_path) if inner_path.exists() else pd.DataFrame()
    done = set(existing.get("task_key", pd.Series(dtype=str)).tolist())
    tasks = []
    for outer in SUITES:
        for feature_set in FEATURES:
            for config_index, cfg in enumerate(configs):
                key = f"{outer}|{feature_set}|{config_index}"
                if key not in done:
                    tasks.append((outer, feature_set, config_index, cfg))
    started = time.time()
    completed = len(done)
    total = len(SUITES) * len(FEATURES) * len(configs)
    rows = []
    if tasks:
        with futures.ProcessPoolExecutor(max_workers=args.jobs,
                                         mp_context=mp.get_context("fork")) as pool:
            pending = {pool.submit(inner_task, task): task for task in tasks}
            for future in futures.as_completed(pending):
                outer, feature_set, config_index, cfg = pending[future]
                row = future.result()
                row["task_key"] = f"{outer}|{feature_set}|{config_index}"
                rows.append(row)
                completed += 1
                if len(rows) >= 5 or completed == total:
                    pd.DataFrame(rows).to_csv(inner_path, mode="a", index=False,
                                              header=not inner_path.exists())
                    rows = []
                print(f"[{completed}/{total}] {outer} {feature_set} "
                      f"config={config_dict(config_index, cfg)} "
                      f"inner={row['inner_mape']:.4f}% elapsed={time.time()-started:.1f}s",
                      flush=True)
    inner = pd.read_csv(inner_path)
    if len(inner) != total:
        raise RuntimeError(f"Incomplete inner CV: {len(inner)}/{total}")
    inner = inner.sort_values(["outer_suite", "feature_set", "config_index"]).reset_index(drop=True)
    inner.to_csv(inner_path, index=False)
    selected = (inner.sort_values(["outer_suite", "feature_set", "inner_mape", "config_index"])
                .groupby(["outer_suite", "feature_set"], as_index=False).first())
    selected["selected_config"] = selected.apply(fmt_config, axis=1)

    prediction_rows = []
    selected_outer_rows = []
    for outer in SUITES:
        fold_predictions = {}
        for feature_set in FEATURES:
            sel = selected[(selected.outer_suite == outer) &
                           (selected.feature_set == feature_set)].iloc[0]
            cfg = (int(sel.n_estimators), int(sel.max_depth), float(sel.learning_rate))
            cache = DATA["cache"][(outer, feature_set)]
            model = make_model(cfg)
            model.fit(cache["Xtr"], cache["ytr"])
            pred_y = model.predict(cache["Xte"])
            apes = program_ape(cache["test_idx"], cache["test_programs"], pred_y,
                               DATA["x86_cycles"], DATA["true_arm"])
            pred_cycles = DATA["x86_cycles"][cache["test_idx"]] * np.power(10.0, pred_y)
            predictions = {}
            for program in cache["test_programs"]:
                mask = DATA["programs"][cache["test_idx"]] == program
                predictions[program] = float(pred_cycles[mask].sum())
            fold_predictions[feature_set] = (predictions, apes)
            selected_outer_rows.append({
                "outer_suite": outer, "feature_set": feature_set,
                "n_train_programs": len(cache["train_programs"]),
                "n_test_programs": len(cache["test_programs"]),
                "n_train_phases": int(len(cache["train_idx"])),
                "n_test_phases": int(len(cache["test_idx"])),
                "selected_config": fmt_config(sel),
                "n_estimators": int(sel.n_estimators), "max_depth": int(sel.max_depth),
                "learning_rate": float(sel.learning_rate),
                "inner_mape": float(sel.inner_mape),
                "outer_mape": float(apes.mean()),
            })
            print(f"FINAL {outer} {feature_set} config={fmt_config(sel)} "
                  f"inner={sel.inner_mape:.4f}% outer={apes.mean():.4f}%", flush=True)
        base_pred, base_ape = fold_predictions["base18"]
        rich_pred, rich_ape = fold_predictions["rich33"]
        for j, program in enumerate(cache["test_programs"]):
            prediction_rows.append({
                "outer_suite": outer, "program": program, "n_phases": 100,
                "true_arm_cycles": DATA["true_arm"][program],
                "base18_pred_arm_cycles": base_pred[program],
                "rich33_pred_arm_cycles": rich_pred[program],
                "base18_ape": float(base_ape[j]), "rich33_ape": float(rich_ape[j]),
                "gain_pp": float(base_ape[j] - rich_ape[j]),
            })
    per_program = pd.DataFrame(prediction_rows)
    per_program.to_csv(output / "nested_loso_per_program.csv", index=False)
    selected_outer = pd.DataFrame(selected_outer_rows)
    selected_outer.to_csv(output / "nested_loso_selected.csv", index=False)

    fold_rows = []
    for outer in SUITES:
        part = per_program[per_program.outer_suite == outer]
        row = {"outer_suite": outer, "n_programs": len(part),
               **intervals(part.base18_ape, part.rich33_ape, args.n_boot, args.seed)}
        fold_rows.append(row)
    fold_summary = pd.DataFrame(fold_rows)
    fold_summary.to_csv(output / "nested_loso_fold_summary.csv", index=False)
    pooled = {"aggregation": "Pooled outer predictions", "n": len(per_program),
              **intervals(per_program.base18_ape, per_program.rich33_ape,
                          args.n_boot, args.seed)}
    macro = {"aggregation": "Macro average over five suites", "n": 5,
             "base_mape": float(fold_summary.base_mape.mean()),
             "rich_mape": float(fold_summary.rich_mape.mean()),
             "gain_pp": float(fold_summary.gain_pp.mean()),
             "base_sd": float(fold_summary.base_mape.std(ddof=1)),
             "rich_sd": float(fold_summary.rich_mape.std(ddof=1)),
             "gain_sd": float(fold_summary.gain_pp.std(ddof=1))}
    aggregate = [pooled, macro]
    pd.DataFrame(aggregate).to_csv(output / "nested_loso_aggregate.csv", index=False)

    assignments = []
    for outer in SUITES:
        for program, fold in sorted(DATA["assignments"][outer].items()):
            assignments.append({"outer_suite": outer, "program": program,
                                "suite": DATA["suites"][program], "inner_fold": fold})
    pd.DataFrame(assignments).to_csv(output / "nested_loso_inner_assignments.csv", index=False)
    write_tables(fold_summary, per_program, selected_outer, aggregate, output, args)
    summary = {
        "design": {"outer_folds": 5, "inner_folds": args.inner_folds,
                   "configurations": len(configs),
                   "inner_model_fits": len(inner) * args.inner_folds,
                   "final_outer_model_fits": len(selected_outer),
                   "feature_sets": {k: len(v) for k, v in FEATURES.items()},
                   "inner_split": "suite-stratified program-grouped CV",
                   "bootstrap": {"n_boot": args.n_boot, "seed": args.seed,
                                 "unit": "program"},
                   "gbdt": {"subsample": 0.8, "random_state": args.seed,
                            "loss": "squared_error"}},
        "data": {"path": os.path.relpath(DATA["data_path"], ROOT),
                 "sha256": DATA["data_sha256"], "programs": len(DATA["program_names"]),
                 "phases": len(DATA["df"]), "suite_counts": DATA["counts"]},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "pooled": pooled, "macro": macro,
        "outer_folds": fold_rows,
        "selected_configurations": selected_outer.to_dict(orient="records"),
        "elapsed_s": time.time() - started,
    }
    (output / "nested_loso_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"pooled": pooled, "macro": macro}, indent=2), flush=True)
    print(f"Completed in {time.time()-started:.1f}s; outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
