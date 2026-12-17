#!/usr/bin/env python3
"""Statistical analysis of Week 12 test benchmark results (1s / 5s / 20s)."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W11_CSV = ROOT / "results" / "week11" / "test" / "all_runs.csv"
W12_CSV = ROOT / "results" / "week12" / "test" / "all_runs.csv"
OUT_DIR = ROOT / "results" / "week12" / "analysis"

METHODS = ["savings", "ga", "multistart", "ma_w11", "ma_w12"]
GROUPS = ["small", "medium", "large"]
MILESTONES = ["1s", "5s", "20s"]
TIE_TOL_PP = 0.01
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 202612


def wilcoxon_signed_rank(diffs: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank test on non-zero differences."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_stat": 0.0, "p_value": 1.0}

    try:
        from scipy.stats import wilcoxon  # type: ignore

        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return {"n_nonzero": n, "w_stat": float(res.statistic), "p_value": float(res.pvalue)}
    except ImportError:
        pass

    abs_vals = sorted((abs(d), i, 1 if d > 0 else -1) for i, d in enumerate(nz))
    ranks = [0.0] * n
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_adj += t * t * t - t
        i = j + 1

    w_pos = sum(r for r, (_, _, sgn) in zip(ranks, abs_vals) if sgn > 0)
    w_neg = sum(r for r, (_, _, sgn) in zip(ranks, abs_vals) if sgn < 0)
    w_stat = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
    if var_w <= 0.0:
        return {"n_nonzero": n, "w_stat": w_stat, "p_value": 1.0}
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return {"n_nonzero": n, "w_stat": w_stat, "p_value": p_val}


def stratified_bootstrap_ci(
    inst_deltas_by_group: dict[str, list[float]],
    n_samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    rng = random.Random(seed)
    all_deltas = [d for g in GROUPS for d in inst_deltas_by_group[g]]
    point_mean = statistics.mean(all_deltas)
    boot_means = []
    for _ in range(n_samples):
        sample = []
        for g in GROUPS:
            pool = inst_deltas_by_group[g]
            sample.extend(rng.choice(pool) for _ in range(len(pool)))
        boot_means.append(statistics.mean(sample))
    boot_means.sort()
    lo = boot_means[int(0.025 * n_samples)]
    hi = boot_means[int(0.975 * n_samples)]
    return {
        "mean_delta_pp": point_mean,
        "ci95_low_pp": lo,
        "ci95_high_pp": hi,
        "bootstrap_samples": n_samples,
        "bootstrap_seed": seed,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with W11_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("savings", "ga", "multistart"):
                rows.append(r)
    with W12_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("ma_w11", "ma_w12"):
                rows.append(r)

    inst_meta: dict[str, dict] = {}
    data: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        iname = r["instance"]
        inst_meta[iname] = {
            "instance": iname,
            "group": r["group"],
            "customers": int(r["customers"]),
            "bks_cost": int(r["bks_cost"]),
            "bks_routes": int(r["bks_routes"]),
            "proven_optimal": r["proven_optimal"].lower() == "true",
        }
        data.setdefault((r["method"], iname), []).append(r)

    instances = sorted(
        inst_meta.keys(),
        key=lambda k: (GROUPS.index(inst_meta[k]["group"]), inst_meta[k]["customers"], k),
    )
    assert len(instances) == 24, f"Expected 24 instances, got {len(instances)}"

    per_inst: dict[tuple[str, str, str], dict] = {}
    for m in METHODS:
        for iname in instances:
            runs = data.get((m, iname), [])
            if not runs:
                continue
            for ms in MILESTONES:
                col = f"gap_{ms}_pct"
                rcol = f"routes_{ms}"
                ccol = f"cost_{ms}"
                gaps = [float(x[col]) for x in runs if x[col] != ""]
                costs = [int(x[ccol]) for x in runs if x[ccol] != ""]
                routes = [int(x[rcol]) for x in runs if x[rcol] != ""]
                per_inst[(m, iname, ms)] = {
                    "mean_gap_pct": statistics.mean(gaps) if gaps else None,
                    "std_gap_pct": statistics.pstdev(gaps) if len(gaps) > 1 else 0.0,
                    "best_gap_pct": min(gaps) if gaps else None,
                    "best_cost": min(costs) if costs else None,
                    "mean_routes": statistics.mean(routes) if routes else None,
                    "n_valid": len(gaps),
                }

    milestone_rows = []
    summary_nested: dict[str, dict] = {}
    for m in METHODS:
        summary_nested[m] = {}
        for ms in MILESTONES:
            summary_nested[m][ms] = {}
            for scope in [*GROUPS, "all", "proven_optimal", "bks_only"]:
                if scope in GROUPS:
                    subset = [i for i in instances if inst_meta[i]["group"] == scope]
                elif scope == "proven_optimal":
                    subset = [i for i in instances if inst_meta[i]["proven_optimal"]]
                elif scope == "bks_only":
                    subset = [i for i in instances if not inst_meta[i]["proven_optimal"]]
                else:
                    subset = list(instances)

                mean_gaps = [
                    per_inst[(m, i, ms)]["mean_gap_pct"]
                    for i in subset
                    if (m, i, ms) in per_inst and per_inst[(m, i, ms)]["mean_gap_pct"] is not None
                ]
                best_gaps = [
                    per_inst[(m, i, ms)]["best_gap_pct"]
                    for i in subset
                    if (m, i, ms) in per_inst and per_inst[(m, i, ms)]["best_gap_pct"] is not None
                ]
                rec = {
                    "method": m,
                    "milestone": ms,
                    "scope": scope,
                    "n_instances": len(mean_gaps),
                    "mean_gap_pct": statistics.mean(mean_gaps) if mean_gaps else None,
                    "best_gap_pct": statistics.mean(best_gaps) if best_gaps else None,
                }
                summary_nested[m][ms][scope] = rec
                milestone_rows.append(rec)

    with (OUT_DIR / "milestone_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "milestone", "scope", "n_instances", "mean_gap_pct", "best_gap_pct"],
        )
        writer.writeheader()
        writer.writerows(milestone_rows)

    inst_csv_rows = []
    for iname in instances:
        meta = inst_meta[iname]
        row = dict(meta)
        for m in METHODS:
            st = per_inst.get((m, iname, "20s"), {})
            row[f"{m}_mean_gap_20s"] = f"{st['mean_gap_pct']:.4f}" if st.get("mean_gap_pct") is not None else ""
            row[f"{m}_best_gap_20s"] = f"{st['best_gap_pct']:.4f}" if st.get("best_gap_pct") is not None else ""
            row[f"{m}_best_cost_20s"] = st.get("best_cost", "")
            row[f"{m}_mean_routes_20s"] = f"{st['mean_routes']:.2f}" if st.get("mean_routes") is not None else ""
            runs = data.get((m, iname), [])
            evals = [int(x["evaluations"]) for x in runs if x["evaluations"] != ""]
            steps = [int(x["steps"]) for x in runs if x["steps"] != ""]
            row[f"{m}_mean_evals"] = f"{statistics.mean(evals):.0f}" if evals else ""
            row[f"{m}_mean_steps"] = f"{statistics.mean(steps):.1f}" if steps else ""
        inst_csv_rows.append(row)

    with (OUT_DIR / "per_instance_20s.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inst_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(inst_csv_rows)

    paired = {}
    for ms in MILESTONES:
        paired[ms] = {}
        for ctrl in ["ma_w11", "multistart", "ga", "savings"]:
            deltas_by_group = {g: [] for g in GROUPS}
            all_deltas = []
            wins = ties = losses = 0
            for iname in instances:
                g = inst_meta[iname]["group"]
                ma_g = per_inst[("ma_w12", iname, ms)]["mean_gap_pct"]
                ct_g = per_inst[(ctrl, iname, ms)]["mean_gap_pct"]
                delta = ma_g - ct_g
                deltas_by_group[g].append(delta)
                all_deltas.append(delta)
                if abs(delta) <= TIE_TOL_PP:
                    ties += 1
                elif delta < 0:
                    wins += 1
                else:
                    losses += 1
            paired[ms][f"ma_w12_vs_{ctrl}"] = {
                "wins_ma": wins,
                "ties": ties,
                "losses_ma": losses,
                "tie_tolerance_pp": TIE_TOL_PP,
                "wilcoxon": wilcoxon_signed_rank(all_deltas),
                "stratified_bootstrap": stratified_bootstrap_ci(deltas_by_group),
                "group_mean_deltas_pp": {g: statistics.mean(deltas_by_group[g]) for g in GROUPS},
            }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary_nested, indent=2), encoding="utf-8")
    (OUT_DIR / "paired_tests.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    print("Week 12 analysis completed successfully.")
    for ms in MILESTONES:
        print(f"--- Milestone {ms} (24 test instances) ---")
        for m in METHODS:
            rec = summary_nested[m][ms]["all"]
            print(f"  {m:<12}: mean_gap={rec['mean_gap_pct']:.3f}%  best_gap={rec['best_gap_pct']:.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
