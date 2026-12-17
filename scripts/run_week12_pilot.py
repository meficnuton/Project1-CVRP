#!/usr/bin/env python3
"""Week 12 pilot ablation and configuration lock on the 6 pilot instances (seeds 101..105).

Strictly avoids the 24 test instances so configuration locking has zero test leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "cvrplib-x" / "manifest.csv"
DATA_DIR = ROOT / "data" / "cvrplib-x"
EXE = ROOT / "build" / "cvrp.exe"
OUT_ROOT = ROOT / "results" / "week12" / "pilot"

PILOT_SEEDS = [101, 102, 103, 104, 105]
METRICS_RE = re.compile(
    r"cpu_seconds=(\S+)\s+steps=(\d+)\s+evaluations=(\d+)\s+ls_runs=(\d+)\s+seed=(\d+)"
)
COST_RE = re.compile(r"cost=(\d+)\s+routes=(\d+)")
VAL_RE = re.compile(r"VALID cost=(\d+)\s+routes=(\d+)")

COMMON_MA = [
    "--method", "ma",
    "--ls-cap", "0",
    "--crossover", "ox",
    "--mutation", "swap",
    "--population", "24",
    "--neighbors", "20",
    "--init-ls", "0",
    "--restart-patience", "0",
]

STAGE1_CONFIGS: list[tuple[str, list[str]]] = [
    (
        "ma_w11_ref",
        [*COMMON_MA, "--ls-mode", "extended", "--infeasible", "0", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_swapstar",
        [*COMMON_MA, "--ls-mode", "swapstar", "--infeasible", "0", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_infeas_tf0.2",
        [*COMMON_MA, "--ls-mode", "extended", "--infeasible", "1", "--repair-prob", "0.5", "--target-feasible", "0.2", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_infeas_tf0.5",
        [*COMMON_MA, "--ls-mode", "extended", "--infeasible", "1", "--repair-prob", "0.5", "--target-feasible", "0.5", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_both_tf0.2_none",
        [*COMMON_MA, "--ls-mode", "swapstar", "--infeasible", "1", "--repair-prob", "0.5", "--target-feasible", "0.2", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_both_tf0.5_none",
        [*COMMON_MA, "--ls-mode", "swapstar", "--infeasible", "1", "--repair-prob", "0.5", "--target-feasible", "0.5", "--ls-prob", "0.5", "--diversity", "none"],
    ),
    (
        "ma_both_tf0.5_dedup",
        [*COMMON_MA, "--ls-mode", "swapstar", "--infeasible", "1", "--repair-prob", "0.5", "--target-feasible", "0.5", "--ls-prob", "0.5", "--diversity", "dedup"],
    ),
    (
        "ma_both_tf0.5_rep1.0",
        [*COMMON_MA, "--ls-mode", "swapstar", "--infeasible", "1", "--repair-prob", "1.0", "--target-feasible", "0.5", "--ls-prob", "0.5", "--diversity", "none"],
    ),
]


def load_pilot_instances() -> list[dict]:
    rows = []
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "pilot":
                rows.append(
                    {
                        "instance": row["instance"],
                        "group": row["group"],
                        "customers": int(row["customers"]),
                        "k_nominal": int(row["k_nominal"]),
                        "bks_cost": int(row["bks_cost"]),
                        "bks_routes": int(row["bks_routes"]),
                        "proven_optimal": row["proven_optimal"].lower() == "true",
                    }
                )
    assert len(rows) == 6, f"Expected 6 pilot instances, got {len(rows)}"
    return rows


def validate_sol(vrp_path: Path, sol_path: Path) -> tuple[int, int]:
    val_proc = subprocess.run(
        [str(EXE), "validate", str(vrp_path), str(sol_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    m_val = VAL_RE.search(val_proc.stdout)
    if not m_val:
        raise RuntimeError(f"Unexpected validate output: {val_proc.stdout}")
    return int(m_val.group(1)), int(m_val.group(2))


def run_and_validate(
    vrp_path: Path,
    sol_path: Path,
    log_path: Path | None,
    meta_path: Path,
    args: list[str],
    bks_cost: int,
) -> dict:
    if meta_path.exists() and sol_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached.get("validated") is True:
                return cached
        except json.JSONDecodeError:
            pass

    sol_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(EXE), "solve", str(vrp_path), "--out", str(sol_path), *args]
    if log_path is not None:
        cmd.extend(["--log", str(log_path)])

    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    val_cost, val_routes = validate_sol(vrp_path, sol_path)

    m_cost = COST_RE.search(proc.stdout)
    if not m_cost:
        raise RuntimeError(f"Unexpected solve output: {proc.stdout}")
    rep_cost = int(m_cost.group(1))
    if val_cost != rep_cost:
        raise RuntimeError(f"Validated cost {val_cost} != reported cost {rep_cost}")

    m_met = METRICS_RE.search(proc.stdout)
    rec = {
        "cost": val_cost,
        "routes": val_routes,
        "bks_cost": bks_cost,
        "gap_pct": 100.0 * (val_cost - bks_cost) / bks_cost,
        "validated": True,
        "cpu_seconds": float(m_met.group(1)) if m_met else None,
        "steps": int(m_met.group(2)) if m_met else None,
        "evaluations": int(m_met.group(3)) if m_met else None,
        "ls_runs": int(m_met.group(4)) if m_met else None,
        "seed": int(m_met.group(5)) if m_met else None,
        "args": args,
    }
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def summarize(records: list[dict], instances: list[dict]) -> dict:
    by_cfg: dict[str, dict[str, list[dict]]] = {}
    for r in records:
        by_cfg.setdefault(r["config"], {}).setdefault(r["instance"], []).append(r)

    summary = {}
    for cfg, inst_map in by_cfg.items():
        inst_means = {}
        inst_bests = {}
        inst_routes = {}
        evals = []
        steps = []
        ls_runs = []
        for inst in instances:
            iname = inst["instance"]
            if iname not in inst_map:
                continue
            rows = inst_map[iname]
            inst_means[iname] = statistics.mean(x["gap_pct"] for x in rows)
            inst_bests[iname] = min(x["gap_pct"] for x in rows)
            inst_routes[iname] = statistics.mean(x["routes"] for x in rows)
            for x in rows:
                if x["evaluations"] is not None:
                    evals.append(x["evaluations"])
                if x["steps"] is not None:
                    steps.append(x["steps"])
                if x["ls_runs"] is not None:
                    ls_runs.append(x["ls_runs"])
        summary[cfg] = {
            "mean_gap_pct": statistics.mean(inst_means.values()),
            "best_gap_pct": statistics.mean(inst_bests.values()),
            "per_instance_mean_gap": inst_means,
            "per_instance_mean_routes": inst_routes,
            "mean_steps": statistics.mean(steps) if steps else None,
            "mean_evaluations": statistics.mean(evals) if evals else None,
            "mean_ls_runs": statistics.mean(ls_runs) if ls_runs else None,
        }
    return summary


def print_summary_table(title: str, summary: dict, instances: list[dict]) -> None:
    print(f"\n=== {title} ===")
    header = ["Config", "MeanGap%", "BestGap%", "MeanSteps", "MeanEvals", "MeanLS"]
    header.extend(i["instance"].split("-")[1] for i in instances)
    print(" | ".join(f"{h:>10}" for h in header))
    print("-" * (13 * len(header)))
    for cfg, s in summary.items():
        row = [
            f"{cfg[:20]:<20}",
            f"{s['mean_gap_pct']:7.3f}%",
            f"{s['best_gap_pct']:7.3f}%",
            f"{s['mean_steps']:9.1f}" if s["mean_steps"] is not None else f"{'-':>9}",
            f"{s['mean_evaluations']:10.0f}" if s["mean_evaluations"] is not None else f"{'-':>10}",
            f"{s['mean_ls_runs']:8.1f}" if s["mean_ls_runs"] is not None else f"{'-':>8}",
        ]
        for inst in instances:
            g = s["per_instance_mean_gap"].get(inst["instance"])
            row.append(f"{g:7.3f}%" if g is not None else f"{'-':>8}")
        print(" | ".join(row))


def run_stage1(instances: list[dict], cpu_seconds: float) -> dict:
    records: list[dict] = []
    for cname, base_args in STAGE1_CONFIGS:
        print(f"[stage1 {cpu_seconds}s] running {cname}...", flush=True)
        cfg_dir = OUT_ROOT / "stage1" / cname
        for inst in instances:
            iname = inst["instance"]
            vrp_path = DATA_DIR / f"{iname}.vrp"
            for seed in PILOT_SEEDS:
                sol_path = cfg_dir / f"{iname}_s{seed}.sol"
                meta_path = cfg_dir / f"{iname}_s{seed}.meta.json"
                args = [*base_args, "--seed", str(seed), "--cpu-seconds", f"{cpu_seconds}"]
                rec = run_and_validate(vrp_path, sol_path, None, meta_path, args, inst["bks_cost"])
                rec["config"] = cname
                rec["instance"] = iname
                rec["group"] = inst["group"]
                rec["customers"] = inst["customers"]
                records.append(rec)
    summary = summarize(records, instances)
    print_summary_table(f"Week 12 Pilot Stage 1 ({cpu_seconds}s)", summary, instances)
    (OUT_ROOT / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_stage2(instances: list[dict], stage1_summary: dict) -> dict:
    cfg_lookup = dict(STAGE1_CONFIGS)
    others = [c for c in stage1_summary if c != "ma_w11_ref"]
    others.sort(key=lambda c: stage1_summary[c]["mean_gap_pct"])
    selected = ["ma_w11_ref", *others[:4]]
    print(f"\n[stage2 5.0s] selected configs: {selected}", flush=True)

    records: list[dict] = []
    ms_stats: dict[str, dict[str, dict[str, list[float]]]] = {}
    for cname in selected:
        print(f"[stage2 5.0s] running {cname}...", flush=True)
        base_args = cfg_lookup[cname]
        cfg_dir = OUT_ROOT / "stage2" / cname
        ms_stats[cname] = {"1": {}, "2": {}, "5": {}}
        for inst in instances:
            iname = inst["instance"]
            vrp_path = DATA_DIR / f"{iname}.vrp"
            for seed in PILOT_SEEDS:
                sol_path = cfg_dir / f"{iname}_s{seed}.sol"
                log_path = cfg_dir / f"{iname}_s{seed}.csv"
                meta_path = cfg_dir / f"{iname}_s{seed}.meta.json"
                ms_prefix = cfg_dir / f"{iname}_s{seed}"
                args = [
                    *base_args,
                    "--seed", str(seed),
                    "--cpu-seconds", "5.0",
                    "--milestones", "1,2,5",
                    "--milestone-prefix", str(ms_prefix),
                ]
                rec = run_and_validate(vrp_path, sol_path, log_path, meta_path, args, inst["bks_cost"])
                rec["config"] = cname
                rec["instance"] = iname
                rec["group"] = inst["group"]
                rec["customers"] = inst["customers"]
                records.append(rec)

                ms_csv = Path(f"{ms_prefix}_milestones.csv")
                with ms_csv.open(newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if row["reached"] == "1":
                            ms_sol = Path(row["sol_path"])
                            v_cost, _ = validate_sol(vrp_path, ms_sol)
                            assert v_cost == int(row["cost"])
                            assert float(row["cpu_seconds"]) <= float(row["milestone_seconds"])
                            gap = 100.0 * (v_cost - inst["bks_cost"]) / inst["bks_cost"]
                            ms_stats[cname][row["milestone_seconds"]].setdefault(iname, []).append(gap)

    summary = summarize(records, instances)
    for cname in summary:
        summary[cname]["milestone_mean_gaps"] = {
            m: statistics.mean(statistics.mean(g) for g in ms_stats[cname][m].values())
            if len(ms_stats[cname][m]) == len(instances) else None
            for m in ("1", "2", "5")
        }
    print_summary_table("Week 12 Pilot Stage 2 Verification (5.0s)", summary, instances)
    print("\n=== Pilot 5s Trajectory (1s / 2s / 5s mean gap %) ===")
    for cname, s in summary.items():
        mg = s["milestone_mean_gaps"]
        print(f"  {cname:<22}: 1s={mg['1']:.3f}%  2s={mg['2']:.3f}%  5s={mg['5']:.3f}%")
    (OUT_ROOT / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["1", "2", "all"], default="all")
    parser.add_argument("--cpu-seconds", type=float, default=2.0)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    instances = load_pilot_instances()

    s1_path = OUT_ROOT / "stage1_summary.json"
    if args.stage in ("1", "all"):
        s1 = run_stage1(instances, args.cpu_seconds)
    else:
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))

    if args.stage in ("2", "all"):
        run_stage2(instances, s1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
