#!/usr/bin/env python3
"""Week 11 pilot ablation and parameter sweep on the 6 pilot instances (seeds 101..105).

Strictly avoids the 24 test instances so configuration locking has zero test leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "cvrplib-x" / "manifest.csv"
DATA_DIR = ROOT / "data" / "cvrplib-x"
EXE = ROOT / "build" / "cvrp.exe"
OUT_ROOT = ROOT / "results" / "week11" / "pilot"

PILOT_SEEDS = [101, 102, 103, 104, 105]
METRICS_RE = re.compile(
    r"cpu_seconds=(\S+)\s+steps=(\d+)\s+evaluations=(\d+)\s+ls_runs=(\d+)\s+seed=(\d+)"
)
COST_RE = re.compile(r"cost=(\d+)\s+routes=(\d+)")
VAL_RE = re.compile(r"VALID cost=(\d+)\s+routes=(\d+)")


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
    val_proc = subprocess.run(
        [str(EXE), "validate", str(vrp_path), str(sol_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    m_val = VAL_RE.search(val_proc.stdout)
    m_cost = COST_RE.search(proc.stdout)
    if not m_val or not m_cost:
        raise RuntimeError(f"Unexpected output: {proc.stdout}\n{val_proc.stdout}")

    val_cost = int(m_val.group(1))
    val_routes = int(m_val.group(2))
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


def run_config(
    name: str,
    instances: list[dict],
    base_args: list[str],
    seeds: list[int],
    cpu_seconds: float | None = None,
    save_logs: bool = False,
) -> list[dict]:
    records = []
    cfg_dir = OUT_ROOT / name
    for inst in instances:
        inst_name = inst["instance"]
        vrp_path = DATA_DIR / f"{inst_name}.vrp"
        if not seeds:
            sol_path = cfg_dir / f"{inst_name}.sol"
            meta_path = cfg_dir / f"{inst_name}.meta.json"
            rec = run_and_validate(vrp_path, sol_path, None, meta_path, base_args, inst["bks_cost"])
            rec["config"] = name
            rec["instance"] = inst_name
            rec["group"] = inst["group"]
            rec["customers"] = inst["customers"]
            records.append(rec)
        else:
            for seed in seeds:
                sol_path = cfg_dir / f"{inst_name}_s{seed}.sol"
                log_path = (cfg_dir / f"{inst_name}_s{seed}.csv") if save_logs else None
                meta_path = cfg_dir / f"{inst_name}_s{seed}.meta.json"
                args = [*base_args, "--seed", str(seed)]
                if cpu_seconds is not None:
                    args.extend(["--cpu-seconds", f"{cpu_seconds}"])
                rec = run_and_validate(
                    vrp_path, sol_path, log_path, meta_path, args, inst["bks_cost"]
                )
                rec["config"] = name
                rec["instance"] = inst_name
                rec["group"] = inst["group"]
                rec["customers"] = inst["customers"]
                records.append(rec)
    return records


def summarize(records: list[dict], instances: list[dict]) -> dict:
    by_cfg: dict[str, dict[str, list[dict]]] = {}
    for r in records:
        by_cfg.setdefault(r["config"], {}).setdefault(r["instance"], []).append(r)

    summary = {}
    for cfg, inst_map in by_cfg.items():
        inst_means = {}
        inst_bests = {}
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
            f"{cfg[:18]:<18}",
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["ablation", "sweep", "noinit_sweep", "verify5s", "all"],
        default="all",
    )
    parser.add_argument("--cpu-seconds", type=float, default=2.0)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    instances = load_pilot_instances()

    all_records: list[dict] = []

    if args.phase in ("ablation", "all"):
        ablation_cfgs = [
            ("savings", ["--method", "savings"], []),
            ("ga_ox", ["--method", "ga", "--crossover", "ox", "--mutation", "swap", "--population", "24"], PILOT_SEEDS),
            ("multistart_ext", ["--method", "multistart", "--ls-mode", "extended", "--ls-cap", "0", "--neighbors", "20"], PILOT_SEEDS),
            (
                "ma_w10_ref",
                ["--method", "ma", "--ls-prob", "0.05", "--ls-cap", "20000", "--ls-mode", "basic",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
            ),
            (
                "ma_fast_ls",
                ["--method", "ma", "--ls-prob", "0.05", "--ls-cap", "0", "--ls-mode", "basic",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
            ),
            (
                "ma_ext_ls",
                ["--method", "ma", "--ls-prob", "0.05", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
            ),
            (
                "ma_div_0.05",
                ["--method", "ma", "--ls-prob", "0.05", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "biased", "--init-ls", "1", "--restart-patience", "500", "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
            ),
        ]
        for cname, cargs, cseeds in ablation_cfgs:
            print(f"[pilot ablation] running {cname}...", flush=True)
            recs = run_config(cname, instances, cargs, cseeds, args.cpu_seconds if cseeds else None, save_logs=(cname in ("ma_w10_ref", "ma_div_0.05")))
            all_records.extend(recs)
        ab_summary = summarize(all_records, instances)
        print_summary_table(f"Pilot Ablation ({args.cpu_seconds}s)", ab_summary, instances)
        (OUT_ROOT / "ablation_summary.json").write_text(json.dumps(ab_summary, indent=2), encoding="utf-8")

    if args.phase in ("sweep", "all"):
        sweep_records: list[dict] = []
        for p_ls in ["0.1", "0.2", "0.5", "1.0"]:
            cname = f"ma_div_p{p_ls}"
            print(f"[pilot sweep] running {cname}...", flush=True)
            recs = run_config(
                cname,
                instances,
                ["--method", "ma", "--ls-prob", p_ls, "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "biased", "--init-ls", "1", "--restart-patience", "500", "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
                args.cpu_seconds,
            )
            sweep_records.extend(recs)

        sw_summary = summarize(sweep_records, instances)
        print_summary_table(f"Pilot p_LS Sweep ({args.cpu_seconds}s)", sw_summary, instances)

        best_p_cfg = min(sw_summary.items(), key=lambda kv: kv[1]["mean_gap_pct"])[0]
        best_p = best_p_cfg.replace("ma_div_p", "")
        print(f"Best p_LS on pilot at {args.cpu_seconds}s: {best_p}", flush=True)

        extra_records: list[dict] = list(sweep_records)
        for pat in ["0", "300", "1000"]:
            cname = f"ma_p{best_p}_rp{pat}"
            print(f"[pilot sweep] running {cname}...", flush=True)
            recs = run_config(
                cname,
                instances,
                ["--method", "ma", "--ls-prob", best_p, "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "biased", "--init-ls", "1", "--restart-patience", pat, "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
                args.cpu_seconds,
            )
            extra_records.extend(recs)

        for xo in ["pmx"]:
            cname = f"ma_p{best_p}_{xo}"
            print(f"[pilot sweep] running {cname}...", flush=True)
            recs = run_config(
                cname,
                instances,
                ["--method", "ma", "--ls-prob", best_p, "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "biased", "--init-ls", "1", "--restart-patience", "500", "--crossover", xo,
                 "--population", "24", "--neighbors", "20"],
                PILOT_SEEDS,
                args.cpu_seconds,
            )
            extra_records.extend(recs)

        full_sw_summary = summarize(extra_records, instances)
        print_summary_table(f"Pilot Sweep + Restart/Crossover ({args.cpu_seconds}s)", full_sw_summary, instances)
        (OUT_ROOT / "sweep_summary.json").write_text(json.dumps(full_sw_summary, indent=2), encoding="utf-8")

    if args.phase == "noinit_sweep":
        records: list[dict] = []
        for div in ["none", "biased"]:
            for p_ls in ["0.2", "0.5", "1.0"]:
                cname = f"ma_{div}_noinit_p{p_ls}"
                print(f"[pilot noinit_sweep] running {cname}...", flush=True)
                recs = run_config(
                    cname,
                    instances,
                    ["--method", "ma", "--ls-prob", p_ls, "--ls-cap", "0", "--ls-mode", "extended",
                     "--diversity", div, "--init-ls", "0", "--restart-patience", "0",
                     "--population", "24", "--neighbors", "20"],
                    PILOT_SEEDS,
                    args.cpu_seconds,
                )
                records.extend(recs)
        ni_summary = summarize(records, instances)
        print_summary_table(f"Pilot No-Init-LS Sweep ({args.cpu_seconds}s)", ni_summary, instances)
        (OUT_ROOT / "noinit_sweep_summary.json").write_text(json.dumps(ni_summary, indent=2), encoding="utf-8")

    if args.phase == "verify5s":
        candidates = [
            (
                "v5_none_p0.05",
                ["--method", "ma", "--ls-prob", "0.05", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
            ),
            (
                "v5_none_p0.2",
                ["--method", "ma", "--ls-prob", "0.2", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
            ),
            (
                "v5_none_p0.5",
                ["--method", "ma", "--ls-prob", "0.5", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "none", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
            ),
            (
                "v5_biased_init_p1.0",
                ["--method", "ma", "--ls-prob", "1.0", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "biased", "--init-ls", "1", "--restart-patience", "500", "--population", "24", "--neighbors", "20"],
            ),
            (
                "v5_dedup_p0.5",
                ["--method", "ma", "--ls-prob", "0.5", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "dedup", "--init-ls", "0", "--restart-patience", "0", "--population", "24", "--neighbors", "20"],
            ),
            (
                "v5_dedup_p0.5_rp2000",
                ["--method", "ma", "--ls-prob", "0.5", "--ls-cap", "0", "--ls-mode", "extended",
                 "--diversity", "dedup", "--init-ls", "0", "--restart-patience", "2000", "--population", "24", "--neighbors", "20"],
            ),
        ]
        v5_records: list[dict] = []
        ms_stats: dict[str, dict[str, dict[str, list[float]]]] = {}
        for vname, base_args in candidates:
            print(f"[pilot 5s check] running {vname}...", flush=True)
            cfg_dir = OUT_ROOT / vname
            ms_stats[vname] = {"1": {}, "2": {}, "5": {}}
            for inst in instances:
                iname = inst["instance"]
                vrp_path = DATA_DIR / f"{iname}.vrp"
                for seed in PILOT_SEEDS:
                    sol_path = cfg_dir / f"{iname}_s{seed}.sol"
                    log_path = cfg_dir / f"{iname}_s{seed}.csv"
                    meta_path = cfg_dir / f"{iname}_s{seed}.meta.json"
                    ms_prefix = cfg_dir / f"{iname}_s{seed}"
                    cargs = [
                        *base_args,
                        "--seed", str(seed),
                        "--cpu-seconds", "5.0",
                        "--milestones", "1,2,5",
                        "--milestone-prefix", str(ms_prefix),
                    ]
                    rec = run_and_validate(vrp_path, sol_path, log_path, meta_path, cargs, inst["bks_cost"])
                    rec["config"] = vname
                    rec["instance"] = iname
                    rec["group"] = inst["group"]
                    rec["customers"] = inst["customers"]
                    v5_records.append(rec)
                    ms_csv = Path(f"{ms_prefix}_milestones.csv")
                    with ms_csv.open(newline="", encoding="utf-8") as f:
                        for row in csv.DictReader(f):
                            if row["reached"] == "1":
                                gap = 100.0 * (int(row["cost"]) - inst["bks_cost"]) / inst["bks_cost"]
                                ms_stats[vname][row["milestone_seconds"]].setdefault(iname, []).append(gap)
        v5_summary = summarize(v5_records, instances)
        for vname in v5_summary:
            v5_summary[vname]["milestone_mean_gaps"] = {
                m: statistics.mean(statistics.mean(g) for g in ms_stats[vname][m].values())
                if len(ms_stats[vname][m]) == len(instances) else None
                for m in ("1", "2", "5")
            }
        print_summary_table("Pilot Candidates Verification (5.0s)", v5_summary, instances)
        print("\n=== Pilot 5s Trajectory (1s / 2s / 5s mean gap %) ===")
        for vname, s in v5_summary.items():
            mg = s["milestone_mean_gaps"]
            print(f"  {vname:<22}: 1s={mg['1']:.3f}%  2s={mg['2']:.3f}%  5s={mg['5']:.3f}%")
        (OUT_ROOT / "verify5s_summary.json").write_text(json.dumps(v5_summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
