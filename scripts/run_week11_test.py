#!/usr/bin/env python3
"""Official Week 11 benchmark runner on the 24 CVRPLib Set X test instances.

Runs single-threaded Release binary with 1s / 5s / 20s milestones captured from a
single 20s CPU run, validates 100% of final and milestone .sol files via
cvrp.exe validate, and supports per-method execution and clean resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "cvrplib-x" / "manifest.csv"
DATA_DIR = ROOT / "data" / "cvrplib-x"
EXE = ROOT / "build" / "cvrp.exe"
LOCKED_CONFIG = ROOT / "results" / "week11" / "locked_config.json"
OUT_ROOT = ROOT / "results" / "week11" / "test"

TEST_SEEDS = [1, 2, 3, 4, 5]
CPU_BUDGET = 20.0
MILESTONES = ["1", "5", "20"]

METRICS_RE = re.compile(
    r"cpu_seconds=(\S+)\s+steps=(\d+)\s+evaluations=(\d+)\s+ls_runs=(\d+)\s+seed=(\d+)"
)
COST_RE = re.compile(r"cost=(\d+)\s+routes=(\d+)")
VAL_RE = re.compile(r"VALID cost=(\d+)\s+routes=(\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_test_instances() -> list[dict]:
    rows = []
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                rows.append(
                    {
                        "instance": row["instance"],
                        "group": row["group"],
                        "customers": int(row["customers"]),
                        "k_nominal": int(row["k_nominal"]),
                        "bks_cost": int(row["bks_cost"]),
                        "bks_routes": int(row["bks_routes"]),
                        "proven_optimal": row["proven_optimal"].lower() == "true",
                        "vrp_sha256": row["vrp_sha256"],
                        "sol_sha256": row["sol_sha256"],
                    }
                )
    assert len(rows) == 24, f"Expected 24 test instances, got {len(rows)}"
    return rows


def validate_sol(vrp_path: Path, sol_path: Path) -> tuple[int, int]:
    proc = subprocess.run(
        [str(EXE), "validate", str(vrp_path), str(sol_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    m = VAL_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Unexpected validate output for {sol_path}: {proc.stdout}")
    return int(m.group(1)), int(m.group(2))


def ensure_metadata(instances: list[dict], locked_cfg: dict) -> dict:
    meta_file = OUT_ROOT / "metadata.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    gxx_ver = subprocess.run(
        ["g++", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0].strip()

    ref_checks = []
    for inst in instances:
        iname = inst["instance"]
        vrp = DATA_DIR / f"{iname}.vrp"
        sol = DATA_DIR / f"{iname}.sol"
        vrp_hash = sha256_file(vrp)
        sol_hash = sha256_file(sol)
        if vrp_hash != inst["vrp_sha256"] or sol_hash != inst["sol_sha256"]:
            raise RuntimeError(f"Dataset SHA-256 mismatch on {iname}")
        v_cost, v_routes = validate_sol(vrp, sol)
        if v_cost != inst["bks_cost"] or v_routes != inst["bks_routes"]:
            raise RuntimeError(
                f"Reference BKS mismatch on {iname}: got {v_cost}/{v_routes}, expected {inst['bks_cost']}/{inst['bks_routes']}"
            )
        ref_checks.append(
            {
                "instance": iname,
                "vrp_sha256": vrp_hash,
                "sol_sha256": sol_hash,
                "bks_cost": v_cost,
                "bks_routes": v_routes,
                "validated": True,
            }
        )

    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit,
        "compiler": gxx_ver,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "seeds": TEST_SEEDS,
        "cpu_budget_seconds": CPU_BUDGET,
        "milestones": MILESTONES,
        "locked_config": locked_cfg,
        "reference_bks_validated": len(ref_checks),
        "references": ref_checks,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_single(
    method_name: str,
    inst: dict,
    base_args: list[str],
    seed: int | None,
) -> dict:
    iname = inst["instance"]
    bks = inst["bks_cost"]
    vrp_path = DATA_DIR / f"{iname}.vrp"
    mdir = OUT_ROOT / method_name
    mdir.mkdir(parents=True, exist_ok=True)

    if seed is None:
        stem = iname
        sol_path = mdir / f"{stem}.sol"
        meta_path = mdir / f"{stem}.meta.json"
        if meta_path.exists() and sol_path.exists():
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached.get("validated") is True:
                return cached

        proc = subprocess.run(
            [str(EXE), "solve", str(vrp_path), "--out", str(sol_path), *base_args],
            check=True,
            capture_output=True,
            text=True,
        )
        m_cost = COST_RE.search(proc.stdout)
        v_cost, v_routes = validate_sol(vrp_path, sol_path)
        if not m_cost or v_cost != int(m_cost.group(1)):
            raise RuntimeError(f"Cost mismatch for {method_name} {iname}")
        rec = {
            "method": method_name,
            "instance": iname,
            "group": inst["group"],
            "customers": inst["customers"],
            "bks_cost": bks,
            "bks_routes": inst["bks_routes"],
            "proven_optimal": inst["proven_optimal"],
            "seed": None,
            "cost": v_cost,
            "routes": v_routes,
            "gap_pct": 100.0 * (v_cost - bks) / bks,
            "cpu_seconds": None,
            "steps": None,
            "evaluations": None,
            "ls_runs": None,
            "validated": True,
            "milestones": {
                m: {"reached": True, "cost": v_cost, "routes": v_routes, "gap_pct": 100.0 * (v_cost - bks) / bks, "cpu_seconds": 0.0, "validated": True}
                for m in MILESTONES
            },
        }
        meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec

    stem = f"{iname}_s{seed}"
    sol_path = mdir / f"{stem}.sol"
    log_path = mdir / f"{stem}.csv"
    meta_path = mdir / f"{stem}.meta.json"
    ms_prefix = mdir / stem
    ms_csv_path = Path(f"{ms_prefix}_milestones.csv")

    if meta_path.exists() and sol_path.exists() and ms_csv_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached.get("validated") is True:
            return cached

    cmd = [
        str(EXE),
        "solve",
        str(vrp_path),
        "--out",
        str(sol_path),
        *base_args,
        "--seed",
        str(seed),
        "--cpu-seconds",
        f"{CPU_BUDGET}",
        "--milestones",
        ",".join(MILESTONES),
        "--milestone-prefix",
        str(ms_prefix),
        "--log",
        str(log_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)

    m_cost = COST_RE.search(proc.stdout)
    m_met = METRICS_RE.search(proc.stdout)
    v_cost, v_routes = validate_sol(vrp_path, sol_path)
    if not m_cost or not m_met or v_cost != int(m_cost.group(1)):
        raise RuntimeError(f"Output mismatch for {method_name} {iname} s{seed}: {proc.stdout}")

    ms_data = {}
    prev_ms_cost = None
    with ms_csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tok = row["milestone_seconds"]
            reached = row["reached"] == "1"
            if not reached:
                ms_data[tok] = {"reached": False, "validated": False}
                continue
            ms_sol = Path(row["sol_path"])
            ms_t = float(row["cpu_seconds"])
            ms_rep_cost = int(row["cost"])
            if ms_t > float(tok) + 1e-12:
                raise RuntimeError(f"Milestone timestamp overshoot on {iname} s{seed}@{tok}s: {ms_t}")
            mv_cost, mv_routes = validate_sol(vrp_path, ms_sol)
            if mv_cost != ms_rep_cost:
                raise RuntimeError(f"Milestone cost mismatch on {iname} s{seed}@{tok}s")
            if prev_ms_cost is not None and mv_cost > prev_ms_cost:
                raise RuntimeError(f"Non-monotonic milestone cost on {iname} s{seed}@{tok}s")
            prev_ms_cost = mv_cost
            ms_data[tok] = {
                "reached": True,
                "step": int(row["step"]),
                "cpu_seconds": ms_t,
                "cost": mv_cost,
                "routes": mv_routes,
                "gap_pct": 100.0 * (mv_cost - bks) / bks,
                "validated": True,
                "sol_path": str(ms_sol),
            }

    if prev_ms_cost is not None and v_cost > prev_ms_cost:
        raise RuntimeError(f"Final cost {v_cost} > last milestone {prev_ms_cost}")

    rec = {
        "method": method_name,
        "instance": iname,
        "group": inst["group"],
        "customers": inst["customers"],
        "bks_cost": bks,
        "bks_routes": inst["bks_routes"],
        "proven_optimal": inst["proven_optimal"],
        "seed": seed,
        "cost": v_cost,
        "routes": v_routes,
        "gap_pct": 100.0 * (v_cost - bks) / bks,
        "cpu_seconds": float(m_met.group(1)),
        "steps": int(m_met.group(2)),
        "evaluations": int(m_met.group(3)),
        "ls_runs": int(m_met.group(4)),
        "validated": True,
        "milestones": ms_data,
    }
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def finalize_outputs(instances: list[dict]) -> None:
    all_rows = []
    total_sols = 0
    failed_sols = 0
    for meta_path in sorted(OUT_ROOT.glob("*/*.meta.json")):
        rec = json.loads(meta_path.read_text(encoding="utf-8"))
        if rec.get("validated"):
            total_sols += 1
        else:
            failed_sols += 1
        ms = rec.get("milestones", {})
        if rec["seed"] is not None:
            for m in MILESTONES:
                if ms.get(m, {}).get("reached"):
                    if ms[m].get("validated"):
                        total_sols += 1
                    else:
                        failed_sols += 1
        row = {
            "method": rec["method"],
            "instance": rec["instance"],
            "group": rec["group"],
            "customers": rec["customers"],
            "bks_cost": rec["bks_cost"],
            "bks_routes": rec["bks_routes"],
            "proven_optimal": rec["proven_optimal"],
            "seed": rec["seed"] if rec["seed"] is not None else "",
            "final_cost": rec["cost"],
            "final_routes": rec["routes"],
            "final_gap_pct": f"{rec['gap_pct']:.6f}",
            "cpu_seconds": rec["cpu_seconds"] if rec["cpu_seconds"] is not None else "",
            "steps": rec["steps"] if rec["steps"] is not None else "",
            "evaluations": rec["evaluations"] if rec["evaluations"] is not None else "",
            "ls_runs": rec["ls_runs"] if rec["ls_runs"] is not None else "",
            "validated": rec["validated"],
        }
        for m in MILESTONES:
            md = ms.get(m, {})
            row[f"cost_{m}s"] = md.get("cost", "")
            row[f"routes_{m}s"] = md.get("routes", "")
            row[f"gap_{m}s_pct"] = f"{md['gap_pct']:.6f}" if "gap_pct" in md else ""
            row[f"cpu_{m}s"] = md.get("cpu_seconds", "")
        all_rows.append(row)

    if not all_rows:
        return

    csv_path = OUT_ROOT / "all_runs.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    val_summary = {
        "total_runs": len(all_rows),
        "total_validated_sol_files": total_sols,
        "failed": failed_sols,
        "methods": sorted({r["method"] for r in all_rows}),
        "instances": len({r["instance"] for r in all_rows}),
    }
    (OUT_ROOT / "validation_summary.json").write_text(
        json.dumps(val_summary, indent=2), encoding="utf-8"
    )
    print(f"Finalized {len(all_rows)} runs, {total_sols} validated .sol files, failed={failed_sols}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["savings", "ga", "multistart", "ma_w11", "all"],
        default="all",
    )
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    instances = load_test_instances()

    if args.finalize_only:
        finalize_outputs(instances)
        return 0

    if not LOCKED_CONFIG.exists():
        raise RuntimeError(f"Missing locked config: {LOCKED_CONFIG}")
    locked_cfg = json.loads(LOCKED_CONFIG.read_text(encoding="utf-8"))
    ensure_metadata(instances, locked_cfg)

    method_specs = {
        "savings": (["--method", "savings"], None),
        "ga": (
            ["--method", "ga", "--crossover", "ox", "--mutation", "swap", "--population", "24"],
            TEST_SEEDS,
        ),
        "multistart": (
            ["--method", "multistart", "--ls-mode", "extended", "--ls-cap", "0", "--neighbors", "20"],
            TEST_SEEDS,
        ),
        "ma_w11": (locked_cfg["cli_args"], TEST_SEEDS),
    }

    to_run = ["savings", "ga", "multistart", "ma_w11"] if args.method == "all" else [args.method]
    for mname in to_run:
        base_args, seeds = method_specs[mname]
        print(f"[test benchmark] running method={mname}...", flush=True)
        for idx, inst in enumerate(instances, start=1):
            if seeds is None:
                rec = run_single(mname, inst, base_args, None)
                print(
                    f"  [{idx:2d}/24] {inst['instance']}: cost={rec['cost']} gap={rec['gap_pct']:.3f}%",
                    flush=True,
                )
            else:
                gaps = []
                for seed in seeds:
                    rec = run_single(mname, inst, base_args, seed)
                    gaps.append(rec["gap_pct"])
                print(
                    f"  [{idx:2d}/24] {inst['instance']}: mean_gap={sum(gaps)/len(gaps):.3f}% "
                    f"min_gap={min(gaps):.3f}%",
                    flush=True,
                )

    finalize_outputs(instances)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
