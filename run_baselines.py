"""CP and MIP baselines of the report: CP-SAT, CP Optimizer, CPLEX MIP and Gurobi on every
dataset, split over parallel shards.

    python run_baselines.py --smoke       # 1. check solvers and licenses (about 3 minutes)
    python run_baselines.py               # 2. full run (resumable: run it again after a crash)
    python run_baselines.py --merge-only  # 3. rebuild results/baselines.csv and the summary

Each shard is one `cli.py bench` process with its own CSV (results/shard_<k>.csv) and log
(results/logs/shard_<k>.log). Instances are dealt to shards largest first, so the shards
finish at about the same time. Every solver runs with 1 thread, so the shards do not compete
for cores. Re-running the same command resumes: finished runs are kept, errors are redone.
"""

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ["brandimarte", "barnes", "dauzere", "hurink/edata", "hurink/rdata", "hurink/vdata"]
SOLVER_ORDER = ["cpsat", "cplex-cp", "gurobi-mip", "cplex-mip"]
PACKAGES = ["python-sat", "ortools", "gurobipy", "cplex", "docplex"]


def instance_files(data: Path) -> list[Path]:
    files = []
    for d in DATASETS:
        found = sorted((data / d).glob("*.fjs"))
        if not found:
            sys.exit(f"no .fjs files in {data / d}: unzip the dataset archive into {data}")
        files += found
    return files


def size(path: Path) -> int:
    """Number of operations times average flexibility: a rough difficulty for load balancing."""
    sys.path.insert(0, str(ROOT))
    from problem import load_fjs
    from problem import eligible, operations

    inst = load_fjs(path)
    return sum(len(eligible(inst.jobs[i], j)) for i, j in operations(inst))


def bench_cmd(files: list[Path], out: Path, args) -> list[str]:
    return [sys.executable, str(ROOT / "cli.py"), "bench", *map(str, files), "-o", str(out),
            "-s", *SOLVER_ORDER, "-t", str(args.time_limit), "--threads", str(args.threads),
            "--max-sat-clauses", str(args.max_sat_clauses), "--resume"]


def write_environment(out_dir: Path, args) -> None:
    lines = [f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"platform: {platform.platform()}",
             f"processor: {platform.processor()}",
             f"cpu_count: {os.cpu_count()}",
             f"python: {sys.version.split()[0]}",
             f"time_limit: {args.time_limit}",
             f"threads: {args.threads}",
             f"shards: {args.shards}",
             f"max_sat_clauses: {args.max_sat_clauses}"]
    version = ROOT / "VERSION"
    if version.is_file():
        lines.append(f"code: {version.read_text().strip()}")
    for p in PACKAGES:
        try:
            lines.append(f"{p}: {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{p}: NOT INSTALLED")
    (out_dir / "environment.txt").write_text("\n".join(lines) + "\n")


def run_shards(files: list[Path], args) -> None:
    out_dir = Path(args.out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    write_environment(out_dir, args)

    ordered = sorted(files, key=size, reverse=True)
    shards = [ordered[k::args.shards] for k in range(args.shards)]
    procs = []
    for k, part in enumerate(shards):
        if not part:
            continue
        part.sort(key=lambda p: (DATASETS.index(p.parent.relative_to(Path(args.data)).as_posix()), p.stem))
        log = open(out_dir / "logs" / f"shard_{k}.log", "a", encoding="utf-8")
        cmd = bench_cmd(part, out_dir / f"shard_{k}.csv", args)
        procs.append((k, len(part), log, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
        print(f"shard {k}: {len(part)} instances -> {out_dir / f'shard_{k}.csv'}")
    print(f"started {len(procs)} shards at {time.strftime('%H:%M:%S')}; follow results/logs/shard_*.log")

    start = time.time()
    for k, n, log, p in procs:
        code = p.wait()
        log.close()
        print(f"shard {k} finished with exit code {code} after {(time.time() - start) / 3600:.1f} h")


def merge(args) -> list[dict]:
    out_dir = Path(args.out)
    rows = []
    for f in sorted(out_dir.glob("shard_*.csv")):
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"no shard CSVs in {out_dir}")
    ds_order = {d.split("/")[-1]: i for i, d in enumerate(DATASETS)}
    rows.sort(key=lambda r: (ds_order.get(r["dataset"], 99), r["instance"],
                             SOLVER_ORDER.index(r["solver"]) if r["solver"] in SOLVER_ORDER else 99))
    with open(out_dir / "baselines.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(rows: list[dict], args) -> bool:
    """Print and save a status table per dataset and solver; return True when nothing went wrong."""
    expected = {(f.parent.name, f.stem) for f in instance_files(Path(args.data))}
    table: dict[tuple, Counter] = defaultdict(Counter)
    problems = []
    seen = defaultdict(set)
    for r in rows:
        table[r["dataset"], r["solver"]][r["status"]] += 1
        seen[r["solver"]].add((r["dataset"], r["instance"]))
        if r["status"] == "error":
            problems.append(f"ERROR   {r['dataset']}/{r['instance']} {r['solver']}: {r['note']}")
        elif r["status"] in ("optimal", "feasible") and r["valid"] != "True":
            problems.append(f"INVALID {r['dataset']}/{r['instance']} {r['solver']}")
    for solver in SOLVER_ORDER:
        missing = expected - seen[solver]
        if missing:
            problems.append(f"MISSING {solver}: {len(missing)} instances not run, e.g. {sorted(missing)[:3]}")
    by_inst = defaultdict(set)
    for r in rows:
        if r["status"] == "optimal":
            by_inst[r["dataset"], r["instance"]].add(r["makespan"])
    for key, values in by_inst.items():
        if len(values) > 1:
            problems.append(f"DISAGREE {key[0]}/{key[1]}: solvers report different optima {sorted(values)}")

    statuses = ["optimal", "feasible", "timeout", "skipped", "error", "unknown"]
    lines = [f"{'dataset':12} {'solver':14} " + " ".join(f"{s:>8}" for s in statuses)]
    for (ds, solver), c in sorted(table.items(), key=lambda kv: (kv[0][0], SOLVER_ORDER.index(kv[0][1])
                                                                 if kv[0][1] in SOLVER_ORDER else 99)):
        lines.append(f"{ds:12} {solver:14} " + " ".join(f"{c[s]:>8}" for s in statuses))
    lines += ["", *(problems or ["no errors, no invalid schedules, no missing runs, optima agree"])]
    text = "\n".join(lines)
    print(text)
    (Path(args.out) / "summary.txt").write_text(text + "\n")
    return not problems


def smoke(args) -> None:
    """Mk01 and Mk03 with every solver for 30 s: catches missing packages and size-limited licenses."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "smoke.csv"
    if out.exists():
        out.unlink()
    files = [Path(args.data) / "brandimarte" / f for f in ("Mk01.fjs", "Mk03.fjs")]
    cmd = [sys.executable, str(ROOT / "cli.py"), "bench", *map(str, files), "-o", str(out), "-s", *SOLVER_ORDER, "-t", "30",
           "--threads", str(args.threads)]
    subprocess.run(cmd, cwd=ROOT, check=True)
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    bad = []
    for r in rows:
        if r["status"] == "error":
            hint = " -> install the FULL academic license" if "license" in r["note"] or "ibm.biz" in r["note"] else ""
            bad.append(f"{r['instance']} {r['solver']}: error {r['note']}{hint}")
        elif r["status"] in ("optimal", "feasible") and r["valid"] != "True":
            bad.append(f"{r['instance']} {r['solver']}: invalid schedule")
        elif r["instance"] == "Mk01" and r["status"] != "optimal":
            bad.append(f"Mk01 {r['solver']}: status {r['status']}, expected optimal (makespan 40)")
        elif r["instance"] == "Mk01" and r["makespan"] != "40":
            bad.append(f"Mk01 {r['solver']}: makespan {r['makespan']}, expected 40")
    solvers = {r["solver"] for r in rows}
    for s in SOLVER_ORDER:
        if s not in solvers:
            bad.append(f"{s}: did not run")
    print("\nSMOKE TEST " + ("PASSED" if not bad else "FAILED"))
    for b in bad:
        print("  " + b)
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "fjsplib"), help="dataset folder")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder")
    ap.add_argument("--shards", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("-t", "--time-limit", type=float, default=300, help="seconds per run (default 300)")
    ap.add_argument("--threads", type=int, default=1, help="threads per CP / MIP solver (default 1)")
    ap.add_argument("--max-sat-clauses", type=float, default=30e6, help="skip SAT above this CNF size (default 30M)")
    ap.add_argument("--smoke", action="store_true", help="only run the smoke test")
    ap.add_argument("--merge-only", action="store_true", help="only merge shard CSVs and print the summary")
    args = ap.parse_args()

    if args.smoke:
        smoke(args)
    if not args.merge_only:
        run_shards(instance_files(Path(args.data)), args)
    ok = summarize(merge(args), args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
