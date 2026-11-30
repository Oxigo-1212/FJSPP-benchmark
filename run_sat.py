"""SAT experiments of the report: every SAT configuration of Table 9, split over 4 parallel shards.

    python run_sat.py --smoke          # every configuration on Mk01, 30 s
    python run_sat.py                  # all configurations (resumable: run it again after a crash)
    python run_sat.py --merge-only     # rebuild results_sat/sat_all.csv and the summary

Settings of the report: 300 s per run, one thread, 4 parallel shards, SAT skipped above 30M
estimated clauses.  Part "all" runs on the 247 instances, part "sub" on the 97 instances of
Brandimarte, Barnes and Hurink edata.  The CP and MIP baselines are run by run_baselines.py.
"""

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_baselines import size, write_environment  # noqa: E402

CADICAL = ["--sat-backends", "cadical195"]
DESCENT = ["--search", "descent"]
BOUNDS = ["--lb", "jps", "--ub-rand", "2"]
ORG = CADICAL + ["--encoding", "org"]
# the reported runs used the equivalent fixed-duration shortcut (report: implementation note)
ROE = CADICAL + ["--encoding", "roe", "--fixed-durations"]
COE = CADICAL + ["--encoding", "coe", "--fixed-durations"]

# configuration name (as in the report) -> (part, cli.py options)
CONFIGS = {
    # ablation (Table 11): adding the components one at a time, and binary search
    "ORG-BIN":     ("all", ORG + ["--search", "binary"]),
    "ROE-BIN":     ("all", ROE + ["--search", "binary"]),
    "ROE":         ("all", ROE + DESCENT),
    "ROE-FULL":    ("all", ROE + DESCENT + BOUNDS),
    "COE-FULL":    ("all", COE + DESCENT + BOUNDS),
    "ORG-FULL":    ("all", ORG + DESCENT + BOUNDS),
    # comparison with the SAT model of Dang et al. (Table 14)
    "DANG-FULL":   ("all", CADICAL + ["--encoding", "dang"] + DESCENT + BOUNDS),
    # one component removed from ROE-FULL (Table 12)
    "ROE-noUB":    ("sub", ROE + DESCENT + ["--lb", "jps"]),
    "ROE-noLB":    ("sub", ROE + DESCENT + ["--ub-rand", "2"]),
    # other choices for ROE-FULL (Table 13)
    "ROE-AMO-BIN": ("sub", ROE + DESCENT + BOUNDS + ["--amo", "binary"]),
    "ROE-AMO-CMD": ("sub", ROE + DESCENT + BOUNDS + ["--amo", "commander"]),
    "ROE-AMO-PRD": ("sub", ROE + DESCENT + BOUNDS + ["--amo", "product"]),
    "ROE-GLU":     ("sub", ["--sat-backends", "glucose4", "--encoding", "roe", "--fixed-durations"] + DESCENT + BOUNDS),
    "ROE-NONINC":  ("sub", ROE + DESCENT + BOUNDS + ["--non-incremental"]),
}
PARTS = {
    "all": ["brandimarte", "barnes", "dauzere", "hurink/edata", "hurink/rdata", "hurink/vdata"],
    "sub": ["brandimarte", "barnes", "hurink/edata"],
}


def files_of(data: Path, sets: list[str]) -> list[Path]:
    files = []
    for d in sets:
        if d.endswith(".fjs"):              # a single instance
            if not (data / d).is_file():
                sys.exit(f"not found: {data / d}")
            files.append(data / d)
            continue
        found = sorted((data / d).glob("*.fjs"))
        if not found:
            sys.exit(f"no .fjs files in {data / d}")
        files += found
    return files


def bench_cmd(files, out: Path, cfg: str, time_limit: float, max_clauses: float, mem_limit: float,
              resume: bool = True):
    cmd = [sys.executable, str(ROOT / "cli.py"), "bench", *map(str, files), "-o", str(out), "-s", "sat",
           *CONFIGS[cfg][1], "-t", str(time_limit), "--max-sat-clauses", str(max_clauses),
           "--mem-limit", str(mem_limit)]
    return cmd + (["--resume"] if resume else [])



def run_config(cfg: str, files: list[Path], args) -> None:
    cdir = Path(args.out) / cfg
    (cdir / "logs").mkdir(parents=True, exist_ok=True)
    ordered = sorted(files, key=size, reverse=True)
    shards = [ordered[k::args.shards] for k in range(args.shards)]
    procs = []
    for k, part in enumerate(shards):
        if not part:
            continue
        log = open(cdir / "logs" / f"shard_{k}.log", "a", encoding="utf-8")
        cmd = bench_cmd(part, cdir / f"shard_{k}.csv", cfg, args.time_limit, args.max_sat_clauses, args.mem_limit)
        procs.append((k, log, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {cfg}: {len(files)} instances on {len(procs)} shards", flush=True)
    for k, log, p in procs:
        code = p.wait()
        log.close()
        if code:
            print(f"  shard {k} exit code {code}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {cfg} done in {(time.time() - start) / 3600:.2f} h", flush=True)


def merge(out_dir: Path) -> list[dict]:
    rows = []
    for cfg in CONFIGS:
        for f in sorted((out_dir / cfg).glob("shard_*.csv")):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    r["experiment"] = cfg
                    rows.append(r)
    if not rows:
        sys.exit(f"no result CSVs in {out_dir}")
    rows.sort(key=lambda r: (list(CONFIGS).index(r["experiment"]), r["dataset"], r["instance"]))
    with open(out_dir / "sat_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["experiment"] + [k for k in rows[0] if k != "experiment"])
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(rows: list[dict], args) -> bool:
    data = Path(args.data)
    problems, table, seen, optima = [], defaultdict(Counter), defaultdict(set), defaultdict(set)
    skipped = defaultdict(set)
    for r in rows:
        if r["status"] == "skipped":
            skipped[r["experiment"]].add((r["dataset"], r["instance"]))
        table[r["experiment"], r["dataset"]][r["status"]] += 1
        seen[r["experiment"]].add((r["dataset"], r["instance"]))
        if r["status"] == "error":
            problems.append(f"ERROR   {r['experiment']} {r['dataset']}/{r['instance']}: {r['note']}")
        elif r["status"] in ("optimal", "feasible") and r["valid"] != "True":
            problems.append(f"INVALID {r['experiment']} {r['dataset']}/{r['instance']}")
        if r["status"] == "optimal":
            optima[r["dataset"], r["instance"]].add(r["makespan"])
    for cfg, (part, _) in CONFIGS.items():
        if part not in args.parts or (args.configs and cfg not in args.configs):
            continue
        expected = {(f.parent.name, f.stem) for f in files_of(data, PARTS[part])}
        missing = expected - seen[cfg]
        if missing:
            problems.append(f"MISSING {cfg}: {len(missing)} instances not run yet, e.g. {sorted(missing)[:3]}")
    ref = Path(args.reference)
    if ref.is_file():
        with open(ref, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["status"] == "optimal":
                    optima[r["dataset"], r["instance"]].add(r["makespan"])
    else:
        problems.append(f"NOTE    reference file {ref} not found: optima only compared among these runs")
    for key, values in optima.items():
        if len(values) > 1:
            problems.append(f"DISAGREE {key[0]}/{key[1]}: different optimal makespans {sorted(values)}")
    statuses = ["optimal", "feasible", "timeout", "memout", "skipped", "error"]
    lines = [f"{'experiment':15} {'dataset':12} " + " ".join(f"{s:>8}" for s in statuses)]
    for (cfg, ds), c in sorted(table.items(), key=lambda kv: (list(CONFIGS).index(kv[0][0]), kv[0][1])):
        lines.append(f"{cfg:15} {ds:12} " + " ".join(f"{c[s]:>8}" for s in statuses))
    lines += ["", *(problems or ["no errors, no invalid schedules, no missing runs, optima agree"])]
    text = "\n".join(lines)
    print(text)
    (Path(args.out) / "summary_sat.txt").write_text(text + "\n")
    return not [p for p in problems if not p.startswith("NOTE")]


def smoke(args) -> None:
    """Every configuration on Mk01 for 30 s: must be optimal with makespan 40."""
    out = Path(args.out) / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    mk01 = Path(args.data) / "brandimarte" / "Mk01.fjs"
    bad = []
    for cfg in CONFIGS:
        if args.configs and cfg not in args.configs:
            continue
        path = out / f"{cfg}.csv"
        if path.exists():
            path.unlink()
        subprocess.run(bench_cmd([mk01], path, cfg, 30, args.max_sat_clauses, args.mem_limit, resume=False), cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL)
        with open(path, newline="") as fh:
            r = next(csv.DictReader(fh))
        print(f"  {cfg:15} {r['status']:9} makespan={r['makespan']:4} t={r['total_time']:>6}  {r['config']}")
        if r["status"] != "optimal" or r["makespan"] != "40" or r["valid"] != "True":
            bad.append(f"{cfg}: status {r['status']} makespan {r['makespan']} valid {r['valid']} {r['note']}")
    print("\nSAT SMOKE TEST " + ("PASSED" if not bad else "FAILED"))
    for b in bad:
        print("  " + b)
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "fjsplib"), help="dataset folder")
    ap.add_argument("--out", default=str(ROOT / "results_sat"), help="output folder")
    ap.add_argument("--reference", default=str(ROOT / "results" / "baselines.csv"),
                    help="CSV of the CP / MIP baselines, used to cross-check optima")
    ap.add_argument("--shards", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("-t", "--time-limit", type=float, default=300, help="seconds per run (default 300)")
    ap.add_argument("--max-sat-clauses", type=float, default=30e6,
                    help="skip SAT above this estimated CNF size (default 30M, as in the first SAT run)")
    ap.add_argument("--mem-limit", type=float, default=0, metavar="GB",
                    help="optional memory limit per run in GB (one process per run, status memout); "
                         "default 0: none, as in the first SAT run")
    ap.add_argument("--parts", nargs="+", choices=list(PARTS), default=["all", "sub"],
                    help="all: the 247 instances; sub: the 97 instances of Brandimarte, Barnes, edata (default both)")
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), help="only these configurations")
    ap.add_argument("--smoke", action="store_true", help="only run the smoke test")
    ap.add_argument("--merge-only", action="store_true", help="only merge the CSVs and print the summary")
    args = ap.parse_args()
    args.threads = 1  # recorded in environment.txt; SAT is single-threaded

    if args.smoke:
        smoke(args)
    if not args.merge_only:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        write_environment(Path(args.out), args)
        for cfg, (part, _) in CONFIGS.items():
            if part not in args.parts or (args.configs and cfg not in args.configs):
                continue
            run_config(cfg, files_of(Path(args.data), PARTS[part]), args)
    ok = summarize(merge(Path(args.out)), args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
