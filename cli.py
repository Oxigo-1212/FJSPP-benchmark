"""FJSSP command line.

    python cli.py solve data/fjsplib/brandimarte/Mk01.fjs -s cpsat -t 30
    python cli.py bench data/fjsplib/brandimarte -t 300 -o results.csv
    python cli.py info  data/fjsplib/hurink/edata

Run `python cli.py COMMAND -h` for the options of each command.
"""

import argparse
import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

from problem import load_fjs
from limits import run_limited, run_solver
from problem import eligible, operations

from solvers import SOLVERS, get_solver, lower_bound, upper_bound, validate
from solvers.common import sequential_upper_bound
from encoders.roe import estimate2
from encoders.coe import estimate3
from encoders.dang import estimate_dang

LICENSE_ERRORS = ("size-limited license", "Promotional version", "Problem size limits", "ibm.biz/error1016")
BENCH_FIELDS = ["dataset", "instance", "jobs", "machines", "ops", "LB0", "UB_seq", "UB0", "ub_time",
                "solver", "config", "threads", "time_limit", "status", "makespan", "lower_bound",
                "build_time", "solve_time", "total_time", "n_vars", "n_constraints", "sat_calls", "valid", "note",
                "peak_mem_gb"]


# --- helpers -----------------------------------------------------------------------

def instance_files(paths: list[str]) -> list[Path]:
    """.fjs files from a mix of files and folders (folders are searched recursively)."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(p.rglob("*.fjs"))
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"not found: {p}")
    if not files:
        sys.exit("no .fjs files found")
    return files


def time_limit(text: str) -> float | None:
    """-t value: seconds, or 0 / 'none' for no limit."""
    if text.lower() in ("0", "none", "inf"):
        return None
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("time limit must be >= 0")
    return value or None


def sat_options(args, backend: str | None = None) -> dict:
    return dict(backend=backend or args.backend, search=args.search, amo=args.amo, incremental=not args.non_incremental,
                encoding=args.encoding, fixed_durations=args.fixed_durations, base=args.base,
                lb=args.lb, ub=args.ub_rand)


def thread_options(name: str, threads: int) -> dict:
    """Thread count for CP / MIP solvers (0 = the solver's default, all cores). SAT is single-threaded."""
    if not threads or name == "sat":
        return {}
    return {"workers": threads} if name in ("cpsat", "cplex-cp") else {"threads": threads}


def sat_config(opts: dict) -> str:
    return (f"{opts['backend']},{opts['amo']},{opts['search']},"
            f"{'incremental' if opts['incremental'] else 'non-incremental'},{opts['encoding']}"
            + (",fixdur" if opts["fixed_durations"] and opts["encoding"] in ("roe", "coe") else "")
            + (f",base={opts['base']}" if opts["base"] else "")
            + (",lb=jps" if opts["lb"] == "jps" else "") + (f",ub=rand{opts['ub']}" if opts["ub"] else ""))


def sat_clause_estimate(inst, opts: dict | None = None) -> float:
    """Rough clause count of the encoding at H = UB, dominated by S7 (2 per shared machine per t)."""
    H = upper_bound(inst)
    if opts and opts.get("encoding") == "coe":
        return estimate3(inst, H, opts.get("base", 0))
    if opts and opts.get("encoding") == "dang":
        return estimate_dang(inst, H)[1]
    if opts and opts.get("encoding") == "roe":
        return estimate2(inst, H)
    ms = {op: {k for k, _ in eligible(inst.jobs[op[0]], op[1])} for op in operations(inst)}
    pairs = sum(len(ms[a] & ms[b]) for a, b in combinations(ms, 2))
    return 2 * pairs * (H + 1) + (H + 1) * sum(2 + 2 * len(m) for m in ms.values())


class _Done(Exception):
    """The run ended without a result (memout or timeout kill); its row is already filled."""


def error_note(e: Exception) -> str:
    text = str(e).strip()
    if any(s in text for s in LICENSE_ERRORS):
        return "license size limit"
    return (text.splitlines()[-1] if text else type(e).__name__)[:100]


def add_sat_args(p: argparse.ArgumentParser, many_backends: bool) -> None:
    g = p.add_argument_group("SAT options")
    if many_backends:
        g.add_argument("--sat-backends", nargs="+", default=["cadical195"], metavar="NAME",
                       help="SAT backends to run (default cadical195)")
    else:
        g.add_argument("--backend", default="cadical195",
                       help="SAT backend: cadical195, glucose4, cryptominisat, minisat22, ... (default cadical195)")
    g.add_argument("--search", choices=["binary", "descent"], default="binary",
                   help="makespan search: binary, or descent from the best schedule (default binary)")
    g.add_argument("--amo", choices=["binary", "seqcounter", "commander", "product"], default="seqcounter",
                   help="at-most-one encoding (default seqcounter)")
    g.add_argument("--non-incremental", action="store_true",
                   help="build a new formula and solver for every bound instead of incremental SAT")
    g.add_argument("--encoding", choices=["org", "roe", "coe", "dang"], default="org",
                   help="org: S1-S7; roe: with rules R1-R3; coe: compact order encoding; "
                        "dang: model of Dang et al. (2026) with one factory (default org)")
    g.add_argument("--fixed-durations", action="store_true",
                   help="roe, coe: write C = S + p for machine-independent durations, without completion "
                        "variables (equivalent shortcut used in the reported runs)")
    g.add_argument("--lb", choices=["basic", "jps"], default="basic",
                   help="initial lower bound: basic (Section 4.1) or jps (also the one-machine bound LB+)")
    g.add_argument("--ub-rand", type=float, default=0.0, metavar="SEC",
                   help="initial upper bound: also run randomized list scheduling for SEC seconds (counted in the limit)")
    g.add_argument("--base", type=float, default=0,
                   help="coe: base of the two digits; 0 = floor(sqrt(widest window)) + 1, a negative value -s "
                        "means s x that (default 0)")


# --- solve ---------------------------------------------------------------------------

def cmd_solve(args) -> None:
    path = instance_files([args.instance])[0]
    inst = load_fjs(path)
    opts = sat_options(args) if args.solver == "sat" else thread_options(args.solver, args.threads)
    try:
        r = get_solver(args.solver)(inst, time_limit=args.time_limit, **opts)
    except Exception as e:
        sys.exit(f"{args.solver} failed: {error_note(e)}")
    errors = validate(inst, r.schedule) if r.schedule else []

    if args.json:
        out = dict(instance=path.stem, solver=r.solver, status=r.status, makespan=r.makespan,
                   lower_bound=r.lower_bound, build_time=r.build_time, solve_time=r.solve_time,
                   total_time=r.total_time, n_vars=r.n_vars, n_constraints=r.n_constraints,
                   valid=not errors if r.schedule else None,
                   schedule=[dict(job=i + 1, op=j + 1, machine=k + 1, start=s, end=c)
                             for (i, j), (k, s, c) in sorted(r.schedule.items())] if r.schedule else None)
        print(json.dumps(out, indent=2))
        return

    print(f"instance   {path.stem}  ({len(inst.jobs)} jobs, {inst.n_machines} machines, {len(operations(inst))} ops)")
    print(f"solver     {r.solver}")
    print(f"status     {r.status}")
    print(f"makespan   {r.makespan}   (lower bound {r.lower_bound})")
    print(f"time       build {r.build_time:.2f}s + solve {r.solve_time:.2f}s = {r.total_time:.2f}s")
    print(f"size       {r.n_vars} variables, {r.n_constraints} {'clauses' if args.solver == 'sat' else 'constraints'}")
    if r.schedule:
        print(f"valid      {'yes' if not errors else 'NO'}")
        for e in errors:
            print(f"  ! {e}")
    if r.schedule and not args.quiet:
        print("\nschedule (jobs, operations and machines numbered from 1; O<job>.<op> [start, end))")
        by_machine: dict[int, list] = {}
        for (i, j), (k, s, c) in r.schedule.items():
            by_machine.setdefault(k, []).append((s, c, i, j))
        width = len(str(inst.n_machines))
        for k in range(inst.n_machines):
            items = sorted(by_machine.get(k, []))
            line = "  ".join(f"O{i + 1}.{j + 1}[{s},{c})" for s, c, i, j in items) or "(idle)"
            print(f"  M{k + 1:<{width}}  {line}")
    if errors:
        sys.exit(1)


# --- bench ---------------------------------------------------------------------------

def cmd_bench(args) -> None:
    runs = []
    for name in args.solvers:
        if name == "sat":
            runs += [(f"sat[{b}]", "sat", sat_options(args, b)) for b in args.sat_backends]
        else:
            runs.append((name, name, thread_options(name, args.threads)))

    files = instance_files(args.instances)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept, done = [], set()
    if args.resume and out.is_file():  # keep finished rows, rerun the ones that errored
        with open(out, newline="") as f:
            kept = [r for r in csv.DictReader(f) if r.get("status") not in ("error", None, "")]
        done = {(r["dataset"], r["instance"], r["solver"]) for r in kept}
        print(f"resume: {len(done)} runs already in {out}", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, BENCH_FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in BENCH_FIELDS} for r in kept)
        f.flush()
        for path in files:
            dataset = path.parent.name
            todo = [run for run in runs if (dataset, path.stem, run[0]) not in done]
            if not todo:
                continue
            inst = load_fjs(path)
            t0 = time.perf_counter()
            ub = upper_bound(inst)
            ub_time = time.perf_counter() - t0
            base = dict(dataset=dataset, instance=path.stem, jobs=len(inst.jobs), machines=inst.n_machines,
                        ops=len(operations(inst)), LB0=lower_bound(inst), UB_seq=sequential_upper_bound(inst),
                        UB0=ub, ub_time=f"{ub_time:.4f}",
                        time_limit=args.time_limit if args.time_limit is not None else "none")
            for label, name, opts in todo:
                row = dict(base, solver=label, config=sat_config(opts) if name == "sat" else "",
                           threads=1 if name == "sat" else (args.threads or "default"))
                est = sat_clause_estimate(inst, opts) if name == "sat" and args.max_sat_clauses else 0
                if name == "sat" and args.max_sat_clauses and est > args.max_sat_clauses:
                    row.update(status="skipped", note=f"~{est / 1e6:.0f}M clauses")
                else:
                    try:
                        if args.isolate or args.mem_limit:
                            grace = args.grace if args.grace is not None else \
                                max(10.0, 0.1 * (args.time_limit or 0))
                            kind, r, elapsed, peak = run_limited(
                                run_solver, (name, str(path), args.time_limit, opts), {}, args.time_limit,
                                args.mem_limit * 2**30 if args.mem_limit else None, grace)
                            row["peak_mem_gb"] = f"{peak / 2**30:.2f}"
                            if kind in ("memout", "timeout"):
                                row.update(status=kind, total_time=f"{elapsed:.2f}", note=r)
                                raise _Done
                            if kind == "error":
                                raise r
                        else:
                            r = get_solver(name)(inst, time_limit=args.time_limit, **opts)
                        row.update(status=r.status, makespan=r.makespan, lower_bound=r.lower_bound,
                                   build_time=f"{r.build_time:.2f}", solve_time=f"{r.solve_time:.2f}",
                                   total_time=f"{r.total_time:.2f}", n_vars=r.n_vars, n_constraints=r.n_constraints,
                                   sat_calls=r.extra.get("sat_calls", ""),
                                   valid=(not validate(inst, r.schedule)) if r.schedule else "")
                    except _Done:
                        pass
                    except Exception as e:
                        row.update(status="error", note=error_note(e))
                w.writerow(row)
                f.flush()
                print(f"{dataset:11} {row['instance']:10} {label:14} {row['status']:9} "
                      f"makespan={row.get('makespan', '-')!s:6} lb={row.get('lower_bound', '-')!s:6} "
                      f"t={row.get('total_time', '-')!s:7} valid={row.get('valid', '-')} {row.get('note', '')}",
                      flush=True)
    print(f"wrote {out}")


# --- info ----------------------------------------------------------------------------

def cmd_info(args) -> None:
    print(f"{'instance':12} {'jobs':>5} {'mach':>5} {'ops':>5} {'flex':>5} {'LB':>6} {'UB_seq':>7} {'UB':>7}")
    for path in instance_files(args.instances):
        inst = load_fjs(path)
        ops = operations(inst)
        flex = sum(len(eligible(inst.jobs[i], j)) for i, j in ops) / len(ops)
        print(f"{path.stem:12} {len(inst.jobs):>5} {inst.n_machines:>5} {len(ops):>5} {flex:>5.2f} "
              f"{lower_bound(inst):>6} {sequential_upper_bound(inst):>7} {upper_bound(inst):>7}")


# --- entry point ---------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cli.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="solve one instance and print the schedule")
    p.add_argument("instance", help=".fjs file")
    p.add_argument("-s", "--solver", choices=list(SOLVERS), default="cpsat", help="default cpsat")
    p.add_argument("-t", "--time-limit", type=time_limit, default=60, help="seconds, 0 for no limit (default 60)")
    p.add_argument("-q", "--quiet", action="store_true", help="summary only, no schedule")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--threads", type=int, default=1, help="threads for CP / MIP solvers, 0 = solver default (default 1)")
    add_sat_args(p, many_backends=False)
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("bench", help="run solvers on many instances and write a CSV")
    p.add_argument("instances", nargs="+", help=".fjs files or folders (searched recursively)")
    p.add_argument("-s", "--solvers", nargs="+", choices=list(SOLVERS), default=list(SOLVERS), help="default all")
    p.add_argument("-t", "--time-limit", type=time_limit, default=300,
                   help="seconds per run, 0 for no limit (default 300)")
    p.add_argument("--threads", type=int, default=1, help="threads for CP / MIP solvers, 0 = solver default (default 1)")
    p.add_argument("--resume", action="store_true",
                   help="keep the finished rows of an existing --out file and run only the missing ones")
    p.add_argument("-o", "--out", default="results.csv", help="CSV output (default results.csv)")
    p.add_argument("--max-sat-clauses", type=float, default=30e6,
                   help="skip SAT above this estimated CNF size (default 30M; 0: never skip)")
    p.add_argument("--mem-limit", type=float, default=0, metavar="GB",
                   help="run each solver in its own process and stop it above this memory (status memout); "
                        "default 0: no limit, same process")
    p.add_argument("--isolate", action="store_true", help="run each solver in its own process (implied by --mem-limit)")
    p.add_argument("--grace", type=float, default=None,
                   help="isolated runs: kill a run at time limit + grace seconds (status timeout); "
                        "default max(10, 10%% of the time limit)")
    add_sat_args(p, many_backends=True)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("info", help="size, flexibility and bounds of instances")
    p.add_argument("instances", nargs="+", help=".fjs files or folders")
    p.set_defaults(func=cmd_info)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
