# FJSSP-SAT

Code and results of the report *Reduced and Compact SAT Encodings for the Flexible Job Shop
Scheduling Problem*: the SAT approach SAT-FJSS (encodings ORG, ROE and COE with incremental SAT)
and the CP / MIP baselines, evaluated on the 247 FJSPLIB instances.

## Layout

| Path | Content | Report |
|---|---|---|
| `problem.py` | instance, operations, reader of the `.fjs` format | Section 3 |
| `encoders/org.py` | ORG: order encoding with machine-assignment variables (S1-S7) | Section 5 |
| `encoders/roe.py` | ROE: ORG with the reduction rules R1-R3 | Section 5.5 |
| `encoders/coe.py` | COE: compact order encoding of the time variables | Section 6, Appendix A |
| `encoders/dang.py` | SAT model of Dang et al. (2026) with one factory | Section 8.3 |
| `solvers/sat.py` | makespan search (binary or descent), incremental / non-incremental SAT | Section 7 |
| `solvers/backend.py` | SAT solvers through PySAT (CaDiCaL in conflict-budget slices) | Section 7.2 |
| `solvers/common.py` | bounds (LB, LB+, dispatching and randomized UB), validator | Section 4 |
| `solvers/cpsat.py`, `cplex_cp.py` | CP interval model (OR-Tools CP-SAT, CP Optimizer) | Section 8.1 |
| `solvers/gurobi_mip.py`, `cplex_mip.py` | MIP big-M model (Gurobi, CPLEX) | Section 8.2 |
| `cli.py` | command line: `solve`, `bench`, `info` | |
| `run_sat.py`, `run_baselines.py` | the experiments of Section 9 | Section 9 |
| `limits.py` | one process per run, time and memory limits | |
| `tests/` | every encoding is checked against ORG and against known optima | |
| `data/fjsplib/` | Brandimarte, Hurink (edata, rdata, vdata), Barnes, Dauzère-Pérès-Paulli | Table 8 |
| `results/` | result CSVs | Section 9, Appendix B |

## Setup and tests

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Gurobi and CPLEX need academic licenses for the larger instances; without them their tests are
skipped.

## Command line

```bash
python cli.py solve data/fjsplib/brandimarte/Mk01.fjs -s sat --encoding coe --search descent --lb jps --ub-rand 2 -t 60
python cli.py solve data/fjsplib/brandimarte/Mk01.fjs -s cpsat -t 60
python cli.py info  data/fjsplib/hurink/edata
```

`solve` prints the status, makespan, lower bound, formula size and the schedule per machine.
SAT options: `--encoding {org,roe,coe,dang}`, `--search {binary,descent}`, `--amo
{seqcounter,binary,commander,product}`, `--backend` (default `cadical195`), `--non-incremental`,
`--lb {basic,jps}`, `--ub-rand SEC`, `--fixed-durations` (roe, coe: write C = S + p when an operation has the same duration on all its
machines; equivalent, only the formula size changes; used in the reported runs, so `run_sat.py` passes it).

## Experiments

```bash
python run_sat.py --smoke && python run_sat.py          # SAT configurations (Table 9)
python run_baselines.py --smoke && python run_baselines.py   # CP-SAT, CP Optimizer, CPLEX, Gurobi
```

Every run has 300 s and one thread; four runs are executed in parallel. A SAT run is skipped above
30 million estimated clauses. Both scripts can be restarted after an interruption and only redo the
missing runs. The configuration names in `run_sat.py` are those of the report (ROE, ROE-FULL, COE-FULL,
ORG-FULL, ROE-BIN, ORG-BIN, DANG-FULL, ROE-noUB, ROE-noLB, ROE-AMO-BIN/CMD/PRD, ROE-GLU,
ROE-NONINC).

## Results of the report

| File | Content |
|---|---|
| `results/baselines.csv` | CP-SAT, CP Optimizer, CPLEX MIP and Gurobi on the 247 instances (988 runs) |
| `results/sat.csv` | every SAT configuration of the report (2,408 runs); `config_name` is the name used in the report, `options` the exact solver options |

All runs: AMD Ryzen 7 8845HS, 32 GB, Windows 11, Python 3.14, PySAT 1.9 (CaDiCaL 1.9.5), 300 s,
one thread. Status `optimal` means the makespan is proved optimal; `skipped` means the formula was
above 30 million estimated clauses; `lower_bound` is the best lower bound proved within the time
limit. Every schedule was checked by the validator in `solvers/common.py`.
