# Low-rank echo state networks: code and data

Code, protocol and result files for the manuscript

> J. Jeon and J. Kim, "Rank as a memory dial: structure and limits of low-rank echo state networks".

The reservoirs studied have a fixed random recurrent matrix of low rank, `W = U V^T`, and a ridge-regression readout:

    x[t+1] = (1 - a) x[t] + a tanh(sr W x[t] + Win [1; u[t]])

All experiments use synthetic time series generated from fixed seeds. No external data are needed.

## Contents

| Path | Content |
|---|---|
| `lrrc/reservoir.py` | Reservoir structures (low rank, sparse, dense, orthogonal, cycle, shaped latent matrix, no recurrence) and the echo state network |
| `lrrc/systems.py` | Generators of the tasks (maps, flows, Mackey-Glass, NARMA10, switching AR(1)) |
| `lrrc/experiment.py` | One run: data, reservoir, ridge readouts, scores |
| `PREREGISTRATION.md` | Protocol and its dated change log (English translation of the Korean original) |
| `sweep.py` | Selection on validation data (seeds 0-4) and evaluation on test data (seeds 100-129) |
| `analysis.py`, `analysis_e2.py`, `analysis_e3.py`, `analysis_e5.py` | Tables and paired tests computed from the run files |
| `theory_checks.py`, `paper_checks.py` | Numerical checks of the structural statements; run time per step |
| `mc_checks_v2.py`, `mc_verify.py` | Memory capacity, revised version (see "Revision of 16 December 2026" below) |
| `make_figures.py` | Figures, written to `figures/` |
| `pilot/` | Pilots mentioned in the protocol, and independent numerical checks of the proofs (`pilot/proofcheck/`) |
| `out/` | Run files and tables (see below) |

## Experiments and files

Every experiment has a tag that appears in the file names in `out/`.

| Tag | Experiment | Status |
|---|---|---|
| (none) | Main benchmark: eight tasks, fifteen reservoir variants | Confirmatory |
| `_ext` | E1: scalar observation of the Lorenz and Rossler flows | Exploratory |
| `_e2` | E2: low-rank reservoirs with a shaped latent matrix | Exploratory |
| `_e3` | E3: cycle reservoirs, delay-line features and nonlinear vector autoregression as further baselines | Exploratory |
| `_e5` | E5: rank and attractor dimension with the leak fixed at 1 | Exploratory |
| `_e5b` | E5b: the same with the leak selected on the grid | Exploratory |

For each tag:

- `select<tag>.csv`: one row per run and ridge value of the selection stage (validation scores).
- `selected_configs<tag>.csv`: the configuration chosen for each task and variant.
- `evaluate<tag>.csv`: one row per run of the evaluation stage (test scores, thirty seeds).
- `results<tag>.md`: the tables produced by the analysis scripts.

Further files: `confirmatory_A.csv` and `confirmatory_B.csv` (the 24 + 18 confirmatory comparisons with Holm-adjusted
p-values), `profile_*.csv` (score against rank), `configs_*.csv` (selected settings), `e2_*.csv`, `e3_*.csv`, `e5*_*.csv`
(exploratory tables), `theory_checks.json` and `paper_checks.json` (checks of the theory, timing, Lyapunov spectra),
`mc_checks_v2.json` and `mc_verify.json` (memory capacity, revised).

Track A is the one-step normalised root mean square error; track B is the valid prediction time of the free-running network.

### Terms in the files and in the manuscript

The file names, the protocol and the analysis scripts keep the names used when the runs were made. The revised
manuscript uses the following terms instead.

| In this repository | In the manuscript |
|---|---|
| track A | one-step score (one-step NRMSE) |
| track B | valid prediction time (VPT) |
| shaped latent matrix (`lowrank_orth`, `lowrank_cycle`) | low-rank reservoir with $W = QAQ^\top$ |
| necessary rank | lower bound on the rank |

## Reproducing

Python 3.12 with the packages in `requirements.txt`. The results were produced with numpy 2.5, scipy 1.18, pandas 3.1
and matplotlib 3.11 on Windows.

    python smoke.py                   # quick sanity run, about one minute

    python sweep.py select 12         # main benchmark, selection stage, 12 processes
    python sweep.py evaluate 12       # main benchmark, evaluation stage
    python analysis.py                # confirmatory tables

    python sweep.py select 12 _ext    # exploratory experiments: select, then evaluate, with the tag
    python sweep.py evaluate 12 _ext
    python analysis_e2.py             # after the runs with tags _ext and _e2
    python analysis_e3.py             # after the runs with tag _e3
    python analysis_e5.py _e5b        # after the runs with tag _e5 or _e5b

    python theory_checks.py
    python mc_checks_v2.py            # memory capacity, lags 0-400, with the Krylov dimension
    python mc_verify.py               # exact-arithmetic and sensitivity checks of the memory capacity
    python paper_checks.py            # includes timing at N = 8000 and takes several minutes
    python make_figures.py

The sweeps are resumable: runs already present in `out/` are skipped. To recompute from scratch, delete the
corresponding CSV files first. The analysis scripts only read the files in `out/`; running them on the stored files
reproduces the tables.

## Notes

- The protocol was written before the corresponding runs and was not deposited in a public registry. Its change log
  records every later addition, including experiments designed after earlier results had been seen.
- The run time per step in `paper_checks.json` depends on the machine.

## Revision of 16 December 2026

The memory-capacity check was revised after reading Ballarin, Grigoryeva and Ortega, "Memory of recurrent networks:
Do we compute it right?" (JMLR 25(243), 2024) and "Memory capacity of nonlinear recurrent networks: Is it informative?"
(arXiv:2502.04832). The earlier files are kept unchanged.

- `theory_checks.py` (T3) summed the squared correlations over lags 1-400, while the manuscript defines the memory
  capacity from lag 0. `mc_checks_v2.py` repeats T3 with lags 0-400 and otherwise identical settings, and adds the
  dimension of the Krylov space computed by Arnoldi iteration. That dimension equals the exact linear memory capacity:
  r + 1 for the low-rank reservoirs and N = 500 for the full-rank ones.
- The plug-in estimates fall far below these exact values for r >= 50 and for the full-rank reservoirs. As explained by
  Ballarin et al., the gap is numerical. `mc_verify.py` checks the rank r + 1 in exact rational arithmetic for small
  networks and measures how the estimates depend on the pseudo-inverse cutoff.
- `pilot/latent_design_mc_v2.py` repeats `pilot/latent_design_mc.py` with lag 0 included.
- `make_figures.py` now draws `fig_mc.pdf` from `mc_checks_v2.json`, with the exact linear values next to the estimates.

## License

The code is released under the MIT License (see `LICENSE`). The result files in `out/`, the figures and the protocol
are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0). If you use them, please cite
the manuscript.

## Contact

Jongha Jeon (corresponding author of the manuscript), Hana Institute of Technology, Hana TI, Seoul, Republic of Korea.
E-mail: jongha.jeon@hanafn.com
