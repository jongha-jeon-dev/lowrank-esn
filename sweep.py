"""Selection sweep (phase 1) and evaluation (phase 2). Resumable; one CSV row per run x ridge.

  python sweep.py select            # seeds 0-4, validation metrics, full grid
  python sweep.py evaluate          # seeds 100-129, test metrics, selected configs only
"""
import os, sys, itertools, time, csv
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lrrc.systems import SYSTEMS, FREE_RUN
from lrrc.reservoir import Recurrent
from lrrc.experiment import run_one

OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
N = 500
VARIANTS = [("lowrank", r, N) for r in (2, 5, 10, 20, 50, 100, 200)] + \
           [("sparse", p, N) for p in (0.01, 0.05, 0.2)] + [("dense", 0, N), ("orthogonal", 0, N)] + \
           [("small", 0, n) for n in (20, 50, 100)]
GRID = list(itertools.product((0.3, 0.6, 1.0), (0.4, 0.8, 1.2), (0.1, 0.5, 1.0)))   # leak, sr, input_scale
SEL_SEEDS = range(0, 5); EVAL_SEEDS = range(100, 130)
KEY = ["system", "arch", "param", "N"]
MAIN_SYSTEMS = ["henon", "logistic", "lorenz", "rossler", "mackey_glass", "lorenz96", "narma10", "regime_switch_ar1"]
EXT_SYSTEMS = ["lorenz_x", "rossler_x"]
EXT_VARIANTS = [("lowrank", r, N) for r in (1, 2, 3, 5, 10, 20, 50, 100, 200)] +                [("sparse", 0.05, N), ("dense", 0, N), ("orthogonal", 0, N)]
E2_SYSTEMS = ["mackey_glass", "narma10", "lorenz_x", "rossler_x"]
E2_VARIANTS = [(a, r, N) for a in ("lowrank_orth", "lowrank_cycle") for r in (5, 10, 20, 50, 100, 200)]
E3_VARIANTS = [("cycle", 0, n) for n in (50, 100, 200, 500)] + [("tdelm", k, N) for k in (5, 10, 20, 50, 100, 200)] +               [("ngrc2", k, 0) for k in (2, 5, 10, 20, 50)] + [("ngrc3", k, 0) for k in (2, 5, 10, 20)]
GRID0 = [(lk, 0.0, isc) for lk in (0.3, 0.6, 1.0) for isc in (0.1, 0.5, 1.0)]
E5_SYSTEMS = ["henon", "lorenz_x", "rossler_x"]
E5_VARIANTS = [("lowrank", r, N) for r in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50)] + [("dense", 0, N), ("none", 0, N)]
LEAK1 = False
def grid_for(arch):
    if LEAK1:
        return [(1.0, 0.0, isc) for isc in (0.1, 0.5, 1.0)] if arch == "none" else                [(1.0, sr, isc) for sr in (0.4, 0.8, 1.2) for isc in (0.1, 0.5, 1.0)]
    return GRID0 if arch in ("none", "tdelm") else [(1.0, 0.0, 1.0)] if arch.startswith("ngrc") else GRID
TAG = ""


def _init(leak1, lyap, tag=""):
    import lrrc.experiment as _ex
    _ex.LYAP = lyap
    f = os.path.join(OUT, f"selected_configs{tag}.csv")
    if lyap and os.path.exists(f):      # diagnostics only at the selected ridge strength
        d = pd.read_csv(f)
        _ex.LYAP_KEYS = set(zip(d.system, d.arch, d.param.astype(float), d.leak.round(6), d.sr.round(6), d.input_scale.round(6),
                                d.beta.map(lambda b: f"{b:.0e}")))


def work(job):
    system, arch, param, n, seed, configs, parts = job
    rec = None if arch in ("tdelm", "ngrc2", "ngrc3") else Recurrent(arch, n, param, np.random.default_rng([seed, 104729]))
    rows = []
    for leak, sr, isc in configs:
        t = time.time()
        rs = run_one(system, arch, param, n, leak, sr, isc, seed, parts=parts, rec=rec)
        for r in rs:
            r["sec"] = round(time.time() - t, 3)
        rows += rs
    return rows


def run(jobs, path, procs):
    done = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        done = set(zip(d.system, d.arch, d.param.astype(float), d.N, d.seed))
    jobs = [j for j in jobs if (j[0], j[1], float(j[2]), j[3], j[4]) not in done]
    print(f"{len(jobs)} jobs to run -> {path}", flush=True)
    t0 = time.time(); w = None
    import lrrc.experiment as _ex0
    with Pool(procs, initializer=_init, initargs=(LEAK1, _ex0.LYAP, TAG)) as pool, open(path, "a", newline="") as f:
        for i, rows in enumerate(pool.imap_unordered(work, jobs)):
            if w is None:
                cols = sorted(set().union(*[r.keys() for r in rows]) | {"vpt_val", "vptmed_val", "vptcens_val",
                              "vpt_test", "vptmed_test", "vptcens_test", "nrmse_val", "nrmse_test"}
                              | ({"cl_bounded", "cl_lam1", "cl_dky", "cl_k", "cl_out_sd", "cl_out_mean"} if _ex0.LYAP else set()))
                if os.path.getsize(path) > 0:
                    cols = list(pd.read_csv(path, nrows=0).columns)
                w = csv.DictWriter(f, fieldnames=cols)
                if os.path.getsize(path) == 0:
                    w.writeheader()
            w.writerows(rows); f.flush()
            if i % 20 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done", time.time() - t0, flush=True)


def select(track, tag=""):
    """Best (leak, sr, input_scale, beta) per (system, variant) on mean validation metric."""
    d = pd.read_csv(os.path.join(OUT, f"select{tag}.csv"))
    cfg = ["leak", "sr", "input_scale", "beta"]
    g = d.groupby(KEY + cfg, as_index=False).agg(nrmse_val=("nrmse_val", "mean"), vpt_val=("vpt_val", "mean"),
                                                  n=("seed", "count"), bad=("nrmse_val", lambda s: s.isna().sum()))
    g = g[(g.n == len(SEL_SEEDS)) & (g.bad == 0)]
    if track == "A":
        g = g.sort_values("nrmse_val")
    else:
        g = g[g.system.isin(FREE_RUN)].sort_values(["vpt_val", "nrmse_val"], ascending=[False, True])
    best = g.groupby(KEY, as_index=False).first()
    best["track"] = track
    return best


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    systems = {"_ext": EXT_SYSTEMS, "_e2": E2_SYSTEMS, "_e3": E2_SYSTEMS, "_e5": E5_SYSTEMS, "_e5b": E5_SYSTEMS}.get(tag, MAIN_SYSTEMS)
    variants = {"_ext": EXT_VARIANTS, "_e2": E2_VARIANTS, "_e3": E3_VARIANTS, "_e5": E5_VARIANTS, "_e5b": E5_VARIANTS}.get(tag, VARIANTS)
    if tag in ("_e5", "_e5b"):
        LEAK1 = tag == "_e5"
        import lrrc.experiment as _ex
        _ex.LYAP = True
    TAG = tag
    if mode == "select":
        jobs = [(s, a, p, n, seed, grid_for(a), ("val",)) for s in systems for (a, p, n) in variants for seed in SEL_SEEDS]
        # control added after the main sweep (see PREREGISTRATION.md, change log): no recurrence
        grid0 = [(lk, 0.0, isc) for lk in (0.3, 0.6, 1.0) for isc in (0.1, 0.5, 1.0)]
        if tag not in ("_e2", "_e3", "_e5", "_e5b"):
            jobs += [(s, "none", 0, N, seed, grid0, ("val",)) for s in systems for seed in SEL_SEEDS]
        jobs.sort(key=lambda j: j[0] == "lorenz96")      # slow data generation last
        run(jobs, os.path.join(OUT, f"select{tag}.csv"), procs)
    elif mode == "evaluate":
        sel = pd.concat([select("A", tag), select("B", tag)], ignore_index=True)
        sel.to_csv(os.path.join(OUT, f"selected_configs{tag}.csv"), index=False)
        cf = sel.groupby(KEY).apply(lambda x: sorted(set(zip(x.leak, x.sr, x.input_scale))), include_groups=False)
        jobs = [(k[0], k[1], k[2], k[3], seed, v, ("test",)) for k, v in cf.items() for seed in EVAL_SEEDS]
        run(jobs, os.path.join(OUT, f"evaluate{tag}.csv"), procs)
