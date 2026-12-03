"""PILOT (exploratory): graded-rank reservoir on the selection seeds, validation metrics only.
Compared with the best validation value of every architecture already swept."""
import os, sys, itertools
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from lrrc.experiment import run_one
GRID = list(itertools.product((0.3, 0.6, 1.0), (0.4, 0.8, 1.2), (0.1, 0.5, 1.0)))
SYS = ["logistic", "lorenz", "lorenz96", "mackey_glass", "narma10", "lorenz_x", "rossler_x"]


def work(j):
    s, seed = j; rows = []
    for lk, sr, isc in GRID:
        rows += run_one(s, "lowrank_graded", 200, 500, lk, sr, isc, seed, parts=("val",))
    return rows


if __name__ == "__main__":
    with Pool(14) as p:
        rows = sum(p.map(work, [(s, seed) for s in SYS for seed in range(5)]), [])
    d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, "graded_rank.csv"), index=False)
    old = pd.concat([pd.read_csv(os.path.join(ROOT, "out", f"select{t}.csv")) for t in ("", "_ext", "_e2", "_e3")])
    al = pd.concat([old, d]); cfg = ["leak", "sr", "input_scale", "beta"]
    g = al.groupby(["system", "arch", "param", "N"] + cfg, as_index=False).agg(nrmse=("nrmse_val", "mean"), vpt=("vpt_val", "mean"))
    for s in SYS:
        x = g[g.system == s]
        a = x.loc[x.groupby("arch").nrmse.idxmin()].sort_values("nrmse")[["arch", "param", "N", "nrmse"]]
        print(s, "| NRMSE:", "  ".join(f"{r.arch}({r.param:g})={r.nrmse:.3g}" for r in a.itertuples()))
        if x.vpt.notna().any():
            b = x.loc[x.dropna(subset=["vpt"]).groupby("arch").vpt.idxmax()].sort_values("vpt", ascending=False)
            print("   VPT:", "  ".join(f"{r.arch}({r.param:g})={r.vpt:.0f}" for r in b.itertuples()))
