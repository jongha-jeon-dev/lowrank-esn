"""Smoke test: data sanity, timing, and the exact reduction z = V^T x."""
import time, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("smoke.py", 1)[0])
from lrrc.systems import SYSTEMS
from lrrc.reservoir import Recurrent, ESN
from lrrc.experiment import run_one, get_data

for s in SYSTEMS:
    t = time.time(); d = get_data(s, 0)
    print(f"{s:18s} u{d['u'].shape} y{d['y'].shape} gen {time.time()-t:5.2f}s  "
          f"y range [{d['y'].min():.2f},{d['y'].max():.2f}] lag1 corr {np.corrcoef(d['y'][:-1,0], d['y'][1:,0])[0,1]:.3f}")

# exact reduction: z[t] = V^T x[t] obeys a closed r-dimensional recursion
rng = np.random.default_rng(0)
rec = Recurrent("lowrank", 300, 5, rng); esn = ESN(rec, 1, 0.6, 0.9, 0.5, rng)
u = rng.uniform(-1, 1, (500, 1)); X = esn.run(u)
z = np.zeros(5); Z = np.empty((500, 5))
for t in range(500):
    pre = esn.sr * rec.U @ z + esn.Win[:, 0] + esn.Win[:, 1:] @ u[t]
    z = (1 - esn.leak) * z + esn.leak * rec.V.T @ np.tanh(pre); Z[t] = z
print("max |V^T x - z| =", np.abs(X @ rec.V - Z).max())

for arch, param in (("lowrank", 20), ("sparse", 0.05), ("dense", 0), ("orthogonal", 0), ("small", 0)):
    for s in ("henon", "lorenz", "narma10"):
        t = time.time()
        rows = run_one(s, arch, param, 50 if arch == "small" else 500, 0.6, 0.8, 0.5, 0)
        b = min(rows, key=lambda r: r["nrmse_val"])
        print(f"{arch:10s} {s:8s} {time.time()-t:5.2f}s  nrmse_val {b['nrmse_val']:.4g} (beta {b['beta']:g})  vpt {b.get('vpt_val')}")
