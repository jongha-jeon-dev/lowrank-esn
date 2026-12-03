"""r = 1 core designed to be the logistic map: shows the KY bound r + S_+/kappa is attained and that
the N-dimensional state attractor has D_KY > r for a < 1 (while the core attractor has dimension <= r)."""
import numpy as np
from check import lyap, ky
rng = np.random.default_rng(1)
N = 40
u = rng.uniform(-4, 4, N); c = rng.uniform(-3, 3, N)
zz = np.linspace(-0.2, 1.2, 4000); Phi = np.tanh(np.outer(zz, u) + c)
for a in (0.3, 0.6, 0.9):
    target = 3.9 * zz * (1 - zz) - (1 - a) * zz
    v = np.linalg.lstsq(Phi, target / a, rcond=1e-10)[0]
    U = u[:, None]; V = v[:, None]
    x = np.linalg.lstsq(V.T, np.array([0.3]), rcond=None)[0]; xs = [x]; T = 20000
    for t in range(T + 300): xs.append((1 - a) * xs[-1] + a * np.tanh(U @ (V.T @ xs[-1]) + c))
    Ds = [1 - np.tanh(U @ (V.T @ xx) + c) ** 2 for xx in xs]
    full = lyap(lambda t: (1 - a) * np.eye(N) + a * (Ds[t][:, None] * U) @ V.T, N, T)
    core = lyap(lambda t: (1 - a) * np.eye(1) + a * V.T @ (Ds[t][:, None] * U), 1, T)
    kap = -np.log(1 - a)
    print(f"a={a}: fit err={np.abs(Phi@v*a-target).max():.1e} core exp={core[0]:.4f} kappa={kap:.4f} "
          f"#(full==-kappa)={int((np.abs(full+kap)<1e-3).sum())} D_KY(full)={ky(full):.4f} bound r+S+/kappa={1+max(core[0],0)/kap:.4f}")
