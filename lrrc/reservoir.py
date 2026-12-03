"""Echo state networks with dense / sparse / orthogonal / low-rank recurrent matrices.

State update:  x[t+1] = (1-a) x[t] + a tanh(W x[t] + Win [1; u[t]])
The bias is the first column of Win, so it shares the input scaling.
"""
import numpy as np
import scipy.sparse as sp

ARCHS = ("cycle", "lowrank", "lowrank_orth", "lowrank_cycle", "sparse", "dense", "orthogonal", "small", "none")


class Recurrent:
    """Unit-spectral-radius recurrent operator; multiply by `sr` at use time."""

    def __init__(self, arch, N, param, rng):
        self.arch, self.N, self.param = arch, N, param
        if arch == "lowrank":                      # W = U V^T, rank r = param
            r = int(param)
            U = rng.standard_normal((N, r)); V = rng.standard_normal((N, r))
            rho = np.abs(np.linalg.eigvals(V.T @ U)).max()   # nonzero spectrum of U V^T
            self.U, self.V = U / rho, V
        elif arch in ("lowrank_orth", "lowrank_cycle"):
            # shaped latent matrix: W = Q A Q^T, Q (N x r) orthonormal, so V^T U = A exactly
            r = int(param)
            Q, _ = np.linalg.qr(rng.standard_normal((N, r)))
            if arch == "lowrank_orth":
                A, R = np.linalg.qr(rng.standard_normal((r, r))); A = A * np.sign(np.diag(R))
            else:
                A = np.roll(np.eye(r), 1, axis=0)   # cyclic shift (delay line)
            self.U, self.V = Q @ A, Q
        elif arch == "sparse":                     # density = param
            M = sp.random(N, N, density=float(param), format="csr", random_state=rng,
                          data_rvs=rng.standard_normal)
            rho = np.abs(np.linalg.eigvals(M.toarray())).max()
            self.W = (M / rho).tocsr()
        elif arch in ("dense", "small"):
            W = rng.standard_normal((N, N))
            self.W = W / np.abs(np.linalg.eigvals(W)).max()
        elif arch == "orthogonal":
            Q, R = np.linalg.qr(rng.standard_normal((N, N)))
            self.W = Q * np.sign(np.diag(R))
        elif arch == "lowrank_graded":
            # graded rank: neuron group k receives only the first r_k latent coordinates
            # (r_k = 0 gives memoryless random-feature neurons); every neuron writes to all latents.
            ranks = (0, 5, 20, 80, int(param))
            r = int(param); U = rng.standard_normal((N, r)); V = rng.standard_normal((N, r))
            for g, idx in enumerate(np.array_split(np.arange(N), len(ranks))):
                U[idx, ranks[g]:] = 0.0
            rho = np.abs(np.linalg.eigvals(V.T @ U)).max()
            self.U, self.V = U / rho, V
        elif arch == "cycle":                      # simple cycle topology (Rodan & Tino 2011), unit weights
            self.W = sp.csr_matrix(np.roll(np.eye(N), 1, axis=0))
        elif arch == "none":                       # no recurrence: W = 0
            self.W = np.zeros((1, 1))
        else:
            raise ValueError(arch)

    def apply(self, X):
        """X: (N,) or (N, B) -> W X (unit spectral radius)."""
        if self.arch.startswith("lowrank"):
            return self.U @ (self.V.T @ X)
        if self.arch == "none":
            return np.zeros_like(X)
        return self.W @ X

    def dense(self):
        if self.arch.startswith("lowrank"):
            return self.U @ self.V.T
        return self.W.toarray() if sp.issparse(self.W) else self.W


class ESN:
    def __init__(self, rec, d_in, leak, sr, input_scale, rng, activation="tanh"):
        self.rec, self.leak, self.sr = rec, leak, sr
        self.Win = rng.uniform(-1.0, 1.0, (rec.N, d_in + 1)) * input_scale
        self.f = np.tanh if activation == "tanh" else (lambda z: z)

    def step(self, x, u):
        """x: (N,) or (N,B); u: (d_in,) or (d_in,B)."""
        pre = self.sr * self.rec.apply(x) + self.Win[:, :1].reshape((-1,) + (1,) * (x.ndim - 1)) \
            + self.Win[:, 1:] @ u
        return (1.0 - self.leak) * x + self.leak * self.f(pre)

    def run(self, U, x0=None):
        """Teacher-forced states. Row t holds the state after consuming U[t]."""
        T = len(U); N = self.rec.N
        X = np.empty((T, N)); x = np.zeros(N) if x0 is None else x0
        for t in range(T):
            x = self.step(x, U[t]); X[t] = x
        return X


def ridge_path(X, Y, betas):
    """Readout weights for features [1, x] for every ridge strength in `betas`.
    Minimises mean squared error + beta * |w|^2 (intercept unpenalised)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    n = len(X)
    lam, Q = np.linalg.eigh(Xc.T @ Xc / n)
    P = Q.T @ (Xc.T @ Yc / n)
    out = []
    for b in betas:
        Wb = Q @ (P / (lam + b)[:, None])
        out.append((Wb, my - mx @ Wb))
    return out


class DelayModel:
    """Recurrence-free baselines built on a delay line of the last k inputs (same interface as ESN).

    State = [features (n_read); delay buffer (k*d)]; only the features are read out.
      tdelm : features = leaky filter of tanh(b + Wd buf), n random units   (time-delay ELM)
      ngrc2 / ngrc3 : features = buf and all its monomials up to degree 2 / 3  (NVAR / next-generation RC)
    """

    def __init__(self, arch, k, n, d_in, leak, input_scale, rng):
        import itertools
        self.arch, self.k, self.d, self.leak = arch, int(k), d_in, leak
        m = self.k * d_in
        if arch == "tdelm":
            self.b = rng.uniform(-1.0, 1.0, (n, 1)) * input_scale
            self.Wd = rng.uniform(-1.0, 1.0, (n, m)) * input_scale / np.sqrt(self.k)
            self.n_read = n
        else:
            deg = int(arch[-1])
            self.idx = [np.array(list(itertools.combinations_with_replacement(range(m), q))).T for q in range(2, deg + 1)]
            self.n_read = m + sum(i.shape[1] for i in self.idx)
            self.leak = 1.0

    def phi(self, buf):                              # buf: (m, B) -> (n_read, B)
        if self.arch == "tdelm":
            return np.tanh(self.b + self.Wd @ buf)
        return np.vstack([buf] + [np.prod(buf[i], axis=0) for i in self.idx])

    def step(self, x, u):
        one = x.ndim == 1
        if one:
            x, u = x[:, None], u[:, None]
        buf = np.vstack([u, x[self.n_read: -self.d or None]]) if self.k > 1 else u
        feat = (1.0 - self.leak) * x[: self.n_read] + self.leak * self.phi(buf)
        out = np.vstack([feat, buf])
        return out[:, 0] if one else out

    def run(self, U):
        T, d = U.shape
        Buf = np.zeros((T, self.k * d))
        for j in range(self.k):
            Buf[j:, j * d:(j + 1) * d] = U[: T - j]
        F = self.phi(Buf.T).T
        if self.leak < 1.0:
            f = np.zeros(F.shape[1])
            for t in range(T):
                f = (1.0 - self.leak) * f + self.leak * F[t]; F[t] = f
        return np.hstack([F, Buf])
