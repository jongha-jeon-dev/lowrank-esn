"""One experimental run: build data + reservoir, fit readouts, score."""
import numpy as np
from .systems import SYSTEMS, FREE_RUN
from .reservoir import Recurrent, ESN, DelayModel, ridge_path

DELAY_ARCHS = ("tdelm", "ngrc2", "ngrc3")

WASHOUT, N_TRAIN, N_VAL, N_TEST = 200, 3000, 1000, 2000
BETAS = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
HORIZON = 600          # free-run length in steps
VPT_THRESH = 0.4       # normalised error threshold for the valid prediction time
N_START = {"val": 5, "test": 10}
_data_cache = {}


def get_data(system, seed):
    key = (system, seed)
    if key not in _data_cache:
        L = WASHOUT + N_TRAIN + N_VAL + N_TEST
        d = SYSTEMS[system](L, seed)
        tr = slice(WASHOUT, WASHOUT + N_TRAIN)
        mu_u, sd_u = d["u"][tr].mean(0), d["u"][tr].std(0)
        mu_y, sd_y = d["y"][tr].mean(0), d["y"][tr].std(0)
        d = dict(d, u=(d["u"] - mu_u) / sd_u, y=(d["y"] - mu_y) / sd_y)
        if len(_data_cache) > 64:
            _data_cache.clear()
        _data_cache[key] = d
    return _data_cache[key]


def segments():
    a = WASHOUT; b = a + N_TRAIN; c = b + N_VAL; e = c + N_TEST
    return dict(train=slice(a, b), val=slice(b, c), test=slice(c, e))


def vpt_from_error(err):
    """err: (H, B) normalised error. First step at which it exceeds the threshold (H if never)."""
    bad = err > VPT_THRESH
    return np.where(bad.any(0), bad.argmax(0), err.shape[0])


def free_run(esn, Wb, b0, X, Y, seg, n_start):
    """Closed-loop prediction from `n_start` evenly spaced start points inside `seg`.
    X[t] is the teacher-forced state that predicts Y[t]; the prediction is fed back as input."""
    starts = np.linspace(seg.start, seg.stop - HORIZON - 1, n_start).astype(int)
    x = X[starts].T.copy()                       # (N, B)
    d = Y.shape[1]
    err = np.empty((HORIZON, n_start))
    for h in range(HORIZON):
        pred = Wb.T @ x + b0[:, None]            # (d, B) prediction of Y[starts + h]
        truth = Y[starts + h].T
        err[h] = np.sqrt(((pred - truth) ** 2).sum(0) / d)   # targets have unit variance per dim
        if not np.all(np.isfinite(pred)) or np.abs(pred).max() > 1e3:
            err[h:] = np.inf
            break
        x = esn.step(x, pred)
    return vpt_from_error(err)


LYAP_KEYS = None        # optional set of (system, arch, param, leak, sr, input_scale, '%.0e' % beta) to restrict diagnostics
LYAP = False            # set True to add closed-loop Lyapunov diagnostics to test rows (experiment E5)


def closed_loop_lyap(esn, Wb, b0, x0, k, T=3000, burn=500):
    """Lyapunov exponents (per step, largest k) of the autonomous closed-loop map
    x -> (1-a) x + a tanh(sr W x + Win [1; Wb^T x + b0]), started from the state x0.
    Returns (exponents, bounded_flag). Benettin / QR method."""
    x = x0.copy(); N = len(x); a = esn.leak
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((N, k)))[0]
    acc = np.zeros(k); n = 0
    Wu = esn.Win[:, 1:]
    for t in range(T):
        xn = esn.step(x, Wb.T @ x + b0)
        if not np.all(np.isfinite(xn)) or np.abs(Wb.T @ xn + b0).max() > 1e3:
            return np.full(k, np.nan), False
        D = (xn - (1.0 - a) * x) / a                    # tanh(pre)
        JQ = (1.0 - a) * Q + a * (1.0 - D * D)[:, None] * (esn.sr * esn.rec.apply(Q) + Wu @ (Wb.T @ Q))
        Q, R = np.linalg.qr(JQ)
        if t >= burn:
            with np.errstate(divide="ignore"):
                acc += np.log(np.abs(np.diag(R))); n += 1
        x = xn
    return acc / n, True


def kaplan_yorke(lam):
    lam = np.sort(lam[np.isfinite(lam)])[::-1]; c = np.cumsum(lam)
    if len(lam) == 0 or c[0] < 0:
        return 0.0
    j = np.where(c >= 0)[0].max()
    return float(len(lam)) if j == len(lam) - 1 else float(j + 1 + c[j] / abs(lam[j + 1]))


def run_one(system, arch, param, N, leak, sr, input_scale, seed, parts=("val",), rec=None,
            activation="tanh"):
    """Returns one result row per ridge strength."""
    d = get_data(system, seed)
    rng = np.random.default_rng([seed, 7919])
    if arch in DELAY_ARCHS:
        esn = DelayModel(arch, param, N, d["u"].shape[1], leak, input_scale, rng)
    else:
        if rec is None:
            rec = Recurrent(arch, N, param, np.random.default_rng([seed, 104729]))
        esn = ESN(rec, d["u"].shape[1], leak, sr, input_scale, rng, activation)
    seg = segments()
    X = esn.run(d["u"])
    Y = d["y"]
    rows = []
    ok = np.all(np.isfinite(X))
    nr = getattr(esn, "n_read", X.shape[1])          # delay models read out the features only
    fits = ridge_path(X[seg["train"]][:, :nr], Y[seg["train"]], BETAS) if ok else [None] * len(BETAS)
    if ok and nr < X.shape[1]:
        fits = [(np.vstack([W, np.zeros((X.shape[1] - nr, W.shape[1]))]), b) for W, b in fits]
    for beta, fit in zip(BETAS, fits):
        row = dict(system=system, arch=arch, param=param, N=N, leak=leak, sr=sr,
                   input_scale=input_scale, seed=seed, beta=beta)
        for part in parts:
            if fit is None:
                row[f"nrmse_{part}"] = np.nan
                continue
            Wb, b0 = fit
            e = X[seg[part]] @ Wb + b0 - Y[seg[part]]
            row[f"nrmse_{part}"] = float(np.sqrt((e ** 2).mean()))
            if system in FREE_RUN:
                v = free_run(esn, Wb, b0, X, Y, seg[part], N_START[part])
                row[f"vpt_{part}"] = float(np.mean(v))
                row[f"vptmed_{part}"] = float(np.median(v))
                row[f"vptcens_{part}"] = float(np.mean(v >= HORIZON))
                if LYAP and part == "test" and arch not in DELAY_ARCHS and (LYAP_KEYS is None or
                        (system, arch, float(param), round(leak, 6), round(sr, 6), round(input_scale, 6), f"{beta:.0e}") in LYAP_KEYS):
                    r_lat = int(param) if arch.startswith("lowrank") else (0 if arch == "none" else N)
                    k = max(1, min(r_lat + Y.shape[1], 8))
                    lam, okb = closed_loop_lyap(esn, Wb, b0, X[seg["train"].stop - 1], k)
                    row["cl_bounded"] = float(okb); row["cl_lam1"] = float(lam[0] / d["dt"]) if okb else np.nan
                    row["cl_dky"] = kaplan_yorke(lam) if okb else np.nan; row["cl_k"] = k
                    y = []; x = X[seg["train"].stop - 1].copy()      # climate: output statistics of a long free run
                    if okb:
                        for _ in range(2500):
                            x = esn.step(x, Wb.T @ x + b0); y.append(Wb.T @ x + b0)
                        y = np.array(y)[500:]
                        row["cl_out_sd"] = float(y.std()); row["cl_out_mean"] = float(y.mean())
        rows.append(row)
    return rows
