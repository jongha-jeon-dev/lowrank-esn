"""Figures for the manuscript. Reads only files in out/; writes PDF to figures/."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
                     "legend.frameon": False})
NAMES = {"logistic": "Logistic", "henon": "Hénon", "lorenz": "Lorenz", "rossler": "Rössler", "lorenz96": "Lorenz-96",
         "mackey_glass": "Mackey–Glass", "narma10": "NARMA10", "regime_switch_ar1": "Switching AR(1)",
         "lorenz_x": "Lorenz, $x$ only", "rossler_x": "Rössler, $x$ only"}
RS = [2, 5, 10, 20, 50, 100, 200]; FULL = ["sparse p=0.01", "sparse p=0.05", "sparse p=0.2", "dense", "orthogonal"]


def rank_curves(fn, csv, systems, ylabel, log, ncol):
    P = pd.read_csv(os.path.join(OUT, csv)).set_index("variant")
    nrow = int(np.ceil(len(systems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.9, 1.75 * nrow), squeeze=False)
    for ax, s in zip(axes.ravel(), systems):
        y = [P.loc[f"lowrank r={r}", s] for r in RS]; f = P.loc[FULL, s]
        ax.axhspan(f.min(), f.max(), color=GREY, alpha=0.35, lw=0, label="full rank (range)")
        ax.axhline(P.loc["none", s], color=ORANGE, ls="--", lw=1.2, label="no recurrence")
        ax.plot(RS, y, "-o", color=BLUE, ms=3.5, label="low rank")
        ax.set_xscale("log"); ax.set_xticks([2, 10, 50, 200]); ax.set_xticklabels(["2", "10", "50", "200"]); ax.minorticks_off()
        if log: ax.set_yscale("log")
        ax.set_title(NAMES[s], fontsize=8, pad=3)
    for ax in axes.ravel()[len(systems):]: ax.axis("off")
    for ax in axes[-1]: ax.set_xlabel("rank $r$")
    for ax in axes[:, 0]: ax.set_ylabel(ylabel)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(FIG, fn)); plt.close(fig)

rank_curves("fig_rank_nrmse.pdf", "profile_A.csv",
            ["logistic", "henon", "lorenz", "rossler", "lorenz96", "mackey_glass", "narma10", "regime_switch_ar1"],
            "one-step NRMSE", True, 4)
rank_curves("fig_rank_vpt.pdf", "profile_B.csv", ["logistic", "henon", "lorenz", "rossler", "lorenz96", "mackey_glass"],
            "valid prediction time (steps)", False, 3)

# ---- Lyapunov spectrum of the driven reservoir ------------------------------------------
pc = json.load(open(os.path.join(OUT, "paper_checks.json")))
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.0), sharey=True)
for ax, (key, title) in zip(axes, (("lowrank_3", "low rank, $r=3$"), ("lowrank_8", "low rank, $r=8$"), ("dense_0", "dense"))):
    lam = np.array(pc["T6"][key]); ax.axhline(np.log(0.7), color=ORANGE, ls="--", lw=1.0)
    ax.plot(np.arange(1, len(lam) + 1), lam, "o", color=BLUE, ms=2.6)
    ax.set_title(title, fontsize=8, pad=3); ax.set_xlabel("index $i$")
axes[0].set_ylabel(r"conditional exponent $\lambda_i$"); axes[0].text(30, np.log(0.7) + 0.02, r"$\log(1-a)$", color=ORANGE, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_lyap.pdf")); plt.close(fig)

# ---- memory capacity ------------------------------------------------------------------
# revised 2026-12-16: lags 0..400 (mc_checks_v2.py); exact linear values shown next to the estimates
T3 = pd.DataFrame(json.load(open(os.path.join(OUT, "mc_checks_v2.json")))["T3v2"])
fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.4))
for ax, (act, isc, title) in zip(axes, (("linear", 0.5, "linear"), ("tanh", 0.1, "tanh, scale 0.1"),
                                        ("tanh", 0.5, "tanh, scale 0.5"), ("tanh", 1.0, "tanh, scale 1.0"))):
    d = T3[(T3.act == act) & (T3.input_scale == isc)]; lr = d[d.arch == "lowrank"].sort_values("param"); fr = d[d.arch != "lowrank"]
    if len(fr): ax.axhspan(fr.mc_mean.min(), fr.mc_mean.max(), color=GREY, alpha=0.35, lw=0, label="full rank, estimate")
    rr = np.array([1, 300.0])
    if act == "linear":
        ax.plot(rr, rr + 1, color=ORANGE, ls="--", lw=1.0, label="exact, $r+1$")
        ax.axhline(500, color="k", ls=":", lw=1.0, label="exact, full rank ($N$)")
    ax.errorbar(lr.param, lr.mc_mean, yerr=lr.mc_sd, fmt="-o", color=BLUE, ms=3.0, lw=1.3, elinewidth=0.8, label="low rank, estimate")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.5, 280); ax.set_ylim(1.8, 900)
    ax.set_xticks([2, 10, 50, 200]); ax.set_xticklabels(["2", "10", "50", "200"]); ax.minorticks_off()
    ax.set_title(title, fontsize=8, pad=3); ax.set_xlabel("rank $r$")
    if ax is not axes[0]: ax.set_yticklabels([])
axes[0].set_ylabel("memory capacity"); h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(FIG, "fig_mc.pdf")); plt.close(fig)

# ---- rank versus attractor dimension (E5b) -----------------------------------------------
TRUE = {"henon": (1.258, 1, 0.419), "lorenz_x": (2.062, 2, 0.906), "rossler_x": (2.013, 2, 0.0714)}
fig, axes = plt.subplots(3, 3, figsize=(6.9, 4.6), sharex=True)
for j, s in enumerate(TRUE):
    d = pd.read_csv(os.path.join(OUT, f"e5b_{s}.csv")); lab = [str(v) for v in d.r]; x = np.arange(len(d)); low = d.r != "dense"
    dky, rmin, lam = TRUE[s]
    for i, (col, yl) in enumerate((("vpt", "VPT (steps)"), ("chaotic", "chaotic share"), ("dky", r"$D_{\mathrm{KY}}$"))):
        ax = axes[i, j]
        ax.axvspan(-0.5, rmin - 0.5, color=ORANGE, alpha=0.13, lw=0)
        ax.plot(x[low], d[col][low], "-o", color=BLUE, ms=3.5)
        ax.plot(x[~low], d[col][~low], "s", color="black", ms=4)
        if col == "vpt": ax.errorbar(x, d.vpt, yerr=d.vpt_sem, fmt="none", ecolor=BLUE, elinewidth=0.8)
        if col == "dky": ax.axhline(dky, color=GREEN, ls="--", lw=1.0); ax.set_ylim(-0.1, 2.8)
        if col == "chaotic": ax.set_ylim(-0.05, 1.05)
        if j == 0: ax.set_ylabel(yl)
        if i == 0: ax.set_title(NAMES.get(s, s), fontsize=8, pad=3)
        if i == 2: ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90, fontsize=6.5); ax.set_xlabel("rank $r$")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_dimension.pdf")); plt.close(fig)
print("figures written")
