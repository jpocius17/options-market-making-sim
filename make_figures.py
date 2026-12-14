"""Figures for the README and report, from the saved research and holdout results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = {"locked": "#257de0", "join and hedge": "#f47230", "locked, no flow lean": "#00b894"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
R = pd.read_pickle("data/research_results.pkl")
H = pd.read_pickle("data/holdout_results.pkl")

# 1. how much informed flow joining the market can carry (research seeds)
s = R["informed_sweep"]
x = [float(i.split()[-1].rstrip("%")) for i in s.index]
fig, ax = plt.subplots(figsize=(7, 4))
for col, lab, c in [("edge $/contract", "Spread captured", "#257de0"),
                    ("adverse $/contract", "30-minute markout (adverse selection)", "#f47230"),
                    ("net $/contract", "Net after fees, hedging and inventory", "#1f1f1f")]:
    ax.plot(x, s[col], color=c, lw=2, marker="o", ms=5)
    ax.annotate(lab, (x[-1], s[col].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Vol-informed traders, % of customer orders")
ax.set_ylabel("$ per contract traded")
ax.set_title("Joining the SPY market with no risk controls (simulated, research seeds)", loc="left", fontsize=11)
ax.set_xlim(-2, 92)
fig.tight_layout(); fig.savefig("figures/informed_sweep.png", dpi=150); plt.close(fig)

# 2. where each dollar per contract comes from, base holdout market
t = H["tables"]["base"]
parts = [("edge $/contract", "Spread captured"), ("fees $/contract", "Exchange fees"),
         ("adverse $/contract", "Adverse selection"), ("hedge $/contract", "Hedge costs"),
         ("inventory $/contract", "Inventory"), ("net $/contract", "Net")]
pols = ["join and hedge", "locked, no flow lean", "locked"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(parts))
w = 0.26
for i, p in enumerate(pols):
    vals = [t.loc[p, k] for k, _ in parts]
    ax.barh(y + (i - 1) * w, vals, height=w - 0.03, color=C[p], label=p)
ax.set_yticks(y, [lab for _, lab in parts]); ax.invert_yaxis()
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("$ per contract traded")
ax.set_title("P&L per contract, base market, holdout seeds (simulated)", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig("figures/pnl_attribution.png", dpi=150); plt.close(fig)

# 3. P&L per day and Sharpe in every holdout market
sc = list(H["tables"])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
y = np.arange(len(sc))
for ax, col, lab in [(axes[0], "P&L per day $", "P&L per day ($000)"), (axes[1], "Sharpe (daily, ann.)", "Sharpe ratio (daily P&L, annualized)")]:
    for i, p in enumerate(pols):
        v = [H["tables"][s_].loc[p, col] for s_ in sc]
        if col.startswith("P&L"):
            v = np.array(v) / 1000
        ax.barh(y + (i - 1) * w, v, height=w - 0.03, color=C[p], label=p)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
axes[0].set_yticks(y, sc); axes[0].invert_yaxis()
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=3, fontsize=9)
fig.suptitle("Holdout: new seeds, base market and six stress markets (simulated)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig("figures/holdout_scenarios.png", dpi=150); plt.close(fig)
print("ok")

# 4. addendum: what a gamma limit or a stress-loss limit buys on the crash day (research seeds)
A = pd.read_pickle("data/addendum_results.pkl")["limits"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
groups = [("gamma limit", "#f47230", "Gamma limit ($ per 1% move)"),
          ("stress limit", "#257de0", "Stress-loss limit (spot −5%, surface ×1.5)")]
base = A.loc["locked (no extra limit)"]
ax.scatter(base["P&L per day $"] / 1000, base["crash day: 10th pct $"] / 1000, s=70, color="#1f1f1f", zorder=3)
ax.annotate("locked policy, no extra limit", (base["P&L per day $"] / 1000, base["crash day: 10th pct $"] / 1000),
            xytext=(-10, -16), textcoords="offset points", ha="right", fontsize=9, color=INK)
for key, col, lab in groups:
    sub = A[A.index.str.startswith(key) & A.index.str.endswith("skew 0")]
    xs, ys = sub["P&L per day $"] / 1000, sub["crash day: 10th pct $"] / 1000
    ax.plot(xs, ys, color=col, lw=2, marker="o", ms=7, label=lab)
    for name, xv, yv in zip(sub.index, xs, ys):
        size = name.split()[2]
        off = (-34, 6) if size == "400k" else (6, 6)
        ax.annotate(size, (xv, yv), xytext=off, textcoords="offset points", fontsize=8.5, color=INK2)
ax.set_xlabel("P&L per normal day ($000)")
ax.set_ylabel("Crash day, 10th percentile P&L ($000)")
ax.set_title("What each limit costs and what it saves (simulated, research seeds)", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_ylim(ax.get_ylim()[0] - 25, ax.get_ylim()[1])
fig.tight_layout(); fig.savefig("figures/crash_limits.png", dpi=150); plt.close(fig)
print("ok4")
