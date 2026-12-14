"""Research: which quoting and risk choices matter, tested on research seeds 0-99 only.

Base market: 20% of customer orders from directional traders and 20% from vol traders
(both see 30 minutes ahead), customers buy and sell equally, vol of vol as measured.
Every policy sees the same simulated markets.

Rule for choosing: go through the levers in order (hedge band, spread, inventory
limits and skew, flow lean); for each one keep the setting with the best daily Sharpe
ratio, unless another setting earns at least 10% more per day for a Sharpe no more
than 10% lower. After the first pass I added a second pass over all four levers,
because the spread had been chosen before any inventory control existed. Both passes
use the research seeds only.
"""
import numpy as np
import pandas as pd

from mm_lib import load_book, policy, run_grid

SEEDS = range(100)
BASE = dict(phi_dir=0.2, phi_vol=0.2)
COLS = ["P&L per day $", "Sharpe (daily, ann.)", "contracts per day", "vol-informed share of our fills",
        "edge $/contract", "fees $/contract", "adverse $/contract", "hedge $/contract",
        "inventory $/contract", "net $/contract", "worst day $", "max |vega| $/pt (median ep.)"]
pd.set_option("display.width", 250)
book, spot = load_book()
out = {}


def show(name, pols, **mkt):
    tab, _ = run_grid(book, spot, pols, SEEDS, **{**BASE, **mkt})
    out[name] = tab
    print(f"\n=== {name}")
    print(tab[COLS].round(2).to_string())
    return tab


# 0. how much informed flow can a plain "join the market" quote take?
rows = []
for pv in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]:
    t, _ = run_grid(book, spot, {"join": policy()}, SEEDS, phi_dir=0.2, phi_vol=pv)
    rows.append(t.iloc[0].rename(f"vol-informed {pv:.0%}"))
out["informed_sweep"] = pd.DataFrame(rows)
print("=== 0. join the market, vol-informed share of orders varied")
print(out["informed_sweep"][COLS].round(2).to_string())

def choose(tab):
    """The rule from the docstring: best Sharpe, unless another setting earns at
    least 10% more per day with a Sharpe no more than 10% lower."""
    sh, pl = tab["Sharpe (daily, ann.)"], tab["P&L per day $"]
    best = sh.idxmax()
    ok = tab[(pl >= 1.1 * pl[best]) & (sh >= 0.9 * sh[best])]
    if len(ok):
        best = ok["P&L per day $"].idxmax()
    print("  -> chosen:", best)
    return best


chosen = {}


def lever_sets():
    c1 = {f"band {b}": dict(band=b) for b in [0, 200, 1000, 5000]}
    c2 = {f"x{m}": dict(mult=m) for m in [0.5, 0.75, 1.0, 1.25, 1.5]}
    # inventory: vega limit ($ per vol point; a hard stop on adding vega) and skew
    # (how many half-spreads quotes move against inventory at the limit)
    c3 = {"no limit": dict(vlim=1e12, skew=0.0)}
    for vl in [100_000, 50_000, 25_000]:
        for sk in [0.0, 1.0, 2.0]:
            c3[f"vlim {vl // 1000}k skew {sk:g}"] = dict(vlim=vl, skew=sk)
    # flow lean: move our vol by lean_v vol points per $10,000 of net vega customers
    # bought (decayed with half-life flow_hl minutes); or widen on one-sided flow
    c4 = {"no lean": dict(lean_v=0.0, widen=0.0)}
    for hl in [5, 15]:
        for lv in [0.05, 0.1, 0.2, 0.4]:
            c4[f"lean {lv:g} hl {hl}"] = dict(lean_v=lv, flow_hl=hl, widen=0.0)
    for wd in [0.5, 1.0]:
        c4[f"widen {wd:g}"] = dict(widen=wd, lean_v=0.0)
    return [("hedge band", c1), ("spread", c2), ("inventory", c3), ("flow lean", c4)]


for p in [1, 2]:
    for i, (lab, c) in enumerate(lever_sets(), 1):
        name = f"pass {p} - {i} {lab}"
        pick = choose(show(name, {k: policy(**{**chosen, **v}) for k, v in c.items()}))
        chosen.update(c[pick])
    print(f"\nafter pass {p}:", chosen)

# 5. fees: what the chosen policy earns at other per-contract fee levels (not a choice)
show("5 fees", {f"fee {f:.2f}": policy(**{**chosen, "fee": f}) for f in [0.0, 0.15, 0.30, 0.50]})

print("\nCHOSEN POLICY:", chosen)
out["chosen"] = chosen
pd.to_pickle(out, "data/research_results.pkl")
