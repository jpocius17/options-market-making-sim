"""Addendum, written after the holdout: what drives the crash loss, and would a gamma
limit or a stress-loss limit have helped?

This is not a clean test. I wrote it after seeing the holdout's crash results, so it
runs on research seeds 0-99 only and doesn't change the locked policy or its holdout
numbers. The crash is the same as holdout market 4 (spot -7% and the surface x1.8 at
the open of the sixth day). The stress-loss limit uses a different, milder scenario
(spot -5%, surface x1.5) so it isn't tuned to the exact crash it's judged on.

Part 1 reprices the locked policy's book under the crash the night before it happens,
and compares that with the book's vega and dollar gamma as predictors of the loss.
Part 2 adds a gamma limit or a stress-loss limit to the locked policy.
"""
import numpy as np
import pandas as pd

import mm_lib as mm

SEEDS = range(100)
LOCKED = dict(band=0, mult=1.0, vlim=25_000, skew=1.0, lean_v=0.05, flow_hl=5, widen=0.0)
CRASH = (5, np.log(0.93), np.log(1.8))
T_CLOSE = 5 * 390 - 1          # the close before the crash
pd.set_option("display.width", 220)
book, spot = mm.load_book()
atm = mm.front_atm(book)

# ---- part 1: what the book looked like the night before
rows = []
for s in SEEDS:
    mc = mm.simulate_market(book, spot, 10, s, phi_dir=0.2, phi_vol=0.2, crash=CRASH)
    r = mm.run(mc, mm.policy(**LOCKED))
    pos, h = r["pos_path"][4], r["h_path"][4]
    S, y, th0 = mc["S"][T_CLOSE], np.log(mc["iv_atm"][T_CLOSE] / atm), mc["theo"][T_CLOSE]

    def pnl(Sx, yx):
        return (pos * (mm.theo_at(book, spot, Sx, yx, T_CLOSE / 390) - th0) * 100).sum() + h * (Sx - S)

    rows.append(dict(
        actual=r["daily_pnl"][5],
        repriced=pnl(S * 0.93, y + np.log(1.8)),
        spot_only=pnl(S * 0.93, y),
        vol_only=pnl(S, y + np.log(1.8)),
        vega=(pos * mc["vega"][T_CLOSE]).sum(),
        dollar_gamma=(pos * mc["dgamma"][T_CLOSE]).sum(),
        vega_x_iv=(pos * mc["vega"][T_CLOSE] * mc["iv"][T_CLOSE]).sum(),
        stress_limit_scenario=(pos * mc["stress"][T_CLOSE]).sum(),
        net_puts=pos[~book.call.values].sum(),
        net_calls=pos[book.call.values].sum()))
d = pd.DataFrame(rows)
print("=== part 1: locked policy, crash-day P&L vs the book the night before (research seeds)")
print("correlation with the actual crash-day P&L:")
print(d.corr()["actual"].drop("actual").round(2).to_string())
print("\nthe ten worst crash days:")
print(d.sort_values("actual").head(10).round(0).to_string(index=False))
print(f"\nmedian vega the night before: {d.vega.median():,.0f}; median net puts {d.net_puts.median():,.0f}, "
      f"net calls {d.net_calls.median():,.0f} contracts")

# ---- part 2: limits on top of the locked policy
pols = {"locked (no extra limit)": mm.policy(**LOCKED)}
for g in [5000, 2500, 1000]:
    for gs in [0.0, 1.0]:
        pols[f"gamma limit {g:,} skew {gs:g}"] = mm.policy(**LOCKED, glim=g, gskew=gs)
for sl in [400_000, 200_000, 100_000]:
    for ss in [0.0, 1.0]:
        pols[f"stress limit {sl // 1000}k skew {ss:g}"] = mm.policy(**LOCKED, slim=sl, sskew=ss)
res = {k: dict(base=[], crash=[]) for k in pols}
for s in SEEDS:
    mb = mm.simulate_market(book, spot, 10, s, phi_dir=0.2, phi_vol=0.2)
    mc = mm.simulate_market(book, spot, 10, s, phi_dir=0.2, phi_vol=0.2, crash=CRASH)
    for k, p in pols.items():
        res[k]["base"].append(mm.run(mb, p))
        res[k]["crash"].append(mm.run(mc, p)["daily_pnl"][5])
out = []
for k, v in res.items():
    sb = mm.summarize(v["base"])
    c = np.array(v["crash"])
    out.append({"policy": k, "P&L per day $": sb["P&L per day $"], "Sharpe": sb["Sharpe (daily, ann.)"],
                "worst normal day $": sb["worst day $"], "crash day: mean $": c.mean(),
                "crash day: 10th pct $": np.percentile(c, 10), "crash day: worst $": c.min()})
tab = pd.DataFrame(out).set_index("policy")
print("\n=== part 2: extra limits on the locked policy (research seeds; base market, and the crash day)")
print(tab.round(1).to_string())
pd.to_pickle(dict(diagnosis=d, limits=tab), "data/addendum_results.pkl")
