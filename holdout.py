"""Holdout: the locked policy (LOCKED_POLICY.md) on new seeds 1000-1199, in the base
market and in six stress markets set before this was run. Run once."""
import numpy as np
import pandas as pd

from mm_lib import load_book, policy, run_grid

SEEDS = range(1000, 1200)
LOCKED = dict(band=0, mult=1.0, vlim=25_000, skew=1.0, lean_v=0.05, flow_hl=5, widen=0.0)
POLS = {
    "locked": policy(**LOCKED),
    "join and hedge": policy(),
    "locked, no flow lean": policy(**{**LOCKED, "lean_v": 0.0}),
}
BASE = dict(phi_dir=0.2, phi_vol=0.2)
SCENARIOS = {
    "base": {},
    "1 vol-informed 35%": dict(phi_vol=0.35),
    "2 vol of vol x2": dict(vol_mult=2.0),
    "3 customers buy puts, sell calls": dict(put_buy=0.6, call_buy=0.4),
    "4 crash on day 5": dict(crash=(5, np.log(0.93), np.log(1.8))),
    "5 competitors lean too": dict(comp_lean=0.05),
    "6 all but the crash": dict(phi_vol=0.35, vol_mult=2.0, put_buy=0.6, call_buy=0.4, comp_lean=0.05),
}
COLS = ["P&L per day $", "Sharpe (daily, ann.)", "contracts per day", "edge $/contract",
        "adverse $/contract", "inventory $/contract", "net $/contract", "worst day $",
        "max |vega| $/pt (median ep.)"]
pd.set_option("display.width", 250)
book, spot = load_book()
tables, raw = {}, {}
for name, kw in SCENARIOS.items():
    tab, res = run_grid(book, spot, POLS, SEEDS, **{**BASE, **kw})
    tables[name] = tab
    raw[name] = {p: [dict(daily=r["daily_pnl"], vega=r["vega_path"]) for r in v] for p, v in res.items()}
    print(f"\n=== {name}")
    print(tab[COLS].round(2).to_string())
# the crash day itself (day index 5): what each policy lost that day
print("\n=== crash day (day 5) P&L across seeds")
for p in POLS:
    d5 = np.array([x["daily"][5] for x in raw["4 crash on day 5"][p]])
    v4 = np.array([x["vega"][4] for x in raw["4 crash on day 5"][p]])
    print(f"{p:22s} mean {d5.mean():12,.0f}  worst {d5.min():12,.0f}  best {d5.max():12,.0f}"
          f"  | vega held into it: median {np.median(v4):9,.0f}, range {v4.min():9,.0f} to {v4.max():9,.0f}")
pd.to_pickle(dict(tables=tables, raw=raw), "data/holdout_results.pkl")
