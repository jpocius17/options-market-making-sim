"""What does the real SPY option market look like? Quoted spreads (in dollars and
vol points) and traded volume by moneyness, from the December 11, 2026 snapshot."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "../OptionsProject")
from surface_lib import b76_vega, prepare

snap = pd.read_pickle("../OptionsProject/data/spy_chain_2026-12-11.pkl")
res = pd.read_pickle("../OptionsProject/data/surface_results.pkl")
asof, spot = snap["asof"], snap["spot"]
c = prepare(snap["chain"], asof)
print("expiries with fits:", [str(e.date()) for e in sorted(res["fits"])])
pd.set_option("display.width", 200)
for exp in [pd.Timestamp("2027-01-15"), pd.Timestamp("2027-02-19")]:
    f = res["fits"][exp]
    sm = res["smiles"][exp].copy()
    sm["half"] = (sm.ask - sm.bid) / 2
    sm["half_volpts"] = 100 * sm.half / sm.vega
    sm["mny"] = sm.strike / f["F"]
    sm = sm[(sm.mny > 0.85) & (sm.mny < 1.08)]
    sm["bucket"] = pd.cut(sm.mny, [0.85, 0.9, 0.94, 0.97, 0.99, 1.01, 1.03, 1.05, 1.08])
    g = sm.groupby("bucket", observed=True).agg(n=("strike", "size"), mid=("mid", "median"),
        half=("half", "median"), half_volpts=("half_volpts", "median"), iv=("iv", "median"),
        vol=("volume", "sum"), oi=("openInterest", "sum"))
    print(f"\n{exp.date()}  T={f['T']*365:.0f}d  F={f['F']:.2f}  strikes in range {len(sm)}")
    print(g.round(3).to_string())
    print("strike spacing:", np.diff(np.sort(sm.strike.unique()))[:5], "median", np.median(np.diff(np.sort(sm.strike.unique()))))
