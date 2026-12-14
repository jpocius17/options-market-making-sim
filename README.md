# Making Markets in SPY Options: A Simulation

I built a simulator of the options market-making job on top of the SPY volatility surface from my [volatility project](https://github.com/jpocius17/volatility-pricing-hedging). It quotes 51 SPY options against simulated customers, some of whom know where spot or implied vol is going. It hedges delta in SPY shares, manages vega inventory, and breaks the P&L into spread captured, fees, adverse selection, hedge costs and inventory.

There's no free history of option quotes and trades, so the order flow is simulated and every result depends on that model. The real inputs are the starting smiles, each option's quoted spread and share of volume (from a December 11, 2026 SPY snapshot), and the vol dynamics (from the VIX and S&P 500 since 2010).

The full write-up is in [REPORT.md](REPORT.md), and the notebook with the code and output is [MarketMaking_Research.ipynb](MarketMaking_Research.ipynb).

A few results:

- Joining the real SPY spread with no risk controls keeps about $5.70 of spread per contract. Traders who know where vol is going take a growing share of it: $2.15 a contract when they send 20% of the orders, and the quote loses money somewhere past 50%.
- Delta isn't the risk I'm paid to take, but leaving it open after fills gives money to directional traders. A 5,000-share hedge band turned a profitable quote into a losing one.
- A vega limit with quotes that lean against inventory was the biggest improvement. It took the Sharpe from about 5 to over 30, and it also cut adverse selection, because the vol traders all push the book the same way.
- I locked a policy on research seeds and ran it once on new seeds and six stress markets. It held up in all of them, but a crash day (spot −7% overnight, vol to 35) still cost it up to $1.0 million, about 26 average days of profit.
- Reading customer flow helped only while competitors didn't do it too. Once they did, most of that gain went away.
- After the holdout I looked at why the crash hurt so much. By vega the books were nearly flat, but the worst-hit ones were mostly short out-of-the-money puts. On the research seeds, a $100,000 stress-loss limit (spot −5%, surface ×1.5) cut the worst crash day from $1.2 million to $218,000 for 12% of daily P&L. A gamma limit cost more and saved less.

![Holdout results](figures/holdout_scenarios.png)

## Files

| File | What it does |
|---|---|
| `MarketMaking_Research.ipynb` | The notebook, already run (built by `build_notebook.py`) |
| `mm_lib.py` | The simulator: real inputs, simulated market and order flow, the market maker's loop (numba), P&L split |
| `explore_market.py` | Real SPY spreads and volume by moneyness from the snapshot |
| `research.py` | Tests the levers on research seeds 0–99 and picks a policy by a fixed rule (output in `data/research_output.txt`) |
| `LOCKED_POLICY.md` | The policy and the stress markets, written down before the holdout |
| `holdout.py` | The single run on seeds 1000–1199 (output in `data/holdout_output.txt`) |
| `addendum_crash_limits.py` | Added after the holdout: what drove the crash loss, and gamma vs. stress-loss limits on research seeds (output in `data/addendum_output.txt`) |
| `make_figures.py` | The charts in `figures/` |

## Running it

Python 3 with pandas, numpy, scipy, numba and matplotlib. The simulator reads the SPY snapshot and the saved surface fits from the volatility project, so clone [volatility-pricing-hedging](https://github.com/jpocius17/volatility-pricing-hedging) next to this repo as `OptionsProject` and run its `get_data.py` and then `surface.py` once. Then run `research.py`, `holdout.py`, `addendum_crash_limits.py` and `make_figures.py`, and open the notebook. `research.py` and `holdout.py` take several minutes each, and the rest about a minute.

The main assumptions are in the report: the informed share of orders, a 25% fill share when my quote ties the market's, $0.15 a contract in fees, and realized vol equal to at-the-money implied vol.
