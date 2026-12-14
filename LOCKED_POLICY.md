# Locked quoting policy

Locked December 14, 2026, before any holdout run. It was chosen in `research.py` on research seeds 0–99 only, in the base market: 20% of customer orders from directional traders and 20% from vol traders, both seeing 30 minutes ahead; customers buy and sell equally; and vol of vol as measured from the VIX.

**Policy**
1. Quote every option at fair value ± the real market's half-spread for that option (1.0×, i.e., join the market), rounded outward to the penny.
2. Hedge delta after every fill: whenever the book's SPY delta is not zero, trade shares back to zero (band 0).
3. Vega limit of $25,000 per vol point. Above it, stop quoting the side that adds vega.
4. Inventory skew: move both quotes against the book's vega by 1 half-spread at the limit, scaled linearly below it.
5. Flow lean: move our vol 0.05 vol points per $10,000 of net vega that customers bought across the market. The net is decayed with a 5-minute half-life.
6. No extra widening on one-sided flow.

Costs: $0.15 per option contract and $0.006 per SPY share hedged (half a penny spread plus fees).

**Research result** (seeds 0–99, 10-day episodes): $38,700 a day, daily Sharpe 43 (annualized), 6,500 contracts a day, $5.96 net per contract. A plain "join and hedge" quote with none of the risk controls makes $14,400 a day at a Sharpe of 5.4.

**Holdout:** new seeds 1000–1199 in the base market, then the same seeds in six stress markets that I set before running:
1. More vol-informed flow: 35% of orders instead of 20%.
2. Vol of vol doubled.
3. Customers buy 60% of puts and sell 60% of calls (the usual hedger and overwriter pattern), so the book drifts short vega.
4. Crash: at day 5's open, spot falls 7% and the whole surface jumps 80% (front ATM vol from about 19.5 to 35).
5. Competitors lean on flow exactly as we do.
6. All of 1, 2, 3 and 5 together.

Note added after the run, to clarify only: days are counted from 0, so "day 5" is the sixth of the ten days.

Each is reported for the locked policy, for the plain join-and-hedge quote, and for the locked policy without the flow lean. All results are reported, whatever they show.
