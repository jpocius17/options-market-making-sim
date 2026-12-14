# Making Markets in SPY Options: A Simulation

December 14, 2026

My volatility project was about pricing options and the premium in selling them. This one is about the job itself. An options market maker quotes a bid and an offer on hundreds of options all day. They earn the spread, hedge the delta, and try not to lose it all to people who know more than they do. I wanted to know which of their decisions actually matter, and by how much.

You can't study that with free data, because nobody gives away option quote and trade histories. So I built a simulator. I want to be upfront that the order flow is a model and the dollar amounts depend on it. I used real data wherever I could, and I chose my policy on one set of simulated markets and tested it once on another, the same way I'd treat a backtest.

The short version: the spread is the revenue, and the result depends on what happens after the fill. Fast delta hedging, a vega limit with quotes that lean against inventory, and a small adjustment to fair value when customer flow is one-sided turned a quote that informed traders were bleeding into a steady earner. What none of it fixes is a gap you can't trade through.

# 1. What's real and what's simulated

Real, from the December 11, 2026 SPY option snapshot:
- The book: 51 out-of-the-money options from 88% to 106% of the forward, on $5 strikes, in the January 15 and February 19, 2027 expiries (35 and 70 days out).
- The starting smile for each expiry, from the SVI fits in my volatility project.
- Each option's real quoted half-spread. In vol points the median is under 0.1, so SPY is one of the tightest option markets there is.
- Each option's share of traded volume, which sets where customer orders arrive.

Real, from the daily VIX and S&P 500 since 2010:
- The vol level moves about 6% a day (robust estimate) and mean-reverts with a half-life of about 17 days.
- Vol moves against spot with a correlation of −0.75 (I measured −0.81).

Simulated:
- SPY's path, with a quarter of each day's variance arriving overnight when nobody can trade.
- The surface moves: one vol factor, sticky moneyness, with the longer expiry moving less.
- Competitors, who quote every option at fair value plus or minus the real half-spread.
- Customers, about 1,900 orders a day averaging 10 contracts. Noise traders buy or sell at random. Directional traders know each option's fair value 30 minutes ahead (or at the close, if that comes first). Vol traders know only the coming change in implied vol over the same window, so a delta hedge does nothing against them.

If my quote is better than the competitors' I get the whole order. If it ties I get it 25% of the time, and if it's worse I get nothing. Every policy trades against the same simulated markets, so the differences between policies aren't luck. Fees are $0.15 a contract and hedging costs $0.006 a share.

I split the P&L into five pieces:
- Spread captured: the fill against fair value at the moment of the fill.
- Fees.
- Adverse selection: how far fair value moved against me in the 30 minutes after a fill (or until the close), net of the delta hedge.
- Hedge costs.
- Inventory: everything else, including positions held longer, overnight gaps and delta drift between hedges.

# 2. How much informed flow can a plain quote take?

The simplest policy is to join the market's spread on everything and hedge delta when it passes 200 shares. I held directional traders at 20% of orders and varied the vol-informed share.

![Joining the market with no risk controls](figures/informed_sweep.png)

| Vol-informed share of orders | 0% | 20% | 45% | 60% |
|---|---|---|---|---|
| Spread captured, $ per contract | 5.77 | 5.70 | 5.59 | 5.51 |
| Adverse selection, $ per contract | −0.39 | −2.15 | −4.81 | −6.79 |
| Net, $ per contract | 5.06 | 3.40 | 1.12 | −0.69 |
| Sharpe ratio (daily P&L, annualized) | 9.8 | 5.4 | 1.2 | −0.6 |

Each contract a vol trader takes from me costs about $15 within half an hour, against the $5 to $6 of spread I collect. The real informed share can't be measured from free data. For the rest of the project I used 20% directional and 20% vol-informed orders. That gives up about 40% of the spread to informed traders, which seemed reasonable, but it is a judgment call. The holdout also tests a worse case.

# 3. Research

I tuned four levers on research seeds 0–99 (100 simulated 10-day markets): the hedge band, the spread, inventory controls, and leaning on flow. I fixed the selection rule first. For each lever I kept the setting with the best Sharpe ratio, unless another earned at least 10% more a day for a Sharpe no more than 10% lower. After one pass I noticed I'd chosen the spread before any inventory control existed, so I did a second pass over all four. Both passes used the research seeds only.

What mattered:

Hedge band. Directional traders know the spot move, and any delta I leave open after a fill pays them. Hedging every fill and hedging past 200 shares came out about the same. Letting 5,000 shares ride turned a profitable quote into one that lost $2,300 a day.

Spread. Quoting inside the market wins much more volume. Without inventory controls it also built vega positions over $200,000 per vol point and produced days down more than $1.3 million. With the controls on, quoting at 0.75× the real spread earned about 7% more a day at a lower Sharpe, so the rule kept joining the market.

Inventory. This was the biggest effect. A hard vega limit helps, and leaning both quotes against the book's vega helps more. The surprise was that the skew also cut adverse selection, from −$2.15 to under −$0.40 a contract. Vol traders all push the book the same way, so a book that leans against its own vega stops selling them cheap vol over and over. The Sharpe went from about 5 to over 30, and the worst day got five to ten times smaller.

Flow. If customers across the market have been buying vega for the last few minutes, vol is probably going up, so I raise my vol a little: 0.05 vol points per $10,000 of net vega bought, with a 5-minute half-life. That turned the 30-minute markout positive. Leaning harder earned less, and at 0.4 vol points it lost money. Widening on one-sided flow just lost volume.

Fees. Going from $0.15 to $0.50 a contract moved the result by about 6%.

The locked policy joins the market, hedges every fill, holds at most $25,000 of vega per vol point, leans its quotes one half-spread against vega at the limit, and uses the 0.05 flow lean. On the research seeds it made $38,700 a day at a Sharpe of 43. The details are in [LOCKED_POLICY.md](LOCKED_POLICY.md).

The Sharpe ratios are far above anything in my other projects. Part of that is the nature of market making, with thousands of trades a day and a small edge on each. Part of it is the model. There's no latency, no outages, competitors don't hold inventory, and customers never change how they trade. I'd trust the comparisons between policies much more than the levels.

# 4. The holdout

Before running anything else I wrote down the policy and six stress markets. Then I ran `holdout.py` once on new seeds 1000–1199. Each market compares the locked policy with the plain join-and-hedge quote and with the locked policy minus the flow lean.

![Holdout results](figures/holdout_scenarios.png)

| Market | Locked: $/day | Locked: Sharpe | Join and hedge: $/day | Join and hedge: Sharpe | No flow lean: $/day | No flow lean: Sharpe |
|---|---|---|---|---|---|---|
| Base | 39,100 | 44.9 | 16,700 | 6.3 | 26,000 | 36.0 |
| 1. Vol-informed 35% | 38,300 | 42.8 | 9,600 | 3.0 | 21,700 | 31.0 |
| 2. Vol of vol doubled | 58,300 | 31.9 | 3,900 | 0.6 | 23,500 | 18.8 |
| 3. Customers buy puts, sell calls | 56,600 | 41.6 | 34,400 | 5.0 | 42,100 | 32.7 |
| 4. Crash on day 5 | 39,000 | 4.3 | 23,200 | 1.0 | 29,400 | 3.9 |
| 5. Competitors lean too | 24,500 | 36.8 | −3,800 | −0.2 | 19,200 | 20.8 |
| 6. All but the crash | 18,000 | 8.1 | −110,200 | −1.4 | −36,200 | −12.5 |

![Where the money comes from](figures/pnl_attribution.png)

The base market matched the research closely. The locked policy's worst day was −$15,000. The plain quote's was −$296,000.

The stress markets taught me more:

- More informed flow and doubled vol of vol barely touched the locked policy. That's because its flow lean gets more from informed traders when there are more of them or when vol moves more. I don't believe this part. It comes from model customers who keep trading the same way no matter how much I learn from them.
- When competitors lean on flow too, the locked policy's lead over the no-lean version falls from $13,000 a day to $5,000. The plain quote loses money, because it's now the one stale price in the market and every informed trader comes to it. I think this is the most realistic result in the project: reading flow pays only while you do it faster than everyone else.
- Customers buying puts looks good for everyone, for the wrong reason. In my model realized vol equals at-the-money vol, so the extra implied vol on low-strike puts is free money. In real markets that extra vol pays for crash risk, which is what market 4 shows.
- The crash: spot gaps down 7% at the open of the sixth of the ten days and the surface jumps 80%. The locked policy held at most $17,500 of vega going in and still lost up to $1.0 million that day, about 26 average days of profit. The version with even less vega lost up to $850,000, so most of the damage was gamma on a gap nobody could hedge. The plain quote, holding up to $150,000 of vega, lost up to $2.9 million.
- With everything going wrong at once except the crash, the locked policy still made money. Without the flow lean it lost $36,000 a day, and the plain quote lost $110,000.

# 5. Addendum: which limit would have helped in the crash?

I added this after the holdout, because the obvious question about the crash result is why the policy had no gamma limit. Since I'd already seen the crash, this isn't a clean test. It runs on the research seeds only, and the locked policy and its holdout numbers stay as they are. The code is in `addendum_crash_limits.py`.

First I repriced the locked policy's book under the crash the night before it happened, on each of the 100 research seeds. That repricing matches the actual crash-day P&L with a correlation of 0.99. The greeks a limit would normally watch don't predict it well. The book's vega has a correlation of only 0.10 with the loss, and its dollar gamma 0.48. The median book went into the crash with under $700 of vega, so by the usual numbers it was nearly flat.

The worst seed shows why. Going into the crash, that book was net short 755 puts and long 78 calls, with only $1,620 of vega. An 80% jump in the surface moves a 30-vol put much further than a 19-vol at-the-money option, and a 7% gap pushes the short puts toward the money. Repriced, the spot move alone cost $804,000 and the vol jump alone $807,000. On the day it lost $1.2 million.

So I compared two extra limits on top of the locked policy. One is a gamma limit, on the P&L of a 1% move. The other is a stress-loss limit: the delta-hedged loss if spot fell 5% and the surface rose 50%. I used a milder scenario than the crash on purpose, so the limit isn't tuned to the exact event it's judged on. Each limit works like the vega limit: past it I stop quoting the side that makes things worse. I also tried each one with quotes leaning against it. The table shows the versions without leaning. Leaning helped the stress limit a little on the typical crash day and made the gamma limit worse. The full table is in `data/addendum_output.txt`.

| Limit added to the locked policy | P&L per day | Sharpe | Crash day, 10th percentile | Crash day, worst |
|---|---|---|---|---|
| None | $38,700 | 43.0 | −$373,000 | −$1,199,000 |
| Gamma, $5,000 per 1% move | $32,100 | 32.4 | −$317,000 | −$655,000 |
| Gamma, $1,000 per 1% move | $19,100 | 27.2 | −$266,000 | −$562,000 |
| Stress loss, $200,000 | $36,400 | 42.8 | −$266,000 | −$421,000 |
| Stress loss, $100,000 | $34,200 | 39.6 | −$131,000 | −$218,000 |

![Crash limits](figures/crash_limits.png)

A stress-loss limit of $100,000 cut the worst crash day by more than 80% and cost 12% of normal-day P&L. A gamma limit cost more and saved less. Even the tightest one gave up half the daily P&L and still left a $562,000 worst day, because gamma measures small moves and the crash isn't one. This matches how real desks set risk limits: on the loss in a set of scenarios, not only on the greeks.

# 6. What I take from it

The spread is the revenue. What separates a good options market maker from a bad one is everything after the fill: hedging delta immediately, capping vega, and moving quotes when inventory or flow is one-sided. The inventory skew surprised me most. It's usually described as risk control, but when informed traders all push the same way, leaning against your own position is also a way of updating fair value.

The edge from reading flow is real in the model, but it's fragile. It lasts only as long as competitors are slower. And no quoting policy fixes the overnight gap. Limits only decide how bad that day is, and the addendum showed that the limit that works is one on scenario loss, not on gamma.

# 7. Limits

- The order flow is a model. The informed share, how far informed traders can see, the 25% tie share and the share of market volume I see are all assumptions. The dollar figures scale with them.
- Competitors quote fair value plus a fixed spread. They don't hold inventory, and they only lean on flow in one stress market.
- Realized vol equals at-the-money implied vol, so wing options' extra implied vol is free in the model.
- I hedge with the plain Black-Scholes delta at each option's own vol. In my model the smile moves with spot and vol moves against spot, so the delta a desk would actually use (one that includes the skew) is different. Some of what I count as adverse selection or inventory is really hedging with the wrong delta.
- Time decay runs smoothly through each trading day, with no jump overnight. A real book loses a night's theta at the open.
- My quote moves a penny ahead of the competitors and they never respond, so part of the locked policy's extra volume would get competed away.
- One-minute steps, with no quote latency, no partial fills, no early exercise, no expiry or pin risk, and two expiries only. Positions are marked at fair value at the end of each run, not unwound.
- Fees and hedge costs are my assumptions. Real market-maker fees vary by exchange and volume tier.
- The crash addendum came after the holdout, so it's research, not a test.

# 8. What I'd do next

- Give competitors inventory and skew of their own.
- Give customers memory, so informed traders back off when quotes start moving against them.
- Add a second underlying (QQQ or IWM), so one firm-wide vega limit has to be shared between books.
- Make the smile consistent with the price dynamics, using a stochastic-vol model, so the skew is no longer free money.
