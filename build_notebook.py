"""Builds MarketMaking_Research.ipynb: the options market-making simulator."""
import nbformat
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

C = []
A = C.append

A(md("""# Making Markets in SPY Options: A Simulation

An options market maker quotes a bid and an offer on hundreds of options at once. They earn the spread, hedge the delta, and try not to get run over by people who know more than they do. I wanted to see how those pieces fit together and which decisions actually matter, so I built a simulator of the job on top of the SPY volatility surface from my volatility project.

There's no free history of option quotes and trades, so the order flow here is simulated, and every result depends on that model. Everything I could take from real data I did. The starting smiles, the strikes, each option's real quoted spread and each option's share of traded volume all come from the December 11, 2026 SPY snapshot. How the vol level moves, how fast it mean-reverts and how it moves against spot come from the VIX and the S&P 500 since 2010.

What I found:

1. Joining the real SPY spread with no risk controls keeps $5.70 of spread per contract. Traders who know where vol is going take a growing share of that. With 20% of orders from them, $2.15 is gone in the 30 minutes after each trade. Near 55% the quote loses money.
2. Hedging delta right after every fill matters even though delta isn't the risk I'm paid for. Directional traders profit from any delta left open. With a 5,000-share hedge band, the same quote lost money.
3. A vega limit with quotes that lean against inventory was the biggest improvement. Vol traders all push the book the same way, so leaning against inventory also stops me from selling them cheap vol over and over. The Sharpe ratio went from about 5 to over 30, and the worst day got five to ten times smaller.
4. Moving my own vol a little after customers buy vega helped more, but only because the simulated competitors don't do it. When they did, most of that gain disappeared, and the plain quote lost money.
5. I locked the policy on research seeds and ran it once on new seeds and six stress markets. It held up in all of them except the crash. A 7% gap down with vol jumping to 35 cost the locked policy up to $1.0 million in a day, about 26 average days of profit. The plain quote lost up to $2.9 million.
6. After the holdout I looked at why. By vega the books were nearly flat, but the worst-hit ones were mostly short out-of-the-money puts, which an 80% jump in the surface and a 7% gap hit hardest. On the research seeds, a stress-loss limit cut the worst crash day by more than 80% for 12% of daily P&L. A gamma limit cost more and saved less.

The notebook is organized like this:
1. Setup and the real market inputs
2. How the simulator works, and one simulated market
3. How much informed flow a plain quote can take
4. Research: hedging, spread, inventory and flow
5. The locked policy and the holdout
6. Addendum after the holdout: which limit would have helped in the crash?
7. What I'd take from this, and the limits

*The research and holdout scripts take several minutes each. This notebook reruns the quick parts and loads their saved results for the rest, so it runs in about a minute.*"""))

A(code("""import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

sys.path.insert(0, os.getcwd())
import mm_lib as mm

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
plt.rcParams['figure.figsize'] = (11, 4)
plt.rcParams['axes.grid'] = True
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
book, spot = mm.load_book()
print('options in the book:', len(book), '| SPY close on the snapshot day:', round(spot, 2))"""))

# ---------------------------------------------------------------- 1
A(md("""---
## 1. Setup and the real market inputs

The book is 51 SPY options: out-of-the-money puts and calls from 88% to 106% of the forward, on $5 strikes, for two expirations. The January 15, 2027 expiry was 35 days out on the snapshot date and the February 19 expiry was 70 days out. The smile for each expiry is the SVI fit from my volatility project.

The table shows each option's real quoted half-spread converted to vol points, which is how a market maker thinks about it. SPY is one of the tightest option markets there is. A typical half-spread is under a tenth of a vol point, or about $5 to $10 a contract near the money."""))

A(code("""b = book.copy()
b['type'] = np.where(b.call, 'call', 'put')
b['moneyness'] = (b.strike / b.F0).round(3)
b['expiry'] = b.expiry.dt.date
show = b[['expiry', 'strike', 'type', 'moneyness', 'iv0', 'half_vp', 'weight']].rename(columns={
    'iv0': 'implied vol', 'half_vp': 'half-spread (vol pts)', 'weight': 'share of flow'})
print(show.iloc[::3].round(4).to_string(index=False))
print('\\nmedian half-spread, vol points:', round(b.half_vp.median(), 3))"""))

A(md("""The vol dynamics come from the daily VIX and S&P 500 since 2010. I let the whole surface scale up and down with one vol factor. The longer expiry moves less (by the square root of the expiry ratio), and the smile moves with the forward ("sticky moneyness")."""))

A(code("""opt = os.path.join('..', 'OptionsProject', 'data')
v = pd.read_csv(os.path.join(opt, 'VIX_History.csv'))
v.columns = [c.strip().upper() for c in v.columns]
vix = v.set_index(pd.to_datetime(v.DATE, format='mixed')).CLOSE
spx = pd.read_csv(os.path.join(opt, 'SPX.csv'), index_col=0, parse_dates=True).Close
m = pd.DataFrame({'vix': vix, 'spx': spx}).dropna().loc['2010':]
dlv = np.log(m.vix).diff().dropna()
x = m.vix - m.vix.mean()
ar = np.polyfit(x.shift().dropna(), x.iloc[1:], 1)[0]
print(f'daily st.dev of log VIX changes: {dlv.std():.3f}   robust (1.4826 x median abs): {1.4826 * dlv.abs().median():.3f}')
print(f'correlation of S&P 500 returns and VIX changes: {np.log(m.spx).diff().corr(m.vix.diff()):.2f}')
print(f'VIX mean-reversion half-life: {np.log(0.5) / np.log(ar):.1f} trading days')
print(f'used in the simulator: {mm.VOL_DAILY} daily, {mm.VOL_HALFLIFE} days, correlation {mm.RHO}, '
      f'{mm.OVERNIGHT:.0%} of daily variance overnight')"""))

# ---------------------------------------------------------------- 2
A(md("""---
## 2. How the simulator works

Each run is 10 trading days of one-minute steps. The market is simulated first, and every quoting policy then trades against that same market, so differences between policies aren't luck of the draw.

The market:
- SPY follows the vol level, with a quarter of each day's variance arriving overnight when nobody can trade. Realized vol equals the front at-the-money implied vol, so there is no volatility risk premium to collect by accident.
- Competitors quote every option at fair value plus or minus the real half-spread, rounded to the penny. When my quote ties theirs I get a customer order 25% of the time. When my quote is better I get all of it, and when it's worse I get nothing.
- Customer orders arrive in proportion to each option's real volume. Their size averages 10 contracts, and I see 10% of the snapshot's volume, about 1,900 orders a day.
- Three kinds of customer. Noise traders buy or sell at random. Directional traders know each option's full fair value 30 minutes ahead, or at the close if that comes first (mostly the spot move). Vol traders know only the coming change in implied vol, which a delta hedge can't touch. Informed traders trade only when the best price is wrong compared to what they know.

The market maker's levers: how wide to quote compared with the market, how much delta to tolerate before hedging, a vega limit and how hard to lean quotes against vega inventory, and how much to move their own vol after customers buy or sell vega.

The P&L breaks into five pieces:
- Spread captured: fill price against fair value at the moment of the fill.
- Fees: $0.15 a contract.
- Adverse selection: how far fair value moved against the fill in the next 30 minutes (or until the close), after the delta hedge.
- Hedge costs: $0.006 a share.
- Inventory: everything else, meaning positions held past 30 minutes, overnight gaps, theta and gamma, and delta drift inside the hedge band.

Here is one simulated market, and two quoting policies trading it."""))

A(code("""mkt = mm.simulate_market(book, spot, 10, seed=1000, phi_dir=0.2, phi_vol=0.2)
LOCKED = dict(band=0, mult=1.0, vlim=25_000, skew=1.0, lean_v=0.05, flow_hl=5, widen=0.0)
r_join = mm.run(mkt, mm.policy())
r_lock = mm.run(mkt, mm.policy(**LOCKED))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
t = np.arange(len(mkt['S'])) / 390
ax[0].plot(t, mkt['S'], color='#333333', lw=1); ax[0].set_title('SPY (simulated)'); ax[0].set_xlabel('trading day')
ax[1].plot(t, 100 * mkt['iv_atm'], color='#333333', lw=1); ax[1].set_title('Front at-the-money vol, %'); ax[1].set_xlabel('trading day')
for r, lab, c in [(r_join, 'join and hedge', ORANGE), (r_lock, 'locked policy', BLUE)]:
    ax[2].plot(np.arange(1, 11), np.cumsum(r['daily_pnl']) / 1000, marker='o', color=c, label=lab)
ax[2].set_title('Cumulative P&L, $000'); ax[2].set_xlabel('trading day'); ax[2].legend()
plt.tight_layout(); plt.show()
for r, lab in [(r_join, 'join and hedge'), (r_lock, 'locked policy')]:
    print(f"{lab:15s} contracts {r['contracts']:8,.0f}  spread {r['edge']:10,.0f}  fees {r['fees']:8,.0f}  "
          f"adverse {r['adverse']:10,.0f}  hedge {r['hedge_costs']:8,.0f}  inventory {r['inventory']:10,.0f}  total {r['total']:10,.0f}")"""))

# ---------------------------------------------------------------- 3
A(md("""---
## 3. How much informed flow can a plain quote take?

Here the policy is to join the market on every option and hedge whenever delta passes 200 shares, with no other controls. The directional share stays at 20% and the vol-informed share goes from 0% to 60%. Each row is 100 ten-day runs on research seeds 0–99."""))

A(code("""R = pd.read_pickle('data/research_results.pkl')
COLS = ['P&L per day $', 'Sharpe (daily, ann.)', 'contracts per day', 'vol-informed share of our fills',
        'edge $/contract', 'fees $/contract', 'adverse $/contract', 'hedge $/contract',
        'inventory $/contract', 'net $/contract', 'worst day $', 'max |vega| $/pt (median ep.)']
print(R['informed_sweep'][COLS].round(2).to_string())
display(Image('figures/informed_sweep.png'))"""))

A(md("""Spread captured hardly changes as informed flow grows, because I'm still filling at the same prices. What changes is what happens after the fill. Each contract a vol trader takes from me costs about $15 within 30 minutes. A quote at the real SPY spread breaks even somewhere past 50% vol-informed orders.

That's also the honest problem with this whole exercise: I can't measure the real informed share from free data. The base market in the rest of the notebook uses 20% directional and 20% vol-informed orders. At that mix, informed flow takes about 40% of the spread from a plain quote, which seemed reasonable to me, but it's a judgment. That's why the holdout also tests 35%."""))

# ---------------------------------------------------------------- 4
A(md("""---
## 4. Research: hedging, spread, inventory and flow

I set the rule for choosing before running anything. I go through the levers in order: hedge band, spread, inventory, then flow. For each one I keep the setting with the best daily Sharpe ratio, unless another setting earns at least 10% more per day for a Sharpe no more than 10% lower.

After the first pass I noticed the spread had been chosen before any inventory control existed, so I added a second pass over all four levers. Both passes use research seeds 0–99 only. The tables below are the second pass. The full output of both passes is in `data/research_output.txt`."""))

A(code("""for name in [k for k in R if k.startswith('pass')]:
    if name.startswith('pass 1'):
        continue
    print('===', name)
    print(R[name][COLS].round(2).to_string())
    print()
print('chosen policy:', R['chosen'])"""))

A(md("""What the research showed:

- Hedge band. Delta isn't the risk a market maker is paid to take, but directional traders profit from any delta left open after a fill. Hedging every fill and hedging past 200 shares came out nearly the same. Letting 5,000 shares ride turned a profitable quote into a losing one in the first pass.
- Spread. Quoting inside the market (0.5× or 0.75× the real half-spread) wins much more volume, up to four times as much before the inventory controls. In the first pass it also built huge vega positions and much worse days. With the controls on, 0.75× earned a bit more per day but at a lower Sharpe, so the rule kept joining the market.
- Inventory. This was the biggest effect. A vega limit alone helps. Leaning quotes against inventory as well helps much more, and the surprise was that it also cut adverse selection. Vol traders all push the book the same way, so a book that leans against its own vega stops selling cheap vol to them over and over. The inventory controls took the Sharpe from about 5 to over 30.
- Flow. Moving my vol a little after customers buy vega (0.05 vol points per $10,000 of net vega) turned the 30-minute markout positive. Leaning harder earned less, and at 0.4 it lost money, because I was giving away the spread to get ahead of moves that mostly didn't come. Widening on one-sided flow just lost volume.
- Fees. $0.15 to $0.50 a contract moves the result by less than 10%, because the net per contract is around $6.

The Sharpe ratios here are much higher than anything in my other projects. That's partly what market making is: thousands of small trades a day, each with a small edge. But it's also the model. There's no latency, no outages, no competitors with inventory, and no customers who adapt. I'd trust the comparisons between policies much more than the levels."""))

# ---------------------------------------------------------------- 5
A(md("""---
## 5. The locked policy and the holdout

I wrote the policy into `LOCKED_POLICY.md` before running anything else:
- Join the market's spread.
- Hedge every fill.
- Hard vega limit of $25,000 per vol point.
- Lean quotes against vega by one half-spread at the limit.
- Move my vol 0.05 vol points per $10,000 of net customer vega bought, with a 5-minute half-life.

The holdout is new seeds 1000–1199, in the base market and in six stress markets that I also wrote down before running:
1. More vol-informed flow (35% of orders).
2. Vol of vol doubled.
3. Customers buy puts and sell calls, 60/40, the usual hedger and overwriter pattern.
4. A crash at day 5's open: spot −7% and the surface up 80%. Days are counted from 0, so this is the sixth of the ten days.
5. Competitors lean on flow exactly as I do.
6. All of 1, 2, 3 and 5 together.

`holdout.py` ran once. Each market shows the locked policy, the plain join-and-hedge quote, and the locked policy without the flow lean."""))

A(code("""H = pd.read_pickle('data/holdout_results.pkl')
HC = ['P&L per day $', 'Sharpe (daily, ann.)', 'contracts per day', 'edge $/contract', 'adverse $/contract',
      'inventory $/contract', 'net $/contract', 'worst day $', 'max |vega| $/pt (median ep.)']
for name, tab in H['tables'].items():
    print('===', name)
    print(tab[HC].round(2).to_string())
    print()
display(Image('figures/pnl_attribution.png'))
display(Image('figures/holdout_scenarios.png'))"""))

A(code("""print('crash day (day 5) P&L across the 200 holdout seeds')
for p in ['locked', 'join and hedge', 'locked, no flow lean']:
    d5 = np.array([x['daily'][5] for x in H['raw']['4 crash on day 5'][p]])
    v4 = np.array([x['vega'][4] for x in H['raw']['4 crash on day 5'][p]])
    avg = H['tables']['base'].loc[p, 'P&L per day $']
    print(f"{p:22s} worst {d5.min():12,.0f} ({-d5.min() / avg:4.0f} average base days)   "
          f"vega held into it: {v4.min():9,.0f} to {v4.max():9,.0f}")"""))

A(md("""The holdout mostly matched the research. In the base market the locked policy made $39,100 a day at a Sharpe of 45, against $16,700 and 6.3 for the plain quote. Its worst day was −$15,000 against −$296,000.

The stress markets were more interesting:
- More informed flow and doubled vol of vol hurt the plain quote badly. They didn't hurt the locked policy, because its flow lean gets more out of informed traders when there are more of them, or when vol moves more. I don't believe that part. It comes from informed traders in the model who keep trading the same way however much I learn from them.
- When competitors also lean on flow (market 5), the locked policy's lead over the no-lean version shrinks from $13,000 a day to $5,000. The plain quote loses money, because it's now the stale quote everyone else has moved away from, so it gets all the toxic flow. That's the most realistic result here: the advantage from reading flow lasts only as long as you read it faster than everyone else.
- Market 3 looks better for everyone, but for a bad reason. In my model realized vol equals at-the-money vol, so the extra implied vol on out-of-the-money puts is free money. In the real market it's crash insurance, and market 4 is the bill. The locked policy held at most $17,500 of vega into the crash, and the crash still cost it up to $1.0 million on the day. That was mostly gamma on a 7% overnight gap that nobody could hedge, plus the jump in vol.
- With everything bad at once (market 6), the locked policy still made money at a Sharpe of 8. Without the flow lean it lost $36,000 a day, and the plain quote lost $110,000 a day."""))

# ---------------------------------------------------------------- 6 addendum
A(md("""---
## 6. Addendum after the holdout: which limit would have helped in the crash?

The obvious question about the crash is why the policy had no gamma limit. I added this after seeing the holdout, so it isn't a clean test. It runs on the research seeds only, uses the same crash as holdout market 4, and leaves the locked policy and its holdout results alone. The code is `addendum_crash_limits.py`.

Part 1 reprices the locked policy's book under the crash the night before it happens, and checks which numbers would have warned about the loss."""))

A(code("""AD = pd.read_pickle('data/addendum_results.pkl')
d = AD['diagnosis']
print('correlation with the actual crash-day P&L (100 research seeds):')
print(d.corr()['actual'].drop('actual').round(2).to_string())
print('\\nthe five worst crash days:')
print(d.sort_values('actual').head(5).round(0).to_string(index=False))
print(f'\\nmedian vega the night before: {d.vega.median():,.0f} per vol point')"""))

A(md("""Repricing the book matches the crash-day loss almost exactly, with a correlation of 0.99. Vega and dollar gamma barely predict it, at 0.10 and 0.48. The books went in close to vega-flat, but four of the five worst were net short puts, and net puts alone has a correlation of 0.75 with the loss. An 80% jump in the surface moves a 30-vol put many more vol points than a 19-vol option, and a 7% gap pushes those puts toward the money.

Part 2 adds a gamma limit (on the P&L of a 1% move) or a stress-loss limit to the locked policy. The stress-loss limit caps the delta-hedged loss if spot fell 5% and the surface rose 50%. I used a milder scenario than the crash on purpose, so the limit isn't tuned to the event it's judged on. Past either limit I stop quoting the side that makes it worse, with or without leaning quotes (skew 1 or 0)."""))

A(code("""print(AD['limits'].round(0).to_string())
display(Image('figures/crash_limits.png'))"""))

A(md("""A $100,000 stress-loss limit cut the worst crash day from $1.2 million to $218,000 and cost 12% of normal-day P&L, with the Sharpe going from 43 to 40. Gamma limits cost more and saved less. The tightest one gave up half the daily P&L and still left a $562,000 worst day, because gamma describes small moves and the crash isn't one. Real desks limit the loss in a set of scenarios for the same reason."""))

# ---------------------------------------------------------------- 7
A(md("""---
## 7. What I'd take from this, and the limits

What I'd take from it:
- The spread is the revenue. What separates a good options market maker from a bad one is what happens after the fill: how fast delta gets hedged, how much vega the book is allowed to hold, and how quickly quotes move when flow is one-sided.
- Inventory skew is more than risk control. When informed traders all push the same way, a book that leans against its own position is also updating its fair value.
- Reading flow pays only when you read it before the rest of the market. A slow quote at a fair price is the one that gets picked off.
- The real risk is the gap you can't trade through. Every policy had its worst day on the crash. Limits only change how bad it is, and the useful one limits the loss in a scenario, not gamma.

Limits:
- The order flow is a model. The informed share, how far informed traders see, the 25% tie share and how much flow I see are all assumptions, and the dollar results scale with them.
- Competitors quote fair value plus a fixed spread. They have no inventory and only lean on flow in one stress market.
- Realized vol equals at-the-money vol, so the smile's extra implied vol in the wings is free in the model (see market 3).
- Hedging uses the plain Black-Scholes delta. In this model the smile moves with spot and vol moves against spot, so a skew-adjusted delta would be more accurate. Some of the measured adverse selection and inventory is hedging with the wrong delta.
- Time decay runs smoothly through each trading day, with no overnight jump.
- When my quote moves a penny ahead of the competitors, they never respond, so part of the extra volume would get competed away.
- Steps are one minute, with no quote latency, no partial fills, no early exercise, no expiry or pin risk, and only two expiries. The book is marked at fair value at the end of each run rather than unwound.
- Fees ($0.15 a contract) and hedge costs ($0.006 a share) are assumptions. Real market-maker fees vary by exchange and volume tier.
- The crash addendum came after the holdout, so it's research, not a test.

What I'd do next:
- Let competitors hold inventory and skew too.
- Give customers memory, so informed traders trade less once quotes start moving against them.
- Add a second underlying (QQQ or IWM) so a firm-wide vega limit has to choose between books.
- Price the skew properly, either with a stochastic-vol model that's consistent with the smile, or by charging a crash premium in the vega limit."""))

nb = new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, "MarketMaking_Research.ipynb")
print("written")
