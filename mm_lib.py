"""Options market-making simulator on the SPY surface.

The market (spot path, the whole option surface, competitors' quotes and customer
orders) is simulated first and is the same for every quoting policy tested on a given
seed, so policies are compared on identical markets. The market maker's loop runs in
numba.

What is real and what is simulated
- Real (December 11, 2026 SPY snapshot): the starting smile for two expiries
  (January 15 and February 19, 2027) from the SVI fits, strikes, the quoted
  half-spread of each option in vol points, and each option's share of traded volume.
- Real (VIX and S&P 500 since 2010): how much the vol level moves per day, how fast it
  mean-reverts, and how strongly it moves against spot.
- Simulated: the price path, the surface moves, competitors' quotes, and every
  customer order, informed or not. There is no free history of option quotes and
  trades, so the order flow is a model and every result here depends on it.

Units
- Option prices are per share; one contract = 100 shares.
- Vega is per 1.00 of vol per share, so one contract's vega in $ per vol point equals
  the per-share vega (x100 shares, /100 vol points).
- Time: 390 one-minute steps a day, 252 trading days a year.
"""
import sys
import os
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.join(HERE, "..", "OptionsProject")
sys.path.insert(0, OPT)
from surface_lib import svi_w  # noqa: E402

STEPS = 390
YEAR = 252
EXPIRIES = [pd.Timestamp("2027-01-15"), pd.Timestamp("2027-02-19")]

# ---- market dynamics measured from VIX / S&P 500 daily data, 2010-2026 ----
VOL_DAILY = 0.06      # daily st.dev of log changes in the vol level (VIX: robust ~5%, plain 8%)
VOL_HALFLIFE = 17     # trading days (VIX AR(1) since 2010)
RHO = -0.75           # spot-vol correlation (daily VIX changes vs S&P returns: -0.81)
STRESS_SPOT = -0.05   # stress scenario for the stress-loss limit (added after the holdout)
STRESS_VOL = 1.5
OVERNIGHT = 0.25      # share of daily variance that arrives overnight, when nobody trades
FLOW_SHARE = 0.10     # customer flow we see, as a share of the snapshot's traded volume
MEAN_SIZE = 10        # mean customer order size, contracts


def load_book():
    """The option book: out-of-the-money puts and calls from 88% to 106% of the
    forward, for the two expiries. Returns a DataFrame with strike, type, the SVI
    parameters, the real quoted half-spread (vol points) and each option's weight
    in customer flow."""
    snap = pd.read_pickle(os.path.join(OPT, "data", "spy_chain_2026-12-11.pkl"))
    res = pd.read_pickle(os.path.join(OPT, "data", "surface_results.pkl"))
    rows = []
    for exp in EXPIRIES:
        f = res["fits"][exp]
        sm = res["smiles"][exp].copy()
        sm["mny"] = sm.strike / f["F"]
        sm = sm[(sm.mny > 0.88) & (sm.mny < 1.06) & (sm.strike % 5 == 0)].sort_values("strike")
        half_vp = 100 * (sm.ask - sm.bid) / 2 / sm.vega
        # smooth odd quotes with neighbours, and keep inside a sane range
        sm["half_vp"] = half_vp.rolling(3, center=True, min_periods=1).median().clip(0.04, 0.25)
        sm["vol_sm"] = sm.volume.fillna(0).rolling(3, center=True, min_periods=1).mean()
        for _, r in sm.iterrows():
            rows.append(dict(expiry=exp, T0=f["T"], F0=f["F"], DF=f["DF"], strike=r.strike,
                             call=r.type == "C", p=f["p"], half_vp=r.half_vp,
                             volume=r.vol_sm, iv0=r.iv))
    book = pd.DataFrame(rows)
    book["weight"] = book.volume / book.volume.sum()
    spot = snap["spot"]
    return book, spot


def front_atm(book):
    b = book[book.expiry == EXPIRIES[0]].iloc[0]
    return float(np.sqrt(svi_w(0.0, *b.p) / b.T0))


def simulate_market(book, spot, days, seed, vol_mult=1.0, phi_dir=0.2, phi_vol=0.1,
                    put_buy=0.5, call_buy=0.5, crash=None, flow_share=FLOW_SHARE,
                    comp_lean=0.0):
    """Simulate one market. Returns a dict of numpy arrays for the numba loop.

    Two kinds of informed customer, each seeing `horizon` minutes ahead (within the day):
    phi_dir: share of orders from directional traders, who know the option's full fair
             value later (mostly the spot move, which a fast delta hedge offsets).
    phi_vol: share of orders from vol traders, who know only the coming change in
             implied vol (value now + vega x vol change), which a delta hedge can't touch.
    put_buy / call_buy: chance a noise order in a put / call is a buy.
    crash: (day, spot log-return, vol log-jump) applied at that day's open.
    comp_lean: competitors also move their quotes after one-sided customer vega flow,
               in the same units as the policy's lean_v (0 = they quote fair value).
    """
    rng = np.random.default_rng(seed)
    N = days * STEPS
    dt = 1.0 / (YEAR * STEPS)
    atm = front_atm(book)
    kappa = np.log(2) / (VOL_HALFLIFE / YEAR)
    nu = VOL_DAILY * vol_mult * np.sqrt(YEAR)
    intra = np.sqrt(1 - OVERNIGHT)
    z1 = rng.standard_normal(N)
    z2 = RHO * z1 + np.sqrt(1 - RHO ** 2) * rng.standard_normal(N)
    on1 = rng.standard_normal(days)
    on2 = RHO * on1 + np.sqrt(1 - RHO ** 2) * rng.standard_normal(days)
    logS = np.empty(N)
    y = np.empty(N)      # log scale of the whole surface vs today's
    ls, yy = np.log(spot), 0.0
    for t in range(N):
        if t % STEPS == 0 and t > 0:
            d = t // STEPS
            sig = atm * np.exp(yy)
            ls += sig * np.sqrt(OVERNIGHT / YEAR) * on1[d] - 0.5 * sig * sig * OVERNIGHT / YEAR
            yy += nu * np.sqrt(OVERNIGHT / YEAR) * on2[d] - kappa * yy * OVERNIGHT / YEAR
            if crash is not None and d == crash[0]:
                ls += crash[1]
                yy += crash[2]
        sig = atm * np.exp(yy)
        ls += sig * intra * np.sqrt(dt) * z1[t] - 0.5 * sig * sig * dt * (1 - OVERNIGHT)
        yy += nu * intra * np.sqrt(dt) * z2[t] - kappa * yy * dt * (1 - OVERNIGHT)
        logS[t], y[t] = ls, yy
    S = np.exp(logS)

    # the surface: today's SVI smiles, sticky in moneyness (the smile moves with the
    # forward), scaled up and down by exp(y); the longer expiry moves less
    M = len(book)
    K = book.strike.values
    T0 = book.T0.values
    damp = np.sqrt(T0.min() / T0)
    carry = (book.F0 / spot).values
    tcal = np.arange(N) / STEPS * (7 / 5) / 365    # trading days -> calendar years
    T = T0[None, :] - tcal[:, None]
    F = S[:, None] * carry[None, :]
    k = np.log(K[None, :] / F)
    w0 = np.column_stack([svi_w(k[:, j], *book.p.iloc[j]) for j in range(M)])
    iv = np.sqrt(w0 / T0[None, :]) * np.exp(y[:, None] * damp[None, :])
    sd = iv * np.sqrt(T)
    d1 = (np.log(F / K[None, :]) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    DF = book.DF.values[None, :]
    call = book.call.values[None, :]
    theo = np.where(call, DF * (F * ndtr(d1) - K * ndtr(d2)), DF * (K * ndtr(-d2) - F * ndtr(-d1)))
    # delta per share of SPY (dV/dS = dV/dF * F/S), Black-Scholes at the option's own vol
    delta = np.where(call, DF * ndtr(d1), -DF * ndtr(-d1)) * carry[None, :]
    vega = DF * F * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(T)
    # gamma per share in SPY terms, then as dollar gamma: the P&L per contract from a
    # 1% move in SPY, 0.5 x gamma x (1% of S)^2 x 100 shares
    gamma = DF * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (F * sd) * carry[None, :] ** 2
    dgamma = 0.5 * gamma * (0.01 * S[:, None]) ** 2 * 100
    # stress P&L per contract, delta-hedged: reprice at spot x (1 + STRESS_SPOT) and the
    # surface x STRESS_VOL, minus the hedge's gain (added after the holdout)
    Fs = F * (1 + STRESS_SPOT)
    ks = np.log(K[None, :] / Fs)
    ws = np.column_stack([svi_w(ks[:, j], *book.p.iloc[j]) for j in range(M)])
    ivs = np.sqrt(ws / T0[None, :]) * np.exp(y[:, None] * damp[None, :]) * STRESS_VOL ** damp[None, :]
    sds = ivs * np.sqrt(T)
    e1 = (np.log(Fs / K[None, :]) + 0.5 * sds * sds) / sds
    e2 = e1 - sds
    theo_s = np.where(call, DF * (Fs * ndtr(e1) - K * ndtr(e2)), DF * (K * ndtr(-e2) - Fs * ndtr(-e1)))
    stress = (theo_s - theo - delta * S[:, None] * STRESS_SPOT) * 100

    # customer orders: Poisson arrivals over the book in proportion to real volume
    per_day = flow_share * book.volume.sum() / MEAN_SIZE
    n = rng.poisson(per_day * days)
    ot = np.sort(rng.integers(0, N, n))
    oo = rng.choice(M, n, p=book.weight.values)
    u = rng.random(n)
    oinf = np.where(u < phi_dir, 1, np.where(u < phi_dir + phi_vol, 2, 0))
    pbuy = np.where(book.call.values[oo], call_buy, put_buy)
    oside = np.where(rng.random(n) < pbuy, 1, -1)
    osize = rng.geometric(1 / MEAN_SIZE, n)
    ou = rng.random(n)
    return dict(S=S, theo=np.ascontiguousarray(theo), delta=np.ascontiguousarray(delta),
                vega=np.ascontiguousarray(vega), stress=np.ascontiguousarray(stress), dgamma=np.ascontiguousarray(dgamma), iv=np.ascontiguousarray(iv), half_vp=book.half_vp.values.astype(float),
                ot=ot.astype(np.int64), oo=oo.astype(np.int64), oinf=oinf.astype(np.int64), oside=oside.astype(np.int64),
                osize=osize.astype(np.int64), ou=ou, comp_lean=float(comp_lean), iv_atm=atm * np.exp(y), orders_per_day=per_day)


def theo_at(book, spot, S, y, day):
    """Fair values of the book at spot S and surface scale y, `day` trading days in.
    Same formulas as simulate_market; used to reprice a book under a stress scenario."""
    K, T0 = book.strike.values, book.T0.values
    damp = np.sqrt(T0.min() / T0)
    carry = (book.F0 / spot).values
    T = T0 - day * (7 / 5) / 365
    F = S * carry
    k = np.log(K / F)
    w0 = np.array([svi_w(k[j], *book.p.iloc[j]) for j in range(len(book))])
    iv = np.sqrt(w0 / T0) * np.exp(y * damp)
    sd = iv * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    DF = book.DF.values
    return np.where(book.call.values, DF * (F * ndtr(d1) - K * ndtr(d2)), DF * (K * ndtr(-d2) - F * ndtr(-d1)))


# ---------- the market maker ----------
# policy vector layout (floats)
P_NAMES = ["mult", "skew", "vlim", "band", "lean_v", "lean_d", "flow_hl", "widen",
           "tie", "fee", "hedge_cost", "horizon", "markout", "tick", "glim", "gskew",
           "slim", "sskew"]
DEFAULT = dict(mult=1.0, skew=0.0, vlim=1e12, band=200.0, lean_v=0.0, lean_d=0.0,
               flow_hl=10.0, widen=0.0, tie=0.25, fee=0.15, hedge_cost=0.006,
               horizon=30.0, markout=30.0, tick=0.01,
               glim=1e12, gskew=0.0,   # gamma limit, $ per 1% move: off unless set
               slim=1e12, sskew=0.0)   # stress-loss limit, $: off unless set (both added after the holdout)


def policy(**kw):
    d = dict(DEFAULT)
    for k_ in kw:
        if k_ not in d:
            raise KeyError(k_)
    d.update(kw)
    return np.array([d[k_] for k_ in P_NAMES], dtype=float)


@njit(cache=True)
def _run(S, theo, delta, vega, dgamma, stress, iv, half_vp, ot, oo, oinf, oside, osize, ou, comp_lean, pol):
    mult, skew, vlim, band = pol[0], pol[1], pol[2], pol[3]
    lean_v, lean_d, flow_hl, widen = pol[4], pol[5], pol[6], pol[7]
    tie, fee, hcost, horizon = pol[8], pol[9], pol[10], int(pol[11])
    markout, tick = int(pol[12]), pol[13]
    glim, gskew = pol[14], pol[15]
    slim, sskew = pol[16], pol[17]
    N, M = theo.shape
    days = N // 390
    pos = np.zeros(M)
    h = 0.0
    cash = 0.0
    edge = 0.0
    adverse = 0.0
    fees = 0.0
    hedge = 0.0
    contracts = 0.0
    inf_contracts = 0.0
    fv = 0.0        # decayed net vega customers bought ($ per vol pt), our toxicity gauge
    fd = 0.0        # decayed net delta customers bought (shares)
    dec = np.exp(np.log(0.5) / flow_hl)
    daily = np.zeros(days)
    max_vega = 0.0
    vega_path = np.zeros(days)
    pos_path = np.zeros((days, M))
    h_path = np.zeros(days)
    j = 0
    n_ord = ot.shape[0]
    for t in range(N):
        fv *= dec
        fd *= dec
        dayend = (t // 390 + 1) * 390 - 1
        while j < n_ord and ot[j] == t:
            o = oo[j]
            V = 0.0
            G = 0.0
            Z = 0.0
            for m in range(M):
                V += pos[m] * vega[t, m]
                G += pos[m] * dgamma[t, m]
                Z += pos[m] * stress[t, m]
            # our quote
            vg = vega[t, o] / 100.0                       # $ per vol point per share
            th = theo[t, o]
            adj = th + lean_v * (fv / 10000.0) * vg + lean_d * (fd / 10000.0) * delta[t, o]
            r = V / vlim
            if r > 1.0:
                r = 1.0
            if r < -1.0:
                r = -1.0
            hs = mult * half_vp[o] * (1.0 + widen * abs(fv) / 10000.0)
            rg = G / glim
            if rg > 1.0:
                rg = 1.0
            if rg < -1.0:
                rg = -1.0
            # stress: only losses count. When the book would lose in the stress, lean
            # quotes toward options that gain in it (stress > 0) and away from the rest
            rz = -Z / slim
            if rz < 0.0:
                rz = 0.0
            if rz > 1.0:
                rz = 1.0
            sgn = 1.0 if stress[t, o] > 0.0 else -1.0
            centre = adj - (skew * r + gskew * rg - sskew * rz * sgn) * half_vp[o] * vg
            bid = np.floor((centre - hs * vg) / tick + 1e-9) * tick
            ask = np.ceil((centre + hs * vg) / tick - 1e-9) * tick
            can_bid = V < vlim and G < glim and bid > 0.0
            can_ask = V > -vlim and G > -glim
            if Z < -slim:
                if stress[t, o] < 0.0:
                    can_bid = False      # buying it would add to the stress loss
                else:
                    can_ask = False      # selling it would
            mh = half_vp[o] * vg
            mc = th + comp_lean * (fv / 10000.0) * vg
            mbid = np.floor((mc - mh) / tick + 1e-9) * tick
            mask = np.ceil((mc + mh) / tick - 1e-9) * tick
            best_bid = mbid
            if can_bid and bid > best_bid:
                best_bid = bid
            best_ask = mask
            if can_ask and ask < best_ask:
                best_ask = ask
            side = oside[j]
            if oinf[j] > 0:
                tf = t + horizon
                if tf > dayend:
                    tf = dayend
                if oinf[j] == 1:
                    fut = theo[tf, o]
                else:
                    fut = th + vega[t, o] * (iv[tf, o] - iv[t, o])
                if fut > best_ask:
                    side = 1
                elif fut < best_bid and best_bid > 0.0:
                    side = -1
                else:
                    side = 0
            q = float(osize[j])
            filled = False
            price = 0.0
            if side == 1 and can_ask:
                if ask < mask - 1e-9 or (abs(ask - mask) < 1e-9 and ou[j] < tie):
                    filled = True
                    price = ask
            elif side == -1 and can_bid:
                if bid > mbid + 1e-9 or (abs(bid - mbid) < 1e-9 and ou[j] < tie):
                    filled = True
                    price = bid
            if side != 0:
                fv += side * q * vega[t, o]
                fd += side * q * 100.0 * delta[t, o]
            if filled:
                sq = -side * q                     # our signed contracts
                pos[o] += sq
                cash -= sq * price * 100.0
                edge += sq * (th - price) * 100.0
                fees += fee * q
                contracts += q
                if oinf[j] == 2:
                    inf_contracts += q
                tm = t + markout
                if tm > dayend:
                    tm = dayend
                adverse += sq * 100.0 * ((theo[tm, o] - th) - delta[t, o] * (S[tm] - S[t]))
            j += 1
        # delta hedge in SPY shares
        D = h
        for m in range(M):
            D += pos[m] * delta[t, m] * 100.0
        if abs(D) > band:
            hedge += abs(D) * hcost
            cash += D * S[t]
            h -= D
        if (t + 1) % 390 == 0:
            d = t // 390
            mtm = cash + h * S[t] - fees - hedge
            V = 0.0
            for m in range(M):
                mtm += pos[m] * theo[t, m] * 100.0
                V += pos[m] * vega[t, m]
            daily[d] = mtm
            vega_path[d] = V
            pos_path[d, :] = pos
            h_path[d] = h
            if abs(V) > max_vega:
                max_vega = abs(V)
    total = daily[days - 1]
    out = np.array([total, edge, -fees, adverse, -hedge, contracts, inf_contracts, max_vega])
    return out, daily, vega_path, pos_path, h_path


OUT_NAMES = ["total", "edge", "fees", "adverse", "hedge_costs", "contracts", "informed_contracts", "max_vega"]  # informed = vol-informed


def run(mkt, pol):
    out, daily, vpath, ppath, hpath = _run(mkt["S"], mkt["theo"], mkt["delta"], mkt["vega"], mkt["dgamma"], mkt["stress"], mkt["iv"], mkt["half_vp"],
                             mkt["ot"], mkt["oo"], mkt["oinf"], mkt["oside"], mkt["osize"],
                             mkt["ou"], mkt["comp_lean"], pol)
    r = dict(zip(OUT_NAMES, out))
    # inventory: everything not explained by spread captured, fees, the 30-minute
    # markout and hedge costs (overnight moves, theta/gamma/vega on positions held
    # past the markout, and delta slippage inside the hedge band)
    r["inventory"] = r["total"] - r["edge"] - r["fees"] - r["adverse"] - r["hedge_costs"]
    r["daily_pnl"] = np.diff(np.concatenate([[0.0], daily]))
    r["vega_path"] = vpath
    r["pos_path"] = ppath
    r["h_path"] = hpath
    return r


def summarize(results):
    """Per-policy summary over many seeds. Sharpe uses daily P&L, annualized."""
    t = pd.DataFrame([{k_: r[k_] for k_ in OUT_NAMES + ["inventory"]} for r in results])
    dp = np.concatenate([r["daily_pnl"] for r in results])
    c = t.contracts.sum()
    return pd.Series({
        "P&L per day $": dp.mean(),
        "Sharpe (daily, ann.)": dp.mean() / dp.std() * np.sqrt(YEAR) if dp.std() > 0 else np.nan,
        "contracts per day": t.contracts.sum() / len(dp),
        "vol-informed share of our fills": t.informed_contracts.sum() / c if c else np.nan,
        "edge $/contract": t.edge.sum() / c if c else np.nan,
        "fees $/contract": t.fees.sum() / c if c else np.nan,
        "adverse $/contract": t.adverse.sum() / c if c else np.nan,
        "hedge $/contract": t.hedge_costs.sum() / c if c else np.nan,
        "inventory $/contract": t.inventory.sum() / c if c else np.nan,
        "net $/contract": t.total.sum() / c if c else np.nan,
        "worst day $": dp.min(),
        "max |vega| $/pt (median ep.)": t.max_vega.median(),
    })


def run_grid(book, spot, policies, seeds, days=10, **mkt_kw):
    """policies: dict name -> policy vector. Same simulated markets for every policy."""
    res = {name: [] for name in policies}
    for s in seeds:
        mkt = simulate_market(book, spot, days, s, **mkt_kw)
        for name, pol in policies.items():
            res[name].append(run(mkt, pol))
    return pd.DataFrame({name: summarize(v) for name, v in res.items()}).T, res
