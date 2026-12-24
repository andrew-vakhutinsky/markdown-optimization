"""A two-market, two-warehouse markdown experiment. All inputs are synthetic."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace
from hierarchicalforecast.utils import aggregate
from statsforecast import StatsForecast
from statsforecast.models import AutoETS

PRICES = np.array(list(product([100, 90, 80, 70], repeat=2)))
LOCAL, REMOTE = 5, 37
HORIZON = 7
MARKETS = ['East', 'West']


def synthetic(seed=42, items=8, days=140):
    """Generate uncensored historical experiments and latent holdout outcomes."""
    rng = np.random.default_rng(seed)
    parts = []
    dates = pd.date_range('2025-01-06', periods=days)
    weekday = np.array([.87, .91, .95, .99, 1.08, 1.21, 1.12])
    for i in range(items):
        volume = rng.uniform(22, 65)
        for region in MARKETS:
            beta = rng.uniform(1.15, 3.2)
            level = volume * rng.uniform(.8, 1.2)
            discount = rng.choice([0., .1, .2], days, p=[.82, .12, .06])
            base = level * weekday[dates.dayofweek] * np.exp(rng.normal(0, .20, days))
            parts.append(pd.DataFrame(dict(sku=f'S{i:02}', market=region, ds=dates,
                discount=discount, sales=base * np.exp(beta * discount),
                base=base, beta=beta, stock=np.rint(level * rng.uniform(.65, 2.1, days)))))
    return pd.concat(parts, ignore_index=True)


def fit_response(g):
    """Log demand = weekday intercept + beta * fractional discount + noise."""
    dummies = pd.get_dummies(g.ds.dt.dayofweek, dtype=float).to_numpy()
    x = np.column_stack([dummies, g.discount])
    y = np.log(g.sales.to_numpy())
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1] or len(y) <= rank:
        raise ValueError('Need price variation and residual degrees of freedom')
    sigma = np.sqrt(np.sum((y - x @ b)**2) / (len(y) - rank))
    se = sigma * np.sqrt(np.linalg.inv(x.T @ x)[-1, -1])
    return b[-1], se, sigma


def forecast(history):
    """Fit only on observed history. Return coherent full-price means and risks."""
    data = history.copy()
    risks = {}
    for (sku, market), g in data.groupby(['sku', 'market']):
        beta, se, sigma = fit_response(g)
        data.loc[g.index, 'y'] = g.sales * np.exp(-beta * g.discount)
        risks[f'{sku}/{market}'] = (beta, se, sigma)
    y, matrix, tags = aggregate(data[['sku', 'market', 'ds', 'y']],
                                spec=[['sku'], ['sku', 'market']])
    sf = StatsForecast(models=[AutoETS(season_length=7, model='ZZZ')], freq='D', n_jobs=1)
    raw = sf.forecast(df=y, h=HORIZON)
    hr = HierarchicalReconciliation(reconcilers=[MinTrace(method='ols')])
    reconciled = hr.reconcile(Y_hat_df=raw, S_df=matrix, tags=tags, Y_df=y)
    col = next(c for c in reconciled if c.startswith('AutoETS/'))
    wide = reconciled.pivot(index='ds', columns='unique_id', values=col)
    for sku in data.sku.unique():
        leaves = wide[[f'{sku}/{m}' for m in MARKETS]]
        np.testing.assert_allclose(wide[sku], leaves.sum(axis=1), atol=1e-6)
    if (wide <= 0).any().any():
        raise ValueError('Nonpositive forecasts require constrained reconciliation')
    return wide, risks


def settle(demand, stock, prices):
    """Optimal recourse for this price grid. Final axis is East, West."""
    # Rerouting a local unit costs $32 extra, more than any $30 price gap.
    # Every cross-shipment is still profitable. See the LP check in test_model.py.
    local = np.minimum(demand, stock)
    cross = np.minimum(demand - local, (stock - local)[..., ::-1])
    sold = local + cross
    gross = (prices * sold).sum(axis=-1)
    freight = (LOCAL * local + REMOTE * cross).sum(axis=-1)
    return gross - freight, gross, freight, sold, cross


def choose(base, beta, stock):
    """Maximize mean scenario revenue after freight over all 16 price pairs."""
    demand = base[:, None, :] * np.exp(beta[:, None, :] * (1 - PRICES / 100))
    net = settle(demand, stock, PRICES)[0]
    return PRICES[net.mean(axis=0).argmax()]


def evaluate(seed=42, draws=512):
    panel = synthetic(seed)
    rng = np.random.default_rng(seed + 1)
    rows = []
    for start in pd.date_range('2025-04-28', periods=4, freq='7D'):
        train = panel.loc[panel.ds < start, ['sku', 'market', 'ds', 'sales', 'discount']]
        means, risks = forecast(train)
        test = panel[panel.ds.isin(means.index)]
        for (date, sku), g in test.groupby(['ds', 'sku']):
            g = g.set_index('market').loc[MARKETS]
            ids = [f'{sku}/{m}' for m in MARKETS]
            mu = means.loc[date, ids].to_numpy()
            beta, se, sigma = np.array([risks[k] for k in ids]).T
            stock = g.stock.to_numpy()
            bases = mu * np.exp(rng.normal(size=(draws, 2))*sigma - .5*sigma**2)
            slopes = rng.normal(beta, se, (draws, 2))
            fixed_beta = np.broadcast_to(beta, bases.shape)
            decisions = {
                'Fixed 20%': np.array([80, 80]),
                'Point estimates': choose(mu[None], beta[None], stock),
                'Demand noise only': choose(bases, fixed_beta, stock),
                'Demand + parameter risk': choose(bases, slopes, stock)}
            # Hidden potential outcomes enter only after all prices are frozen.
            for policy, price in decisions.items():
                actual = g.base.to_numpy() * np.exp(g.beta.to_numpy() * (1 - price/100))
                net, gross, freight, sold, cross = settle(actual, stock, price)
                rows.append(dict(origin=start, date=date, sku=sku, policy=policy,
                    east=price[0], west=price[1], gross=gross, freight=freight, net=net,
                    stock=stock.sum(), demand=actual.sum(), sold=sold.sum(), remote=cross.sum()))
    return pd.DataFrame(rows)


def summary(df):
    totals = df.groupby('policy', sort=False)[['gross','freight','net','stock','demand','sold']].sum()
    totals['sell_through_pct'] = 100 * totals.sold / totals.stock
    totals['fill_rate_pct'] = 100 * totals.sold / totals.demand
    totals['vs_point_pct'] = 100 * (totals.net / totals.loc['Point estimates', 'net'] - 1)
    return totals[['gross','freight','net','sell_through_pct','fill_rate_pct','vs_point_pct']]


if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    df = evaluate()
    df.to_csv(out/'decisions.csv', index=False, float_format='%.8f')
    table = summary(df)
    table.to_csv(out/'summary.csv', float_format='%.4f')
    print(table.round(3).to_string())
