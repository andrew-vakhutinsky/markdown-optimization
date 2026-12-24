"""Repeat the full history generation and weekly backtest across independent seeds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from experiment import evaluate, summary


def repeat(seed):
    return summary(evaluate(seed)).reset_index().assign(seed=seed)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = pd.concat(pool.map(repeat, [42 + 100*i for i in range(10)]))
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    runs.to_csv(out/'sensitivity.csv', index=False, float_format='%.6f')
    print(runs.groupby('policy').vs_point_pct.agg(['mean','min','max']))
