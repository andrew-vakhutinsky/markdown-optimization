"""Run with python -m unittest -v."""
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiment import PRICES, LOCAL, REMOTE, choose, fit_response, settle, summary, synthetic


class TestModel(unittest.TestCase):
    def test_dispatch_against_independent_lp(self):
        # Variables: EE, EW, WE, WW (warehouse first).
        A = [[1,1,0,0], [0,0,1,1], [1,0,1,0], [0,1,0,1]]
        rng = np.random.default_rng(12)
        for prices in PRICES:
            for _ in range(12):
                stock, demand = rng.integers(0, 80, (2, 2))
                cost = [LOCAL, REMOTE, REMOTE, LOCAL] - np.tile(prices, 2)
                lp = linprog(cost, A_ub=A, b_ub=np.r_[stock, demand], bounds=(0, None))
                self.assertTrue(lp.success)
                net, gross, freight, sold, remote = settle(demand, stock, prices)
                self.assertAlmostEqual(net, -lp.fun)
                self.assertTrue(np.all(sold <= demand))
                self.assertTrue(np.all(sold - remote + remote[::-1] <= stock))
                self.assertEqual(net, gross-freight)

    def test_empty_and_cross_region(self):
        price = np.array([90, 70])
        self.assertEqual(settle(np.array([4, 6]), np.zeros(2), price)[0], 0)
        net, _, _, sold, remote = settle(np.array([0, 12]), np.array([9, 1]), price)
        np.testing.assert_equal(sold, [0, 10])
        np.testing.assert_equal(remote, [0, 9])
        self.assertEqual(net, 700 - LOCAL - 9*REMOTE)

    def test_recover_price_response(self):
        d = synthetic(items=1).query("market == 'East'").copy()
        d['sales'] = np.exp(2.35*d.discount + .1*d.ds.dt.dayofweek)
        self.assertAlmostEqual(fit_response(d)[0], 2.35)
        d['discount'] = 0.
        with self.assertRaises(ValueError):
            fit_response(d)

    def test_identical_scenarios_give_same_policy(self):
        base, beta, stock = np.array([[22, 36]]), np.array([[1.5, 2.8]]), np.array([30, 60])
        np.testing.assert_equal(choose(base, beta, stock),
                                choose(base.repeat(20, 0), beta.repeat(20, 0), stock))

    def test_reported_results(self):
        df = pd.read_csv('results/decisions.csv', parse_dates=['origin', 'date'])
        self.assertEqual(len(df), 4*7*8*4)
        self.assertTrue((df.date - df.origin).dt.days.between(0, 6).all())
        self.assertFalse(df.duplicated(['date','sku','policy']).any())
        grouped = df.groupby(['date','sku'])
        self.assertTrue((grouped.stock.nunique() == 1).all())
        self.assertTrue((grouped.policy.nunique() == 4).all())
        np.testing.assert_allclose(summary(df), pd.read_csv('results/summary.csv', index_col=0),
                                   atol=.000051, rtol=0)


if __name__ == '__main__':
    unittest.main()
