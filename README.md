# Markdown pricing under uncertain demand

**Andrew Vakhutinsky** · [Walk through the executed notebook](markdown.ipynb) · [Model](experiment.py) · [Tests](test_model.py)

A retailer has one day to clear an item in two regions. How deep should each discount be when the stock is in different warehouses and the estimated response to price is noisy?

This independent, synthetic example uses Nixtla’s [StatsForecast](https://github.com/Nixtla/statsforecast) and [HierarchicalForecast](https://github.com/Nixtla/hierarchicalforecast). It adapts ideas from my research on uncertain price sensitivity and joint fulfillment decisions. All code and simulated inputs here were created for this demonstration with AI assistance. There is no employer data or proprietary source code.

## Does the extra uncertainty model pay for itself?

Across 10 synthetic simulations, optimizing prices from point estimates increased revenue after freight by **6.60%** on average over a fixed 20% markdown. Modeling demand noise added **0.22%** over point estimates. These percentages use different denominators. Each comparison averages the ten within-run percentage changes.

Adding price-response uncertainty to demand noise raised revenue in **3 of 10 runs**. Only **96 of 4,480** market prices changed. Of those, **75** were higher (smaller markdowns) and **21** lower. That direction is consistent with the single-market analysis in my [working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3875689). The four-price grid may limit how often decisions change. A finer-grid experiment would test that hypothesis. The simulation does not establish a revenue lift for a real retailer.

![Paired percentage changes for ten simulations](results/comparison.png)

**One worked example** · seed 42 · 224 item-days · USD, simulated

| Pricing rule | Revenue less freight | Sell-through | Unit fill rate |
|---|---:|---:|---:|
| Fixed 20% discount | $1,802,303 | 95.54% | 79.26% |
| Point estimates | $1,920,369 | 93.26% | 92.78% |
| Demand noise only | $1,932,899 | 92.66% | 93.51% |
| Demand and price-response uncertainty | $1,931,829 | 92.35% | 93.66% |

Selling the largest fraction of available stock did not maximize revenue. Sell-through is units sold divided by initial stock. Fill rate is units sold divided by requested units, so the denominator itself changes with price. Net revenue deducts freight only. The model assumes zero salvage value, sunk procurement costs and lost sales.

## Reproduce

Use Python 3.12 in a fresh virtual environment. No API key or external data is needed. Run from the repository root.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v
python sensitivity.py
~~~

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. For interactive use, open the notebook in VS Code with the virtual environment selected, or install JupyterLab. Run the notebook after the scripts to redraw the chart. Set `refit=True` in the notebook to recompute its full decision log. The first run may take longer while numerical routines compile.

* [Decision log](results/decisions.csv) records prices, demand, stock, shipments, freight and realized revenue by SKU and day. East and West columns are selling prices. Remote counts units shipped across regions.
* [Summary](results/summary.csv) aggregates the seed-42 experiment. [Sensitivity](results/sensitivity.csv) repeats the entire experiment for ten seeds, including 42. Percentage changes are calculated inside each run before averaging.

## From sales to a decision

1. **Estimate response.** Generate 140 days of uncensored sales for eight items in two regions. Historical discounts are randomized independently of demand. For each item and market regress log sales on weekday indicators and fractional discount. Remove the estimated promotional lift before forecasting. The slope is a semi-elasticity per unit of discount.
2. **Forecast.** Start with 112 days of history. At each of four weekly origins, fit AutoETS to the item totals and item-market series. Reconcile seven daily forecasts with MinTrace OLS. Check that child means add to each parent. Each held-out day represents a separate clearance batch with known starting stock. Later fits may use prior observed sales under the randomized historical policy.
3. **Choose prices before observing demand.** Enumerate 16 price pairs from $70, $80, $90 and $100. For market mean μ and price p, demand is μ × exp(ε − σ²/2) × exp(β × (1 − p/100)). The point policy uses no shock and the fitted slope. The next policy uses 512 mean-one lognormal multipliers calibrated from residuals. The final policy also samples the slope from a normal approximation using its regression standard error. The same draws are reused across price pairs. These are custom scenarios around reconciled means, not native Nixtla prediction intervals.
4. **Allocate after demand is known.** Maximize expected sales revenue less freight. Ship locally at $5/unit, then use any remaining stock to cover shortages across regions at $37/unit. This is exact here: the $32 freight premium exceeds the largest $30 price difference, and even the lowest price covers cross-shipping. Revisit the rule if costs or prices change. Tests compare it with 192 independent transportation LP solutions from SciPy.
5. **Score on held-out outcomes.** Only after choosing prices does the simulator use the true hidden demand level and response coefficient. All policies face identical stock and latent outcomes. Counterfactual sales are observable here because the data are simulated.

## Scope and extensions

This is a single-period model with continuous volumes and unconstrained regional prices. The two regions have independent shocks. The distribution of price response is approximate and does not propagate baseline forecast estimation error. Reconciliation applies to full-price means, not sampled quantiles. Ten seeds do not establish statistical significance. In production I would test stockout censoring, promotion selection bias, cross-market substitution, calibration by horizon, and the effect of remaining stock on demand over multiple markdown dates.

## Research connections

* [Retail Markdown Price Optimization and Inventory Allocation Under Demand Parameter Uncertainty](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3875689) (2021) motivates the comparison with a policy based on a single price-response estimate. The example uses a discrete grid and Monte Carlo integration.
* [US 11,704,611 B2](https://patents.google.com/patent/US11704611B2/en) motivates considering customer-group pricing and fulfillment costs together. This example restricts the network to two regions and optimizes shipment quantities after demand realizes.
* [Joint Inventory and Pricing for a One-Warehouse Multistore Problem](https://doi.org/10.1287/opre.2022.2389) (Operations Research, 2024) develops the broader inventory and pricing problem. Here initial inventory is exogenous.
