# Historical Backtest Dataset Summary

**Classification: BACKTEST DATA ONLY — NOT LIVE TRADING PERFORMANCE.**

This summary was calculated from the supplied `portfolio_audit_sanitized_v5.8.5 (2).csv`. The source CSV is intentionally not included in this public repository because it contains detailed trade-level fields, symbols, quantities, prices and capital/account-related values. Keep the original in a private archive.

## Dataset overview
- Trade records: 2,720
- Date range in dataset: 2018-01-08 to 2026-02-16
- Distinct dates represented: 1,067
- Strategy labels: Smallcap (1,229), Midcap (1,091), NIFTY 50 (400)
- Records with positive `net_pnl_inr`: 2,146 (78.90%)
- Arithmetic sum of `net_pnl_inr`: ₹716,351.50
- Sum of recorded brokerage, taxes and slippage fields: ₹445,934.00

## Results by strategy label

| Strategy label | Records | Sum of net_pnl_inr | Positive-record share |
|---|---:|---:|---:|
| Midcap | 1,091 | ₹380,089.60 | 83.04% |
| NIFTY 50 | 400 | ₹125,847.89 | 76.50% |
| Smallcap | 1,229 | ₹210,414.01 | 76.00% |

## Important interpretation limits
- The user confirmed this CSV represents **historical backtesting**, not live executed trades.
- The sum of `net_pnl_inr` is an arithmetic sum of the supplied records; it is not an independently audited investment return, annualised return, account-level return or proof of live profitability.
- The positive-record share is not necessarily a conventional win rate unless trade records are independent, consistently defined and correctly reconciled.
- The dataset's date span must not be presented as the live trading period.
- No Sharpe ratio, maximum drawdown, CAGR or risk-adjusted performance claim is made here.
- Validate backtest assumptions, costs, capital sizing, overlapping positions, survivorship/look-ahead bias and execution realism before publishing performance claims.
