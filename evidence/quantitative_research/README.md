# Quantitative Research

This folder contains quantitative trading research and backtesting documentation.

## Intraday Momentum Geometry Attribution Strategy

[Open the text-first PDF rendition](Intraday_Midcap_Project_Text_Rendition.pdf).

The supplied research paper formalises a systematic mean-reversion framework for Indian mid-cap equities after extreme opening-session velocity events. It covers the signal hypothesis, Parquet-normalized OHLCV data architecture, sign-conditional z-scores, feature engineering, MFE/MAE geometry attribution, empirical copula analysis, dynamic stop-loss and take-profit rules, Monte Carlo path simulation and walk-forward analysis.

**Document note:** The PDF in this public repository is a three-page, text-first re-rendering of the supplied two-page PDF. The section structure and research descriptions are retained, with mathematical notation represented in ASCII where needed. Use the original supplied PDF for its original typesetting.

The validation thresholds printed in the paper (Sharpe > 1.2 and profit factor > 1.4) are stated as criteria; they are not a claim that these thresholds were achieved.

See [BACKTEST_DATASET_SUMMARY.md](BACKTEST_DATASET_SUMMARY.md) for the historical backtest dataset. That dataset is not a live-trading ledger.
