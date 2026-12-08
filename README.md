# GARCH-Family VaR Modelling and Backtesting (SPY)

Daily Value-at-Risk for the S&P 500 ETF (SPY) using GARCH, GJR-GARCH and EGARCH models with Skewed Student-t innovations, validated with a rolling out-of-sample backtest and Kupiec tests.

![EGARCH-SkewT rolling VaR backtest](outputs/figures/4c_backtest_egarch_skewt_SPY.png)

## Research question
Which conditional volatility model gives the best-calibrated 1-day VaR for SPY at the 95% and 99% levels, once fat tails and asymmetry are accounted for?

## Data
- Daily adjusted close prices from Yahoo Finance (`yfinance`), January 2010 to March 2026
- Daily log returns; SPY is the main asset (sector ETFs XLF, XLK, XLE, XLV are also downloaded in step 1)

## Method
1. **Stylized facts**: Jarque-Bera, Ljung-Box on returns and squared returns, ADF, QQ plots, rolling volatility.
2. **In-sample volatility models**: GARCH(1,1) with Normal, Student-t and Skewed-t errors, compared by AIC/BIC; residual diagnostics (Ljung-Box, ARCH-LM).
3. **In-sample VaR**: historical, Normal and GARCH VaR.
4. **Rolling out-of-sample backtest**: initial window of 1,500 days, refit every 5 days, one-step-ahead VaR at 95% and 99% for GARCH, GJR-GARCH and EGARCH (all Skewed-t).
5. **Model comparison**: violation rates and Kupiec unconditional coverage test.
6. **Forecast**: 10-day ahead daily VaR from EGARCH-SkewT using simulation-based forecasts (10,000 paths, fixed seed).

## Key results

The Skewed Student-t clearly beats Normal and Student-t innovations in-sample (lowest AIC and BIC).

Out-of-sample backtest over 2,582 days:

| Model | Violations 99% (expected 1.00%) | Kupiec p 99% | Violations 95% (expected 5.00%) | Kupiec p 95% |
|---|---|---|---|---|
| GARCH-SkewT | 1.24% | 0.24 | 5.15% | 0.73 |
| GJR-GARCH-SkewT | 1.20% | 0.32 | 4.80% | 0.64 |
| **EGARCH-SkewT** | **1.08%** | **0.67** | 4.76% | 0.58 |

None of the models is rejected at 5%. EGARCH-SkewT has the violation rate closest to nominal at 99% and was selected for the forecast step.

**Limitations:** the backtest tests unconditional coverage only (Kupiec); independence of violations (Christoffersen) is not tested. Parameters are re-estimated every 5 days rather than daily, which trades some accuracy for speed.

## How to run
```bash
pip install -r requirements.txt
python main.py               # runs steps 1-6 in sequence
python main_interactive.py   # same, but shows each figure and asks before the next step
```
Step 1 downloads the data and writes `prices.csv` and `returns.csv`. The rolling backtests (steps 4a-4c) take several minutes. Results are saved to `outputs/tables` and `outputs/figures`.

## Files
| File | Content |
|---|---|
| `step1_pricereturns.py` | Data download and log returns |
| `step2stylizedfacts_test.py` | Stylized facts and statistical tests |
| `step3a_vol_models_spy.py` | In-sample GARCH estimation and distribution comparison |
| `step3b_VaR.py` | In-sample VaR |
| `step4a/4b/4c_*_backtest.py` | Rolling backtests for GARCH, GJR-GARCH and EGARCH |
| `step5_comparemodels_VaR.py` | Model comparison and Kupiec tests |
| `step6_forecast_VaR.py` | 10-day VaR forecast |
| `report/report_IT.pdf` | Full report (in Italian) |

Code comments and report are in Italian.

## Author
Lorenzo Chiesa, M.Sc. Economics and Finance, Ca' Foscari University of Venice
