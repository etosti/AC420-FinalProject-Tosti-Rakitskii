# ROIC vs Traditional KPIs (AC420 Final Project)

**Question:** Across S&P 500 non-financial companies (FY2010 to FY2024), does ROIC explain stock returns better than net margin, operating margin, ROA and ROE?

**Live app:** https://YOUR-APP.streamlit.app

## Repository
| Path | Content |
|---|---|
| `app.py` | Streamlit app (6 tabs: ROIC Calculator, KPI Scorecard, Research Findings, Concepts & Help, Sources & AI, Source Code) |
| `notebooks/ac420_roic_analysis.ipynb` | Colab notebook: WRDS data pull, KPI construction, regressions, exports |
| `notebooks/ac420_roic_analysis.py` | Same notebook as a Python script (displayed in the app) |
| `data/` | Aggregated regression results and KPI percentiles only (no raw WRDS data) |

## Method
* Data: WRDS Compustat (training only) and Yahoo Finance via `yfinance` (live app data).
* Returns: 12-month total return from 8 months before to 3 months after fiscal year end, market-adjusted.
* Model per KPI: `adj_ret = a + b1*KPI + b2*ΔKPI`, firm-clustered standard errors. Compared via R², firm bootstrap CIs, incremental and out-of-sample R².

## Sources and AI
Easton & Harris (1991), *Journal of Accounting Research* 29(1); Koller, Goedhart & Wessels, *Valuation* (McKinsey). AI assistance: Claude (Anthropic) helped design the methodology and draft code; the team reviewed, tested and edited everything.
