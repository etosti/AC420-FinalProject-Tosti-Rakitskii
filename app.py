"""
AC420 Final Project: ROIC vs Traditional KPIs
Streamlit app. Live company data comes from Yahoo Finance (yfinance); the research results in the
"Research Findings" tab were estimated in Colab on WRDS Compustat data (see notebooks/).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

# ======================= EDIT THESE FOUR LINES =======================
TEAM = "Team: Name 1, Name 2, Name 3, Name 4"
GITHUB_URL = "https://github.com/YOUR-USERNAME/roic-vs-kpis"
COLAB_URL = "https://colab.research.google.com/drive/YOUR-NOTEBOOK-ID"
AI_TOOLS = "Claude (Anthropic)"
# =====================================================================

BASE = Path(__file__).parent
DATA = BASE / "data"
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]
KPIS = ["roic", "roe", "roa", "opm", "npm"]
LABEL = {"roic": "ROIC", "roe": "ROE", "roa": "ROA", "opm": "Operating margin", "npm": "Net margin"}

st.set_page_config(page_title="ROIC vs KPIs", page_icon="📈", layout="centered")


# ----------------------------- helpers -----------------------------
def pct(x, d=1):
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"


def pick(df, names):
    """First matching row of a yfinance statement (labels vary between companies)."""
    for n in names:
        if n in df.index:
            return pd.to_numeric(df.loc[n], errors="coerce")
    return pd.Series(np.nan, index=df.columns)


@st.cache_data(show_spinner=False)
def load_csv(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_statements(ticker):
    """Return (income statement, balance sheet, source). Live Yahoo Finance first, cached CSV second."""
    try:
        t = yf.Ticker(ticker)
        inc, bs = t.income_stmt, t.balance_sheet
        if inc is not None and bs is not None and not inc.empty and not bs.empty:
            return inc, bs, "live"
    except Exception:
        pass
    fb = load_csv("fallback_statements.csv")
    if fb is not None:
        fb = fb[fb.ticker == ticker]
        if not fb.empty:
            fb = fb.assign(date=pd.to_datetime(fb.date))
            piv = lambda s: fb[fb.statement == s].pivot_table(index="item", columns="date", values="value", aggfunc="first")
            return piv("income"), piv("balance"), "cached"
    return None, None, "none"


def compute_kpis(inc, bs):
    """Same definitions as the Colab notebook, applied to Yahoo Finance line items."""
    cols = sorted(set(inc.columns) & set(bs.columns))
    if not cols:
        return None
    inc, bs = inc[cols], bs[cols]
    d = pd.DataFrame(index=pd.to_datetime(cols))
    d["revenue"] = pick(inc, ["Total Revenue", "Operating Revenue"]).values
    d["ebit"] = pick(inc, ["Operating Income", "EBIT"]).values
    d["net_income"] = pick(inc, ["Net Income", "Net Income Common Stockholders"]).values
    tax, pretax = pick(inc, ["Tax Provision"]).values, pick(inc, ["Pretax Income"]).values
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(pretax > 0, tax / pretax, np.nan)
    d["tax_rate"] = pd.Series(rate, index=d.index).clip(0, 0.5).fillna(0.21)
    d["debt"] = pick(bs, ["Total Debt"]).fillna(0).values
    d["equity"] = pick(bs, ["Stockholders Equity", "Common Stock Equity"]).values
    d["minority"] = pick(bs, ["Minority Interest"]).fillna(0).values
    d["cash"] = pick(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]).fillna(0).values
    d["total_assets"] = pick(bs, ["Total Assets"]).values
    d["excess_cash"] = (d.cash - 0.02 * d.revenue).clip(lower=0)
    d["invested_capital"] = d.debt + d.equity + d.minority - d.excess_cash
    d["nopat"] = d.ebit * (1 - d.tax_rate)
    d = d.sort_index()
    avg = lambda c: (d[c] + d[c].shift(1)) / 2
    d["avg_ic"], d["avg_eq"], d["avg_at"] = avg("invested_capital"), avg("equity"), avg("total_assets")
    d["roic"] = d.nopat / d.avg_ic.where(d.avg_ic > 0)
    d["roe"] = d.net_income / d.avg_eq.where(d.avg_eq > 0)
    d["roa"] = d.net_income / d.avg_at.where(d.avg_at > 0)
    d["opm"] = d.ebit / d.revenue
    d["npm"] = d.net_income / d.revenue
    d["nopat_margin"] = d.nopat / d.revenue
    d["ic_turnover"] = d.revenue / d.avg_ic.where(d.avg_ic > 0)
    d.index = d.index.year
    d.index.name = "fiscal_year"
    return d


def percentile(kpi, value):
    dist = load_csv("kpi_distribution.csv")
    if dist is None or value is None or pd.isna(value):
        return np.nan
    return float(np.interp(value, dist[kpi], dist["pct"], left=0, right=100))


def get_company(ticker):
    inc, bs, src = fetch_statements(ticker)
    if inc is None:
        return None, src
    k = compute_kpis(inc, bs)
    if k is None or k.roic.dropna().empty:
        return None, src
    return k, src


# ----------------------------- layout -----------------------------
st.title("📈 ROIC vs Traditional KPIs")
st.caption(f"AC420 Intro to Financial Analytics · {TEAM}")

tabs = st.tabs(["🧮 ROIC Calculator", "📊 KPI Scorecard", "🔬 Research Findings",
                "📘 Concepts & Help", "📚 Sources & AI", "💻 Source Code"])

# ---------- Tab 1: ROIC calculator ----------
with tabs[0]:
    st.header("ROIC Calculator")
    st.write("Type a US stock ticker to compute its Return on Invested Capital from the latest annual reports.")
    c1, c2 = st.columns([3, 2])
    typed = c1.text_input("Ticker", value="NVDA", help="US-listed, non-financial companies work best (e.g. AAPL, KO, NKE).")
    quick = c2.selectbox("…or pick a Magnificent 7 stock", ["(none)"] + MAG7)
    ticker = (quick if quick != "(none)" else typed).strip().upper()

    with st.spinner(f"Loading {ticker}…"):
        k, src = get_company(ticker)

    if k is None:
        st.error(f"Could not compute ROIC for **{ticker}**. Check the ticker, or try a Magnificent 7 stock. "
                 "Banks and insurers are not supported (see Concepts & Help).")
    else:
        v = k.dropna(subset=["roic"])
        last, fy = v.iloc[-1], v.index[-1]
        st.caption(("🟢 Live data from Yahoo Finance" if src == "live" else "🟡 Cached snapshot (Yahoo Finance unavailable)")
                   + f" · latest fiscal year: {fy}")

        m1, m2, m3 = st.columns(3)
        m1.metric("ROIC", pct(last.roic), None if len(v) < 2 else f"{(last.roic - v.roic.iloc[-2]) * 100:+.1f} pp vs prior year")
        m2.metric("NOPAT margin", pct(last.nopat_margin))
        m3.metric("Capital turnover", f"{last.ic_turnover:.2f}x")
        st.info(f"**ROIC = NOPAT margin × capital turnover** → {pct(last.nopat_margin)} × {last.ic_turnover:.2f} = **{pct(last.roic)}**")

        p = percentile("roic", last.roic)
        if not np.isnan(p):
            st.progress(min(max(p, 0), 100) / 100, text=f"ROIC higher than about {p:.0f}% of S&P 500 companies (FY2020 to FY2024 distribution)")

        fig = px.bar(v.reset_index(), x="fiscal_year", y="roic", text_auto=".1%", title=f"{ticker}: ROIC by fiscal year")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_type="category", xaxis_title=None, yaxis_title=None, height=320)
        st.plotly_chart(fig, width="stretch")

        with st.expander("See the calculation step by step ($ millions)"):
            show = v[["revenue", "ebit", "tax_rate", "nopat", "debt", "equity", "minority", "excess_cash",
                      "invested_capital", "avg_ic", "roic"]].T
            fmt = show.copy().astype(object)
            for r in fmt.index:
                fmt.loc[r] = [pct(x) if r in ("tax_rate", "roic") else f"{x / 1e6:,.0f}" if pd.notna(x) else "n/a" for x in show.loc[r]]
            fmt.index = ["Revenue", "Operating income (EBIT)", "Tax rate", "NOPAT", "Total debt", "Equity", "Minority interest",
                         "Excess cash (deducted)", "Invested capital", "Average invested capital", "ROIC"]
            st.dataframe(fmt, width="stretch")

        with st.expander("✏️ Manual what-if calculator"):
            st.write("Change any input to see how ROIC reacts. Defaults are the latest reported figures ($ millions).")
            a, b = st.columns(2)
            ebit = a.number_input("Operating income (EBIT)", value=float(round(last.ebit / 1e6)))
            tr = b.number_input("Tax rate (%)", value=float(round(last.tax_rate * 100, 1)), min_value=0.0, max_value=60.0)
            debt = a.number_input("Total debt", value=float(round(last.debt / 1e6)))
            eq = b.number_input("Equity", value=float(round(last.equity / 1e6)))
            cash = a.number_input("Excess cash", value=float(round(last.excess_cash / 1e6)))
            ic = debt + eq - cash
            if ic > 0:
                st.success(f"NOPAT = {ebit * (1 - tr / 100):,.0f} · Invested capital = {ic:,.0f} · **ROIC = {pct(ebit * (1 - tr / 100) / ic)}**")
                st.caption("Uses year-end invested capital (the main calculator uses the average of two years).")
            else:
                st.warning("Invested capital must be positive for ROIC to be meaningful.")

# ---------- Tab 2: KPI scorecard ----------
with tabs[1]:
    st.header("KPI Scorecard")
    st.write("Compare ROIC with the traditional profitability KPIs, and see where each company ranks in the S&P 500.")
    picks = st.multiselect("Companies", MAG7 + ["KO", "NKE", "WMT", "INTC", "F"], default=MAG7)
    extra = st.text_input("Add another ticker (optional)").strip().upper()
    if extra:
        picks = picks + [extra]

    rows = []
    with st.spinner("Loading companies…"):
        for t in picks:
            k, src = get_company(t)
            if k is None:
                st.warning(f"No usable data for {t}.")
                continue
            last = k.dropna(subset=["roic"]).iloc[-1]
            row = {"Ticker": t, "FY": int(k.dropna(subset=["roic"]).index[-1])}
            for kk in KPIS:
                row[LABEL[kk]] = last[kk]
                row[LABEL[kk] + " pctl"] = percentile(kk, last[kk])
            rows.append(row)

    if rows:
        sc = pd.DataFrame(rows)
        view = st.radio("Show", ["Values", "S&P 500 percentile ranks"], horizontal=True)
        if view == "Values":
            tbl = sc[["Ticker", "FY"] + [LABEL[k] for k in KPIS]].copy()
            for k in KPIS:
                tbl[LABEL[k]] = tbl[LABEL[k]].map(pct)
        else:
            tbl = sc[["Ticker", "FY"] + [LABEL[k] + " pctl" for k in KPIS]].copy()
            tbl.columns = ["Ticker", "FY"] + [LABEL[k] for k in KPIS]
            for k in KPIS:
                tbl[LABEL[k]] = tbl[LABEL[k]].map(lambda x: "n/a" if pd.isna(x) else f"{x:.0f}th")
        st.dataframe(tbl, hide_index=True, width="stretch")

        metric = st.selectbox("Chart", [LABEL[k] for k in KPIS])
        fig = px.bar(sc.sort_values(metric, ascending=False), x="Ticker", y=metric, text_auto=".1%")
        fig.update_layout(yaxis_tickformat=".0%", height=340, xaxis_title=None)
        med = load_csv("kpi_distribution.csv")
        if med is not None:
            key = [k for k in KPIS if LABEL[k] == metric][0]
            fig.add_hline(y=float(med.loc[med.pct == 50, key].iloc[0]), line_dash="dash", annotation_text="S&P 500 median")
        st.plotly_chart(fig, width="stretch")
        st.caption("A company can rank very differently on ROIC and ROE: leverage boosts ROE but not ROIC. See Concepts & Help.")

# ---------- Tab 3: research findings ----------
with tabs[2]:
    st.header("Research Findings")
    st.write("**Question:** Does ROIC explain stock returns better than net margin, operating margin, ROA and ROE?")
    r2, boot, inc, oos = (load_csv(n) for n in ["r2_results.csv", "bootstrap_ci.csv", "incremental_r2.csv", "oos_r2.csv"])
    info, quint = load_csv("sample_info.csv"), load_csv("quintile_returns.csv")

    if r2 is None:
        st.info("Results not uploaded yet: run the Colab notebook and upload the CSV files to the `data/` folder.")
    else:
        if info is not None:
            i = info.iloc[0]
            st.caption(f"Sample: {int(i.n_obs):,} firm-years, {int(i.n_firms)} S&P 500 non-financial companies, "
                       f"FY{int(i.first_fy)} to FY{int(i.last_fy)} (WRDS Compustat).")
        st.markdown("Model, estimated separately for each KPI: "
                    "`market-adjusted return = a + b1 × KPI level + b2 × KPI change`")

        r2 = r2.assign(KPI=r2.kpi.map(LABEL)).sort_values("r2", ascending=False)
        fig = px.bar(r2, x="KPI", y="r2", text_auto=".2%", title="R²: share of return variation explained",
                     color=r2.kpi.eq("roic").map({True: "ROIC", False: "Other KPIs"}),
                     color_discrete_map={"ROIC": "#2a6fdb", "Other KPIs": "#a5b4c8"})
        fig.update_layout(yaxis_tickformat=".1%", showlegend=False, height=340, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

        best = r2.iloc[0]
        roic_r2 = float(r2.loc[r2.kpi == "roic", "r2"].iloc[0])
        sig = boot[boot.significant] if boot is not None else pd.DataFrame()
        if best.kpi == "roic":
            msg = f"**ROIC has the highest R² ({roic_r2:.2%}).** "
        else:
            msg = f"**{best.KPI} has the highest R² ({best.r2:.2%}); ROIC explains {roic_r2:.2%}.** "
        if boot is not None:
            msg += (f"The bootstrap shows ROIC's difference is statistically significant against {len(sig)} of {len(boot)} KPIs."
                    if len(sig) else "However, none of the R² differences with ROIC is statistically significant (bootstrap 95% intervals include zero).")
        st.success(msg)

        with st.expander("Regression coefficients"):
            t = r2[["KPI", "r2", "b_level", "t_level", "b_change", "t_change", "n"]].rename(columns={
                "r2": "R²", "b_level": "β level", "t_level": "t level", "b_change": "β change", "t_change": "t change", "n": "N"})
            st.dataframe(t.style.format({"R²": "{:.3%}", "β level": "{:.3f}", "t level": "{:.2f}", "β change": "{:.3f}", "t change": "{:.2f}"}),
                         hide_index=True, width="stretch")
            st.caption("|t| > 1.96 ≈ significant at 5%. Standard errors clustered by company.")
        if boot is not None:
            with st.expander("Is ROIC's lead real? Bootstrap 95% confidence intervals"):
                st.dataframe(boot.style.format({"mean_diff": "{:.3%}", "ci_low": "{:.3%}", "ci_high": "{:.3%}"}),
                             hide_index=True, width="stretch")
                st.caption("1,000 resamples of companies. If the interval excludes 0, the R² gap is statistically significant.")
        if inc is not None and oos is not None:
            with st.expander("Robustness: incremental and out-of-sample R²"):
                ro = inc.merge(oos, on="kpi").assign(KPI=lambda x: x.kpi.map(LABEL))[["KPI", "incremental_r2", "oos_r2"]]
                st.dataframe(ro.rename(columns={"incremental_r2": "Incremental R²", "oos_r2": "Out-of-sample R² (2018+)"})
                             .style.format({"Incremental R²": "{:.3%}", "Out-of-sample R² (2018+)": "{:.3%}"}),
                             hide_index=True, width="stretch")
                st.caption("Incremental R²: what the KPI adds on top of all others. Out-of-sample: trained on FY2010 to FY2017, tested on FY2018 onward.")
        if quint is not None:
            st.subheader("Returns by KPI quintile")
            c1, c2 = st.columns(2)
            kq = c1.selectbox("KPI", KPIS, format_func=LABEL.get, key="q_kpi")
            sq = c2.radio("Sort by", ["change", "level"], horizontal=True, key="q_sort")
            qd = quint[(quint.kpi == kq) & (quint["sort"] == sq)]
            fig = px.bar(qd, x="quintile", y="mean_adj_ret", text_auto=".1%")
            fig.update_layout(yaxis_tickformat=".0%", height=300, xaxis_title="Quintile (1 = lowest, 5 = highest)",
                              yaxis_title="Avg market-adjusted return")
            st.plotly_chart(fig, width="stretch")

# ---------- Tab 4: concepts & help ----------
with tabs[3]:
    st.header("Key Concepts")
    concepts = {
        "ROIC (Return on Invested Capital)": "How much after-tax operating profit a company earns on all the capital invested in its operations, by both lenders and shareholders. **ROIC = NOPAT / average invested capital.** A company creates value when ROIC is above its cost of capital (WACC).",
        "NOPAT": "Net Operating Profit After Tax = operating income × (1 − tax rate). It is the profit from operations as if the company had no debt, so it is not affected by financing choices.",
        "Invested capital": "Debt + equity + minority interest − excess cash. We deduct cash above 2% of revenue because idle cash is not needed to run the business.",
        "ROIC decomposition": "ROIC = NOPAT margin (NOPAT / revenue) × capital turnover (revenue / invested capital). High ROIC can come from high margins (software) or from using little capital per dollar of sales (retail).",
        "ROE vs ROIC": "ROE = net income / shareholders' equity. Debt shrinks equity, so leverage can push ROE up without the business becoming more profitable. Share buybacks have the same effect. ROIC is neutral to how the company is financed.",
        "ROA, operating margin, net margin": "ROA = net income / total assets. Operating margin = operating income / revenue. Net margin = net income / revenue. Margins ignore how much capital is needed to produce the profit.",
        "Market-adjusted return": "The stock's 12-month total return minus the average return of all sample companies that year. This removes market-wide moves (e.g. 2022) so we only measure company-specific performance.",
        "Return window (FYE−8 to FYE+3)": "Annual reports are published about 2 to 3 months after fiscal year end. We measure returns over the 12 months ending 3 months after fiscal year end, when the market has learned that year's results (Easton & Harris, 1991).",
        "Level vs change": "Each regression uses the KPI level (how profitable the company is) and its change from last year (the news). Markets react mostly to news.",
        "R²": "The share of the variation in returns explained by the model, from 0% to 100%. Since all models have the same sample and two variables, a higher R² means a better explanatory KPI. R² for accounting variables is typically low: returns also reflect growth expectations, interest rates and sentiment.",
        "Bootstrap confidence interval": "We resample companies 1,000 times and recompute the R² gap. If the 95% interval does not include zero, the gap is unlikely to be luck.",
        "Out-of-sample R²": "We estimate the model on FY2010 to FY2017 and test it on FY2018 onward. A KPI that only fits the past would score poorly here.",
    }
    for title, body in concepts.items():
        with st.expander(title):
            st.markdown(body)

    st.header("How to use the app")
    st.markdown("""
1. **ROIC Calculator:** type a ticker (e.g. `AAPL`) or pick a Magnificent 7 stock. Open *See the calculation* for every step, or the *what-if calculator* to test scenarios.
2. **KPI Scorecard:** select several companies to compare all five KPIs. Switch to *percentile ranks* to see where each one sits in the S&P 500 (50th = median).
3. **Research Findings:** the results of our regression study. Open the expanders for coefficients and statistical tests.

**Tips**
* Use US tickers. Share classes use a dash on Yahoo Finance (`BRK-B`).
* Banks and insurers are not supported: their debt is part of operations, so ROIC is not meaningful.
* "n/a" means Yahoo Finance does not report that line item for the company.
* Negative equity (e.g. after large buybacks) makes ROE "n/a", while ROIC still works.
* Live data is cached for 24 hours. If Yahoo Finance is unavailable, the Magnificent 7 load from a saved snapshot (🟡 label).
* Research Findings are fixed results estimated once on historical data; the other tabs are live.
""")

# ---------- Tab 5: sources & AI ----------
with tabs[4]:
    st.header("Sources")
    st.markdown(f"""
**Data**
* **WRDS Compustat** (Wharton Research Data Services), via BU's subscription: annual fundamentals (`comp.funda`), monthly security returns (`comp.secm`), historical S&P 500 constituents (`comp.idxcst_his`) and company information (`comp.company`). Used **only to estimate (train) the regression model**, as the project rules require. No raw WRDS data is published in this app or repository.
* **Yahoo Finance** via the open-source `yfinance` library: live annual income statements and balance sheets used in the ROIC Calculator and KPI Scorecard.

**Methodology**
* Easton, P. D., & Harris, T. S. (1991). Earnings as an explanatory variable for returns. *Journal of Accounting Research*, 29(1), 19–36. (Return window and level + change model.)
* Koller, T., Goedhart, M., & Wessels, D. *Valuation: Measuring and Managing the Value of Companies* (McKinsey & Company). (ROIC, NOPAT and invested capital definitions.)
* AC420 course materials (Colab and Streamlit examples).

**Software**
* Python, Streamlit, Streamlit Community Cloud, pandas, NumPy, statsmodels, Plotly, yfinance, wrds, Google Colab, GitHub.

**AI use**
* **{AI_TOOLS}** was used to help design the research methodology (sample, return window, regression specification) and to draft the Colab notebook and this Streamlit app's code. The team reviewed, ran, tested and edited all code, checked the outputs, and wrote the interpretation of the results.
""")

# ---------- Tab 6: source code ----------
with tabs[5]:
    st.header("Source Code")
    st.markdown(f"🔗 **GitHub repository:** [{GITHUB_URL}]({GITHUB_URL})  \n🔗 **Colab notebook:** [{COLAB_URL}]({COLAB_URL})")
    st.subheader("Streamlit app (app.py)")
    st.code(Path(__file__).read_text(encoding="utf-8"), language="python", line_numbers=True)
    st.subheader("Colab notebook (data pull, KPIs, regressions)")
    nbs = sorted((BASE / "notebooks").glob("*.py"))
    if not nbs:
        st.info("Notebook .py export not found in notebooks/.")
    for nb in nbs:
        with st.expander(nb.name, expanded=False):
            st.code(nb.read_text(encoding="utf-8"), language="python", line_numbers=True)
