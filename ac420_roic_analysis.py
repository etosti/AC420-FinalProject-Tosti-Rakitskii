# AC420 project notebook, exported as a Python script (shown in the app's Source Code tab)

# %% [markdown]
# # AC420 Project: Is ROIC a better explainer of stock returns than traditional KPIs?
# 
# **Question.** Across S&P 500 non-financial companies (fiscal years 2010 to 2024), which profitability KPI best explains
# stock returns: ROIC, ROE, ROA, operating margin or net margin?
# 
# **Design.**
# * Data: WRDS Compustat (used only to *train* the model, as the project brief requires).
# * Return window: 12 months ending 3 months after fiscal year end (FYE-8 to FYE+3), i.e. the period in which the market learns that year's results (Easton & Harris, 1991).
# * Returns are market-adjusted (minus the average return of all sample firms in that fiscal year).
# * Model per KPI: `adj_ret = a + b1*KPI_level + b2*KPI_change + e`, standard errors clustered by firm.
# * Comparison: R² (same sample, same number of regressors), bootstrap confidence intervals on R² differences, incremental R², out-of-sample R².
# 
# **How to run:** Runtime → Run all. You will be asked to (1) allow Google Drive access and (2) type your WRDS username and password and approve the Duo push.

# %% [markdown]
# ## 1. Setup

# %%
!pip install wrds -q
import os, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from google.colab import drive, files
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/ac420_project'
os.makedirs(OUT, exist_ok=True)
KPIS = ['roic', 'roe', 'roa', 'opm', 'npm']

# %% [markdown]
# ## 2. Pull data from WRDS
# Run this once. It saves the raw tables to your Google Drive so you never need to pull again.
# If WRDS asks *"Create .pgpass file now?"* type `n`.

# %%
import wrds
db = wrds.Connection()

# 2a. Historical S&P 500 membership (gvkeyx 000003 = S&P 500)
sp = db.raw_sql('''select gvkey, "from" as start_dt, thru as end_dt
                   from comp.idxcst_his where gvkeyx = '000003' ''',
                date_cols=['start_dt', 'end_dt'])
sp['end_dt'] = sp['end_dt'].fillna(pd.Timestamp('2099-12-31'))
gvkeys = tuple(sp.gvkey.unique())
print('S&P 500 spells:', len(sp), '| distinct firms:', len(gvkeys))

# 2b. Company info: industry code and primary US share class
co = db.raw_sql(f'select gvkey, conm, sic, priusa from comp.company where gvkey in {gvkeys}')

# 2c. Annual fundamentals
funda = db.raw_sql(f'''
    select gvkey, datadate, fyear, sale, oiadp, ni, pi, txt, at, ceq, dltt, dlc, che, mib
    from comp.funda
    where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
      and fyear between 2008 and 2024 and gvkey in {gvkeys}''', date_cols=['datadate'])

# 2d. Monthly total returns (trt1m, in %, dividends included)
secm = db.raw_sql(f'''select gvkey, iid, datadate, trt1m from comp.secm
                      where datadate >= '2009-01-01' and gvkey in {gvkeys}''', date_cols=['datadate'])

for name, d in {'sp': sp, 'co': co, 'funda': funda, 'secm': secm}.items():
    d.to_parquet(f'{OUT}/{name}.parquet')
    print(name, d.shape)
db.close()

# %% [markdown]
# ### 2-bis. Reload saved data (use this instead of section 2 when re-running later)

# %%
sp, co, funda, secm = (pd.read_parquet(f'{OUT}/{n}.parquet') for n in ['sp', 'co', 'funda', 'secm'])
print(sp.shape, co.shape, funda.shape, secm.shape)

# %% [markdown]
# ## 3. Build the KPIs
# * **ROIC** = NOPAT / average invested capital. NOPAT = operating income after depreciation (oiadp) × (1 − tax rate).
#   Tax rate = income taxes / pretax income, clipped to 0 to 50%; statutory rate (35% before 2018, 21% after) if not computable.
#   Invested capital = long-term debt + short-term debt + common equity + minority interest − excess cash (cash above 2% of sales).
# * **ROE** = net income / average common equity (only if equity > 0). **ROA** = net income / average total assets.
# * **Operating margin** = oiadp / sales. **Net margin** = net income / sales.
# * Each KPI also gets a **change** versus the prior year (the "news" component).

# %%
f = funda.drop_duplicates(['gvkey', 'fyear'], keep='last').merge(co, on='gvkey', how='left')
f['sic'] = pd.to_numeric(f['sic'], errors='coerce')
f = f.sort_values(['gvkey', 'fyear']).reset_index(drop=True)
for c in ['dltt', 'dlc', 'che', 'mib']:
    f[c] = f[c].fillna(0)

statutory = pd.Series(np.where(f.fyear >= 2018, 0.21, 0.35), index=f.index)
f['tax_rate'] = (f.txt / f.pi).where(f.pi > 0).clip(0, 0.5).fillna(statutory)
f['nopat'] = f.oiadp * (1 - f.tax_rate)
f['excess_cash'] = (f.che - 0.02 * f.sale).clip(lower=0)
f['ic'] = f.dltt + f.dlc + f.ceq + f.mib - f.excess_cash

g = f.groupby('gvkey')
consec = (f.fyear - g.fyear.shift(1)) == 1          # prior year must be the immediately preceding fiscal year
for c in ['ic', 'ceq', 'at']:
    f['avg_' + c] = ((f[c] + g[c].shift(1)) / 2).where(consec)

f['roic'] = f.nopat / f.avg_ic.where(f.avg_ic > 0)
f['roe'] = f.ni / f.avg_ceq.where(f.avg_ceq > 0)
f['roa'] = f.ni / f.avg_at.where(f.avg_at > 0)
f['opm'] = f.oiadp / f.sale.where(f.sale > 0)
f['npm'] = f.ni / f.sale.where(f.sale > 0)

g = f.groupby('gvkey')
for k in KPIS:
    f['d_' + k] = (f[k] - g[k].shift(1)).where(consec)
f[['conm', 'fyear'] + KPIS].dropna().tail()

# %% [markdown]
# ## 4. Stock returns over the window FYE−8 to FYE+3
# Uses the primary share class of each company and requires all 12 monthly returns.

# %%
r = secm.merge(co[['gvkey', 'priusa']], on='gvkey', how='left')
r = r[(r.iid == r.priusa) | (r.priusa.isna() & (r.iid == '01'))]
r = r.dropna(subset=['trt1m'])
r['m'] = r.datadate.dt.year * 12 + r.datadate.dt.month          # month counter
r = r.drop_duplicates(['gvkey', 'm']).sort_values(['gvkey', 'm'])
r['lr'] = np.log1p(r.trt1m.clip(lower=-99.9) / 100)
r['cum'] = r.groupby('gvkey').lr.cumsum()
r['n'] = r.groupby('gvkey').cumcount() + 1
cum = r[['gvkey', 'm', 'cum', 'n']]

f['m'] = f.datadate.dt.year * 12 + f.datadate.dt.month
f['m_end'], f['m_beg'] = f.m + 3, f.m - 9
f = f.merge(cum.rename(columns={'m': 'm_end', 'cum': 'c_end', 'n': 'n_end'}), on=['gvkey', 'm_end'], how='left')
f = f.merge(cum.rename(columns={'m': 'm_beg', 'cum': 'c_beg', 'n': 'n_beg'}), on=['gvkey', 'm_beg'], how='left')
f['ret'] = np.where(f.n_end - f.n_beg == 12, np.exp(f.c_end - f.c_beg) - 1, np.nan)
print('Firm-years with a full 12-month return:', f.ret.notna().sum())

# %% [markdown]
# ## 5. Final sample: S&P 500 members at fiscal year end, non-financials, FY2010 to FY2024

# %%
s = f.merge(sp, on='gvkey')
s = s[(s.datadate >= s.start_dt) & (s.datadate <= s.end_dt)].drop_duplicates(['gvkey', 'fyear'])
print('S&P 500 member firm-years:', len(s))
s = s[s.fyear.between(2010, 2024)]
print('... FY2010 to FY2024:', len(s))
s = s[~s.sic.between(6000, 6999)]
print('... excluding financials:', len(s))
COLS = KPIS + ['d_' + k for k in KPIS]
df = s.dropna(subset=COLS + ['ret']).copy()
print('... with all KPIs and returns (FINAL SAMPLE):', len(df), '| firms:', df.gvkey.nunique())

# Winsorize at 1% / 99% within each year
for c in COLS + ['ret']:
    df[c] = df.groupby('fyear')[c].transform(lambda x: x.clip(x.quantile(.01), x.quantile(.99)))
df['adj_ret'] = df.ret - df.groupby('fyear').ret.transform('mean')

desc = df[KPIS + ['ret']].describe(percentiles=[.25, .5, .75]).T
desc

# %% [markdown]
# ## 6. Horse race: one regression per KPI, same sample

# %%
rows = []
for k in KPIS:
    m = smf.ols(f'adj_ret ~ {k} + d_{k}', df).fit(cov_type='cluster', cov_kwds={'groups': df.gvkey})
    rows.append({'kpi': k, 'r2': m.rsquared, 'adj_r2': m.rsquared_adj,
                 'b_level': m.params[k], 't_level': m.tvalues[k],
                 'b_change': m.params['d_' + k], 't_change': m.tvalues['d_' + k], 'n': int(m.nobs)})
res = pd.DataFrame(rows).sort_values('r2', ascending=False)
res

# %% [markdown]
# ## 7. Is ROIC's R² really different? Firm-level bootstrap (1,000 draws)
# We resample *companies* (with all their years) and recompute R²(ROIC) − R²(other KPI) each time.
# If the 95% interval does not include 0, the difference is statistically meaningful.

# %%
def r2_np(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    e = y - X1 @ beta
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))

y_all = df.adj_ret.to_numpy()
X_all = {k: df[[k, 'd_' + k]].to_numpy() for k in KPIS}
firm_rows = [idx for idx in df.groupby('gvkey').indices.values()]
rng = np.random.default_rng(42)
draws = []
for _ in range(1000):
    pick = np.concatenate([firm_rows[i] for i in rng.integers(0, len(firm_rows), len(firm_rows))])
    r2 = {k: r2_np(y_all[pick], X_all[k][pick]) for k in KPIS}
    draws.append({k: r2['roic'] - r2[k] for k in KPIS if k != 'roic'})
draws = pd.DataFrame(draws)
boot = pd.DataFrame({'comparison': ['ROIC minus ' + k.upper() for k in draws.columns],
                     'mean_diff': draws.mean().values,
                     'ci_low': draws.quantile(.025).values,
                     'ci_high': draws.quantile(.975).values})
boot['significant'] = (boot.ci_low > 0) | (boot.ci_high < 0)
boot

# %% [markdown]
# ## 8. Incremental R² (what each KPI adds on top of all the others) and out-of-sample R²

# %%
full_r2 = smf.ols('adj_ret ~ ' + ' + '.join(COLS), df).fit().rsquared
inc = []
for k in KPIS:
    reduced = [c for c in COLS if c not in (k, 'd_' + k)]
    inc.append({'kpi': k, 'incremental_r2': full_r2 - smf.ols('adj_ret ~ ' + ' + '.join(reduced), df).fit().rsquared})
inc = pd.DataFrame(inc)
print('R² with all KPIs together:', round(full_r2, 4))

train, test = df[df.fyear <= 2017], df[df.fyear >= 2018]
oos = []
for k in KPIS:
    m = smf.ols(f'adj_ret ~ {k} + d_{k}', train).fit()
    sse = ((test.adj_ret - m.predict(test)) ** 2).sum()
    sst = ((test.adj_ret - test.adj_ret.mean()) ** 2).sum()
    oos.append({'kpi': k, 'oos_r2': 1 - sse / sst})
oos = pd.DataFrame(oos)
inc.merge(oos, on='kpi')

# %% [markdown]
# ## 9. Average market-adjusted return by KPI quintile (for the app chart)

# %%
q = []
for k in KPIS:
    for var, label in [(k, 'level'), ('d_' + k, 'change')]:
        qq = df.groupby('fyear')[var].transform(lambda x: pd.qcut(x, 5, labels=False, duplicates='drop') + 1)
        t = df.groupby(qq).adj_ret.mean().reset_index()
        t.columns = ['quintile', 'mean_adj_ret']
        t['kpi'], t['sort'] = k, label
        q.append(t)
quint = pd.concat(q)
quint[quint.kpi == 'roic']

# %% [markdown]
# ## 10. Export the summary files for the Streamlit app
# Only aggregated results are exported (no raw WRDS data, which the WRDS licence does not allow us to publish).
# A zip file downloads automatically: unzip it and upload the CSVs to the `data/` folder of the GitHub repo.

# %%
recent = df[df.fyear >= 2020]
dist = pd.DataFrame({'pct': np.arange(1, 100)})
for k in KPIS:
    dist[k] = recent[k].quantile(dist.pct / 100).values

meta = pd.DataFrame([{'n_obs': len(df), 'n_firms': df.gvkey.nunique(), 'first_fy': int(df.fyear.min()),
                      'last_fy': int(df.fyear.max()), 'r2_all_kpis': full_r2}])
outputs = {'r2_results': res, 'bootstrap_ci': boot, 'incremental_r2': inc, 'oos_r2': oos,
           'quintile_returns': quint, 'kpi_distribution': dist, 'descriptives': desc.reset_index(), 'sample_info': meta}
for name, d in outputs.items():
    d.to_csv(f'{OUT}/{name}.csv', index=False)
!cd "{OUT}" && rm -f app_data.zip && zip -j -q app_data.zip r2_results.csv bootstrap_ci.csv incremental_r2.csv oos_r2.csv quintile_returns.csv kpi_distribution.csv descriptives.csv sample_info.csv
files.download(f'{OUT}/app_data.zip')

# %% [markdown]
# ## 11. Cached Yahoo Finance statements for the Mag 7 (backup if Yahoo blocks the live app)
# Run this cell, then upload `fallback_statements.csv` to the `data/` folder of the repo too.

# %%
!pip install yfinance -q
import yfinance as yf
rows = []
for t in ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA']:
    tk = yf.Ticker(t)
    for name, d in [('income', tk.income_stmt), ('balance', tk.balance_sheet)]:
        x = d.stack().reset_index()
        x.columns = ['item', 'date', 'value']
        x['ticker'], x['statement'] = t, name
        rows.append(x)
fb = pd.concat(rows)
fb.to_csv(f'{OUT}/fallback_statements.csv', index=False)
files.download(f'{OUT}/fallback_statements.csv')
print(fb.groupby('ticker').size())
