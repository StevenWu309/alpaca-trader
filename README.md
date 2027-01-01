# alpaca-trader
alpaca algorithmic trading

applying my coursework to a real project

wip

## Paper-only financial ML experiments

The pipeline uses a reproducible 50-stock sample of January 2020 S&P 500
constituents, daily split-adjusted bars, and SPY market context.
It predicts next observed trading-session close-to-close direction after the
current session closes. It does not place orders or demonstrate profitability.

### Setup

Create/activate a virtual environment, install `pip install -r requirements.txt`,
and set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` in your local ignored `.env`.
On macOS, XGBoost may require the system OpenMP runtime:
`brew install libomp`. The historical constituent CSV is community-maintained.

### Feature experiments

| Version | Active predictors | Features added |
|---|---:|---|
| V1 | 10 | Individual technical indicators |
| V2 | 16 | SPY context and stock-minus-market returns, replacing raw returns |
| V3 | 20 | Rolling 20/60-session beta and market correlation |
| V4 | 26 | Same-session cross-sectional ranks and sampled-universe breadth |

```bash
# All four versions and four models (16 fits; may take several minutes)
python main.py

# Smaller runs
python main.py --feature-set V3
python main.py --models "Logistic Regression" XGBoost
python main.py --feature-set V4 --models "Logistic Regression"
```

All experiments use the same rows with finite values across the union of
feature sets and known targets. Training uses 2020–2023, validation uses 2024,
and 2025 is held out (not evaluated). Target dates crossing a split boundary
are purged. The dummy baseline predicts the majority class but reports
training class frequencies as probabilities, making log loss meaningful.

Rolling beta is sample covariance with SPY divided by SPY return variance.
Rolling correlation is computed over the same paired returns. Both require a
full historical window. Cross-sectional ranks use only stocks available at the
same completed session; breadth is the fraction with strictly positive
close-to-close returns (missing returns excluded). They describe the sample,
not the entire market. No future returns are model inputs.

Limitations: fixed historical cohort and possible historical ticker mapping
errors, no independent exchange-calendar check (session coverage is checked
against SPY), repeated 2024 validation may overfit model selection. Walk-forward
validation (below) and a realistic next-open execution backtest are
needed before interpreting performance as a paper-trading strategy.

### Offline tests

```bash
python -m unittest discover -s tests -v
```

These tests use synthetic data and do not need Alpaca credentials or network
access.

## Expanding-window validation

The `--validation walk-forward` option refits models on four expanding
training windows, with validation in 2021, 2022, 2023, and 2024 respectively.
Every training and validation label must be realized before the next boundary;
2025 remains a holdout. The previous 2024-only experiment is still the default.

```bash
# Recommended first run: eight learned-model/baseline fits per year
python main.py --validation walk-forward --models Baseline "Logistic Regression"

# Compare V2 across all years and models
python main.py --validation walk-forward --feature-set V2

# All versions and models (64 fits, including fast dummy fits)
python main.py --validation walk-forward
```

All versions within a fold use the shared eligible sample. The summary reports
equal-weight mean AUC, year-to-year standard deviation, worst/best AUC, mean
accuracy and balanced accuracy, mean log loss, mean AUC gap, and paired mean
AUC change from V1 (when included). Year-to-year variability is descriptive,
not a confidence interval; stock returns on one market date are correlated.
Even walk-forward validation cannot guarantee future predictive performance.

## Target engineering experiments

Instead of increasing model complexity, test whether a different prediction
question has a more stable signal. Run:

```bash
# Ten binary targets, V2, baseline + logistic regression, four annual folds
# 80 fits (40 fast dummy fits and 40 logistic fits)
python main.py --target-experiments

# Fast comparison or explicit models
python main.py --target-experiments --targets direction_1d direction_5d excess_5d next_open_5d
python main.py --target-experiments --models Baseline "Logistic Regression" XGBoost
```

All labels equal 1 if their return is strictly positive and 0 otherwise:

| Target | Entry | Exit | Return measured |
|---|---|---|---|
| direction_1d | Current close | Next close | Stock |
| direction_5d | Current close | Fifth later close | Stock |
| direction_10d | Current close | Tenth later close | Stock |
| direction_20d | Current close | Twentieth later close | Stock |
| excess_5d | Current close | Fifth later close | Stock minus SPY |
| excess_20d | Current close | Twentieth later close | Stock minus SPY |
| next_open_1d | Next open | Next close | Stock |
| next_open_5d | Next open | Fifth later close | Stock |
| next_open_10d | Next open | Tenth later close | Stock |
| next_open_20d | Next open | Twentieth later close | Stock |

Features are available only after the current session closes; close-to-close
targets are research comparisons, not executable at the observed close. Next-open
targets approximate actionable timing, but actual fills and costs are not modeled.
Returns are split-adjusted price returns, not dividend-inclusive total returns.

Target experiments always use annual walk-forward validation (2021–2024), and
default to V2 and the two simpler models. Selected targets and feature sets share
identical rows; rows without a known outcome for every selected target or which
cross a calendar-year boundary for any selected horizon are removed. Consequently
the 1-day scores may differ from the previous feature experiments. Changing the
selected target subset can change the common sample. The target mode does not request 2025 data; any 2025 price observations passed
to the label builder are also excluded before label construction.
The pre-holdout cohort remains fixed; missing future prices, including the end
of a delisted stock's history, are excluded rather than assigned invented returns.

The summary reports AUC, annual variability, worst-year AUC, accuracy, balanced
accuracy, positive-class frequency, accuracy gain and log-loss gain over each
target's own prior dummy model (positive gain is better), and the train/validation
AUC gap. These are different prediction tasks, so a higher AUC does not establish
higher investment returns. Longer-horizon labels overlap and stocks are correlated;
annual metrics are descriptive, not independent observations or significance tests.
Transaction-cost-aware backtesting remains a separate experiment.

## Continuous return and cross-sectional rank experiments

```bash
# Four next-open horizons, V2, two learning objectives, two regressors,
# four years: 64 fits (32 fast dummy fits and 32 Ridge fits)
python main.py --continuous-experiments

# Compare the longer executable-timing horizons
python main.py --continuous-experiments --targets next_open_10d next_open_20d

# Include nonlinear learners (may take several minutes)
python main.py --continuous-experiments --regressors "Mean Baseline" Ridge XGBoost "Neural Network"

# One objective or feature version; cross-sectional features may help rank prediction
python main.py --continuous-experiments --objective rank --feature-set V4
```

At the completed close of session t, features are available. The default
targets represent next-session open to the close 1, 5, 10 or 20 sessions after
t. The continuous mode also accepts the other labels listed above via
`--targets`; close-to-close labels are research comparisons only.

Two supervised objectives use identical feature rows, stock/date cohorts,
and annual expanding-window folds:

- **return**: predict the continuous realized price return (decimal units).
- **rank**: predict the normalized within-date rank of the realized return,
  from 0 (worst) to 1 (best). Ties receive an average rank. At least five
  eligible stocks per date are required, for both objectives. This is
  percentile regression, not a pairwise or listwise learning-to-rank model.

Mean Baseline predicts the training target mean. Ridge standardizes
predictors using training data only. XGBoost uses shallow regularized trees;
the small neural network scales both predictors and the target from training
data only. All are refitted in each fold. Hyperparameters are initial fixed
choices, not optimized. No random validation split is used.

### Evaluating continuous predictions

- MAE, RMSE, and MAE gain over prediction of the training target mean. Compare
  errors only within the same target and objective (rank and return units differ).
- Out-of-sample R² = 1 − squared prediction error / squared error of the
  training-mean predictor, both measured on validation rows. Negative means
  worse than that baseline. The reported summary averages annual R² values.
- Daily Spearman information coefficient (IC): correlate prediction ranks
  with realized stock return ranks on each signal date, then average dates
  within each year. Both objectives are evaluated against realized returns.
  Constant predictions or constant outcomes give undefined IC (NaN), not zero.
  `ic_coverage` reports the fraction of eligible dates with defined IC and
  `ic_folds` reports how many annual means are defined.
- Compare IC to a simple past-20-session return momentum ranking. `mom_ic`
  is that benchmark's mean IC; `ic_gain` averages the daily difference on
  dates where both scores are defined, then weights annual means equally.
- `spread`: mean realized return difference between the top and bottom
  predicted percentile buckets (score percentile ≥ 0.8 and ≤ 0.2).
  Ties can change bucket sizes; dates without both buckets are excluded.
  This is a descriptive ranking diagnostic, not an executed long-short
  portfolio or compounded return.

The continuous mode requests no 2025 market bars and uses only 2020–2024
development data. All selected targets use shared eligible observations and
the longest selected horizon's boundary purges. The 2025 holdout is reserved
for final evaluation; no orders are submitted. Data still omit delisting
outcomes without known future bars, so ranking eligibility depends on observed
future coverage, not an operationally known future universe. This can bias
rank statistics. The 2020 universe is fixed rather than dynamically rebalanced.
Price returns exclude dividends. Multiple overlapping multi-day labels and
same-date correlations make the metrics descriptive, and repeated selection
using these years may overfit. A realistic backtest requires an executable
portfolio ruleset, turnover/transaction costs, capital constraints, and
point-in-time universe checks; none of the IC or spread results prove profit.

## V5: historical news sentiment (optional)

Research question: does adding information from financial headlines improve
out-of-sample predictions over price and market features alone? V5 is exactly
V2 (16 price/market predictors) plus 11 news predictors, not a replacement
for the price-only pipeline.

### Run locally

From the activated project virtual environment, first check dependencies and
the news API using a small pre-holdout query:

```bash
python -m unittest discover -s tests -v
python news_data.py --symbols AAPL --start 2024-01-01 --end 2024-02-01
python sentiment_analysis.py
```

Then compare V2 vs V5 on the same stock-session rows and 2021–2024 annual
walk-forward folds (2020 initial training; 2025 not requested):

```bash
python main.py --news
python main.py --target-experiments --news --targets next_open_1d next_open_5d next_open_20d
```

The second experiment is the more actionable research design: use the
information through the close, then measure returns beginning at the next
open. The first retains the existing close-to-close direction target for
comparison, not a realistically executable close-price strategy.
Both default to baseline and logistic regression. Add
`--models "Logistic Regression" "XGBoost"` if desired. To examine continuous
return or rank prediction instead:

```bash
python main.py --continuous-experiments --news --targets next_open_5d next_open_20d
```

`--news --feature-set all` includes V1–V5; `--feature-set V5` runs V5 only.
Existing price-only commands still exclude V5 and make no news requests.
News experiments require annual walk-forward validation.

### How the data flows

- `news_data.py`: read-only Alpaca historical news REST queries for the same
  50 sampled stocks (2020–2024); month-by-month downloads, every page,
  retries on transient failures, complete-query JSON cache and ID deduplication.
- `sentiment_analysis.py`: local ProsusAI/FinBERT inference on unique headlines,
  probabilities for positive/negative/neutral, reusable SQLite score cache.
  The exact Hugging Face model commit is printed; pin it for repeat runs with
  `--news-model-revision <40-character SHA>`. CPU inference can take considerable
  time. Use `--news-batch-size 8` if memory is limited.
- `news_pipeline.py`: retrieves the real exchange calendar via the read-only
  paper client and joins news to stock sessions, reporting coverage by symbol.
- `news_features.py`: a headline is conservatively available at its
  **last update timestamp**, assigned to the first regular-session close at
  or after that timestamp. After-hours/weekend headlines roll to the next
  session; the actual calendar handles early closes and DST. Exact repeated
  headlines for a symbol/session count once. Rolling windows use exchange
  sessions, not calendar days; no future headlines or centered windows.

Features: daily/5/20-session article counts, daily/5-session mean net sentiment
(P(positive) minus P(negative)), change versus the preceding 5-session
mean, trailing positive/negative label fractions, trailing sentiment dispersion,
smoothed daily news volume relative to the previous 20 sessions, and a
daily news-presence indicator. No-news aggregates are zero with explicit
counts, rather than dropping quiet days. Headline sentiment is not
entity-specific; the same score may apply to several tagged stocks.

Local caches are ignored by Git at `data/news_cache/`; do not commit or
redistribute licensed headlines. Completed months and scored batches survive
interruption. Subsequent runs reuse cache files (the preview uses a different
query key from the full 50-stock experiment). `--refresh-news` replaces raw
monthly caches; revised data may change historic results. Pin the model SHA
and preserve your local cache if you need to reproduce an experiment.

### Limitations

Alpaca account permissions and historical news coverage vary; the real API
must be tested locally. Empty or failed complete retrieval raises an error.
Zero daily news is not proof that no article existed. Historical news returned
today is not a genuine point-in-time archive: revised headlines, stock tags,
missing/deleted articles, and publication delays cannot be reconstructed.
Using last-update time avoids knowingly backdating the returned text but
does not eliminate all archive bias. Assume a signal is computed after the
regular-session bar and assigned information are available; no orders are
submitted. ProsusAI/FinBERT is distributed under CC BY-NC-SA 4.0; use this
pipeline for noncommercial educational research and obey the data provider's
terms. Classifier performance on toy headlines does not establish trading
predictability; compare annual AUC/log loss and rank IC against V2 on common
rows before considering a paper backtest.
