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

## V5: headline sentiment (optional)

Alpaca discontinued the Benzinga feed in November 2026 after a licensing
issue. Its Fiscal.ai replacement has a much shorter archive, as confirmed
by Alpaca staff in the [community forum](https://forum.alpaca.markets/t/news-feed-changes/20059).
The project's real API smoke test returned HTTP 200 but no December AAPL
headlines in 2020–2025, and current articles in 2026.

The default news source is now a compact historical research archive:
[2084Collective/FNSPID_IMPROVED](https://huggingface.co/datasets/2084Collective/FNSPID_IMPROVED),
a third-party FNSPID-derived Parquet mirror (28.6M rows, about 1.32 GB,
six shards; pinned revision `93e41a31dace5bd0a777683827a41923e5bc0f60`).
Original dataset: [FNSPID by Dong, Fan and Peng](https://huggingface.co/datasets/Zihan1004/FNSPID)
([paper](https://arxiv.org/abs/2402.06698), 2024). The mirror has a very sparse
dataset card and more rows than the original paper reports; audit its actual
coverage, exact duplicate handling, and provenance before trusting research
results. We do not assume this is complete or faithfully point-in-time.
Use it only for noncommercial educational research under the original
dataset terms and respect underlying publisher rights. Do not redistribute
the downloaded headlines or checkpoint weights.

### Quick start: score live headlines first

```bash
python -m pip install "pyarrow>=19,<26"
python -m unittest discover -s tests -v
python live_news.py --symbols AAPL NVDA GOOGL --days 7
```

This retrieves actual recent Alpaca news, scores it locally using FinBERT
and prints headline probabilities and net sentiment. It neither trains
models nor places orders. Live preview scores are cached separately from
research scores and live articles are never joined into historical training.

### Historical research

```bash
python archive_news.py
python main.py --target-experiments --news --targets next_open_1d next_open_5d next_open_20d
```

The first command downloads the six Parquet shards to a local cache,
scans only three columns in bounded batches, filters to the same
reproducible 50-stock universe, deduplicates ticker/day/headline, and
prints actual coverage per ticker and year. It requires no Alpaca keys
or model inference. Allow at least several GB of free disk space for
the Hub cache, filtered extract and FinBERT weights. It can take time
on a slow connection. All cache files remain ignored by Git.

The second command reuses the filtered archive, pulls corresponding
Alpaca stock prices, uses the existing FinBERT model and SQLite cache,
constructs V5 (16 V2 predictors + 11 news features), and compares it
against V2 on identical stock-session samples, defaulting to the baseline
and logistic regression. CPU inference may be lengthy. Completed
sentiment batches and downloaded archive files persist across runs.

The original FNSPID archive ends in 2023: this branch requests 2020–2023
prices only and evaluates 2021, 2022 and 2023 annual walk-forward folds
(2020 initial training). No 2024/2025 bars are requested in archive mode.
2024 was already used for earlier validation, not an untouched test.
2025 remains reserved for possible later evaluation if an appropriate
headline source becomes available. Never compare three-fold averages
against older four-fold averages as if the samples were the same.

For a smaller experiment, set `--symbols AAPL NVDA` on the **archive
preview**; it still scans the same shards, but extracts fewer headlines.
The main modeling pipeline always uses the original 50-stock sample.
A local CSV/Parquet file with `date,title,stock` (or original FNSPID
`Date,Article_title,Stock_symbol`) can be used with
`python archive_news.py --local-path PATH` and
`python main.py --news --news-archive-path PATH`. A directory of Parquet
shards is also supported. Local inputs are rescanned; remote filtered
extracts are cached by immutable dataset revision, ticker set and dates.
`--refresh-news` rebuilds the filtered extract from the pinned shards
without downloading unchanged files again.

Other experiments:
```bash
python main.py --news
python main.py --continuous-experiments --news --targets next_open_5d next_open_20d
python main.py --news --feature-set all
```

`--feature-set V5` also enables archive news. Use `--news-source alpaca`
to explicitly retry the original historical API if coverage is restored
(it retains the original 2020–2024 research interval).
Price-only commands are unchanged. News experiments require annual
walk-forward validation.

### How the data flows

- `archive_news.py`: pinned historical archive adapter, bounded Parquet
  reads, per-ticker/year coverage diagnostics and persistent extract cache.
- `news_data.py`: existing paginated historical Alpaca REST client,
  now an explicit alternative when history is available.
- `live_news.py`: recent headline sentiment preview from Alpaca, isolated
  from training.
- `sentiment_analysis.py`: local ProsusAI/FinBERT inference on unique
  headlines, three sentiment probabilities, persistent revision-aware
  SQLite cache. Pin the printed model SHA with `--news-model-revision`.
- `news_pipeline.py`: real exchange calendar, validation of news
  coverage and join to stock sessions.
- `news_features.py`: assigns news to the first regular-session close at
  or after availability; trailing counts, mean net sentiment,
  change in sentiment, positive and negative ratios, dispersion,
  relative volume and presence indicator.

**Timing:** FNSPID timestamps may be rounded, missing or ambiguous.
Treat every archive record as date-only and make it eligible only after
its entire source calendar day ends in America/New_York. The first
eligible close may be days later on weekends, holidays or early
closings. Even an apparently precise source timestamp uses this safer
rule. Alpaca records use their last update timestamp instead. Future
targets begin at the next open in the next-open experiments. Dates and
ticker associations in scraped data can be inaccurate, and headline
revisions, missing or deleted articles and archive publication delays
cannot be reconstructed. This lag reduces known timing leakage but
does not establish true point-in-time coverage.

The 11 news features use trailing exchange sessions. No news is coded
as zero with explicit counts and presence. A zero can mean missing
coverage rather than a quiet market; wholly empty research years
raise errors. Coverage by symbol/year is printed before and after the
join. Ticker reuse, provider differences, source-specific article
density and multi-company headlines remain important limitations:
FinBERT scores the entire headline, not an individual company.
Historical training coverage and current Fiscal.ai coverage may be
quite different; do not assume a model transfers across sources.
To compare honestly, use the same date-only lag in any future
deployment experiment or explicitly validate a different availability
policy. No automatic trading or live-money functionality is included.

FinBERT weights are distributed under CC BY-NC-SA 4.0, so this project
uses them for noncommercial educational research. Actual historical
coverage and model inference must be checked locally; unit tests use
synthetic fixtures and fake providers, not historical performance.

## V6: News activity vs sentiment (matched ablation)

The first FNSPID run showed only 33.89% daily stock-session news coverage,
including entire missing ticker-years (e.g. AAPL in 2021). V5 did not
demonstrate a clear gain over V2. Do not interpret absent records as proof
that no news was published.

```bash
python main.py --news-ablation
```

The default ablation terminal output is compact: data coverage and summary
metrics with the four versions side by side. For per-symbol diagnostics,
annual tables, paired gains and the complete report, run
```bash
python main.py --news-ablation --verbose
```
Other research commands retain their existing output.

This reuses the cached archive and FinBERT scores, and compares four feature
sets with fixed Logistic Regression (direction) and Ridge (return and
within-cohort rank) estimators, over the same 5- and 20-session next-open
targets and annual folds. No additional downloads or scores are expected
when the existing archive and same checkpoint are cached.

| Version | Inputs | Predictors |
|---|---|---:|
| V2 | Technical / market relative | 16 |
| V6A | V2 + news counts (1/5/20 sessions), relative news volume, has_news | 21 |
| V6B | V2 + six sentiment scores, changes, ratios, dispersion | 22 |
| V5 | V2 + all eleven news predictors | 27 |

All variants use identical eligible rows within each target/year/cohort;
the longest selected horizon determines common label eligibility. The
sentiment-only representation still encodes missing news as zero sentiment,
so activity and linguistic information are not perfectly separable.

Each fold is evaluated twice: all available sampled stocks, and a coverage
cohort selected **only** using observed feature sessions before that
validation year begins. The latter requires at least 60 earlier sessions
and news on at least 20% of those sessions; the threshold is set before
examining validation and is not tuned automatically. The cohort remains
fixed during validation; the reported validation coverage is diagnostic,
never used for eligibility. Dates require at least five stocks; if the
covered cohort has insufficient data, the fold is explicitly skipped.
Rank labels are recomputed within each cohort. Archive coverage is not proof
of completeness and different cohorts are not comparable as causal effects.

```bash
python main.py --news-ablation --coverage-min 0.20 --targets next_open_5d next_open_20d
```

Interpret paired annual AUC/log-loss/IC gains versus V2 on the same cohort;
positive gains mean improvement. IC gains pair only dates where both the
variant and V2 have defined IC. The report also shows log-loss gain over
the training prior, out-of-sample R2, MAE gain, IC gain over historical
momentum and descriptive spread before trading costs. Annual results are
descriptive, not statistical significance tests. IC is undefined if scores
are constant; missing folds must not be read as zero. No trade signals,
orders, or 2025 holdout evaluation are produced.

## Focused stock-ranking research (R1)

Rather than iterating over all feature sets and models, start with a single
five-session stock-picking question. Keep previous experiments available, but
run only Ridge (alpha 10) on V2 versus R1, and a 20-session momentum benchmark:

```bash
python main.py --relative-experiment
python main.py --relative-experiment --sample-size 200
python main.py --relative-experiment --sample-size 200 --sample-seed 43
# Optional longer history (only if the API and historical universe support it):
python main.py --relative-experiment --sample-size 200 --start-year 2018
```

The target is the percentile rank of each stock's return from the next
session's open through the fifth subsequent session's close. R1 ranks the ten
stock-only V1 inputs (returns, normalized moving averages, volatility and
relative volume) within each timestamp, using average ties and percentiles
from 0 to 1. The peer pool is defined from available finite V1/V2 predictors
**before** future targets are constructed. V2 uses the original 16 predictors;
market-wide features are excluded from R1. Relative-to-SPY returns would have
the same cross-sectional ordering as raw returns on the same date. Both
regressors use the same stock-days, train-only scaling, purged annual folds
(2021–2024) and shared finite daily IC dates. 2025 bars are not requested.
News and neural networks are not run.

Read daily Spearman rank IC as the correlation between the ordering of
predictions and realized future stock returns. Positive is better; a constant
prediction has undefined IC. Annual means are equally weighted. The printed
descriptive gate is positive R1 IC and a gain over momentum in **every** year,
a gain over V2 in a majority of years, and oracle IC above .5 every year.
Repeat the experiment with another seed before considering the holdout. This
is not a significance test: overlapping horizons and correlated stocks remain.

Diagnostic controls deliberately use future rank + random noise as an oracle
feature in an isolated regression, and separately permute training labels
within dates (three fixed seeds, scored against true validation returns).
The oracle is never a candidate feature; shuffled IC should be near zero on
average, but there is no guarantee for an individual year.

The 50-stock default matches the original seed-42 sample; larger same-seed
samples contain it. Different seeds may overlap. The universe is fixed from
the historical index membership at the research start, not reconstituted each
year; moving the start also changes the starting universe. Missing stocks
or internal session gaps stop research rather than silently removing names.
The API may not supply complete older/delisted stock histories. No orders
are placed. Completed results (including failed gates) and runtime failures
are appended to the git-ignored `data/relative_experiments.jsonl`; the log
stores sample symbols, configuration and annual metrics, not credentials.
