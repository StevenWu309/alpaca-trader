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
# Eight binary targets, V2, baseline + logistic regression, four annual folds
# 64 fits (32 fast dummy fits and 32 logistic fits)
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
Continuous-return regression, ranking targets, and transaction-cost-aware
backtesting are deliberately left for a separate experiment.
