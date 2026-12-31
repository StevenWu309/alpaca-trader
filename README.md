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
against SPY), repeated 2024 validation may overfit model selection. Future
walk-forward validation and a realistic next-open execution backtest are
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
