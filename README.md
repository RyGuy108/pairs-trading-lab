# Pairs Trading Lab

A Python research project for testing mean reversion in equity pairs. It includes a synthetic demo, a historical backtester, and optional Alpaca market-data and paper-account integration.

## How it works

The [research pipeline](src/pairs_trading/research.py) screens pairs by return correlation and Engle–Granger cointegration on a training window. It estimates a hedge ratio from log prices and freezes the spread mean and standard deviation before evaluating the test window. [The strategy](src/pairs_trading/strategy.py) uses the spread's z-score to enter and exit positions. [The backtester](src/pairs_trading/backtest.py) applies those positions one bar later and subtracts modeled transaction costs.

## Run locally

Use Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all]'
pairs-trading demo
```

The demo writes its synthetic inputs, summary, trade history, and diagnostics under `outputs/demo/`. To use your own prices, supply a CSV with `timestamp` followed by one adjusted closing-price column per ticker.

```bash
pairs-trading research --csv prices.csv --output-dir outputs/research
```

For the optional Alpaca path, populate [`.env.example`](.env.example) as `.env` using a paper account and see `pairs-trading download --help` and `pairs-trading paper-plan --help`. The order plan only submits when explicitly requested with `--submit-paper`. The two simulated order legs can fill independently. Run `python -m pytest` for tests. [MIT license](LICENSE).
