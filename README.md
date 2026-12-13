# Pairs Trading Lab

A Python research project for testing mean reversion in equity pairs. It includes a synthetic demo, a historical backtester, and optional Alpaca market-data and paper-account integration.

## See it run

Both images come from the built-in synthetic demo data (tickers `AAA` and `BBB` are generated, not real stocks). No Alpaca account was used.

![Terminal output of pairs-trading demo and examples/walkthrough.py](docs/images/demo-cli.png)

1. **Synthetic data:** the demo generates a known cointegrated pair and saves it, so every run is reproducible.
2. **Train/test split:** 600 bars for screening and fitting, 400 held out for the backtest.
3. **Pair screen:** AAA/BBB passes the correlation and Engle-Granger cointegration filters with a hedge ratio of about 1.04.
4. **Out-of-sample metrics:** return, volatility, Sharpe, drawdown and costs are measured only on the 400 test bars.
5. **Signals:** the target position changes when the z-score crosses -2, and the held position follows one bar later.

![Out-of-sample diagnostics chart written by pairs-trading demo](docs/images/backtest-diagnostics.png)

1. **Entry:** the spread z-score falls below the -2 band (green dashed line), which opens a long-spread trade.
2. **Long spread:** the position stays at +1 until the z-score comes back inside the 0.5 exit band.
3. **Short spread:** the z-score touches +2 once in July 2023, giving the only short trade.
4. **Equity:** growth of $1 after costs ends near 1.12 over the test window.

Reproduce with `pairs-trading demo` (writes `outputs/demo/aaa_bbb_diagnostics.png`) and `python examples/walkthrough.py`.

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
