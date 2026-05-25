from financial_forecasting.backtest import run_backtest


def test_backtest_is_callable():
    assert callable(run_backtest)
