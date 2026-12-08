# Place the returns DataFrame in this file with rows the time periods and columns the assets.
# Use a pandas DatetimeIndex with unique timestamps.
# Also include a variable for the daily risk-free rate, which can be a float or a pandas Series.
# A risk-free rate Series must have the same timestamps as the returns DataFrame.

import pandas as pd

# currently a dummy placeholder for returns data
# this is where the actual returns data should be placed
returns = pd.DataFrame({
    "asset_a": [0.010, -0.006, 0.004, -0.002] * 8,
    "asset_b": [-0.003, 0.007, 0.002, -0.005] * 8,
}, index=pd.bdate_range("2025-01-01", periods=32))

# encoding for the daily risk-free rate(s)
RiskFreeRate = float | pd.Series
# currently a dummy placeholder for risk-free rate data
# this is where the actual (non-annualized) risk-free rate data should be placed
rf: RiskFreeRate = 0.04 / 365
