# Place the returns DataFrame in this file with rows the time periods and columns the assets.

import pandas as pd

# currently a dummy placeholder for returns data
returns = pd.DataFrame({
    "asset_a": [0.010, -0.006, 0.004, -0.002] * 8,
    "asset_b": [-0.003, 0.007, 0.002, -0.005] * 8,
})
