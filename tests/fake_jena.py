from pathlib import Path

import numpy as np
import pandas as pd

from dataset.jena import jena_feature_cols


def make_fake_jena(root, num_rows=640, seed=0):
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    times = pd.date_range('2015-01-01 00:10:00', periods=num_rows, freq='10min')
    t = np.arange(num_rows, dtype=np.float64)
    data = {'Date Time': times.strftime('%d.%m.%Y %H:%M:%S')}
    for idx, col in enumerate(jena_feature_cols):
        phase = 2.0 * np.pi * t / (144.0 + idx * 3.0)
        series = (idx + 1.0) * 2.5 + np.sin(phase) + 0.25 * np.cos(2.0 * phase) + 0.05 * rng.standard_normal(num_rows)
        data[col] = series
    df = pd.DataFrame(data)
    df.loc[5, 'wv (m/s)'] = -9999.0
    df.loc[12, 'max. wv (m/s)'] = -9999.0
    df.loc[20, 'wv (m/s)'] = -9999.0
    csv_path = base / 'jena_climate_2009_2016.csv'
    df.to_csv(csv_path, index=False)
    return csv_path
