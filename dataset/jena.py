from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

default_data_dir = Path(__file__).resolve().parents[1] / 'data' / 'daxuly'
jena_feature_cols = (
    'p (mbar)', 'T (degC)', 'Tpot (K)', 'Tdew (degC)', 'rh (%)', 'VPmax (mbar)', 'VPact (mbar)',
    'VPdef (mbar)', 'sh (g/kg)', 'H2OC (mmol/mol)', 'rho (g/m**3)', 'wv (m/s)', 'max. wv (m/s)', 'wd (deg)',
)
stamp_cols = ('Month', 'Day', 'Weekday', 'Hour', 'Minute')


@dataclass(frozen=True)
class JenaArrays:
    data_scaled: np.ndarray
    data_stamp: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    metadata: dict


def prepare_jena_data(raw_csv, output_dir, train_ratio=0.7, test_ratio=0.2):
    raw_path = Path(raw_csv)
    if not raw_path.exists():
        raise FileNotFoundError(f'raw csv not found: {raw_path}')
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_path)
    feature_cols = [c for c in df.columns if c != 'Date Time']
    values = df[feature_cols].to_numpy(dtype=np.float64, copy=True)
    bad_mask = values == -9999.0
    affected_rows = int(bad_mask.any(axis=1).sum())
    values[bad_mask] = 0.0
    n_total = len(values)
    n_train = int(n_total * train_ratio)
    n_test = int(n_total * test_ratio)
    n_val = n_total - n_train - n_test
    scaler_mean = values[:n_train].mean(axis=0)
    scaler_std = values[:n_train].std(axis=0)
    scaler_std = np.where(scaler_std == 0.0, 1.0, scaler_std)
    data_scaled = ((values - scaler_mean) / scaler_std).astype(np.float32)
    dt = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S')
    data_stamp = np.stack([
        (dt.dt.month.to_numpy() - 1.0) / 11.0 - 0.5,
        (dt.dt.day.to_numpy() - 1.0) / 30.0 - 0.5,
        dt.dt.weekday.to_numpy() / 6.0 - 0.5,
        dt.dt.hour.to_numpy() / 23.0 - 0.5,
        dt.dt.minute.to_numpy() / 59.0 - 0.5,
    ], axis=1).astype(np.float32)
    np.save(out_dir / 'data_scaled.npy', data_scaled)
    np.save(out_dir / 'data_stamp.npy', data_stamp)
    np.savez(out_dir / 'scaler_stats.npz', mean=scaler_mean.astype(np.float32), std=scaler_std.astype(np.float32))
    target_col = 'T (degC)' if 'T (degC)' in feature_cols else feature_cols[0]
    metadata = {
        'dataset_name': 'Jena Climate (2009-2016)', 'frequency': '10min', 'num_samples': n_total,
        'num_features': len(feature_cols), 'feature_cols': feature_cols, 'target_col': target_col,
        'target_idx': feature_cols.index(target_col),
        'split_ratios': {'train': float(train_ratio), 'val': round(1.0 - train_ratio - test_ratio, 6), 'test': float(test_ratio)},
        'split_counts': {'train': n_train, 'val': n_val, 'test': n_test}, 'stamp_cols': list(stamp_cols),
        'sensor_error_replaced': {'raw_value': -9999.0, 'replaced_with': 0.0, 'affected_rows': affected_rows},
    }
    (out_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def load_preprocessed_arrays(data_dir=default_data_dir):
    base_dir = Path(data_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f'preprocessed data directory not found: {base_dir}')
    data_scaled = np.load(base_dir / 'data_scaled.npy', allow_pickle=False).astype(np.float32, copy=False)
    data_stamp = np.load(base_dir / 'data_stamp.npy', allow_pickle=False).astype(np.float32, copy=False)
    num_features = int(data_scaled.shape[1])
    scaler_path = base_dir / 'scaler_stats.npz'
    if scaler_path.exists():
        scaler_npz = np.load(scaler_path, allow_pickle=False)
        scaler_mean = scaler_npz['mean'].astype(np.float32, copy=False)
        scaler_std = scaler_npz['std'].astype(np.float32, copy=False)
    else:
        scaler_mean = np.zeros(num_features, dtype=np.float32)
        scaler_std = np.ones(num_features, dtype=np.float32)
    meta_path = base_dir / 'metadata.json'
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    else:
        metadata = {'num_samples': int(len(data_scaled)), 'num_features': num_features,
                    'split_ratios': {'train': 0.7, 'val': 0.1, 'test': 0.2},
                    'feature_cols': [f'var_{i}' for i in range(num_features)]}
    return JenaArrays(data_scaled=data_scaled, data_stamp=data_stamp, scaler_mean=scaler_mean,
                      scaler_std=scaler_std, metadata=metadata)


class JenaMultivariateDataset(Dataset):
    def __init__(self, data_x, data_stamp, flag='train', seq_len=96, label_len=48, pred_len=96,
                 train_ratio=0.7, test_ratio=0.2, stride=1):
        if flag not in {'train', 'val', 'test'}:
            raise ValueError(f'invalid split flag got {flag}')
        if label_len > seq_len:
            raise ValueError(f'label_len exceeds seq_len got {label_len} and {seq_len}')
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.stride = max(1, int(stride))
        total_len = len(data_x)
        n_train = int(total_len * train_ratio)
        n_test = int(total_len * test_ratio)
        n_val = total_len - n_train - n_test
        border1s = [0, n_train - self.seq_len, total_len - n_test - self.seq_len]
        border2s = [n_train, n_train + n_val, total_len]
        split_idx = {'train': 0, 'val': 1, 'test': 2}[flag]
        b1, b2 = border1s[split_idx], border2s[split_idx]
        self.data_x = np.ascontiguousarray(data_x[b1:b2], dtype=np.float32)
        self.data_stamp = np.ascontiguousarray(data_stamp[b1:b2], dtype=np.float32)
        raw_windows = len(self.data_x) - self.seq_len - self.pred_len + 1
        if raw_windows <= 0:
            raise ValueError(f'split too short for seq_len and pred_len got {len(self.data_x)}')
        self._raw_windows = raw_windows
        self._num_windows = (raw_windows - 1) // self.stride + 1

    def __len__(self):
        return self._num_windows

    def __getitem__(self, index):
        s_begin = index * self.stride
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = s_end + self.pred_len
        return (torch.from_numpy(self.data_x[s_begin:s_end]), torch.from_numpy(self.data_x[r_begin:r_end]),
                torch.from_numpy(self.data_stamp[s_begin:s_end]), torch.from_numpy(self.data_stamp[r_begin:r_end]))


def _cap_dataset(dataset, max_samples):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return Subset(dataset, range(max_samples))


class DeviceWindowLoader:
    def __init__(self, dataset, batch_size, shuffle, device, generator=None, max_samples=None):
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.device = device
        self.generator = generator
        self.stride = dataset.stride
        total_windows = len(dataset)
        self.num_windows = min(total_windows, int(max_samples)) if max_samples is not None else total_windows
        self.data_x = torch.from_numpy(dataset.data_x).to(device)
        self.data_stamp = torch.from_numpy(dataset.data_stamp).to(device)
        self.x_offsets = torch.arange(dataset.seq_len, device=device, dtype=torch.long)
        self.y_offsets = torch.arange(dataset.seq_len - dataset.label_len, dataset.seq_len + dataset.pred_len,
                                      device=device, dtype=torch.long)

    def __len__(self):
        return (self.num_windows + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            indices = (torch.randperm(self.num_windows, generator=self.generator) * self.stride).to(self.device)
        else:
            indices = torch.arange(self.num_windows, device=self.device, dtype=torch.long) * self.stride
        for start in range(0, self.num_windows, self.batch_size):
            b_idx = indices[start:start + self.batch_size]
            x_idx = b_idx.unsqueeze(1) + self.x_offsets
            y_idx = b_idx.unsqueeze(1) + self.y_offsets
            yield self.data_x[x_idx], self.data_x[y_idx], self.data_stamp[x_idx], self.data_stamp[y_idx]


def create_dataloaders(data_dir=default_data_dir, seq_len=96, label_len=48, pred_len=96, batch_size=128,
                       eval_batch_size=None, train_stride=1, num_workers=0, pin_memory=False, seed=0,
                       max_train_samples=None, max_eval_samples=None, cache_device=None, preloaded_arrays=None):
    arrays = preloaded_arrays if preloaded_arrays is not None else load_preprocessed_arrays(data_dir)
    ratios = arrays.metadata.get('split_ratios', {'train': 0.7, 'test': 0.2})
    train_ratio = float(ratios.get('train', 0.7))
    test_ratio = float(ratios.get('test', 0.2))
    train_raw = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='train', seq_len=seq_len,
                                        label_len=label_len, pred_len=pred_len, train_ratio=train_ratio,
                                        test_ratio=test_ratio, stride=train_stride)
    val_raw = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='val', seq_len=seq_len,
                                      label_len=label_len, pred_len=pred_len, train_ratio=train_ratio,
                                      test_ratio=test_ratio)
    test_raw = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='test', seq_len=seq_len,
                                       label_len=label_len, pred_len=pred_len, train_ratio=train_ratio,
                                       test_ratio=test_ratio)
    eval_bs = int(eval_batch_size) if eval_batch_size is not None else int(batch_size)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    if cache_device is not None:
        train_loader = DeviceWindowLoader(train_raw, batch_size=batch_size, shuffle=True, device=cache_device,
                                          generator=generator, max_samples=max_train_samples)
        val_loader = DeviceWindowLoader(val_raw, batch_size=eval_bs, shuffle=False, device=cache_device,
                                        max_samples=max_eval_samples)
        test_loader = DeviceWindowLoader(test_raw, batch_size=eval_bs, shuffle=False, device=cache_device,
                                         max_samples=max_eval_samples)
        sizes = (train_loader.num_windows, val_loader.num_windows, test_loader.num_windows)
    else:
        train_ds = _cap_dataset(train_raw, max_train_samples)
        val_ds = _cap_dataset(val_raw, max_eval_samples)
        test_ds = _cap_dataset(test_raw, max_eval_samples)
        kw = {'num_workers': int(num_workers), 'pin_memory': bool(pin_memory)}
        if num_workers > 0:
            kw['persistent_workers'] = True
        train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, drop_last=False,
                                  generator=generator, **kw)
        val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, drop_last=False, **kw)
        test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, drop_last=False, **kw)
        sizes = (len(train_ds), len(val_ds), len(test_ds))
    num_feat = int(arrays.data_scaled.shape[1])
    info = {
        'dataset_name': arrays.metadata.get('dataset_name', f'Jena Climate ({num_feat} -> {num_feat})'),
        'num_features': num_feat, 'stamp_dim': int(arrays.data_stamp.shape[1]),
        'train_windows': sizes[0], 'val_windows': sizes[1], 'test_windows': sizes[2],
        'feature_cols': arrays.metadata.get('feature_cols', []),
        'scaler_mean': arrays.scaler_mean, 'scaler_std': arrays.scaler_std,
    }
    return train_loader, val_loader, test_loader, info
