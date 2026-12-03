import numpy as np
import pandas as pd
import torch

from dataset.jena import JenaMultivariateDataset, create_dataloaders, load_preprocessed_arrays, prepare_jena_data


def test_prepare_jena_replaces_sensor_errors_and_fits_train_only(fake_jena_csv, tmp_path):
    raw_df = pd.read_csv(fake_jena_csv)
    raw_df.loc[len(raw_df) - 5:, 'T (degC)'] = 9999.0
    csv_mod = tmp_path / 'mod.csv'
    raw_df.to_csv(csv_mod, index=False)
    out_dir = tmp_path / 'prep'
    meta = prepare_jena_data(csv_mod, out_dir)
    assert meta['sensor_error_replaced']['affected_rows'] == 3
    arrays = load_preprocessed_arrays(out_dir)
    n_train = meta['split_counts']['train']
    t_idx = meta['feature_cols'].index('T (degC)')
    assert abs(float(arrays.data_scaled[:n_train, t_idx].mean())) < 1e-4
    assert abs(float(arrays.data_scaled[:n_train, t_idx].std()) - 1.0) < 1e-4
    assert float(arrays.scaler_mean[t_idx]) < 50.0


def test_split_borders_and_window_shapes(fake_jena_dir):
    arrays = load_preprocessed_arrays(fake_jena_dir)
    seq_len, label_len, pred_len = 32, 16, 16
    ds_train = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='train',
                                       seq_len=seq_len, label_len=label_len, pred_len=pred_len, stride=4)
    ds_val = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='val',
                                     seq_len=seq_len, label_len=label_len, pred_len=pred_len, stride=1)
    ds_test = JenaMultivariateDataset(arrays.data_scaled, arrays.data_stamp, flag='test',
                                      seq_len=seq_len, label_len=label_len, pred_len=pred_len, stride=1)
    assert len(ds_train) > 0 and len(ds_val) > 0 and len(ds_test) > 0
    sx, sy, sxm, sym = ds_val[0]
    assert sx.shape == (seq_len, 14)
    assert sy.shape == (label_len + pred_len, 14)
    assert sxm.shape == (seq_len, 5)
    assert sym.shape == (label_len + pred_len, 5)
    n_train = arrays.metadata['split_counts']['train']
    assert np.allclose(sx.numpy(), arrays.data_scaled[n_train - seq_len:n_train])


def test_device_window_loader_matches_pytorch_dataloader(fake_jena_dir):
    _, val_pt, test_pt, info_pt = create_dataloaders(
        data_dir=fake_jena_dir, seq_len=32, label_len=16, pred_len=16, batch_size=16,
        eval_batch_size=16, train_stride=4, cache_device=None, seed=0,
    )
    _, val_dev, test_dev, info_dev = create_dataloaders(
        data_dir=fake_jena_dir, seq_len=32, label_len=16, pred_len=16, batch_size=16,
        eval_batch_size=16, train_stride=4, cache_device=torch.device('cpu'), seed=0,
    )
    assert info_pt['val_windows'] == info_dev['val_windows']
    assert info_pt['test_windows'] == info_dev['test_windows']
    for b_pt, b_dev in zip(val_pt, val_dev):
        for t_pt, t_dev in zip(b_pt, b_dev):
            assert torch.equal(t_pt, t_dev)
    for b_pt, b_dev in zip(test_pt, test_dev):
        for t_pt, t_dev in zip(b_pt, b_dev):
            assert torch.equal(t_pt, t_dev)
