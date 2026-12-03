import json

import pytest
import torch

import evaluate
import plot_results
import prepare_data
import profile_models
import run_benchmark
import train
from utils.helpers import save_json


def test_prepare_train_resume_evaluate_smoke(fake_jena_csv, tmp_path):
    prep_dir = tmp_path / 'prep'
    meta = prepare_data.main(['--raw-csv', str(fake_jena_csv), '--output-dir', str(prep_dir)])
    assert meta['num_features'] == 14
    common = ['--data-dir', str(prep_dir), '--profile', 'smoke_tiny', '--batch-size', '16', '--eval-batch-size', '16',
              '--train-stride', '4', '--max-train-samples', '32', '--max-eval-samples', '16',
              '--output-dir', str(tmp_path / 'ckpts'), '--run-name', 'smoke_run', '--device', 'cpu',
              '--amp', 'off', '--workers', '0', '--seed', '0']
    summary = train.main(common + ['--epochs', '1'])
    run_dir = tmp_path / 'ckpts' / 'smoke_run'
    for name in ('best.pt', 'last.pt', 'summary.json', 'log.jsonl'):
        assert (run_dir / name).exists()
    assert summary['best_epoch'] == 1
    assert set(summary['test']) == {'mse', 'mae'}
    resumed = train.main(common + ['--epochs', '2', '--resume', str(run_dir / 'last.pt')])
    assert resumed['best_epoch'] in (1, 2)
    eval_out = evaluate.main(['--checkpoint', str(run_dir / 'best.pt'), '--data-dir', str(prep_dir),
                              '--split', 'test', '--batch-size', '16', '--max-eval-samples', '16',
                              '--device', 'cpu', '--amp', 'off'])
    assert eval_out['metrics'] == pytest.approx(resumed['test'], abs=1e-6)
    legacy_path = tmp_path / 'legacy_best.pt'
    best_ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    torch.save({'model_state_dict': best_ckpt['model'], 'config': best_ckpt['config']}, legacy_path)
    legacy_eval = evaluate.main(['--checkpoint', str(legacy_path), '--data-dir', str(prep_dir),
                                 '--split', 'test', '--batch-size', '16', '--max-eval-samples', '16',
                                 '--device', 'cpu', '--amp', 'off'])
    assert legacy_eval['metrics'] == pytest.approx(resumed['test'], abs=1e-6)


def test_profile_aggregate_and_plot_smoke(tmp_path):
    table = profile_models.main(['--profiles', 'lstm', 'xlstm', 'transformer', 'spxlstm', '--horizons', '96'])
    assert set(table) == {'lstm', 'xlstm', 'transformer', 'spxlstm'}
    results_dir = tmp_path / 'results'
    for idx, model_name in enumerate(('lstm', 'xlstm', 'transformer', 'spxlstm')):
        for h in (96, 192, 336, 720):
            rec = {'model': model_name, 'pred_len': h, 'seed': 0, 'params_trainable': 280000 + idx * 100,
                   'best_epoch': 2, 'best_val_mse': 0.25 + h * 1e-4, 'best_val_mae': 0.31,
                   'test_mse': 0.25 + h * 1e-4 - idx * 0.01, 'test_mae': 0.32 + h * 1e-4 - idx * 0.005,
                   'train_seconds': 50.0 + idx * 10.0, 'checkpoint_path': '',
                   'history': [{'epoch': 1, 'train_mse': 0.35 + h * 1e-4, 'val_mse': 0.28 + h * 1e-4},
                               {'epoch': 2, 'train_mse': 0.29 + h * 1e-4, 'val_mse': 0.25 + h * 1e-4}]}
            save_json(rec, results_dir / 'runs' / f'{model_name}_H{h}_seed0.json')
    reports = run_benchmark.main(['--aggregate-only', '--results-dir', str(results_dir), '--seeds', '0'])
    assert reports['runs_csv'].exists()
    assert reports['summary_csv'].exists()
    assert reports['summary_json'].exists()
    assert reports['summary_md'].exists()
    summary_data = json.loads(reports['summary_json'].read_text(encoding='utf-8'))
    assert len(summary_data['summary']) == 16
    fig_dir = tmp_path / 'figs'
    saved = plot_results.main(['--runs-csv', str(reports['runs_csv']), '--runs-dir', str(results_dir / 'runs'),
                               '--infer-npz', str(tmp_path / 'missing.npz'), '--output-dir', str(fig_dir), '--which', 'all'])
    assert len(saved) == 23
    assert all(p.exists() for p in saved)
