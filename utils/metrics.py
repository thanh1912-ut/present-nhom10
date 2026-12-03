import csv
import json
from pathlib import Path

import numpy as np
import torch


def compute_metrics(preds, trues):
    if isinstance(preds, torch.Tensor):
        preds_t = preds.detach()
        trues_t = trues.detach() if isinstance(trues, torch.Tensor) else torch.as_tensor(trues, device=preds_t.device)
        diff = preds_t.float() - trues_t.float()
        return float(torch.mean(diff * diff).item()), float(torch.mean(torch.abs(diff)).item())
    diff = np.asarray(preds, dtype=np.float64) - np.asarray(trues, dtype=np.float64)
    return float(np.mean(diff * diff)), float(np.mean(np.abs(diff)))


def inverse_scale(values, mean, std):
    arr = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    return arr * std + mean


def summarize_runs(run_records, models, horizons):
    grouped = {}
    for rec in run_records:
        grouped.setdefault((str(rec['model']), int(rec['pred_len'])), []).append(rec)
    rows = []
    for name in models:
        for h in horizons:
            items = grouped.get((name, int(h)), [])
            if not items:
                continue
            mses = np.array([float(x['test_mse']) for x in items], dtype=np.float64)
            maes = np.array([float(x['test_mae']) for x in items], dtype=np.float64)
            secs = np.array([float(x.get('train_seconds', 0.0)) for x in items], dtype=np.float64)
            rows.append({
                'model': name, 'pred_len': int(h), 'num_seeds': len(items),
                'params_trainable': int(items[0]['params_trainable']),
                'test_mse_mean': float(mses.mean()), 'test_mse_std': float(mses.std(ddof=0)),
                'test_mae_mean': float(maes.mean()), 'test_mae_std': float(maes.std(ddof=0)),
                'train_seconds_mean': float(secs.mean()),
            })
    return rows


def save_benchmark_reports(run_records, models, horizons, out_dir, dataset_name='Jena Climate 14 -> 14'):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model_list = list(models)
    horizon_list = [int(h) for h in horizons]
    runs_csv = out_path / 'benchmark_runs.csv'
    fields = ('model', 'pred_len', 'seed', 'params_trainable', 'best_epoch', 'best_val_mse',
              'best_val_mae', 'test_mse', 'test_mae', 'train_seconds', 'checkpoint_path')
    with runs_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in run_records:
            writer.writerow({k: rec.get(k, '') for k in fields})
    summary_rows = summarize_runs(run_records, model_list, horizon_list)
    summary_csv = out_path / 'benchmark_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    summary_json = out_path / 'benchmark_summary.json'
    summary_json.write_text(json.dumps({'runs': run_records, 'summary': summary_rows}, indent=2), encoding='utf-8')
    lookup = {(r['model'], r['pred_len']): r for r in summary_rows}
    header = ['Model', 'Params (mean)'] + [f'H={h} (MSE / MAE)' for h in horizon_list]
    lines = [
        f'# Benchmark dự báo đa biến 4 mô hình ({dataset_name}, seq_len=96)',
        '',
        '| ' + ' | '.join(header) + ' |',
        '| ' + ' | '.join(['---'] * len(header)) + ' |',
    ]
    for name in model_list:
        pvals = [lookup[(name, h)]['params_trainable'] for h in horizon_list if (name, h) in lookup]
        pstr = f'{int(round(np.mean(pvals))):,}' if pvals else '-'
        cells = [name, pstr]
        for h in horizon_list:
            e = lookup.get((name, h))
            cells.append('-' if e is None else
                         f"{e['test_mse_mean']:.4f} ± {e['test_mse_std']:.4f} / "
                         f"{e['test_mae_mean']:.4f} ± {e['test_mae_std']:.4f}")
        lines.append('| ' + ' | '.join(cells) + ' |')
    summary_md = out_path / 'benchmark_summary.md'
    summary_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'runs_csv': runs_csv, 'summary_csv': summary_csv, 'summary_json': summary_json, 'summary_md': summary_md}


def describe_test(summary):
    return (f"Kết quả test [{summary['run']}] | best epoch {summary['best_epoch']} | "
            f"val_mse {summary['val']['mse']:.5f} | test_mse {summary['test']['mse']:.5f} | "
            f"test_mae {summary['test']['mae']:.5f} | {summary['train_minutes']:.2f} phút")
