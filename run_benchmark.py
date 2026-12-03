import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import torch

from dataset.jena import default_data_dir
from profile_models import main as profile_main
from utils.helpers import amp_choices, default_horizons, default_seeds, model_profiles, save_json, supported_models
from utils.metrics import save_benchmark_reports

cost_order = {'transformer': 0, 'xlstm': 1, 'lstm': 2, 'spxlstm': 3}
project_root = Path(__file__).resolve().parent


def load_saved_runs(results_dir, models, horizons, seeds):
    records = []
    runs_dir = Path(results_dir) / 'runs'
    if not runs_dir.exists():
        return records
    allowed_m = set(models)
    allowed_h = {int(h) for h in horizons}
    allowed_s = {int(s) for s in seeds}
    for path in sorted(runs_dir.glob('*.json')):
        rec = json.loads(path.read_text(encoding='utf-8'))
        if rec.get('model') in allowed_m and int(rec.get('pred_len', -1)) in allowed_h and int(rec.get('seed', -1)) in allowed_s:
            records.append(rec)
    return records


def build_task_queue(models, horizons, seeds, checkpoints_dir, results_dir, resume_skip):
    tasks = []
    for m in models:
        for h in horizons:
            for s in seeds:
                key = f'{m}_H{int(h)}_seed{int(s)}'
                done_ckpt = (Path(checkpoints_dir) / key / 'summary.json').exists()
                done_res = (Path(results_dir) / 'runs' / f'{key}.json').exists()
                if resume_skip and (done_ckpt or done_res):
                    continue
                tasks.append((m, int(h), int(s)))
    tasks.sort(key=lambda t: (cost_order.get(t[0], 99), -t[1], t[2]))
    return tasks


def worker_loop(worker_id, cuda_id, task_q, args, failures, lock):
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    if cuda_id is not None:
        env['CUDA_VISIBLE_DEVICES'] = cuda_id
        device_flag = 'cuda:0'
    else:
        device_flag = args.device
    while True:
        try:
            model_name, horizon, seed = task_q.get_nowait()
        except queue.Empty:
            return
        run_name = f'{model_name}_H{horizon}_seed{seed}'
        run_dir = Path(args.output_dir) / run_name
        cmd = [
            sys.executable, str(project_root / 'train.py'), '--data-dir', str(args.data_dir),
            '--profile', model_name, '--output-dir', str(args.output_dir), '--run-name', run_name,
            '--seq-len', str(args.seq_len), '--label-len', str(args.label_len), '--pred-len', str(horizon),
            '--batch-size', str(args.batch_size), '--eval-batch-size', str(args.eval_batch_size),
            '--train-stride', str(args.train_stride), '--lr', str(args.lr), '--weight-decay', str(args.weight_decay),
            '--dropout', str(args.dropout), '--grad-clip', str(args.grad_clip), '--epochs', str(args.epochs),
            '--patience', str(args.patience), '--seed', str(seed), '--device', device_flag,
            '--amp', args.amp, '--workers', str(args.workers),
        ]
        if not args.gpu_cache:
            cmd.append('--no-gpu-cache')
        last_pt = run_dir / 'last.pt'
        if last_pt.exists():
            cmd.extend(['--resume', str(last_pt)])
        if args.max_train_samples is not None:
            cmd.extend(['--max-train-samples', str(args.max_train_samples)])
        if args.max_eval_samples is not None:
            cmd.extend(['--max-eval-samples', str(args.max_eval_samples)])
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode != 0:
            with lock:
                failures.append((run_name, proc.returncode))
        else:
            summary_path = run_dir / 'summary.json'
            if summary_path.exists():
                rec = json.loads(summary_path.read_text(encoding='utf-8'))
                save_json(rec, Path(args.results_dir) / 'runs' / f'{run_name}.json')
        task_q.task_done()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run or aggregate the 4-model x 4-horizon x 3-seed Jena benchmark')
    parser.add_argument('--models', nargs='+', default=list(supported_models), choices=sorted(model_profiles))
    parser.add_argument('--horizons', nargs='+', type=int, default=list(default_horizons))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(default_seeds))
    parser.add_argument('--data-dir', default=str(default_data_dir))
    parser.add_argument('--output-dir', default=str(project_root / 'checkpoints'))
    parser.add_argument('--results-dir', default=str(project_root / 'results'))
    parser.add_argument('--seq-len', type=int, default=96)
    parser.add_argument('--label-len', type=int, default=48)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--eval-batch-size', type=int, default=1024)
    parser.add_argument('--train-stride', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--dropout', type=float, default=0.15)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--amp', default='auto', choices=amp_choices)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--gpu-cache', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--resume-skip', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--aggregate-only', action='store_true', help='rebuild summary reports from saved run jsons')
    parser.add_argument('--max-train-samples', type=int, default=None)
    parser.add_argument('--max-eval-samples', type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.aggregate_only:
        profile_main(['--profiles', *args.models, '--horizons', *[str(h) for h in args.horizons],
                      '--seq-len', str(args.seq_len), '--label-len', str(args.label_len)])
        tasks = build_task_queue(args.models, args.horizons, args.seeds, args.output_dir, args.results_dir, args.resume_skip)
        if tasks:
            gpu_count = torch.cuda.device_count() if (args.device == 'auto' and torch.cuda.is_available()) else 0
            worker_gpus = [str(i) for i in range(min(gpu_count, len(tasks)))] if gpu_count >= 1 else [None]
            task_q = queue.Queue()
            for t in tasks:
                task_q.put(t)
            failures = []
            lock = threading.Lock()
            t0 = time.perf_counter()
            threads = [threading.Thread(target=worker_loop, args=(i, g, task_q, args, failures, lock))
                       for i, g in enumerate(worker_gpus)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            print(f'finished {len(tasks)} runs in {(time.perf_counter() - t0) / 60.0:.2f} min (failures={len(failures)})')
            if failures:
                raise RuntimeError(f'failed runs {failures}')
    records = load_saved_runs(args.results_dir, args.models, args.horizons, args.seeds)
    reports = save_benchmark_reports(records, args.models, args.horizons, args.results_dir)
    if reports['summary_md'].exists():
        print(reports['summary_md'].read_text(encoding='utf-8'))
    return reports


if __name__ == '__main__':
    main()
