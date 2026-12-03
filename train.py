import argparse
from pathlib import Path
import time

import torch
from torch import nn

from dataset.jena import create_dataloaders, default_data_dir, load_preprocessed_arrays
from models.model import build_model
from utils.helpers import (RunTracker, amp_choices, amp_context, atomic_save, build_grad_scaler, describe_epoch,
                           extract_model_state, load_checkpoint, model_profiles, pick_device, resolve_amp,
                           resolve_model_config, save_json, set_seed)
from utils.metrics import describe_test


def move_batch(batch, pred_len, device, non_blocking):
    seq_x, seq_y, seq_x_mark, seq_y_mark = batch
    seq_x = seq_x.to(device, non_blocking=non_blocking)
    seq_y = seq_y.to(device, non_blocking=non_blocking)
    seq_x_mark = seq_x_mark.to(device, non_blocking=non_blocking)
    seq_y_mark = seq_y_mark.to(device, non_blocking=non_blocking)
    return seq_x, seq_y[:, -pred_len:, :], seq_x_mark, seq_y_mark


def train_one_epoch(model, loader, optimizer, criterion, pred_len, device, grad_clip, non_blocking, amp, scaler):
    model.train()
    total_loss = 0.0
    total_elems = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        seq_x, targets, seq_x_mark, seq_y_mark = move_batch(batch, pred_len, device, non_blocking)
        with amp_context(amp, device):
            preds = model(seq_x, x_mark=seq_x_mark, y_mark=seq_y_mark)
            loss = criterion(preds.float(), targets.float())
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        n = targets.numel()
        total_loss += float(loss.item()) * n
        total_elems += n
    return total_loss / max(total_elems, 1)


@torch.no_grad()
def evaluate_loader(model, loader, pred_len, device, non_blocking, amp):
    model.eval()
    total_sq = 0.0
    total_abs = 0.0
    total_elems = 0
    for batch in loader:
        seq_x, targets, seq_x_mark, seq_y_mark = move_batch(batch, pred_len, device, non_blocking)
        with amp_context(amp, device):
            preds = model(seq_x, x_mark=seq_x_mark, y_mark=seq_y_mark)
        diff = preds.float() - targets.float()
        total_sq += float(torch.sum(diff * diff).item())
        total_abs += float(torch.sum(torch.abs(diff)).item())
        total_elems += targets.numel()
    denom = max(total_elems, 1)
    return {'mse': total_sq / denom, 'mae': total_abs / denom}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train one coursework multivariate forecasting model on Jena Climate')
    data_grp = parser.add_argument_group('data')
    data_grp.add_argument('--data-dir', default=str(default_data_dir), help='preprocessed jena directory')
    data_grp.add_argument('--seq-len', type=int, default=None, help='lookback length override')
    data_grp.add_argument('--label-len', type=int, default=None, help='decoder start token length override')
    data_grp.add_argument('--pred-len', type=int, default=None, help='forecast horizon override')
    data_grp.add_argument('--train-stride', type=int, default=4, help='sliding window stride on train split')
    data_grp.add_argument('--max-train-samples', type=int, default=None, help='cap train windows for smoke runs')
    data_grp.add_argument('--max-eval-samples', type=int, default=None, help='cap val and test windows for smoke runs')
    model_grp = parser.add_argument_group('model')
    model_grp.add_argument('--profile', default='spxlstm', choices=sorted(model_profiles), help='model profile name')
    model_grp.add_argument('--dropout', type=float, default=None, help='dropout override')
    train_grp = parser.add_argument_group('training')
    train_grp.add_argument('--output-dir', default='checkpoints', help='root folder for run outputs')
    train_grp.add_argument('--run-name', default=None, help='run folder name under output-dir')
    train_grp.add_argument('--epochs', type=int, default=10, help='maximum training epochs')
    train_grp.add_argument('--patience', type=int, default=3, help='early stopping patience (0 disables)')
    train_grp.add_argument('--batch-size', type=int, default=512, help='training batch size')
    train_grp.add_argument('--eval-batch-size', type=int, default=1024, help='validation and test batch size')
    train_grp.add_argument('--lr', type=float, default=5e-4, help='initial learning rate')
    train_grp.add_argument('--weight-decay', type=float, default=5e-4, help='adamw weight decay')
    train_grp.add_argument('--grad-clip', type=float, default=1.0, help='max gradient norm')
    train_grp.add_argument('--seed', type=int, default=0, help='random seed')
    train_grp.add_argument('--device', default='auto', help='compute device (auto, cpu, cuda, mps)')
    train_grp.add_argument('--amp', default='auto', choices=amp_choices, help='mixed precision mode')
    train_grp.add_argument('--workers', type=int, default=0, help='dataloader worker count when gpu cache is off')
    train_grp.add_argument('--gpu-cache', action=argparse.BooleanOptionalAction, default=True,
                           help='keep split arrays resident on device')
    train_grp.add_argument('--resume', default=None, help='path to last.pt to resume training')
    train_grp.add_argument('--wandb-project', default=None, help='optional weights and biases project name')
    return parser.parse_args(argv)


def run(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    amp = resolve_amp(args.amp, device)
    non_blocking = device.type == 'cuda'
    arrays = load_preprocessed_arrays(args.data_dir)
    overrides = {'seq_len': args.seq_len, 'label_len': args.label_len, 'pred_len': args.pred_len,
                 'dropout': args.dropout, 'num_features': int(arrays.data_scaled.shape[1]),
                 'stamp_dim': int(arrays.data_stamp.shape[1])}
    cfg = resolve_model_config(args.profile, overrides)
    pred_len = int(cfg['pred_len'])
    run_name = args.run_name or f'{args.profile}_H{pred_len}_seed{args.seed}'
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_device = device if (args.gpu_cache and device.type in {'cuda', 'cpu'}) else None
    eval_bs = max(int(args.batch_size), int(args.eval_batch_size))
    train_loader, val_loader, test_loader, info = create_dataloaders(
        data_dir=args.data_dir, seq_len=cfg['seq_len'], label_len=cfg['label_len'], pred_len=pred_len,
        batch_size=args.batch_size, eval_batch_size=eval_bs, train_stride=args.train_stride,
        num_workers=0 if cache_device is not None else args.workers,
        pin_memory=cache_device is None and device.type == 'cuda', seed=args.seed,
        max_train_samples=args.max_train_samples, max_eval_samples=args.max_eval_samples,
        cache_device=cache_device, preloaded_arrays=arrays,
    )
    model = build_model(cfg).to(device)
    desc = model.describe()
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    min_lr_ratio = min(1.0, 1e-5 / max(args.lr, 1e-8))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda ep: max(0.5 ** ep, min_lr_ratio))
    scaler = build_grad_scaler(amp, device)
    criterion = nn.MSELoss()
    start_epoch = 1
    best_val = {'mse': float('inf'), 'mae': float('inf')}
    best_epoch = 0
    bad_epochs = 0
    if args.resume and Path(args.resume).exists():
        ckpt = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(extract_model_state(ckpt))
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler'])
        if 'scaler' in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt['scaler'])
        start_epoch = int(ckpt.get('epoch', 0)) + 1
        best_state = ckpt.get('best', {})
        best_val = {'mse': float(best_state.get('mse', float('inf'))), 'mae': float(best_state.get('mae', float('inf')))}
        best_epoch = int(best_state.get('epoch', 0))
        bad_epochs = int(best_state.get('bad_epochs', 0))
    tracker = RunTracker(run_dir, enabled=True, wandb_project=args.wandb_project, run_name=run_name,
                         config={**cfg, 'seed': args.seed, 'lr': args.lr, 'batch_size': args.batch_size})
    tracker.log({'event': 'start', 'run': run_name, 'profile': args.profile, 'device': str(device), 'amp': amp,
                 'train_windows': info['train_windows'], 'val_windows': info['val_windows'],
                 'test_windows': info['test_windows'], **desc},
                message=f"start {run_name} | params {desc['params_trainable']:,} | device {device} | amp {amp}")
    best_path = run_dir / 'best.pt'
    last_path = run_dir / 'last.pt'
    t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        train_mse = train_one_epoch(model, train_loader, optimizer, criterion, pred_len, device,
                                    args.grad_clip, non_blocking, amp, scaler)
        val_metrics = evaluate_loader(model, val_loader, pred_len, device, non_blocking, amp)
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0
        is_best = val_metrics['mse'] < best_val['mse']
        if is_best:
            best_val = dict(val_metrics)
            best_epoch = epoch
            bad_epochs = 0
            atomic_save({'model': model.state_dict(), 'config': cfg, 'epoch': epoch, 'val': best_val}, best_path)
        else:
            bad_epochs += 1
        atomic_save({'model': model.state_dict(), 'config': cfg, 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                     'best': {'mse': best_val['mse'], 'mae': best_val['mae'], 'epoch': best_epoch,
                              'bad_epochs': bad_epochs}, 'args': vars(args)}, last_path)
        rec = {'event': 'epoch', 'epoch': epoch, 'train_mse': train_mse, 'val_mse': val_metrics['mse'],
               'val_mae': val_metrics['mae'], 'lr': float(optimizer.param_groups[0]['lr']),
               'epoch_seconds': ep_sec, 'best_epoch': best_epoch, 'is_best': is_best}
        tracker.log(rec, step=epoch, message=describe_epoch(rec, args.epochs, ep_sec))
        if args.patience > 0 and bad_epochs >= args.patience:
            tracker.log({'event': 'early_stop', 'epoch': epoch, 'best_epoch': best_epoch},
                        message=f'early stop at epoch {epoch} (best epoch {best_epoch})')
            break
    train_seconds = time.perf_counter() - t0
    if best_path.exists():
        best_ckpt = load_checkpoint(best_path, map_location=device)
        model.load_state_dict(extract_model_state(best_ckpt))
    test_metrics = evaluate_loader(model, test_loader, pred_len, device, non_blocking, amp)
    summary = {
        'run': run_name, 'profile': args.profile, 'model': cfg['arch'], 'pred_len': pred_len, 'seed': int(args.seed),
        'best_epoch': best_epoch, 'monitor': 'val_mse', 'val': best_val, 'test': test_metrics,
        'best_val_mse': best_val['mse'], 'best_val_mae': best_val['mae'],
        'test_mse': test_metrics['mse'], 'test_mae': test_metrics['mae'],
        'train_seconds': round(train_seconds, 2), 'train_minutes': round(train_seconds / 60.0, 4),
        'checkpoint_path': str(best_path), **desc,
    }
    tracker.log({'event': 'test', 'test_mse': test_metrics['mse'], 'test_mae': test_metrics['mae'],
                 'best_epoch': best_epoch}, message=describe_test(summary))
    save_json(summary, run_dir / 'summary.json')
    tracker.finish(summary)
    return summary


def main(argv=None):
    return run(parse_args(argv))


if __name__ == '__main__':
    main()
