import argparse
from pathlib import Path

from dataset.jena import create_dataloaders, default_data_dir, load_preprocessed_arrays
from models.model import build_model
from train import evaluate_loader
from utils.helpers import (amp_choices, extract_model_state, load_checkpoint, pick_device, resolve_amp,
                           resolve_model_config, save_json)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate a saved coursework forecasting checkpoint on one split')
    parser.add_argument('--checkpoint', required=True, help='path to best.pt checkpoint')
    parser.add_argument('--data-dir', default=str(default_data_dir), help='preprocessed jena directory')
    parser.add_argument('--split', default='test', choices=('train', 'val', 'test'), help='dataset split to score')
    parser.add_argument('--output-dir', default=None, help='default: checkpoint parent directory')
    parser.add_argument('--profile', default=None, help='fallback profile when loading legacy checkpoints')
    parser.add_argument('--batch-size', type=int, default=512, help='evaluation batch size')
    parser.add_argument('--workers', type=int, default=0, help='dataloader worker count when gpu cache is off')
    parser.add_argument('--device', default='auto', help='compute device')
    parser.add_argument('--amp', default='auto', choices=amp_choices, help='mixed precision mode')
    parser.add_argument('--gpu-cache', action=argparse.BooleanOptionalAction, default=True,
                        help='keep split tensors resident on device')
    parser.add_argument('--max-eval-samples', type=int, default=None, help='optional sample cap for smoke tests')
    return parser.parse_args(argv)


def resolve_ckpt_config(ckpt, profile_override, arrays):
    raw_cfg = dict(ckpt.get('config', {}))
    profile = profile_override or raw_cfg.get('arch') or raw_cfg.get('model')
    if not profile:
        raise ValueError('checkpoint config missing model or arch; specify --profile')
    overrides = {
        'seq_len': raw_cfg.get('seq_len'), 'label_len': raw_cfg.get('label_len'), 'pred_len': raw_cfg.get('pred_len'),
        'num_features': raw_cfg.get('num_features', int(arrays.data_scaled.shape[1])),
        'stamp_dim': raw_cfg.get('stamp_dim', int(arrays.data_stamp.shape[1])),
    }
    cfg = resolve_model_config(profile, overrides)
    cfg.update({k: v for k, v in raw_cfg.items() if k in cfg and v is not None})
    return cfg


def main(argv=None):
    args = parse_args(argv)
    device = pick_device(args.device)
    amp = resolve_amp(args.amp, device)
    arrays = load_preprocessed_arrays(args.data_dir)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg = resolve_ckpt_config(ckpt, args.profile, arrays)
    model = build_model(cfg).to(device)
    model.load_state_dict(extract_model_state(ckpt))
    cache_device = device if (args.gpu_cache and device.type in {'cuda', 'cpu'}) else None
    train_loader, val_loader, test_loader, _ = create_dataloaders(
        data_dir=args.data_dir, seq_len=cfg['seq_len'], label_len=cfg['label_len'], pred_len=cfg['pred_len'],
        batch_size=args.batch_size, eval_batch_size=args.batch_size,
        num_workers=0 if cache_device is not None else args.workers,
        pin_memory=cache_device is None and device.type == 'cuda',
        max_train_samples=args.max_eval_samples, max_eval_samples=args.max_eval_samples,
        cache_device=cache_device, preloaded_arrays=arrays,
    )
    loader = {'train': train_loader, 'val': val_loader, 'test': test_loader}[args.split]
    metrics = evaluate_loader(model, loader, int(cfg['pred_len']), device, device.type == 'cuda', amp)
    payload = {'checkpoint': str(args.checkpoint), 'split': args.split, 'metrics': metrics, **model.describe()}
    out_dir = Path(args.output_dir or Path(args.checkpoint).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(payload, out_dir / f'{args.split}_metrics_eval.json')
    print(payload)
    return payload


if __name__ == '__main__':
    main()
