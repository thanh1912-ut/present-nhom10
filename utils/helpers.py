from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

amp_choices = ('auto', 'off', 'bf16', 'fp16')
supported_models = ('lstm', 'xlstm', 'transformer', 'spxlstm')
default_horizons = (96, 192, 336, 720)
default_seeds = (0, 1, 2)
profiles = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs' / 'profiles.yaml').read_text(encoding='utf-8'))
model_profiles = profiles['profiles']
model_defaults = profiles['defaults']


def resolve_model_config(profile, overrides=None):
    if profile not in model_profiles:
        raise ValueError(f'unknown profile {profile}')
    config = {**model_defaults, **model_profiles[profile]}
    if overrides:
        config.update({k: v for k, v in overrides.items() if v is not None})
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_amp(amp, device):
    if device.type != 'cuda' or amp == 'off':
        return 'off'
    if amp == 'auto':
        return 'bf16' if torch.cuda.get_device_capability(device)[0] >= 8 else 'fp16'
    return amp


def amp_context(amp, device):
    if amp == 'off':
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype={'bf16': torch.bfloat16, 'fp16': torch.float16}[amp])


def build_grad_scaler(amp, device):
    return torch.amp.GradScaler(device.type, enabled=amp == 'fp16')


def trainable(params):
    return [p for p in params if p.requires_grad]


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': int(total), 'trainable': int(n_train)}


def save_json(payload, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')


def atomic_save(payload, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = f'{p}.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, p)


def load_checkpoint(path, map_location='cpu'):
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def extract_model_state(ckpt):
    if 'model' in ckpt:
        return ckpt['model']
    if 'model_state_dict' in ckpt:
        return ckpt['model_state_dict']
    raise ValueError(f'checkpoint missing model weights got keys {sorted(ckpt)}')


def format_duration(seconds):
    return str(timedelta(seconds=max(int(seconds), 0)))


class RunTracker:
    def __init__(self, directory, enabled=True, wandb_project=None, run_name=None, config=None):
        self.enabled = enabled
        self.path = Path(directory) / 'log.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb_run = None
        if enabled and wandb_project:
            import wandb
            id_file = Path(directory) / 'wandb_id.txt'
            run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
            id_file.write_text(run_id)
            self.wandb_run = wandb.init(project=wandb_project, name=run_name, id=run_id, resume='allow',
                                        dir=str(directory), config=config)

    def say(self, msg):
        if self.enabled:
            print(msg, flush=True)

    def log(self, record, step=None, message=None):
        if self.enabled:
            line = {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
        if message:
            self.say(message)
        if self.wandb_run is not None and step is not None:
            nums = {f"{record['event']}/{k}": v for k, v in record.items()
                    if isinstance(v, (int, float)) and k != 'event'}
            self.wandb_run.log(nums, step=step)

    def finish(self, summary):
        if self.wandb_run is not None:
            self.wandb_run.summary.update({k: v for k, v in summary.items() if isinstance(v, (int, float, str))})
            self.wandb_run.finish()


def describe_epoch(record, epochs, sec_per_epoch):
    parts = [f"== epoch {record['epoch']}/{epochs}"]
    for k in ('train_mse', 'val_mse', 'val_mae'):
        if k in record:
            parts.append(f'{k} {record[k]:.5f}')
    if record.get('best_epoch') is not None:
        parts.append(f"best epoch {record['best_epoch']}")
    left = epochs - record['epoch']
    if sec_per_epoch and left > 0:
        parts.append(f'eta {format_duration(sec_per_epoch * left)}')
    return ' | '.join(parts)
