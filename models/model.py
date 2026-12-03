from .lstm import LSTMForecaster
from .spxlstm import SpecPatchxLSTMForecaster
from .transformer import TransformerForecaster
from .xlstm import xLSTMForecaster

model_keys = {
    'lstm': ('seq_len', 'pred_len', 'num_features', 'hidden_size', 'num_layers', 'temporal_rank', 'dropout', 'use_norm'),
    'xlstm': ('seq_len', 'pred_len', 'num_features', 'd_model', 'num_heads', 'mlstm_proj_factor', 'slstm_mlp_hidden',
              'conv_kernel', 'temporal_rank', 'dropout', 'use_norm'),
    'transformer': ('seq_len', 'label_len', 'pred_len', 'num_features', 'stamp_dim', 'd_model', 'n_heads', 'e_layers',
                    'd_layers', 'd_ff', 'dropout', 'use_norm'),
    'spxlstm': ('seq_len', 'pred_len', 'num_features', 'stamp_dim', 'patch_len', 'patch_stride', 'd_model', 'num_heads',
                'mlstm_proj_factor', 'slstm_mlp_hidden', 'freq_modes', 'temporal_rank', 'ns_rank', 'phase_ctx_dim',
                'phase_hidden', 'dropout', 'use_norm'),
}
model_classes = {
    'lstm': LSTMForecaster,
    'xlstm': xLSTMForecaster,
    'transformer': TransformerForecaster,
    'spxlstm': SpecPatchxLSTMForecaster,
}


def build_model(cfg):
    arch = str(cfg.get('arch', '')).lower()
    if arch not in model_classes:
        raise ValueError(f'unknown arch {arch}')
    kwargs = {k: cfg[k] for k in model_keys[arch] if k in cfg and cfg[k] is not None}
    return model_classes[arch](**kwargs)
