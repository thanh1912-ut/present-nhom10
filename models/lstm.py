import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, num_features=14, hidden_size=140, num_layers=2,
                 temporal_rank=16, dropout=0.1, use_norm=True):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.num_features = int(num_features)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.temporal_rank = int(temporal_rank)
        self.use_norm = bool(use_norm)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(input_size=self.num_features, hidden_size=self.hidden_size, num_layers=self.num_layers,
                            batch_first=True, dropout=lstm_dropout)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.channel_proj = nn.Linear(self.hidden_size, self.num_features * self.temporal_rank)
        self.act = nn.GELU()
        self.horizon_proj = nn.Linear(self.temporal_rank, self.pred_len)

    def forward(self, x, x_mark=None, y_dec=None, y_mark=None):
        del x_mark, y_dec, y_mark
        if self.use_norm:
            means = x.mean(dim=1, keepdim=True).detach()
            x_norm = x - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x_norm = x_norm / stdev
        else:
            x_norm = x
        lstm_out, _ = self.lstm(x_norm)
        last_hidden = self.norm(lstm_out[:, -1, :])
        latent = self.channel_proj(last_hidden).view(x.size(0), self.num_features, self.temporal_rank)
        latent = self.act(latent)
        out = self.horizon_proj(latent).transpose(1, 2).contiguous()
        if self.use_norm:
            out = out * stdev + means
        return out

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def describe(self):
        return {'arch': 'lstm', 'seq_len': self.seq_len, 'pred_len': self.pred_len, 'num_features': self.num_features,
                'hidden_size': self.hidden_size, 'num_layers': self.num_layers, 'temporal_rank': self.temporal_rank,
                'params_trainable': sum(p.numel() for p in self.trainable_parameters())}
