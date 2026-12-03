import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.pe[:, :x.size(1), :]


class DataEmbedding(nn.Module):
    def __init__(self, num_features, d_model, stamp_dim=5, dropout=0.1):
        super().__init__()
        self.value_emb = nn.Conv1d(in_channels=num_features, out_channels=d_model, kernel_size=3, padding=1,
                                   padding_mode='circular')
        nn.init.kaiming_normal_(self.value_emb.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.pos_emb = PositionalEncoding(d_model=d_model)
        self.time_emb = nn.Linear(stamp_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mark=None):
        out = self.value_emb(x.transpose(1, 2)).transpose(1, 2) + self.pos_emb(x)
        if x_mark is not None:
            out = out + self.time_emb(x_mark)
        return self.dropout(out)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        return self.norm2(x + self.ffn(x))


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x, memory, tgt_mask):
        self_out, _ = self.self_attn(x, x, x, attn_mask=tgt_mask, need_weights=False)
        x = self.norm1(x + self.dropout(self_out))
        cross_out, _ = self.cross_attn(x, memory, memory, need_weights=False)
        x = self.norm2(x + self.dropout(cross_out))
        return self.norm3(x + self.ffn(x))


class TransformerForecaster(nn.Module):
    def __init__(self, seq_len=96, label_len=48, pred_len=96, num_features=14, stamp_dim=5, d_model=96,
                 n_heads=4, e_layers=2, d_layers=1, d_ff=208, dropout=0.1, use_norm=True):
        super().__init__()
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.num_features = int(num_features)
        self.d_model = int(d_model)
        self.use_norm = bool(use_norm)
        self.enc_embedding = DataEmbedding(num_features, d_model, stamp_dim=stamp_dim, dropout=dropout)
        self.dec_embedding = DataEmbedding(num_features, d_model, stamp_dim=stamp_dim, dropout=dropout)
        self.encoder_layers = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(e_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.decoder_layers = nn.ModuleList(
            [TransformerDecoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(d_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, num_features)

    def forward(self, x, x_mark=None, y_dec=None, y_mark=None):
        del y_dec
        bsz, _, n_vars = x.shape
        if self.use_norm:
            means = x.mean(dim=1, keepdim=True).detach()
            x_norm = x - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x_norm = x_norm / stdev
        else:
            x_norm = x
        enc_out = self.enc_embedding(x_norm, x_mark)
        for layer in self.encoder_layers:
            enc_out = layer(enc_out)
        enc_out = self.enc_norm(enc_out)
        dec_inp = torch.cat([x_norm[:, -self.label_len:, :], x_norm.new_zeros(bsz, self.pred_len, n_vars)], dim=1)
        if y_mark is not None:
            y_mark = y_mark[:, -(self.label_len + self.pred_len):, :]
        dec_out = self.dec_embedding(dec_inp, y_mark)
        dec_len = dec_out.size(1)
        causal_mask = torch.triu(torch.full((dec_len, dec_len), float('-inf'), device=x.device, dtype=dec_out.dtype),
                                 diagonal=1)
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, tgt_mask=causal_mask)
        preds = self.projection(self.dec_norm(dec_out))[:, -self.pred_len:, :]
        if self.use_norm:
            preds = preds * stdev + means
        return preds

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def describe(self):
        return {'arch': 'transformer', 'seq_len': self.seq_len, 'label_len': self.label_len, 'pred_len': self.pred_len,
                'num_features': self.num_features, 'd_model': self.d_model,
                'params_trainable': sum(p.numel() for p in self.trainable_parameters())}
