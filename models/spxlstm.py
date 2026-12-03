import math

import torch
import torch.nn.functional as F
from torch import nn

from .xlstm import mLSTMBlock, sLSTMBlock


class SpecPatchxLSTMForecaster(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, num_features=14, stamp_dim=5, patch_len=16, patch_stride=8,
                 d_model=112, num_heads=4, mlstm_proj_factor=2, slstm_mlp_hidden=120, freq_modes=16,
                 temporal_rank=22, ns_rank=8, phase_ctx_dim=16, phase_hidden=32, dropout=0.15, use_norm=True):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.num_features = int(num_features)
        self.stamp_dim = int(stamp_dim)
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.d_model = int(d_model)
        self.freq_modes = min(int(freq_modes), self.seq_len // 2 + 1)
        self.temporal_rank = int(temporal_rank)
        self.ns_rank = int(ns_rank)
        self.use_norm = bool(use_norm)
        in_channels = self.num_features + self.stamp_dim
        self.patch_embed = nn.Conv1d(in_channels=in_channels, out_channels=self.d_model,
                                     kernel_size=self.patch_len, stride=self.patch_stride)
        self.num_patches = (self.seq_len - self.patch_len) // self.patch_stride + 1
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, self.d_model) * 0.02)
        self.blocks = nn.ModuleList([
            mLSTMBlock(d_model=self.d_model, num_heads=num_heads, proj_factor=mlstm_proj_factor,
                       conv_kernel=4, dropout=dropout),
            sLSTMBlock(d_model=self.d_model, num_heads=num_heads, conv_kernel=4,
                       mlp_hidden=slstm_mlp_hidden, dropout=dropout),
        ])
        self.traj_attn = nn.Linear(self.d_model, 1)
        self.out_norm = nn.LayerNorm(self.d_model)
        spec_dim = 2 * self.freq_modes
        self.spec_gate = nn.Linear(self.d_model, spec_dim)
        self.spec_proj = nn.Sequential(nn.Linear(spec_dim + 4, self.temporal_rank), nn.GELU())
        self.boundary_skip = nn.Linear(4, self.pred_len, bias=False)
        self.channel_proj = nn.Linear(self.d_model, self.num_features * self.temporal_rank)
        self.act = nn.GELU()
        self.head_drop = nn.Dropout(dropout)
        self.horizon_proj = nn.Linear(self.temporal_rank, self.pred_len)
        self.ns_var_weight = nn.Parameter(torch.empty(self.num_features, 4, self.ns_rank))
        self.ns_horizon = nn.Linear(self.ns_rank, self.pred_len, bias=False)
        self.ns_std_u = nn.Parameter(torch.empty(self.num_features, self.ns_rank))
        self.ns_std_v = nn.Linear(self.ns_rank, self.pred_len, bias=True)
        phase_in_dim = self.stamp_dim + 6
        self.ctx_proj = nn.Linear(self.d_model, phase_ctx_dim)
        self.phase_net = nn.Sequential(nn.Linear(phase_in_dim + phase_ctx_dim, phase_hidden), nn.GELU(),
                                       nn.Linear(phase_hidden, 2 * self.num_features))
        self._reset_residual_heads()

    def _reset_residual_heads(self):
        nn.init.zeros_(self.boundary_skip.weight)
        nn.init.normal_(self.phase_net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.phase_net[-1].bias)
        nn.init.normal_(self.spec_proj[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spec_proj[0].bias)
        nn.init.normal_(self.ns_var_weight, mean=0.0, std=0.15)
        nn.init.zeros_(self.ns_horizon.weight)
        nn.init.normal_(self.ns_std_u, mean=0.0, std=0.15)
        nn.init.zeros_(self.ns_std_v.weight)
        nn.init.constant_(self.ns_std_v.bias, 2.0)

    def _build_phase_features(self, y_mark):
        month = y_mark[..., 0:1]
        hour = y_mark[..., 3:4]
        two_pi = 2.0 * math.pi
        four_pi = 4.0 * math.pi
        harmonics = torch.cat([torch.sin(two_pi * hour), torch.cos(two_pi * hour), torch.sin(four_pi * hour),
                               torch.cos(four_pi * hour), torch.sin(two_pi * month), torch.cos(two_pi * month)], dim=-1)
        return torch.cat([y_mark, harmonics], dim=-1)

    def forward(self, x, x_mark=None, y_dec=None, y_mark=None):
        del y_dec
        bsz, seq_len, n_vars = x.shape
        if self.use_norm:
            means = x.mean(dim=1, keepdim=True).detach()
            x_norm = x - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x_norm = x_norm / stdev
        else:
            x_norm = x
        if x_mark is None:
            x_mark = x_norm.new_zeros(bsz, seq_len, self.stamp_dim)
        patch_in = torch.cat([x_norm, x_mark], dim=-1).transpose(1, 2)
        h = self.patch_embed(patch_in).transpose(1, 2) + self.pos_emb.to(x_norm.dtype)
        for block in self.blocks:
            h = block(h)
        h_pool = (F.softmax(self.traj_attn(h), dim=1) * h).sum(dim=1)
        h_traj = self.out_norm(h[:, -1, :] + h_pool)
        x_t = x_norm.transpose(1, 2).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            fft_c = torch.fft.rfft(x_t, dim=-1)[:, :, :self.freq_modes]
            fft_feat = torch.cat([fft_c.real, fft_c.imag], dim=-1) / math.sqrt(seq_len)
        gate = torch.sigmoid(self.spec_gate(h_traj)).unsqueeze(1)
        gated_fft = fft_feat.to(gate.dtype) * gate
        last_val = x_norm[:, -1, :].unsqueeze(-1)
        mean_6 = x_norm[:, -6:, :].mean(dim=1).unsqueeze(-1)
        mean_24 = x_norm[:, -24:, :].mean(dim=1).unsqueeze(-1)
        boundary_stats = torch.cat([last_val, mean_6, mean_24, last_val - mean_6], dim=-1).to(gated_fft.dtype)
        spec_latent = self.spec_proj(torch.cat([gated_fft, boundary_stats], dim=-1))
        xlstm_latent = self.act(self.channel_proj(h_traj).view(bsz, n_vars, self.temporal_rank))
        combined_latent = self.head_drop(xlstm_latent) + spec_latent
        base_pred = (self.horizon_proj(combined_latent) + self.boundary_skip(boundary_stats)).transpose(1, 2).contiguous()
        if y_mark is not None:
            phase_feat = self._build_phase_features(y_mark[:, -self.pred_len:, :])
            ctx_feat = self.ctx_proj(h_traj).unsqueeze(1).expand(-1, self.pred_len, -1)
            gamma, beta = self.phase_net(torch.cat([phase_feat.to(ctx_feat.dtype), ctx_feat], dim=-1)).chunk(2, dim=-1)
            out = base_pred * (1.0 + 0.25 * torch.tanh(gamma)) + beta
        else:
            out = base_pred
        if self.use_norm:
            std_gate = torch.sigmoid(self.ns_std_v(self.ns_std_u)).transpose(0, 1).unsqueeze(0).to(out.dtype)
            eff_std = 1.0 + std_gate * (stdev - 1.0)
            ns_stats = torch.stack([means.squeeze(1), x[:, -1, :], x[:, -24:, :].mean(dim=1),
                                    stdev.squeeze(1) - 1.0], dim=-1).to(out.dtype)
            ns_latent = torch.einsum('bnc,ncr->bnr', ns_stats, self.ns_var_weight.to(ns_stats.dtype))
            ns_drift = self.ns_horizon(ns_latent).transpose(1, 2).to(out.dtype)
            out = out * eff_std + means + ns_drift
        return out

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def describe(self):
        return {'arch': 'spxlstm', 'seq_len': self.seq_len, 'pred_len': self.pred_len, 'num_features': self.num_features,
                'd_model': self.d_model, 'num_patches': self.num_patches, 'freq_modes': self.freq_modes,
                'temporal_rank': self.temporal_rank, 'params_trainable': sum(p.numel() for p in self.trainable_parameters())}
