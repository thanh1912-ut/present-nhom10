import math

import torch
import torch.nn.functional as F
from torch import nn


class CausalConv1d(nn.Module):
    def __init__(self, channels, kernel_size=4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=self.kernel_size,
                              padding=self.kernel_size - 1, groups=channels, bias=True)

    def forward(self, x):
        out = self.conv(x.transpose(1, 2))
        if self.kernel_size > 1:
            out = out[:, :, :-(self.kernel_size - 1)]
        return out.transpose(1, 2).contiguous()


class BlockDiagonalLinear(nn.Module):
    def __init__(self, features, num_heads, bias=True):
        super().__init__()
        if features % num_heads != 0:
            raise ValueError(f'features must be divisible by num_heads, got {features} and {num_heads}')
        self.features = int(features)
        self.num_heads = int(num_heads)
        self.head_dim = self.features // self.num_heads
        self.weight = nn.Parameter(torch.empty(self.num_heads, self.head_dim, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(self.num_heads, self.head_dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.head_dim)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        orig_shape = x.shape[:-1]
        x_h = x.view(*orig_shape, self.num_heads, self.head_dim)
        out = torch.einsum('...hi,hio->...ho', x_h, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape, self.features)


@torch.jit.script
def _slstm_pointwise_step(ifzo_t, c, n, m):
    i_t, f_t, z_t, o_t = ifzo_t.chunk(4, dim=-1)
    log_f = F.logsigmoid(f_t)
    m_new = torch.maximum(log_f + m, i_t).detach()
    i_prime = torch.exp(i_t - m_new)
    f_prime = torch.exp(log_f + m - m_new)
    c_new = f_prime * c + i_prime * torch.tanh(z_t)
    n_new = f_prime * n + i_prime
    h_new = torch.sigmoid(o_t) * (c_new / n_new.clamp_min(1e-6))
    return c_new, n_new, h_new, m_new


class sLSTMBlock(nn.Module):
    def __init__(self, d_model, num_heads=4, conv_kernel=4, mlp_hidden=144, dropout=0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f'd_model must be divisible by num_heads, got {d_model} and {num_heads}')
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.norm1 = nn.LayerNorm(self.d_model)
        self.conv = CausalConv1d(self.d_model, kernel_size=conv_kernel)
        self.w_i = BlockDiagonalLinear(self.d_model, self.num_heads, bias=True)
        self.w_f = BlockDiagonalLinear(self.d_model, self.num_heads, bias=True)
        self.w_z = BlockDiagonalLinear(self.d_model, self.num_heads, bias=True)
        self.w_o = BlockDiagonalLinear(self.d_model, self.num_heads, bias=True)
        self.r_i = BlockDiagonalLinear(self.d_model, self.num_heads, bias=False)
        self.r_f = BlockDiagonalLinear(self.d_model, self.num_heads, bias=False)
        self.r_z = BlockDiagonalLinear(self.d_model, self.num_heads, bias=False)
        self.r_o = BlockDiagonalLinear(self.d_model, self.num_heads, bias=False)
        nn.init.uniform_(self.w_f.bias, 3.0, 6.0)
        nn.init.normal_(self.w_i.bias, mean=0.0, std=0.1)
        self.group_norm = nn.GroupNorm(self.num_heads, self.d_model)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.mlp_gate = nn.Linear(self.d_model, int(mlp_hidden))
        self.mlp_up = nn.Linear(self.d_model, int(mlp_hidden))
        self.mlp_down = nn.Linear(int(mlp_hidden), self.d_model)
        self.drop2 = nn.Dropout(dropout)

    def _run_slstm_recurrence(self, u):
        bsz, seq_len, _ = u.shape
        orig_dtype = u.dtype
        nh = self.num_heads
        hd = self.head_dim
        u_conv = F.silu(self.conv(u))
        i_in = self.w_i(u_conv).float().view(bsz, seq_len, nh, hd)
        f_in = self.w_f(u_conv).float().view(bsz, seq_len, nh, hd)
        z_in = self.w_z(u).float().view(bsz, seq_len, nh, hd)
        o_in = self.w_o(u).float().view(bsz, seq_len, nh, hd)
        ifzo_steps = torch.cat([i_in, f_in, z_in, o_in], dim=-1).permute(1, 2, 0, 3).unbind(0)
        w_r_cat = torch.cat([self.r_i.weight, self.r_f.weight, self.r_z.weight, self.r_o.weight], dim=-1).float()
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            c = i_in.new_zeros(nh, bsz, hd)
            n = i_in.new_zeros(nh, bsz, hd)
            h = i_in.new_zeros(nh, bsz, hd)
            m = i_in[:, 0].transpose(0, 1).detach()
            outputs = []
            if u.is_cuda:
                for t in range(seq_len):
                    ifzo_t = ifzo_steps[t] + torch.bmm(h, w_r_cat)
                    c, n, h, m = _slstm_pointwise_step(ifzo_t, c, n, m)
                    outputs.append(h)
            else:
                for t in range(seq_len):
                    ifzo_t = ifzo_steps[t] + torch.bmm(h, w_r_cat)
                    i_t, f_t, z_t, o_t = ifzo_t.chunk(4, dim=-1)
                    log_f = F.logsigmoid(f_t)
                    m_new = torch.maximum(log_f + m, i_t).detach()
                    i_prime = torch.exp(i_t - m_new)
                    f_prime = torch.exp(log_f + m - m_new)
                    c = f_prime * c + i_prime * torch.tanh(z_t)
                    n = f_prime * n + i_prime
                    h = torch.sigmoid(o_t) * (c / n.clamp_min(1e-6))
                    m = m_new
                    outputs.append(h)
            h_seq = torch.stack(outputs, dim=2).permute(1, 2, 0, 3).reshape(bsz * seq_len, self.d_model)
        h_norm = self.group_norm(h_seq.to(orig_dtype))
        return h_norm.view(bsz, seq_len, self.d_model)

    def forward(self, x):
        u = self.norm1(x)
        x = x + self.drop1(self._run_slstm_recurrence(u))
        u2 = self.norm2(x)
        gated = F.gelu(self.mlp_gate(u2)) * self.mlp_up(u2)
        return x + self.drop2(self.mlp_down(gated))


class mLSTMBlock(nn.Module):
    def __init__(self, d_model, num_heads=4, proj_factor=2, conv_kernel=4, dropout=0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.inner_dim = int(d_model * proj_factor)
        if self.inner_dim % num_heads != 0:
            raise ValueError(f'inner_dim must be divisible by num_heads, got {self.inner_dim} and {num_heads}')
        self.num_heads = int(num_heads)
        self.head_dim = self.inner_dim // self.num_heads
        self.norm = nn.LayerNorm(self.d_model)
        self.proj_up = nn.Linear(self.d_model, 2 * self.inner_dim)
        self.conv = CausalConv1d(self.inner_dim, kernel_size=conv_kernel)
        self.q_proj = BlockDiagonalLinear(self.inner_dim, self.num_heads, bias=True)
        self.k_proj = BlockDiagonalLinear(self.inner_dim, self.num_heads, bias=True)
        self.v_proj = BlockDiagonalLinear(self.inner_dim, self.num_heads, bias=True)
        self.i_proj = nn.Linear(3 * self.inner_dim, self.num_heads)
        self.f_proj = nn.Linear(3 * self.inner_dim, self.num_heads)
        nn.init.uniform_(self.f_proj.bias, 3.0, 6.0)
        nn.init.zeros_(self.i_proj.bias)
        self.lskip = nn.Parameter(torch.ones(self.inner_dim))
        self.group_norm = nn.GroupNorm(self.num_heads, self.inner_dim)
        self.proj_down = nn.Linear(self.inner_dim, self.d_model)
        self.dropout = nn.Dropout(dropout)

    def _parallel_mlstm(self, q, k, v, i_tilde, f_tilde):
        bsz, seq_len, _ = q.shape
        orig_dtype = q.dtype
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            q_h = q.float().view(bsz, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k_h = k.float().view(bsz, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v_h = v.float().view(bsz, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k_scaled = k_h / math.sqrt(self.head_dim)
            log_f = F.logsigmoid(f_tilde.float()).permute(0, 2, 1)
            log_i = i_tilde.float().permute(0, 2, 1)
            log_f_cum = torch.cumsum(log_f, dim=-1)
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
            log_f_mat = log_f_cum.unsqueeze(-1) - log_f_cum.unsqueeze(-2)
            log_d_tilde = (log_f_mat + log_i.unsqueeze(-2)).masked_fill(~causal_mask, float('-inf'))
            max_row = log_d_tilde.max(dim=-1, keepdim=True).values.clamp_min(0.0).detach()
            d_mat = torch.exp(log_d_tilde - max_row)
            c_tilde = d_mat * torch.matmul(q_h, k_scaled.transpose(-1, -2))
            denom = torch.maximum(c_tilde.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_row)).clamp_min(1e-6)
            h_out = torch.matmul(c_tilde / denom, v_h)
        return h_out.permute(0, 2, 1, 3).reshape(bsz, seq_len, self.inner_dim).to(orig_dtype)

    def forward(self, x):
        bsz, seq_len, _ = x.shape
        u = self.norm(x)
        x_mlstm, out_gate = self.proj_up(u).chunk(2, dim=-1)
        x_conv = F.silu(self.conv(x_mlstm))
        q = self.q_proj(x_conv)
        k = self.k_proj(x_conv)
        v = self.v_proj(x_mlstm)
        qkv = torch.cat([q, k, v], dim=-1)
        i_tilde = self.i_proj(qkv)
        f_tilde = self.f_proj(qkv)
        h_core = self._parallel_mlstm(q, k, v, i_tilde, f_tilde)
        h_norm = self.group_norm(h_core.reshape(bsz * seq_len, self.inner_dim)).view(bsz, seq_len, self.inner_dim)
        h_gated = (h_norm + x_conv * self.lskip) * F.silu(out_gate)
        return x + self.dropout(self.proj_down(h_gated))


class xLSTMForecaster(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, num_features=14, d_model=128, num_heads=4, mlstm_proj_factor=2,
                 slstm_mlp_hidden=144, conv_kernel=4, temporal_rank=16, dropout=0.1, use_norm=True):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.num_features = int(num_features)
        self.d_model = int(d_model)
        self.temporal_rank = int(temporal_rank)
        self.use_norm = bool(use_norm)
        self.in_proj = nn.Linear(self.num_features, self.d_model)
        self.blocks = nn.ModuleList([
            mLSTMBlock(d_model=self.d_model, num_heads=num_heads, proj_factor=mlstm_proj_factor,
                       conv_kernel=conv_kernel, dropout=dropout),
            sLSTMBlock(d_model=self.d_model, num_heads=num_heads, conv_kernel=conv_kernel,
                       mlp_hidden=slstm_mlp_hidden, dropout=dropout),
        ])
        self.out_norm = nn.LayerNorm(self.d_model)
        self.channel_proj = nn.Linear(self.d_model, self.num_features * self.temporal_rank)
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
        h = self.in_proj(x_norm)
        for block in self.blocks:
            h = block(h)
        h_last = self.out_norm(h[:, -1, :])
        latent = self.act(self.channel_proj(h_last).view(x.size(0), self.num_features, self.temporal_rank))
        out = self.horizon_proj(latent).transpose(1, 2).contiguous()
        if self.use_norm:
            out = out * stdev + means
        return out

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def describe(self):
        return {'arch': 'xlstm', 'seq_len': self.seq_len, 'pred_len': self.pred_len, 'num_features': self.num_features,
                'd_model': self.d_model, 'temporal_rank': self.temporal_rank,
                'params_trainable': sum(p.numel() for p in self.trainable_parameters())}
