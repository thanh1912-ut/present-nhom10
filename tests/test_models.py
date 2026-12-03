import math

import pytest
import torch
import torch.nn.functional as F

from models.model import build_model
from models.xlstm import mLSTMBlock
from utils.helpers import count_parameters, resolve_model_config, supported_models


def test_four_models_output_shapes_and_finite():
    bsz, seq_len, pred_len, n_feat, stamp_dim = 2, 96, 96, 14, 5
    x = torch.randn(bsz, seq_len, n_feat)
    x_mark = torch.randn(bsz, seq_len, stamp_dim)
    y_mark = torch.randn(bsz, 48 + pred_len, stamp_dim)
    for name in supported_models:
        cfg = resolve_model_config(name, {'seq_len': seq_len, 'pred_len': pred_len})
        model = build_model(cfg).eval()
        with torch.no_grad():
            out = model(x, x_mark=x_mark, y_mark=y_mark)
        assert out.shape == (bsz, pred_len, n_feat)
        assert torch.isfinite(out).all()


def test_parameter_parity_at_h96():
    expected = {'lstm': 278776, 'xlstm': 280424, 'transformer': 282206, 'spxlstm': 272343}
    for name, target in expected.items():
        cfg = resolve_model_config(name, {'seq_len': 96, 'pred_len': 96})
        model = build_model(cfg)
        assert count_parameters(model)['trainable'] == target


def test_models_expose_describe_and_trainable_parameters():
    for name in supported_models:
        cfg = resolve_model_config(name, {'seq_len': 96, 'pred_len': 96})
        model = build_model(cfg)
        desc = model.describe()
        assert desc['arch'] == name
        assert desc['params_trainable'] == sum(p.numel() for p in model.trainable_parameters())


def test_transformer_ignores_y_dec_and_keeps_causal_decoder():
    torch.manual_seed(0)
    cfg = resolve_model_config('transformer', {'seq_len': 32, 'label_len': 16, 'pred_len': 16, 'dropout': 0.0})
    model = build_model(cfg).eval()
    x = torch.randn(2, 32, 14)
    x_mark = torch.randn(2, 32, 5)
    y_mark_a = torch.randn(2, 32, 5)
    y_mark_b = y_mark_a.clone()
    y_mark_b[:, -1, :] += 10.0
    with torch.no_grad():
        out_none = model(x, x_mark=x_mark, y_dec=None, y_mark=y_mark_a)
        out_junk = model(x, x_mark=x_mark, y_dec=torch.randn(2, 32, 14) * 50.0, y_mark=y_mark_a)
        out_pert = model(x, x_mark=x_mark, y_dec=None, y_mark=y_mark_b)
    assert torch.equal(out_none, out_junk)
    assert torch.allclose(out_none[:, 0, :], out_pert[:, 0, :], atol=1e-5)


def test_mlstm_parallel_matches_sequential_recurrence():
    torch.manual_seed(7)
    bsz, seq_len, d_model, num_heads = 2, 12, 16, 4
    block = mLSTMBlock(d_model=d_model, num_heads=num_heads, proj_factor=2, dropout=0.0).eval()
    inner = block.inner_dim
    hd = block.head_dim
    q = torch.randn(bsz, seq_len, inner)
    k = torch.randn(bsz, seq_len, inner)
    v = torch.randn(bsz, seq_len, inner)
    i_tilde = torch.randn(bsz, seq_len, num_heads) * 0.5
    f_tilde = torch.randn(bsz, seq_len, num_heads) + 2.0
    with torch.no_grad():
        par = block._parallel_mlstm(q, k, v, i_tilde, f_tilde)
        q_h = q.view(bsz, seq_len, num_heads, hd)
        k_h = k.view(bsz, seq_len, num_heads, hd) / math.sqrt(hd)
        v_h = v.view(bsz, seq_len, num_heads, hd)
        log_f = F.logsigmoid(f_tilde)
        c = torch.zeros(bsz, num_heads, hd, hd)
        n = torch.zeros(bsz, num_heads, hd)
        m = torch.zeros(bsz, num_heads)
        outs = []
        for t in range(seq_len):
            m_new = torch.maximum(log_f[:, t] + m, i_tilde[:, t])
            f_prime = torch.exp(log_f[:, t] + m - m_new)
            i_prime = torch.exp(i_tilde[:, t] - m_new)
            c = f_prime[..., None, None] * c + i_prime[..., None, None] * torch.einsum('bhj,bhk->bhjk', k_h[:, t], v_h[:, t])
            n = f_prime[..., None] * n + i_prime[..., None] * k_h[:, t]
            num = torch.einsum('bhj,bhjk->bhk', q_h[:, t], c)
            qn = torch.einsum('bhj,bhj->bh', q_h[:, t], n).abs()
            denom = torch.maximum(qn, torch.exp(-m_new)).clamp_min(1e-6)
            outs.append(num / denom[..., None])
            m = m_new
        seq = torch.stack(outs, dim=1).reshape(bsz, seq_len, inner)
    assert torch.allclose(par, seq, atol=1e-4, rtol=1e-4)


def test_spxlstm_works_without_marks_and_without_norm():
    cfg = resolve_model_config('smoke_tiny', {'use_norm': False})
    model = build_model(cfg).eval()
    x = torch.randn(2, cfg['seq_len'], cfg['num_features'])
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, cfg['pred_len'], cfg['num_features'])
    assert torch.isfinite(out).all()


def test_unknown_arch_raises_value_error():
    with pytest.raises(ValueError, match='unknown arch'):
        build_model({'arch': 'dlinear'})
