import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib_cache')

import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent
model_styles = (
    ('lstm', 'LSTM', '#64748B', '--', 1.85, '#0D9488', '#EBF8F6', '2-layer LSTM + Factorized Head'),
    ('xlstm', 'xLSTM [1:1]', '#D97706', '-.', 2.0, '#0284C7', '#E6F4FE', 'mLSTM + sLSTM + Factorized Head'),
    ('transformer', 'Vanilla Transformer', '#C0392B', '-', 2.0, '#D97706', '#FEF5E7', '2-Enc / 1-Dec + DataEmbedding'),
    ('spxlstm', 'SpecPatch-xLSTM (Ours)', '#0072B2', '-', 2.6, '#1D4ED8', '#E8F0FE', 'Patch-xLSTM + rFFT + Chrono-FiLM'),
)
horizon_markers = ((96, 'o', 7.8, 'H = 96'), (192, 's', 7.4, 'H = 192'), (336, '^', 8.6, 'H = 336'), (720, 'D', 8.2, 'H = 720'))
history_horizons = (
    (96, 'H = 96', '#0072B2', 'o', '-'),
    (192, 'H = 192', '#009E73', 's', '--'),
    (336, 'H = 336', '#D55E00', '^', '-.'),
    (720, 'H = 720', '#8E24AA', 'D', ':'),
)
grid_cols = {'in': (1.0, 9.4), 'norm': (12.6, 9.4), 'tok': (24.2, 11.4), 'core': (37.8, 11.4),
             'read': (51.4, 10.2), 'proj': (65.4, 9.8), 'denorm': (77.4, 10.2), 'out': (89.6, 9.4)}


def configure_mpl():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})


def load_agg(runs_csv):
    df = pd.read_csv(runs_csv)
    keys = [m[0] for m in model_styles]
    df = df[df['model'].isin(keys)].copy()
    return df.groupby(['model', 'pred_len'], as_index=False).agg(
        params=('params_trainable', 'mean'), train_s=('train_seconds', 'mean'),
        mse=('test_mse', 'mean'), mse_std=('test_mse', lambda s: float(np.std(s, ddof=0))),
        mae=('test_mae', 'mean'), mae_std=('test_mae', lambda s: float(np.std(s, ddof=0))),
    )


def save_fig(fig, out_dir, stem, exts=('png', 'pdf'), dpi=300):
    saved = []
    for ext in exts:
        p = Path(out_dir) / f'{stem}.{ext}'
        kw = {'dpi': dpi} if ext == 'png' else {}
        fig.savefig(p, bbox_inches='tight', pad_inches=0.08, facecolor='white', **kw)
        saved.append(p)
    plt.close(fig)
    return saved


def draw_speed_panel(ax, agg, metric_col, ylabel, title):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for key, _, color, ls, lw, _, _, _ in model_styles:
        sub = agg[agg['model'] == key].sort_values('pred_len')
        if sub.empty:
            continue
        z_line = 5 if key == 'spxlstm' else 3
        ax.plot(sub['train_s'].to_numpy(), sub[metric_col].to_numpy(), color=color, lw=lw, ls=ls, alpha=0.95, zorder=z_line)
        for _, row in sub.iterrows():
            h = int(row['pred_len'])
            mk, msize = next((m, s) for hh, m, s, _ in horizon_markers if hh == h)
            ax.plot(float(row['train_s']), float(row[metric_col]), marker=mk,
                    markersize=msize + (0.9 if key == 'spxlstm' else 0.0), markerfacecolor=color,
                    markeredgecolor='white', markeredgewidth=1.15, zorder=z_line + 2)
    m_handles = [Line2D([0], [0], color=c, lw=lw, ls=ls, marker='o', markersize=6.0, markeredgecolor='white', label=lbl)
                 for _, lbl, c, ls, lw, _, _, _ in model_styles]
    h_handles = [Line2D([0], [0], color='#475569', lw=0, marker=mk, markersize=6.6, markerfacecolor='#475569',
                        markeredgecolor='white', label=hlbl) for _, mk, _, hlbl in horizon_markers]
    leg_m = ax.legend(handles=m_handles, title='Mô hình', title_fontsize=8.6, fontsize=8.4, loc='lower right',
                      bbox_to_anchor=(0.985, 0.03), frameon=True, facecolor='white', edgecolor='#CBD5E1', ncol=2)
    leg_m.get_title().set_fontweight('bold')
    ax.add_artist(leg_m)
    leg_h = ax.legend(handles=h_handles, title='Chân trời dự báo (H)', title_fontsize=8.4, fontsize=8.2,
                      loc='lower right', bbox_to_anchor=(0.985, 0.225), frameon=True, facecolor='white',
                      edgecolor='#CBD5E1', ncol=2)
    leg_h.get_title().set_fontweight('bold')
    ax.set_title(title, fontsize=11.6, fontweight='bold', color='#0F172A', pad=10, loc='left')
    ax.set_xlabel('Thời gian trung bình (s)', fontsize=10.2, fontweight='bold', color='#1E293B')
    ax.set_ylabel(ylabel, fontsize=10.2, fontweight='bold', color='#1E293B')
    ax.grid(True, linestyle='--', alpha=0.3, lw=0.75, color='#94A3B8')


def plot_speed_charts(agg, out_dir):
    out = []
    for col, ylbl, title, stem in (
        ('mse', 'MSE (Z-score)', 'Biểu đồ tốc độ huấn luyện và Test MSE (Jena Climate)', 'coursework_speed_vs_mse'),
        ('mae', 'MAE (Z-score)', 'Biểu đồ tốc độ huấn luyện và Test MAE (Jena Climate)', 'coursework_speed_vs_mae'),
    ):
        fig, ax = plt.subplots(figsize=(8.0, 5.2), facecolor='white')
        draw_speed_panel(ax, agg, col, ylbl, title)
        out.extend(save_fig(fig, out_dir, stem))
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.4, 5.3), facecolor='white')
    fig.subplots_adjust(wspace=0.22)
    draw_speed_panel(ax_l, agg, 'mse', 'MSE (Z-score)', '(a) Tốc độ huấn luyện và Test MSE (Jena Climate)')
    draw_speed_panel(ax_r, agg, 'mae', 'MAE (Z-score)', '(b) Tốc độ huấn luyện và Test MAE (Jena Climate)')
    out.extend(save_fig(fig, out_dir, 'coursework_speed_vs_mse_mae_combined'))
    return out


def draw_card(ax, x, y, w, h, fc='#F0F7FF', rad=0.8, zorder=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rad}', facecolor=fc,
                       edgecolor='none', linewidth=0.0, zorder=zorder)
    ax.add_patch(p)


def lookup_row(agg, model, h):
    sub = agg[(agg['model'] == model) & (agg['pred_len'] == h)]
    return sub.iloc[0] if not sub.empty else None


def plot_metric_tables(agg, out_dir):
    fig = plt.figure(figsize=(14.5, 8.2), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], facecolor='white')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(1.8, 53.2, 'Chỉ số đánh giá trên tập Test (Test MSE & Test MAE — Jena Climate)',
            fontsize=15.5, fontweight='bold', color='#0F2942', ha='left', va='center')
    ys_top = (39.4, 35.5, 31.6, 27.7)
    hs = (96, 192, 336, 720)
    for x_off, col, ttl in ((0.0, 'mse', 'Test MSE (Z-score, ↓)'), (49.6, 'mae', 'Test MAE (Z-score, ↓)')):
        draw_card(ax, 1.8 + x_off, 26.6, 46.8, 23.8, fc='#F2F8FD', rad=0.9)
        ax.text(3.2 + x_off, 48.1, ttl, fontsize=11.5, fontweight='bold', color='#0F2942', ha='left', va='center')
        draw_card(ax, 2.8 + x_off, 43.3, 44.8, 3.0, fc='#E1F0FC', rad=0.5, zorder=2)
        xs = (19.5 + x_off, 26.3 + x_off, 33.1 + x_off, 39.8 + x_off, 45.2 + x_off)
        for txt, hx, ha in (('Chân trời:', 3.8 + x_off, 'left'), ('H=96', xs[0], 'center'), ('H=192', xs[1], 'center'),
                            ('H=336', xs[2], 'center'), ('H=720', xs[3], 'center'), ('TB', xs[4], 'center')):
            ax.text(hx, 44.8, txt, fontsize=8.6, fontweight='bold', color='#1E293B', ha=ha, va='center', zorder=3)
        for (key, mname, _, _, _, mcol, rbg, _), ry in zip(model_styles, ys_top):
            draw_card(ax, 2.8 + x_off, ry, 44.8, 3.3, fc=rbg, rad=0.5, zorder=2)
            ax.text(3.8 + x_off, ry + 1.65, mname, fontsize=8.8, fontweight='bold', color=mcol, ha='left', va='center', zorder=3)
            vals = [float(lookup_row(agg, key, h)[col]) for h in hs if lookup_row(agg, key, h) is not None]
            strs = [f'{v:.4f}' for v in vals] + ([f'{np.mean(vals):.4f}'] if vals else [])
            fw = 'bold' if key == 'spxlstm' else 'normal'
            for vx, vstr in zip(xs, strs):
                ax.text(vx, ry + 1.65, vstr, fontsize=8.9, fontweight=fw, color='#0F172A', ha='center', va='center', zorder=3)
    tx0, tx1, ty_top = 1.8, 98.2, 23.6
    ax.text(tx0, ty_top + 1.2, 'Bảng chuẩn IEEE (Mean ± Std qua 3 seeds: dòng trên MSE, dòng dưới MAE)',
            fontsize=10.0, fontweight='bold', color='#0F2942', ha='left', va='center')
    ax.plot([tx0, tx1], [ty_top, ty_top], color='#111827', lw=1.35)
    ax.plot([tx0, tx1], [ty_top - 2.4, ty_top - 2.4], color='#111827', lw=0.9)
    cols = (('Mô hình', tx0 + 1.0, 'left'), ('H = 96 (MSE / MAE)', 33.0, 'center'), ('H = 192 (MSE / MAE)', 52.5, 'center'),
            ('H = 336 (MSE / MAE)', 72.0, 'center'), ('H = 720 (MSE / MAE)', 90.0, 'center'))
    for lbl, cx, ha in cols:
        ax.text(cx, ty_top - 1.2, lbl, fontsize=9.4, fontweight='bold', color='#111827', ha=ha, va='center')
    for idx, (key, mname, _, _, _, _, _, _) in enumerate(model_styles):
        ry = ty_top - 4.7 - idx * 4.7
        fw = 'bold' if key == 'spxlstm' else 'normal'
        tc = '#003B5C' if key == 'spxlstm' else '#111827'
        ax.text(tx0 + 1.0, ry, mname, fontsize=9.4, fontweight=fw, color=tc, ha='left', va='center')
        for (_, cx, _), h in zip(cols[1:], hs):
            r = lookup_row(agg, key, h)
            if r is not None:
                ax.text(cx, ry + 0.85, f"MSE: {r['mse']:.4f} ± {r['mse_std']:.4f}",
                        fontsize=8.7, fontweight=fw, color=tc, ha='center', va='center')
                ax.text(cx, ry - 0.85, f"MAE: {r['mae']:.4f} ± {r['mae_std']:.4f}",
                        fontsize=8.7, fontweight=fw, color=tc, ha='center', va='center')
        if idx < 3:
            ax.plot([tx0, tx1], [ry - 2.35, ry - 2.35], color='#CBD5E1', lw=0.65)
    ax.plot([tx0, tx1], [ty_top - 21.2, ty_top - 21.2], color='#111827', lw=1.35)
    return save_fig(fig, out_dir, 'coursework_test_metrics_tables')


def plot_time_params_tables(agg, out_dir):
    fig = plt.figure(figsize=(14.5, 6.2), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], facecolor='white')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(1.8, 39.5, 'Thời gian huấn luyện (s) & Số lượng tham số (Jena Climate)',
            fontsize=15.5, fontweight='bold', color='#0F2942', ha='left', va='center')
    ys = (26.2, 22.3, 18.4, 14.5)
    hs = (96, 192, 336, 720)
    for x_off, col, fmt, ttl in ((0.0, 'train_s', '{:.2f}', 'Thời gian huấn luyện (giây)'),
                                 (49.6, 'params', '{:,.0f}', 'Số lượng tham số mô hình')):
        draw_card(ax, 1.8 + x_off, 13.4, 46.8, 23.6, fc='#F2F8FD', rad=0.9)
        ax.text(3.2 + x_off, 34.8, ttl, fontsize=11.5, fontweight='bold', color='#0F2942', ha='left', va='center')
        draw_card(ax, 2.8 + x_off, 30.1, 44.8, 3.0, fc='#E1F0FC', rad=0.5, zorder=2)
        xs = (20.5 + x_off, 28.5 + x_off, 36.5 + x_off, 44.0 + x_off)
        for txt, hx, ha in (('Chân trời:', 3.8 + x_off, 'left'), ('H = 96', xs[0], 'center'), ('H = 192', xs[1], 'center'),
                            ('H = 336', xs[2], 'center'), ('H = 720', xs[3], 'center')):
            ax.text(hx, 31.6, txt, fontsize=8.6, fontweight='bold', color='#1E293B', ha=ha, va='center', zorder=3)
        for (key, mname, _, _, _, mcol, rbg, _), ry in zip(model_styles, ys):
            draw_card(ax, 2.8 + x_off, ry, 44.8, 3.3, fc=rbg, rad=0.5, zorder=2)
            ax.text(3.8 + x_off, ry + 1.65, mname, fontsize=8.9, fontweight='bold', color=mcol, ha='left', va='center', zorder=3)
            fw = 'bold' if key == 'spxlstm' else 'normal'
            for vx, h in zip(xs, hs):
                r = lookup_row(agg, key, h)
                if r is not None:
                    ax.text(vx, ry + 1.65, fmt.format(float(r[col])), fontsize=8.9, fontweight=fw,
                            color='#0F172A', ha='center', va='center', zorder=3)
    draw_card(ax, 1.8, 1.0, 96.4, 10.8, fc='#F2F8FD', rad=0.8)
    for idx, (key, mname, _, _, _, mcol, rbg, mech) in enumerate(model_styles):
        rx = 2.6 + (idx % 2) * 47.8
        ry = 6.6 if idx < 2 else 2.2
        draw_card(ax, rx, ry, 47.0, 3.6, fc=rbg, rad=0.5, zorder=2)
        ax.text(rx + 1.0, ry + 1.8, f'{mname}:', fontsize=8.8, fontweight='bold', color=mcol, ha='left', va='center', zorder=3)
        ax.text(rx + 18.8, ry + 1.8, mech, fontsize=8.6, fontweight='bold' if key == 'spxlstm' else 'normal',
                color='#1E293B', ha='left', va='center', zorder=3)
    return save_fig(fig, out_dir, 'coursework_time_params_tables')


def flat_box(ax, x, y, w, h, label, proposed=False, dashed=False, fontsize=9.2, zorder=3):
    fc = '#EEF6FB' if proposed else '#FFFFFF'
    ec = '#0072B2' if proposed else '#374151'
    tc = '#003B5C' if proposed else '#111827'
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.45', facecolor=fc, edgecolor=ec,
                       linewidth=1.65 if proposed else 1.1, linestyle='--' if dashed else '-', zorder=zorder)
    ax.add_patch(p)
    if label:
        ax.text(x + w / 2.0, y + h / 2.0, label, ha='center', va='center', fontsize=fontsize, fontweight='bold',
                color=tc, linespacing=1.2, zorder=zorder + 1)


def op_node(ax, cx, cy, symbol, r=1.0, is_gate=False, zorder=6):
    fc = '#FFF8E7' if is_gate else 'white'
    ec = '#B45309' if is_gate else '#111827'
    ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=zorder))
    ax.text(cx, cy + 0.02, symbol, ha='center', va='center', fontsize=10.8, fontweight='bold', color=ec, zorder=zorder + 1)


def draw_arrow(ax, p1, p2, ls='-'):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=10.0, color='#4B5563',
                                 linewidth=1.2, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))


def draw_ortho(ax, pts, ls='-'):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color='#4B5563', linewidth=1.2,
                linestyle=ls, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    draw_arrow(ax, pts[-2], pts[-1], ls=ls)


def draw_mini_series(ax, x, y, w, h, title, past, y_true=None, y_pred=None):
    flat_box(ax, x, y, w, h, '')
    ax.text(x + w / 2, y + h - 0.95, title, ha='center', va='center', fontsize=8.6, fontweight='bold', color='#111827', zorder=4)
    x0, x1, y0, y1 = x + 0.6, x + w - 0.6, y + 0.45, y + h - 1.95
    arrs = [past] + ([y_true] if y_true is not None else []) + ([y_pred] if y_pred is not None else [])
    all_v = np.concatenate(arrs)
    vmin, span = float(all_v.min()), max(float(all_v.max() - all_v.min()), 1e-6)
    scale = lambda a: y0 + 0.08 * (y1 - y0) + ((a - vmin) / span) * 0.84 * (y1 - y0)
    if y_true is None:
        ax.plot(np.linspace(x0, x1, len(past)), scale(past), color='#1874B2', lw=1.0, zorder=4.3)
        return
    xm = x0 + 0.36 * (x1 - x0)
    ax.plot(np.linspace(x0, xm, len(past)), scale(past), color='#1874B2', lw=0.95, zorder=4.2)
    ax.plot([xm, xm], [y0, y1], color='#64748B', lw=0.8, ls=':', zorder=4.1)
    xf = np.linspace(xm, x1, len(y_true))
    ax.plot(xf, scale(y_true), color='#94A3B8', lw=0.85, alpha=0.9, zorder=4.2)
    ax.plot(xf, scale(y_pred), color='#D55E00', lw=1.35, zorder=4.6)


def plot_architecture_diagrams(infer_npz, out_dir):
    if infer_npz is not None and Path(infer_npz).exists():
        raw = np.load(infer_npz, allow_pickle=True)
        past = raw['x_lookback'][-48:]
        y_true = raw['y_true']
        y_xlstm = raw['y_pred_xlstm']
        y_sp = raw['y_pred_spxlstm']
    else:
        t = np.linspace(0, 4 * np.pi, 96)
        past = np.sin(t[:48])
        y_true = np.sin(t[48:])
        y_xlstm = y_true * 0.85
        y_sp = y_true * 0.96
    fig = plt.figure(figsize=(13.8, 5.1), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], facecolor='white')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36.2)
    ax.set_aspect('equal')
    ax.axis('off')
    c = grid_cols
    yb1, bh = 22.4, 5.4
    ym1, bus1 = yb1 + bh / 2.0, yb1 + bh + 2.1
    ax.text(1.0, 31.8, '(a) xLSTM [1:1]', fontsize=10.8, fontweight='bold', color='#111827', ha='left', va='center')
    draw_mini_series(ax, c['in'][0], yb1, c['in'][1], bh, r'Đầu vào $X$', past)
    for k, lbl in (('norm', 'RevIN Norm'), ('tok', 'Linear'), ('core', 'xLSTM [1:1]'), ('read', r'Bước cuối $h_L$'),
                   ('proj', 'Horizon Proj'), ('denorm', 'RevIN Denorm')):
        flat_box(ax, c[k][0], yb1, c[k][1], bh, lbl)
    draw_mini_series(ax, c['out'][0], yb1, c['out'][1], bh, r'Dự báo $\hat{Y}$', past, y_true, y_xlstm)
    order = ('in', 'norm', 'tok', 'core', 'read', 'proj', 'denorm', 'out')
    for a, b in zip(order[:-1], order[1:]):
        draw_arrow(ax, (c[a][0] + c[a][1], ym1), (c[b][0], ym1))
    nx, dx = c['norm'][0] + c['norm'][1] / 2, c['denorm'][0] + c['denorm'][1] / 2
    draw_ortho(ax, [(nx, yb1 + bh), (nx, bus1), (dx, bus1), (dx, yb1 + bh)], ls='--')
    ax.text((nx + dx) / 2, bus1 + 0.25, r'$\mu_x,\, \sigma_x$', fontsize=8.6, color='#111827', ha='center', va='bottom')
    yb2 = 9.0
    ym2, bus2 = yb2 + bh / 2.0, yb2 + bh + 2.1
    ax.text(1.0, 18.4, '(b) SpecPatch-xLSTM (Ours)', fontsize=10.8, fontweight='bold', color='#003B5C', ha='left', va='center')
    draw_mini_series(ax, c['in'][0], yb2, c['in'][1], bh, r'Đầu vào $X$', past)
    for k, lbl, prop in (('norm', 'RevIN Norm', False), ('tok', 'Patch Tokenizer', True), ('core', 'xLSTM [1:1]', False),
                         ('read', 'AttnPool', True), ('proj', 'Horizon Proj', False), ('denorm', 'Hồi quy\nCân bằng', True)):
        flat_box(ax, c[k][0], yb2, c[k][1], bh, lbl, proposed=prop)
    draw_mini_series(ax, c['out'][0], yb2, c['out'][1], bh, r'Dự báo $\hat{Y}$', past, y_true, y_sp)
    plus_x = 63.5
    op_node(ax, plus_x, ym2, '+', r=0.95)
    for a, b in (('in', 'norm'), ('norm', 'tok'), ('tok', 'core'), ('core', 'read'), ('denorm', 'out')):
        draw_arrow(ax, (c[a][0] + c[a][1], ym2), (c[b][0], ym2))
    draw_arrow(ax, (c['read'][0] + c['read'][1], ym2), (plus_x - 0.95, ym2))
    draw_arrow(ax, (plus_x + 0.95, ym2), (c['proj'][0], ym2))
    yl, lh = 1.4, 4.6
    ylm = yl + lh / 2.0
    flat_box(ax, 24.2, yl, 13.0, lh, 'rFFT & Neo biên', proposed=True)
    op_node(ax, 43.5, ylm, r'$\sigma$', r=1.0, is_gate=True)
    flat_box(ax, 51.4, yl, 10.2, lh, r'Lịch $Y_{\mathrm{mark}}$', proposed=True, dashed=True)
    flat_box(ax, 65.4, yl, 9.8, lh, 'Chrono-Phase\nFiLM', proposed=True)
    draw_ortho(ax, [(nx, yb2), (nx, ylm), (24.2, ylm)])
    draw_arrow(ax, (37.2, ylm), (42.5, ylm))
    draw_arrow(ax, (43.5, yb2), (43.5, ylm + 1.0), ls='--')
    draw_ortho(ax, [(44.5, ylm), (48.8, ylm), (48.8, 7.4), (plus_x, 7.4), (plus_x, ym2 - 0.95)])
    draw_arrow(ax, (61.6, ylm), (65.4, ylm))
    px = c['proj'][0] + c['proj'][1] / 2
    draw_arrow(ax, (px, yb2), (px, yl + lh))
    draw_ortho(ax, [(75.2, ylm), (dx, ylm), (dx, yb2)])
    draw_ortho(ax, [(nx, yb2 + bh), (nx, bus2), (dx, bus2), (dx, yb2 + bh)], ls='--')
    ax.text((nx + dx) / 2, bus2 + 0.25, r'$\mu_x,\, \sigma_x,\, x_L,\, \bar{x}_{24}$',
            fontsize=8.6, color='#111827', ha='center', va='bottom')
    return save_fig(fig, out_dir, 'compare_xlstm_vs_spxlstm', exts=('png', 'pdf', 'svg'))


def load_seed_histories(runs_dir, seed=0):
    base = Path(runs_dir)
    histories = {}
    for key, _, _, _, _, _, _, _ in model_styles:
        model_hist = {}
        for h, _, _, _, _ in history_horizons:
            path = base / f'{key}_H{h}_seed{int(seed)}.json'
            if path.exists():
                rec = json.loads(path.read_text(encoding='utf-8'))
                if rec.get('history'):
                    model_hist[h] = rec
        if model_hist:
            histories[key] = model_hist
    return histories


def draw_history_panel(ax, model_hist, title, ylim, show_legend=True, compact=False, show_xlabel=True, show_ylabel=True):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    handles = []
    for h, hlbl, color, mk, ls in history_horizons:
        rec = model_hist.get(h)
        if not rec:
            continue
        hist = rec['history']
        eps = [int(r['epoch']) for r in hist]
        vals = [float(r['val_mse']) for r in hist]
        best_ep = int(rec.get('best_epoch', eps[int(np.argmin(vals))]))
        best_v = float(rec.get('best_val_mse', min(vals)))
        early = len(eps) < 10
        ax.plot(eps, vals, color=color, lw=2.0 if not compact else 1.75, ls=ls, marker=mk,
                markersize=5.6 if not compact else 4.8, markerfacecolor=color, markeredgecolor='white',
                markeredgewidth=0.9, zorder=4)
        ax.plot(best_ep, best_v, marker='*', markersize=13.0 if not compact else 11.0,
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.0, zorder=7)
        if early:
            ax.plot(eps[-1], vals[-1], marker='X', markersize=7.2 if not compact else 6.0,
                    markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.3, zorder=6)
        ha = 'right' if best_ep >= 9 else ('left' if best_ep <= 2 else 'center')
        dx = -0.12 if best_ep >= 9 else (0.12 if best_ep <= 2 else 0.0)
        dy = 0.0115 if not compact else 0.0125
        tag = f'ep {best_ep}: {best_v:.4f}' + (f' (ES@{eps[-1]})' if early else '')
        ax.text(best_ep + dx, best_v + dy, tag, fontsize=8.0 if not compact else 7.3, fontweight='bold',
                color=color, ha=ha, va='bottom', zorder=8,
                bbox={'boxstyle': 'round,pad=0.14', 'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85})
        lbl = f'{hlbl}  (best ep {best_ep}: {best_v:.4f})' + (f'  [dừng sớm ep {eps[-1]}]' if early else '')
        handles.append(Line2D([0], [0], color=color, lw=2.0, ls=ls, marker=mk, markersize=5.6,
                              markerfacecolor=color, markeredgecolor='white', label=lbl))
    ax.set_xlim(0.55, 10.45)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(1, 11))
    if show_xlabel:
        ax.set_xlabel('Số epoch', fontsize=10.0 if not compact else 9.5, fontweight='bold', color='#1E293B')
    if show_ylabel:
        ax.set_ylabel('Val MSE (Z-score)', fontsize=10.0 if not compact else 9.5, fontweight='bold', color='#1E293B')
    ax.grid(True, linestyle='--', alpha=0.3, lw=0.75, color='#94A3B8')
    if show_legend and handles:
        marker_handles = [
            Line2D([0], [0], color='none', marker='*', markersize=10.0, markerfacecolor='#334155',
                   markeredgecolor='white', label='Điểm chọn best.pt (Val MSE min)'),
            Line2D([0], [0], color='none', marker='X', markersize=6.8, markerfacecolor='white',
                   markeredgecolor='#334155', markeredgewidth=1.2, label='Dừng sớm (Early Stopping, patience=3)'),
        ]
        ax.legend(handles=handles + marker_handles, loc='lower center', bbox_to_anchor=(0.5, 1.02),
                  ncol=2, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.1, columnspacing=1.2)
        ax.set_title(title, fontsize=11.6, fontweight='bold', color='#0F172A', pad=58, loc='left')
    else:
        ax.set_title(title, fontsize=10.8, fontweight='bold', color='#0F172A', pad=8, loc='left')


def plot_training_histories(runs_dir, out_dir, seed=0):
    histories = load_seed_histories(runs_dir, seed=seed)
    if not histories:
        return []
    all_vals = [float(r['val_mse']) for mh in histories.values() for rec in mh.values() for r in rec['history']]
    y_lo = max(0.0, min(all_vals) - 0.03)
    y_hi = max(all_vals) + 0.045
    ylim = (round(y_lo, 3), round(y_hi, 3))
    saved = []
    for key, label, _, _, _, _, _, _ in model_styles:
        if key not in histories:
            continue
        fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor='white')
        title = f'Lịch sử huấn luyện {label} (Seed {int(seed)}, Jena Climate)'
        draw_history_panel(ax, histories[key], title, ylim, show_legend=True, compact=False)
        saved.extend(save_fig(fig, out_dir, f'coursework_train_history_{key}_seed{int(seed)}'))
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), facecolor='white', sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.16, wspace=0.08, top=0.87)
    tags = ('(a)', '(b)', '(c)', '(d)')
    for idx, (ax, tag, (key, label, _, _, _, _, _, _)) in enumerate(zip(axes.flat, tags, model_styles)):
        if key in histories:
            draw_history_panel(ax, histories[key], f'{tag} {label}', ylim, show_legend=False, compact=True,
                               show_xlabel=idx >= 2, show_ylabel=idx % 2 == 0)
        else:
            ax.axis('off')
    fig.suptitle(f'Lịch sử huấn luyện (Số epoch vs Val MSE) của 4 mô hình — Seed {int(seed)} (Jena Climate)',
                 fontsize=13.5, fontweight='bold', color='#0F172A', y=0.975)
    top_handles = [Line2D([0], [0], color=c, lw=2.0, ls=ls, marker=mk, markersize=6.0, markerfacecolor=c,
                          markeredgecolor='white', label=hlbl) for _, hlbl, c, mk, ls in history_horizons]
    top_handles.extend([
        Line2D([0], [0], color='none', marker='*', markersize=10.5, markerfacecolor='#334155',
               markeredgecolor='white', label='best.pt (Val MSE min)'),
        Line2D([0], [0], color='none', marker='X', markersize=6.8, markerfacecolor='white',
               markeredgecolor='#334155', markeredgewidth=1.2, label='Early Stop (ES)'),
    ])
    fig.legend(handles=top_handles, loc='upper center', bbox_to_anchor=(0.5, 0.935), ncol=6,
               frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.8)
    saved.extend(save_fig(fig, out_dir, f'coursework_train_history_4models_seed{int(seed)}_combined'))
    return saved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Generate coursework charts, tables, and architecture diagrams')
    parser.add_argument('--runs-csv', default=str(project_root / 'results' / 'benchmark_runs.csv'))
    parser.add_argument('--runs-dir', default=str(project_root / 'results' / 'runs'))
    parser.add_argument('--infer-npz', default=str(project_root / 'results' / 'real_jena_infer_showcase.npz'))
    parser.add_argument('--output-dir', default=str(project_root / 'docs' / 'figures'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--which', default='all', choices=('all', 'speed', 'tables', 'diagrams', 'history'))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_mpl()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    if args.which in ('all', 'speed', 'tables'):
        agg = load_agg(args.runs_csv)
        if args.which in ('all', 'speed'):
            saved.extend(plot_speed_charts(agg, out_dir))
        if args.which in ('all', 'tables'):
            saved.extend(plot_metric_tables(agg, out_dir))
            saved.extend(plot_time_params_tables(agg, out_dir))
    if args.which in ('all', 'diagrams'):
        saved.extend(plot_architecture_diagrams(args.infer_npz, out_dir))
    if args.which in ('all', 'history'):
        saved.extend(plot_training_histories(args.runs_dir, out_dir, seed=args.seed))
    for p in saved:
        print(f'saved {p}')
    return saved


if __name__ == '__main__':
    main()
