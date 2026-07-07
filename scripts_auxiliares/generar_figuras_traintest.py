# -*- coding: utf-8 -*-
"""
Figuras Capítulo 4 — Comparativa Train vs Test y criterios de éxito.
Figuras producidas:
  fig_traintest_comparativa.png   — métricas clave train/test × alpha
  fig_criterios_exito.png         — dashboard pass/fail criterios de éxito
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')
OUT = 'scripts_auxiliares'

# ── Paleta ──────────────────────────────────────────────
AZUL_T  = '#1a4f7a'   # train α=0
AZUL_L  = '#5b9ecf'   # train α=0.05 (más claro)
NARJ_T  = '#c0392b'   # test α=0
NARJ_L  = '#e8836f'   # test α=0.05 (más claro)
VERDE   = '#27ae60'
ROJO    = '#c0392b'
AMBAR   = '#e67e22'
GRIS    = '#7f8c8d'
FONDO   = '#f7f7f7'

# ── Datos exactos de las tablas del TFM ─────────────────
data = {
    'Train α=0.00': dict(pnl=209.17, std=229.22, cvar=+0.330, score=209.50,
                         rent_n=111, rent_tot=116, r_sp=1.268, r_ba=0.996, fills=2680),
    'Train α=0.05': dict(pnl=234.73, std=238.75, cvar=+0.597, score=235.32,
                         rent_n=112, rent_tot=116, r_sp=1.061, r_ba=0.993, fills=2502),
    'Test α=0.00':  dict(pnl=155.37, std=260.88, cvar=-16.74,  score=138.63,
                         rent_n=26,  rent_tot=30,  r_sp=1.209, r_ba=0.993, fills=1970),
    'Test α=0.05':  dict(pnl=174.28, std=285.16, cvar=-11.41,  score=162.87,
                         rent_n=26,  rent_tot=30,  r_sp=1.038, r_ba=0.990, fills=1888),
}
labels = list(data.keys())
colors = [AZUL_T, AZUL_L, NARJ_T, NARJ_L]
hatches = ['', '///', '', '///']

rent_pct = {k: v['rent_n']/v['rent_tot']*100 for k, v in data.items()}

# ═══════════════════════════════════════════════════════
# FIGURA 1 — Comparativa de métricas
# ═══════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 10), facecolor=FONDO)
fig.suptitle('Comparativa Train vs Test — métricas principales\n'
             'γ=1.5  η=0.05  δ_min=0.02  p_min=0.005  Q_MAX=200',
             fontsize=13, fontweight='bold', y=0.98)

gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

x = np.arange(4)
W = 0.55

def bar_panel(ax, vals, title, ylabel, fmt='{:.1f}', threshold=None,
              threshold_label='', yref=None, highlight_negative=False):
    ax.set_facecolor(FONDO)
    bars = ax.bar(x, vals, width=W, color=colors, edgecolor='white',
                  linewidth=1.4, zorder=3)
    for b, h, v in zip(bars, hatches, vals):
        b.set_hatch(h)
        color = 'white' if abs(v) > max(abs(np.array(vals)))*0.5 else 'black'
        if highlight_negative and v < 0:
            b.set_color('#c0392b')
            b.set_alpha(0.9)
        ax.text(b.get_x() + b.get_width()/2,
                v + (max(abs(np.array(vals)))*0.025 if v >= 0 else -max(abs(np.array(vals)))*0.06),
                fmt.format(v), ha='center', va='bottom' if v >= 0 else 'top',
                fontsize=8.5, fontweight='bold', color='#222')
    if threshold is not None:
        ax.axhline(threshold, color='gold', lw=2, linestyle='--', zorder=5)
        ax.text(3.5, threshold + max(abs(np.array(vals)))*0.02,
                threshold_label, fontsize=7.5, color='#8B6914', ha='right')
    if yref is not None:
        ax.axhline(yref, color=GRIS, lw=1, linestyle=':', alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(['Train\nα=0', 'Train\nα=0.05', 'Test\nα=0', 'Test\nα=0.05'],
                        fontsize=8)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    # Separador train/test
    ax.axvline(1.5, color=GRIS, lw=1.5, linestyle='-', alpha=0.4)
    ax.text(0.5, ax.get_ylim()[1]*0.97 if ax.get_ylim()[1] > 0 else ax.get_ylim()[0]*0.97,
            'TRAIN', ha='center', fontsize=7.5, color=AZUL_T, alpha=0.7)
    ax.text(2.5, ax.get_ylim()[1]*0.97 if ax.get_ylim()[1] > 0 else ax.get_ylim()[0]*0.97,
            'TEST', ha='center', fontsize=7.5, color=NARJ_T, alpha=0.7)

# --- PnL medio ---
ax1 = fig.add_subplot(gs[0, 0])
pnls = [data[k]['pnl'] for k in labels]
bar_panel(ax1, pnls, 'PnL medio (USDC/mercado)', 'USDC', fmt='{:+.1f}',
          threshold=0, threshold_label='umbral 0')
ax1.set_ylim(-20, 280)

# --- Score ---
ax2 = fig.add_subplot(gs[0, 1])
scores = [data[k]['score'] for k in labels]
bar_panel(ax2, scores, 'Score = PnL + CVaR₁₀%\n(métrica principal)', 'USDC',
          fmt='{:+.1f}', threshold=0, threshold_label='criterio: Score>0')
ax2.set_ylim(-30, 280)

# --- CVaR ---
ax3 = fig.add_subplot(gs[0, 2])
cvars = [data[k]['cvar'] for k in labels]
bar_panel(ax3, cvars, 'CVaR₁₀% (USDC)', 'USDC', fmt='{:+.2f}',
          threshold=0, threshold_label='positivo = sin pérdidas extremas',
          highlight_negative=True)
ax3.set_ylim(-22, 5)

# --- % mercados rentables ---
ax4 = fig.add_subplot(gs[1, 0])
rents = [rent_pct[k] for k in labels]
bar_panel(ax4, rents, '% Mercados rentables', '%', fmt='{:.1f}%',
          threshold=60, threshold_label='criterio: >60%')
ax4.set_ylim(0, 115)
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}%'))

# --- r_spread ---
ax5 = fig.add_subplot(gs[1, 1])
rsps = [data[k]['r_sp'] for k in labels]
bar_panel(ax5, rsps, 'r_spread = PnL_spread / PnL_total\n(>1 = inventario negativo)',
          'ratio', fmt='{:.3f}',
          threshold=0.70, threshold_label='criterio: >0.70',
          yref=1.0)
ax5.set_ylim(0, 1.5)

# --- Fills/mercado ---
ax6 = fig.add_subplot(gs[1, 2])
fills = [data[k]['fills'] for k in labels]
bar_panel(ax6, fills, 'Fills / mercado', 'trades', fmt='{:.0f}')
ax6.set_ylim(0, 3200)

# Leyenda global
patches = [
    mpatches.Patch(facecolor=AZUL_T, label='Train α=0.00'),
    mpatches.Patch(facecolor=AZUL_L, hatch='///', label='Train α=0.05', edgecolor='white'),
    mpatches.Patch(facecolor=NARJ_T, label='Test α=0.00'),
    mpatches.Patch(facecolor=NARJ_L, hatch='///', label='Test α=0.05', edgecolor='white'),
]
fig.legend(handles=patches, loc='lower center', ncol=4, fontsize=9.5,
           framealpha=0.9, bbox_to_anchor=(0.5, 0.01))

plt.savefig(os.path.join(OUT, 'fig_traintest_comparativa.png'),
            dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_traintest_comparativa.png')

# ═══════════════════════════════════════════════════════
# FIGURA 2 — Dashboard criterios de éxito
# ═══════════════════════════════════════════════════════

# ── Calcular valores para cada criterio ──────────────────
# Criterio 1: Score > 0
c1 = {k: data[k]['score'] for k in labels}

# Criterio 2: % rentables > 60%
c2 = {k: rent_pct[k] for k in labels}

# Criterio 3a: r_spread > 70% (como porcentaje, i.e. ratio > 0.70)
c3a = {k: data[k]['r_sp'] for k in labels}
# Criterio 3b: r_BA ≈ 1 (usamos desviación absoluta de 1)
c3b = {k: data[k]['r_ba'] for k in labels}

# Criterio 4: degradación train→test del Score < 30%
deg_score_a0  = (data['Train α=0.00']['score'] - data['Test α=0.00']['score']) / data['Train α=0.00']['score'] * 100
deg_score_a05 = (data['Train α=0.05']['score'] - data['Test α=0.05']['score']) / data['Train α=0.05']['score'] * 100
deg_pnl_a0    = (data['Train α=0.00']['pnl']   - data['Test α=0.00']['pnl'])   / data['Train α=0.00']['pnl']   * 100
deg_pnl_a05   = (data['Train α=0.05']['pnl']   - data['Test α=0.05']['pnl'])   / data['Train α=0.05']['pnl']   * 100

# ── Figura ───────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=FONDO)
fig.suptitle('Dashboard de criterios de éxito\nAnálisis de market making algorítmico en Polymarket',
             fontsize=13, fontweight='bold', y=0.99)

def status_color(passed): return VERDE if passed else ROJO
def status_icon(passed): return '✓' if passed else '✗'

# ═══ CRITERIO 1: Score > 0 ═══════════════════════════════
ax = axes[0, 0]
ax.set_facecolor(FONDO)
score_vals = [c1[k] for k in labels]
passed1 = [v > 0 for v in score_vals]
bar_colors = [status_color(p) for p in passed1]
bars = ax.bar(x, score_vals, width=W, color=bar_colors, alpha=0.82,
              edgecolor='white', linewidth=1.5, zorder=3)
for b, v, p in zip(bars, score_vals, passed1):
    ax.text(b.get_x()+b.get_width()/2, v + 5,
            f'{status_icon(p)}\n{v:+.1f}', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color=status_color(p))
ax.axhline(0, color='black', lw=2, linestyle='--', zorder=5)
ax.text(3.6, 8, 'umbral = 0', fontsize=8, color='#444', ha='right')
ax.set_xticks(x)
ax.set_xticklabels(['Train\nα=0', 'Train\nα=0.05', 'Test\nα=0', 'Test\nα=0.05'], fontsize=8.5)
ax.set_title('Criterio 1: Score > 0', fontsize=11, fontweight='bold')
ax.set_ylabel('Score (USDC)', fontsize=9)
ax.axvline(1.5, color=GRIS, lw=1.5, linestyle='-', alpha=0.35)
ax.set_ylim(-30, 300)
ax.grid(axis='y', alpha=0.25, linestyle='--')
# Badge resultado
all_pass = all(passed1)
badge = 'CUMPLIDO' if all_pass else 'PARCIAL'
badge_c = VERDE if all_pass else AMBAR
ax.text(0.98, 0.96, badge, transform=ax.transAxes, ha='right', va='top',
        fontsize=10, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.35', facecolor=badge_c, alpha=0.9))

# ═══ CRITERIO 2: % Rentables > 60% ═══════════════════════
ax = axes[0, 1]
ax.set_facecolor(FONDO)
rent_vals = [c2[k] for k in labels]
passed2 = [v > 60 for v in rent_vals]
bar_colors2 = [status_color(p) for p in passed2]
bars2 = ax.bar(x, rent_vals, width=W, color=bar_colors2, alpha=0.82,
               edgecolor='white', linewidth=1.5, zorder=3)
for b, v, p in zip(bars2, rent_vals, passed2):
    ax.text(b.get_x()+b.get_width()/2, v + 1,
            f'{status_icon(p)}\n{v:.1f}%', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color=status_color(p))
ax.axhline(60, color='gold', lw=2.5, linestyle='--', zorder=5)
ax.text(3.6, 62, 'umbral = 60%', fontsize=8, color='#8B6914', ha='right')
ax.set_xticks(x)
ax.set_xticklabels(['Train\nα=0', 'Train\nα=0.05', 'Test\nα=0', 'Test\nα=0.05'], fontsize=8.5)
ax.set_title('Criterio 2: Mercados rentables > 60%', fontsize=11, fontweight='bold')
ax.set_ylabel('% mercados con PnL > 0', fontsize=9)
ax.axvline(1.5, color=GRIS, lw=1.5, linestyle='-', alpha=0.35)
ax.set_ylim(0, 115)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}%'))
ax.grid(axis='y', alpha=0.25, linestyle='--')
all_pass2 = all(passed2)
ax.text(0.98, 0.96, 'CUMPLIDO' if all_pass2 else 'PARCIAL',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=10, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.35',
                  facecolor=VERDE if all_pass2 else AMBAR, alpha=0.9))

# ═══ CRITERIO 3: Market Making real (r_spread + r_BA) ════
ax = axes[1, 0]
ax.set_facecolor(FONDO)
# Mostrar r_spread como % (multiplicado x100) y r_BA en el mismo panel
rsp_vals = [c3a[k] * 100 for k in labels]
rba_vals = [c3b[k] for k in labels]
x_rsp = x - 0.22; x_rba = x + 0.22; W2 = 0.38

passed3a = [v > 70 for v in rsp_vals]
passed3b = [0.90 <= v <= 1.10 for v in rba_vals]

bars_a = ax.bar(x_rsp, rsp_vals, width=W2,
                color=[status_color(p) for p in passed3a], alpha=0.82,
                edgecolor='white', linewidth=1.2, label='r_spread (%)', zorder=3)
ax2b = ax.twinx()
bars_b = ax2b.bar(x_rba, rba_vals, width=W2,
                  color=[status_color(p) for p in passed3b], alpha=0.55,
                  edgecolor='white', linewidth=1.2, label='r_bid/ask', zorder=3)

for b, v, p in zip(bars_a, rsp_vals, passed3a):
    ax.text(b.get_x()+b.get_width()/2, v + 1.5,
            f'{status_icon(p)}\n{v:.0f}%', ha='center', va='bottom',
            fontsize=7.5, fontweight='bold', color=status_color(p))
for b, v, p in zip(bars_b, rba_vals, passed3b):
    ax2b.text(b.get_x()+b.get_width()/2, v + 0.005,
              f'{status_icon(p)}\n{v:.3f}', ha='center', va='bottom',
              fontsize=7.5, fontweight='bold', color=status_color(p))

ax.axhline(70, color='gold', lw=2, linestyle='--', zorder=5)
ax.text(-0.45, 73, 'criterio r_sp: >70%', fontsize=7.5, color='#8B6914')
ax2b.axhline(1.0, color=GRIS, lw=1.5, linestyle=':', alpha=0.7)

ax.set_xticks(x)
ax.set_xticklabels(['Train\nα=0', 'Train\nα=0.05', 'Test\nα=0', 'Test\nα=0.05'], fontsize=8.5)
ax.set_title('Criterio 3: Comportamiento de Market Making real\n'
             '(barras oscuras=r_spread, barras claras=r_bid/ask)', fontsize=10, fontweight='bold')
ax.set_ylabel('r_spread (% del PnL total)', fontsize=9)
ax2b.set_ylabel('r_bid/ask (ratio)', fontsize=9)
ax.set_ylim(0, 160); ax2b.set_ylim(0, 1.3)
ax.axvline(1.5, color=GRIS, lw=1.5, linestyle='-', alpha=0.35)
ax.grid(axis='y', alpha=0.25, linestyle='--')

all_pass3 = all(passed3a) and all(passed3b)
ax.text(0.98, 0.96, 'CUMPLIDO' if all_pass3 else 'PARCIAL',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=10, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.35',
                  facecolor=VERDE if all_pass3 else AMBAR, alpha=0.9))

# ═══ CRITERIO 4: Degradación Train→Test < 30% ═══════════
ax = axes[1, 1]
ax.set_facecolor(FONDO)

degs = {
    'Score\nα=0.00':  deg_score_a0,
    'Score\nα=0.05':  deg_score_a05,
    'PnL\nα=0.00':    deg_pnl_a0,
    'PnL\nα=0.05':    deg_pnl_a05,
}
deg_labels = list(degs.keys())
deg_vals   = list(degs.values())
deg_x = np.arange(len(deg_vals))
passed4 = [v < 30 for v in deg_vals]
deg_colors = [status_color(p) for p in passed4]

bars4 = ax.bar(deg_x, deg_vals, width=0.55, color=deg_colors, alpha=0.82,
               edgecolor='white', linewidth=1.5, zorder=3)
for b, v, p in zip(bars4, deg_vals, passed4):
    ax.text(b.get_x()+b.get_width()/2, v + 0.4,
            f'{status_icon(p)}\n{v:.1f}%', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color=status_color(p))

ax.axhline(30, color='gold', lw=2.5, linestyle='--', zorder=5)
ax.text(3.5, 30.8, 'umbral = 30%', fontsize=8.5, color='#8B6914', ha='right')

# Anotación explicativa para Score
ax.annotate('Score incluye CVaR:\nla caída refleja CVaR\nnegativo en test',
            xy=(0.5, deg_score_a0), xytext=(0.5, deg_score_a0 + 3.5),
            ha='center', fontsize=7, color=GRIS, style='italic',
            arrowprops=dict(arrowstyle='->', color=GRIS, lw=0.8))

ax.set_xticks(deg_x)
ax.set_xticklabels(deg_labels, fontsize=9)
ax.set_title('Criterio 4: Degradación Score train→test < 30%', fontsize=11, fontweight='bold')
ax.set_ylabel('Caída relativa (%)', fontsize=9)
ax.set_ylim(0, 45)
ax.grid(axis='y', alpha=0.25, linestyle='--')

all_pass4 = all(passed4)
badge4 = 'CUMPLIDO' if all_pass4 else ('PARCIAL' if any(passed4) else 'NO CUMPLIDO')
badge4_c = VERDE if all_pass4 else (AMBAR if any(passed4) else ROJO)
ax.text(0.98, 0.96, badge4, transform=ax.transAxes, ha='right', va='top',
        fontsize=10, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.35', facecolor=badge4_c, alpha=0.9))

# ── Barra de resumen inferior ─────────────────────────────
criterios = [
    ('C1\nScore>0',         all(passed1),   True),
    ('C2\n%Rent>60%',       all(passed2),   True),
    ('C3\nMM real',         all_pass3,      True),
    ('C4\nDegradación<30%', all(passed4),   False),
]
n_pass = sum(1 for _, p, _ in criterios if p)
# Texto resumen
from matplotlib.lines import Line2D
summary_text = (
    f'Resumen: {n_pass}/4 criterios cumplidos plenamente  |  '
    f'C1 ✓  C2 ✓  C3 ✓  C4 ✗ (Score cae {deg_score_a0:.1f}%–{deg_score_a05:.1f}%; '
    f'PnL cae {deg_pnl_a0:.1f}%–{deg_pnl_a05:.1f}%)'
)
fig.text(0.5, 0.01, summary_text, ha='center', va='bottom', fontsize=9.5,
         color='#333',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#eaf2ff', edgecolor='#aac4e0', alpha=0.95))

plt.tight_layout(rect=[0, 0.05, 1, 0.97])
plt.savefig(os.path.join(OUT, 'fig_criterios_exito.png'),
            dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_criterios_exito.png')
print('\nFIN.')
