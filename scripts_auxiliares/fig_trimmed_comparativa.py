# -*- coding: utf-8 -*-
"""
Figura: comparativa PnL y Score full vs trimmed (5% cada cola).
Valores verificados del análisis analisis_sin_outliers.py.
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os, warnings; warnings.filterwarnings('ignore')
os.chdir(r'C:\Users\nico\Desktop\TFM')

OUT_DIR = '05_Resultados/graficos'
os.makedirs(OUT_DIR, exist_ok=True)

# ── Paleta ───────────────────────────────────────────────────────────────────
C_TR_F = '#1a4f7a'   # train full  (azul oscuro)
C_TR_T = '#5b9ecf'   # train trim  (azul claro)
C_TE_F = '#c0392b'   # test full   (rojo)
C_TE_T = '#e8836f'   # test trim   (salmón)
VERDE  = '#27ae60'
ROJO   = '#c0392b'
AMBAR  = '#e67e22'
GRIS   = '#7f8c8d'
FONDO  = '#f7f7f7'

# ── Datos verificados ────────────────────────────────────────────────────────
# N_trim = N - 2*trim_each
# Train: 116 → trim 5/cola → N_trim=106
# Test:   30 → trim 1/cola → N_trim=28

datos = {
    'a0': {
        'Train Full': dict(pnl=+209.17, score=+209.50, cvar=+0.33,  N=116, label='Train\nFull'),
        'Train Trim': dict(pnl=+184.57, score=+186.31, cvar=+1.74,  N=106, label='Train\nTrim 5%'),
        'Test Full':  dict(pnl=+155.37, score=+138.63, cvar=-16.74, N=30,  label='Test\nFull'),
        'Test Trim':  dict(pnl=+129.20, score=+129.15, cvar=-0.05,  N=28,  label='Test\nTrim 5%'),
    },
    'a05': {
        'Train Full': dict(pnl=+234.72, score=+235.32, cvar=+0.60,  N=116, label='Train\nFull'),
        'Train Trim': dict(pnl=+211.41, score=+213.78, cvar=+2.38,  N=106, label='Train\nTrim 5%'),
        'Test Full':  dict(pnl=+174.28, score=+162.87, cvar=-11.41, N=30,  label='Test\nFull'),
        'Test Trim':  dict(pnl=+145.32, score=+145.28, cvar=-0.04,  N=28,  label='Test\nTrim 5%'),
    },
}

degrad = {
    'α=0  Full  PnL':   (209.17 - 155.37) / 209.17 * 100,   # 25.7 PASA
    'α=0  Trim  PnL':   (184.57 - 129.20) / 184.57 * 100,   # 30.0 límite PASA
    'α=0  Full  Score': (209.50 - 138.63) / 209.50 * 100,   # 33.8 FALLA
    'α=0  Trim  Score': (186.31 - 129.15) / 186.31 * 100,   # 30.7 FALLA
    'α=0.05 Full  PnL':   (234.72 - 174.28) / 234.72 * 100, # 25.8 PASA
    'α=0.05 Trim  PnL':   (211.41 - 145.32) / 211.41 * 100, # 31.3 FALLA
    'α=0.05 Full  Score': (235.32 - 162.87) / 235.32 * 100, # 30.8 FALLA
    'α=0.05 Trim  Score': (213.78 - 145.28) / 213.78 * 100, # 32.0 FALLA
}

# ── Figura ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12), facecolor=FONDO)
fig.suptitle(
    'Análisis de robustez: full vs trimmed (5% cada cola)\n'
    'γ=1.5  η=0.05  δ_min=0.02  p_min=0.005  Q_MAX=200  |  '
    'Trim train: elimina 5 mercados/cola (N=116→106)  |  Trim test: elimina 1 mercado/cola (N=30→28)',
    fontsize=11, fontweight='bold', y=0.99
)

gs = GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38,
              left=0.07, right=0.97, top=0.93, bottom=0.10)

KEYS  = ['Train Full', 'Train Trim', 'Test Full', 'Test Trim']
COLS  = [C_TR_F, C_TR_T, C_TE_F, C_TE_T]
HATCH = ['', '///', '', '///']
x     = np.arange(4)
W     = 0.60

def bar_panel(ax, vals, title, ylabel, fmt='{:+.1f}', ymax=None, ymin=0):
    ax.set_facecolor(FONDO)
    bars = ax.bar(x, vals, width=W, color=COLS, edgecolor='white',
                  linewidth=1.5, zorder=3)
    for b, h, v in zip(bars, HATCH, vals):
        b.set_hatch(h)
        yoff = max(abs(np.array(vals)))*0.025
        ax.text(b.get_x()+b.get_width()/2,
                v + (yoff if v >= 0 else -yoff*2.5),
                fmt.format(v), ha='center',
                va='bottom' if v >= 0 else 'top',
                fontsize=9, fontweight='bold', color='#222')
    # Línea cero
    ax.axhline(0, color='#555', lw=1, linestyle='-', zorder=4)
    # Separador train / test
    ax.axvline(1.5, color=GRIS, lw=1.5, linestyle='--', alpha=0.6, zorder=5)
    ax.text(0.75, ax.get_ylim()[1]*0.97 if ax.get_ylim()[1]>0 else 0,
            'TRAIN', ha='center', fontsize=8, color=C_TR_F, alpha=0.8, zorder=6)
    ax.text(2.75, ax.get_ylim()[1]*0.97 if ax.get_ylim()[1]>0 else 0,
            'TEST', ha='center', fontsize=8, color=C_TE_F, alpha=0.8, zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels([datos['a0'][k]['label'] for k in KEYS], fontsize=8.5)
    ax.set_title(title, fontsize=10.5, fontweight='bold', pad=6)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    if ymax: ax.set_ylim(ymin, ymax)

def add_degrad_arrow(ax, x1, x2, y1, y2, pct, passed):
    color = VERDE if passed else ROJO
    ymid  = max(y1, y2) + 25
    ax.annotate('', xy=(x2, y2+5), xytext=(x1, y1+5),
                arrowprops=dict(arrowstyle='->', color=color, lw=2.0))
    xmid = (x1+x2)/2
    ax.text(xmid, ymid, f'↓{pct:.1f}%', ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', color=color,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor=color, alpha=0.9))

# ── Fila 0: α=0.00 ──────────────────────────────────────────────────────────
for col_idx, (metric, title_lbl) in enumerate([('pnl','PnL medio (USDC/mercado)'),
                                               ('score','Score = PnL + CVaR₁₀%'),
                                               ('cvar','CVaR₁₀% (USDC)')]):
    ax = fig.add_subplot(gs[0, col_idx])
    vals = [datos['a0'][k][metric] for k in KEYS]
    ymin_v = min(vals) - max(abs(min(vals))*0.3, 15) if min(vals) < 0 else 0
    ymax_v = max(vals)*1.28
    bar_panel(ax, vals, f'{title_lbl}\n(α=0.00)', 'USDC',
              ymax=ymax_v, ymin=ymin_v)
    # Flechas de degradación: Full (0→2) y Trim (1→3)
    if metric in ('pnl','score'):
        d_full = (vals[0]-vals[2])/abs(vals[0])*100
        d_trim = (vals[1]-vals[3])/abs(vals[1])*100
        add_degrad_arrow(ax, 0, 2, vals[0], vals[2], d_full, d_full<30)
        add_degrad_arrow(ax, 1, 3, vals[1], vals[3], d_trim, d_trim<30)

# ── Fila 1: α=0.05 ──────────────────────────────────────────────────────────
for col_idx, (metric, title_lbl) in enumerate([('pnl','PnL medio (USDC/mercado)'),
                                               ('score','Score = PnL + CVaR₁₀%'),
                                               ('cvar','CVaR₁₀% (USDC)')]):
    ax = fig.add_subplot(gs[1, col_idx])
    vals = [datos['a05'][k][metric] for k in KEYS]
    ymin_v = min(vals) - max(abs(min(vals))*0.3, 15) if min(vals) < 0 else 0
    ymax_v = max(vals)*1.28
    bar_panel(ax, vals, f'{title_lbl}\n(α=0.05)', 'USDC',
              ymax=ymax_v, ymin=ymin_v)
    if metric in ('pnl','score'):
        d_full = (vals[0]-vals[2])/abs(vals[0])*100
        d_trim = (vals[1]-vals[3])/abs(vals[1])*100
        add_degrad_arrow(ax, 0, 2, vals[0], vals[2], d_full, d_full<30)
        add_degrad_arrow(ax, 1, 3, vals[1], vals[3], d_trim, d_trim<30)

# ── Leyenda ──────────────────────────────────────────────────────────────────
patches = [
    mpatches.Patch(facecolor=C_TR_F, label='Train Full  (N=116)'),
    mpatches.Patch(facecolor=C_TR_T, hatch='///', edgecolor='white',
                   label='Train Trim  (N=106, −5 outliers/cola)'),
    mpatches.Patch(facecolor=C_TE_F, label='Test Full   (N=30)'),
    mpatches.Patch(facecolor=C_TE_T, hatch='///', edgecolor='white',
                   label='Test Trim   (N=28, −1 outlier/cola)'),
]
fig.legend(handles=patches, loc='lower center', ncol=4, fontsize=9.5,
           framealpha=0.95, bbox_to_anchor=(0.5, 0.005))

plt.savefig(os.path.join(OUT_DIR, 'fig_trimmed_pnl_score.png'),
            dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print(f'Guardado: {OUT_DIR}/fig_trimmed_pnl_score.png')

# ── Figura 2: Degradación ─────────────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(13, 6), facecolor=FONDO)
ax.set_facecolor(FONDO)

labels_deg = list(degrad.keys())
vals_deg   = list(degrad.values())
colors_deg = [VERDE if v < 30 else ROJO for v in vals_deg]

x_d = np.arange(len(labels_deg))
bars = ax.bar(x_d, vals_deg, width=0.65, color=colors_deg,
              alpha=0.85, edgecolor='white', linewidth=1.5, zorder=3)

for b, v, c in zip(bars, vals_deg, colors_deg):
    ax.text(b.get_x()+b.get_width()/2, v+0.3,
            f'{v:.1f}%', ha='center', va='bottom',
            fontsize=9.5, fontweight='bold', color=c)

# Umbral 30%
ax.axhline(30, color='gold', lw=2.5, linestyle='--', zorder=5)
ax.text(len(labels_deg)-0.4, 30.5, 'umbral criterio C4 = 30%',
        ha='right', fontsize=9, color='#8B6914', fontweight='bold')

# Separadores por grupos
for xi in [2.5, 4.5, 6.5]:
    ax.axvline(xi, color=GRIS, lw=1, linestyle=':', alpha=0.5)

ax.set_xticks(x_d)
ax.set_xticklabels(labels_deg, fontsize=8.5, rotation=18, ha='right')
ax.set_ylabel('Degradación train → test (%)', fontsize=10)
ax.set_title(
    'Degradación Score y PnL: comparación full vs trimmed (5% cada cola)\n'
    'Verde = PASA (<30%)  |  Rojo = FALLA (>30%)',
    fontsize=11, fontweight='bold'
)
ax.set_ylim(0, 42)
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)

# Etiquetas de zona
for xpos, lbl in [(1, 'α=0.00  PnL'), (3, 'α=0.00  Score'), (5, 'α=0.05  PnL'), (7, 'α=0.05  Score')]:
    ax.text(xpos-0.5, 38.5, lbl, ha='center', fontsize=8, color=GRIS, style='italic')

p_verde = mpatches.Patch(facecolor=VERDE, label='PASA (degradación < 30%)')
p_rojo  = mpatches.Patch(facecolor=ROJO,  label='FALLA (degradación ≥ 30%)')
ax.legend(handles=[p_verde, p_rojo], loc='upper left', fontsize=9, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_trimmed_degradacion.png'),
            dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print(f'Guardado: {OUT_DIR}/fig_trimmed_degradacion.png')

# ── Tabla resumen en texto ────────────────────────────────────────────────────
print('\n' + '='*72)
print('TABLA RESUMEN (para el TFM)')
print('='*72)
print(f'  {"Config":<22}  {"Train PnL":>9}  {"Test PnL":>9}  {"Degrad PnL":>11}  {"Train Sc":>9}  {"Test Sc":>9}  {"Degrad Sc":>10}')
print('  ' + '─'*70)
configs = [
    ('α=0  Full',  datos['a0']['Train Full'],  datos['a0']['Test Full']),
    ('α=0  Trim',  datos['a0']['Train Trim'],  datos['a0']['Test Trim']),
    ('α=0.05 Full',datos['a05']['Train Full'], datos['a05']['Test Full']),
    ('α=0.05 Trim',datos['a05']['Train Trim'], datos['a05']['Test Trim']),
]
for lbl, tr, te in configs:
    dp = (tr['pnl']-te['pnl'])/abs(tr['pnl'])*100
    ds = (tr['score']-te['score'])/abs(tr['score'])*100
    sp = '✓' if dp<30 else '✗'
    ss = '✓' if ds<30 else '✗'
    print(f'  {lbl:<22}  {tr["pnl"]:>+9.2f}  {te["pnl"]:>+9.2f}  {dp:>9.1f}% {sp}  '
          f'{tr["score"]:>+9.2f}  {te["score"]:>+9.2f}  {ds:>8.1f}% {ss}')

print('\nMercados eliminados (alpha=0, Q_MAX=200):')
print('  TRAIN cola inf (5 mercados, PnL≈0): 1303353, 1082749, 659233, 1082748, 1082753')
print('  TRAIN cola sup (5 mercados):        620015(+708), 1082793(+769), 517082(+925), 255229(+1008), 512600(+1290)')
print('  TEST  cola inf (1 mercado):         2007078 (-50.06 USDC)')
print('  TEST  cola sup (1 mercado):         1473072 (+1093.58 USDC)')
print('\nFIN')
