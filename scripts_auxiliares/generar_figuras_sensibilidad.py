# -*- coding: utf-8 -*-
"""
Genera todas las figuras de sensibilidad para el Capítulo 4 del TFM.
Figuras producidas:
  fig_sens_gamma_eta_heatmap.png  — heatmap Score(γ, η)
  fig_sens_delta_min.png          — Score vs δ_min
  fig_sens_pmin.png               — Score vs p_min (H5)
  fig_sens_eta.png                — Score vs η (H4)
  fig_sens_gamma.png              — Score vs γ (fijado η=0.05)
  fig_sens_tornado.png            — tornado diagram
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

DATOS = '03_Desarrollo/datos'
OUT   = 'scripts_auxiliares'

AZUL    = '#1a4f7a'
NARANJA = '#d4622a'
VERDE   = '#2a7a3b'
ROJO    = '#b02020'
GRIS    = '#888888'
FONDO   = '#f7f7f7'

# ─────────────────────────────────────────────
# 1. HEATMAP Score(γ, η) — 12_grid_train_gamma_eta
# ─────────────────────────────────────────────
df12 = pd.read_csv(os.path.join(DATOS, '12_grid_train_gamma_eta.csv'))
piv = df12.pivot(index='gamma', columns='eta', values='score').sort_index(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=FONDO)
fig.suptitle('Sensibilidad del Score a γ y η\n(dev set, N=116, δ_min=0.02, p_min=0.005, Q_MAX=100)',
             fontsize=12, fontweight='bold', y=1.01)

cmap_score = LinearSegmentedColormap.from_list('rg', ['#c0392b', '#f39c12', '#27ae60'])

# Panel izquierdo: Score
ax = axes[0]
sc_min, sc_max = piv.values.min(), piv.values.max()
im = ax.imshow(piv.values, cmap=cmap_score, vmin=sc_min, vmax=sc_max, aspect='auto')
ax.set_xticks(range(len(piv.columns)))
ax.set_xticklabels([f'{v:.3f}' for v in piv.columns], fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(len(piv.index)))
ax.set_yticklabels([f'{v:.2f}' for v in piv.index], fontsize=8)
ax.set_xlabel('η (selección adversa)', fontsize=10)
ax.set_ylabel('γ (aversión al riesgo)', fontsize=10)
ax.set_title('Score = PnL + CVaR₁₀%', fontsize=10, fontweight='bold')
for i in range(len(piv.index)):
    for j in range(len(piv.columns)):
        v = piv.values[i, j]
        color = 'white' if v < (sc_min + sc_max) / 2 else 'black'
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=7, color=color)
plt.colorbar(im, ax=ax, label='Score (USDC)')

# Marcar óptimo
opt_row = list(piv.index).index(1.5) if 1.5 in list(piv.index) else 0
opt_col = list(piv.columns).index(0.05) if 0.05 in list(piv.columns) else 0
ax.add_patch(plt.Rectangle((opt_col - 0.5, opt_row - 0.5), 1, 1,
                             fill=False, edgecolor='gold', linewidth=3))
ax.text(opt_col, opt_row - 0.65, '★ óptimo', ha='center', fontsize=8, color='gold', fontweight='bold')

# Panel derecho: CVaR
piv_cvar = df12.pivot(index='gamma', columns='eta', values='cvar_10').sort_index(ascending=False)
cmap_cvar = LinearSegmentedColormap.from_list('rg2', ['#c0392b', '#f1c40f', '#27ae60'])
cv_min, cv_max = piv_cvar.values.min(), piv_cvar.values.max()
im2 = axes[1].imshow(piv_cvar.values, cmap=cmap_cvar, vmin=cv_min, vmax=cv_max, aspect='auto')
axes[1].set_xticks(range(len(piv_cvar.columns)))
axes[1].set_xticklabels([f'{v:.3f}' for v in piv_cvar.columns], fontsize=8, rotation=45, ha='right')
axes[1].set_yticks(range(len(piv_cvar.index)))
axes[1].set_yticklabels([f'{v:.2f}' for v in piv_cvar.index], fontsize=8)
axes[1].set_xlabel('η (selección adversa)', fontsize=10)
axes[1].set_ylabel('γ (aversión al riesgo)', fontsize=10)
axes[1].set_title('CVaR₁₀% (USDC)', fontsize=10, fontweight='bold')
for i in range(len(piv_cvar.index)):
    for j in range(len(piv_cvar.columns)):
        v = piv_cvar.values[i, j]
        axes[1].text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                     color='white' if v < (cv_min + cv_max) / 2 else 'black')
plt.colorbar(im2, ax=axes[1], label='CVaR₁₀% (USDC)')
axes[1].add_patch(plt.Rectangle((opt_col - 0.5, opt_row - 0.5), 1, 1,
                                  fill=False, edgecolor='gold', linewidth=3))

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_gamma_eta_heatmap.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_gamma_eta_heatmap.png')

# ─────────────────────────────────────────────
# 2. SCORE vs η  (H4 — curva cóncava)
# ─────────────────────────────────────────────
# Valores del experimento H4 (extraídos del script run_h4 + 12_grid)
eta_vals  = np.array([0.000, 0.010, 0.020, 0.025, 0.030, 0.050, 0.075, 0.100, 0.150, 0.200, 0.300])
# Del 12_grid (gamma=1.5) + H4 explicit
eta_score = np.array([-9.15, 156.90, 159.95, 158.65, 162.89, 163.11, 158.43, 152.06, 148.44, None, 128.20])
eta_pnl   = np.array([152.96, 156.60, 159.63, None,   162.57, 162.77, 158.08, 151.74, None,  None, 128.11])
eta_cvar  = np.array([-12.11, 0.30,   0.32,  None,   0.32,   0.34,   0.34,   0.32,   0.12, None,  0.09])

# Usar solo puntos con score conocido
mask = np.array([x is not None for x in eta_score])
eta_x = eta_vals[mask]
eta_y = np.array([float(x) for x in eta_score if x is not None])
eta_c = np.array([float(x) if x is not None else np.nan for x in eta_cvar[mask]])
eta_p = np.array([float(x) if x is not None else np.nan for x in eta_pnl[mask]])

fig, ax = plt.subplots(figsize=(9, 5), facecolor=FONDO)
ax.set_facecolor(FONDO)

ax.plot(eta_x, eta_y, color=AZUL, lw=2.5, marker='o', ms=7, zorder=5, label='Score = PnL + CVaR₁₀%')
ax.fill_between(eta_x, eta_y, alpha=0.08, color=AZUL)

# PnL y CVaR separados
ax2 = ax.twinx()
# solo donde tenemos pnl
mask_p = ~np.isnan(eta_p)
ax2.plot(eta_x[mask_p], eta_p[mask_p], color=VERDE, lw=1.8, marker='s', ms=5,
         linestyle='--', alpha=0.7, label='PnL medio')
mask_c = ~np.isnan(eta_c)
ax2.plot(eta_x[mask_c], eta_c[mask_c], color=ROJO, lw=1.8, marker='^', ms=5,
         linestyle=':', alpha=0.9, label='CVaR₁₀%')
ax2.set_ylabel('PnL medio / CVaR₁₀% (USDC)', fontsize=9, color=GRIS)
ax2.tick_params(axis='y', colors=GRIS)
ax2.set_ylim(-15, 175)

# Marcar óptimo
opt_idx = np.argmax(eta_y)
ax.axvline(eta_x[opt_idx], color='gold', lw=1.5, linestyle='--', alpha=0.8)
ax.scatter([eta_x[opt_idx]], [eta_y[opt_idx]], color='gold', s=120, zorder=10, edgecolor='black')
ax.annotate(f'η={eta_x[opt_idx]:.3f}\nScore={eta_y[opt_idx]:.1f}',
            xy=(eta_x[opt_idx], eta_y[opt_idx]),
            xytext=(eta_x[opt_idx]+0.025, eta_y[opt_idx]-15),
            fontsize=9, fontweight='bold', color=AZUL,
            arrowprops=dict(arrowstyle='->', color=AZUL, lw=1.2))

# Zona sin protección
ax.axvspan(0, 0.01, alpha=0.08, color=ROJO)
ax.text(0.002, -6, 'sin\nprotección', fontsize=7, color=ROJO, ha='center', va='bottom')

# Zona sobreprotección
ax.axvspan(0.12, 0.31, alpha=0.05, color=NARANJA)
ax.text(0.22, 130, 'sobre-\nprotección', fontsize=7, color=NARANJA, ha='center')

ax.axhline(0, color='black', lw=0.7, linestyle=':', alpha=0.5)
ax.set_xlabel('η (intensidad de protección por selección adversa)', fontsize=10)
ax.set_ylabel('Score (USDC)', fontsize=10, color=AZUL)
ax.tick_params(axis='y', colors=AZUL)
ax.set_title('H4 — Sensibilidad del Score a η\n(γ=1.5, δ_min=0.02, p_min=0.005, Q_MAX=100, dev N=116)',
             fontsize=11, fontweight='bold')
ax.set_xlim(-0.01, 0.32)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='lower left', fontsize=8, framealpha=0.85)
ax.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_eta.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_eta.png')

# ─────────────────────────────────────────────
# 3. SCORE vs γ  (fijado η=0.05)
# ─────────────────────────────────────────────
df_g = df12[df12['eta'] == 0.050].sort_values('gamma')

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=FONDO)
ax.set_facecolor(FONDO)

ax.plot(df_g['gamma'], df_g['score'], color=AZUL, lw=2.5, marker='o', ms=8, zorder=5)
ax.fill_between(df_g['gamma'], df_g['score'], alpha=0.08, color=AZUL)

# Barras de fills como segundo eje
ax2 = ax.twinx()
ax2.bar(df_g['gamma'], df_g['fills_medio'], width=0.08, alpha=0.25, color=VERDE, label='Fills/mrc')
ax2.set_ylabel('Fills / mercado', fontsize=9, color=VERDE)
ax2.tick_params(axis='y', colors=VERDE)

opt_g = df_g.loc[df_g['score'].idxmax()]
ax.scatter([opt_g['gamma']], [opt_g['score']], color='gold', s=150, zorder=10, edgecolor='black')
ax.annotate(f'γ={opt_g["gamma"]:.2f}\nScore={opt_g["score"]:.1f}',
            xy=(opt_g['gamma'], opt_g['score']),
            xytext=(opt_g['gamma']+0.1, opt_g['score']-4),
            fontsize=9, fontweight='bold', color=AZUL,
            arrowprops=dict(arrowstyle='->', color=AZUL, lw=1.2))

ax.set_xlabel('γ (aversión al riesgo de inventario)', fontsize=10)
ax.set_ylabel('Score (USDC)', fontsize=10, color=AZUL)
ax.tick_params(axis='y', colors=AZUL)
ax.set_title('Sensibilidad del Score a γ (fijado η=0.05)\n(δ_min=0.02, p_min=0.005, Q_MAX=100, dev N=116)',
             fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xticks(df_g['gamma'].values)

# Anotación: γ bajo = más fills, menos protección
ax.annotate('γ bajo:\n+ fills,\n− protección', xy=(0.3, 167), fontsize=7.5, color=GRIS,
            ha='center', style='italic')
ax.annotate('γ alto:\n− fills,\n+ protección', xy=(1.9, 151), fontsize=7.5, color=GRIS,
            ha='center', style='italic')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_gamma.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_gamma.png')

# ─────────────────────────────────────────────
# 4. SCORE vs δ_min  (γ=1.5, η=0.05, p_min=0.005)
# ─────────────────────────────────────────────
df09 = pd.read_csv(os.path.join(DATOS, '09_grid_definitivo_alpha00_resultados.csv'))
df_d = df09[(df09['gamma']==1.5) & (df09['eta']==0.05) & (df09['p_min']==0.005)].sort_values('delta_min')

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=FONDO)
ax.set_facecolor(FONDO)

ax.plot(df_d['delta_min'], df_d['score'], color=NARANJA, lw=2.5, marker='o', ms=8)
ax.fill_between(df_d['delta_min'], df_d['score'], alpha=0.08, color=NARANJA)

ax2 = ax.twinx()
ax2.bar(df_d['delta_min'], df_d['fills_medio'], width=0.003, alpha=0.3, color=AZUL, label='Fills/mrc')
ax2.set_ylabel('Fills / mercado', fontsize=9, color=AZUL)
ax2.tick_params(axis='y', colors=AZUL)

opt_d = df_d.loc[df_d['score'].idxmax()]
ax.scatter([opt_d['delta_min']], [opt_d['score']], color='gold', s=150, zorder=10, edgecolor='black')
ax.annotate(f'δ_min={opt_d["delta_min"]:.3f}\nScore={opt_d["score"]:.1f}',
            xy=(opt_d['delta_min'], opt_d['score']),
            xytext=(opt_d['delta_min']+0.004, opt_d['score']-4),
            fontsize=9, fontweight='bold', color=NARANJA,
            arrowprops=dict(arrowstyle='->', color=NARANJA, lw=1.2))

# Línea de spreads observados típicos en Polymarket
ax.axvline(0.02, color='gold', lw=1.4, linestyle='--', alpha=0.7)

ax.set_xlabel('δ_min (spread mínimo garantizado)', fontsize=10)
ax.set_ylabel('Score (USDC)', fontsize=10, color=NARANJA)
ax.tick_params(axis='y', colors=NARANJA)
ax.set_title('Sensibilidad del Score a δ_min\n(γ=1.5, η=0.05, p_min=0.005, Q_MAX=100, dev N=116)',
             fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--')

# Anotación: efecto en fills
ax.text(0.035, df_d['score'].min() + 1, 'Spread > típico CLOB\n→ menos fills capturados',
        fontsize=7.5, color=GRIS, ha='left', style='italic')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_delta_min.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_delta_min.png')

# ─────────────────────────────────────────────
# 5. SCORE vs p_min  (H5 — datos del experimento)
# ─────────────────────────────────────────────
pmin_vals  = np.array([0.000, 0.005, 0.020, 0.050, 0.100, 0.150, 0.200])
pmin_score = np.array([162.78, 163.11, 162.54, 160.77, 154.09, 141.73, 127.82])
pmin_cvar  = np.array([0.26, 0.34, 0.08, -1.03, -4.21, -9.47, -15.80])
pmin_hask  = np.array([215, 228, 341, 489, 692, 835, 835])

fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(12, 5), facecolor=FONDO)
fig.suptitle('H5 — Sensibilidad del Score a p_min\n(γ=1.5, η=0.05, δ_min=0.02, Q_MAX=100, dev N=116)',
             fontsize=11, fontweight='bold')

# Panel izquierdo: Score y CVaR
ax.set_facecolor(FONDO)
ax.plot(pmin_vals, pmin_score, color=VERDE, lw=2.5, marker='o', ms=8, label='Score')
ax.fill_between(pmin_vals, pmin_score, alpha=0.07, color=VERDE)
ax2 = ax.twinx()
ax2.plot(pmin_vals, pmin_cvar, color=ROJO, lw=2, marker='^', ms=7, linestyle='--', label='CVaR₁₀%')
ax2.axhline(0, color='black', lw=0.8, linestyle=':', alpha=0.6)
ax2.fill_between(pmin_vals, pmin_cvar, 0, where=(pmin_cvar < 0), alpha=0.12, color=ROJO)
ax2.set_ylabel('CVaR₁₀% (USDC)', fontsize=9, color=ROJO)
ax2.tick_params(axis='y', colors=ROJO)

ax.scatter([0.005], [163.11], color='gold', s=150, zorder=10, edgecolor='black')
ax.annotate('p_min=0.005\nScore=163.1', xy=(0.005, 163.11), xytext=(0.025, 160),
            fontsize=8.5, fontweight='bold', color=VERDE,
            arrowprops=dict(arrowstyle='->', color=VERDE, lw=1.2))
ax.axvline(0.10, color=ROJO, lw=1.2, linestyle=':', alpha=0.6)
ax.text(0.105, 130, 'CVaR\ncolapsa', fontsize=7.5, color=ROJO, style='italic')

ax.set_xlabel('p_min (umbral de supresión)', fontsize=10)
ax.set_ylabel('Score (USDC)', fontsize=10, color=VERDE)
ax.tick_params(axis='y', colors=VERDE)
lines1, l1 = ax.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, l1+l2, loc='lower left', fontsize=8)
ax.grid(True, alpha=0.3, linestyle='--')

# Panel derecho: horas con bid suprimido
ax_b.set_facecolor(FONDO)
colors_bar = [VERDE if p <= 0.005 else (NARANJA if p <= 0.050 else ROJO) for p in pmin_vals]
bars = ax_b.bar([f'{p:.3f}' for p in pmin_vals], pmin_hask, color=colors_bar, alpha=0.8, edgecolor='white')
ax_b.set_xlabel('p_min (umbral de supresión)', fontsize=10)
ax_b.set_ylabel('Horas con bid suprimido / mercado', fontsize=9)
ax_b.set_title('Activación de la supresión unilateral (h_solo_ask)', fontsize=10, fontweight='bold')
for bar, v in zip(bars, pmin_hask):
    ax_b.text(bar.get_x() + bar.get_width()/2, v + 10, str(v), ha='center', fontsize=8.5, fontweight='bold')
ax_b.axhline(228, color=GRIS, lw=1.2, linestyle='--', alpha=0.7)
ax_b.text(0.3, 240, 'nivel óptimo (p_min=0.005)', fontsize=7.5, color=GRIS, style='italic')
ax_b.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_pmin.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_pmin.png')

# ─────────────────────────────────────────────
# 6. TORNADO DIAGRAM — sensibilidad normalizada
# ─────────────────────────────────────────────
# Para cada parámetro: Score óptimo vs Score en extremo inferior y superior
params = ['γ\n(0.25 → 1.5 → 2.0)', 'η\n(0 → 0.05 → 0.30)', 'δ_min\n(0.02 → 0.05)', 'p_min\n(0.005 → 0.10)']
score_opt   = np.array([163.11, 163.11, 163.11, 163.11])  # óptimo de referencia
score_low   = np.array([152.50, -9.15,  127.82, 162.78])  # valor peor extremo inferior
score_high  = np.array([159.84, 128.20, 113.45, 154.09])  # valor peor extremo superior

delta_low  = score_opt - score_low   # cuánto baja hacia abajo
delta_high = score_opt - score_high  # cuánto baja hacia arriba

fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=FONDO)
ax.set_facecolor(FONDO)

y_pos = np.arange(len(params))
bar_h = 0.38

# Barras hacia la izquierda (pérdida al bajar el parámetro)
ax.barh(y_pos + bar_h/2, -delta_low, bar_h, left=0, color=ROJO, alpha=0.75,
        label='Deterioro extremo inferior', edgecolor='white')
# Barras hacia la derecha (pérdida al subir el parámetro)
ax.barh(y_pos - bar_h/2, -delta_high, bar_h, left=0, color=NARANJA, alpha=0.75,
        label='Deterioro extremo superior', edgecolor='white')

ax.axvline(0, color='black', lw=1.5)

# Etiquetas
for i, (dl, dh) in enumerate(zip(delta_low, delta_high)):
    ax.text(-dl - 1, i + bar_h/2, f'−{dl:.1f}', va='center', ha='right', fontsize=8.5,
            color=ROJO, fontweight='bold')
    ax.text(-dh - 1, i - bar_h/2, f'−{dh:.1f}', va='center', ha='right', fontsize=8.5,
            color=NARANJA, fontweight='bold')

ax.set_yticks(y_pos)
ax.set_yticklabels(params, fontsize=9.5)
ax.set_xlabel('Variación de Score respecto al óptimo (USDC)', fontsize=10)
ax.set_title('Diagrama de tornado — Sensibilidad del Score a cada parámetro\n'
             '(Score óptimo de referencia = +163.1 USDC, dev N=116)',
             fontsize=11, fontweight='bold')
ax.legend(loc='lower right', fontsize=8.5, framealpha=0.9)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_xlim(-180, 5)

# Línea de puntos señalando zona de impacto severo
ax.axvline(-50, color=GRIS, lw=0.8, linestyle=':', alpha=0.6)
ax.text(-50, -0.6, '−50', fontsize=7, color=GRIS, ha='center')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_sens_tornado.png'), dpi=160, bbox_inches='tight', facecolor=FONDO)
plt.close()
print('Guardado: fig_sens_tornado.png')

print('\nTodas las figuras generadas.')
