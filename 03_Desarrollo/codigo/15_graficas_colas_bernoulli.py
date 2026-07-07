"""
SCRIPT 15 — GRAFICAS: DISTRIBUCION DE COLAS (BERNOULLI vs CONSTANTE)
======================================================================
Visualizaciones que demuestran la ventaja del modelo Bernoulli en la
gestion de riesgo de cola (CVaR mejor) frente a los modelos constantes.

Graficas generadas:
  1. Histograma comparado PnL (3 modelos, full dataset N=116)
  2. CDF con zoom en cola izquierda (donde vive el CVaR)
  3. Violines PnL con CVaR marcado (full vs activos)
  4. Scatter: sigma2_Bernoulli vs sigma2_Media, coloreado por diff PnL
  5. Evolucion de sigma2 Bernoulli a lo largo del tiempo (2 mercados ejemplo)
  6. CVaR vs PnL_medio (los 3 modelos como puntos, con elipses de confianza)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from scipy import stats as sp_stats
import os, glob, warnings
warnings.filterwarnings('ignore')

CARPETA_DATOS    = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_GRAFICOS = os.path.join(os.path.dirname(__file__), '..', '..', '05_Resultados', 'graficos')
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RES_FULL    = os.path.join(CARPETA_DATOS, '13_baseline_resultados.csv')
RUTA_RES_ACTIVO  = os.path.join(CARPETA_DATOS, '14_baseline_activos_resultados.csv')
os.makedirs(CARPETA_GRAFICOS, exist_ok=True)

# --- Paleta de colores ---
C_BERN = '#1565C0'   # azul profundo
C_MED  = '#E65100'   # naranja
C_MAX  = '#B71C1C'   # rojo
C_BERN_L = '#90CAF9'
C_MED_L  = '#FFCC80'
C_MAX_L  = '#EF9A9A'
ALFA_H   = 0.55

# ---------------------------------------------------------------------------
# CARGA
# ---------------------------------------------------------------------------
df_full   = pd.read_csv(RUTA_RES_FULL,   encoding='utf-8-sig')
df_activo = pd.read_csv(RUTA_RES_ACTIVO, encoding='utf-8-sig')

# Detectar etiquetas exactas en los CSV
def get_labels(df):
    mods = df['modelo'].unique().tolist()
    bern = next((m for m in mods if 'ernoulli' in m or 'ernoulli' in m.lower()), mods[0])
    med  = next((m for m in mods if 'edia' in m  or 'media' in m.lower()),  mods[1])
    mx   = next((m for m in mods if 'ax' in m    or 'max' in m.lower()),    mods[2])
    return bern, med, mx

LB_F, LM_F, LX_F = get_labels(df_full)
LB_A, LM_A, LX_A = get_labels(df_activo)

def pnl(df, label):
    return df[df['modelo']==label]['pnl_final'].dropna().values

def cvar(vals, q=0.10):
    arr = np.sort(vals)
    return float(np.mean(arr[:max(1, int(np.ceil(len(arr)*q)))]))

def score(vals):
    return float(np.mean(vals) + cvar(vals))

# Datos full
pb_f = pnl(df_full, LB_F)
pm_f = pnl(df_full, LM_F)
px_f = pnl(df_full, LX_F)
# Datos activos
pb_a = pnl(df_activo, LB_A)
pm_a = pnl(df_activo, LM_A)
px_a = pnl(df_activo, LX_A)

# ---------------------------------------------------------------------------
# FIGURA 1 — DISTRIBUCION PnL COMPLETA (histograma + CDF)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Distribucion de PnL por modelo — Dataset completo (N=116 mercados)',
             fontsize=13, fontweight='bold')

bins = np.linspace(-150, 600, 45)
for ax, data, color, lcolor, label in [
    (axes[0], pb_f, C_BERN, C_BERN_L, 'Bernoulli\n$\\sigma^2=p(1-p)$'),
    (axes[1], pm_f, C_MED,  C_MED_L,  f'Constante-Media\n$\\sigma^2$={np.mean(pm_f):.3f}'),
    (axes[2], px_f, C_MAX,  C_MAX_L,  'Constante-Max\n$\\sigma^2=0.25$'),
]:
    cv10 = cvar(data)
    mean = data.mean()
    ax.hist(data, bins=bins, color=color, edgecolor='white', linewidth=0.5, alpha=0.85, zorder=2)
    ax.axvline(mean,  color='black',  lw=2.0, ls='--', zorder=5, label=f'Media: {mean:+.2f}')
    ax.axvline(cv10,  color='crimson',lw=2.0, ls='-',  zorder=5, label=f'CVaR 10%%: {cv10:+.2f}')
    ax.axvline(0,     color='grey',   lw=1.0, ls=':',  zorder=3, alpha=0.7)
    # Sombrear cola izquierda
    h, b = np.histogram(data, bins=bins)
    for i in range(len(h)):
        if b[i+1] <= cv10:
            ax.axvspan(b[i], b[i+1], color='crimson', alpha=0.25, zorder=1)
    ax.set_title(label, fontsize=11)
    ax.set_xlabel('PnL por mercado (USDC)', fontsize=9)
    ax.set_ylabel('N mercados', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, zorder=0)
    ax.set_xlim(-200, 700)

plt.tight_layout()
p1 = os.path.join(CARPETA_GRAFICOS, '15a_pnl_distribucion_full.png')
plt.savefig(p1, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p1)


# ---------------------------------------------------------------------------
# FIGURA 2 — CDF CON ZOOM EN COLA IZQUIERDA
# ---------------------------------------------------------------------------
fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('CDF de PnL: comportamiento en cola izquierda\n'
             '(la cola izquierda = mercados donde el modelo pierde dinero)',
             fontsize=12, fontweight='bold')

sets_full   = [(pb_f, C_BERN, 'Bernoulli $\\sigma^2=p(1-p)$'),
               (pm_f, C_MED,  'Constante-Media'),
               (px_f, C_MAX,  'Constante-Max')]

for data, color, label in sets_full:
    sorted_d  = np.sort(data)
    cdf       = np.arange(1, len(sorted_d)+1) / len(sorted_d)
    ax_full.plot(sorted_d, cdf, color=color, lw=2.5, label=label)
    ax_zoom.plot(sorted_d, cdf, color=color, lw=2.5, label=label)
    # Marcar CVaR
    cv10 = cvar(data)
    ax_full.axvline(cv10, color=color, lw=1.5, ls=':', alpha=0.7)
    ax_zoom.axvline(cv10, color=color, lw=1.5, ls=':', alpha=0.7)

ax_full.axhline(0.10, color='grey', lw=1, ls='--', label='Percentil 10%')
ax_full.axvline(0, color='grey', lw=0.8, ls=':')
ax_full.set_xlabel('PnL por mercado (USDC)', fontsize=10)
ax_full.set_ylabel('Probabilidad acumulada', fontsize=10)
ax_full.set_title('CDF completa', fontsize=11)
ax_full.legend(fontsize=9)
ax_full.grid(True, alpha=0.3)

# Zoom cola izquierda
ax_zoom.axhline(0.10, color='grey', lw=1.5, ls='--', label='Percentil 10%\n(define CVaR)')
ax_zoom.axvline(0, color='grey', lw=0.8, ls=':')
ax_zoom.set_xlim(-150, 100)
ax_zoom.set_ylim(0, 0.25)
ax_zoom.set_xlabel('PnL por mercado (USDC)', fontsize=10)
ax_zoom.set_ylabel('Probabilidad acumulada', fontsize=10)
ax_zoom.set_title('ZOOM: cola izquierda (peor 25% de mercados)', fontsize=11)
ax_zoom.legend(fontsize=9)
ax_zoom.grid(True, alpha=0.3)

# Anotar los CVaR
for data, color in [(pb_f, C_BERN), (pm_f, C_MED), (px_f, C_MAX)]:
    cv10 = cvar(data)
    ax_zoom.annotate(f'{cv10:+.2f}', xy=(cv10, 0.10), xytext=(cv10-5, 0.14),
                     fontsize=8, color=color, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=color, lw=1.2))

plt.tight_layout()
p2 = os.path.join(CARPETA_GRAFICOS, '15b_cdf_cola_izquierda.png')
plt.savefig(p2, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p2)


# ---------------------------------------------------------------------------
# FIGURA 3 — VIOLINES: full dataset vs mercados activos
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), sharey=False)
fig.suptitle('Distribucion de PnL: todos los mercados vs mercados con precio activo\n'
             '(violines muestran distribucion completa; punto = media; barras = IQR)',
             fontsize=11, fontweight='bold')

def violin_ax(ax, datasets, labels, colors, title, n_label):
    parts = ax.violinplot(datasets, positions=range(len(datasets)),
                          showmeans=False, showmedians=False, showextrema=False)
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)
    for i, (data, color) in enumerate(zip(datasets, colors)):
        mean = np.mean(data)
        cv10 = cvar(data)
        q25, q75 = np.percentile(data, [25, 75])
        ax.scatter([i], [mean], s=80, color=color, zorder=5, edgecolors='white', lw=1.5)
        ax.vlines(i, q25, q75, color=color, lw=3, alpha=0.9)
        ax.scatter([i], [cv10], s=60, color='crimson', zorder=6, marker='v',
                   edgecolors='white', lw=1.2)
        ax.text(i+0.08, mean+3, f'{mean:+.1f}', fontsize=8.5, color=color, fontweight='bold')
        ax.text(i+0.08, cv10-12, f'CVaR:\n{cv10:+.1f}', fontsize=7.5, color='crimson')
    ax.axhline(0, color='grey', lw=1, ls='--', alpha=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('PnL por mercado (USDC)', fontsize=9)
    ax.set_title(f'{title}\n(N={n_label})', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    triangle = mpatches.Patch(color='crimson', label='CVaR 10% (peor 10% de mercados)')
    dot = mpatches.Patch(color='grey', label='Media (punto central)')
    ax.legend(handles=[triangle, dot], fontsize=7.5)

violin_ax(ax1,
          [pb_f, pm_f, px_f],
          ['Bernoulli\n$p(1-p)$', 'Cte-Media', 'Cte-Max'],
          [C_BERN, C_MED, C_MAX],
          'Dataset completo', 116)

violin_ax(ax2,
          [pb_a, pm_a, px_a],
          ['Bernoulli\n$p(1-p)$', 'Cte-Media\n(activos)', 'Cte-Max'],
          [C_BERN, C_MED, C_MAX],
          'Mercados con precio activo\n(p_std>0.05, p_mean en [0.1,0.9])', 76)

plt.tight_layout()
p3 = os.path.join(CARPETA_GRAFICOS, '15c_violines_colas.png')
plt.savefig(p3, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p3)


# ---------------------------------------------------------------------------
# FIGURA 4 — SCATTER: sigma2 Bernoulli vs diff PnL (por mercado)
# ---------------------------------------------------------------------------
sub_b_f = df_full[df_full['modelo']==LB_F].sort_values('market_id').reset_index(drop=True)
sub_m_f = df_full[df_full['modelo']==LM_F].sort_values('market_id').reset_index(drop=True)

sigma2_b = sub_b_f['sigma2_medio'].values if 'sigma2_medio' in sub_b_f.columns else None
diff_pnl = sub_b_f['pnl_final'].values - sub_m_f['pnl_final'].values

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Donde ayuda Bernoulli: diferencia de PnL por mercado\n'
             '(Bernoulli gana cuando sigma2 alta y el mercado es activo)',
             fontsize=12, fontweight='bold')

ax = axes[0]
if sigma2_b is not None:
    colors_sc = ['#1565C0' if d > 0 else '#B71C1C' for d in diff_pnl]
    ax.scatter(sigma2_b, diff_pnl, c=colors_sc, s=50, alpha=0.75, edgecolors='white', lw=0.5)
    ax.axhline(0, color='black', lw=1.5, ls='--')
    ax.axvline(0.15, color='green', lw=1.5, ls=':', alpha=0.7, label='sigma2=0.15 (p~0.4)')
    ax.set_xlabel('$\\sigma^2$ Bernoulli medio del mercado (= p_medio × (1-p_medio))', fontsize=9)
    ax.set_ylabel('PnL Bernoulli - PnL Constante-Media (USDC)', fontsize=9)
    ax.set_title('$\\Delta$PnL vs $\\sigma^2$ Bernoulli', fontsize=10)
    n_pos = (diff_pnl > 0).sum()
    ax.text(0.02, 0.97, f'Bernoulli mejor: {n_pos}/{len(diff_pnl)} ({100*n_pos/len(diff_pnl):.0f}%%)',
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Box plot por cuartil de sigma2
ax = axes[1]
if sigma2_b is not None:
    q25s, q50s, q75s = np.percentile(sigma2_b, [25, 50, 75])
    grupos = np.digitize(sigma2_b, [q25s, q50s, q75s])
    labels_g = [f'Q1\n$\\sigma^2$<{q25s:.3f}', f'Q2\n$\\sigma^2${q25s:.3f}-{q50s:.3f}',
                f'Q3\n$\\sigma^2${q50s:.3f}-{q75s:.3f}', f'Q4\n$\\sigma^2$>{q75s:.3f}']
    data_g = [diff_pnl[grupos==i] for i in range(4)]
    parts = ax.boxplot(data_g, labels=labels_g, patch_artist=True, notch=False)
    colors_g = ['#BBDEFB', '#64B5F6', '#1976D2', '#0D47A1']
    for patch, color in zip(parts['boxes'], colors_g):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for med in parts['medians']:
        med.set_color('black')
        med.set_linewidth(2)
    ax.axhline(0, color='crimson', lw=1.5, ls='--', label='Sin diferencia')
    means_g = [d.mean() for d in data_g]
    ax.plot(range(1, 5), means_g, 'o-', color='#FF6F00', ms=8, lw=2, label='Media del grupo')
    ax.set_xlabel('Cuartil de $\\sigma^2$ Bernoulli', fontsize=9)
    ax.set_ylabel('$\\Delta$PnL Bernoulli - Constante (USDC)', fontsize=9)
    ax.set_title('Ventaja de Bernoulli por nivel de $\\sigma^2$\n'
                 '(mercados con alta incertidumbre = Q3, Q4)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
p4 = os.path.join(CARPETA_GRAFICOS, '15d_sigma2_vs_dpnl.png')
plt.savefig(p4, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p4)


# ---------------------------------------------------------------------------
# FIGURA 5 — BENCHMARK DE RIESGO: CVaR vs PnL_medio (espacio riesgo-retorno)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Espacio riesgo-retorno: PnL medio vs CVaR 10%%\n'
             '(arriba-derecha = mejor: mas retorno Y mejor cola)',
             fontsize=12, fontweight='bold')

modelos_full   = [(pb_f, C_BERN, 'Bernoulli $p(1-p)$', 'o'),
                  (pm_f, C_MED,  'Constante-Media',     's'),
                  (px_f, C_MAX,  'Constante-Max $0.25$','D')]
modelos_activo = [(pb_a, C_BERN, 'Bernoulli $p(1-p)$',  'o'),
                  (pm_a, C_MED,  'Cte-Media (activos)',  's'),
                  (px_a, C_MAX,  'Constante-Max $0.25$', 'D')]

for ax, mods, title, N in [(ax1, modelos_full, 'Dataset completo', 116),
                            (ax2, modelos_activo, 'Mercados activos', 76)]:
    best_pnl   = max(d.mean()    for d, *_ in mods)
    best_cvar  = max(cvar(d)     for d, *_ in mods)
    for data, color, label, marker in mods:
        m  = data.mean()
        cv = cvar(data)
        sc = m + cv
        ax.scatter([m], [cv], c=color, s=250, marker=marker, zorder=5,
                   edgecolors='black', lw=1.5)
        ax.annotate(f'{label}\nScore={sc:+.2f}',
                    xy=(m, cv), xytext=(m+1, cv+0.3),
                    fontsize=8.5, color=color, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color=color, lw=0.8, alpha=0.6))

    # Ejes de referencia
    all_pnl  = [d.mean() for d, *_ in mods]
    all_cvar = [cvar(d)  for d, *_ in mods]
    mx = max(all_pnl) ; mn = min(all_pnl)
    ax.set_xlim(mn - abs(mx-mn)*0.15, mx + abs(mx-mn)*0.25)
    cy = min(all_cvar); CY = max(all_cvar)
    ax.set_ylim(cy - abs(CY-cy)*0.5, CY + abs(CY-cy)*0.5)
    ax.set_xlabel('PnL medio por mercado (USDC) →  [mas es mejor]', fontsize=9)
    ax.set_ylabel('CVaR 10%% (USDC) →  [mas cerca de cero es mejor]', fontsize=9)
    ax.set_title(f'{title} (N={N})', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Flecha diagonal "mejor"
    ax.annotate('MEJOR', xy=(mx*0.998, CY*0.998),
                fontsize=9, color='green', fontweight='bold', alpha=0.6)

plt.tight_layout()
p5 = os.path.join(CARPETA_GRAFICOS, '15e_riesgo_retorno.png')
plt.savefig(p5, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p5)


# ---------------------------------------------------------------------------
# FIGURA 6 — sigma2 BERNOULLI A LO LARGO DEL TIEMPO (2 mercados)
# ---------------------------------------------------------------------------
archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}

# Buscar mercados activos con p_std alta
df_res = pd.read_csv(os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv'))
df_val = df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)]

# Seleccionar 2 mercados: uno p~0.5 (alta incertidumbre) y uno p~0.1 (baja)
ejemplo_alto, ejemplo_bajo = None, None
for _, row in df_dev.iterrows():
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p = df_o['precio_yes'].dropna().values
        if ejemplo_alto is None and p.mean() > 0.35 and p.mean() < 0.65 and p.std() > 0.08:
            ejemplo_alto = (df_o, str(row['market_id'])[:12], p.mean())
        if ejemplo_bajo is None and p.mean() > 0.05 and p.mean() < 0.20 and p.std() > 0.03:
            ejemplo_bajo = (df_o, str(row['market_id'])[:12], p.mean())
    except:
        pass
    if ejemplo_alto and ejemplo_bajo:
        break

fig, axes = plt.subplots(2, 2, figsize=(16, 9))
fig.suptitle('sigma2 Bernoulli a lo largo del tiempo vs sigma2 constante\n'
             '(Bernoulli se ADAPTA a la incertidumbre real del mercado)',
             fontsize=12, fontweight='bold')

for row_idx, (ejemplo, titulo, s2_cte) in enumerate([
    (ejemplo_alto, 'Mercado con ALTA incertidumbre (p ~ 0.5)', 0.0955),
    (ejemplo_bajo, 'Mercado con BAJA probabilidad  (p ~ 0.1)', 0.0955),
]):
    if ejemplo is None:
        continue
    df_o, mid, pmean = ejemplo
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    p_arr  = df_o['precio_yes'].dropna().values[:200]
    p_arr  = np.clip(p_arr, 1e-4, 1-1e-4)
    s2_b   = p_arr * (1 - p_arr)
    s2_med = np.full_like(s2_b, s2_cte)
    s2_mx  = np.full_like(s2_b, 0.25)
    horas  = np.arange(len(p_arr))
    delta_b   = np.maximum(0.5 * s2_b   * 1.0 + (2/0.5) * np.log(1+0.5/29.87/8760), 0.02)
    delta_med = np.maximum(0.5 * s2_med * 1.0 + (2/0.5) * np.log(1+0.5/29.87/8760), 0.02)

    ax_p = axes[row_idx][0]
    ax_s = axes[row_idx][1]

    # Precio
    ax_p.plot(horas, p_arr, color='#37474F', lw=1.8, label='$p_{PM}(t)$')
    ax_p.fill_between(horas, p_arr, 0.5, alpha=0.12, color='#37474F')
    ax_p.axhline(0.5, color='grey', lw=0.8, ls=':')
    ax_p.set_ylabel('Probabilidad $p(t)$', fontsize=9)
    ax_p.set_title(f'{titulo}\n(market {mid})', fontsize=9.5)
    ax_p.set_ylim(-0.05, 1.05)
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(fontsize=8)

    # sigma2 + delta
    ax_s.plot(horas, s2_b,   color=C_BERN, lw=2.2,  label='$\\sigma^2$ Bernoulli')
    ax_s.plot(horas, s2_med, color=C_MED,  lw=1.8, ls='--', label='$\\sigma^2$ Constante-Media')
    ax_s.plot(horas, s2_mx,  color=C_MAX,  lw=1.5, ls=':',  label='$\\sigma^2$ Constante-Max=0.25')
    ax_s.fill_between(horas, s2_b, s2_med, where=(s2_b > s2_med),
                      alpha=0.18, color=C_BERN, label='Bernoulli > Media (spread extra)')
    ax_s.fill_between(horas, s2_b, s2_med, where=(s2_b < s2_med),
                      alpha=0.18, color=C_MED, label='Media > Bernoulli (spread menor)')
    ax_s.set_ylabel('$\\sigma^2(t)$ → determina spread y reserva', fontsize=9)
    ax_s.set_xlabel('Horas desde apertura', fontsize=9)
    ax_s.legend(fontsize=7.5, loc='upper right')
    ax_s.grid(True, alpha=0.3)

plt.tight_layout()
p6 = os.path.join(CARPETA_GRAFICOS, '15f_sigma2_evolucion.png')
plt.savefig(p6, dpi=150, bbox_inches='tight')
plt.close()
print('Guardado:', p6)

print()
print('=== RESUMEN ESTADISTICO PARA MEMORIA ===')
print()
print('Dataset COMPLETO (N=116):')
for data, label in [(pb_f,'Bernoulli'),(pm_f,'Cte-Media'),(px_f,'Cte-Max')]:
    print('  %-20s  PnL=%-9.3f  CVaR10=%-9.3f  Score=%-9.3f  Pos=%.1f%%' % (
        label, data.mean(), cvar(data), score(data), 100*(data>0).mean()))

print()
print('Dataset ACTIVOS (N=76):')
for data, label in [(pb_a,'Bernoulli'),(pm_a,'Cte-Media'),(px_a,'Cte-Max')]:
    print('  %-20s  PnL=%-9.3f  CVaR10=%-9.3f  Score=%-9.3f  Pos=%.1f%%' % (
        label, data.mean(), cvar(data), score(data), 100*(data>0).mean()))

print()
print('VENTAJA BERNOULLI en CVaR (dataset completo):')
print('  Bernoulli CVaR=%+.3f  vs  Cte-Media CVaR=%+.3f  -> Bernoulli %.0f%% mejor' % (
    cvar(pb_f), cvar(pm_f), 100*(cvar(pb_f)-cvar(pm_f))/abs(cvar(pm_f)) if cvar(pm_f)!=0 else 0))
print('  Bernoulli CVaR=%+.3f  vs  Cte-Max   CVaR=%+.3f  -> Bernoulli %.0f%% mejor' % (
    cvar(pb_f), cvar(px_f), 100*(cvar(pb_f)-cvar(px_f))/abs(cvar(px_f)) if cvar(px_f)!=0 else 0))
print()
print('Archivos generados:')
for p in [p1, p2, p3, p4, p5, p6]:
    print(' ', p)
