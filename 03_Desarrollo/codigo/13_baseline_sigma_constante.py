"""
SCRIPT 13 — BASELINE H1: VOLATILIDAD CONSTANTE vs BERNOULLI σ²=p(1-p)
=======================================================================
Valida empíricamente la hipótesis H1 del TFM:
  "Sustituir σ²=constante por σ²=p·(1-p) mejora el rendimiento del MM."

Metodología:
  - Mismos parámetros calibrados: γ=0.50, η=0.050, δ_min=0.020, p_min=0.005, α=0
  - Mismo conjunto de desarrollo (80%, N=116 mercados)
  - Se corren 3 versiones del modelo en paralelo:
      (A) Bernoulli: σ²=p·(1-p)               ← modelo real del TFM
      (B) Constante-media: σ²=mean(p*(1-p))   ← misma energía media, sin adaptación
      (C) Constante-max:   σ²=0.25            ← máximo teórico (p=0.5)
  - Se calculan: PnL medio, CVaR10%, Score, fills, %positivos, spread medio
  - Se descompone PnL en: pnl_cash (spread income) + pnl_inv (inventario al resolver)
  - Se realiza t-test pareado para H1 (Bernoulli vs Constante-Media)
  - Se generan gráficos de comparación en 05_Resultados/graficos/

BUG CORREGIDO: timestamps oracle en microsegundos (pandas 2.0+) vs trades en
nanosegundos. Fix: ts_arr = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats as sp_stats
import os
import glob
import time
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# PARAMETROS CALIBRADOS (definitivos del grid search alpha=0, inalterados)
# ---------------------------------------------------------------------------
ALPHA       = 0.00
GAMMA       = 0.50
ETA         = 0.050
DELTA_MIN   = 0.020
P_MIN       = 0.005
T_MIN       = 1 / 8760
T_MAX       = 2.0
KAPPA_V_H   = 6
KAPPA_MIN_T = 3
KAPPA_FB    = 1.0
C_PAPER     = 1000.0
TAM_ORDEN   = 10.0
Q_MAX       = C_PAPER * 0.10  # 100 USDC

CARPETA_DATOS   = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE  = os.path.join(CARPETA_DATOS, 'oracle')
CARPETA_GRAFICOS = os.path.join(os.path.dirname(__file__), '..', '..', '05_Resultados', 'graficos')
RUTA_RESUMEN    = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES     = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_SALIDA     = os.path.join(CARPETA_DATOS, '13_baseline_resultados.csv')

os.makedirs(CARPETA_GRAFICOS, exist_ok=True)


# ---------------------------------------------------------------------------
# MOTOR DE SIMULACION
# ---------------------------------------------------------------------------

def calcular_p_riesgo(s, q):
    if q > 0:   return 1.0 - s
    elif q < 0: return s
    return 0.0


def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, t_total):
    if t_rest < T_MIN or t_rest > T_MAX or sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = calcular_p_riesgo(s, q)
    _t_total = t_total if t_total > 0 else t_rest
    eta_eff  = ETA / (1.0 + t_rest / _t_total)
    r_raw    = s - q_rel * GAMMA * sigma2 * t_rest - eta_eff * q_rel * p_riesgo
    kappa_yr = kappa * 8760.0
    delta    = max(GAMMA * sigma2 * t_rest + (2.0 / GAMMA) * np.log(1.0 + GAMMA / kappa_yr),
                   DELTA_MIN)
    bid_r = r_raw - delta / 2.0
    ask_r = r_raw + delta / 2.0
    bid = None if bid_r < P_MIN else max(P_MIN, min(1 - P_MIN, bid_r))
    ask = None if ask_r > 1 - P_MIN else max(P_MIN, min(1 - P_MIN, ask_r))
    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {'bid': bid, 'ask': ask, 'delta': delta, 'r': r_raw}


def simular_mercado(df_oracle, df_trades, sigma2_mode, sigma2_fijo=None):
    """
    sigma2_mode: 'bernoulli' -> sigma2=p*(1-p)
                 'constante' -> sigma2=sigma2_fijo
    Devuelve dict con metricas del mercado incluyendo descomposicion PnL.
    """
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

    # FIX: forzar nanosegundos para compatibilidad con pandas 2.0+ (que usa datetime64[us])
    ts_arr     = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm_arr   = df_o['precio_yes'].values
    t_rest_arr = df_o[col_t].values
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)
    vent_ns    = np.int64(KAPPA_V_H * 3_600_000_000_000)

    if df_trades is not None and len(df_trades) > 0:
        orden = np.argsort(df_trades['timestamp'].values)
        t_ts  = (df_trades['timestamp'].values[orden] * 1_000_000_000).astype('int64')
        t_p   = df_trades['price'].values[orden]
        if 'side' in df_trades.columns:
            raw_s = df_trades['side'].values[orden]
            t_s = np.array([str(s).lower() if s else '' for s in raw_s])
        else:
            t_s = np.full(len(orden), '', dtype=object)
        tiene = True
    else:
        t_ts = np.array([], dtype='int64')
        t_p  = np.array([], dtype='float64')
        t_s  = np.array([], dtype=object)
        tiene = False

    q, cash, kappa = 0.0, 0.0, KAPPA_FB
    pnl_serie = []
    spreads   = []
    n_buy = n_sell = 0

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm):
            continue

        p_pm_c = float(np.clip(p_pm, 1e-6, 1 - 1e-6))

        if sigma2_mode == 'bernoulli':
            sigma2 = p_pm_c * (1.0 - p_pm_c)
        else:
            sigma2 = float(sigma2_fijo)

        if tiene:
            ts_i = ts_arr[i]
            i0 = np.searchsorted(t_ts, ts_i - vent_ns, side='left')
            i1 = np.searchsorted(t_ts, ts_i,           side='left')
            n_v = i1 - i0
            if n_v >= KAPPA_MIN_T:
                kappa = n_v / KAPPA_V_H

        cot = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
        if cot is None:
            pnl_serie.append(cash + q * p_pm_c)
            continue

        spreads.append(cot['delta'])
        bid, ask = cot['bid'], cot['ask']

        if tiene:
            ts_i = ts_arr[i]
            j0 = np.searchsorted(t_ts, ts_i,           side='left')
            j1 = np.searchsorted(t_ts, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p   = t_p[j]
                sd  = t_s[j]
                es_v = (sd == 'sell') or (sd == '')
                es_c = (sd == 'buy')  or (sd == '')
                if bid is not None and p <= bid and q < Q_MAX and p_pm_c >= P_MIN and es_v:
                    f = min(TAM_ORDEN, Q_MAX - q)
                    q += f; cash -= bid * f; n_buy += 1
                    _c = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
                    bid = _c['bid'] if _c else None
                    ask = _c['ask'] if _c else None
                elif ask is not None and p >= ask and q > -Q_MAX and p_pm_c <= 1 - P_MIN and es_c:
                    f = min(TAM_ORDEN, Q_MAX + q)
                    q -= f; cash += ask * f; n_sell += 1
                    _c = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
                    bid = _c['bid'] if _c else None
                    ask = _c['ask'] if _c else None

        pnl_serie.append(cash + q * p_pm_c)

    if not pnl_serie:
        return None

    # PnL final con outcome real (precio_yes ultima fila)
    outcome   = float(np.clip(df_oracle['precio_yes'].iloc[-1], 0.0, 1.0))
    pnl_cash  = cash           # PnL de fills (spread income neto)
    pnl_inv   = q * outcome    # PnL de inventario al resolver
    pnl_final = pnl_cash + pnl_inv

    return {
        'pnl_final':    pnl_final,
        'pnl_cash':     pnl_cash,
        'pnl_inv':      pnl_inv,
        'q_final':      q,
        'outcome':      outcome,
        'pnl_serie':    pnl_serie,
        'n_fills':      n_buy + n_sell,
        'n_buy':        n_buy,
        'n_sell':       n_sell,
        'spread_medio': float(np.mean(spreads)) if spreads else np.nan,
    }


def cvar(vals, q=0.10):
    if not vals:
        return 0.0
    arr = np.sort(vals)
    n = max(1, int(np.ceil(len(arr) * q)))
    return float(np.mean(arr[:n]))


# ---------------------------------------------------------------------------
# CARGA DE DATOS
# ---------------------------------------------------------------------------
print('=' * 65)
print('SCRIPT 13 — BASELINE SIGMA CONSTANTE vs BERNOULLI')
print('=' * 65)

df_res = pd.read_csv(RUTA_RESUMEN)
df_val = df_res[df_res['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_val.columns:
    df_val = df_val.sort_values('fecha_limite').reset_index(drop=True)
n_dev = int(len(df_val) * 0.80)
df_dev = df_val.iloc[:n_dev].copy()
print(f'Mercados desarrollo (80%): {len(df_dev)}')

cols_t = ['market_id', 'timestamp', 'price', 'side']
avail  = pd.read_parquet(RUTA_TRADES).columns.tolist()
df_trades_all = pd.read_parquet(RUTA_TRADES, columns=[c for c in cols_t if c in avail])
grupos = {str(mid): g.reset_index(drop=True) for mid, g in df_trades_all.groupby('market_id')}
print(f'Trades cargados: {len(df_trades_all):,}')

archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}

# ---------------------------------------------------------------------------
# PASO 1 — sigma2_medio desde datos reales
# ---------------------------------------------------------------------------
sigma2_vals = []
for _, row in df_dev.iterrows():
    ruta = archivos_oracle.get(str(row.get('fichero_oracle', '')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p = df_o['precio_yes'].dropna().values
        p = np.clip(p, 1e-6, 1 - 1e-6)
        sigma2_vals.extend((p * (1 - p)).tolist())
    except Exception:
        pass

SIGMA2_MEDIO = float(np.mean(sigma2_vals))
SIGMA2_MAX   = 0.25
print(f'\nsigma2 medio historico (dev set): {SIGMA2_MEDIO:.4f}')
print(f'sigma2 maximo teorico (p=0.5):    {SIGMA2_MAX:.4f}')

# ---------------------------------------------------------------------------
# PASO 2 — ejecutar los 3 modelos
# ---------------------------------------------------------------------------
MODELOS = [
    ('bernoulli',        None,          'H1 — Bernoulli sigma2=p(1-p)'),
    ('constante',        SIGMA2_MEDIO,  f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}'),
    ('constante',        SIGMA2_MAX,    f'Baseline-Max sigma2={SIGMA2_MAX:.2f}'),
]

resultados_todos = []
t0 = time.time()

for mode, s2_fijo, etiqueta in MODELOS:
    print(f'\n--- {etiqueta} ---')
    pnl_list, fills_list, spreads_list = [], [], []
    ok = 0

    for _, row in df_dev.iterrows():
        mid    = str(row['market_id'])
        ruta   = archivos_oracle.get(str(row.get('fichero_oracle', '')))
        if not ruta:
            continue
        try:
            df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        except Exception:
            continue

        res = simular_mercado(df_o, grupos.get(mid), mode, s2_fijo)
        if res is None:
            continue

        pnl_list.append(res['pnl_final'])
        fills_list.append(res['n_fills'])
        spreads_list.append(res['spread_medio'])

        resultados_todos.append({
            'modelo':       etiqueta,
            'market_id':    mid,
            'pnl_final':    round(res['pnl_final'], 4),
            'pnl_cash':     round(res['pnl_cash'], 4),
            'pnl_inv':      round(res['pnl_inv'], 4),
            'outcome':      round(res['outcome'], 4),
            'q_final':      round(res['q_final'], 2),
            'n_fills':      res['n_fills'],
            'n_buy':        res['n_buy'],
            'n_sell':       res['n_sell'],
            'spread_medio': round(res['spread_medio'], 6) if not np.isnan(res['spread_medio']) else None,
        })
        ok += 1

    pnl_medio  = np.mean(pnl_list) if pnl_list else 0
    cvar10     = cvar(pnl_list)    if pnl_list else 0
    score      = pnl_medio + cvar10
    pct_pos    = np.mean([p > 0 for p in pnl_list]) if pnl_list else 0
    fills_m    = np.mean(fills_list) if fills_list else 0
    spread_m   = np.nanmean(spreads_list) if spreads_list else 0

    print(f'  Mercados OK:    {ok}')
    print(f'  PnL medio:      {pnl_medio:+.4f} USDC')
    print(f'  CVaR 10%:       {cvar10:+.4f} USDC')
    print(f'  Score:          {score:+.4f}')
    print(f'  % positivos:    {100*pct_pos:.1f}%')
    print(f'  Fills medios:   {fills_m:.1f}')
    print(f'  Spread medio:   {spread_m:.4f}')

df_out = pd.DataFrame(resultados_todos)
df_out.to_csv(RUTA_SALIDA, index=False, encoding='utf-8-sig')
print(f'\nResultados guardados: {RUTA_SALIDA}')

# ---------------------------------------------------------------------------
# PASO 3 — GRAFICOS
# ---------------------------------------------------------------------------
# Etiquetas cortas para los modelos en graficos
COLORES = {
    'H1 — Bernoulli sigma2=p(1-p)': '#2196F3',
    f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}': '#FF9800',
    f'Baseline-Max sigma2={SIGMA2_MAX:.2f}': '#F44336',
}
ETIQUETAS_CORTAS = {
    'H1 — Bernoulli sigma2=p(1-p)': 'Bernoulli\nsigma2=p(1-p)',
    f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}': f'Constante\nsigma2={SIGMA2_MEDIO:.3f}',
    f'Baseline-Max sigma2={SIGMA2_MAX:.2f}': 'Constante\nsigma2=0.25',
}

# Grafico 1: Spread teorico vs p
p_vals = np.linspace(0.005, 0.995, 400)
t_ejemplos = [0.1, 0.5, 1.0]
kappa_ej   = 1.0 * 8760

fig, axes = plt.subplots(1, len(t_ejemplos), figsize=(15, 5), sharey=False)
fig.suptitle('Grafico 1 — Spread teorico delta vs precio p\n'
             'Comparacion: H1 Bernoulli vs Volatilidad Constante\n'
             f'(gamma={GAMMA}, delta_min={DELTA_MIN})', fontsize=11, y=1.02)

for ax, t_r in zip(axes, t_ejemplos):
    delta_bern  = np.maximum(GAMMA * p_vals * (1 - p_vals) * t_r
                             + (2/GAMMA) * np.log(1 + GAMMA/kappa_ej), DELTA_MIN)
    delta_medio = np.maximum(GAMMA * SIGMA2_MEDIO * t_r
                             + (2/GAMMA) * np.log(1 + GAMMA/kappa_ej), DELTA_MIN) * np.ones_like(p_vals)
    delta_max25 = np.maximum(GAMMA * SIGMA2_MAX * t_r
                             + (2/GAMMA) * np.log(1 + GAMMA/kappa_ej), DELTA_MIN) * np.ones_like(p_vals)

    ax.plot(p_vals, delta_bern,  color='#2196F3', lw=2.5, label='H1: sigma2=p(1-p)')
    ax.plot(p_vals, delta_medio, color='#FF9800', lw=2,   ls='--', label=f'Cte. sigma2={SIGMA2_MEDIO:.3f}')
    ax.plot(p_vals, delta_max25, color='#F44336', lw=2,   ls=':',  label='Cte. sigma2=0.25')
    ax.axhline(DELTA_MIN, color='grey', lw=1, ls='-.', label=f'delta_min={DELTA_MIN}')
    ax.set_title(f'T-t = {t_r} anio(s)')
    ax.set_xlabel('Precio p')
    ax.set_ylabel('Spread delta')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
ruta_g1 = os.path.join(CARPETA_GRAFICOS, '13_spread_teorico_vs_p.png')
plt.savefig(ruta_g1, dpi=150, bbox_inches='tight')
plt.close()
print(f'Grafico 1 guardado: {ruta_g1}')

# Grafico 2: Distribucion PnL por mercado
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
fig.suptitle(f'Grafico 2 — Distribucion de PnL por mercado\n'
             f'Conjunto desarrollo (N={len(df_dev)} mercados, 80%)', fontsize=11)

for ax, (mode, s2_fijo, etiqueta) in zip(axes, MODELOS):
    sub   = df_out[df_out['modelo'] == etiqueta]['pnl_final'].dropna()
    color = COLORES[etiqueta]
    ax.hist(sub, bins=30, color=color, edgecolor='white', alpha=0.85)
    ax.axvline(sub.mean(), color='black', lw=2, ls='--', label=f'Media: {sub.mean():+.2f}')
    ax.axvline(0, color='grey', lw=1)
    pct = 100 * (sub > 0).mean()
    ax.set_title(f'{ETIQUETAS_CORTAS[etiqueta]}\nMedia={sub.mean():+.2f} | {pct:.0f}% positivos')
    ax.set_xlabel('PnL (USDC)')
    ax.set_ylabel('N mercados')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
ruta_g2 = os.path.join(CARPETA_GRAFICOS, '13_distribucion_pnl.png')
plt.savefig(ruta_g2, dpi=150, bbox_inches='tight')
plt.close()
print(f'Grafico 2 guardado: {ruta_g2}')

# Grafico 3: Metricas agregadas
metricas_nombres = ['PnL medio\n(USDC)', 'CVaR 10%\n(USDC)', 'Score\n(PnL+CVaR)', '% Positivos', 'Fills\nmedio']
etiquetas_plot   = [ETIQUETAS_CORTAS[e] for _, _, e in MODELOS]
colores_plot     = [COLORES[e] for _, _, e in MODELOS]

metricas_vals = []
for mode, s2_fijo, etiqueta in MODELOS:
    sub   = df_out[df_out['modelo'] == etiqueta]
    pnls  = sub['pnl_final'].dropna().tolist()
    fills = sub['n_fills'].dropna().tolist()
    metricas_vals.append([
        np.mean(pnls) if pnls else 0,
        cvar(pnls) if pnls else 0,
        np.mean(pnls) + cvar(pnls) if pnls else 0,
        100 * np.mean([p > 0 for p in pnls]) if pnls else 0,
        np.mean(fills) if fills else 0,
    ])

fig, axes = plt.subplots(1, 5, figsize=(18, 5))
fig.suptitle('Grafico 3 — Metricas agregadas: H1 Bernoulli vs Baselines de volatilidad constante\n'
             f'Parametros calibrados: gamma={GAMMA}, eta={ETA}, delta_min={DELTA_MIN}, p_min={P_MIN}',
             fontsize=10)

for col_i, (nombre, ax) in enumerate(zip(metricas_nombres, axes)):
    vals   = [metricas_vals[j][col_i] for j in range(3)]
    barras = ax.bar(etiquetas_plot, vals, color=colores_plot, edgecolor='white', width=0.5)
    ax.axhline(0, color='black', lw=0.8)
    for bar, v in zip(barras, vals):
        y = v + abs(max(vals) - min(vals)) * 0.02
        ax.text(bar.get_x() + bar.get_width()/2, y, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_title(nombre)
    ax.set_ylabel('')
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', labelsize=7)

plt.tight_layout()
ruta_g3 = os.path.join(CARPETA_GRAFICOS, '13_metricas_comparacion.png')
plt.savefig(ruta_g3, dpi=150, bbox_inches='tight')
plt.close()
print(f'Grafico 3 guardado: {ruta_g3}')

# Grafico 4: PnL por rango de precio
fig, ax = plt.subplots(figsize=(12, 6))
fig.suptitle('Grafico 4 — PnL medio por nivel de precio del mercado\n'
             '(precio medio del oracle durante la vida del mercado)', fontsize=10)

p_medias = {}
for _, row in df_dev.iterrows():
    mid  = str(row['market_id'])
    ruta = archivos_oracle.get(str(row.get('fichero_oracle', '')))
    if ruta:
        try:
            df_o = pd.read_csv(ruta, encoding='utf-8-sig')
            p_medias[mid] = float(df_o['precio_yes'].mean())
        except Exception:
            pass

bins   = [0, 0.15, 0.40, 0.60, 1.01]
labels = ['p<0.15\n(baja prob.)', '0.15<=p<0.40\n(media-baja)', '0.40<=p<0.60\n(centro)', 'p>=0.60\n(alta prob.)']
x = np.arange(len(labels))
width = 0.25

for j, (mode, s2_fijo, etiqueta) in enumerate(MODELOS):
    sub = df_out[df_out['modelo'] == etiqueta].copy()
    sub['p_media'] = sub['market_id'].astype(str).map(p_medias)
    sub['rango'] = pd.cut(sub['p_media'], bins=bins, labels=labels, right=False)
    medias_rango = sub.groupby('rango', observed=False)['pnl_final'].mean()
    ax.bar(x + j * width, medias_rango.values, width, label=ETIQUETAS_CORTAS[etiqueta].replace('\n', ' '),
           color=COLORES[etiqueta], edgecolor='white')

ax.axhline(0, color='black', lw=0.8)
ax.set_xticks(x + width)
ax.set_xticklabels(labels)
ax.set_ylabel('PnL medio (USDC)')
ax.set_xlabel('Rango de precio del mercado')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
ruta_g4 = os.path.join(CARPETA_GRAFICOS, '13_pnl_por_rango_precio.png')
plt.savefig(ruta_g4, dpi=150, bbox_inches='tight')
plt.close()
print(f'Grafico 4 guardado: {ruta_g4}')

# Grafico 5: Scatter Bernoulli vs Constante-Media
etiq_bern_g = 'H1 — Bernoulli sigma2=p(1-p)'
etiq_cte_g  = f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}'
fig, ax = plt.subplots(figsize=(7, 7))
sub_b = df_out[df_out['modelo'] == etiq_bern_g][['market_id','pnl_final']].rename(columns={'pnl_final':'bern'})
sub_c = df_out[df_out['modelo'] == etiq_cte_g][['market_id','pnl_final']].rename(columns={'pnl_final':'cte'})
merged = sub_b.merge(sub_c, on='market_id')
ax.scatter(merged['cte'], merged['bern'], alpha=0.5, color='#2196F3', edgecolors='white', s=40)
lim = max(abs(merged[['bern','cte']].values).max() * 1.1, 1)
ax.plot([-lim, lim], [-lim, lim], 'k--', lw=1, label='Linea de igualdad')
ax.axhline(0, color='grey', lw=0.5); ax.axvline(0, color='grey', lw=0.5)
n_mejor_bern = (merged['bern'] > merged['cte']).sum()
diff_mkt = merged['bern'].values - merged['cte'].values
t_stat_g, p_val_g = sp_stats.ttest_rel(merged['bern'].values, merged['cte'].values)
ax.set_title(f'Grafico 5 — PnL mercado a mercado\nBernoulli supera a Constante en {n_mejor_bern}/{len(merged)} ({100*n_mejor_bern/len(merged):.0f}%)\n'
             f't-test: t={t_stat_g:+.3f} p={p_val_g:.3f} (diff media={diff_mkt.mean():+.2f} USDC)')
ax.set_xlabel(f'PnL Baseline Constante sigma2={SIGMA2_MEDIO:.3f} (USDC)')
ax.set_ylabel('PnL H1 Bernoulli sigma2=p(1-p) (USDC)')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
ruta_g5 = os.path.join(CARPETA_GRAFICOS, '13_scatter_bernoulli_vs_constante.png')
plt.savefig(ruta_g5, dpi=150, bbox_inches='tight')
plt.close()
print(f'Grafico 5 guardado: {ruta_g5}')

# ---------------------------------------------------------------------------
# PASO 4 — Resumen de tabla + analisis estadistico H1
# ---------------------------------------------------------------------------
print('\n' + '=' * 65)
print('RESUMEN COMPARATIVO')
print('=' * 65)
print('%-38s %+8s %+8s %+8s %5s %6s  %+9s %+8s' % ('Modelo','PnL','CVaR10%','Score','%pos','Fills','PnL_cash','PnL_inv'))
print('-' * 90)
for mode, s2_fijo, etiqueta in MODELOS:
    sub   = df_out[df_out['modelo'] == etiqueta]
    pnls  = sub['pnl_final'].dropna().tolist()
    fills = sub['n_fills'].dropna().tolist()
    pm    = np.mean(pnls)  if pnls  else 0
    cv    = cvar(pnls)     if pnls  else 0
    sc    = pm + cv
    pp    = 100 * np.mean([p > 0 for p in pnls]) if pnls else 0
    fm    = np.mean(fills) if fills else 0
    pc    = sub['pnl_cash'].mean() if 'pnl_cash' in sub.columns else float('nan')
    pi    = sub['pnl_inv'].mean()  if 'pnl_inv'  in sub.columns else float('nan')
    tag   = '<- TFM' if mode == 'bernoulli' else ''
    print('%-38s %+8.3f %+8.3f %+8.3f %4.1f%% %6.1f  %+9.3f %+8.3f  %s' % (
        etiqueta, pm, cv, sc, pp, fm, pc, pi, tag))

print()
# Descomposicion YES vs NO
sub_b_yes = df_out[(df_out['modelo'] == etiq_bern_g) & (df_out['outcome'] >= 0.99)]
sub_b_no  = df_out[(df_out['modelo'] == etiq_bern_g) & (df_out['outcome'] <= 0.01)]
print('DESCOMPOSICION YES/NO (Bernoulli):')
print('  YES markets (N=%d): PnL_medio=%+.2f  PnL_cash=%+.2f  PnL_inv=%+.2f' % (
    len(sub_b_yes), sub_b_yes['pnl_final'].mean(), sub_b_yes['pnl_cash'].mean(), sub_b_yes['pnl_inv'].mean()))
print('  NO  markets (N=%d):  PnL_medio=%+.2f  PnL_cash=%+.2f  PnL_inv=%+.2f' % (
    len(sub_b_no), sub_b_no['pnl_final'].mean(), sub_b_no['pnl_cash'].mean(), sub_b_no['pnl_inv'].mean()))
print()

# Test estadistico H1 (completo y solo p>0.15)
print('TEST ESTADISTICO H1 — Bernoulli vs Constante-Media:')
etiq_cte_t = f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}'
pnl_bern = df_out[df_out['modelo'] == etiq_bern_g].sort_values('market_id')['pnl_final'].values
pnl_cte  = df_out[df_out['modelo'] == etiq_cte_t].sort_values('market_id')['pnl_final'].values
if len(pnl_bern) == len(pnl_cte):
    diff = pnl_bern - pnl_cte
    t_stat, p_val = sp_stats.ttest_rel(pnl_bern, pnl_cte)
    print('  Todos los mercados (N=%d):' % len(diff))
    print('    Diferencia media: %+.4f USDC  std=%.4f' % (diff.mean(), diff.std()))
    print('    t-stat: %+.3f  p-valor: %.4f' % (t_stat, p_val))
    sig = 'SIGNIFICATIVA (p<0.05)' if p_val < 0.05 else 'NO significativa (p>0.05)'
    print('    Conclusion: %s' % sig)
    print('    Bernoulli > Constante: %d/%d mercados (%d%%)' % (
        (diff > 0).sum(), len(diff), 100*(diff>0).mean()))

# Solo mercados p_media > 0.15 (donde Bernoulli difiere mas de Constante-Media)
sub_bx = df_out[df_out['modelo'] == etiq_bern_g].copy().reset_index(drop=True)
sub_cx = df_out[df_out['modelo'] == etiq_cte_t].copy().reset_index(drop=True)
sub_bx['p_media'] = sub_bx['market_id'].astype(str).map(p_medias)
sub_cx['p_media'] = sub_bx['p_media'].values  # alinear indices
mask_h = sub_bx['p_media'] > 0.15
b_high = sub_bx[mask_h].sort_values('market_id')['pnl_final'].values
c_high = sub_cx[mask_h].sort_values('market_id')['pnl_final'].values
if len(b_high) >= 5:
    t2, p2 = sp_stats.ttest_rel(b_high, c_high)
    diff2  = b_high - c_high
    print()
    print('  Mercados con p_media > 0.15 (N=%d) — donde Bernoulli difiere mas:' % len(b_high))
    print('    Diferencia media: %+.4f USDC  std=%.4f' % (diff2.mean(), diff2.std()))
    print('    t-stat: %+.3f  p-valor: %.4f' % (t2, p2))
    sig2 = 'SIGNIFICATIVA (p<0.05)' if p2 < 0.05 else 'NO significativa (p>0.05)'
    print('    Conclusion: %s' % sig2)

print()
print('=' * 65)
print('Tiempo total: %ds' % (time.time()-t0))
print('Graficos en: %s' % CARPETA_GRAFICOS)
print('CSV en:      %s' % RUTA_SALIDA)
