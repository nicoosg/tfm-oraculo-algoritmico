"""
SCRIPT 14 — BASELINE H1 SOLO MERCADOS CON PRECIO ACTIVO
=========================================================
Repite el experimento del script 13, pero FILTRANDO a mercados donde
el precio realmente se mueve:
  Filtro: p_std > 0.05  Y  0.10 < p_mean < 0.90

En el full dataset (N=116): sigma2_Bernoulli_medio = 0.0955 ≈ sigma2_Media
→ el floor delta_min=0.02 absorbe la diferencia entre modelos.

En mercados activos (N=76): sigma2_Bernoulli_medio = 0.1557 >> sigma2_Media = 0.0955
→ diferencia de 63%% → spread Bernoulli es genuinamente mas amplio en p~0.5

Verificacion de volatilidad inyectada:
  Bernoulli:      sigma2 = p_pm(t) * (1 - p_pm(t))   → varía cada hora
  Constante-Med:  sigma2 = 0.0955 (media historica)   → fija todo el mercado
  Constante-Max:  sigma2 = 0.25   (max teorico)       → fija todo el mercado

sigma2 entra en calcular_cotizaciones() via:
  (1) spread: delta = max(GAMMA * sigma2 * (T-t) + log_term, delta_min)
  (2) reserva: r_raw = s - (q/Q)*GAMMA*sigma2*(T-t) - eta_eff*(q/Q)*p_riesgo
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
import os, glob, time, warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# PARAMETROS DEFINITIVOS
# ---------------------------------------------------------------------------
ALPHA     = 0.00
GAMMA     = 0.50
ETA       = 0.050
DELTA_MIN = 0.020
P_MIN     = 0.005
T_MIN     = 1 / 8760
T_MAX     = 2.0
KAPPA_V_H = 6
KAPPA_MIN = 3
KAPPA_FB  = 1.0
TAM_ORDEN = 10.0
Q_MAX     = 100.0

CARPETA_DATOS    = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, 'oracle')
CARPETA_GRAFICOS = os.path.join(os.path.dirname(__file__), '..', '..', '05_Resultados', 'graficos')
RUTA_RESUMEN     = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES      = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_SALIDA      = os.path.join(CARPETA_DATOS, '14_baseline_activos_resultados.csv')
os.makedirs(CARPETA_GRAFICOS, exist_ok=True)


# ---------------------------------------------------------------------------
# MOTOR
# ---------------------------------------------------------------------------
def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, t_total):
    if t_rest < T_MIN or t_rest > T_MAX or sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = (1.0 - s) if q > 0 else (s if q < 0 else 0.0)
    eta_eff  = ETA / (1.0 + t_rest / (t_total if t_total > 0 else t_rest))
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
    return {'bid': bid, 'ask': ask, 'delta': delta, 'sigma2_used': sigma2}


def simular_mercado(df_oracle, df_trades, sigma2_mode, sigma2_fijo=None):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

    # FIX timestamps: pandas 2.0+ devuelve datetime64[us], trades en nanosegundos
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
        raw_s = df_trades['side'].values[orden] if 'side' in df_trades.columns else None
        t_s   = np.array([str(s).lower() if s else '' for s in raw_s]) if raw_s is not None \
                else np.full(len(orden), '', dtype=object)
        tiene = True
    else:
        t_ts = np.array([], dtype='int64')
        t_p  = np.array([], dtype='float64')
        t_s  = np.array([], dtype=object)
        tiene = False

    q, cash, kappa = 0.0, 0.0, KAPPA_FB
    n_buy = n_sell = 0
    spreads = []
    sigma2_log = []   # registro de sigma2 usada cada hora → para verificacion

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm):
            continue
        p_pm_c = float(np.clip(p_pm, 1e-6, 1 - 1e-6))

        # SIGMA2: esta es la unica diferencia entre modelos
        if sigma2_mode == 'bernoulli':
            sigma2 = p_pm_c * (1.0 - p_pm_c)
        else:
            sigma2 = float(sigma2_fijo)
        sigma2_log.append(sigma2)

        if tiene:
            ts_i = ts_arr[i]
            n_v = np.searchsorted(t_ts, ts_i, side='left') - \
                  np.searchsorted(t_ts, ts_i - vent_ns, side='left')
            if n_v >= KAPPA_MIN:
                kappa = n_v / KAPPA_V_H

        cot = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
        if cot is None:
            continue

        spreads.append(cot['delta'])
        bid, ask = cot['bid'], cot['ask']

        if tiene:
            ts_i = ts_arr[i]
            j0 = np.searchsorted(t_ts, ts_i,           side='left')
            j1 = np.searchsorted(t_ts, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p  = t_p[j]
                sd = t_s[j]
                ev = (sd == 'sell') or (sd == '')
                ec = (sd == 'buy')  or (sd == '')
                if bid is not None and p <= bid and q < Q_MAX and p_pm_c >= P_MIN and ev:
                    f = min(TAM_ORDEN, Q_MAX - q)
                    q += f; cash -= bid * f; n_buy += 1
                    _c = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
                    bid = _c['bid'] if _c else None
                    ask = _c['ask'] if _c else None
                elif ask is not None and p >= ask and q > -Q_MAX and p_pm_c <= 1 - P_MIN and ec:
                    f = min(TAM_ORDEN, Q_MAX + q)
                    q -= f; cash += ask * f; n_sell += 1
                    _c = calcular_cotizaciones(p_pm_c, sigma2, float(t_rest), q, kappa, t_total)
                    bid = _c['bid'] if _c else None
                    ask = _c['ask'] if _c else None

    if not sigma2_log:
        return None

    outcome   = float(np.clip(df_oracle['precio_yes'].iloc[-1], 0.0, 1.0))
    pnl_cash  = cash
    pnl_inv   = q * outcome
    pnl_final = pnl_cash + pnl_inv

    return {
        'pnl_final':    pnl_final,
        'pnl_cash':     pnl_cash,
        'pnl_inv':      pnl_inv,
        'q_final':      q,
        'outcome':      outcome,
        'n_fills':      n_buy + n_sell,
        'n_buy':        n_buy,
        'n_sell':       n_sell,
        'spread_medio': float(np.mean(spreads)) if spreads else np.nan,
        'sigma2_medio': float(np.mean(sigma2_log)),  # verificacion
        'sigma2_std':   float(np.std(sigma2_log)),
    }


def cvar(vals, q=0.10):
    if not vals:
        return 0.0
    arr = np.sort(vals)
    return float(np.mean(arr[:max(1, int(np.ceil(len(arr)*q)))]))


# ---------------------------------------------------------------------------
# CARGA DE DATOS
# ---------------------------------------------------------------------------
print('=' * 65)
print('SCRIPT 14 — BASELINE H1 EN MERCADOS CON PRECIO ACTIVO')
print('=' * 65)
t0 = time.time()

df_res = pd.read_csv(RUTA_RESUMEN)
df_val = df_res[df_res['oracle_disponible'] == True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)].copy()

df_trades_all = pd.read_parquet(RUTA_TRADES, columns=['market_id','timestamp','price','side'])
grupos = {str(mid): g.reset_index(drop=True) for mid, g in df_trades_all.groupby('market_id')}
archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}

# ---------------------------------------------------------------------------
# FILTRO: solo mercados con precio activo
# ---------------------------------------------------------------------------
print('\nCalculando estadisticos de precio por mercado...')
stats_precio = {}
for _, row in df_dev.iterrows():
    mid  = str(row['market_id'])
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p = df_o['precio_yes'].dropna().values
        stats_precio[mid] = {
            'p_mean': p.mean(),
            'p_std':  p.std(),
        }
    except:
        pass

# Filtro: p_std > 0.05 Y 0.10 < p_mean < 0.90
ids_activos = {mid for mid, s in stats_precio.items()
               if s['p_std'] > 0.05 and 0.10 < s['p_mean'] < 0.90}

df_dev_activo = df_dev[df_dev['market_id'].astype(str).isin(ids_activos)].copy()
print(f'Mercados totales dev set:  {len(df_dev)}')
print(f'Mercados ACTIVOS (filtro): {len(df_dev_activo)}')
print(f'Filtro: p_std > 0.05 AND 0.10 < p_mean < 0.90')

# sigma2 medio en mercados activos
s2_activos = [p_pm_c*(1-p_pm_c) for mid, s in stats_precio.items()
              if mid in ids_activos
              for p_pm_c in [np.clip(s['p_mean'], 1e-6, 1-1e-6)]]

# Calcular SIGMA2_MEDIO en los mercados activos (para el baseline constante)
sigma2_vals = []
for _, row in df_dev_activo.iterrows():
    ruta = archivos_oracle.get(str(row.get('fichero_oracle', '')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p = np.clip(df_o['precio_yes'].dropna().values, 1e-6, 1-1e-6)
        sigma2_vals.extend((p * (1-p)).tolist())
    except:
        pass

SIGMA2_MEDIO = float(np.mean(sigma2_vals))
SIGMA2_MAX   = 0.25
print(f'\nsigma2 medio en mercados ACTIVOS: {SIGMA2_MEDIO:.4f}')
print(f'sigma2 medio en TODOS los mercados (referencia): 0.0955')
print(f'sigma2 maximo teorico: {SIGMA2_MAX:.4f}')
print(f'-> Con precio activo, sigma2_Bernoulli promedio es {SIGMA2_MEDIO:.4f}, muy diferente de 0.0955')

# ---------------------------------------------------------------------------
# 3 MODELOS
# ---------------------------------------------------------------------------
MODELOS = [
    ('bernoulli',  None,         'H1 — Bernoulli sigma2=p(1-p)'),
    ('constante',  SIGMA2_MEDIO, f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}'),
    ('constante',  SIGMA2_MAX,   f'Baseline-Max sigma2={SIGMA2_MAX:.2f}'),
]

resultados = []
for mode, s2_fijo, etiqueta in MODELOS:
    print(f'\n--- {etiqueta} ---')
    pnl_list, fills_list, spreads_list, s2_list = [], [], [], []
    ok = 0

    for _, row in df_dev_activo.iterrows():
        mid  = str(row['market_id'])
        ruta = archivos_oracle.get(str(row.get('fichero_oracle', '')))
        if not ruta:
            continue
        try:
            df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        except:
            continue

        res = simular_mercado(df_o, grupos.get(mid), mode, s2_fijo)
        if res is None:
            continue

        pnl_list.append(res['pnl_final'])
        fills_list.append(res['n_fills'])
        spreads_list.append(res['spread_medio'])
        s2_list.append(res['sigma2_medio'])

        resultados.append({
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
            'sigma2_medio': round(res['sigma2_medio'], 5),
            'p_mean':       round(stats_precio[mid]['p_mean'], 4),
            'p_std':        round(stats_precio[mid]['p_std'], 4),
        })
        ok += 1

    pnl_medio = np.mean(pnl_list) if pnl_list else 0
    cv10 = cvar(pnl_list)
    print(f'  OK: {ok}  PnL_medio: {pnl_medio:+.3f}  CVaR10: {cv10:+.3f}  '
          f'Score: {pnl_medio+cv10:+.3f}  Fills: {np.mean(fills_list):.0f}  '
          f'Spread: {np.nanmean(spreads_list):.4f}  sigma2_usado: {np.mean(s2_list):.4f}')

df_out = pd.DataFrame(resultados)
df_out.to_csv(RUTA_SALIDA, index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------------------
# ANALISIS ESTADISTICO
# ---------------------------------------------------------------------------
etiq_bern = 'H1 — Bernoulli sigma2=p(1-p)'
etiq_cte  = f'Baseline-Media sigma2={SIGMA2_MEDIO:.4f}'
etiq_max  = f'Baseline-Max sigma2={SIGMA2_MAX:.2f}'

def metricas(df, etiqueta):
    sub = df[df['modelo'] == etiqueta]
    pnls  = sub['pnl_final'].dropna().tolist()
    fills = sub['n_fills'].dropna().tolist()
    pm    = np.mean(pnls)  if pnls else 0
    cv    = cvar(pnls)     if pnls else 0
    pp    = 100 * np.mean([p > 0 for p in pnls]) if pnls else 0
    fm    = np.mean(fills) if fills else 0
    pc    = sub['pnl_cash'].mean()
    pi    = sub['pnl_inv'].mean()
    s2    = sub['sigma2_medio'].mean()
    return pm, cv, pm+cv, pp, fm, pc, pi, s2

print('\n' + '=' * 75)
print('RESULTADOS EN MERCADOS ACTIVOS (N=%d, p_std>0.05, p_mean en [0.1,0.9])' % len(df_dev_activo))
print('=' * 75)
print('%-38s %+8s %+8s %+8s %5s %6s  %+9s %+8s  %8s' % (
    'Modelo','PnL','CVaR10%','Score','%pos','Fills','PnL_cash','PnL_inv','sigma2_X'))
print('-' * 90)
for mode, s2_fijo, etiqueta in MODELOS:
    pm, cv, sc, pp, fm, pc, pi, s2 = metricas(df_out, etiqueta)
    tag = '<- TFM' if mode == 'bernoulli' else ''
    print('%-38s %+8.3f %+8.3f %+8.3f %4.1f%% %6.1f  %+9.3f %+8.3f  %8.5f  %s' % (
        etiqueta[:38], pm, cv, sc, pp, fm, pc, pi, s2, tag))

# Test estadistico H1 pareado
print()
pnl_b = df_out[df_out['modelo']==etiq_bern].sort_values('market_id')['pnl_final'].values
pnl_c = df_out[df_out['modelo']==etiq_cte ].sort_values('market_id')['pnl_final'].values
if len(pnl_b) == len(pnl_c):
    diff  = pnl_b - pnl_c
    t1, p1 = sp_stats.ttest_rel(pnl_b, pnl_c)
    print('TEST H1 (Bernoulli vs Constante-Media, N=%d mercados activos):' % len(diff))
    print('  diff_media=%.4f USDC  std=%.4f  t=%.3f  p=%.4f' % (diff.mean(), diff.std(), t1, p1))
    sig = 'SIGNIFICATIVA (p<0.05)' if p1 < 0.05 else 'no significativa (p>0.05)'
    print('  -> %s' % sig)
    print('  Bernoulli > Constante: %d/%d (%d%%)' % ((diff>0).sum(), len(diff), 100*(diff>0).mean()))

# Verificacion: sigma2 realmente diferente entre modelos?
print()
print('VERIFICACION DE SIGMA2 INYECTADA:')
sub_b = df_out[df_out['modelo']==etiq_bern]
sub_c = df_out[df_out['modelo']==etiq_cte]
sub_m = df_out[df_out['modelo']==etiq_max]
print('  Bernoulli:     sigma2_medio_usado = %.5f  std=%.5f  (varia hora a hora)' % (
    sub_b['sigma2_medio'].mean(), sub_b['sigma2_medio'].std()))
print('  Constante-Med: sigma2_medio_usado = %.5f  std=%.5f  (fijo=%.5f)' % (
    sub_c['sigma2_medio'].mean(), sub_c['sigma2_medio'].std(), SIGMA2_MEDIO))
print('  Constante-Max: sigma2_medio_usado = %.5f  std=%.5f  (fijo=%.5f)' % (
    sub_m['sigma2_medio'].mean(), sub_m['sigma2_medio'].std(), SIGMA2_MAX))
print()
print('  Spread medio comparado:')
print('    Bernoulli:     %.4f' % sub_b['spread_medio'].mean())
print('    Constante-Med: %.4f' % sub_c['spread_medio'].mean())
print('    Constante-Max: %.4f' % sub_m['spread_medio'].mean())
print()
print('  => Spread_Bernoulli / Spread_Media = %.2fx' % (sub_b['spread_medio'].mean() / sub_c['spread_medio'].mean()))
print('     Con sigma2 63%% mayor, el spread Bernoulli DEBERIA ser mas ancho.')
print('     Si el ratio spread es ~1.0, el floor delta_min=0.02 sigue dominando.')
print('     Si el ratio spread es >1.0, la diferencia de sigma2 si se traduce en comportamiento distinto.')

# ---------------------------------------------------------------------------
# GRAFICOS
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Baseline H1 — Solo mercados con precio activo\n'
             '(p_std>0.05, 0.10<p_mean<0.90, N=%d mercados)' % len(df_dev_activo), fontsize=12)

COLORES = {'H1 — Bernoulli sigma2=p(1-p)': '#2196F3',
           etiq_cte: '#FF9800',
           etiq_max: '#F44336'}

# Subplot 1: Distribucion PnL
for j, etiqueta in enumerate([etiq_bern, etiq_cte, etiq_max]):
    ax = axes[0][j]
    sub = df_out[df_out['modelo']==etiqueta]['pnl_final'].dropna()
    ax.hist(sub, bins=20, color=COLORES[etiqueta], edgecolor='white', alpha=0.85)
    ax.axvline(sub.mean(), color='black', lw=2, ls='--', label=f'Media: {sub.mean():+.2f}')
    ax.axvline(0, color='grey', lw=1)
    ax.set_title(f'{etiqueta[:20]}\nMedia={sub.mean():+.2f}')
    ax.set_xlabel('PnL (USDC)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Subplot 2: Metricas comparadas
metricas_nombres = ['PnL medio\n(USDC)', 'CVaR 10%\n(USDC)', 'Score\n(PnL+CVaR)', 'Fills\nmedio', 'Spread\nmedio']
etiquetas_plot   = ['Bernoulli\np(1-p)', f'Cte.\n{SIGMA2_MEDIO:.3f}', 'Cte.\n0.25']
colores_plot     = [COLORES[e] for _, _, e in MODELOS]
vals_mets = []
for mode, s2_fijo, etiqueta in MODELOS:
    pm, cv, sc, pp, fm, pc, pi, s2x = metricas(df_out, etiqueta)
    vals_mets.append([pm, cv, sc, fm, df_out[df_out['modelo']==etiqueta]['spread_medio'].mean()])

for col_i, (nombre, ax) in enumerate(zip(metricas_nombres, axes[1])):
    vals   = [vals_mets[j][col_i] for j in range(3)]
    barras = ax.bar(etiquetas_plot, vals, color=colores_plot, edgecolor='white', width=0.5)
    ax.axhline(0, color='black', lw=0.8)
    for bar, v in zip(barras, vals):
        y = v + abs(max(vals)-min(vals)) * 0.03 if abs(max(vals)-min(vals)) > 0 else 0.01
        ax.text(bar.get_x()+bar.get_width()/2, y, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_title(nombre)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
ruta_g = os.path.join(CARPETA_GRAFICOS, '14_baseline_activos.png')
plt.savefig(ruta_g, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nGrafico guardado: {ruta_g}')
print('CSV guardado: %s' % RUTA_SALIDA)
print('Tiempo total: %ds' % (time.time()-t0))
