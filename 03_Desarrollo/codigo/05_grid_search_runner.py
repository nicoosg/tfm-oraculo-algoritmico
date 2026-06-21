"""
SCRIPT 05 — RUNNER DEL GRID SEARCH γ × η
=========================================
Ejecuta el grid search 5x5 sobre el 80% de desarrollo y guarda todas las
metricas por separado (sin score compuesto) para analisis independiente.

Metricas por combinacion (gamma, eta):
  - sharpe_medio       : Sharpe ratio del PnL hora a hora, media entre mercados
  - pnl_medio          : PnL final medio por mercado (USDC)
  - pnl_mediana        : Mediana del PnL final (menos sensible a outliers)
  - pct_positivos      : Fraccion de mercados con PnL final > 0
  - cvar_10            : CVaR al 10%: media del peor 10% de PnL finales
  - drawdown_medio     : Drawdown maximo medio intra-mercado (USDC)
  - drawdown_max       : Peor drawdown individual entre todos los mercados
  - ratio_fills_bs     : Ratio buy/sell fills (1.0 = perfectamente balanceado)
  - pnl_por_fill       : PnL final medio / fills medios (rentabilidad por operacion)
  - pct_horas_activas  : Fraccion de horas con cotizacion valida (bid/ask activos)
  - fills_medio        : Numero medio de fills por mercado
  - n_mercados         : Mercados procesados correctamente

Una vez terminado, abrir Notebook 03 en Jupyter: cargara el CSV directamente.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import time
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# PARAMETROS
# ---------------------------------------------------------------------------
ALPHA            = 1.0
P_MIN            = 0.02
T_MIN_ANIOS      = 1/8760
T_MAX_ANIOS      = 2.0
KAPPA_VENTANA_H  = 6
KAPPA_MIN_TRADES = 3
KAPPA_FALLBACK   = 1.0
C_PAPER          = 1000.0
F_MERCADO        = 0.10
TAM_ORDEN        = 10.0
Q_MAX            = C_PAPER * F_MERCADO

GAMMA_GRID = [0.01, 0.05, 0.10, 0.20, 0.50]
ETA_GRID   = [0.01, 0.02, 0.05, 0.10, 0.20]

CARPETA_DATOS   = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE  = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RESUMEN_03 = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES     = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_RESULTADOS = os.path.join(CARPETA_DATOS, '05_grid_search_resultados.csv')
RUTA_HEATMAP    = os.path.join(CARPETA_DATOS, '05_grid_search_heatmap.png')

# ---------------------------------------------------------------------------
# FUNCIONES DEL MODELO
# ---------------------------------------------------------------------------

def calcular_kappa(trades_ventana):
    n = len(trades_ventana)
    if n < KAPPA_MIN_TRADES:
        return None
    return n / KAPPA_VENTANA_H


def calcular_p_riesgo(s, q):
    if q > 0:   return 1.0 - s
    elif q < 0: return s
    return 0.0


def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = calcular_p_riesgo(s, q)
    r     = s - q_rel * gamma * sigma2 * t_restante - eta * q_rel * p_riesgo
    r     = float(np.clip(r, P_MIN, 1.0 - P_MIN))
    delta = gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa)
    bid = max(P_MIN, min(1.0 - P_MIN, r - delta / 2.0))
    ask = max(P_MIN, min(1.0 - P_MIN, r + delta / 2.0))
    if bid >= ask:
        return None
    return {'bid': bid, 'ask': ask}


def simular_mercado(df_oracle, df_trades_mercado, gamma, eta):
    """
    Devuelve un dict con la serie de PnL y estadisticas de fills/actividad.
    Optimizado: usa np.searchsorted (O log n) en vez de mascaras booleanas (O n).
    """
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)

    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

    # Extraer oracle como arrays numpy (evita overhead de pandas por fila)
    ts_oracle  = df_o['ts'].values.astype('int64')       # ns desde epoch
    p_bs_arr   = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    p_pm_arr   = df_o['precio_yes'].values
    t_rest_arr = df_o[col_t].values
    hora_ns    = np.int64(3_600_000_000_000)              # 1 hora en nanosegundos
    ventana_ns = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)

    if df_trades_mercado is not None and len(df_trades_mercado) > 0:
        # Trades como arrays numpy ordenados para searchsorted
        trade_ts_ns = (df_trades_mercado['timestamp'].values * 1_000_000_000).astype('int64')
        trade_ts_ns = np.sort(trade_ts_ns)
        trade_price = df_trades_mercado['price'].values[np.argsort(
            df_trades_mercado['timestamp'].values)]
        tiene_trades = True
    else:
        tiene_trades = False
        trade_ts_ns = np.array([], dtype='int64')
        trade_price = np.array([], dtype='float64')

    q, cash, kappa = 0.0, 0.0, KAPPA_FALLBACK
    pnl_serie       = []
    n_horas_total   = 0
    n_horas_activas = 0
    n_fills_buy     = 0
    n_fills_sell    = 0

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]
        p_pm   = p_pm_arr[i]

        if np.isnan(t_rest) or np.isnan(p_pm):
            continue

        n_horas_total += 1
        ts_i = ts_oracle[i]
        p_bs = p_bs_arr[i]

        s = float(np.clip(
            ALPHA * p_bs + (1 - ALPHA) * p_pm if not np.isnan(p_bs) else p_pm,
            1e-6, 1 - 1e-6
        ))
        sigma2 = s * (1 - s)

        if tiene_trades:
            # Kappa: trades en ventana [ts-6h, ts) via searchsorted O(log n)
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, side='left')
            i1 = np.searchsorted(trade_ts_ns, ts_i,              side='left')
            n_ventana = i1 - i0
            if n_ventana >= KAPPA_MIN_TRADES:
                kappa = n_ventana / KAPPA_VENTANA_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta)
        if cot is None:
            pnl_serie.append(cash + q * s)
            continue

        n_horas_activas += 1
        bid, ask = cot['bid'], cot['ask']

        if tiene_trades:
            # Fills: trades en [ts, ts+1h) via searchsorted O(log n)
            j0 = np.searchsorted(trade_ts_ns, ts_i,           side='left')
            j1 = np.searchsorted(trade_ts_ns, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p = trade_price[j]
                if p <= bid and q < Q_MAX and s >= P_MIN:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= fill
                    n_fills_buy += 1
                elif p >= ask and q > -Q_MAX and s <= 1.0 - P_MIN:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += fill
                    n_fills_sell += 1

        pnl_serie.append(cash + q * s)

    if not pnl_serie:
        return None

    if 'precio_yes' in df_o.columns:
        outcome = float(np.clip(df_o['precio_yes'].iloc[-1], 0.0, 1.0))
        pnl_serie[-1] = cash + q * outcome

    return {
        'pnl_serie':       pnl_serie,
        'n_fills_buy':     n_fills_buy,
        'n_fills_sell':    n_fills_sell,
        'n_horas_total':   n_horas_total,
        'n_horas_activas': n_horas_activas,
    }


def sharpe_ratio(pnl_serie):
    if len(pnl_serie) < 2:
        return 0.0
    retornos = np.diff(pnl_serie)
    std = np.std(retornos)
    return float(np.mean(retornos) / std) if std > 0 else 0.0


def max_drawdown(pnl_serie):
    """Maximo descenso desde un pico hasta un valle posterior."""
    arr = np.array(pnl_serie)
    pico = arr[0]
    dd_max = 0.0
    for v in arr:
        if v > pico:
            pico = v
        dd = pico - v
        if dd > dd_max:
            dd_max = dd
    return float(dd_max)


def cvar(valores, q=0.10):
    """CVaR al nivel q: media del peor q% de los valores."""
    if not valores:
        return 0.0
    arr = np.sort(valores)
    n_tail = max(1, int(np.ceil(len(arr) * q)))
    return float(np.mean(arr[:n_tail]))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

print('=' * 65)
print('SCRIPT 05 - GRID SEARCH gamma x eta  (metricas completas)')
print('=' * 65)
t0 = time.time()

df_resumen = pd.read_csv(RUTA_RESUMEN_03)
df_validos = df_resumen[df_resumen['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_validos.columns:
    df_validos = df_validos.sort_values('fecha_limite').reset_index(drop=True)
n_dev  = int(len(df_validos) * 0.80)
df_dev = df_validos.iloc[:n_dev].copy()
print(f'Mercados desarrollo (80%): {len(df_dev)}')

df_trades_all = pd.read_parquet(RUTA_TRADES, columns=['market_id', 'timestamp', 'price'])
grupos_trades = {str(mid): g.reset_index(drop=True)
                 for mid, g in df_trades_all.groupby('market_id')}
print(f'Trades cargados: {len(df_trades_all):,}')

archivos_oracle = {os.path.basename(f): f
                   for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}

n_combos = len(GAMMA_GRID) * len(ETA_GRID)
print(f'Grid: {n_combos} combinaciones\n' + '-' * 65)

resultados = []
idx = 0

for gamma in GAMMA_GRID:
    for eta in ETA_GRID:
        idx += 1
        t_combo = time.time()

        pnl_finales       = []
        sharpes           = []
        drawdowns         = []
        fills_buy_total   = []
        fills_sell_total  = []
        horas_activas_pct = []
        fills_totales     = []

        for _, row in df_dev.iterrows():
            market_id   = str(row['market_id'])
            fichero     = str(row.get('fichero_oracle', ''))
            ruta_oracle = archivos_oracle.get(fichero)
            if not ruta_oracle:
                continue
            try:
                df_oracle = pd.read_csv(ruta_oracle, encoding='utf-8-sig')
            except Exception:
                continue

            res = simular_mercado(df_oracle, grupos_trades.get(market_id), gamma, eta)
            if res is None or len(res['pnl_serie']) < 2:
                continue

            pnl_serie = res['pnl_serie']
            pnl_finales.append(pnl_serie[-1])
            sharpes.append(sharpe_ratio(pnl_serie))
            drawdowns.append(max_drawdown(pnl_serie))

            n_buy  = res['n_fills_buy']
            n_sell = res['n_fills_sell']
            n_fills = n_buy + n_sell
            fills_buy_total.append(n_buy)
            fills_sell_total.append(n_sell)
            fills_totales.append(n_fills)

            if res['n_horas_total'] > 0:
                horas_activas_pct.append(res['n_horas_activas'] / res['n_horas_total'])

        # --- Metricas agregadas ---
        n_m = len(pnl_finales)

        sharpe_medio      = float(np.mean(sharpes))      if sharpes      else 0.0
        pnl_medio         = float(np.mean(pnl_finales))  if pnl_finales  else 0.0
        pnl_mediana       = float(np.median(pnl_finales)) if pnl_finales else 0.0
        pct_positivos     = float(np.mean([p > 0 for p in pnl_finales])) if pnl_finales else 0.0
        cvar_10           = cvar(pnl_finales, q=0.10)
        drawdown_medio    = float(np.mean(drawdowns))    if drawdowns    else 0.0
        drawdown_max_val  = float(np.max(drawdowns))     if drawdowns    else 0.0
        fills_medio       = float(np.mean(fills_totales)) if fills_totales else 0.0
        pct_activas       = float(np.mean(horas_activas_pct)) if horas_activas_pct else 0.0

        # Ratio B/S: 1.0 = perfectamente balanceado; 0 o inf = todo un lado
        total_buy  = sum(fills_buy_total)
        total_sell = sum(fills_sell_total)
        if total_buy + total_sell > 0:
            ratio_bs = total_buy / (total_buy + total_sell)  # [0,1]; 0.5 = equilibrado
        else:
            ratio_bs = np.nan

        # PnL por fill (solo mercados con al menos 1 fill)
        pnl_fill_pares = [(pnl_finales[i], fills_totales[i])
                          for i in range(n_m) if fills_totales[i] > 0]
        if pnl_fill_pares:
            pnl_por_fill = float(np.mean([p / f for p, f in pnl_fill_pares]))
        else:
            pnl_por_fill = np.nan

        resultados.append({
            'gamma':            gamma,
            'eta':              eta,
            'sharpe_medio':     round(sharpe_medio, 4),
            'pnl_medio':        round(pnl_medio, 4),
            'pnl_mediana':      round(pnl_mediana, 4),
            'pct_positivos':    round(pct_positivos, 3),
            'cvar_10':          round(cvar_10, 4),
            'drawdown_medio':   round(drawdown_medio, 4),
            'drawdown_max':     round(drawdown_max_val, 4),
            'ratio_fills_bs':   round(ratio_bs, 4) if not np.isnan(ratio_bs) else None,
            'pnl_por_fill':     round(pnl_por_fill, 4) if not np.isnan(pnl_por_fill) else None,
            'pct_horas_activas': round(pct_activas, 4),
            'fills_medio':      round(fills_medio, 2),
            'n_mercados':       n_m,
        })

        elapsed  = time.time() - t_combo
        restante = (time.time() - t0) / idx * (n_combos - idx)
        print(f'[{idx:>2}/{n_combos}] g={gamma:.2f} e={eta:.2f}  '
              f'Sharpe={sharpe_medio:+.3f}  PnL={pnl_medio:+.1f}  '
              f'%pos={100*pct_positivos:.0f}%  CVaR={cvar_10:+.1f}  '
              f'DD={drawdown_medio:.1f}  B/(B+S)={ratio_bs:.2f}  '
              f'({elapsed:.0f}s, ~{restante/60:.0f}min rest.)')

df_grid = pd.DataFrame(resultados)
df_grid.to_csv(RUTA_RESULTADOS, index=False, encoding='utf-8-sig')
print(f'\nResultados guardados: {RUTA_RESULTADOS}')

# Resumen de la mejor combinacion segun cada metrica individual
print('\n' + '=' * 65)
print('MEJOR COMBINACION POR CADA METRICA:')
metricas_max = ['sharpe_medio', 'pnl_medio', 'pnl_mediana', 'pct_positivos', 'pnl_por_fill', 'pct_horas_activas']
metricas_min = ['cvar_10', 'drawdown_medio', 'drawdown_max']
for m in metricas_max:
    if df_grid[m].notna().any():
        fila = df_grid.loc[df_grid[m].idxmax()]
        print(f'  {m:<22} -> g={fila["gamma"]:.2f} e={fila["eta"]:.2f}  ({fila[m]:+.4f})')
for m in metricas_min:
    if df_grid[m].notna().any():
        fila = df_grid.loc[df_grid[m].idxmin()]
        print(f'  {m:<22} -> g={fila["gamma"]:.2f} e={fila["eta"]:.2f}  ({fila[m]:+.4f})')
print('=' * 65)

# Heatmaps: uno por metrica
metricas_plot = [
    ('sharpe_medio',      'Sharpe Ratio',                   'RdYlGn', True,  0),
    ('pnl_medio',         'PnL medio (USDC)',               'RdYlGn', True,  0),
    ('pct_positivos',     '% mercados positivos',           'RdYlGn', True,  None),
    ('cvar_10',           'CVaR 10% (↑ menos negativo)',    'RdYlGn', True,  None),
    ('drawdown_medio',    'Drawdown medio (↓ mejor)',       'RdYlGn_r', False, None),
    ('ratio_fills_bs',    'Ratio B/(B+S) [0.5=ideal]',     'RdYlGn', True,  0.5),
    ('pnl_por_fill',      'PnL por fill (USDC)',            'RdYlGn', True,  0),
    ('pct_horas_activas', '% horas con cotizacion activa', 'RdYlGn', True,  None),
]

fig, axes = plt.subplots(2, 4, figsize=(24, 10))
fig.suptitle('Grid Search γ × η — Metricas individuales (80% desarrollo)', fontsize=14)
axes = axes.flatten()

for i, (col, titulo, cmap, high_good, center) in enumerate(metricas_plot):
    if df_grid[col].isna().all():
        axes[i].set_visible(False)
        continue
    tabla = df_grid.pivot(index='gamma', columns='eta', values=col)
    fmt = '.3f' if 'pct' in col or 'ratio' in col else '+.1f'
    sns.heatmap(tabla, ax=axes[i], annot=True, fmt=fmt,
                cmap=cmap, center=center,
                xticklabels=[f'η={v}' for v in ETA_GRID],
                yticklabels=[f'γ={v}' for v in GAMMA_GRID])
    axes[i].set_title(titulo)
    axes[i].set_xlabel('η')
    axes[i].set_ylabel('γ')

plt.tight_layout()
plt.savefig(RUTA_HEATMAP, dpi=150, bbox_inches='tight')
print(f'Heatmap guardado: {RUTA_HEATMAP}')

total = time.time() - t0
print(f'Tiempo total: {total/3600:.1f}h ({total/60:.0f} min)')
