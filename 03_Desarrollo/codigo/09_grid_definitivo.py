"""
SCRIPT 09 — GRID DEFINITIVO 4D (gamma x eta x delta_min x p_min)
=================================================================
Grid search definitivo post-Fase 5. Explora rangos extendidos centrados
en el optimo conocido (gamma=2.00, eta=0.150, delta_min=0.05, p_min=0.05).

Mejoras sobre grid v5 y grid bordes:
  - 4D completo: gamma, eta, delta_min y p_min todos variables
  - gamma explorado mas alla de 2.00 (3.00, 4.00, 5.00) — borde superior
  - eta con resolucion fina alrededor de 0.150
  - delta_min con resolucion fina alrededor de 0.05
  - p_min con resolucion fina incluyendo valores <0.02
  - Metrica principal: Score = PnL + CVaR (H-025, no Calmar)
  - CVaR como ES real (media del peor 10%, no cuantil puntual) — fix P5

Total: 5 x 9 x 6 x 6 = 1620 combinaciones
Estimacion: ~5-6 horas (gamma>=2.00 es rapido por spread amplio)

NUNCA ejecutar sobre el 20% test (ya validado). Solo sobre el 80% dev.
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
# PARAMETROS FIJOS
# ---------------------------------------------------------------------------
# alpha=0.0 → MM puro (s(t)=p_PM, sin senal BS)
# alpha=0.25 → MM + oraculo (config calibrada)
ALPHA             = 0.0
T_MIN_ANIOS       = 1/8760
T_MAX_ANIOS       = 2.0
KAPPA_VENTANA_H   = 6
KAPPA_MIN_TRADES  = 3
KAPPA_MIN_FALLBACK = 1.0
C_PAPER           = 1000.0
F_MERCADO         = 0.10
TAM_ORDEN         = 10.0
Q_MAX             = C_PAPER * F_MERCADO   # 100.0 USDC

# ---------------------------------------------------------------------------
# GRIDS — rangos extendidos centrados en el optimo conocido
# ---------------------------------------------------------------------------
# gamma: optimo conocido = 2.00 (borde sup en v5). Se extiende hasta 5.00
# y se incluye 1.50 para verificar que el optimo no baja.
GAMMA_GRID    = [1.50, 2.00, 3.00, 4.00, 5.00]

# eta: optimo conocido = 0.150 (interior en grid bordes). Resolucion fina.
ETA_GRID      = [0.050, 0.075, 0.100, 0.125, 0.150, 0.175, 0.200, 0.250, 0.300]

# delta_min: optimo conocido = 0.05 (interior en v5). Resolucion fina.
DELTA_MIN_GRID = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15]

# p_min: operativo=0.05, calibrado=0.02. Se extiende hasta 0.005 y hasta 0.075.
P_MIN_GRID    = [0.005, 0.010, 0.020, 0.035, 0.050, 0.075]

CARPETA_DATOS    = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RESUMEN_03  = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES      = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_RESULTADOS  = os.path.join(CARPETA_DATOS, f'09_grid_definitivo_alpha{int(ALPHA*100):02d}_resultados.csv')
RUTA_HEATMAP     = os.path.join(CARPETA_DATOS, f'09_grid_definitivo_alpha{int(ALPHA*100):02d}_heatmap.png')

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


def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta, p_min, delta_min,
                          t_total=None):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None
    q_rel     = q / Q_MAX
    p_riesgo  = calcular_p_riesgo(s, q)
    _t_total  = t_total if (t_total is not None and t_total > 0) else t_restante
    eta_eff   = eta / (1.0 + t_restante / _t_total)
    r_raw     = s - q_rel * gamma * sigma2 * t_restante - eta_eff * q_rel * p_riesgo
    kappa_year = kappa * 8760.0
    delta_raw  = gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa_year)
    delta      = max(delta_raw, delta_min)
    bid_raw    = r_raw - delta / 2.0
    ask_raw    = r_raw + delta / 2.0
    bid = None if bid_raw < p_min else max(p_min, min(1.0 - p_min, bid_raw))
    ask = None if ask_raw > 1.0 - p_min else max(p_min, min(1.0 - p_min, ask_raw))
    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {'bid': bid, 'ask': ask}


def simular_mercado(df_oracle, df_trades_mercado, gamma, eta, kappa_fallback, p_min, delta_min):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)

    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

    # Forzar nanosegundos explícitamente — pandas 2.x devuelve microsegundos por defecto
    ts_oracle  = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_bs_arr   = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    p_pm_arr   = df_o['precio_yes'].values
    t_rest_arr = df_o[col_t].values
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)
    ventana_ns = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)

    if df_trades_mercado is not None and len(df_trades_mercado) > 0:
        orden = np.argsort(df_trades_mercado['timestamp'].values)
        trade_ts_ns = (df_trades_mercado['timestamp'].values[orden] * 1_000_000_000).astype('int64')
        trade_price = df_trades_mercado['price'].values[orden]
        if 'side' in df_trades_mercado.columns:
            raw_side = df_trades_mercado['side'].values[orden]
            trade_side = np.array([str(s).lower() if s else '' for s in raw_side])
        else:
            trade_side = np.full(len(orden), '', dtype=object)
        tiene_trades = True
    else:
        tiene_trades = False
        trade_ts_ns = np.array([], dtype='int64')
        trade_price = np.array([], dtype='float64')
        trade_side  = np.array([], dtype=object)

    q, cash, kappa = 0.0, 0.0, kappa_fallback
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

        s_blend = ALPHA * p_bs + (1 - ALPHA) * p_pm if not np.isnan(p_bs) else p_pm
        # P4 fix: floor — el oraculo solo puede subir s, nunca bajar por debajo del mercado
        if not np.isnan(p_bs):
            s_blend = max(s_blend, p_pm)
        s = float(np.clip(s_blend, 1e-6, 1 - 1e-6))
        sigma2 = s * (1 - s)

        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, side='left')
            i1 = np.searchsorted(trade_ts_ns, ts_i,              side='left')
            n_ventana = i1 - i0
            if n_ventana >= KAPPA_MIN_TRADES:
                kappa = n_ventana / KAPPA_VENTANA_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
        if cot is None:
            pnl_serie.append(cash + q * s)
            continue

        n_horas_activas += 1
        bid = cot['bid']
        ask = cot['ask']

        if tiene_trades:
            j0 = np.searchsorted(trade_ts_ns, ts_i,           side='left')
            j1 = np.searchsorted(trade_ts_ns, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p   = trade_price[j]
                sdj = trade_side[j]
                es_venta  = (sdj == 'sell') or (sdj == '')
                es_compra = (sdj == 'buy')  or (sdj == '')
                if bid is not None and p <= bid and q < Q_MAX and s >= p_min and es_venta:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill
                    n_fills_buy += 1
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    if _cot is None:
                        bid = ask = None
                    else:
                        bid = _cot['bid']; ask = _cot['ask']
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - p_min and es_compra:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill
                    n_fills_sell += 1
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    if _cot is None:
                        bid = ask = None
                    else:
                        bid = _cot['bid']; ask = _cot['ask']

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


def ir_local(pnl_serie):
    if len(pnl_serie) < 2:
        return 0.0
    diff = np.diff(pnl_serie)
    std = np.std(diff)
    return float(np.mean(diff) / std) if std > 0 else 0.0


def max_drawdown(pnl_serie):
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


def cvar_es(valores, q=0.10):
    """Expected Shortfall (CVaR): media del peor q-fraccion — fix P5."""
    if not valores:
        return 0.0
    arr = np.sort(valores)
    n_tail = max(1, int(np.ceil(len(arr) * q)))
    return float(np.mean(arr[:n_tail]))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ != "__main__":
    raise ImportError("Este script debe ejecutarse directamente, no importarse.")

n_combos = len(GAMMA_GRID) * len(ETA_GRID) * len(DELTA_MIN_GRID) * len(P_MIN_GRID)

print('=' * 70)
print(f'SCRIPT 09 - GRID DEFINITIVO 4D  [ALPHA={ALPHA}  {"MM puro" if ALPHA==0 else "MM+oraculo"}]')
print(f'GAMMA_GRID     = {GAMMA_GRID}')
print(f'ETA_GRID       = {ETA_GRID}')
print(f'DELTA_MIN_GRID = {DELTA_MIN_GRID}')
print(f'P_MIN_GRID     = {P_MIN_GRID}')
print(f'Total combinaciones: {n_combos}')
print(f'Metrica principal: Score = PnL + CVaR  (H-025)')
print(f'Resultados -> {RUTA_RESULTADOS}')
print('=' * 70)
t0 = time.time()

df_resumen = pd.read_csv(RUTA_RESUMEN_03)
df_validos = df_resumen[df_resumen['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_validos.columns:
    df_validos = df_validos.sort_values('fecha_limite').reset_index(drop=True)
n_dev  = int(len(df_validos) * 0.80)
df_dev = df_validos.iloc[:n_dev].copy()
print(f'Mercados desarrollo (80%): {len(df_dev)}')

_trade_cols_disponibles = pd.read_parquet(RUTA_TRADES).columns.tolist()
_trade_cols = [c for c in ['market_id', 'timestamp', 'price', 'side'] if c in _trade_cols_disponibles]
df_trades_all = pd.read_parquet(RUTA_TRADES, columns=_trade_cols)
if 'side' not in df_trades_all.columns:
    print('AVISO: cache sin columna side — filtrado de fills por lado desactivado')
grupos_trades = {str(mid): g.reset_index(drop=True)
                 for mid, g in df_trades_all.groupby('market_id')}
print(f'Trades cargados: {len(df_trades_all):,}')

kappa_por_mercado = {}
for mid, g in df_trades_all.groupby('market_id'):
    n_trades = len(g)
    duracion_h = max(KAPPA_VENTANA_H, (g['timestamp'].max() - g['timestamp'].min()) / 3600.0)
    kappa_por_mercado[str(mid)] = max(KAPPA_MIN_FALLBACK, n_trades / duracion_h)

kappa_vals = list(kappa_por_mercado.values())
print(f'Kappa per-mercado: mediana={np.median(kappa_vals):.2f}  '
      f'p10={np.percentile(kappa_vals,10):.2f}  p90={np.percentile(kappa_vals,90):.2f} trades/hora')

archivos_oracle = {os.path.basename(f): f
                   for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}

print(f'\nIniciando grid: {n_combos} combinaciones')
print(f'Referencia actual: gamma=2.00 eta=0.150 delta_min=0.05 p_min=0.05 -> Score=+66.8')
print('-' * 70)

resultados = []
idx = 0

for gamma in GAMMA_GRID:
    for delta_min in DELTA_MIN_GRID:
        for p_min_val in P_MIN_GRID:
            for eta in ETA_GRID:
                idx += 1
                t_combo = time.time()

                pnl_finales       = []
                irs               = []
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

                    kappa_fb = kappa_por_mercado.get(market_id, np.median(kappa_vals))

                    res = simular_mercado(df_oracle, grupos_trades.get(market_id),
                                          gamma, eta, kappa_fb, p_min_val, delta_min)
                    if res is None or len(res['pnl_serie']) < 2:
                        continue

                    pnl_serie = res['pnl_serie']
                    pnl_finales.append(pnl_serie[-1])
                    irs.append(ir_local(pnl_serie))
                    drawdowns.append(max_drawdown(pnl_serie))

                    n_buy  = res['n_fills_buy']
                    n_sell = res['n_fills_sell']
                    n_fills = n_buy + n_sell
                    fills_buy_total.append(n_buy)
                    fills_sell_total.append(n_sell)
                    fills_totales.append(n_fills)

                    if res['n_horas_total'] > 0:
                        horas_activas_pct.append(res['n_horas_activas'] / res['n_horas_total'])

                n_m = len(pnl_finales)
                ir_local_medio   = float(np.mean(irs))           if irs          else 0.0
                pnl_medio        = float(np.mean(pnl_finales))   if pnl_finales  else 0.0
                pnl_mediana      = float(np.median(pnl_finales)) if pnl_finales  else 0.0
                pct_positivos    = float(np.mean([p > 0 for p in pnl_finales])) if pnl_finales else 0.0
                cvar_10          = cvar_es(pnl_finales, q=0.10)
                score_val        = pnl_medio + cvar_10
                drawdown_medio   = float(np.mean(drawdowns))     if drawdowns    else 0.0
                drawdown_max_val = float(np.max(drawdowns))      if drawdowns    else 0.0
                fills_medio      = float(np.mean(fills_totales)) if fills_totales else 0.0
                pct_activas      = float(np.mean(horas_activas_pct)) if horas_activas_pct else 0.0
                calmar_val       = (pnl_medio / abs(cvar_10)) if cvar_10 != 0 else 0.0

                total_buy  = sum(fills_buy_total)
                total_sell = sum(fills_sell_total)
                ratio_bs   = total_buy / (total_buy + total_sell) if (total_buy + total_sell) > 0 else np.nan

                pnl_fill_pares = [(pnl_finales[i], fills_totales[i])
                                  for i in range(n_m) if fills_totales[i] > 0]
                pnl_por_fill = float(np.mean([p / f for p, f in pnl_fill_pares])) if pnl_fill_pares else np.nan

                resultados.append({
                    'gamma':             gamma,
                    'eta':               eta,
                    'delta_min':         delta_min,
                    'p_min':             p_min_val,
                    'score':             round(score_val, 4),
                    'pnl_medio':         round(pnl_medio, 4),
                    'cvar_10':           round(cvar_10, 4),
                    'calmar':            round(calmar_val, 4),
                    'ir_local_medio':    round(ir_local_medio, 4),
                    'pnl_mediana':       round(pnl_mediana, 4),
                    'pct_positivos':     round(pct_positivos, 3),
                    'drawdown_medio':    round(drawdown_medio, 4),
                    'drawdown_max':      round(drawdown_max_val, 4),
                    'ratio_fills_bs':    round(ratio_bs, 4) if not np.isnan(ratio_bs) else None,
                    'pnl_por_fill':      round(pnl_por_fill, 4) if not np.isnan(pnl_por_fill) else None,
                    'pct_horas_activas': round(pct_activas, 4),
                    'fills_medio':       round(fills_medio, 2),
                    'n_mercados':        n_m,
                })

                # Guardar checkpoint cada 50 combos
                if idx % 50 == 0:
                    pd.DataFrame(resultados).to_csv(RUTA_RESULTADOS, index=False, encoding='utf-8-sig')

                elapsed  = time.time() - t_combo
                restante = (time.time() - t0) / idx * (n_combos - idx)
                ratio_str = f'{ratio_bs:.2f}' if not np.isnan(ratio_bs) else 'nan'
                print(f'[{idx:>4}/{n_combos}] g={gamma:.2f} e={eta:.3f} d={delta_min:.2f} p={p_min_val:.3f}  '
                      f'Score={score_val:+.1f}  PnL={pnl_medio:+.1f}  CVaR={cvar_10:+.1f}  '
                      f'%pos={100*pct_positivos:.0f}%  ({elapsed:.0f}s, ~{restante/60:.0f}min rest.)')

df_grid = pd.DataFrame(resultados)
df_grid.to_csv(RUTA_RESULTADOS, index=False, encoding='utf-8-sig')
print(f'\nResultados guardados: {RUTA_RESULTADOS}')

# ---------------------------------------------------------------------------
# RESULTADOS FINALES
# ---------------------------------------------------------------------------
print('\n' + '=' * 70)
print('TOP 10 COMBINACIONES POR SCORE (PnL + CVaR):')
top10 = df_grid.nlargest(10, 'score')[
    ['gamma', 'eta', 'delta_min', 'p_min', 'score', 'pnl_medio', 'cvar_10', 'pct_positivos', 'fills_medio']
]
for _, r in top10.iterrows():
    print(f'  g={r["gamma"]:.2f} e={r["eta"]:.3f} d={r["delta_min"]:.2f} p={r["p_min"]:.3f}  '
          f'Score={r["score"]:+.2f}  PnL={r["pnl_medio"]:+.1f}  CVaR={r["cvar_10"]:+.1f}  '
          f'%pos={100*r["pct_positivos"]:.0f}%  fills={r["fills_medio"]:.1f}')

print(f'\nREFERENCIA (grid bordes alpha=0.25, operativo):')
print('  g=2.00 e=0.150 d=0.05 p=0.050  Score=+66.8  PnL=+80.5  CVaR=-13.7  %pos=83%')
print(f'  (este grid usa alpha={ALPHA}  — {"MM puro sin oraculo" if ALPHA==0 else "MM+oraculo BS"})')

mejor = df_grid.loc[df_grid['score'].idxmax()]
print(f'\nMEJOR POR SCORE:')
print(f'  gamma={mejor["gamma"]:.2f}  eta={mejor["eta"]:.3f}  delta_min={mejor["delta_min"]:.2f}  p_min={mejor["p_min"]:.3f}')
print(f'  Score={mejor["score"]:+.4f}  PnL={mejor["pnl_medio"]:+.2f}  CVaR={mejor["cvar_10"]:+.2f}')
print(f'  %pos={100*mejor["pct_positivos"]:.0f}%  fills={mejor["fills_medio"]:.1f}')

t_total = time.time() - t0
print(f'\nTiempo total: {t_total/3600:.2f}h ({t_total/60:.1f} min)')
print('=' * 70)

# ---------------------------------------------------------------------------
# HEATMAPS — slices 2D en el mejor gamma y delta_min
# ---------------------------------------------------------------------------
try:
    gamma_best  = mejor['gamma']
    dmin_best   = mejor['delta_min']

    df_slice = df_grid[(df_grid['gamma'] == gamma_best) & (df_grid['delta_min'] == dmin_best)]

    if len(df_slice) > 0:
        tabla_score = df_slice.pivot(index='eta', columns='p_min', values='score')
        tabla_pnl   = df_slice.pivot(index='eta', columns='p_min', values='pnl_medio')
        tabla_cvar  = df_slice.pivot(index='eta', columns='p_min', values='cvar_10')
        tabla_ppos  = df_slice.pivot(index='eta', columns='p_min', values='pct_positivos')

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Grid Definitivo — gamma={gamma_best:.2f}, delta_min={dmin_best:.2f}\n'
                     f'(slice en optimos; {n_combos} combos totales)', fontsize=13)

        kws = dict(annot=True, fmt='.1f', linewidths=0.5)
        sns.heatmap(tabla_score, ax=axes[0,0], cmap='RdYlGn', **kws)
        axes[0,0].set_title('Score = PnL + CVaR  [PRINCIPAL]')

        sns.heatmap(tabla_pnl, ax=axes[0,1], cmap='RdYlGn', **kws)
        axes[0,1].set_title('PnL medio (USDC/mercado)')

        sns.heatmap(tabla_cvar, ax=axes[1,0], cmap='RdYlGn_r', **kws)
        axes[1,0].set_title('CVaR 10% (menor es mejor en abs)')

        kws2 = dict(annot=True, fmt='.0%', linewidths=0.5)
        sns.heatmap(tabla_ppos, ax=axes[1,1], cmap='RdYlGn', **kws2)
        axes[1,1].set_title('% mercados positivos')

        plt.tight_layout()
        plt.savefig(RUTA_HEATMAP, dpi=120, bbox_inches='tight')
        print(f'Heatmap guardado: {RUTA_HEATMAP}')
        plt.close()
except Exception as e:
    print(f'Heatmap error (no critico): {e}')
