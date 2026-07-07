"""
SCRIPT 05 — RUNNER DEL GRID SEARCH 4D gamma x eta x delta_min x p_min (v5)
============================================================================
Grid search 5x5x5x3 = 375 combinaciones sobre el 80% de desarrollo.

NOVEDAD v2: kappa_fallback per-mercado calibrado sobre datos reales.
NOVEDAD v3 (Opcion C): supresion de lado bid/ask en lugar de clip al floor.
NOVEDAD v4: recalculo intra-hora tras cada fill (proteccion vs informados).
NOVEDAD v5 (FIX CRITICO): correccion de unidades de kappa + parametro delta_min.
  - BUG ANTERIOR: kappa en trades/hora pero formula A-S requiere mismas unidades que T-t.
    Con kappa=1 t/h: termino liquidez = 138% → spread absurdo. El grid compensaba
    buscando kappa_mult=0.1 para reducir kappa, pero el error de unidades permanecia.
  - FIX: kappa_year = kappa_hora * 8760. El termino de liquidez pasa a ser ~0.02%
    (practicamnete nulo), y el spread queda dominado por gamma*sigma2*(T-t).
  - NUEVO PARAMETRO delta_min: spread minimo garantizado. Reemplaza kappa_mult en el grid
    porque kappa_mult ya no tiene efecto real sobre el spread con las unidades correctas.
    delta_min protege contra fills adversos cuando (T-t)→0 cerca del vencimiento.

Metricas por combinacion (gamma, eta, delta_min, p_min):
  calmar, ir_local_medio, pnl_medio, pnl_mediana, pct_positivos, cvar_10,
  drawdown_medio, drawdown_max, ratio_fills_bs, pnl_por_fill,
  pct_horas_activas, fills_medio, n_mercados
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
ALPHA            = 0.25  # 25% BS + 75% PM: cotiza cerca del mercado real con algo de senal BS
P_MIN            = 0.05     # operativo: 0.05 (calibrado: 0.02, pero 0.05 protege vs seleccion adversa en extremos)
T_MIN_ANIOS      = 1/8760
T_MAX_ANIOS      = 2.0
KAPPA_VENTANA_H  = 6
KAPPA_MIN_TRADES = 3
KAPPA_MIN_FALLBACK = 1.0   # minimo absoluto del fallback per-mercado (trades/hora)
C_PAPER          = 1000.0
F_MERCADO        = 0.10
TAM_ORDEN        = 10.0
Q_MAX            = C_PAPER * F_MERCADO

GAMMA_GRID      = [0.10, 0.25, 0.50, 1.00, 2.00]   # aversion al riesgo: controla spread = gamma*sigma2*(T-t)
ETA_GRID        = [0.001, 0.005, 0.01, 0.02, 0.05]  # penalizacion inventario cerca del vencimiento
# Spread minimo garantizado: floor que protege cuando gamma*sigma2*(T-t)→0 cerca del vencimiento.
# Reemplaza kappa_mult (eliminado en v5: el termino de liquidez es ~0.02% con unidades correctas).
DELTA_MIN_GRID  = [0.02, 0.05, 0.08, 0.12, 0.20]
# Umbral de mercado unilateral: por debajo no compra YES, por encima de 1-p_min no vende
P_MIN_GRID      = [0.02, 0.05, 0.10]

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


def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta, p_min=P_MIN, delta_min=0.05,
                          t_total=None):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = calcular_p_riesgo(s, q)
    _t_total = t_total if (t_total is not None and t_total > 0) else t_restante
    eta_eff  = eta / (1.0 + t_restante / _t_total)
    # r sin clip: se permite que baje de p_min para activar supresion de bid
    r_raw = s - q_rel * gamma * sigma2 * t_restante - eta_eff * q_rel * p_riesgo
    # Unidades: kappa en trades/hora, t_restante en anos → convertir a trades/ano
    kappa_year = kappa * 8760.0
    delta_raw = gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa_year)
    delta = max(delta_raw, delta_min)  # floor: protege cerca del vencimiento cuando T-t→0
    bid_raw = r_raw - delta / 2.0
    ask_raw = r_raw + delta / 2.0
    # Suprimir lado si el precio reserva queda fuera del rango [p_min, 1-p_min]
    bid = None if bid_raw < p_min else max(p_min, min(1.0 - p_min, bid_raw))
    ask = None if ask_raw > 1.0 - p_min else max(p_min, min(1.0 - p_min, ask_raw))
    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {'bid': bid, 'ask': ask}


def simular_mercado(df_oracle, df_trades_mercado, gamma, eta, kappa_fallback, p_min=P_MIN, delta_min=0.05):
    """
    Devuelve un dict con la serie de PnL y estadisticas de fills/actividad.
    kappa_fallback: valor per-mercado en trades/hora (la conversion a trades/ano ocurre en calcular_cotizaciones).
    delta_min: spread minimo garantizado (buscado en el grid).
    Optimizado: usa np.searchsorted O(log n).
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
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)              # 1 hora en nanosegundos
    ventana_ns = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)

    if df_trades_mercado is not None and len(df_trades_mercado) > 0:
        # Trades como arrays numpy ordenados para searchsorted
        orden = np.argsort(df_trades_mercado['timestamp'].values)
        trade_ts_ns = (df_trades_mercado['timestamp'].values[orden] * 1_000_000_000).astype('int64')
        trade_price = df_trades_mercado['price'].values[orden]
        # side: 'sell' = vendedor cruza bid (fill compra), 'buy' = comprador cruza ask (fill venta)
        if 'side' in df_trades_mercado.columns:
            raw_side = df_trades_mercado['side'].values[orden]
            # normalizar a minusculas; cadena vacia = cache sin side (fallback: permite ambos)
            trade_side = np.array([str(s).lower() if s else '' for s in raw_side])
        else:
            trade_side = np.full(len(orden), '', dtype=object)  # fallback sin side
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
        # Floor: el oráculo solo puede subir s, nunca bajar por debajo del mercado
        if not np.isnan(p_bs):
            s_blend = max(s_blend, p_pm)
        s = float(np.clip(s_blend, 1e-6, 1 - 1e-6))
        sigma2 = s * (1 - s)

        if tiene_trades:
            # Kappa: trades en ventana [ts-6h, ts) via searchsorted O(log n)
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
        bid = cot['bid']  # puede ser None si modelo suprime lado bid
        ask = cot['ask']  # puede ser None si modelo suprime lado ask

        if tiene_trades:
            # Fills: trades en [ts, ts+1h) via searchsorted O(log n)
            j0 = np.searchsorted(trade_ts_ns, ts_i,           side='left')
            j1 = np.searchsorted(trade_ts_ns, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p   = trade_price[j]
                sdj = trade_side[j]  # 'sell', 'buy', o '' (sin dato)
                # H-023: side='sell' = vendedor cruza bid; side='buy' = comprador cruza ask
                es_venta  = (sdj == 'sell') or (sdj == '')  # '' = fallback sin columna side
                es_compra = (sdj == 'buy')  or (sdj == '')
                if bid is not None and p <= bid and q < Q_MAX and s >= p_min and es_venta:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill
                    n_fills_buy += 1
                    # Recalcular con nuevo q: cada fill cambia el inventario y por tanto
                    # r_raw, bid y ask. Esto impide que traders informados consecutivos
                    # en la misma hora se beneficien de cotizaciones obsoletas.
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    if _cot is None:
                        bid = ask = None
                    else:
                        bid = _cot['bid']
                        ask = _cot['ask']
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - p_min and es_compra:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill
                    n_fills_sell += 1
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    if _cot is None:
                        bid = ask = None
                    else:
                        bid = _cot['bid']
                        ask = _cot['ask']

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
    """
    Information Ratio local (por mercado). NO es el Sharpe estandar.
    Formula: mean(diff(PnL_USDC)) / std(diff(PnL_USDC))
    - No esta anualizado (diff es cambio por hora, no retorno % anual)
    - Incluye revalorizacion pasiva de inventario (no solo fills)
    - Sirve unicamente para ranking interno entre combinaciones de parametros
    """
    if len(pnl_serie) < 2:
        return 0.0
    diff = np.diff(pnl_serie)
    std = np.std(diff)
    return float(np.mean(diff) / std) if std > 0 else 0.0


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

if __name__ != "__main__":
    raise ImportError("Este script debe ejecutarse directamente, no importarse.")

print('=' * 65)
print('SCRIPT 05 - GRID SEARCH 4D gamma x eta x delta_min x p_min (v5: fix unidades kappa)')
print('=' * 65)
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

# Kappa fallback per-mercado en trades/HORA (mismas unidades que calcular_kappa)
# calcular_kappa devuelve n/KAPPA_VENTANA_H = trades/hora; aqui calculamos igual:
# total_trades / duracion_total_horas = trades/hora promedio del mercado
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

n_combos = len(GAMMA_GRID) * len(ETA_GRID) * len(DELTA_MIN_GRID) * len(P_MIN_GRID)
print(f'Grid: {len(GAMMA_GRID)}g x {len(ETA_GRID)}e x {len(DELTA_MIN_GRID)}dm x {len(P_MIN_GRID)}p = {n_combos} combinaciones')
print('-' * 65)

resultados = []
idx = 0

for p_min_val in P_MIN_GRID:
    for delta_min_val in DELTA_MIN_GRID:
        for gamma in GAMMA_GRID:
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

                    # Kappa per-mercado en trades/hora (la conversion a t/año ocurre en calcular_cotizaciones)
                    kappa_fb = kappa_por_mercado.get(market_id, np.median(kappa_vals))

                    res = simular_mercado(df_oracle, grupos_trades.get(market_id),
                                          gamma, eta, kappa_fb, p_min_val, delta_min_val)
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

                # --- Metricas agregadas ---
                n_m = len(pnl_finales)

                ir_local_medio    = float(np.mean(irs))          if irs          else 0.0
                pnl_medio         = float(np.mean(pnl_finales))  if pnl_finales  else 0.0
                pnl_mediana       = float(np.median(pnl_finales)) if pnl_finales else 0.0
                pct_positivos     = float(np.mean([p > 0 for p in pnl_finales])) if pnl_finales else 0.0
                cvar_10           = cvar(pnl_finales, q=0.10)
                drawdown_medio    = float(np.mean(drawdowns))    if drawdowns    else 0.0
                drawdown_max_val  = float(np.max(drawdowns))     if drawdowns    else 0.0
                fills_medio       = float(np.mean(fills_totales)) if fills_totales else 0.0
                pct_activas       = float(np.mean(horas_activas_pct)) if horas_activas_pct else 0.0

                # Calmar ratio: contexto historico. ADVERTENCIA: puede tender a infinito
                # cuando CVaR->0 (el bot gestiona inventario muy agresivamente).
                # Metrica principal para ranking: ver 'score' abajo.
                calmar_val = (pnl_medio / abs(cvar_10)) if cvar_10 != 0 else 0.0

                # Score = PnL_medio + CVaR_10% (H-025): metrica principal definitiva.
                # Mismas unidades (USDC/mercado). Tiene pico finito e interpretacion directa:
                # maximo PnL sujeto a restriccion CVaR >= -umbral (umbral = 15 USDC por defecto).
                # Ranking: descartar combos con cvar_10 < -15, luego maximizar pnl_medio.
                score_val = pnl_medio + cvar_10  # equivale a pnl_medio - |cvar_10|

                # Ratio B/S: 1.0 = perfectamente balanceado; 0 o inf = todo un lado
                total_buy  = sum(fills_buy_total)
                total_sell = sum(fills_sell_total)
                if total_buy + total_sell > 0:
                    ratio_bs = total_buy / (total_buy + total_sell)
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
                    'p_min':            p_min_val,
                    'gamma':            gamma,
                    'eta':              eta,
                    'delta_min':        delta_min_val,
                    'score':            round(score_val, 4),
                    'calmar':           round(calmar_val, 4),
                    'ir_local_medio':   round(ir_local_medio, 4),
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
                ratio_str = f'{ratio_bs:.2f}' if not np.isnan(ratio_bs) else 'nan'
                print(f'[{idx:>3}/{n_combos}] p={p_min_val:.2f} g={gamma:.2f} e={eta:.3f} dm={delta_min_val:.2f}  '
                      f'Calmar={calmar_val:+.3f}  PnL={pnl_medio:+.1f}  '
                      f'%pos={100*pct_positivos:.0f}%  CVaR={cvar_10:+.1f}  '
                      f'DD={drawdown_medio:.1f}  B/(B+S)={ratio_str}  '
                      f'({elapsed:.0f}s, ~{restante/60:.0f}min rest.)')

df_grid = pd.DataFrame(resultados)
df_grid.to_csv(RUTA_RESULTADOS, index=False, encoding='utf-8-sig')
print(f'\nResultados guardados: {RUTA_RESULTADOS}')

# Resumen de la mejor combinacion segun cada metrica individual
print('\n' + '=' * 65)
print('MEJOR COMBINACION POR CADA METRICA:')
metricas_max = ['score', 'calmar', 'ir_local_medio', 'pnl_medio', 'pnl_mediana', 'pct_positivos', 'pnl_por_fill', 'pct_horas_activas']
metricas_min = ['cvar_10', 'drawdown_medio', 'drawdown_max']
for m in metricas_max:
    if df_grid[m].notna().any():
        fila = df_grid.loc[df_grid[m].idxmax()]
        print(f'  {m:<22} -> p={fila["p_min"]:.2f} g={fila["gamma"]:.2f} e={fila["eta"]:.3f} dm={fila["delta_min"]:.2f}  ({fila[m]:+.4f})')
for m in metricas_min:
    if df_grid[m].notna().any():
        fila = df_grid.loc[df_grid[m].idxmin()]
        print(f'  {m:<22} -> p={fila["p_min"]:.2f} g={fila["gamma"]:.2f} e={fila["eta"]:.3f} dm={fila["delta_min"]:.2f}  ({fila[m]:+.4f})')
print('=' * 65)

# Heatmaps: una pagina (PNG) por valor de delta_min, mostrando gamma x eta
# Metrica principal: Sharpe y PnL en cada pagina
metricas_plot = [
    ('calmar',         'Calmar (PRINCIPAL)',    'RdYlGn', 0),
    ('pnl_medio',      'PnL medio (USDC)',     'RdYlGn', 0),
    ('pct_positivos',  '% positivos',          'RdYlGn', None),
    ('cvar_10',        'CVaR 10%',             'RdYlGn', None),
    ('drawdown_medio', 'Drawdown medio',        'RdYlGn_r', None),
    ('ratio_fills_bs', 'B/(B+S) [0.5=ideal]',  'RdYlGn', 0.5),
    ('pnl_por_fill',   'PnL/fill',             'RdYlGn', 0),
    ('ir_local_medio', 'IR local (contexto)',  'RdYlGn', 0),
]

for pm in P_MIN_GRID:
    for dm in DELTA_MIN_GRID:
        sub = df_grid[(df_grid['p_min'] == pm) & (df_grid['delta_min'] == dm)]
        if sub.empty:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(24, 10))
        fig.suptitle(f'Grid gamma x eta  |  p_min={pm}  delta_min={dm}',
                     fontsize=13)
        axes = axes.flatten()

        for i, (col, titulo, cmap, center) in enumerate(metricas_plot):
            if sub[col].isna().all():
                axes[i].set_visible(False)
                continue
            tabla = sub.pivot(index='gamma', columns='eta', values=col)
            fmt = '.3f' if 'pct' in col or 'ratio' in col else '+.2f'
            sns.heatmap(tabla, ax=axes[i], annot=True, fmt=fmt,
                        cmap=cmap, center=center,
                        xticklabels=[f'e={v}' for v in ETA_GRID],
                        yticklabels=[f'g={v}' for v in GAMMA_GRID])
            axes[i].set_title(titulo)
            axes[i].set_xlabel('eta')
            axes[i].set_ylabel('gamma')

        plt.tight_layout()
        ruta_png = RUTA_HEATMAP.replace('.png', f'_p{pm}_dm{dm}.png')
        plt.savefig(ruta_png, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Heatmap guardado: {ruta_png}')

total = time.time() - t0
print(f'Tiempo total: {total/3600:.1f}h ({total/60:.0f} min)')
