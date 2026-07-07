# -*- coding: utf-8 -*-
"""
Extrae PnL por mercado para los 5 mejores combos del grid definitivo.
Replica exactamente la logica de 09_grid_definitivo.py (alpha=0).
"""
import pandas as pd
import numpy as np
import os, glob, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

# -- Parametros fijos (identicos a 09_grid_definitivo.py) --
ALPHA = 0.0; T_MIN_ANIOS = 1/8760; T_MAX_ANIOS = 2.0
KAPPA_VENTANA_H = 6; KAPPA_MIN_TRADES = 3; KAPPA_MIN_FALLBACK = 1.0
C_PAPER = 1000.0; F_MERCADO = 0.10; TAM_ORDEN = 10.0; Q_MAX = 100.0

TOP5 = [
    (1.5, 0.05, 0.02, 0.005),
    (1.5, 0.05, 0.02, 0.010),
    (1.5, 0.05, 0.02, 0.020),
    (1.5, 0.05, 0.02, 0.035),
    (1.5, 0.05, 0.02, 0.050),
]

def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta, p_min, delta_min, t_total=None):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS: return None
    if sigma2 <= 0 or kappa <= 0: return None
    q_rel = q / Q_MAX
    p_riesgo = (1.0 - s) if q > 0 else (s if q < 0 else 0.0)
    _t_total = t_total if (t_total is not None and t_total > 0) else t_restante
    eta_eff = eta / (1.0 + t_restante / _t_total)
    r_raw = s - q_rel * gamma * sigma2 * t_restante - eta_eff * q_rel * p_riesgo
    kappa_year = kappa * 8760.0
    delta_raw = gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa_year)
    delta = max(delta_raw, delta_min)
    bid_raw = r_raw - delta / 2.0; ask_raw = r_raw + delta / 2.0
    bid = None if bid_raw < p_min else max(p_min, min(1.0 - p_min, bid_raw))
    ask = None if ask_raw > 1.0 - p_min else max(p_min, min(1.0 - p_min, ask_raw))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid': bid, 'ask': ask}

def simular_mercado(df_oracle, df_trades_mercado, gamma, eta, kappa_fallback, p_min, delta_min):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None: return None
    ts_oracle  = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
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
    pnl_serie = []
    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]; p_pm = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm): continue
        ts_i = ts_oracle[i]
        s = float(np.clip(p_pm, 1e-6, 1 - 1e-6))
        sigma2 = s * (1 - s)
        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, side='left')
            i1 = np.searchsorted(trade_ts_ns, ts_i,              side='left')
            n_ventana = i1 - i0
            if n_ventana >= KAPPA_MIN_TRADES:
                kappa = n_ventana / KAPPA_VENTANA_H
        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
        if cot is None:
            pnl_serie.append(cash + q * s); continue
        bid = cot['bid']; ask = cot['ask']
        if tiene_trades:
            j0 = np.searchsorted(trade_ts_ns, ts_i,           side='left')
            j1 = np.searchsorted(trade_ts_ns, ts_i + hora_ns, side='left')
            for j in range(j0, j1):
                p = trade_price[j]; sdj = trade_side[j]
                es_venta  = (sdj == 'sell') or (sdj == '')
                es_compra = (sdj == 'buy')  or (sdj == '')
                if bid is not None and p <= bid and q < Q_MAX and s >= p_min and es_venta:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    bid = _cot['bid'] if _cot else None; ask = _cot['ask'] if _cot else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - p_min and es_compra:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    bid = _cot['bid'] if _cot else None; ask = _cot['ask'] if _cot else None
        pnl_serie.append(cash + q * s)
    if not pnl_serie: return None
    outcome = float(np.clip(df_o['precio_yes'].iloc[-1], 0.0, 1.0))
    pnl_serie[-1] = cash + q * outcome
    return pnl_serie[-1]

# -- Cargar datos (igual que grid) --
CARPETA = os.path.join('03_Desarrollo', 'datos')
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH = os.path.join(CARPETA, 'trades_raw.parquet')
RESUMEN_PATH = os.path.join(CARPETA, '03_oracle_resumen.csv')

df_resumen = pd.read_csv(RESUMEN_PATH)
df_validos = df_resumen[df_resumen['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_validos.columns:
    df_validos = df_validos.sort_values('fecha_limite').reset_index(drop=True)
n_dev = int(len(df_validos) * 0.80)
df_dev = df_validos.iloc[:n_dev].copy()
print(f'Mercados dev: {len(df_dev)}')

_trade_cols_disp = pd.read_parquet(TRADES_PATH).columns.tolist()
_trade_cols = [c for c in ['market_id', 'timestamp', 'price', 'side'] if c in _trade_cols_disp]
df_trades_all = pd.read_parquet(TRADES_PATH, columns=_trade_cols)
grupos_trades = {str(mid): g.reset_index(drop=True) for mid, g in df_trades_all.groupby('market_id')}

kappa_por_mercado = {}
for mid, g in df_trades_all.groupby('market_id'):
    n_trades = len(g)
    duracion_h = max(KAPPA_VENTANA_H, (g['timestamp'].max() - g['timestamp'].min()) / 3600.0)
    kappa_por_mercado[str(mid)] = max(KAPPA_MIN_FALLBACK, n_trades / duracion_h)
kappa_vals = list(kappa_por_mercado.values())

archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(ORACLE_DIR, '*.csv'))}

# -- Simulacion top 5 --
print('\n' + '='*70)
print('ANALISIS PER-MERCADO TOP 5 COMBOS')
print('='*70)

for gamma, eta, delta_min, p_min in TOP5:
    pnl_lista = []
    for _, row in df_dev.iterrows():
        market_id = str(row['market_id'])
        fichero = str(row.get('fichero_oracle', ''))
        ruta = archivos_oracle.get(fichero)
        if not ruta: continue
        try:
            df_oracle = pd.read_csv(ruta, encoding='utf-8-sig')
        except Exception:
            continue
        kappa_fb = kappa_por_mercado.get(market_id, np.median(kappa_vals))
        pnl = simular_mercado(df_oracle, grupos_trades.get(market_id), gamma, eta, kappa_fb, p_min, delta_min)
        if pnl is not None:
            pnl_lista.append((market_id, pnl))

    pnl_vals = np.array([x[1] for x in pnl_lista])
    N = len(pnl_vals)
    n_neg = int(np.sum(pnl_vals < 0))
    n_zero = int(np.sum(pnl_vals == 0.0))
    n_pos = int(np.sum(pnl_vals > 0))
    pnl_sorted = np.sort(pnl_vals)
    n_tail = max(1, int(np.ceil(N * 0.10)))
    tail_vals = pnl_sorted[:n_tail]
    cvar = float(np.mean(tail_vals))
    n_tail_neg = int(np.sum(tail_vals < 0))
    score = float(np.mean(pnl_vals)) + cvar

    print(f'\n--- gamma={gamma} eta={eta} delta_min={delta_min} p_min={p_min} ---')
    print(f'  N mercados simulados : {N}')
    print(f'  PnL medio            : {np.mean(pnl_vals):.4f} USDC')
    print(f'  CVaR_10% (ES)        : {cvar:.4f} USDC')
    print(f'  Score                : {score:.4f}')
    print(f'  Mercados PnL > 0     : {n_pos} ({100*n_pos/N:.1f}%)')
    print(f'  Mercados PnL = 0     : {n_zero} ({100*n_zero/N:.1f}%)')
    print(f'  Mercados PnL < 0     : {n_neg} ({100*n_neg/N:.1f}%)')
    print(f'  Cola CVaR ({n_tail} peores): {n_tail_neg} negativos, {n_tail-n_tail_neg} no-negativos')
    print(f'  Valores cola         : {np.round(tail_vals, 4).tolist()}')

print('\nFIN')
