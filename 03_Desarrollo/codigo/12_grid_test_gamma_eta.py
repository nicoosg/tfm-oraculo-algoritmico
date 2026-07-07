"""
SCRIPT 12 — GRID gamma x eta sobre TRAIN (80%)
===============================================
Evalua combinaciones de gamma y eta sobre el 80% de desarrollo.
Delta_min=0.020 y p_min=0.005 fijos (parametros operativos).
Alpha=0.00 (MM puro, definitivo).
Nueva formula: sigma2=s*(1-s), eta_eff tiempo-variable.

Objetivo: identificar valores por defecto de gamma y eta con justificacion empirica.
"""
import pandas as pd
import numpy as np
import os

# ── Params fijos ────────────────────────────────────────────────────────────
DELTA_MIN  = 0.020
P_MIN      = 0.005
ALPHA      = 0.0

GAMMA_GRID = [0.25, 0.50, 1.00, 1.50, 2.00]
ETA_GRID   = [0.010, 0.020, 0.030, 0.050, 0.075, 0.100]

T_MIN_ANIOS        = 1 / 8760
T_MAX_ANIOS        = 2.0
KAPPA_VENTANA_H    = 6
KAPPA_MIN_TRADES   = 3
KAPPA_FALLBACK     = 1.0
C_PAPER            = 1000.0
F_MERCADO          = 0.10
TAM_ORDEN          = 10.0
Q_MAX              = C_PAPER * F_MERCADO

CARPETA_DATOS  = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RESUMEN   = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES    = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_SALIDA    = os.path.join(CARPETA_DATOS, '12_grid_train_gamma_eta.csv')

# ── Modelo ──────────────────────────────────────────────────────────────────

def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta, t_total):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = (1 - s) if q > 0 else (s if q < 0 else 0.0)
    _t_total = t_total if t_total > 0 else t_restante
    eta_eff  = eta / (1.0 + t_restante / _t_total)
    r_raw    = s - q_rel * gamma * sigma2 * t_restante - eta_eff * q_rel * p_riesgo
    kappa_yr = kappa * 8760.0
    delta    = max(gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa_yr),
                   DELTA_MIN)
    bid_raw  = r_raw - delta / 2.0
    ask_raw  = r_raw + delta / 2.0
    bid = None if bid_raw < P_MIN else max(P_MIN, min(1.0 - P_MIN, bid_raw))
    ask = None if ask_raw > 1.0 - P_MIN else max(P_MIN, min(1.0 - P_MIN, ask_raw))
    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {'bid': bid, 'ask': ask}


def simular_mercado(df_oracle, df_trades, gamma, eta):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

    ts_arr   = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm_arr = df_o['precio_yes'].values
    p_bs_arr = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    t_arr    = df_o[col_t].values
    t_total  = float(np.nanmax(t_arr))
    hora_ns  = np.int64(3_600_000_000_000)
    vent_ns  = np.int64(KAPPA_VENTANA_H * hora_ns)

    if df_trades is not None and len(df_trades) > 0:
        orden      = np.argsort(df_trades['timestamp'].values)
        tr_ts      = (df_trades['timestamp'].values[orden] * 1_000_000_000).astype('int64')
        tr_price   = df_trades['price'].values[orden]
        raw_side   = df_trades['side'].values[orden] if 'side' in df_trades.columns else np.full(len(orden), '')
        tr_side    = np.array([str(x).lower() if x else '' for x in raw_side])
        hay_trades = True
    else:
        tr_ts, tr_price, tr_side = np.array([], 'int64'), np.array([], 'float64'), np.array([], object)
        hay_trades = False

    q, cash, kappa = 0.0, 0.0, KAPPA_FALLBACK
    pnl_serie, n_activas, n_buy, n_sell = [], 0, 0, 0

    for i in range(len(df_o)):
        t_rest = t_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm):
            continue
        ts_i = ts_arr[i]
        p_bs = p_bs_arr[i]
        s_blend = ALPHA * p_bs + (1 - ALPHA) * p_pm if not np.isnan(p_bs) else p_pm
        if not np.isnan(p_bs):
            s_blend = max(s_blend, p_pm)
        s      = float(np.clip(s_blend, 1e-6, 1 - 1e-6))
        sigma2 = s * (1.0 - s)

        if hay_trades:
            i0 = np.searchsorted(tr_ts, ts_i - vent_ns, 'left')
            i1 = np.searchsorted(tr_ts, ts_i, 'left')
            if (i1 - i0) >= KAPPA_MIN_TRADES:
                kappa = (i1 - i0) / KAPPA_VENTANA_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, t_total)
        if cot is None:
            pnl_serie.append(cash + q * s)
            continue

        n_activas += 1
        bid, ask = cot['bid'], cot['ask']

        if hay_trades:
            j0 = np.searchsorted(tr_ts, ts_i, 'left')
            j1 = np.searchsorted(tr_ts, ts_i + hora_ns, 'left')
            for j in range(j0, j1):
                p   = tr_price[j]
                sdj = tr_side[j]
                es_v = sdj == 'sell' or sdj == ''
                es_c = sdj == 'buy'  or sdj == ''
                if bid is not None and p <= bid and q < Q_MAX and s >= P_MIN and es_v:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill; n_buy += 1
                    cot2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, t_total)
                    bid  = cot2['bid'] if cot2 else None
                    ask  = cot2['ask'] if cot2 else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - P_MIN and es_c:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill; n_sell += 1
                    cot2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, t_total)
                    bid  = cot2['bid'] if cot2 else None
                    ask  = cot2['ask'] if cot2 else None

        pnl_serie.append(cash + q * s)

    if not pnl_serie:
        return None
    if 'precio_yes' in df_o.columns:
        outcome = float(np.clip(df_o['precio_yes'].iloc[-1], 0.0, 1.0))
        pnl_serie[-1] = cash + q * outcome

    return {'pnl': float(pnl_serie[-1]), 'n_fills': n_buy + n_sell,
            'ratio_buy': n_buy / max(n_buy + n_sell, 1)}


# ── Carga datos ─────────────────────────────────────────────────────────────

print('Cargando datos...')
df_res = pd.read_csv(RUTA_RESUMEN)
df_val = df_res[df_res['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_val.columns:
    df_val = df_val.sort_values('fecha_limite').reset_index(drop=True)
n_dev  = int(len(df_val) * 0.80)
df_test = df_val.iloc[:n_dev].copy()
print(f'Mercados TRAIN (80%): {len(df_test)}')

df_trades_all = pd.read_parquet(RUTA_TRADES)

# ── Grid ────────────────────────────────────────────────────────────────────

total = len(GAMMA_GRID) * len(ETA_GRID)
print(f'Grid: {len(GAMMA_GRID)} gamma x {len(ETA_GRID)} eta = {total} combinaciones\n')

resultados = []

for gi, gamma in enumerate(GAMMA_GRID):
    for ei, eta in enumerate(ETA_GRID):
        pnl_list   = []
        fills_list = []
        for _, fila in df_test.iterrows():
            mid  = str(fila['market_id'])
            fich = fila.get('fichero_oracle', '')
            if not isinstance(fich, str) or not fich:
                continue
            ruta_o = os.path.join(CARPETA_ORACLE, fich)
            if not os.path.exists(ruta_o):
                continue
            df_o  = pd.read_csv(ruta_o, encoding='utf-8-sig')
            df_tr = df_trades_all[df_trades_all['market_id'] == mid]
            res   = simular_mercado(df_o, df_tr if len(df_tr) > 0 else None, gamma, eta)
            if res:
                pnl_list.append(res['pnl'])
                fills_list.append(res['n_fills'])

        if not pnl_list:
            continue
        arr     = np.array(pnl_list)
        cvar_q  = np.percentile(arr, 10)
        cvar_10 = arr[arr <= cvar_q].mean()
        score   = arr.mean() + cvar_10
        resultados.append({
            'gamma': gamma, 'eta': eta,
            'score': round(score, 2),
            'pnl_medio': round(arr.mean(), 2),
            'cvar_10': round(cvar_10, 2),
            'pct_positivos': round((arr > 0).mean(), 3),
            'fills_medio': round(np.mean(fills_list), 0),
            'n_mercados': len(pnl_list)
        })
        n_done = gi * len(ETA_GRID) + ei + 1
        print(f'[{n_done:2d}/{total}] gamma={gamma:.2f} eta={eta:.3f} → Score={score:+.2f}  PnL={arr.mean():+.2f}  CVaR={cvar_10:+.2f}  pos={( arr>0).mean():.0%}')

df_out = pd.DataFrame(resultados).sort_values('score', ascending=False)
df_out.to_csv(RUTA_SALIDA, index=False)

# ── Resumen ─────────────────────────────────────────────────────────────────
print(f'\n{"="*65}')
print('  RESULTADO GRID — gamma x eta (80% TRAIN, nueva formula)')
print(f'{"="*65}')
print(df_out[['gamma','eta','score','pnl_medio','cvar_10','pct_positivos']].to_string(index=False))
print(f'\nMejor combinacion:')
best = df_out.iloc[0]
print(f'  gamma={best.gamma}  eta={best.eta}  Score={best.score:+.2f}  PnL={best.pnl_medio:+.2f}  CVaR={best.cvar_10:+.2f}')
print(f'\nReferencia calibrada (gamma=0.50, eta=0.030): Score train OLD=+167.2 / Score test=+121.84')
print(f'Guardado: {RUTA_SALIDA}')
