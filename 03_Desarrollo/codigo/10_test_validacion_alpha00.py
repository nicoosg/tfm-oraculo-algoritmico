"""
TEST 20% con mejores params del grid definitivo (alpha=0).
Usa simular_mercado IDENTICA al script 09 — copiada verbatim.

Params: gamma=1.50, eta=0.050, delta_min=0.02, p_min=0.005, alpha=0.0
"""
import pandas as pd
import numpy as np
import glob, os, math

# ── Params ─────────────────────────────────────────────────────────────────
GAMMA     = 1.50
ETA       = 0.050
DELTA_MIN = 0.02
P_MIN     = 0.005
ALPHA     = 0.0

T_MIN_ANIOS        = 1/8760
T_MAX_ANIOS        = 2.0
KAPPA_VENTANA_H    = 6
KAPPA_MIN_TRADES   = 3
KAPPA_MIN_FALLBACK = 1.0
C_PAPER            = 1000.0
F_MERCADO          = 0.10
TAM_ORDEN          = 10.0
Q_MAX              = C_PAPER * F_MERCADO

CARPETA_DATOS  = r'C:\Users\nico\Desktop\TFM\03_Desarrollo\datos'
CARPETA_ORACLE = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RESUMEN   = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES    = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
RUTA_SALIDA    = os.path.join(CARPETA_DATOS, 'test20_alpha00_resultados.csv')

# ── Funciones identicas a script 09 ────────────────────────────────────────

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
    q_rel      = q / Q_MAX
    p_riesgo   = calcular_p_riesgo(s, q)
    _t_total   = t_total if (t_total is not None and t_total > 0) else t_restante
    eta_eff    = eta / (1.0 + t_restante / _t_total)
    r_raw      = s - q_rel * gamma * sigma2 * t_restante - eta_eff * q_rel * p_riesgo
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
    """Identica a script 09 — NO MODIFICAR."""
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)

    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None:
        return None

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
            raw_side   = df_trades_mercado['side'].values[orden]
            trade_side = np.array([str(s).lower() if s else '' for s in raw_side])
        else:
            trade_side = np.full(len(orden), '', dtype=object)
        tiene_trades = True
    else:
        tiene_trades = False
        trade_ts_ns  = np.array([], dtype='int64')
        trade_price  = np.array([], dtype='float64')
        trade_side   = np.array([], dtype=object)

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
        if not np.isnan(p_bs):
            s_blend = max(s_blend, p_pm)
        s      = float(np.clip(s_blend, 1e-6, 1 - 1e-6))
        sigma2 = s * (1 - s)

        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, side='left')
            i1 = np.searchsorted(trade_ts_ns, ts_i,              side='left')
            if (i1 - i0) >= KAPPA_MIN_TRADES:
                kappa = (i1 - i0) / KAPPA_VENTANA_H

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
                    bid = _cot['bid'] if _cot else None
                    ask = _cot['ask'] if _cot else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - p_min and es_compra:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill
                    n_fills_sell += 1
                    _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total)
                    bid = _cot['bid'] if _cot else None
                    ask = _cot['ask'] if _cot else None

        pnl_serie.append(cash + q * s)

    if not pnl_serie:
        return None

    if 'precio_yes' in df_o.columns:
        outcome = float(np.clip(df_o['precio_yes'].iloc[-1], 0.0, 1.0))
        pnl_serie[-1] = cash + q * outcome

    return {'pnl_serie': pnl_serie, 'n_fills_buy': n_fills_buy,
            'n_fills_sell': n_fills_sell, 'n_horas_total': n_horas_total,
            'n_horas_activas': n_horas_activas}


# ── Carga de datos ──────────────────────────────────────────────────────────
print(f'Params: gamma={GAMMA}  eta={ETA}  delta_min={DELTA_MIN}  p_min={P_MIN}  alpha={ALPHA}')
print('Cargando datos...')

df_res = pd.read_csv(RUTA_RESUMEN)
df_val = df_res[df_res['oracle_disponible'] == True].copy()
if 'fecha_limite' in df_val.columns:
    df_val = df_val.sort_values('fecha_limite').reset_index(drop=True)

n_dev   = int(len(df_val) * 0.80)
df_test = df_val.iloc[n_dev:].copy()
print(f'Mercados TEST (20%): {len(df_test)}')

archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA_ORACLE, '*.csv'))}
df_trades_all   = pd.read_parquet(RUTA_TRADES, columns=['market_id', 'timestamp', 'price', 'side'])
grupos_trades   = {str(mid): g.reset_index(drop=True)
                   for mid, g in df_trades_all.groupby('market_id')}

kappa_por_mercado = {}
for mid, g in df_trades_all.groupby('market_id'):
    dur_h = max(KAPPA_VENTANA_H, (g['timestamp'].max() - g['timestamp'].min()) / 3600.0)
    kappa_por_mercado[str(mid)] = max(KAPPA_MIN_FALLBACK, len(g) / dur_h)
kappa_mediana = float(np.median(list(kappa_por_mercado.values())))

# ── Evaluacion test ─────────────────────────────────────────────────────────
print('\n--- Evaluando TEST 20% ---')
registros = []
for _, row in df_test.iterrows():
    mid     = str(row['market_id'])
    fichero = str(row.get('fichero_oracle', ''))
    ruta    = archivos_oracle.get(fichero)
    if not ruta:
        print(f'  SKIP {mid}: sin oracle')
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
    except Exception as e:
        print(f'  SKIP {mid}: {e}')
        continue

    kappa_fb = kappa_por_mercado.get(mid, kappa_mediana)
    res = simular_mercado(df_o, grupos_trades.get(mid), GAMMA, ETA, kappa_fb, P_MIN, DELTA_MIN)

    if res is None or len(res['pnl_serie']) < 2:
        print(f'  SKIP {mid}: simulacion vacia')
        continue

    pnl    = res['pnl_serie'][-1]
    n_buy  = res['n_fills_buy']
    n_sell = res['n_fills_sell']
    ratio  = n_buy / (n_buy + n_sell) if (n_buy + n_sell) > 0 else float('nan')

    registros.append({'market_id': mid, 'pnl': round(pnl, 4),
                      'n_fills_buy': n_buy, 'n_fills_sell': n_sell,
                      'ratio_buy': round(ratio, 3) if not np.isnan(ratio) else None,
                      'n_horas': res['n_horas_total']})
    print(f'  {mid}: PnL={pnl:+.2f}  fills={n_buy+n_sell}  ratio_buy={ratio:.2f}')

df_out = pd.DataFrame(registros)
df_out.to_csv(RUTA_SALIDA, index=False, encoding='utf-8-sig')

# ── Estadisticas ────────────────────────────────────────────────────────────
arr    = df_out['pnl'].values
n_tail = max(1, math.ceil(len(arr) * 0.10))
cvar   = float(np.sort(arr)[:n_tail].mean())
score  = arr.mean() + cvar

print('\n' + '='*60)
print(f'TEST 20%  —  alpha={ALPHA}  gamma={GAMMA}  eta={ETA}  d={DELTA_MIN}  p={P_MIN}')
print('='*60)
print(f'Mercados evaluados: {len(arr)}')
print(f'PnL medio:   {arr.mean():+.2f} USDC')
print(f'PnL mediana: {np.median(arr):+.2f} USDC')
print(f'PnL std:     {arr.std():.2f} USDC')
print(f'CVaR 10%:    {cvar:+.2f} USDC')
print(f'Score:       {score:+.2f}')
print(f'%pos:        {(arr>0).mean()*100:.0f}%  ({(arr>0).sum()}/{len(arr)})')
print(f'Sharpe:      {arr.mean()/arr.std():+.3f}')
print()
print('Distribucion PnL test:')
for p, v in zip([5,10,25,50,75,90,95], np.percentile(arr, [5,10,25,50,75,90,95])):
    print(f'  p{p:2d}: {v:+.1f} USDC')
print()
print('REFERENCIA (alpha=0.25):')
print('  DEV  Score=+66.8   PnL=+80.5  CVaR=-13.7  %pos=83%')
print('  TEST Score=+11.94  PnL=+37.97 CVaR=-26.03 %pos=57%  Sharpe=+0.432')
print()
print(f'DEV alpha=0:  Score=+156.70  PnL=+156.46  CVaR=+0.24  %pos=96%')
print(f'TEST alpha=0: Score={score:+.2f}  PnL={arr.mean():+.2f}  CVaR={cvar:+.2f}  %pos={(arr>0).mean()*100:.0f}%')
delta_score = (score - 156.70) / 156.70 * 100
print(f'Degradacion Score dev->test: {delta_score:+.1f}%')
print('='*60)
print(f'Resultados guardados: {RUTA_SALIDA}')
