# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os, glob, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

T_MIN_ANIOS = 1/8760; T_MAX_ANIOS = 2.0
KAPPA_VENTANA_H = 6; KAPPA_MIN_TRADES = 3; KAPPA_MIN_FALLBACK = 1.0
TAM_ORDEN = 10.0
GAMMA_REF = 1.5; DELTA_MIN = 0.02; P_MIN_REF = 0.005; Q_MAX_REF = 100.0

def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, gamma, eta, p_min, delta_min, t_total, Q_MAX):
    if t_rest < T_MIN_ANIOS or t_rest > T_MAX_ANIOS: return None
    if sigma2 <= 0 or kappa <= 0: return None
    q_rel = q / Q_MAX
    p_riesgo = (1.0-s) if q>0 else (s if q<0 else 0.0)
    eta_eff = eta / (1.0 + t_rest / t_total) if t_total > 0 else eta
    r_raw = s - q_rel*gamma*sigma2*t_rest - eta_eff*q_rel*p_riesgo
    kappa_year = kappa * 8760.0
    delta_raw = gamma*sigma2*t_rest + (2.0/gamma)*np.log(1.0 + gamma/kappa_year)
    delta = max(delta_raw, delta_min)
    bid_raw = r_raw - delta/2.0; ask_raw = r_raw + delta/2.0
    bid = None if bid_raw < p_min else max(p_min, min(1.0-p_min, bid_raw))
    ask = None if ask_raw > 1.0-p_min else max(p_min, min(1.0-p_min, ask_raw))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid': bid, 'ask': ask}

def simular(df_oracle, df_trades_merc, gamma, eta, kappa_fallback, p_min, delta_min, Q_MAX):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None: return None, 0
    ts_oracle  = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm_arr   = df_o['precio_yes'].values
    t_rest_arr = df_o[col_t].values
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)
    ventana_ns = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)
    if df_trades_merc is not None and len(df_trades_merc) > 0:
        orden = np.argsort(df_trades_merc['timestamp'].values)
        trade_ts_ns = (df_trades_merc['timestamp'].values[orden]*1e9).astype('int64')
        trade_price = df_trades_merc['price'].values[orden]
        trade_side  = np.array([str(sd).lower() if sd else '' for sd in
                                (df_trades_merc['side'].values[orden]
                                 if 'side' in df_trades_merc.columns
                                 else np.full(len(orden), ''))])
        tiene_trades = True
    else:
        tiene_trades = False
        trade_ts_ns = np.array([], dtype='int64')
        trade_price = np.array([], dtype='float64')
        trade_side  = np.array([], dtype=object)

    q, cash = 0.0, 0.0
    kappa = kappa_fallback
    fills_total = 0

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]; p_pm = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm): continue
        ts_i = ts_oracle[i]
        s = float(np.clip(p_pm, 1e-6, 1-1e-6))
        sigma2 = s*(1-s)
        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, 'left')
            i1 = np.searchsorted(trade_ts_ns, ts_i, 'left')
            if i1-i0 >= KAPPA_MIN_TRADES:
                kappa = (i1-i0) / KAPPA_VENTANA_H
        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa,
                                    gamma, eta, p_min, delta_min, t_total, Q_MAX)
        if cot is None: continue
        bid = cot['bid']; ask = cot['ask']
        if tiene_trades:
            j0 = np.searchsorted(trade_ts_ns, ts_i, 'left')
            j1 = np.searchsorted(trade_ts_ns, ts_i+hora_ns, 'left')
            for j in range(j0, j1):
                p = trade_price[j]; sdj = trade_side[j]
                es_v = (sdj=='sell') or (sdj=='')
                es_c = (sdj=='buy')  or (sdj=='')
                if bid is not None and p<=bid and q<Q_MAX and s>=p_min and es_v:
                    fill=min(TAM_ORDEN, Q_MAX-q); q+=fill; cash-=bid*fill; fills_total+=1
                    c2=calcular_cotizaciones(s,sigma2,float(t_rest),q,kappa,gamma,eta,p_min,delta_min,t_total,Q_MAX)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
                elif ask is not None and p>=ask and q>-Q_MAX and s<=1.0-p_min and es_c:
                    fill=min(TAM_ORDEN, Q_MAX+q); q-=fill; cash+=ask*fill; fills_total+=1
                    c2=calcular_cotizaciones(s,sigma2,float(t_rest),q,kappa,gamma,eta,p_min,delta_min,t_total,Q_MAX)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
    outcome = float(np.clip(df_o['precio_yes'].dropna().iloc[-1], 0.0, 1.0))
    return cash + q * outcome, fills_total

CARPETA = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH = os.path.join(CARPETA, 'trades_raw.parquet')

df_resumen = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_validos = df_resumen[df_resumen['oracle_disponible']==True].copy()
df_validos = df_validos.sort_values('fecha_limite').reset_index(drop=True)
n_dev = int(len(df_validos)*0.80)
df_dev = df_validos.iloc[:n_dev].copy()

_cols = [c for c in ['market_id','timestamp','price','side']
         if c in pd.read_parquet(TRADES_PATH).columns]
df_trades_all = pd.read_parquet(TRADES_PATH, columns=_cols)
grupos_trades = {str(m): g.reset_index(drop=True)
                 for m,g in df_trades_all.groupby('market_id')}

kappa_por_mercado = {}
for mid, g in df_trades_all.groupby('market_id'):
    n = len(g); dur = max(KAPPA_VENTANA_H, (g['timestamp'].max()-g['timestamp'].min())/3600.)
    kappa_por_mercado[str(mid)] = max(KAPPA_MIN_FALLBACK, n/dur)
kappa_vals_med = float(np.median(list(kappa_por_mercado.values())))

archivos_oracle = {os.path.basename(f): f
                   for f in glob.glob(os.path.join(ORACLE_DIR, '*.csv'))}

configs_h4 = [
    ('eta=0.000 (sin proteccion)', 0.000),
    ('eta=0.025',                  0.025),
    ('eta=0.050 [REF optimo]',     0.050),
    ('eta=0.150',                  0.150),
    ('eta=0.300',                  0.300),
]

print(f'Dev: {len(df_dev)} mercados  |  kappa_mediana={kappa_vals_med:.4f}')
print('\n' + '='*80)
print('H4 -- Proteccion por seleccion adversa (eta)')
print('='*80)

for label, eta in configs_h4:
    pnls = []; fills_list = []
    for _, row in df_dev.iterrows():
        mid = str(row['market_id'])
        fichero = str(row.get('fichero_oracle',''))
        ruta = archivos_oracle.get(fichero)
        if not ruta: continue
        try: df_oracle = pd.read_csv(ruta, encoding='utf-8-sig')
        except: continue
        kappa_fb = kappa_por_mercado.get(mid, kappa_vals_med)
        tr = grupos_trades.get(mid)
        pnl, fills = simular(df_oracle, tr, GAMMA_REF, eta, kappa_fb, P_MIN_REF, DELTA_MIN, Q_MAX_REF)
        if pnl is not None:
            pnls.append(pnl); fills_list.append(fills)
    v = np.array(pnls); N = len(v)
    vs = np.sort(v); n_tail = max(1, int(np.ceil(N*0.10)))
    cvar = float(np.mean(vs[:n_tail]))
    score = float(np.mean(v)) + cvar
    fills_med = np.mean(fills_list)
    print(f'  {label:<30}  N={N}  PnL={np.mean(v):+8.4f}  CVaR={cvar:+7.4f}  Score={score:+8.4f}  fills={fills_med:6.1f}')

print('\nFIN')
