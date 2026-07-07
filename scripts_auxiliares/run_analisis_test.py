# -*- coding: utf-8 -*-
"""
Analisis de rentabilidad sobre el conjunto de TEST (20%, 30 mercados).
Parametros definitivos post-hipotesis: gamma=1.5, eta=0.05, delta_min=0.02,
p_min=0.005, Q_MAX=200. Configs: alpha=0 y alpha=0.05 (sin floor).
Resultados honestos — sin filtrado.
"""
import pandas as pd
import numpy as np
import os, glob, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

T_MIN_ANIOS = 1/8760; T_MAX_ANIOS = 2.0
KAPPA_VENTANA_H = 6; KAPPA_MIN_TRADES = 3; KAPPA_MIN_FALLBACK = 1.0
TAM_ORDEN = 10.0
GAMMA = 1.5; ETA = 0.05; DMIN = 0.02; PMIN = 0.005; Q_MAX = 200.0

def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, t_total):
    if t_rest < T_MIN_ANIOS or t_rest > T_MAX_ANIOS: return None
    if sigma2 <= 0 or kappa <= 0: return None
    q_rel    = q / Q_MAX
    p_riesgo = (1.0-s) if q>0 else (s if q<0 else 0.0)
    eta_eff  = ETA / (1.0 + t_rest / t_total) if t_total > 0 else ETA
    r_raw    = s - q_rel*GAMMA*sigma2*t_rest - eta_eff*q_rel*p_riesgo
    k_year   = kappa * 8760.0
    delta    = max(GAMMA*sigma2*t_rest + (2.0/GAMMA)*np.log(1.0 + GAMMA/k_year), DMIN)
    bid_raw  = r_raw - delta/2.0; ask_raw = r_raw + delta/2.0
    bid = None if bid_raw < PMIN else max(PMIN, min(1.0-PMIN, bid_raw))
    ask = None if ask_raw > 1.0-PMIN else max(PMIN, min(1.0-PMIN, ask_raw))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid': bid, 'ask': ask}

def simular(df_oracle, df_trades_merc, alpha):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None: return None
    ts_arr     = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm_arr   = df_o['precio_yes'].values
    p_bs_arr   = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    t_rest_arr = df_o[col_t].values
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)
    vent_ns    = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)

    if df_trades_merc is not None and len(df_trades_merc) > 0:
        orden       = np.argsort(df_trades_merc['timestamp'].values)
        trade_ts_ns = (df_trades_merc['timestamp'].values[orden]*1e9).astype('int64')
        trade_price = df_trades_merc['price'].values[orden]
        trade_side  = np.array([str(sd).lower() if sd else '' for sd in
                                (df_trades_merc['side'].values[orden]
                                 if 'side' in df_trades_merc.columns
                                 else np.full(len(orden), ''))])
        tiene_trades = True
    else:
        tiene_trades = False
        trade_ts_ns  = np.array([], dtype='int64')
        trade_price  = np.array([], dtype='float64')
        trade_side   = np.array([], dtype=object)

    q, cash, kappa    = 0.0, 0.0, KAPPA_MIN_FALLBACK
    fills_bid = 0; fills_ask = 0
    pnl_spread = 0.0

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]; p_pm = p_pm_arr[i]; p_bs = p_bs_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm): continue
        ts_i = ts_arr[i]
        s_raw = alpha * p_bs + (1.0 - alpha) * p_pm if (alpha > 0 and not np.isnan(p_bs)) else p_pm
        s = float(np.clip(s_raw, 1e-6, 1-1e-6))
        sigma2 = s * (1-s)

        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - vent_ns, 'left')
            i1 = np.searchsorted(trade_ts_ns, ts_i, 'left')
            if i1-i0 >= KAPPA_MIN_TRADES:
                kappa = (i1-i0) / KAPPA_VENTANA_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
        if cot is None: continue
        bid = cot['bid']; ask = cot['ask']

        if tiene_trades:
            j0 = np.searchsorted(trade_ts_ns, ts_i, 'left')
            j1 = np.searchsorted(trade_ts_ns, ts_i+hora_ns, 'left')
            for j in range(j0, j1):
                p = trade_price[j]; sdj = trade_side[j]
                ev = (sdj == 'sell'); ec = (sdj == 'buy')
                if bid is not None and p <= bid and q < Q_MAX and s >= PMIN and ev:
                    fill = min(TAM_ORDEN, Q_MAX-q)
                    q += fill; cash -= bid*fill; fills_bid += 1
                    pnl_spread += (s - bid) * fill
                    c2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                    bid = c2['bid'] if c2 else None; ask = c2['ask'] if c2 else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0-PMIN and ec:
                    fill = min(TAM_ORDEN, Q_MAX+q)
                    q -= fill; cash += ask*fill; fills_ask += 1
                    pnl_spread += (ask - s) * fill
                    c2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                    bid = c2['bid'] if c2 else None; ask = c2['ask'] if c2 else None

    outcome = float(np.clip(df_o['precio_yes'].dropna().iloc[-1], 0.0, 1.0))
    pnl_total = cash + q * outcome
    fills_total = fills_bid + fills_ask
    return {'pnl': pnl_total, 'pnl_spread': pnl_spread, 'pnl_inv': pnl_total - pnl_spread,
            'fills_bid': fills_bid, 'fills_ask': fills_ask, 'fills': fills_total}

# -- Cargar datos --
CARPETA    = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH= os.path.join(CARPETA, 'trades_raw.parquet')

df_resumen = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_validos = df_resumen[df_resumen['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
n_dev      = int(len(df_validos)*0.80)
df_test    = df_validos.iloc[n_dev:].copy()   # <-- TEST SET (20%)

_cols = [c for c in ['market_id','timestamp','price','side']
         if c in pd.read_parquet(TRADES_PATH).columns]
df_trades_all = pd.read_parquet(TRADES_PATH, columns=_cols)
grupos_trades = {str(m): g.reset_index(drop=True) for m,g in df_trades_all.groupby('market_id')}

kappa_pm = {}
for mid, g in df_trades_all.groupby('market_id'):
    dur = max(KAPPA_VENTANA_H, (g['timestamp'].max()-g['timestamp'].min())/3600.)
    kappa_pm[str(mid)] = max(KAPPA_MIN_FALLBACK, len(g)/dur)
kappa_med = float(np.median(list(kappa_pm.values())))

archivos_oracle = {os.path.basename(f): f for f in glob.glob(os.path.join(ORACLE_DIR,'*.csv'))}

print(f'TEST set: {len(df_test)} mercados  |  Q_MAX={Q_MAX}  kappa_med={kappa_med:.2f}')
print(f'Fechas test: {df_test["fecha_limite"].min()} → {df_test["fecha_limite"].max()}')

# -- Simulacion --
configs  = [('alpha=0.00', 0.00), ('alpha=0.05', 0.05)]
res_data = {label: {} for label,_ in configs}
meta     = {}

for _, row in df_test.iterrows():
    mid     = str(row['market_id'])
    fichero = str(row.get('fichero_oracle',''))
    ruta    = archivos_oracle.get(fichero)
    if not ruta:
        print(f'  [WARN] sin oracle: {mid}'); continue
    try: df_oracle = pd.read_csv(ruta, encoding='utf-8-sig')
    except Exception as e:
        print(f'  [WARN] error leyendo {fichero}: {e}'); continue

    kappa_fb = kappa_pm.get(mid, kappa_med)
    tr       = grupos_trades.get(mid)

    pm = df_oracle['precio_yes'].dropna().values
    if len(pm) < 2: continue
    tendencia  = float(pm[-1] - pm[0])
    p_mean     = float(np.mean(pm))
    gran_salto = float(np.max(np.abs(np.diff(pm))))

    for label, alpha in configs:
        r = simular(df_oracle, tr, alpha)
        if r is not None:
            res_data[label][mid] = r
        else:
            print(f'  [WARN] simular retorno None: {mid} alpha={alpha}')

    meta[mid] = {'tendencia': tendencia, 'p_mean': p_mean, 'gran_salto': gran_salto,
                 'fills_ref': res_data['alpha=0.00'].get(mid, {}).get('fills', 0)}

def metricas(mids, res):
    vals = [res[m] for m in mids if m in res]
    if not vals: return None
    v     = np.array([x['pnl'] for x in vals]); N = len(v)
    vs    = np.sort(v); n_tail = max(1, int(np.ceil(N*0.10)))
    cvar  = float(np.mean(vs[:n_tail]))
    score = float(np.mean(v)) + cvar
    n_rent = int(np.sum(v > 0))
    n_neg  = int(np.sum(v < 0))
    sp_tot  = sum(x['pnl_spread'] for x in vals)
    pnl_sum = sum(x['pnl'] for x in vals)
    r_sp  = sp_tot / pnl_sum if abs(pnl_sum) > 1e-9 else float('nan')
    fb = sum(x['fills_bid'] for x in vals)
    fa = sum(x['fills_ask'] for x in vals)
    r_ba  = fb / fa if fa > 0 else float('nan')
    fills_med = np.mean([x['fills'] for x in vals])
    pnl_med_spread = np.mean([x['pnl_spread'] for x in vals])
    pnl_med_inv    = np.mean([x['pnl_inv']    for x in vals])
    return {'N': N, 'PnL': np.mean(v), 'Std': np.std(v), 'CVaR': cvar,
            'Score': score, 'N_rent': n_rent, 'N_neg': n_neg,
            'r_sp': r_sp, 'r_ba': r_ba, 'fills': fills_med,
            'pnl_spread': pnl_med_spread, 'pnl_inv': pnl_med_inv}

# =========================================================
# TABLA 1 — resumen global TEST
# =========================================================
all_mids = list(meta.keys())
print(f'\n{"="*100}')
print(f'TABLA 1 — TEST SET (20%, N={len(all_mids)}) | γ=1.5  η=0.05  δ_min=0.02  p_min=0.005  Q_MAX=200')
print(f'  CVaR_10% calculado sobre {max(1,int(np.ceil(len(all_mids)*0.10)))} mercados (peor decil)')
print(f'{"="*100}')
print(f'  {"Configuración":<25}  {"N":>3}  {"PnL_med":>8}  {"Std":>7}  {"CVaR":>9}  {"Score":>9}  {"Rent":>5}  {"Neg":>4}  {"r_spread":>8}  {"r_bid/ask":>9}  {"Fills":>6}')
print(f'  {"─"*25}  {"─"*3}  {"─"*8}  {"─"*7}  {"─"*9}  {"─"*9}  {"─"*5}  {"─"*4}  {"─"*8}  {"─"*9}  {"─"*6}')
for label, _ in configs:
    m = metricas(all_mids, res_data[label])
    lbl = 'MM puro (α=0.00)' if '0.00' in label else 'Oracle leve (α=0.05)'
    print(f'  {lbl:<25}  {m["N"]:3d}  {m["PnL"]:+8.2f}  {m["Std"]:7.2f}  {m["CVaR"]:+9.4f}  {m["Score"]:+9.2f}  {m["N_rent"]:5d}  {m["N_neg"]:4d}  {m["r_sp"]:8.3f}  {m["r_ba"]:9.3f}  {m["fills"]:6.1f}')

# PnL per market detalle
print(f'\n  PnL por mercado (alpha=0.00):')
pnl_list = sorted([(mid, res_data['alpha=0.00'][mid]['pnl']) for mid in all_mids if mid in res_data['alpha=0.00']], key=lambda x: x[1])
for mid, pnl in pnl_list:
    flag = ' <-- NEGATIVO' if pnl < 0 else ''
    print(f'    {mid}: {pnl:+.4f}{flag}')

# =========================================================
# TABLA 2 — escenarios TEST
# =========================================================
ESCENARIOS = [
    ('Alcista  (tend > +0.10)',   lambda m: m['tendencia'] >  0.10),
    ('Bajista  (tend < -0.10)',   lambda m: m['tendencia'] < -0.10),
    ('Estable  (|tend| < 0.05)', lambda m: abs(m['tendencia']) < 0.05),
    ('Alta liq (fills > 3.000)', lambda m: m['fills_ref'] > 3000),
    ('Baja liq (fills < 100)',   lambda m: m['fills_ref'] < 100),
    ('Gran salto (> 0.20)',       lambda m: m['gran_salto'] > 0.20),
    ('Precio bajo (p̄ < 0.05)',  lambda m: m['p_mean'] < 0.05),
]

W = 26
H2 = (f'  {"Escenario":<{W}}  {"N":>3}  '
      f'{"PnL α=0":>8}  {"Sc α=0":>8}  {"rSp":>6}  {"rBA":>6}  '
      f'{"PnL α.05":>9}  {"Sc α.05":>8}  {"rSp":>6}  {"rBA":>6}  '
      f'{"Rent":>5}  {"Neg":>4}')
SEP = '  ' + '─' * (len(H2)-2)

print(f'\n{"="*(len(H2)-1)}')
print('TABLA 2 — Análisis por escenarios  |  TEST SET')
print(f'  rSp=ratio_spread/pnl_total  rBA=ratio_bid/ask  Rent/Neg=mercados α=0.05')
print('='*(len(H2)-1))
print(H2)
print(SEP)

for esc_label, cond in ESCENARIOS:
    mids_esc = [mid for mid, row in meta.items() if cond(row)]
    N = len(mids_esc)
    m0  = metricas(mids_esc, res_data['alpha=0.00'])
    m05 = metricas(mids_esc, res_data['alpha=0.05'])
    if m0 is None or N == 0:
        print(f'  {esc_label:<{W}}  {N:3d}  {"N/A":>8}  {"N/A":>8}  {"N/A":>6}  {"N/A":>6}  {"N/A":>9}  {"N/A":>8}  {"N/A":>6}  {"N/A":>6}  {"N/A":>5}  {"N/A":>4}')
    else:
        def fs(x): return f'{x:6.3f}' if x == x else '   —  '
        print(f'  {esc_label:<{W}}  {N:3d}  '
              f'{m0["PnL"]:+8.2f}  {m0["Score"]:+8.2f}  {fs(m0["r_sp"])}  {fs(m0["r_ba"])}  '
              f'{m05["PnL"]:+9.2f}  {m05["Score"]:+8.2f}  {fs(m05["r_sp"])}  {fs(m05["r_ba"])}  '
              f'{m05["N_rent"]:5d}  {m05["N_neg"]:4d}')
    print(SEP)

# Distribucion de caracteristicas
print(f'\nDistribucion fills test (alpha=0):')
fv = np.array([meta[m]['fills_ref'] for m in all_mids])
print(f'  min={fv.min():.0f}  p25={np.percentile(fv,25):.0f}  med={np.median(fv):.0f}  p75={np.percentile(fv,75):.0f}  max={fv.max():.0f}')
print(f'  Alta liq (>3000): {(fv>3000).sum()}   Baja liq (<100): {(fv<100).sum()}')

t_arr = np.array([meta[m]['tendencia'] for m in all_mids])
print(f'Tendencias: alcista={( t_arr>0.10).sum()}  bajista={(t_arr<-0.10).sum()}  estable={(np.abs(t_arr)<0.05).sum()}  entre_umbrales={(( np.abs(t_arr)>=0.05)&(np.abs(t_arr)<=0.10)).sum()}')

print(f'\nOutcomes test (precio_yes final):')
for mid in sorted(all_mids):
    ruta = archivos_oracle.get(str(df_test[df_test['market_id']==int(mid)]['fichero_oracle'].values[0]) if len(df_test[df_test['market_id']==int(mid)])>0 else '')
    if ruta is None: continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        pm = df_o['precio_yes'].dropna().values
        outcome = pm[-1] if len(pm) > 0 else np.nan
        pnl0  = res_data['alpha=0.00'].get(mid, {}).get('pnl', np.nan)
        pnl05 = res_data['alpha=0.05'].get(mid, {}).get('pnl', np.nan)
        tend  = meta[mid]['tendencia']
        print(f'  {mid}: outcome={outcome:.3f}  tend={tend:+.3f}  PnL(a0)={pnl0:+.2f}  PnL(a05)={pnl05:+.2f}')
    except: pass

print('\nFIN')
