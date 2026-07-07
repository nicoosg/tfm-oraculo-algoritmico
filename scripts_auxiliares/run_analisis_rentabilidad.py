# -*- coding: utf-8 -*-
"""
Analisis de rentabilidad post-hipotesis.
Parametros: gamma=1.5, eta=0.05, delta_min=0.02, p_min=0.005, Q_MAX=200.
Configs: alpha=0 y alpha=0.05 (sin floor constraint).
Escenarios: clasificacion por fills del simulador (liquidez) y caracteristicas de precio.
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
df_dev     = df_validos.iloc[:n_dev].copy()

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
print(f'Dev: {len(df_dev)} mercados  |  Q_MAX={Q_MAX}  kappa_med={kappa_med:.2f}')

# -- Simulacion: recoger resultados y caracteristicas de mercado --
configs  = [('alpha=0.00', 0.00), ('alpha=0.05', 0.05)]
res_data = {label: {} for label,_ in configs}   # mid -> dict resultado
meta     = {}   # mid -> dict caracteristicas

for _, row in df_dev.iterrows():
    mid     = str(row['market_id'])
    fichero = str(row.get('fichero_oracle',''))
    ruta    = archivos_oracle.get(fichero)
    if not ruta: continue
    try: df_oracle = pd.read_csv(ruta, encoding='utf-8-sig')
    except: continue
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
            if mid not in meta:
                meta[mid] = {'tendencia': tendencia, 'p_mean': p_mean,
                             'gran_salto': gran_salto,
                             'fills_ref': r['fills']}   # fills alpha=0 como ref liquidez
        elif mid not in meta:
            meta[mid] = {'tendencia': tendencia, 'p_mean': p_mean,
                         'gran_salto': gran_salto, 'fills_ref': 0}

# Para los que solo tienen alpha=0.05 en meta, actualizar fills_ref con alpha=0
for mid in meta:
    if mid in res_data['alpha=0.00']:
        meta[mid]['fills_ref'] = res_data['alpha=0.00'][mid]['fills']

def metricas(mids, res):
    vals = [res[m] for m in mids if m in res]
    if not vals: return None
    v   = np.array([x['pnl'] for x in vals]); N = len(v)
    vs  = np.sort(v); n_tail = max(1, int(np.ceil(N*0.10)))
    cvar  = float(np.mean(vs[:n_tail]))
    score = float(np.mean(v)) + cvar
    n_rent = int(np.sum(v > 0))
    sp_tot  = sum(x['pnl_spread'] for x in vals)
    pnl_sum = sum(x['pnl'] for x in vals)
    r_sp  = sp_tot / pnl_sum if pnl_sum != 0 else float('nan')
    fb = sum(x['fills_bid'] for x in vals)
    fa = sum(x['fills_ask'] for x in vals)
    r_ba  = fb / fa if fa > 0 else float('nan')
    fills_med = np.mean([x['fills'] for x in vals])
    return {'N': N, 'PnL': np.mean(v), 'Std': np.std(v), 'CVaR': cvar,
            'Score': score, 'N_rent': n_rent, 'r_sp': r_sp, 'r_ba': r_ba,
            'fills': fills_med}

def fmt(m, key, fmt_str):
    if m is None: return 'N/A'
    v = m[key]
    if v != v: return '—'   # nan
    return fmt_str.format(v)

# =========================================================
# TABLA 1 — resumen global
# =========================================================
all_mids = list(meta.keys())
print(f'\n{"="*96}')
print(f'TABLA 1 — Resumen global | γ=1.5  η=0.05  δ_min=0.02  p_min=0.005  Q_MAX=200  Dev N=116')
print(f'{"="*96}')
print(f'  {"Configuración":<25}  {"N":>3}  {"PnL_med":>8}  {"Std":>7}  {"CVaR":>8}  {"Score":>8}  {"Rent":>5}  {"r_spread":>8}  {"r_bid/ask":>9}  {"Fills":>6}')
print(f'  {"─"*25}  {"─"*3}  {"─"*8}  {"─"*7}  {"─"*8}  {"─"*8}  {"─"*5}  {"─"*8}  {"─"*9}  {"─"*6}')
for label, _ in configs:
    m = metricas(all_mids, res_data[label])
    lbl_display = 'MM puro (α=0.00)' if '0.00' in label else 'Oracle leve (α=0.05)'
    print(f'  {lbl_display:<25}  {m["N"]:3d}  {m["PnL"]:+8.2f}  {m["Std"]:7.2f}  {m["CVaR"]:+8.4f}  {m["Score"]:+8.2f}  {m["N_rent"]:5d}  {m["r_sp"]:8.3f}  {m["r_ba"]:9.3f}  {m["fills"]:6.1f}')

# =========================================================
# TABLA 2 — escenarios  (fills_ref = fills alpha=0)
# =========================================================
fills_ref = {mid: meta[mid]['fills_ref'] for mid in meta}
fills_vals = np.array(list(fills_ref.values()))
print(f'\nDistribucion fills (alpha=0): min={fills_vals.min():.0f}  p25={np.percentile(fills_vals,25):.0f}  med={np.median(fills_vals):.0f}  p75={np.percentile(fills_vals,75):.0f}  max={fills_vals.max():.0f}')
print(f'Alta liq (>3000): {(fills_vals>3000).sum()}   Baja liq (<100): {(fills_vals<100).sum()}')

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
H2 = (f'\n  {"Escenario":<{W}}  {"N":>3}  '
      f'{"PnL α=0":>8}  {"Sc α=0":>8}  {"rSp":>6}  {"rBA":>6}  '
      f'{"PnL α.05":>9}  {"Sc α.05":>8}  {"rSp":>6}  {"rBA":>6}  '
      f'{"Rent":>5}')
SEP = '  ' + '─' * (len(H2.strip('\n'))-2)

print(f'\n{"="*(len(H2.strip(chr(10)))-1)}')
print('TABLA 2 — Análisis por escenarios')
print(f'  rSp = ratio PnL_spread/PnL_total  |  rBA = ratio fills_bid/fills_ask  |  Rent = N mercados rentables (α=0.05)')
print('=' * (len(H2.strip('\n'))-1))
print(H2)
print(SEP)

for esc_label, cond in ESCENARIOS:
    mids_esc = [mid for mid, row in meta.items() if cond(row)]
    N = len(mids_esc)
    m0  = metricas(mids_esc, res_data['alpha=0.00'])
    m05 = metricas(mids_esc, res_data['alpha=0.05'])
    if m0 is None:
        print(f'  {esc_label:<{W}}  {N:3d}  {"N/A":>8}  {"N/A":>8}  {"N/A":>6}  {"N/A":>6}  {"N/A":>9}  {"N/A":>8}  {"N/A":>6}  {"N/A":>6}  {"N/A":>5}')
    else:
        print(f'  {esc_label:<{W}}  {N:3d}  '
              f'{m0["PnL"]:+8.2f}  {m0["Score"]:+8.2f}  {m0["r_sp"]:6.3f}  {m0["r_ba"]:6.3f}  '
              f'{m05["PnL"]:+9.2f}  {m05["Score"]:+8.2f}  {m05["r_sp"]:6.3f}  {m05["r_ba"]:6.3f}  '
              f'{m05["N_rent"]:5d}')
    print(SEP)

print('\nFIN')
