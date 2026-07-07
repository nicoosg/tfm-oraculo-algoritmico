# -*- coding: utf-8 -*-
"""
Análisis trimmed (sin outliers 5% superior e inferior) para train y test.
Parametros definitivos: gamma=1.5, eta=0.05, delta_min=0.02, p_min=0.005, Q_MAX=200.
Configs: alpha=0.00 y alpha=0.05.
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd, numpy as np
from scipy import stats
import os, glob, warnings; warnings.filterwarnings('ignore')
os.chdir(r'C:\Users\nico\Desktop\TFM')

# ── Parámetros ───────────────────────────────────────────────────────────────
GAMMA=1.5; ETA=0.05; DMIN=0.02; PMIN=0.005; Q_MAX=200.0
T_MIN=1.0/8760; T_MAX=2.0
KAPPA_VH=6; KAPPA_MIN=3; TAM=10.0
TRIM_PCT = 0.05     # porcentaje a eliminar por cada cola (5%)

CARPETA    = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH= os.path.join(CARPETA, 'trades_raw.parquet')

# ── Cargar datos ─────────────────────────────────────────────────────────────
df_res  = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_val  = df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
n_dev   = int(len(df_val)*0.80)

df_trades = pd.read_parquet(TRADES_PATH, columns=['market_id','timestamp','price','side'])
grupos    = {str(m): g.reset_index(drop=True) for m,g in df_trades.groupby('market_id')}

kappa_pm = {}
for m,g in df_trades.groupby('market_id'):
    dur = max(KAPPA_VH, (g['timestamp'].max()-g['timestamp'].min())/3600.0)
    kappa_pm[str(m)] = max(1.0, len(g)/dur)
kappa_med = float(np.median(list(kappa_pm.values())))

archs = {os.path.basename(f):f for f in glob.glob(os.path.join(ORACLE_DIR,'*.csv'))}

# ── Cotizaciones A-S adaptado ─────────────────────────────────────────────────
def cotizaciones(s, sig2, t, q, kappa, t_total):
    if t < T_MIN or t > T_MAX or sig2 <= 0 or kappa <= 0: return None
    qr   = q/Q_MAX
    pr   = (1-s) if q>0 else (s if q<0 else 0.0)
    ee   = ETA/(1+t/t_total) if t_total>0 else ETA
    r    = s - qr*GAMMA*sig2*t - ee*qr*pr
    k_yr = kappa*8760.0
    dl   = max(GAMMA*sig2*t + (2.0/GAMMA)*np.log(1+GAMMA/k_yr), DMIN)
    bid  = None if r-dl/2 < PMIN else max(PMIN, min(1-PMIN, r-dl/2))
    ask  = None if r+dl/2 > 1-PMIN else max(PMIN, min(1-PMIN, r+dl/2))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid':bid,'ask':ask}

# ── Simulación por mercado ───────────────────────────────────────────────────
def simular(row, alpha):
    mid   = str(row['market_id'])
    ruta  = archs.get(str(row.get('fichero_oracle','')))
    if not ruta: return None
    try: df_o = pd.read_csv(ruta, encoding='utf-8-sig')
    except: return None
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if not col_t: return None

    ts_arr  = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm    = df_o['precio_yes'].values
    p_bs    = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    t_arr   = df_o[col_t].values
    t_tot   = float(np.nanmax(t_arr))
    hora_ns = np.int64(3_600_000_000_000)
    vent_ns = np.int64(KAPPA_VH*3_600_000_000_000)

    tr = grupos.get(mid)
    if tr is not None and len(tr) > 0:
        od  = np.argsort(tr['timestamp'].values)
        tts = (tr['timestamp'].values[od]*1e9).astype('int64')
        tpr = tr['price'].values[od]
        tsd = np.array([str(s).lower() for s in tr['side'].values[od]])
        has = True
    else:
        has=False; tts=np.array([],dtype='int64')
        tpr=np.array([],dtype='float64'); tsd=np.array([],dtype=object)

    q=0.0; cash=0.0; kappa=kappa_pm.get(mid,kappa_med)
    fills_bid=0; fills_ask=0; pnl_sp=0.0

    for i in range(len(df_o)):
        tr_i=t_arr[i]; pp=p_pm[i]; pb=p_bs[i]
        if np.isnan(tr_i) or np.isnan(pp): continue
        ts_i=ts_arr[i]
        s_raw = alpha*pb + (1-alpha)*pp if (alpha>0 and not np.isnan(pb)) else pp
        s = float(np.clip(s_raw, 1e-6, 1-1e-6))
        sig2 = s*(1-s)
        if has:
            i0=np.searchsorted(tts,ts_i-vent_ns,'left')
            i1=np.searchsorted(tts,ts_i,'left')
            if i1-i0>=KAPPA_MIN: kappa=(i1-i0)/KAPPA_VH
        ct = cotizaciones(s, sig2, float(tr_i), q, kappa, t_tot)
        if ct is None: continue
        bid=ct['bid']; ask=ct['ask']
        if has:
            j0=np.searchsorted(tts,ts_i,'left')
            j1=np.searchsorted(tts,ts_i+hora_ns,'left')
            for j in range(j0,j1):
                p=tpr[j]; sdj=tsd[j]
                if bid is not None and p<=bid and q<Q_MAX and s>=PMIN and sdj=='sell':
                    fill=min(TAM,Q_MAX-q); q+=fill; cash-=bid*fill; fills_bid+=1
                    pnl_sp+=(s-bid)*fill
                    c2=cotizaciones(s,sig2,float(tr_i),q,kappa,t_tot)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
                elif ask is not None and p>=ask and q>-Q_MAX and s<=1-PMIN and sdj=='buy':
                    fill=min(TAM,Q_MAX+q); q-=fill; cash+=ask*fill; fills_ask+=1
                    pnl_sp+=(ask-s)*fill
                    c2=cotizaciones(s,sig2,float(tr_i),q,kappa,t_tot)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None

    oc  = float(np.clip(df_o['precio_yes'].dropna().iloc[-1], 0.0, 1.0))
    pnl = cash + q*oc
    return {'market_id':mid, 'pnl':pnl, 'pnl_spread':pnl_sp,
            'pnl_inv':pnl-pnl_sp, 'fills':fills_bid+fills_ask}

# ── Ejecutar simulaciones ─────────────────────────────────────────────────────
ALPHAS = [(0.00, 'α=0.00'), (0.05, 'α=0.05')]
sets   = [('TRAIN', df_val.iloc[:n_dev]), ('TEST', df_val.iloc[n_dev:])]

resultados = {}
for set_name, df_set in sets:
    resultados[set_name] = {}
    for alpha, albl in ALPHAS:
        print(f'  Simulando {set_name} {albl} ({len(df_set)} mercados)...')
        lst = []
        for _, row in df_set.iterrows():
            r = simular(row, alpha)
            if r is not None: lst.append(r)
        resultados[set_name][albl] = lst

# ── Métricas (con y sin trimming) ─────────────────────────────────────────────
def metricas(lst, label='', trim_pct=0.0):
    v_all = np.array([x['pnl'] for x in lst])
    N_orig = len(v_all)

    if trim_pct > 0:
        n_trim = max(1, int(np.floor(N_orig * trim_pct)))
        idx_sort = np.argsort(v_all)
        keep     = idx_sort[n_trim:-n_trim]   # quitar bottom n_trim y top n_trim
        v = v_all[keep]
        sp_arr = np.array([lst[i]['pnl_spread'] for i in keep])
    else:
        v = v_all
        sp_arr = np.array([x['pnl_spread'] for x in lst])
        keep = np.arange(N_orig)

    N = len(v)
    n_tail = max(1, int(np.ceil(N*0.10)))
    vs     = np.sort(v)
    cvar   = float(np.mean(vs[:n_tail]))
    score  = float(np.mean(v)) + cvar
    pnl_sp_sum = float(sp_arr.sum())
    pnl_sum    = float(v.sum())
    r_sp   = pnl_sp_sum/pnl_sum if abs(pnl_sum)>1e-9 else float('nan')
    n_rent = int(np.sum(v>0))
    n_neg  = int(np.sum(v<0))
    worst_mids = [(lst[i]['market_id'], v_all[i]) for i in np.argsort(v_all)[:3]]

    return {
        'N_orig': N_orig, 'N_trim': N, 'n_trim_each': int(np.floor(N_orig*trim_pct)) if trim_pct>0 else 0,
        'label': label,
        'PnL': float(np.mean(v)), 'Std': float(np.std(v)),
        'CVaR': cvar, 'Score': score,
        'N_rent': n_rent, 'N_neg': n_neg,
        'r_sp': r_sp,
        'worst': worst_mids,
        'v_all': v_all,
        'v_trim': v,
    }

# ── Imprimir resultados ────────────────────────────────────────────────────────
print('\n')
print('='*100)
print(f'ANÁLISIS TRIMMED (eliminando {int(TRIM_PCT*100)}% superior + {int(TRIM_PCT*100)}% inferior por PnL)')
print(f'Parámetros: γ=1.5  η=0.05  δ_min=0.02  p_min=0.005  Q_MAX=200')
print('='*100)

for alpha, albl in ALPHAS:
    print(f'\n{"─"*100}')
    print(f'  CONFIG: {albl}')
    print(f'{"─"*100}')

    r_tr_full  = metricas(resultados['TRAIN'][albl], 'TRAIN full',  trim_pct=0.0)
    r_tr_trim  = metricas(resultados['TRAIN'][albl], 'TRAIN trim',  trim_pct=TRIM_PCT)
    r_te_full  = metricas(resultados['TEST'][albl],  'TEST full',   trim_pct=0.0)
    r_te_trim  = metricas(resultados['TEST'][albl],  'TEST trim',   trim_pct=TRIM_PCT)

    def row_str(r):
        return (f'  {r["label"]:<14}  N={r["N_trim"]:3d}({r["N_orig"]:3d} orig, -{r["n_trim_each"]} cada cola)'
                f'  PnL={r["PnL"]:+8.2f}  Std={r["Std"]:7.2f}'
                f'  CVaR={r["CVaR"]:+8.4f}  Score={r["Score"]:+8.2f}'
                f'  Rent={r["N_rent"]}/{r["N_trim"]} ({r["N_rent"]/r["N_trim"]*100:.0f}%)'
                f'  r_sp={r["r_sp"]:.3f}')

    print(row_str(r_tr_full))
    print(row_str(r_tr_trim))
    print(row_str(r_te_full))
    print(row_str(r_te_trim))

    # Degradación
    for label_tr, r_tr in [('FULL', r_tr_full), ('TRIM', r_tr_trim)]:
        r_te = r_te_full if label_tr == 'FULL' else r_te_trim
        deg_pnl   = (r_tr['PnL']   - r_te['PnL'])   / abs(r_tr['PnL'])   * 100
        deg_score = (r_tr['Score'] - r_te['Score']) / abs(r_tr['Score']) * 100
        status_p  = 'PASA  <30%' if deg_pnl   < 30 else 'FALLA >30%'
        status_s  = 'PASA  <30%' if deg_score < 30 else 'FALLA >30%'
        print(f'\n  Degradación {label_tr} ({albl}):')
        print(f'    PnL    train={r_tr["PnL"]:+.2f}  test={r_te["PnL"]:+.2f}  -> degradación {deg_pnl:+.1f}%  [{status_p}]')
        print(f'    Score  train={r_tr["Score"]:+.2f}  test={r_te["Score"]:+.2f}  -> degradación {deg_score:+.1f}%  [{status_s}]')

# ── Tabla resumen mercados eliminados ─────────────────────────────────────────
print('\n\n' + '='*100)
print('MERCADOS ELIMINADOS POR TRIMMING (5% cada cola)')
print('='*100)

for set_name, df_set in sets:
    lst0 = resultados[set_name]['α=0.00']
    v_all = np.array([x['pnl'] for x in lst0])
    N = len(v_all); n_trim = max(1, int(np.floor(N*TRIM_PCT)))
    idx_sort = np.argsort(v_all)
    bottom_idx = idx_sort[:n_trim]
    top_idx    = idx_sort[-n_trim:]
    print(f'\n  {set_name} (N={N}, eliminar {n_trim} por cola):')
    print(f'  Cola INFERIOR (peores):')
    for i in bottom_idx:
        print(f'    market {lst0[i]["market_id"]:>10}  PnL={lst0[i]["pnl"]:+8.2f} USDC')
    print(f'  Cola SUPERIOR (mejores):')
    for i in top_idx:
        print(f'    market {lst0[i]["market_id"]:>10}  PnL={lst0[i]["pnl"]:+8.2f} USDC')

# ── Comparativa rápida degradación ───────────────────────────────────────────
print('\n\n' + '='*100)
print('RESUMEN DEGRADACIÓN: FULL vs TRIMMED')
print('='*100)
hdr = f'  {"Config":<20}  {"Métrica":<10}  {"Train":>10}  {"Test":>10}  {"Degrad%":>9}  {"Criterio"}'
print(hdr)
print('  ' + '─'*(len(hdr)-2))

for alpha, albl in ALPHAS:
    r_tr_f = metricas(resultados['TRAIN'][albl], trim_pct=0.0)
    r_te_f = metricas(resultados['TEST'][albl],  trim_pct=0.0)
    r_tr_t = metricas(resultados['TRAIN'][albl], trim_pct=TRIM_PCT)
    r_te_t = metricas(resultados['TEST'][albl],  trim_pct=TRIM_PCT)

    for lbl, r_tr, r_te in [('FULL', r_tr_f, r_te_f), ('TRIM 5%', r_tr_t, r_te_t)]:
        for met, key in [('PnL', 'PnL'), ('Score', 'Score')]:
            d = (r_tr[key]-r_te[key])/abs(r_tr[key])*100
            ok = 'PASA' if d<30 else 'FALLA'
            print(f'  {albl+" "+lbl:<20}  {met:<10}  {r_tr[key]:>+10.2f}  {r_te[key]:>+10.2f}  {d:>+9.1f}%  {ok}')

print('\nFIN')
