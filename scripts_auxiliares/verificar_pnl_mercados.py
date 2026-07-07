# -*- coding: utf-8 -*-
"""
Verificación completa: imprime PnL por mercado train y test (Q_MAX=200)
y muestra qué se elimina en el trimming.
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd, numpy as np
import os, glob, warnings; warnings.filterwarnings('ignore')
os.chdir(r'C:\Users\nico\Desktop\TFM')

GAMMA=1.5; ETA=0.05; DMIN=0.02; PMIN=0.005; Q_MAX=200.0
T_MIN=1.0/8760; T_MAX=2.0; KAPPA_VH=6; KAPPA_MIN=3; TAM=10.0
TRIM_PCT = 0.05

CARPETA    = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH= os.path.join(CARPETA, 'trades_raw.parquet')

df_res = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_val = df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
n_dev  = int(len(df_val)*0.80)
print(f'Total válidos: {len(df_val)} | n_dev={n_dev} | n_test={len(df_val)-n_dev}')

df_trades = pd.read_parquet(TRADES_PATH, columns=['market_id','timestamp','price','side'])
grupos    = {str(m): g.reset_index(drop=True) for m,g in df_trades.groupby('market_id')}

kappa_pm = {}
for m,g in df_trades.groupby('market_id'):
    dur = max(KAPPA_VH, (g['timestamp'].max()-g['timestamp'].min())/3600.0)
    kappa_pm[str(m)] = max(1.0, len(g)/dur)
kappa_med = float(np.median(list(kappa_pm.values())))
archs = {os.path.basename(f):f for f in glob.glob(os.path.join(ORACLE_DIR,'*.csv'))}

def cotizaciones(s, sig2, t, q, kappa, t_total):
    if t < T_MIN or t > T_MAX or sig2 <= 0 or kappa <= 0: return None
    qr = q/Q_MAX; pr = (1-s) if q>0 else (s if q<0 else 0.0)
    ee = ETA/(1+t/t_total) if t_total>0 else ETA
    r  = s - qr*GAMMA*sig2*t - ee*qr*pr
    dl = max(GAMMA*sig2*t + (2.0/GAMMA)*np.log(1+GAMMA/max(kappa*8760,1e-9)), DMIN)
    bid = None if r-dl/2 < PMIN else max(PMIN, min(1-PMIN, r-dl/2))
    ask = None if r+dl/2 > 1-PMIN else max(PMIN, min(1-PMIN, r+dl/2))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid':bid,'ask':ask}

def simular(row, alpha=0.0):
    mid  = str(row['market_id'])
    ruta = archs.get(str(row.get('fichero_oracle','')))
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
        tpr = tr['price'].values[od]; tsd = np.array([str(s).lower() for s in tr['side'].values[od]])
        has = True
    else:
        has=False; tts=np.array([],dtype='int64')
        tpr=np.array([],dtype='float64'); tsd=np.array([],dtype=object)
    q=0.0; cash=0.0; kappa=kappa_pm.get(mid,kappa_med); fills=0
    for i in range(len(df_o)):
        tr_i=t_arr[i]; pp=p_pm[i]; pb=p_bs[i]
        if np.isnan(tr_i) or np.isnan(pp): continue
        ts_i=ts_arr[i]
        s_raw = alpha*pb + (1-alpha)*pp if (alpha>0 and not np.isnan(pb)) else pp
        s = float(np.clip(s_raw, 1e-6, 1-1e-6)); sig2 = s*(1-s)
        if has:
            i0=np.searchsorted(tts,ts_i-vent_ns,'left'); i1=np.searchsorted(tts,ts_i,'left')
            if i1-i0>=KAPPA_MIN: kappa=(i1-i0)/KAPPA_VH
        ct = cotizaciones(s, sig2, float(tr_i), q, kappa, t_tot)
        if ct is None: continue
        bid=ct['bid']; ask=ct['ask']
        if has:
            j0=np.searchsorted(tts,ts_i,'left'); j1=np.searchsorted(tts,ts_i+hora_ns,'left')
            for j in range(j0,j1):
                p=tpr[j]; sdj=tsd[j]
                if bid is not None and p<=bid and q<Q_MAX and s>=PMIN and sdj=='sell':
                    fill=min(TAM,Q_MAX-q); q+=fill; cash-=bid*fill; fills+=1
                    c2=cotizaciones(s,sig2,float(tr_i),q,kappa,t_tot)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
                elif ask is not None and p>=ask and q>-Q_MAX and s<=1-PMIN and sdj=='buy':
                    fill=min(TAM,Q_MAX+q); q-=fill; cash+=ask*fill; fills+=1
                    c2=cotizaciones(s,sig2,float(tr_i),q,kappa,t_tot)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
    oc = float(np.clip(df_o['precio_yes'].dropna().iloc[-1], 0.0, 1.0))
    n_clob = len(grupos.get(mid, []))
    return {'mid':mid, 'pnl':cash+q*oc, 'fills':fills, 'n_clob':n_clob, 'outcome':oc}

# Simular solo alpha=0 para validación
print('Simulando alpha=0 (validación)...')
train_lst, test_lst = [], []
skipped = 0
for _, row in df_val.iloc[:n_dev].iterrows():
    r = simular(row, 0.0)
    if r is not None: train_lst.append(r)
    else: skipped += 1; print(f'  [SKIP train] {row["market_id"]}')
for _, row in df_val.iloc[n_dev:].iterrows():
    r = simular(row, 0.0)
    if r is not None: test_lst.append(r)
    else: skipped += 1; print(f'  [SKIP test] {row["market_id"]}')
print(f'Saltados (sin oracle/sin datos): {skipped}')

# ── Tabla TEST completa (para verificar) ───────────────────────────────────
print('\n' + '='*80)
print('TEST — PnL por mercado (Q_MAX=200, alpha=0), ordenados por PnL')
print('='*80)
test_sorted = sorted(test_lst, key=lambda x: x['pnl'])
v_test = np.array([x['pnl'] for x in test_lst])
n_trim_test = max(1, int(np.floor(len(test_sorted)*TRIM_PCT)))
print(f'N={len(test_sorted)} | trim {n_trim_test} por cola')
print(f'{"Rank":<5} {"market_id":<12} {"PnL (USDC)":>12} {"fills":>7} {"n_clob":>8} {"outcome":>8} {"Status"}')
print('─'*70)
for rank, x in enumerate(test_sorted):
    if rank < n_trim_test:
        flag = f'<-- ELIMINAR (cola inf)'
    elif rank >= len(test_sorted)-n_trim_test:
        flag = f'<-- ELIMINAR (cola sup)'
    else:
        flag = ''
    print(f'{rank+1:<5} {x["mid"]:<12} {x["pnl"]:>+12.2f} {x["fills"]:>7} {x["n_clob"]:>8} {x["outcome"]:>8.3f}  {flag}')

# ── Verificación aritmética trimming ─────────────────────────────────────
print('\n' + '='*80)
print('VERIFICACIÓN ARITMÉTICA')
print('='*80)
for name, lst in [('TRAIN', train_lst), ('TEST', test_lst)]:
    v = np.array([x['pnl'] for x in lst])
    N = len(v)
    n_t = max(1, int(np.floor(N*TRIM_PCT)))
    idx_sort = np.argsort(v)
    keep     = idx_sort[n_t:-n_t]
    v_trim   = v[keep]
    mean_full = np.mean(v)
    mean_trim = np.mean(v_trim)
    # Verificar manualmente
    top_removed    = v[idx_sort[-n_t:]]
    bottom_removed = v[idx_sort[:n_t]]
    sum_removed = top_removed.sum() + bottom_removed.sum()
    mean_trim_check = (v.sum() - sum_removed) / (N - 2*n_t)
    print(f'\n{name} (N={N}, trim={n_t} por cola → N_trim={N-2*n_t}):')
    print(f'  Suma total PnL     = {v.sum():+.4f} USDC')
    print(f'  Suma removidos top = {top_removed.sum():+.4f}  ({list(np.round(top_removed,2))})')
    print(f'  Suma removidos bot = {bottom_removed.sum():+.4f}  ({list(np.round(bottom_removed,2))})')
    print(f'  Suma neta removida = {sum_removed:+.4f}')
    print(f'  Media FULL         = {mean_full:+.4f}')
    print(f'  Media TRIM (script)= {mean_trim:+.4f}')
    print(f'  Media TRIM (check) = {mean_trim_check:+.4f}  {"✓ OK" if abs(mean_trim-mean_trim_check)<0.01 else "ERROR"}')

# ── Comprobación: test sin solo el outlier superior ────────────────────────
v = np.array([x['pnl'] for x in test_lst])
top1_val = np.max(v)
mean_without_top1 = (v.sum() - top1_val) / (len(v)-1)
print(f'\nTEST sin solo el mercado superior (+{top1_val:.2f}):')
print(f'  Media = {mean_without_top1:+.4f} USDC  (de {np.mean(v):+.4f} full → PEOR como esperado)')
print(f'  Degradación respecto train FULL = {(np.mean(np.array([x["pnl"] for x in train_lst]))-mean_without_top1)/np.mean(np.array([x["pnl"] for x in train_lst]))*100:+.1f}%')

print('\nFIN VERIFICACIÓN')
