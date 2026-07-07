# -*- coding: utf-8 -*-
import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd, numpy as np
from scipy import stats
import os, glob, warnings; warnings.filterwarnings('ignore')
os.chdir(r'C:\Users\nico\Desktop\TFM')

CARPETA = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH = os.path.join(CARPETA, 'trades_raw.parquet')
T_MIN=1.0/8760; T_MAX=2.0; KAPPA_VH=6; KAPPA_MIN=3; TAM=10.0
GAMMA=1.5; ETA=0.05; DMIN=0.02; PMIN=0.005; Q_MAX=200.0

def cots(s, sig2, t, q, kappa, t_total):
    if t<T_MIN or t>T_MAX or sig2<=0 or kappa<=0: return None
    qr=q/Q_MAX; pr=(1-s) if q>0 else (s if q<0 else 0)
    ee=ETA/(1+t/t_total) if t_total>0 else ETA
    r=s-qr*GAMMA*sig2*t-ee*qr*pr
    k_yr=kappa*8760.0; dl=max(GAMMA*sig2*t+(2.0/GAMMA)*np.log(1+GAMMA/k_yr),DMIN)
    b=None if r-dl/2<PMIN else max(PMIN,min(1-PMIN,r-dl/2))
    a=None if r+dl/2>1-PMIN else max(PMIN,min(1-PMIN,r+dl/2))
    if b is None and a is None: return None
    if b is not None and a is not None and b>=a: return None
    return {'bid':b,'ask':a}

df_res=pd.read_csv(os.path.join(CARPETA,'03_oracle_resumen.csv'))
df_val=df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
n_dev=int(len(df_val)*0.80)
df_trades=pd.read_parquet(TRADES_PATH,columns=['market_id','timestamp','price','side'])
grupos={str(m): g.reset_index(drop=True) for m,g in df_trades.groupby('market_id')}
kpm={}
for m,g in df_trades.groupby('market_id'):
    dur=max(6,(g['timestamp'].max()-g['timestamp'].min())/3600.0)
    kpm[str(m)]=max(1.0,len(g)/dur)
kmed=float(np.median(list(kpm.values())))
archs={os.path.basename(f):f for f in glob.glob(os.path.join(ORACLE_DIR,'*.csv'))}

def simular_pnl(rows):
    pnls=[]
    for _,row in rows.iterrows():
        mid=str(row['market_id'])
        ruta=archs.get(str(row.get('fichero_oracle','')))
        if not ruta: continue
        try: df_o=pd.read_csv(ruta,encoding='utf-8-sig')
        except: continue
        df_o['ts']=pd.to_datetime(df_o['timestamp'],utc=True)
        df_o=df_o.sort_values('ts').reset_index(drop=True)
        col_t=next((c for c in df_o.columns if 'restante' in c.lower()),None)
        if not col_t: continue
        ts_arr=df_o['ts'].values.astype('datetime64[ns]').astype('int64')
        p_pm=df_o['precio_yes'].values; t_arr=df_o[col_t].values
        t_tot=float(np.nanmax(t_arr))
        hora_ns=np.int64(3600000000000)
        vent_ns=np.int64(KAPPA_VH*3600000000000)
        tr=grupos.get(mid)
        if tr is not None and len(tr)>0:
            od=np.argsort(tr['timestamp'].values)
            tts=(tr['timestamp'].values[od]*1e9).astype('int64')
            tpr=tr['price'].values[od]
            tsd=np.array([str(s).lower() for s in tr['side'].values[od]])
            has_tr=True
        else:
            has_tr=False; tts=np.array([],dtype='int64')
            tpr=np.array([],dtype='float64'); tsd=np.array([],dtype=object)
        kfb=kpm.get(mid,kmed); q,cash,kappa=0.0,0.0,kfb
        for i in range(len(df_o)):
            tr_i=t_arr[i]; pp=p_pm[i]
            if np.isnan(tr_i) or np.isnan(pp): continue
            ts_i=ts_arr[i]; s=float(np.clip(pp,1e-6,1-1e-6)); sig2=s*(1-s)
            if has_tr:
                i0=np.searchsorted(tts,ts_i-vent_ns,'left')
                i1=np.searchsorted(tts,ts_i,'left')
                if i1-i0>=KAPPA_MIN: kappa=(i1-i0)/KAPPA_VH
            ct=cots(s,sig2,float(tr_i),q,kappa,t_tot)
            if ct is None: continue
            bid=ct['bid']; ask=ct['ask']
            if has_tr:
                j0=np.searchsorted(tts,ts_i,'left')
                j1=np.searchsorted(tts,ts_i+hora_ns,'left')
                for j in range(j0,j1):
                    p=tpr[j]; sdj=tsd[j]
                    if bid is not None and p<=bid and q<Q_MAX and s>=PMIN and sdj=='sell':
                        fill=min(TAM,Q_MAX-q); q+=fill; cash-=bid*fill
                        c2=cots(s,sig2,float(tr_i),q,kappa,t_tot)
                        bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
                    elif ask is not None and p>=ask and q>-Q_MAX and s<=1-PMIN and sdj=='buy':
                        fill=min(TAM,Q_MAX+q); q-=fill; cash+=ask*fill
                        c2=cots(s,sig2,float(tr_i),q,kappa,t_tot)
                        bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
        oc=float(np.clip(df_o['precio_yes'].dropna().iloc[-1],0.0,1.0))
        pnls.append((mid, cash+q*oc))
    return pnls

print('Simulando...')
dev_list  = simular_pnl(df_val.iloc[:n_dev])
test_list = simular_pnl(df_val.iloc[n_dev:])

for label, lst in [('TRAIN (N=116)', dev_list), ('TEST  (N=30)', test_list)]:
    v = np.array([x[1] for x in lst])
    sk = stats.skew(v)
    ku = stats.kurtosis(v, fisher=True)   # exceso de curtosis (normal=0)
    jb_stat, jb_p = stats.jarque_bera(v)
    print(f'\n{"="*55}')
    print(f'{label}')
    print(f'{"="*55}')
    print(f'  mean={np.mean(v):+.2f}  std={np.std(v):.2f}  median={np.median(v):+.2f}')
    print(f'  min={v.min():+.2f}  max={v.max():+.2f}')
    print(f'  CV (std/mean) = {np.std(v)/np.mean(v):.3f}')
    print(f'  Asimetria (skewness)     = {sk:.3f}  (>0 cola derecha)')
    print(f'  Exceso curtosis (Fisher) = {ku:.3f}  (normal=0, >0 colas gordas)')
    print(f'  Jarque-Bera: stat={jb_stat:.1f}  p={jb_p:.2e} -> normalidad: {"RECHAZADA" if jb_p<0.05 else "no rechazada"}')
    v_pos = v[v>0]
    v_sorted = np.sort(v)[::-1]
    if v_pos.sum() > 0:
        top1_pct  = v_sorted[0] / v_pos.sum() * 100
        top10_n   = max(1, int(len(v)*0.10))
        top10_pct = v_sorted[:top10_n].sum() / v_pos.sum() * 100
        print(f'  Top 1 mercado aporta    {top1_pct:.1f}% del PnL positivo total')
        print(f'  Top 10% mercados aportan {top10_pct:.1f}% del PnL positivo total')
    print(f'  Percentiles:')
    for p in [5, 10, 25, 50, 75, 90, 95]:
        print(f'    p{p:2d}: {np.percentile(v,p):+.2f} USDC')
    # CVaR analisis
    n_tail = max(1, int(np.ceil(len(v)*0.10)))
    vs = np.sort(v)
    cvar = np.mean(vs[:n_tail])
    print(f'  CVaR_10% (sobre {n_tail} mercados) = {cvar:+.4f} USDC')
    print(f'  Peores mercados: {[f"{x[0]}:{x[1]:+.1f}" for x in sorted(lst,key=lambda x:x[1])[:5]]}')
