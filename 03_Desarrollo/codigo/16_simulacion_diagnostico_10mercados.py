"""
SCRIPT 16 — SIMULACION DIAGNOSTICA COMPLETA: 10 MERCADOS, TODOS LOS ESCENARIOS
================================================================================
Objetivo: demostrar explicitamente que el modelo cotiza BID/ASK desde el
PRECIO DE RESERVA r(t), NO desde el precio de mercado s(t).

Verificacion central:
  s(t)   = precio Polymarket (p_PM, lo que ves en la pantalla)
  r(t)   = s(t) - (q/Q)*gamma*sigma2*(T-t) - eta_eff*(q/Q)*p_riesgo
  delta  = gamma*sigma2*(T-t) + (2/gamma)*ln(1 + gamma/kappa_year)
  bid    = r(t) - delta/2       ← NO es s(t) - delta/2
  ask    = r(t) + delta/2       ← NO es s(t) + delta/2

La diferencia entre r(t) y s(t) es el AJUSTE DE INVENTARIO:
  r(t) < s(t)  cuando q > 0  (largos: bajamos bid para no comprar mas)
  r(t) > s(t)  cuando q < 0  (cortos: subimos ask para no vender mas)
  r(t) = s(t)  cuando q = 0  (neutros)

Seleccion de 10 mercados cubriendo los escenarios:
  1. p~0.5 todo el tiempo, resuelve YES  -> spread maximo, muchos fills
  2. p~0.1 todo el tiempo, resuelve NO   -> floor delta_min activado
  3. p sube de 0.3 a 0.9, resuelve YES  -> inventory largo, r(t) < s(t)
  4. p cae de 0.7 a 0.05, resuelve NO   -> inventory corto, r(t) > s(t)
  5. mercado activo (kappa alto)         -> spread estrecho por liquidez
  6. mercado quieto (kappa bajo)         -> spread dominado por log_term
  7. p oscila (volatile)                 -> sigma2 alta y variable
  8. q cerca de Q_MAX                    -> bid suprimido, solo ask
  9. T-t pequeño (cerca vencimiento)     -> spread colapsa a delta_min
 10. mercado largo (2 años)              -> comportamiento completo inicio-fin
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, glob, warnings
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------
# PARAMETROS (identicos a 04_modelo_as.py — NO cambiar)
# -----------------------------------------------------------------------
ALPHA     = 0.00
GAMMA     = 0.50
ETA       = 0.050
P_MIN     = 0.005
DELTA_MIN = 0.020
T_MIN     = 1/8760
T_MAX     = 2.0
KAPPA_V_H = 6
KAPPA_MIN = 3
KAPPA_FB  = 1.0
TAM_ORDEN = 10.0
Q_MAX     = 100.0

CARPETA_DATOS    = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, 'oracle')
CARPETA_OUT      = os.path.join(os.path.dirname(__file__), '..', '..', '05_Resultados', 'graficos', 'diagnostico_10')
RUTA_RESUMEN     = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
RUTA_TRADES      = os.path.join(CARPETA_DATOS, 'trades_raw.parquet')
os.makedirs(CARPETA_OUT, exist_ok=True)

# -----------------------------------------------------------------------
# MOTOR (identico a 04_modelo_as.py)
# -----------------------------------------------------------------------
def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, t_total):
    if t_rest < T_MIN or t_rest > T_MAX or sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = (1.0-s) if q>0 else (s if q<0 else 0.0)
    _tt      = t_total if (t_total and t_total>0) else t_rest
    eta_eff  = ETA / (1.0 + t_rest / _tt)
    r_raw    = s - q_rel*GAMMA*sigma2*t_rest - eta_eff*q_rel*p_riesgo
    kappa_yr = kappa * 8760.0
    delta    = max(GAMMA*sigma2*t_rest + (2.0/GAMMA)*np.log(1.0+GAMMA/kappa_yr), DELTA_MIN)
    bid_raw  = r_raw - delta/2.0
    ask_raw  = r_raw + delta/2.0
    bid = None if bid_raw < P_MIN else max(P_MIN, min(1-P_MIN, bid_raw))
    ask = None if ask_raw > 1-P_MIN else max(P_MIN, min(1-P_MIN, ask_raw))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'r': float(np.clip(r_raw, P_MIN, 1-P_MIN)), 'r_raw': r_raw,
            'delta': delta, 'bid': bid, 'ask': ask,
            'sigma2': sigma2, 'eta_eff': eta_eff, 'p_riesgo': p_riesgo,
            'ajuste_inv': r_raw - s}   # CLAVE: diferencia r vs s

def simular_con_diagnostico(df_oracle, df_trades, label):
    df_o = df_oracle.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None: return None
    t_total = float(df_o[col_t].max())
    hora_ns = np.int64(3_600_000_000_000)
    vent_ns = np.int64(KAPPA_V_H * 3_600_000_000_000)

    # Preparar trades
    tiene = False
    if df_trades is not None and len(df_trades) > 0:
        orden = np.argsort(df_trades['timestamp'].values)
        t_ts  = (df_trades['timestamp'].values[orden]*1_000_000_000).astype('int64')
        t_p   = df_trades['price'].values[orden]
        raw_s = df_trades['side'].values[orden] if 'side' in df_trades.columns else None
        t_s   = np.array([str(x).lower() if x else '' for x in raw_s]) if raw_s is not None \
                else np.full(len(orden),'',dtype=object)
        tiene = True
    else:
        t_ts = np.array([], dtype='int64')
        t_p  = np.array([], dtype='float64')
        t_s  = np.array([], dtype=object)

    ts_arr     = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm_arr   = df_o['precio_yes'].values
    t_rest_arr = df_o[col_t].values

    q=0.0; cash=0.0; kappa=KAPPA_FB
    filas = []

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm): continue
        s = float(np.clip(p_pm, 1e-6, 1-1e-6))
        sigma2 = s*(1-s)

        if tiene:
            ts_i = ts_arr[i]
            n_v = (np.searchsorted(t_ts, ts_i, 'left') -
                   np.searchsorted(t_ts, ts_i-vent_ns, 'left'))
            if n_v >= KAPPA_MIN: kappa = n_v/KAPPA_V_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
        if cot is None:
            filas.append({'hora':i,'s':s,'sigma2':sigma2,'t_rest':t_rest,
                          'r':None,'r_raw':None,'delta':None,'bid':None,'ask':None,
                          'ajuste_inv':None,'kappa':kappa,'q':q,'cash':cash,
                          'fill_lado':None,'fill_px':None,'eta_eff':None,'p_riesgo':None})
            continue

        bid, ask = cot['bid'], cot['ask']
        fill_lado=fill_px=None

        if tiene:
            ts_i=ts_arr[i]
            j0=np.searchsorted(t_ts,ts_i,'left')
            j1=np.searchsorted(t_ts,ts_i+hora_ns,'left')
            for j in range(j0,j1):
                p=t_p[j]; sd=t_s[j]
                ev=(sd=='sell')or(sd=='')
                ec=(sd=='buy')or(sd=='')
                if bid is not None and p<=bid and q<Q_MAX and s>=P_MIN and ev:
                    f=min(TAM_ORDEN,Q_MAX-q)
                    q+=f; cash-=bid*f; fill_lado='BUY'; fill_px=bid
                    _c=calcular_cotizaciones(s,sigma2,float(t_rest),q,kappa,t_total)
                    if _c: bid,ask=_c['bid'],_c['ask']
                    else: bid=ask=None
                elif ask is not None and p>=ask and q>-Q_MAX and s<=1-P_MIN and ec:
                    f=min(TAM_ORDEN,Q_MAX+q)
                    q-=f; cash+=ask*f; fill_lado='SELL'; fill_px=ask
                    _c=calcular_cotizaciones(s,sigma2,float(t_rest),q,kappa,t_total)
                    if _c: bid,ask=_c['bid'],_c['ask']
                    else: bid=ask=None

        filas.append({'hora':i,'s':s,'sigma2':sigma2,'t_rest':t_rest,
                      'r':cot['r'],'r_raw':cot['r_raw'],'delta':cot['delta'],
                      'bid':bid,'ask':ask,'ajuste_inv':cot['ajuste_inv'],
                      'kappa':kappa,'q':q,'cash':cash,
                      'fill_lado':fill_lado,'fill_px':fill_px,
                      'eta_eff':cot['eta_eff'],'p_riesgo':cot['p_riesgo']})

    df_sim = pd.DataFrame(filas)
    outcome = float(np.clip(df_oracle['precio_yes'].iloc[-1],0,1))
    pnl_cash = cash
    pnl_inv  = float(df_sim['q'].iloc[-1]) * outcome
    pnl_final= pnl_cash + pnl_inv
    return df_sim, outcome, pnl_cash, pnl_inv, pnl_final

# -----------------------------------------------------------------------
# SELECCION DE 10 MERCADOS REPRESENTATIVOS
# -----------------------------------------------------------------------
print('='*70)
print('SCRIPT 16 — DIAGNOSTICO PRECIO RESERVA: 10 MERCADOS')
print('='*70)

df_res = pd.read_csv(RUTA_RESUMEN)
df_val = df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)].copy()

archivos_oracle = {os.path.basename(f):f for f in glob.glob(os.path.join(CARPETA_ORACLE,'*.csv'))}
df_trades_all   = pd.read_parquet(RUTA_TRADES, columns=['market_id','timestamp','price','side'])
grupos = {str(m):g.reset_index(drop=True) for m,g in df_trades_all.groupby('market_id')}

# Calcular estadisticos por mercado para seleccion
stats = []
for _, row in df_dev.iterrows():
    mid  = str(row['market_id'])
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if not ruta: continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p   = df_o['precio_yes'].dropna().values
        col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
        t_total = df_o[col_t].max() if col_t else np.nan
        n_trades = len(grupos.get(mid, pd.DataFrame()))
        stats.append({'mid':mid,'fichero':str(row.get('fichero_oracle','')),'fichero_oracle':str(row.get('fichero_oracle','')),
                      'pregunta':str(row.get('question',''))[:60],
                      'p_mean':p.mean(),'p_std':p.std(),'p_min':p.min(),'p_max':p.max(),
                      'outcome':float(p[-1]),'n_horas':len(p),'t_total':t_total,
                      'n_trades':n_trades,'p_rango':p.max()-p.min()})
    except: pass

df_s = pd.DataFrame(stats)

# Seleccionar 10 mercados cubriendo escenarios distintos
# Criterios de seleccion por escenario
sel = {}

# 1. p~0.5 todo el tiempo, resuelve YES
mask = (df_s['p_mean']>0.40)&(df_s['p_mean']<0.60)&(df_s['outcome']>=0.99)
if mask.sum()>0: sel['1_p05_YES'] = df_s[mask].sort_values('n_trades',ascending=False).iloc[0]

# 2. p~0.1 todo el tiempo, resuelve NO
mask = (df_s['p_mean']<0.15)&(df_s['outcome']<=0.01)&(df_s['p_std']<0.05)
if mask.sum()>0: sel['2_plow_NO'] = df_s[mask].sort_values('n_trades',ascending=False).iloc[0]

# 3. p sube de bajo a alto, resuelve YES
mask = (df_s['p_min']<0.30)&(df_s['outcome']>=0.99)&(df_s['p_rango']>0.40)
if mask.sum()>0: sel['3_sube_YES'] = df_s[mask].sort_values('p_rango',ascending=False).iloc[0]

# 4. p cae de alto a bajo, resuelve NO
mask = (df_s['p_max']>0.50)&(df_s['outcome']<=0.01)&(df_s['p_rango']>0.30)
if mask.sum()>0: sel['4_cae_NO'] = df_s[mask].sort_values('p_rango',ascending=False).iloc[0]

# 5. mercado muy activo (muchos trades)
mask = df_s['n_trades'] > df_s['n_trades'].quantile(0.80)
if mask.sum()>0: sel['5_activo'] = df_s[mask].sort_values('n_trades',ascending=False).iloc[0]

# 6. mercado quieto (pocos trades)
mask = (df_s['n_trades']>0)&(df_s['n_trades']<df_s['n_trades'].quantile(0.20))
if mask.sum()>0: sel['6_quieto'] = df_s[mask].sort_values('n_trades').iloc[0]

# 7. p oscila mucho (alta volatilidad de precio)
mask = df_s['p_std'] > df_s['p_std'].quantile(0.85)
if mask.sum()>0: sel['7_volatile'] = df_s[mask].sort_values('p_std',ascending=False).iloc[0]

# 8. mercado de larga duracion (t_total alto)
mask = df_s['t_total'] > df_s['t_total'].quantile(0.85)
if mask.sum()>0: sel['8_largo'] = df_s[mask].sort_values('t_total',ascending=False).iloc[0]

# 9. mercado de corta duracion (cerca del vencimiento desde el inicio)
mask = (df_s['t_total']<df_s['t_total'].quantile(0.20))&(df_s['n_horas']>20)
if mask.sum()>0: sel['9_corto'] = df_s[mask].sort_values('t_total').iloc[0]

# 10. p media en zona intermedia, muchos fills esperados (p~0.3-0.4)
mask = (df_s['p_mean']>0.25)&(df_s['p_mean']<0.45)&(df_s['p_std']>0.05)
if mask.sum()>0: sel['10_intermedio'] = df_s[mask].sort_values('p_std',ascending=False).iloc[0]

# Si algun escenario no tiene mercado, rellenar con cualquier mercado no usado
mids_usados = set(v['mid'] for v in sel.values())
resto = df_s[~df_s['mid'].isin(mids_usados)].sort_values('n_trades',ascending=False)
n_escenario=11
for _, row_r in resto.iterrows():
    if len(sel)>=10: break
    key=f'{n_escenario}_extra'
    sel[key]=row_r; n_escenario+=1

print(f'\nMercados seleccionados: {len(sel)}')
print()

# -----------------------------------------------------------------------
# SIMULACION Y DIAGNOSTICO
# -----------------------------------------------------------------------
resumen_global = []

ESCENARIOS_DESC = {
    '1_p05_YES':   'p~0.5 estable, resuelve YES (spread maximo)',
    '2_plow_NO':   'p~0.1 estable, resuelve NO  (floor delta_min)',
    '3_sube_YES':  'p sube 0 a 1, resuelve YES (q largo acumulado)',
    '4_cae_NO':    'p cae 1 a 0,  resuelve NO  (q corto acumulado)',
    '5_activo':    'Mercado muy activo (kappa alto, spread estrecho)',
    '6_quieto':    'Mercado quieto (kappa fallback, log_term domina)',
    '7_volatile':  'Precio oscila mucho (sigma2 alta y variable)',
    '8_largo':     'Mercado de larga duracion (t_total alto)',
    '9_corto':     'Mercado de corta duracion (T-t pequeno)',
    '10_intermedio':'p en zona media (escenario intermedio tipico)',
}

for escenario, row_m in sel.items():
    mid   = row_m['mid']
    fich  = row_m['fichero_oracle']
    preg  = row_m['pregunta']
    desc  = ESCENARIOS_DESC.get(escenario, escenario)

    ruta  = archivos_oracle.get(fich)
    if not ruta: continue
    try: df_o = pd.read_csv(ruta, encoding='utf-8-sig')
    except: continue

    resultado = simular_con_diagnostico(df_o, grupos.get(mid), escenario)
    if resultado is None: continue
    df_sim, outcome, pnl_cash, pnl_inv, pnl_final = resultado

    fills = df_sim[df_sim['fill_lado'].notna()]
    n_buy  = (df_sim['fill_lado']=='BUY').sum()
    n_sell = (df_sim['fill_lado']=='SELL').sum()
    spread_medio = df_sim['delta'].dropna().mean()
    ajuste_medio = df_sim['ajuste_inv'].dropna().mean()

    print(f'\n{"="*70}')
    print(f'ESCENARIO {escenario}: {desc}')
    print(f'Pregunta: {preg}')
    print(f'Market ID: {mid}')
    print(f'{"="*70}')
    print(f'  Horas simuladas:   {len(df_sim):>5}')
    print(f'  Fills totales:     {n_buy+n_sell:>5}  (BUY={n_buy}, SELL={n_sell})')
    print(f'  p_mean:            {row_m["p_mean"]:.4f}  p_std={row_m["p_std"]:.4f}')
    print(f'  Outcome real:      {outcome:.4f}  ({"YES" if outcome>=0.99 else "NO" if outcome<=0.01 else "parcial"})')
    print(f'  sigma2 medio:      {df_sim["sigma2"].mean():.4f}')
    print(f'  Spread medio:      {spread_medio:.4f}')
    print(f'  Ajuste r-s medio:  {ajuste_medio:.5f}  (0=neutro, neg=largo, pos=corto)')
    print(f'  kappa medio:       {df_sim["kappa"].mean():.2f} t/h')
    print(f'  q_final:           {df_sim["q"].iloc[-1]:>+8.2f} USDC')
    print(f'  PnL_cash:          {pnl_cash:>+8.3f} USDC')
    print(f'  PnL_inv:           {pnl_inv:>+8.3f} USDC')
    print(f'  PnL_FINAL:         {pnl_final:>+8.3f} USDC')

    # Tabla de horas criticas (primeras 3, cada 20%, últimas 3)
    n = len(df_sim)
    idx_show = sorted(set([0,1,2,
                            n//5, 2*n//5, 3*n//5, 4*n//5,
                            max(0,n-3), max(0,n-2), n-1]))
    idx_show = [i for i in idx_show if i < n]

    print()
    print(f'  {"Hr":>4}  {"s(t)":>7}  {"r(t)":>7}  {"r-s":>7}  {"delta":>7}  {"bid":>7}  {"ask":>7}  {"q":>7}  {"fill":>10}  eta_eff')
    print(f'  {"-"*4}  {"-"*7}  {"-"*7}  {"-"*7}  {"-"*7}  {"-"*7}  {"-"*7}  {"-"*7}  {"-"*10}  {"-"*7}')
    for idx in idx_show:
        fila = df_sim.iloc[idx]
        s_v    = f'{fila["s"]:.5f}'
        r_v    = f'{fila["r"]:.5f}'    if fila['r']    is not None else 'None'
        adj_v  = f'{fila["ajuste_inv"]:+.5f}' if fila['ajuste_inv'] is not None else 'None'
        d_v    = f'{fila["delta"]:.5f}' if fila['delta'] is not None else 'None'
        b_v    = f'{fila["bid"]:.5f}'  if fila['bid']   is not None else 'suppressed'
        a_v    = f'{fila["ask"]:.5f}'  if fila['ask']   is not None else 'suppressed'
        q_v    = f'{fila["q"]:+.2f}'
        eta_v  = f'{fila["eta_eff"]:.4f}' if fila['eta_eff'] is not None else '-'
        fill_v = f'{fila["fill_lado"]}@{fila["fill_px"]:.4f}' if fila['fill_lado'] else '-'
        print(f'  {idx:>4}  {s_v:>7}  {r_v:>7}  {adj_v:>7}  {d_v:>7}  {b_v:>10}  {a_v:>10}  {q_v:>7}  {fill_v:>12}  {eta_v}')

    # Verificacion explicita: BID = r - delta/2, ASK = r + delta/2
    _df_check = df_sim.dropna(subset=['r','delta'])
    _df_check = _df_check[(_df_check['bid'].notna()) | (_df_check['ask'].notna())]
    fila_check = _df_check.iloc[len(_df_check)//2] if len(_df_check)>1 else None
    if fila_check is not None:
        r_c    = fila_check['r_raw']
        d_c    = fila_check['delta']
        bid_c  = fila_check['bid']
        ask_c  = fila_check['ask']
        s_c    = fila_check['s']
        print()
        print(f'  VERIFICACION (hora {len(df_sim)//2}):')
        print(f'    s(t) = {s_c:.6f}   (precio Polymarket — punto de partida)')
        print(f'    r(t) = {r_c:.6f}   (precio RESERVA — ajustado por inventario)')
        print(f'    r-s  = {r_c-s_c:+.6f}  (ajuste inventario: neg=largo, pos=corto, 0=neutro)')
        print(f'    delta= {d_c:.6f}')
        print(f'    bid  = r - delta/2 = {r_c:.6f} - {d_c/2:.6f} = {r_c-d_c/2:.6f}  (vs real={bid_c})')
        print(f'    ask  = r + delta/2 = {r_c:.6f} + {d_c/2:.6f} = {r_c+d_c/2:.6f}  (vs real={ask_c})')
        print(f'    Si s=r: bid seria {s_c-d_c/2:.6f}  ask seria {s_c+d_c/2:.6f}  <- NO lo que cotizamos')

    resumen_global.append({
        'escenario': escenario, 'descripcion': desc[:50], 'market_id': mid,
        'pregunta': preg, 'n_horas': len(df_sim),
        'n_fills': n_buy+n_sell, 'n_buy': n_buy, 'n_sell': n_sell,
        'p_mean': round(row_m['p_mean'],4), 'p_std': round(row_m['p_std'],4),
        'sigma2_medio': round(df_sim['sigma2'].mean(),5),
        'spread_medio': round(spread_medio,5),
        'ajuste_r_s_medio': round(ajuste_medio,5),
        'kappa_medio': round(df_sim['kappa'].mean(),3),
        'q_final': round(float(df_sim['q'].iloc[-1]),2),
        'outcome': round(outcome,4),
        'pnl_cash': round(pnl_cash,3), 'pnl_inv': round(pnl_inv,3),
        'pnl_final': round(pnl_final,3),
    })

    # ------------------------------------------------------------------
    # GRAFICA POR MERCADO: 4 paneles
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18,12))
    fig.suptitle(f'Escenario {escenario}: {desc}\n{preg[:80]}',
                 fontsize=11, fontweight='bold')
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.30)
    ax_p   = fig.add_subplot(gs[0,:])   # precio ancho
    ax_r   = fig.add_subplot(gs[1,0])   # r vs s
    ax_q   = fig.add_subplot(gs[1,1])   # inventario
    ax_d   = fig.add_subplot(gs[2,0])   # spread y delta
    ax_pnl = fig.add_subplot(gs[2,1])   # PnL marcado

    h = df_sim['hora'].values if 'hora' in df_sim.columns else np.arange(len(df_sim))

    # Panel 1: s(t), r(t), bid, ask + fills
    s_arr   = df_sim['s'].values
    r_arr   = df_sim['r'].values
    bid_arr = df_sim['bid'].values
    ask_arr = df_sim['ask'].values

    ax_p.plot(h, s_arr, color='#37474F', lw=2.2, label='$s(t)$ — precio Polymarket', zorder=5)
    ax_p.plot(h, r_arr, color='#1565C0', lw=2.0, ls='--', label='$r(t)$ — precio reserva', zorder=5)
    ax_p.plot(h, bid_arr, color='#2E7D32', lw=1.2, alpha=0.8, label='bid = r − δ/2', zorder=4)
    ax_p.plot(h, ask_arr, color='#B71C1C', lw=1.2, alpha=0.8, label='ask = r + δ/2', zorder=4)
    ax_p.fill_between(h, bid_arr, ask_arr,
                      where=[(b is not None and a is not None) for b,a in zip(bid_arr,ask_arr)],
                      alpha=0.12, color='grey', label='spread cotizado')
    # Marcar fills
    fill_mask_buy  = df_sim['fill_lado']=='BUY'
    fill_mask_sell = df_sim['fill_lado']=='SELL'
    if fill_mask_buy.any():
        ax_p.scatter(df_sim.loc[fill_mask_buy,'hora'], df_sim.loc[fill_mask_buy,'fill_px'],
                     marker='^', color='#2E7D32', s=80, zorder=10, label='Fill BUY')
    if fill_mask_sell.any():
        ax_p.scatter(df_sim.loc[fill_mask_sell,'hora'], df_sim.loc[fill_mask_sell,'fill_px'],
                     marker='v', color='#B71C1C', s=80, zorder=10, label='Fill SELL')
    ax_p.set_ylabel('Probabilidad / precio', fontsize=9)
    ax_p.set_title('Precio de mercado s(t)  vs  Precio de reserva r(t)  vs  Cotizaciones bid/ask', fontsize=9)
    ax_p.legend(fontsize=7.5, ncol=4, loc='upper right')
    ax_p.grid(True, alpha=0.3); ax_p.set_ylim(-0.05, 1.05)
    ax_p.set_xlabel('Hora', fontsize=9)

    # Panel 2: diferencia r(t) - s(t) (el ajuste de inventario)
    adj_arr = df_sim['ajuste_inv'].fillna(0).values
    ax_r.plot(h, adj_arr, color='#7B1FA2', lw=1.8, label='r(t) − s(t) = ajuste inventario')
    ax_r.fill_between(h, adj_arr, 0, where=(adj_arr<0), alpha=0.25, color='#1565C0', label='r<s (largo)')
    ax_r.fill_between(h, adj_arr, 0, where=(adj_arr>0), alpha=0.25, color='#B71C1C', label='r>s (corto)')
    ax_r.axhline(0, color='black', lw=1.2, ls=':')
    ax_r.set_title('Ajuste de inventario: r(t) − s(t)', fontsize=9)
    ax_r.set_ylabel('r − s  (USDC)', fontsize=9)
    ax_r.legend(fontsize=7.5); ax_r.grid(True, alpha=0.3)
    ax_r.set_xlabel('Hora', fontsize=9)

    # Panel 3: inventario q
    q_arr = df_sim['q'].values
    ax_q.plot(h, q_arr, color='#E65100', lw=2.0, label='q (inventario)')
    ax_q.axhline(Q_MAX, color='red', lw=1.2, ls='--', alpha=0.7, label=f'Q_MAX={Q_MAX}')
    ax_q.axhline(-Q_MAX, color='red', lw=1.2, ls='--', alpha=0.7)
    ax_q.axhline(0, color='grey', lw=0.8, ls=':')
    ax_q.set_title('Inventario q(t)', fontsize=9)
    ax_q.set_ylabel('USDC (YES tokens)', fontsize=9)
    ax_q.legend(fontsize=7.5); ax_q.grid(True, alpha=0.3)
    ax_q.set_xlabel('Hora', fontsize=9)

    # Panel 4: delta (spread cotizado)
    d_arr = df_sim['delta'].fillna(np.nan).values
    ax_d.plot(h, d_arr, color='#00695C', lw=1.8, label='delta (spread total)')
    ax_d.axhline(DELTA_MIN, color='orange', lw=1.5, ls='--', label=f'delta_min={DELTA_MIN}')
    ax_d.plot(h, df_sim['sigma2'].values, color='#1565C0', lw=1.2, ls=':', alpha=0.8, label='sigma2=s(1-s)')
    ax_d.set_title('Spread cotizado delta(t)  y  sigma2(t)', fontsize=9)
    ax_d.set_ylabel('Valor', fontsize=9)
    ax_d.legend(fontsize=7.5); ax_d.grid(True, alpha=0.3)
    ax_d.set_xlabel('Hora', fontsize=9)

    # Panel 5: PnL marcado a mercado
    pnl_mark = df_sim['cash'] + df_sim['q']*df_sim['s']
    ax_pnl.plot(h, pnl_mark.values, color='#1B5E20', lw=2.0, label='PnL mark-to-market')
    ax_pnl.axhline(0, color='grey', lw=1.0, ls=':')
    ax_pnl.axhline(pnl_final, color='gold', lw=1.5, ls='--', label=f'PnL final={pnl_final:+.2f}')
    ax_pnl.set_title(f'PnL marcado a mercado  (final={pnl_final:+.2f} USDC)', fontsize=9)
    ax_pnl.set_ylabel('USDC', fontsize=9)
    ax_pnl.legend(fontsize=7.5); ax_pnl.grid(True, alpha=0.3)
    ax_pnl.set_xlabel('Hora', fontsize=9)

    ruta_g = os.path.join(CARPETA_OUT, f'16_{escenario}.png')
    plt.savefig(ruta_g, dpi=130, bbox_inches='tight')
    plt.close()

# -----------------------------------------------------------------------
# TABLA RESUMEN GLOBAL
# -----------------------------------------------------------------------
df_res_global = pd.DataFrame(resumen_global)
ruta_csv = os.path.join(CARPETA_DATOS, '16_diagnostico_10mercados.csv')
df_res_global.to_csv(ruta_csv, index=False, encoding='utf-8-sig')

print('\n' + '='*70)
print('TABLA RESUMEN — 10 ESCENARIOS')
print('='*70)
print(f'{"Escenario":<20} {"PnL":>8} {"Fills":>6} {"q_fin":>7} {"r-s_med":>9} {"Spread":>8} {"sigma2":>8}')
print('-'*75)
for _, r in df_res_global.iterrows():
    print(f'{r["escenario"]:<20} {r["pnl_final"]:>+8.2f} {r["n_fills"]:>6} {r["q_final"]:>+7.1f} {r["ajuste_r_s_medio"]:>+9.5f} {r["spread_medio"]:>8.5f} {r["sigma2_medio"]:>8.5f}')

print()
print(f'PnL medio:     {df_res_global["pnl_final"].mean():+.3f} USDC')
print(f'Fills medios:  {df_res_global["n_fills"].mean():.1f}')
print(f'% positivos:   {100*(df_res_global["pnl_final"]>0).mean():.0f}%')
print()
print(f'CSV guardado:    {ruta_csv}')
print(f'Graficas en:     {CARPETA_OUT}/')
print()
print('VERIFICACION CENTRAL: BID = r(t) - delta/2  (NO s(t) - delta/2)')
print('  r(t) = s(t) - (q/Q)*gamma*sigma2*(T-t) - eta_eff*(q/Q)*p_riesgo')
print('  Cuando q=0: r(t)=s(t), bid=s-delta/2, ask=s+delta/2 (simetrico)')
print('  Cuando q>0: r(t)<s(t), bid<s-delta/2, ask<s+delta/2 (sesga a vender)')
print('  Cuando q<0: r(t)>s(t), bid>s-delta/2, ask>s+delta/2 (sesga a comprar)')
print('  => El inventario desplaza AMBAS cotizaciones, no solo el spread.')
