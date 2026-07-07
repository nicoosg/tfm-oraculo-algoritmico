# -*- coding: utf-8 -*-
"""
Datos + figuras para el contraste de hipotesis (4 graficas + descomposicion RQ0).
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, glob, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

OUTPUT_DIR = r'05_Resultados\graficos'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Parametros fijos ──────────────────────────────────────────────────────────
T_MIN_ANIOS = 1/8760; T_MAX_ANIOS = 2.0
KAPPA_VENTANA_H = 6; KAPPA_MIN_TRADES = 3; KAPPA_MIN_FALLBACK = 1.0
TAM_ORDEN = 10.0
GAMMA_REF = 1.5; ETA_REF = 0.05; P_MIN_REF = 0.005
DELTA_MIN  = 0.02; Q_MAX_REF = 100.0

def calc_cot(s, sigma2, t_rest, q, kappa, gamma, eta, p_min, delta_min, t_total, Q_MAX):
    if t_rest < T_MIN_ANIOS or t_rest > T_MAX_ANIOS: return None
    if sigma2 <= 0 or kappa <= 0: return None
    q_rel = q / Q_MAX
    p_r = (1-s) if q > 0 else (s if q < 0 else 0.)
    eta_e = eta / (1 + t_rest/t_total) if t_total > 0 else eta
    r = s - q_rel*gamma*sigma2*t_rest - eta_e*q_rel*p_r
    ky = kappa * 8760.
    d = max(gamma*sigma2*t_rest + (2/gamma)*np.log(1+gamma/ky), delta_min)
    bid_r = r - d/2; ask_r = r + d/2
    bid = None if bid_r < p_min else max(p_min, min(1-p_min, bid_r))
    ask = None if ask_r > 1-p_min else max(p_min, min(1-p_min, ask_r))
    if bid is None and ask is None: return None
    if bid is not None and ask is not None and bid >= ask: return None
    return {'bid': bid, 'ask': ask}

def simular(df_o_raw, df_tr, kappa_fb, gamma, eta, p_min, delta_min, Q_MAX,
            kappa_fija=None, alpha=0.0):
    """Devuelve (pnl_total, pnl_cash, pnl_inv) o None."""
    df_o = df_o_raw.copy()
    df_o['ts'] = pd.to_datetime(df_o['timestamp'], utc=True)
    df_o = df_o.sort_values('ts').reset_index(drop=True)
    col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
    if col_t is None: return None
    ts_arr  = df_o['ts'].values.astype('datetime64[ns]').astype('int64')
    p_pm    = df_o['precio_yes'].values
    p_bs_c  = df_o['precio_bs'].values if 'precio_bs' in df_o.columns else np.full(len(df_o), np.nan)
    t_arr   = df_o[col_t].values
    t_tot   = float(np.nanmax(t_arr))
    hns     = np.int64(3_600_000_000_000)
    vns     = np.int64(KAPPA_VENTANA_H * 3_600_000_000_000)
    if df_tr is not None and len(df_tr) > 0:
        ord_ = np.argsort(df_tr['timestamp'].values)
        tts  = (df_tr['timestamp'].values[ord_] * 1e9).astype('int64')
        tpr  = df_tr['price'].values[ord_]
        tsd  = np.array([str(x).lower() if x else '' for x in
                         (df_tr['side'].values[ord_] if 'side' in df_tr.columns
                          else np.full(len(ord_), ''))])
        ht = True
    else:
        ht = False
        tts = np.array([], dtype='int64'); tpr = np.array([]); tsd = np.array([], dtype=object)
    q = cash = 0.
    kappa = kappa_fb if kappa_fija is None else kappa_fija
    for i in range(len(df_o)):
        t_rest = t_arr[i]; pm = p_pm[i]; pb = p_bs_c[i]
        if np.isnan(t_rest) or np.isnan(pm): continue
        ts_i = ts_arr[i]
        if not np.isnan(pb) and alpha > 0:
            sb = float(alpha*pb + (1-alpha)*pm); sb = max(sb, pm)
        else:
            sb = float(pm)
        s = float(np.clip(sb, 1e-6, 1-1e-6)); sigma2 = s*(1-s)
        if kappa_fija is None and ht:
            i0 = np.searchsorted(tts, ts_i-vns, 'left')
            i1 = np.searchsorted(tts, ts_i, 'left')
            if i1-i0 >= KAPPA_MIN_TRADES: kappa = (i1-i0)/KAPPA_VENTANA_H
        cot = calc_cot(s, sigma2, float(t_rest), q, kappa,
                       gamma, eta, p_min, delta_min, t_tot, Q_MAX)
        if cot is None: continue
        bid = cot['bid']; ask = cot['ask']
        if ht:
            j0 = np.searchsorted(tts, ts_i, 'left')
            j1 = np.searchsorted(tts, ts_i+hns, 'left')
            for j in range(j0, j1):
                p = tpr[j]; sd = tsd[j]
                ev = (sd=='sell') or (sd=='')
                ec = (sd=='buy')  or (sd=='')
                if bid is not None and p<=bid and q<Q_MAX and s>=p_min and ev:
                    f = min(TAM_ORDEN, Q_MAX-q); q+=f; cash-=bid*f
                    c2 = calc_cot(s,sigma2,float(t_rest),q,kappa,gamma,eta,p_min,delta_min,t_tot,Q_MAX)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
                elif ask is not None and p>=ask and q>-Q_MAX and s<=1-p_min and ec:
                    f = min(TAM_ORDEN, Q_MAX+q); q-=f; cash+=ask*f
                    c2 = calc_cot(s,sigma2,float(t_rest),q,kappa,gamma,eta,p_min,delta_min,t_tot,Q_MAX)
                    bid=c2['bid'] if c2 else None; ask=c2['ask'] if c2 else None
    outcome = float(np.clip(df_o['precio_yes'].dropna().iloc[-1], 0., 1.))
    pnl_inv  = q * outcome
    pnl_cash = cash
    return (pnl_cash + pnl_inv, pnl_cash, pnl_inv)

# ── Cargar datos ──────────────────────────────────────────────────────────────
CARPETA = '03_Desarrollo/datos'
df_res = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_val = df_res[df_res['oracle_disponible']==True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.8)].copy()
_c = [c for c in ['market_id','timestamp','price','side']
      if c in pd.read_parquet(os.path.join(CARPETA,'trades_raw.parquet')).columns]
df_tr_all = pd.read_parquet(os.path.join(CARPETA,'trades_raw.parquet'), columns=_c)
gtr = {str(m): g.reset_index(drop=True) for m,g in df_tr_all.groupby('market_id')}
kpm = {}
for mid,g in df_tr_all.groupby('market_id'):
    n=len(g); dur=max(KAPPA_VENTANA_H,(g['timestamp'].max()-g['timestamp'].min())/3600.)
    kpm[str(mid)] = max(KAPPA_MIN_FALLBACK, n/dur)
kmed = float(np.median(list(kpm.values())))
arch = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA,'oracle','*.csv'))}

def run_configs(configs_list):
    """configs_list: [(label, gamma, eta, p_min, delta_min, Q_MAX, kappa_fija, alpha)]"""
    out = {lbl: {'total':[], 'cash':[], 'inv':[]} for lbl,*_ in configs_list}
    for _, row in df_dev.iterrows():
        mid = str(row['market_id']); fich = str(row.get('fichero_oracle',''))
        ruta = arch.get(fich)
        if not ruta: continue
        try: df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        except: continue
        kb = kpm.get(mid, kmed)
        for lbl,gm,et,pm,dm,qm,kf,al in configs_list:
            r = simular(df_o, gtr.get(mid), kb, gm, et, pm, dm, qm, kf, al)
            if r is not None:
                out[lbl]['total'].append(r[0])
                out[lbl]['cash'].append(r[1])
                out[lbl]['inv'].append(r[2])
    return out

def stats(v):
    v = np.array(v); N=len(v); vs=np.sort(v); n_t=max(1,int(np.ceil(N*0.1)))
    cvar = float(np.mean(vs[:n_t]))
    return {'N':N,'mean':np.mean(v),'cvar':cvar,'score':np.mean(v)+cvar,
            'pos':int(np.sum(v>0)),'neg':int(np.sum(v<0))}

# ═══════════════════════════════════════════════════════════════════════════════
print("Corriendo RQ0 (alpha BS)...")
cfgs_alpha = [
    ('α=0.00', GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.00),
    ('α=0.10', GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.10),
    ('α=0.25', GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.25),
    ('α=0.50', GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.50),
]
res_alpha = run_configs(cfgs_alpha)
print("\nRQ0 — Señal Black-Scholes (descomposicion PnL_spread vs PnL_inv):")
print(f"{'Config':<10} {'PnL_tot':>9} {'PnL_cash':>10} {'PnL_inv':>9} {'CVaR':>8} {'Score':>9} {'pos':>4} {'neg':>4}")
alpha_data = {}
for lbl,*_ in cfgs_alpha:
    t=np.array(res_alpha[lbl]['total']); c=np.array(res_alpha[lbl]['cash']); inv=np.array(res_alpha[lbl]['inv'])
    s=stats(t)
    print(f"{lbl:<10} {s['mean']:+9.2f} {np.mean(c):+10.2f} {np.mean(inv):+9.2f} {s['cvar']:+8.3f} {s['score']:+9.2f} {s['pos']:>4} {s['neg']:>4}")
    alpha_data[lbl] = {'score':s['score'],'mean':s['mean'],'cvar':s['cvar'],'cash':np.mean(c),'inv':np.mean(inv),'neg':s['neg']}

print("\nCorriendo RQ2 (Q_MAX)...")
cfgs_qmax = [
    ('Q=50',   GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN, 50.,None,0.),
    ('Q=100',  GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,100.,None,0.),
    ('Q=200',  GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,200.,None,0.),
    ('Q=500',  GAMMA_REF,ETA_REF,P_MIN_REF,DELTA_MIN,500.,None,0.),
]
res_qmax = run_configs(cfgs_qmax)
qmax_data = {}
for lbl,*_ in cfgs_qmax:
    t=np.array(res_qmax[lbl]['total']); s=stats(t)
    qmax_data[lbl]={'score':s['score'],'mean':s['mean'],'cvar':s['cvar'],'neg':s['neg']}

print("\nCorriendo RQ5 (eta)...")
cfgs_eta = [
    ('η=0.000', GAMMA_REF,0.000,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.025', GAMMA_REF,0.025,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.050', GAMMA_REF,0.050,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.100', GAMMA_REF,0.100,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.150', GAMMA_REF,0.150,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.200', GAMMA_REF,0.200,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
    ('η=0.300', GAMMA_REF,0.300,P_MIN_REF,DELTA_MIN,Q_MAX_REF,None,0.),
]
res_eta = run_configs(cfgs_eta)
eta_data = {}
for lbl,*_ in cfgs_eta:
    t=np.array(res_eta[lbl]['total']); s=stats(t)
    eta_data[lbl]={'score':s['score'],'mean':s['mean'],'cvar':s['cvar']}

print("Simulaciones completadas.\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Estilo comun
# ═══════════════════════════════════════════════════════════════════════════════
BG   = '#0d1117'; GRID = '#21262d'; AX   = '#161b22'
C1   = '#58a6ff'; C2   = '#f78166'; C3   = '#3fb950'; C4   = '#d2a8ff'
CTXT = '#e6edf3'; CGRAY= '#8b949e'

def base_fig(w=9, h=5.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(AX)
    ax.tick_params(colors=CTXT, labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle='--', alpha=0.7)
    return fig, ax

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4.A — Score vs alpha (RQ0)
# ═══════════════════════════════════════════════════════════════════════════════
alphas = [0.00, 0.10, 0.25, 0.50]
scores_a = [alpha_data[lbl]['score'] for lbl in ['α=0.00','α=0.10','α=0.25','α=0.50']]
means_a  = [alpha_data[lbl]['mean']  for lbl in ['α=0.00','α=0.10','α=0.25','α=0.50']]
cvars_a  = [alpha_data[lbl]['cvar']  for lbl in ['α=0.00','α=0.10','α=0.25','α=0.50']]

fig, ax = base_fig(9, 5.5)
ax.plot(alphas, scores_a, 'o-', color=C1, lw=2.5, ms=8, label='Score = PnL + CVaR')
ax.plot(alphas, means_a,  's--',color=C3, lw=1.8, ms=7, label='PnL medio')
ax2 = ax.twinx()
ax2.set_facecolor(AX)
ax2.plot(alphas, cvars_a, '^:', color=C2, lw=1.8, ms=7, label='CVaR₁₀%')
ax2.tick_params(colors=CTXT, labelsize=9)
ax2.set_ylabel('CVaR₁₀% (USDC)', color=C2, fontsize=10)
ax2.spines['right'].set_edgecolor(C2)
ax2.yaxis.label.set_color(C2)
ax.axvline(0.00, color=C1, lw=1.2, ls=':', alpha=0.5)
ax.annotate('Óptimo\nα = 0', xy=(0,scores_a[0]), xytext=(0.05, scores_a[0]-18),
            fontsize=8.5, color=C1,
            arrowprops=dict(arrowstyle='->', color=C1, lw=1.2))
ax.set_xlabel('Parámetro α (peso señal Black-Scholes)', color=CTXT, fontsize=10)
ax.set_ylabel('Score / PnL medio (USDC)', color=CTXT, fontsize=10)
ax.set_title('Fig. 4.A — Impacto de la señal Black-Scholes en el rendimiento\n'
             'N = 116 mercados de desarrollo  |  γ=1.5, η=0.05, δ_min=0.02, p_min=0.005',
             color=CTXT, fontsize=10, pad=10)
lines1, lbl1 = ax.get_legend_handles_labels()
lines2, lbl2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, lbl1+lbl2, facecolor=BG, edgecolor=GRID,
          labelcolor=CTXT, fontsize=8.5, loc='upper right')
ax.set_xticks(alphas)
ax.xaxis.label.set_color(CTXT); ax.yaxis.label.set_color(CTXT)
plt.tight_layout()
out_a = os.path.join(OUTPUT_DIR, 'fig4A_alpha_score.png')
plt.savefig(out_a, dpi=150, bbox_inches='tight', facecolor=BG); plt.close()
print(f"Guardada: {out_a}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4.B — PnL + CVaR por Q_MAX (RQ2)
# ═══════════════════════════════════════════════════════════════════════════════
qmax_lbls  = ['Q=50', 'Q=100', 'Q=200', 'Q=500']
qmax_vals  = [50, 100, 200, 500]
qmax_pnl   = [qmax_data[l]['mean']  for l in qmax_lbls]
qmax_cvar  = [qmax_data[l]['cvar']  for l in qmax_lbls]
qmax_score = [qmax_data[l]['score'] for l in qmax_lbls]

fig, ax = base_fig(9, 5.5)
x = np.arange(len(qmax_vals)); w = 0.28
bars1 = ax.bar(x-w, qmax_pnl,   width=w, color=C3, alpha=0.85, label='PnL medio')
bars2 = ax.bar(x,   qmax_score, width=w, color=C1, alpha=0.85, label='Score')
ax2 = ax.twinx()
ax2.set_facecolor(AX)
ax2.plot(x+w/2, qmax_cvar, 'o-', color=C2, lw=2.2, ms=9, label='CVaR₁₀%', zorder=5)
ax2.axhline(0, color=C2, lw=1, ls='--', alpha=0.5)
ax2.tick_params(colors=CTXT, labelsize=9)
ax2.set_ylabel('CVaR₁₀% (USDC)', color=C2, fontsize=10)
ax2.spines['right'].set_edgecolor(C2); ax2.yaxis.label.set_color(C2)
# Marcar zona de riesgo elevado
ax.axvspan(2.5, 3.5, alpha=0.08, color=C2, label='Zona CVaR < 0')
ax.set_xticks(x); ax.set_xticklabels(['Q=50\n(5%)', 'Q=100\n(10%) REF', 'Q=200\n(20%)', 'Q=500\n(50%)'],
                                       color=CTXT, fontsize=9)
ax.set_xlabel('Q_MAX (% del capital)', color=CTXT, fontsize=10)
ax.set_ylabel('PnL medio / Score (USDC)', color=CTXT, fontsize=10)
ax.set_title('Fig. 4.B — Sensibilidad al límite de inventario Q_MAX\n'
             'N = 116 mercados de desarrollo  |  γ=1.5, η=0.05, δ_min=0.02, p_min=0.005',
             color=CTXT, fontsize=10, pad=10)
lines1, lbl1 = ax.get_legend_handles_labels()
lines2, lbl2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, lbl1+lbl2, facecolor=BG, edgecolor=GRID,
          labelcolor=CTXT, fontsize=8.5, loc='upper left')
# Etiquetas valor CVaR
for xi, cv in zip(x+w/2, qmax_cvar):
    col = C2 if cv < 0 else CGRAY
    ax2.annotate(f'{cv:+.2f}', xy=(xi, cv), xytext=(xi, cv + (5 if cv>=0 else -12)),
                 ha='center', fontsize=8, color=col)
ax.xaxis.label.set_color(CTXT); ax.yaxis.label.set_color(CTXT)
plt.tight_layout()
out_b = os.path.join(OUTPUT_DIR, 'fig4B_qmax.png')
plt.savefig(out_b, dpi=150, bbox_inches='tight', facecolor=BG); plt.close()
print(f"Guardada: {out_b}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4.C — Score vs eta (RQ5)
# ═══════════════════════════════════════════════════════════════════════════════
eta_lbls  = ['η=0.000','η=0.025','η=0.050','η=0.100','η=0.150','η=0.200','η=0.300']
eta_vals  = [0.000, 0.025, 0.050, 0.100, 0.150, 0.200, 0.300]
eta_scores = [eta_data[l]['score'] for l in eta_lbls]
eta_pnls   = [eta_data[l]['mean']  for l in eta_lbls]
eta_cvars  = [eta_data[l]['cvar']  for l in eta_lbls]

fig, ax = base_fig(9, 5.5)
ax.plot(eta_vals, eta_scores, 'o-',  color=C1, lw=2.5, ms=8, label='Score')
ax.plot(eta_vals, eta_pnls,   's--', color=C3, lw=1.8, ms=7, label='PnL medio')
ax2 = ax.twinx()
ax2.set_facecolor(AX)
ax2.plot(eta_vals, eta_cvars, '^:', color=C2, lw=1.8, ms=7, label='CVaR₁₀%')
ax2.tick_params(colors=CTXT, labelsize=9)
ax2.set_ylabel('CVaR₁₀% (USDC)', color=C2, fontsize=10)
ax2.spines['right'].set_edgecolor(C2); ax2.yaxis.label.set_color(C2)
opt_idx = np.argmax(eta_scores)
ax.axvline(eta_vals[opt_idx], color=C4, lw=1.5, ls=':', alpha=0.8)
ax.annotate(f'Óptimo η = {eta_vals[opt_idx]:.3f}',
            xy=(eta_vals[opt_idx], eta_scores[opt_idx]),
            xytext=(eta_vals[opt_idx]+0.03, eta_scores[opt_idx]-15),
            fontsize=8.5, color=C4,
            arrowprops=dict(arrowstyle='->', color=C4, lw=1.2))
ax.set_xlabel('Parámetro η (protección frente a selección adversa)', color=CTXT, fontsize=10)
ax.set_ylabel('Score / PnL medio (USDC)', color=CTXT, fontsize=10)
ax.set_title('Fig. 4.C — Sensibilidad al parámetro de protección adversa η\n'
             'N = 116 mercados de desarrollo  |  γ=1.5, δ_min=0.02, p_min=0.005, Q_MAX=100',
             color=CTXT, fontsize=10, pad=10)
lines1, lbl1 = ax.get_legend_handles_labels()
lines2, lbl2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, lbl1+lbl2, facecolor=BG, edgecolor=GRID,
          labelcolor=CTXT, fontsize=8.5)
ax.xaxis.label.set_color(CTXT); ax.yaxis.label.set_color(CTXT)
plt.tight_layout()
out_c = os.path.join(OUTPUT_DIR, 'fig4C_eta_score.png')
plt.savefig(out_c, dpi=150, bbox_inches='tight', facecolor=BG); plt.close()
print(f"Guardada: {out_c}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4.D — Scatter riesgo-retorno de todos los experimentos
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = base_fig(10, 6)

# Alpha (RQ0)
for lbl in ['α=0.00','α=0.10','α=0.25','α=0.50']:
    d = alpha_data[lbl]
    ax.scatter(d['cvar'], d['mean'], s=90, color=C2, zorder=5, alpha=0.9)
    ax.annotate(lbl, (d['cvar'], d['mean']), textcoords='offset points',
                xytext=(6,4), fontsize=7.5, color=C2)
ax.plot([alpha_data[l]['cvar'] for l in ['α=0.00','α=0.10','α=0.25','α=0.50']],
        [alpha_data[l]['mean'] for l in ['α=0.00','α=0.10','α=0.25','α=0.50']],
        '-', color=C2, lw=1, alpha=0.4)

# Q_MAX (RQ2)
qmax_colors = [C3]*4
for i,(lbl,qv) in enumerate(zip(qmax_lbls,qmax_vals)):
    d = qmax_data[lbl]
    mk = '*' if qv==100 else 'D'
    ax.scatter(d['cvar'], d['mean'], s=110, color=C3, marker=mk, zorder=5, alpha=0.9)
    ax.annotate(f'Q={qv}', (d['cvar'], d['mean']), textcoords='offset points',
                xytext=(6,-10), fontsize=7.5, color=C3)
ax.plot([qmax_data[l]['cvar'] for l in qmax_lbls],
        [qmax_data[l]['mean'] for l in qmax_lbls],
        '-', color=C3, lw=1, alpha=0.4)

# Eta (RQ5)
for lbl,ev in zip(eta_lbls, eta_vals):
    d = eta_data[lbl]
    mk = '*' if ev==0.05 else 'o'
    ax.scatter(d['cvar'], d['mean'], s=90, color=C4, marker=mk, zorder=5, alpha=0.9)
    ax.annotate(f'η={ev}', (d['cvar'], d['mean']), textcoords='offset points',
                xytext=(6,4), fontsize=7, color=C4)
ax.plot([eta_data[l]['cvar'] for l in eta_lbls],
        [eta_data[l]['mean'] for l in eta_lbls],
        '-', color=C4, lw=1, alpha=0.4)

# Referencia optima global
ref_cvar = eta_data['η=0.050']['cvar']
ref_mean = eta_data['η=0.050']['mean']
ax.scatter(ref_cvar, ref_mean, s=220, color=C1, marker='*', zorder=8, label='Óptimo calibrado')
ax.annotate('ÓPTIMO\nγ=1.5, η=0.05\np_min=0.005, Q=100',
            (ref_cvar, ref_mean), textcoords='offset points',
            xytext=(10, 12), fontsize=8, color=C1,
            arrowprops=dict(arrowstyle='->', color=C1, lw=1.2))

ax.axvline(0, color=CGRAY, lw=0.8, ls='--', alpha=0.5)
ax.set_xlabel('CVaR₁₀% (USDC)  ← mayor riesgo de cola', color=CTXT, fontsize=10)
ax.set_ylabel('PnL medio por mercado (USDC)', color=CTXT, fontsize=10)
ax.set_title('Fig. 4.D — Espacio riesgo-retorno: todos los experimentos de diseño\n'
             '◆ Q_MAX   ●/★ η adversa   ● α Black-Scholes   ★ Óptimo global',
             color=CTXT, fontsize=10, pad=10)
patches = [
    mpatches.Patch(color=C2, label='RQ0 — señal Black-Scholes (α)'),
    mpatches.Patch(color=C3, label='RQ2 — límite inventario (Q_MAX)'),
    mpatches.Patch(color=C4, label='RQ5 — protección adversa (η)'),
    mpatches.Patch(color=C1, label='Óptimo calibrado'),
]
ax.legend(handles=patches, facecolor=BG, edgecolor=GRID, labelcolor=CTXT, fontsize=8.5)
ax.xaxis.label.set_color(CTXT); ax.yaxis.label.set_color(CTXT)
plt.tight_layout()
out_d = os.path.join(OUTPUT_DIR, 'fig4D_riesgo_retorno.png')
plt.savefig(out_d, dpi=150, bbox_inches='tight', facecolor=BG); plt.close()
print(f"Guardada: {out_d}")

print("\n=== TABLA RQ0 COMPLETA (para TFM) ===")
print(f"{'α':<6} {'PnL_cash':>10} {'PnL_inv':>9} {'PnL_total':>10} {'CVaR':>8} {'Score':>9} {'pos':>4} {'neg':>4}")
for lbl in ['α=0.00','α=0.10','α=0.25','α=0.50']:
    d = alpha_data[lbl]
    print(f"{lbl:<6} {d['cash']:+10.2f} {d['inv']:+9.2f} {d['mean']:+10.2f} {d['cvar']:+8.3f} {d['score']:+9.2f}")

print("\nTodas las graficas generadas en", OUTPUT_DIR)
