# -*- coding: utf-8 -*-
import sys, os, pandas as pd, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

# --- Grid search ---
df = pd.read_csv('03_Desarrollo/datos/05_grid_search_resultados.csv')
df['score'] = df['pnl_medio'] + df['cvar_10']
best = df.loc[df['score'].idxmax()]
print('=== MEJOR COMBO GRID SEARCH (score=PnL+CVaR) ===')
for k in ['p_min','gamma','eta','delta_min','score','pnl_medio','cvar_10','pct_positivos','fills_medio']:
    print(f'  {k}: {best[k]}')
print()
print('Rango de PnL_medio en los 375 combos:')
print(f'  min={df["pnl_medio"].min():.2f}  max={df["pnl_medio"].max():.2f}  media={df["pnl_medio"].mean():.2f}')
print(f'  fills min={df["fills_medio"].min():.0f}  max={df["fills_medio"].max():.0f}  media={df["fills_medio"].mean():.0f}')
print(f'  CVaR min={df["cvar_10"].min():.2f}  max={df["cvar_10"].max():.2f}')

# Combo con los parametros definitivos (gamma=0.50, eta=0.050, delta_min=0.02, p_min=0.005)
match = df[(df['gamma']==0.50) & (df['eta']==0.05) & (df['delta_min']==0.02) & (df['p_min']==0.02)]
if len(match):
    print()
    print('Combo definitivo (g=0.5, e=0.05, dm=0.02, p_min=0.02):')
    print(match[['score','pnl_medio','cvar_10','fills_medio']].to_string())

# --- Baseline H1 ---
df2 = pd.read_csv('03_Desarrollo/datos/13_baseline_resultados.csv')
print()
print('=== BASELINE H1 ===')
for m, g in df2.groupby('modelo'):
    n_cero = (g['n_fills'] == 0).sum()
    print(f'{m}')
    print(f'  fills media={g["n_fills"].mean():.0f}  fills=0: {n_cero}/{len(g)}')
    print(f'  pnl media={g["pnl_final"].mean():.4f}  mediana={g["pnl_final"].median():.4f}')
    print(f'  pnl max={g["pnl_final"].max():.2f}  min={g["pnl_final"].min():.2f}')
    print()

bern = df2[df2['modelo'].str.contains('Bernoulli')]['pnl_final']
print('Distribucion PnL Bernoulli:')
print(f'  p10={np.percentile(bern,10):.2f}  p25={np.percentile(bern,25):.2f}  p50={np.percentile(bern,50):.2f}  p75={np.percentile(bern,75):.2f}  p90={np.percentile(bern,90):.2f}')
print(f'  >100 USDC: {(bern>100).sum()}/{len(bern)} mercados')
print(f'  <0 USDC:   {(bern<0).sum()}/{len(bern)} mercados')
print(f'  entre -5 y +5: {((bern>-5)&(bern<5)).sum()}/{len(bern)} mercados')
