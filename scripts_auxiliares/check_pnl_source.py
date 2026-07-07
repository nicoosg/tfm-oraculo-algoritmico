# -*- coding: utf-8 -*-
import sys, os, pandas as pd, numpy as np, glob
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

df = pd.read_csv('03_Desarrollo/datos/05_grid_search_resultados.csv')
df['score'] = df['pnl_medio'] + df['cvar_10']
print('Grid search P_MIN buscados:', sorted(df['p_min'].unique()))
print('Grid search gamma buscados:', sorted(df['gamma'].unique()))
print()

for pm in [0.02, 0.05]:
    match = df[(df['gamma']==0.50) & (df['eta']==0.05) & (df['delta_min']==0.02) & (df['p_min']==pm)]
    if len(match):
        r = match.iloc[0]
        print('p_min=%s g=0.5 e=0.05 dm=0.02: PnL=%.2f CVaR=%.2f Score=%.2f fills=%.0f' % (
            pm, r['pnl_medio'], r['cvar_10'], r['score'], r['fills_medio']))

print()
df2 = pd.read_csv('03_Desarrollo/datos/13_baseline_resultados.csv')
bern = df2[df2['modelo'].str.contains('Bernoulli')][['market_id','pnl_final','n_fills']].rename(columns={'pnl_final':'pnl_B','n_fills':'fills_B'})
cte  = df2[df2['modelo'].str.contains('Media')][['market_id','pnl_final','n_fills']].rename(columns={'pnl_final':'pnl_C','n_fills':'fills_C'})
m = bern.merge(cte, on='market_id')
m['diff'] = m['pnl_B'] - m['pnl_C']
print('Diferencia PnL Bernoulli vs Constante-Media (por mercado):')
print('  Media diff: %.4f' % m['diff'].mean())
print('  Max diff:   %.4f' % m['diff'].max())
print('  Min diff:   %.4f' % m['diff'].min())
print('  Std diff:   %.4f' % m['diff'].std())
print('  Bernoulli > Constante: %d/%d mercados' % ((m['diff']>0).sum(), len(m)))
print('  Fills identicos: %d/%d mercados' % ((m['fills_B']==m['fills_C']).sum(), len(m)))
print()

CARPETA_ORACLE = '03_Desarrollo/datos/oracle'
archivos_oracle = {os.path.basename(f): f for f in glob.glob(CARPETA_ORACLE + '/*.csv')}
df_res = pd.read_csv('03_Desarrollo/datos/03_oracle_resumen.csv')
df_val = df_res[df_res['oracle_disponible'] == True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)]

outcomes = {}
for _, row in df_dev.iterrows():
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if ruta:
        try:
            df_o = pd.read_csv(ruta, encoding='utf-8-sig')
            outcomes[str(row['market_id'])] = float(df_o['precio_yes'].iloc[-1])
        except:
            pass

bern['outcome'] = bern['market_id'].map(lambda x: outcomes.get(str(x), np.nan))
yes_mask = bern['outcome'] >= 0.99
no_mask  = bern['outcome'] <= 0.01
print('Mercados YES (outcome>=0.99): %d/%d' % (yes_mask.sum(), len(bern)))
print('Mercados NO  (outcome<=0.01): %d/%d' % (no_mask.sum(), len(bern)))
print('PnL medio YES markets: %.2f' % bern[yes_mask]['pnl_B'].mean())
print('PnL medio NO  markets: %.2f' % bern[no_mask]['pnl_B'].mean())
print()
print('Distribucion PnL en YES markets:')
print(bern[yes_mask]['pnl_B'].describe().to_string())
print()
print('Distribucion PnL en NO markets:')
print(bern[no_mask]['pnl_B'].describe().to_string())
