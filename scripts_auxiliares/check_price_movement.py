# -*- coding: utf-8 -*-
import sys, os, glob, pandas as pd, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

CARPETA_ORACLE = '03_Desarrollo/datos/oracle'
archivos_oracle = {os.path.basename(f): f for f in glob.glob(CARPETA_ORACLE + '/*.csv')}
df_res = pd.read_csv('03_Desarrollo/datos/03_oracle_resumen.csv')
df_val = df_res[df_res['oracle_disponible'] == True].sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)]

stats = []
for _, row in df_dev.iterrows():
    mid  = str(row['market_id'])
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        p    = df_o['precio_yes'].dropna().values
        col_t = next((c for c in df_o.columns if 'restante' in c.lower()), None)
        t_rest = df_o[col_t].dropna().values if col_t else np.array([])
        stats.append({
            'market_id': mid,
            'n_horas':   len(p),
            'p_mean':    p.mean(),
            'p_std':     p.std(),
            'p_min':     p.min(),
            'p_max':     p.max(),
            'p_rango':   p.max() - p.min(),
            'outcome':   float(p[-1]),
            't_total':   float(t_rest.max()) if len(t_rest) else np.nan,
            # sigma2 medio segun Bernoulli
            's2_bern_mean': (p * (1-p)).mean(),
        })
    except:
        pass

df_s = pd.DataFrame(stats)
print('=== DISTRIBUCION DE MOVIMIENTO DE PRECIO (N=%d mercados) ===' % len(df_s))
print()
print('p_mean:')
print('  <0.05:  %d mercados' % (df_s['p_mean'] < 0.05).sum())
print('  0.05-0.15: %d mercados' % ((df_s['p_mean']>=0.05) & (df_s['p_mean']<0.15)).sum())
print('  0.15-0.40: %d mercados' % ((df_s['p_mean']>=0.15) & (df_s['p_mean']<0.40)).sum())
print('  0.40-0.60: %d mercados' % ((df_s['p_mean']>=0.40) & (df_s['p_mean']<0.60)).sum())
print('  >0.60:  %d mercados' % (df_s['p_mean'] >= 0.60).sum())
print()
print('p_std (volatilidad de precio durante la vida del mercado):')
print('  <0.02:  %d mercados (precio muy estatico)' % (df_s['p_std'] < 0.02).sum())
print('  0.02-0.05: %d mercados' % ((df_s['p_std']>=0.02) & (df_s['p_std']<0.05)).sum())
print('  0.05-0.10: %d mercados' % ((df_s['p_std']>=0.05) & (df_s['p_std']<0.10)).sum())
print('  0.10-0.20: %d mercados' % ((df_s['p_std']>=0.10) & (df_s['p_std']<0.20)).sum())
print('  >0.20:  %d mercados (precio muy movido)' % (df_s['p_std'] >= 0.20).sum())
print()
print('p_rango (max-min durante la vida):')
print('  <0.05: %d' % (df_s['p_rango'] < 0.05).sum())
print('  0.05-0.15: %d' % ((df_s['p_rango']>=0.05) & (df_s['p_rango']<0.15)).sum())
print('  0.15-0.30: %d' % ((df_s['p_rango']>=0.15) & (df_s['p_rango']<0.30)).sum())
print('  >0.30: %d' % (df_s['p_rango'] >= 0.30).sum())
print()

# Filtros candidatos
f1 = df_s['p_std'] > 0.05
f2 = (df_s['p_mean'] > 0.10) & (df_s['p_mean'] < 0.90)
f3 = df_s['p_rango'] > 0.15
f4 = f1 & f2  # std alto Y no en extremos
f5 = df_s['s2_bern_mean'] > 0.05  # sigma2 medio Bernoulli > 0.05 (zona donde difiere de Constante-Media)

print('Filtros candidatos:')
print('  p_std > 0.05:                   N=%d' % f1.sum())
print('  0.10 < p_mean < 0.90:           N=%d' % f2.sum())
print('  p_rango > 0.15:                 N=%d' % f3.sum())
print('  p_std>0.05 AND p_mean en[0.1,0.9]: N=%d (RECOMENDADO)' % f4.sum())
print('  sigma2_Bernoulli_medio > 0.05:  N=%d' % f5.sum())
print()
print('--- Mercados que pasan filtro RECOMENDADO (p_std>0.05, p_mean in [0.1,0.9]) ---')
sub = df_s[f4][['market_id','n_horas','p_mean','p_std','p_rango','outcome','s2_bern_mean']].sort_values('p_std', ascending=False)
print(sub.to_string(index=False, float_format='%.3f'))
print()
print('En estos mercados, sigma2 medio Bernoulli = %.4f' % df_s[f4]['s2_bern_mean'].mean())
print('vs sigma2_Media constante = 0.0955')
print('Diferencia relativa: %.1f%%' % (100*(df_s[f4]['s2_bern_mean'].mean() - 0.0955)/0.0955))
