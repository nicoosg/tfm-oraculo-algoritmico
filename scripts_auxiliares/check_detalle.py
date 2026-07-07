# -*- coding: utf-8 -*-
import sys, os, pandas as pd, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

# --- Kappa por mercado (como lo hace el grid search) ---
df_trades_all = pd.read_parquet('03_Desarrollo/datos/trades_raw.parquet', columns=['market_id','timestamp','price','side'])
KAPPA_MIN_FALLBACK = 1.0
KAPPA_VENTANA_H = 6
kappa_por_mercado = {}
for mid, g in df_trades_all.groupby('market_id'):
    n_trades = len(g)
    duracion_h = max(KAPPA_VENTANA_H, (g['timestamp'].max() - g['timestamp'].min()) / 3600.0)
    kappa_por_mercado[str(mid)] = max(KAPPA_MIN_FALLBACK, n_trades / duracion_h)

kvals = list(kappa_por_mercado.values())
print('=== KAPPA POR MERCADO ===')
print(f'N mercados con trades: {len(kvals)}')
print(f'Mediana kappa: {np.median(kvals):.2f} t/h')
print(f'p10: {np.percentile(kvals,10):.2f}  p90: {np.percentile(kvals,90):.2f}')
print(f'Max: {max(kvals):.2f}  Min: {min(kvals):.2f}')
print()

# --- Verificar outcome prices (precio_yes.iloc[-1]) ---
import glob
CARPETA_ORACLE = '03_Desarrollo/datos/oracle'
archivos_oracle = {os.path.basename(f): f for f in glob.glob(CARPETA_ORACLE + '/*.csv')}
df_res = pd.read_csv('03_Desarrollo/datos/03_oracle_resumen.csv')
df_val = df_res[df_res['oracle_disponible'] == True].copy()
df_val = df_val.sort_values('fecha_limite').reset_index(drop=True)
df_dev = df_val.iloc[:int(len(df_val)*0.80)]

outcomes = []
for _, row in df_dev.iterrows():
    ruta = archivos_oracle.get(str(row.get('fichero_oracle','')))
    if not ruta:
        continue
    try:
        df_o = pd.read_csv(ruta, encoding='utf-8-sig')
        outcomes.append(float(df_o['precio_yes'].iloc[-1]))
    except Exception:
        pass

outcomes = np.array(outcomes)
print('=== OUTCOMES (precio_yes.iloc[-1]) dev set ===')
print(f'N: {len(outcomes)}')
print(f'Media: {outcomes.mean():.3f}  Mediana: {np.median(outcomes):.3f}')
print(f'==1.0: {(outcomes>=0.99).sum()}  ==0.0: {(outcomes<=0.01).sum()}  entre (0,1): {((outcomes>0.01)&(outcomes<0.99)).sum()}')
print(f'p10: {np.percentile(outcomes,10):.3f}  p25: {np.percentile(outcomes,25):.3f}  p50: {np.percentile(outcomes,50):.3f}  p75: {np.percentile(outcomes,75):.3f}  p90: {np.percentile(outcomes,90):.3f}')
print()

# --- Spreads tipicos con gamma=0.50 vs gamma=2.0 ---
print('=== SPREADS TIPICOS ===')
for gamma in [0.50, 2.00]:
    for p in [0.05, 0.20, 0.50]:
        sigma2 = p * (1-p)
        for t_rest in [0.25, 1.0]:
            kappa_yr = 10.0 * 8760  # kappa mediana ~10 t/h
            delta = max(gamma * sigma2 * t_rest + (2/gamma) * np.log(1 + gamma/kappa_yr), 0.02)
            print(f'  gamma={gamma:.1f} p={p:.2f} T-t={t_rest:.2f}  sigma2={sigma2:.4f}  delta={delta:.4f}')
