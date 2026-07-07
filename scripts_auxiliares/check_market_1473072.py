# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os, glob, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(r'C:\Users\nico\Desktop\TFM')

CARPETA = '03_Desarrollo/datos'
ORACLE_DIR = os.path.join(CARPETA, 'oracle')
TRADES_PATH = os.path.join(CARPETA, 'trades_raw.parquet')

# Verificar tipo de market_id en parquet
df_trades = pd.read_parquet(TRADES_PATH, columns=['market_id', 'timestamp', 'price', 'side'])
print(f"market_id dtype en trades_raw: {df_trades['market_id'].dtype}")
print(f"Muestra de market_ids: {df_trades['market_id'].unique()[:5]}")

# Filtrar correctamente usando el tipo real del parquet
mid_check = 1473072
tr_int = df_trades[df_trades['market_id'] == mid_check]
tr_str = df_trades[df_trades['market_id'] == str(mid_check)]
print(f"\nFiltro int({mid_check}): {len(tr_int)} filas")
print(f"Filtro str('{mid_check}'): {len(tr_str)} filas")

# Usar el que funciona
tr = tr_int if len(tr_int) > 0 else tr_str
print(f"\nTrades CLOB para 1473072: {len(tr)}")
if len(tr) > 0:
    dur_h = (tr['timestamp'].max() - tr['timestamp'].min()) / 3600.0
    print(f"  SELL: {(tr['side']=='SELL').sum()}  BUY: {(tr['side']=='BUY').sum()}")
    print(f"  precio: min={tr['price'].min():.4f}  max={tr['price'].max():.4f}  mean={tr['price'].mean():.4f}")
    print(f"  duración: {dur_h:.1f}h ({dur_h/24:.1f} días)")
    print(f"  trades/hora: {len(tr)/dur_h:.1f}")
else:
    print("  ALERTA: 0 trades con ambos tipos de filtro")

# Verificar cuál mercado tiene max fills = 12976 en la simulación
# Simplemente ver la distribución de trades por mercado en el test
df_res = pd.read_csv(os.path.join(CARPETA, '03_oracle_resumen.csv'))
df_validos = df_res[df_res['oracle_disponible'] == True].sort_values('fecha_limite').reset_index(drop=True)
n_dev = int(len(df_validos) * 0.80)
df_test = df_validos.iloc[n_dev:].reset_index(drop=True)
test_mids = set(df_test['market_id'].astype(str).tolist())

# Para cada mercado test, contar trades CLOB reales
print("\n--- Trades CLOB por mercado test ---")
grupos = {str(m): len(g) for m, g in df_trades.groupby('market_id')}
for mid in sorted(test_mids, key=lambda x: grupos.get(x, 0), reverse=True):
    n = grupos.get(mid, 0)
    row = df_test[df_test['market_id'].astype(str) == mid].iloc[0]
    print(f"  {mid}: {n:6d} trades CLOB  (tend={float(row.get('tendencia', 0)) if 'tendencia' in row else 'n/a'})")
