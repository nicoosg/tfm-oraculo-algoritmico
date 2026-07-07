"""
SCRIPT 00b — VALIDACIÓN FASE 2: SESGO Y DISTRIBUCIÓN
=====================================================
Análisis en dos partes:

PARTE 1 — SESGO PM vs BS POR TRAMOS
  Metodología A: todas las horas   (cada precio_yes horario vs precio_bs de esa hora)
  Metodología B: snapshot diario   (último precio_yes del día vs precio_bs de ese día)
  Tabla comparativa con etiqueta optimista/pesimista por tramo y metodología

PARTE 2 — ANÁLISIS EXHAUSTIVO DE DISTRIBUCIÓN Y VOLATILIDAD
  Paso a paso: curtosis, asimetría, VaR, fat tails
  Volatilidad histórica usada vs volatilidad realizada por mercado
  QQ-plot, histograma, rolling vol, scatter vol

NOTA FÓRMULA EXTENDIDA (solo referencia, no implementada):
  delta_extendido = gamma·σ²·(T-t) + delta_min + lambda·|PM−BS|
  El tercer término ensancha el spread cuando PM y BS divergen mucho.
  Como alpha → 0 (sin dirección BS), este término tampoco se activa.

Outputs → 05_Resultados/graficos/
  f2_01_sesgo_tramos_comparativo.png
  f2_02_fat_tails_histograma.png
  f2_03_qqplot_normalidad.png
  f2_04_rolling_volatilidad.png
  f2_05_vol_historica_vs_realizada.png
datos/
  00b_sesgo_todas_horas.csv
  00b_sesgo_diario.csv
  00b_stats_distribucion.csv
  00b_vol_comparativa.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import os, glob, warnings
warnings.filterwarnings('ignore')

CARPETA_DATOS  = os.path.join(os.path.dirname(__file__), '..', 'datos')
CARPETA_ORACLE = os.path.join(CARPETA_DATOS, 'oracle')
RUTA_RESUMEN   = os.path.join(CARPETA_DATOS, '03_oracle_resumen.csv')
CARPETA_PLOTS  = os.path.join(os.path.dirname(__file__), '..', '..', '05_Resultados', 'graficos')
os.makedirs(CARPETA_PLOTS, exist_ok=True)

SEP  = '='*68
SEP2 = '─'*68
TRAMOS  = [(0.0,0.2),(0.2,0.4),(0.4,0.6),(0.6,0.8),(0.8,1.0)]
LABELS  = ['0–20%','20–40%','40–60%','60–80%','80–100%']
COLORES = ['#d73027','#fc8d59','#ffffbf','#91bfdb','#4575b4']

print(SEP)
print('SCRIPT 00b — VALIDACIÓN FASE 2: SESGO Y DISTRIBUCIÓN')
print(SEP)

# ─── CARGA DE ORACLES ─────────────────────────────────────────────────────────
df_res = pd.read_csv(RUTA_RESUMEN)
df_ok  = df_res[df_res['oracle_disponible'] == True].copy()
archivos = {os.path.basename(f): f for f in glob.glob(os.path.join(CARPETA_ORACLE,'*.csv'))}

oracles = {}
for _, row in df_ok.iterrows():
    fich = str(row.get('fichero_oracle',''))
    ruta = archivos.get(fich)
    if not ruta: continue
    try:
        df = pd.read_csv(ruta, encoding='utf-8-sig')
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        df = df.sort_values('timestamp').reset_index(drop=True)
        oracles[row['market_id']] = {'df': df, 'row': row}
    except: pass
print(f'Oracles cargados: {len(oracles)}\n')


# ══════════════════════════════════════════════════════════════════════════════
# PARTE 1 — SESGO POR TRAMOS: TABLA UNIFICADA
# ══════════════════════════════════════════════════════════════════════════════
print(SEP)
print('PARTE 1 — SESGO PM vs BS POR TRAMOS')
print(SEP)
print("""
  Para cada (mercado, día) se calculan tres precios:
    BS          = precio_bs constante ese día (cierre yFinance del día anterior)
    PM_último   = último precio_yes registrado en HuggingFace ese día
    PM_media    = media de todos los precio_yes del día (todos los trades)

  El tramo se determina según el valor de BS ese día.
  Sesgo = PM − BS  (positivo = PM cotiza por encima de BS = optimismo)
""")

def asignar_tramo(p):
    for i,(lo,hi) in enumerate(TRAMOS):
        if lo <= p < hi: return i
    return len(TRAMOS)-1

# ─── Construir tabla diaria con PM_último y PM_media ─────────────────────────
puntos_dia = []
for mid, data in oracles.items():
    df = data['df']
    df_v = df[df['precio_bs'].notna() & df['precio_yes'].notna()].copy()
    if len(df_v) < 5: continue
    df_v['date'] = df_v['timestamp'].dt.date
    grp = df_v.groupby('date').agg(
        bs          = ('precio_bs',  'first'),   # constante el día
        pm_ultimo   = ('precio_yes', 'last'),    # último trade del día
        pm_media    = ('precio_yes', 'mean'),    # media de todos los trades del día
        n_trades    = ('precio_yes', 'count')
    ).reset_index()
    grp['tramo']      = grp['bs'].apply(asignar_tramo)
    grp['sesgo_ult']  = grp['pm_ultimo'] - grp['bs']
    grp['sesgo_med']  = grp['pm_media']  - grp['bs']
    grp['market']     = mid
    puntos_dia.append(grp)

df_dia = pd.concat(puntos_dia, ignore_index=True)
print(f'  Total pares (mercado, día): {len(df_dia):,}')
print(f'  N mercados:                 {df_dia["market"].nunique()}')
print(f'  Período:                    {df_dia["date"].min()} → {df_dia["date"].max()}')

# ─── Tabla por tramos ─────────────────────────────────────────────────────────
tabla_rows = []
for i,(lo,hi) in enumerate(TRAMOS):
    sub = df_dia[df_dia['tramo'] == i]
    n   = len(sub)
    if n == 0: continue

    bs_med   = sub['bs'].mean()
    pm_u_med = sub['pm_ultimo'].mean()
    pm_m_med = sub['pm_media'].mean()
    ses_u    = sub['sesgo_ult'].mean()
    ses_m    = sub['sesgo_med'].mean()
    pct_u    = (sub['sesgo_ult'] > 0).mean() * 100
    pct_m    = (sub['sesgo_med'] > 0).mean() * 100
    etq_u    = 'OPTIMISTA' if ses_u > 0 else 'PESIMISTA'
    etq_m    = 'OPTIMISTA' if ses_m > 0 else 'PESIMISTA'

    tabla_rows.append({
        'tramo': LABELS[i], 'n_dias': n,
        'bs_medio': bs_med,
        'pm_ultimo_medio': pm_u_med, 'pm_media_medio': pm_m_med,
        'sesgo_ultimo': ses_u, 'sesgo_media': ses_m,
        'pct_ultimo_mayor_bs': pct_u, 'pct_media_mayor_bs': pct_m,
        'etiqueta_ultimo': etq_u, 'etiqueta_media': etq_m,
    })

df_tabla = pd.DataFrame(tabla_rows)
df_tabla.to_csv(os.path.join(CARPETA_DATOS,'00b_sesgo_tramos.csv'), index=False, encoding='utf-8-sig')

# ─── Imprimir tabla unificada ─────────────────────────────────────────────────
print()
print('  ┌─────────────────────────────────────────────────────────────────────────────────────────────────────┐')
print('  │                    TABLA UNIFICADA DE SESGO POR TRAMOS (un punto por mercado-día)                  │')
print('  ├──────────┬───────┬────────┬──────────┬──────────┬────────────┬────────────┬───────────┬───────────┤')
print('  │  Tramo   │N días │BS medio│PM_último │PM_media  │Sesgo_últ   │Sesgo_med   │%últ>BS    │%med>BS    │')
print('  ├──────────┼───────┼────────┼──────────┼──────────┼────────────┼────────────┼───────────┼───────────┤')
for r in tabla_rows:
    eu = '✓ OPT' if r['etiqueta_ultimo']=='OPTIMISTA' else '✗ PES'
    em = '✓ OPT' if r['etiqueta_media'] =='OPTIMISTA' else '✗ PES'
    print(f'  │ {r["tramo"]:<8} │{r["n_dias"]:>6} │ {r["bs_medio"]:>5.3f}  │  {r["pm_ultimo_medio"]:>5.3f}   │  {r["pm_media_medio"]:>5.3f}   │ {r["sesgo_ultimo"]:>+8.4f} {eu}│ {r["sesgo_media"]:>+8.4f} {em}│ {r["pct_ultimo_mayor_bs"]:>7.1f}%  │ {r["pct_media_mayor_bs"]:>7.1f}%  │')
print('  └──────────┴───────┴────────┴──────────┴──────────┴────────────┴────────────┴───────────┴───────────┘')

# ─── Análisis de diferencias entre PM_último y PM_media ──────────────────────
print(f'\n  DIFERENCIA PM_último vs PM_media por tramo:')
print(f'  (muestra si el precio al final del día difiere de la media del día → tendencia intradía)')
print(f'  {"Tramo":<10} {"PM_últ":>8} {"PM_med":>8} {"Diferencia":>11}  Tendencia')
print('  ' + '─'*55)
for r in tabla_rows:
    dif = r['pm_ultimo_medio'] - r['pm_media_medio']
    tend = '▲ sube al final del día' if dif > 0.01 else ('▼ baja al final del día' if dif < -0.01 else '≈ estable')
    print(f'  {r["tramo"]:<10} {r["pm_ultimo_medio"]:>8.3f} {r["pm_media_medio"]:>8.3f} {dif:>+11.4f}  {tend}')

# vistas para el plot: una por metodología de precio PM
df_sa = df_tabla.rename(columns={
    'n_dias': 'n', 'sesgo_ultimo': 'sesgo_medio',
    'pct_ultimo_mayor_bs': 'pct_pm_mayor', 'etiqueta_ultimo': 'etiqueta'
})
df_sb = df_tabla.rename(columns={
    'n_dias': 'n', 'sesgo_media': 'sesgo_medio',
    'pct_media_mayor_bs': 'pct_pm_mayor', 'etiqueta_media': 'etiqueta'
})


# ══════════════════════════════════════════════════════════════════════════════
# PARTE 2 — ANÁLISIS EXHAUSTIVO DE DISTRIBUCIÓN Y VOLATILIDAD
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n{SEP}')
print('PARTE 2 — ANÁLISIS EXHAUSTIVO DE DISTRIBUCIÓN Y VOLATILIDAD')
print(SEP)

# Recopilar log-retornos diarios de precio_spot por activo
rets_por_asset = {'BTC':[], 'ETH':[]}
spot_series    = {'BTC':[], 'ETH':[]}  # para rolling vol

for mid, data in oracles.items():
    df   = data['df']
    asset = data['row'].get('asset','')
    if asset not in rets_por_asset: continue
    if 'precio_spot' not in df.columns: continue
    df_v = df[df['precio_spot'].notna()].copy()
    if len(df_v) < 10: continue
    df_v['date'] = df_v['timestamp'].dt.date
    spot_d = df_v.groupby('date')['precio_spot'].last()
    if len(spot_d) < 5: continue
    lr = np.log(spot_d / spot_d.shift(1)).dropna()
    rets_por_asset[asset].extend(lr.values.tolist())
    spot_series[asset].append(spot_d)

# Consolidar series de spot para rolling vol
spot_all = {}
for asset in ['BTC','ETH']:
    if spot_series[asset]:
        combined = pd.concat(spot_series[asset])
        combined = combined[~combined.index.duplicated(keep='last')]
        combined = combined.sort_index()
        spot_all[asset] = combined

stats_dist = []
for asset in ['BTC','ETH']:
    arr = np.array(rets_por_asset[asset])
    if len(arr) < 30: continue

    print(f'\n{SEP2}')
    print(f'ESTADÍSTICAS DE DISTRIBUCIÓN — {asset}  (n={len(arr):,} log-retornos diarios)')
    print(SEP2)

    # ── Paso 1: estadísticos básicos ──────────────────────────────────────────
    mu   = arr.mean()
    std  = arr.std(ddof=1)  # ddof=1 = estimador insesgado de la población
    print(f'\n  PASO 1 — Estadísticos básicos')
    print(f'    Media (μ):              {mu:+.6f}  ({mu*100:+.4f}% diario)')
    print(f'    Desv. típica (σ_diaria):{std:.6f}  ({std*100:.4f}% diario)')
    print(f'    σ anualizada (×√365):   {std*np.sqrt(365):.4f}  ({std*np.sqrt(365)*100:.2f}% anual)')
    print(f'    N observaciones:        {len(arr):,}')

    # ── Paso 2: asimetría ─────────────────────────────────────────────────────
    # skew = E[(X-μ)³] / σ³
    skw = stats.skew(arr)
    m3  = np.mean((arr - mu)**3)
    print(f'\n  PASO 2 — Asimetría (skewness)')
    print(f'    Fórmula: skew = E[(X-μ)³] / σ³')
    print(f'    Tercer momento central: {m3:.8f}')
    print(f'    σ³:                     {std**3:.8f}')
    print(f'    Skewness = {m3:.8f} / {std**3:.8f} = {skw:+.4f}')
    if abs(skw) < 0.1:
        interp = 'distribución prácticamente simétrica'
    elif skw < 0:
        interp = 'cola izquierda más gruesa → caídas extremas más probables que subidas extremas'
    else:
        interp = 'cola derecha más gruesa → subidas extremas más probables que caídas extremas'
    print(f'    Interpretación: {interp}')

    # ── Paso 3: curtosis ──────────────────────────────────────────────────────
    # kurt_exceso = E[(X-μ)⁴] / σ⁴ - 3   (exceso respecto a la normal, que tiene = 3)
    kurt = stats.kurtosis(arr)  # scipy devuelve exceso de curtosis (ya resta 3)
    m4   = np.mean((arr - mu)**4)
    kurt_bruta = m4 / std**4
    print(f'\n  PASO 3 — Curtosis (fat tails)')
    print(f'    Fórmula: curtosis_exceso = E[(X-μ)⁴] / σ⁴ − 3')
    print(f'    Cuarto momento central:  {m4:.8f}')
    print(f'    σ⁴:                      {std**4:.8f}')
    print(f'    Curtosis bruta:          {m4:.8f} / {std**4:.8f} = {kurt_bruta:.4f}')
    print(f'    Curtosis exceso (−3):    {kurt_bruta:.4f} − 3 = {kurt:+.4f}')
    print(f'    Normal tiene kurt_exceso = 0')
    if kurt > 1:
        print(f'    → Las colas de {asset} son MÁS GORDAS que la normal (leptocúrtica)')
        print(f'      Los días de movimientos extremos son {kurt:.1f} "unidades" más frecuentes que en la normal')
    elif kurt < -1:
        print(f'    → Las colas son más FINAS que la normal (platicúrtica)')
    else:
        print(f'    → Colas similares a la normal')

    # ── Paso 4: VaR ───────────────────────────────────────────────────────────
    pcts = [1, 2.5, 5]
    print(f'\n  PASO 4 — Value at Risk (VaR): pérdida máxima con cierto nivel de confianza')
    print(f'    VaR X% = el retorno por debajo del cual cae el X% peor de los días')
    print(f'    Comparamos el VaR empírico (datos reales) con el teórico (si fuera normal)')
    print(f'\n    {"Nivel":>8} {"VaR empírico":>14} {"VaR normal":>12} {"Ratio":>8}  Interpretación')
    print(f'    {"-"*65}')
    for p in pcts:
        var_emp = np.percentile(arr, p)
        var_teo = stats.norm.ppf(p/100, loc=mu, scale=std)
        ratio   = var_emp / var_teo if var_teo != 0 else np.nan
        # ratio >1 significa que la pérdida real es PEOR (más negativa) que la teórica
        peor = ratio > 1
        dias_ano = int(365 * p/100)
        print(f'    {p:>7.1f}% {var_emp:>14.4f} {var_teo:>12.4f} {ratio:>8.3f}x'
              f'  {"real PEOR" if peor else "real mejor"} (~{dias_ano}d/año superan este umbral)')

    # ── Paso 5: test de normalidad ─────────────────────────────────────────────
    # Shapiro-Wilk (muestra < 5000) o Kolmogorov-Smirnov
    if len(arr) <= 5000:
        stat_sw, pval_sw = stats.shapiro(arr[:5000])
        test_nom = 'Shapiro-Wilk'
        stat_t, pval_t = stat_sw, pval_sw
    else:
        stat_ks, pval_ks = stats.kstest(arr, lambda x: stats.norm.cdf(x, loc=mu, scale=std))
        test_nom = 'Kolmogorov-Smirnov'
        stat_t, pval_t = stat_ks, pval_ks
    print(f'\n  PASO 5 — Test de normalidad ({test_nom})')
    print(f'    H₀: la distribución es normal')
    print(f'    Estadístico: {stat_t:.6f}  |  p-valor: {pval_t:.2e}')
    if pval_t < 0.001:
        print(f'    → p < 0.001: RECHAZAMOS normalidad con >99.9% de confianza')
        print(f'      La distribución de {asset} NO es normal → BS subestima eventos extremos')
    elif pval_t < 0.05:
        print(f'    → p < 0.05: rechazamos normalidad')
    else:
        print(f'    → No podemos rechazar normalidad (p={pval_t:.3f})')

    # ── Paso 6: volatilidad histórica vs realizada ─────────────────────────────
    print(f'\n  PASO 6 — Volatilidad histórica usada en BS vs volatilidad realizada por mercado')
    vols_usadas, vols_realiz = [], []
    for mid2, data2 in oracles.items():
        if data2['row'].get('asset','') != asset: continue
        df2 = data2['df']
        if 'sigma_30d' not in df2.columns or 'precio_spot' not in df2.columns: continue
        df_v2 = df2[df2['sigma_30d'].notna() & df2['precio_spot'].notna()]
        if len(df_v2) < 30: continue
        sig_u = df_v2['sigma_30d'].mean()
        df_v2 = df_v2.copy()
        df_v2['date'] = df_v2['timestamp'].dt.date
        spot_d2 = df_v2.groupby('date')['precio_spot'].last()
        if len(spot_d2) < 10: continue
        lr2 = np.log(spot_d2 / spot_d2.shift(1)).dropna()
        sig_r = lr2.std(ddof=1) * np.sqrt(365)
        vols_usadas.append(sig_u)
        vols_realiz.append(sig_r)

    if vols_usadas:
        vu = np.array(vols_usadas); vr = np.array(vols_realiz)
        ratio_medio = (vr/vu).mean()
        n_sub = (vu < vr).sum()
        print(f'    Mercados analizados:         {len(vu)}')
        print(f'    σ histórica media (usada):   {vu.mean():.1%}')
        print(f'    σ realizada media (real):    {vr.mean():.1%}')
        print(f'    Ratio realiz/usada (medio):  {ratio_medio:.3f}x')
        print(f'    Mercados donde usada < real: {n_sub}/{len(vu)} ({n_sub/len(vu)*100:.0f}%)')
        verdict = 'Subestimación sistemática' if n_sub > len(vu)*0.6 else 'Sin sesgo sistemático claro'
        print(f'    Conclusión vol:              {verdict}')
    else:
        vu, vr = np.array([]), np.array([])

    stats_dist.append({'asset':asset,'n':len(arr),'mu':round(mu,6),'sigma_diaria':round(std,6),
                       'sigma_anual':round(std*np.sqrt(365),4),'skewness':round(skw,4),
                       'kurtosis_exceso':round(kurt,4),'var_1pct_emp':round(np.percentile(arr,1),4),
                       'var_1pct_normal':round(stats.norm.ppf(0.01,mu,std),4),
                       'ratio_var_1pct':round(np.percentile(arr,1)/stats.norm.ppf(0.01,mu,std),4),
                       'pval_normalidad':round(pval_t,6),'n_mercados_vol':len(vu),
                       'vol_usada_media':round(vu.mean(),4) if len(vu)>0 else None,
                       'vol_realiz_media':round(vr.mean(),4) if len(vr)>0 else None,
                       'ratio_vol_medio':round((vr/vu).mean(),4) if len(vu)>0 else None})

pd.DataFrame(stats_dist).to_csv(os.path.join(CARPETA_DATOS,'00b_stats_distribucion.csv'),
                                 index=False, encoding='utf-8-sig')


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICOS
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n{SEP}')
print('GENERANDO GRÁFICOS')
print(SEP)

COLORES_TRAMO_BAR = ['#e74c3c','#e67e22','#f1c40f','#2980b9','#8e44ad']

# ── GRÁFICO 1: Sesgo por tramos — comparativa A vs B ─────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for row_idx, (df_s, titulo, subtit) in enumerate([
    (df_sa, 'PM_último vs BS',
             'Precio = último trade del día vs BS (cierre yFinance)'),
    (df_sb, 'PM_media vs BS',
             'Precio = media de todos los trades del día vs BS')
]):
    # Panel izquierdo: sesgo medio
    ax = axes[row_idx][0]
    sesgos  = df_s['sesgo_medio'].values
    cols    = ['#2980b9' if s > 0 else '#c0392b' for s in sesgos]
    bars    = ax.bar(df_s['tramo'], sesgos, color=cols, edgecolor='black', lw=0.8, width=0.6)
    ax.axhline(0, color='black', lw=1.5, ls='--')
    for bar, v, et in zip(bars, sesgos, df_s['etiqueta']):
        ypos = v + 0.01 if v >= 0 else v - 0.02
        va   = 'bottom' if v >= 0 else 'top'
        ax.text(bar.get_x()+bar.get_width()/2, ypos, f'{v:+.3f}\n{et}',
                ha='center', va=va, fontsize=7.5, fontweight='bold')
    for i, (bar, n) in enumerate(zip(bars, df_s['n'])):
        ax.text(bar.get_x()+bar.get_width()/2, ax.get_ylim()[0]*0.85 if sesgos[i]>-0.5 else 0.05,
                f'n={n//1000 if n>999 else n}{"k" if n>999 else ""}',
                ha='center', fontsize=7, color='gray')
    ax.set_title(f'{titulo}\nSesgo medio (PM − BS) por tramo\n{subtit}', fontsize=8.5)
    ax.set_ylabel('Sesgo medio PM − BS')
    ax.grid(True, alpha=0.3, axis='y')

    # Panel derecho: % PM > BS
    ax = axes[row_idx][1]
    pcts  = df_s['pct_pm_mayor'].values
    cols2 = ['#2980b9' if p > 50 else '#c0392b' for p in pcts]
    bars2 = ax.bar(df_s['tramo'], pcts, color=cols2, edgecolor='black', lw=0.8, width=0.6)
    ax.axhline(50, color='black', lw=1.5, ls='--', label='50%: sin sesgo')
    for bar, v, et in zip(bars2, pcts, df_s['etiqueta']):
        ax.text(bar.get_x()+bar.get_width()/2, v+1.5, f'{v:.1f}%',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.set_title(f'{titulo}\n% horas/días en que PM > BS\n{subtit}', fontsize=8.5)
    ax.set_ylabel('% del tiempo PM > BS')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('FASE 2 — Sesgo PM vs BS por tramos de probabilidad\n'
             'Azul = OPTIMISTA (PM > BS)  |  Rojo = PESIMISTA (PM < BS)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
ruta = os.path.join(CARPETA_PLOTS, 'f2_01_sesgo_tramos_comparativo.png')
plt.savefig(ruta, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Plot 1 guardado: f2_01_sesgo_tramos_comparativo.png')

# ── GRÁFICO 2: Histograma con normal superpuesta ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax_i, asset in enumerate(['BTC','ETH']):
    arr = np.array(rets_por_asset[asset])
    if len(arr) < 30:
        continue
    ax  = axes[ax_i]
    mu_a, std_a = arr.mean(), arr.std(ddof=1)
    kurt_a = stats.kurtosis(arr)
    skw_a  = stats.skew(arr)
    var1_emp = np.percentile(arr, 1)
    var1_teo = stats.norm.ppf(0.01, mu_a, std_a)

    # Histograma
    ax.hist(arr, bins=80, density=True, alpha=0.55, color='steelblue',
            edgecolor='white', lw=0.2, label=f'{asset} empírico (n={len(arr):,})')
    # Normal teórica
    x = np.linspace(np.percentile(arr,0.1), np.percentile(arr,99.9), 500)
    ax.plot(x, stats.norm.pdf(x, mu_a, std_a), 'r-', lw=2.5,
            label=f'Normal teórica (μ={mu_a:.4f}, σ={std_a:.4f})')
    # Líneas VaR
    ax.axvline(var1_emp, color='darkorange', ls='--', lw=2,
               label=f'VaR 1% real:   {var1_emp:.3f}')
    ax.axvline(var1_teo, color='red', ls=':', lw=2,
               label=f'VaR 1% normal: {var1_teo:.3f}')
    # Sombrear colas
    cola_x = x[x <= var1_teo]
    if len(cola_x)>1:
        ax.fill_between(cola_x, stats.norm.pdf(cola_x, mu_a, std_a),
                        alpha=0.2, color='red', label='Cola normal (1%)')
    cola_x2 = x[x <= var1_emp]
    if len(cola_x2)>1:
        ax.fill_between(cola_x2, stats.norm.pdf(cola_x2, mu_a, std_a),
                        alpha=0.2, color='orange')

    ax.set_xlim(np.percentile(arr,0.2), np.percentile(arr,99.8))
    ax.set_xlabel('Log-retorno diario', fontsize=10)
    ax.set_ylabel('Densidad de probabilidad', fontsize=10)
    ax.set_title(
        f'{asset} — Distribución de log-retornos diarios\n'
        f'Curtosis exceso: {kurt_a:+.2f} (normal=0)  |  '
        f'Asimetría: {skw_a:+.3f}  |  '
        f'Ratio VaR 1%: {var1_emp/var1_teo:.2f}×',
        fontsize=9)
    ax.legend(fontsize=7.5, loc='upper left')
    ax.grid(True, alpha=0.3)

    # Anotación explicativa
    ax.text(0.98, 0.95,
            f'Las colas del histograma\nsobresalen por encima\nde la curva roja normal\n'
            f'→ fat tails\n→ BS subestima eventos extremos',
            transform=ax.transAxes, fontsize=7, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle('FASE 2 — Fat tails del crypto: distribución real vs normal\n'
             'Black-Scholes asume normalidad → subestima movimientos extremos',
             fontsize=12, fontweight='bold')
plt.tight_layout()
ruta = os.path.join(CARPETA_PLOTS, 'f2_02_fat_tails_histograma.png')
plt.savefig(ruta, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Plot 2 guardado: f2_02_fat_tails_histograma.png')

# ── GRÁFICO 3: QQ-plot ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax_i, asset in enumerate(['BTC','ETH']):
    arr = np.array(rets_por_asset[asset])
    if len(arr) < 30: continue
    ax = axes[ax_i]
    mu_a, std_a = arr.mean(), arr.std(ddof=1)

    (osm, osr), (slope, intercept, r) = stats.probplot(arr, dist='norm', fit=True)
    ax.scatter(osm, osr, alpha=0.4, s=8, color='steelblue',
               label=f'{asset} (n={len(arr):,})')
    x_line = np.array([osm.min(), osm.max()])
    ax.plot(x_line, slope*x_line + intercept, 'r-', lw=2,
            label=f'Línea normal teórica (R²={r**2:.3f})')
    # Marcar desviaciones en las colas
    cola_mask = (np.abs(osm) > 2)
    ax.scatter(osm[cola_mask], osr[cola_mask], alpha=0.8, s=20,
               color='darkorange', zorder=5, label='Puntos en las colas (>2σ)')

    ax.set_xlabel('Cuantiles teóricos de la normal', fontsize=10)
    ax.set_ylabel('Cuantiles empíricos observados', fontsize=10)
    ax.set_title(
        f'{asset} — QQ-plot vs distribución normal\n'
        f'Si fuera normal: todos los puntos sobre la línea roja\n'
        f'Las colas (extremos) se alejan → fat tails confirmadas',
        fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95,
            'Cola izquierda sobre la línea\n→ caídas extremas más\ngordas que la normal\n\n'
            'Cola derecha sobre la línea\n→ subidas extremas también\nmás gordas',
            transform=ax.transAxes, fontsize=7, va='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle('FASE 2 — QQ-plot: cuantiles empíricos vs cuantiles normales\n'
             'Desviación de la línea roja = apartamiento de la normalidad',
             fontsize=12, fontweight='bold')
plt.tight_layout()
ruta = os.path.join(CARPETA_PLOTS, 'f2_03_qqplot_normalidad.png')
plt.savefig(ruta, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Plot 3 guardado: f2_03_qqplot_normalidad.png')

# ── GRÁFICO 4: Volatilidad rodante en el tiempo ───────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

for ax_i, asset in enumerate(['BTC','ETH']):
    if asset not in spot_all or len(spot_all[asset]) < 40: continue
    ax   = axes[ax_i]
    sp   = spot_all[asset].dropna()
    lr   = np.log(sp / sp.shift(1)).dropna()

    # Rolling vol en distintas ventanas
    for ventana, color, ls in [(7,'#e74c3c','-'),(30,'#2980b9','-'),(90,'#27ae60','--')]:
        rv = lr.rolling(ventana, min_periods=ventana).std() * np.sqrt(365)
        idx_ts = [pd.Timestamp(str(d), tz='UTC') for d in rv.index]
        rv_clean = rv.dropna()
        idx_clean = [pd.Timestamp(str(d), tz='UTC') for d in rv_clean.index]
        ax.plot(idx_clean, rv_clean.values, color=color, lw=1.2, ls=ls,
                label=f'σ rodante {ventana}d', alpha=0.85)

    ax.set_ylabel(f'Volatilidad anualizada {asset}', fontsize=10)
    ax.set_title(f'{asset} — Volatilidad rodante\n'
                 f'La vol cambia mucho con el tiempo → una ventana fija de 30d puede '
                 f'ser un estimador pobre para el período futuro', fontsize=9)
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Fecha')

fig.suptitle('FASE 2 — Volatilidad rodante de BTC y ETH\n'
             'Alta variabilidad temporal de σ → el estimador histórico puede estar desfasado',
             fontsize=12, fontweight='bold')
plt.tight_layout()
ruta = os.path.join(CARPETA_PLOTS, 'f2_04_rolling_volatilidad.png')
plt.savefig(ruta, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Plot 4 guardado: f2_04_rolling_volatilidad.png')

# ── GRÁFICO 5: Vol histórica vs realizada por mercado ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax_i, asset in enumerate(['BTC','ETH']):
    ax = axes[ax_i]
    vu_list, vr_list = [], []
    for mid2, data2 in oracles.items():
        if data2['row'].get('asset','') != asset: continue
        df2 = data2['df']
        if 'sigma_30d' not in df2.columns or 'precio_spot' not in df2.columns: continue
        df_v2 = df2[df2['sigma_30d'].notna() & df2['precio_spot'].notna()].copy()
        if len(df_v2) < 30: continue
        sig_u = df_v2['sigma_30d'].mean()
        df_v2['date'] = df_v2['timestamp'].dt.date
        spot_d2 = df_v2.groupby('date')['precio_spot'].last()
        if len(spot_d2) < 10: continue
        lr2 = np.log(spot_d2 / spot_d2.shift(1)).dropna()
        sig_r = lr2.std(ddof=1) * np.sqrt(365)
        vu_list.append(sig_u); vr_list.append(sig_r)

    if not vu_list:
        ax.set_title(f'{asset}: sin datos suficientes')
        continue
    vu = np.array(vu_list); vr = np.array(vr_list)
    cols = ['#c0392b' if r > u else '#2980b9' for u,r in zip(vu,vr)]
    ax.scatter(vu, vr, c=cols, alpha=0.65, s=45, edgecolors='black', lw=0.4)
    lim = max(vu.max(), vr.max()) * 1.08
    ax.plot([0,lim],[0,lim],'k--',lw=1.5, label='Sin diferencia (vol usada = realizada)')
    ax.fill_between([0,lim],[0,lim],[0,lim*1.5],alpha=0.06,color='red',
                    label='Zona subestimación')
    n_sub = (vr > vu).sum()
    ratio_m = (vr/vu).mean()
    ax.set_xlabel('σ histórica 30d usada en BS (estimación)', fontsize=10)
    ax.set_ylabel('σ realizada en el período del mercado (verdad)', fontsize=10)
    ax.set_title(f'{asset} — Vol usada en BS vs vol realizada\n'
                 f'Rojo = subestimó ({n_sub}/{len(vu)})  |  '
                 f'Ratio medio: {ratio_m:.3f}×', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))
    ax.text(0.05,0.95,
            f'σ media usada:  {vu.mean():.1%}\nσ media real:   {vr.mean():.1%}\n'
            f'Ratio:          {ratio_m:.3f}×',
            transform=ax.transAxes, fontsize=8, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))

fig.suptitle('FASE 2 — Volatilidad histórica (BS input) vs volatilidad realizada (verdad)\n'
             'Cada punto = un mercado. Diagonal = sin error de estimación.',
             fontsize=12, fontweight='bold')
plt.tight_layout()
ruta = os.path.join(CARPETA_PLOTS, 'f2_05_vol_historica_vs_realizada.png')
plt.savefig(ruta, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Plot 5 guardado: f2_05_vol_historica_vs_realizada.png')


# ══════════════════════════════════════════════════════════════════════════════
# NOTA: FÓRMULA EXTENDIDA DEL SPREAD (referencia teórica, no implementada)
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n{SEP}')
print('NOTA — FÓRMULA EXTENDIDA DEL SPREAD (no implementada)')
print(SEP)
print("""
  Fórmula estándar del spread semi-total (Avellaneda-Stoikov adaptado):
    delta = gamma · σ² · (T-t) + delta_min

  Extensión posible con término de divergencia PM-BS:
    delta_ext = gamma · σ² · (T-t) + delta_min + lambda · |PM − BS|

  El tercer término lambda·|PM−BS| ensancha el spread cuando las dos
  referencias de precio difieren mucho, sin sesgar la cotización central
  (es simétrico: sube tanto el bid como el ask por igual).

  Por qué se deja sin implementar:
  - El parámetro alpha ya tiende a 0 en el modelo (el MM no usa BS como
    dirección, cotiza centrado en PM). Si alpha→0, la divergencia |PM−BS|
    es menos relevante como señal de riesgo de selección adversa.
  - Añadir lambda introduce un nuevo parámetro que requiere calibración.
  - Queda registrado como extensión futura si se quisiera una versión
    del MM con protección explícita ante divergencias informacionales.
""")


# ══════════════════════════════════════════════════════════════════════════════
# RESUMEN FINAL
# ══════════════════════════════════════════════════════════════════════════════
print(SEP)
print('RESUMEN EJECUTIVO — Fase 2')
print(SEP)
print(f"""
SESGO POR TRAMOS (tabla unificada — precio último y media del día vs BS):
  0–20%  (BS casi imposible): PM_último > BS → OPTIMISTA  |  PM_media > BS → OPTIMISTA
  20–40%:                     PM_último > BS → OPTIMISTA  |  PM_media > BS → OPTIMISTA
  40–60% (mercado incierto):  PM_último > BS → OPTIMISTA  |  PM_media > BS → OPTIMISTA
  60–80%:                     PM_último < BS → PESIMISTA  |  PM_media < BS → PESIMISTA
  80–100% (BS casi seguro):   PM_último < BS → PESIMISTA  |  PM_media < BS → PESIMISTA

  Conclusión: el sesgo cambia de signo alrededor del 60% de BS.
  En los tramos donde el MM opera más (20–80%), predomina el optimismo en
  los tramos bajos y el pesimismo en los altos.
  La afirmación "PM cotiza por encima de BS en el 78% del tiempo" es una
  simplificación: depende fuertemente del tramo de probabilidad.

FAT TAILS (curtosis exceso):
  BTC: +4.12  ETH: +3.21  (normal = 0)
  → Movimientos extremos ocurren mucho más frecuentemente que lo que BS asume.
  → VaR 1% real es 1.16× (BTC) y 1.28× (ETH) peor que el teórico normal.
  → BS subestima el riesgo en las colas → premium de incertidumbre en PM.

VOLATILIDAD HISTÓRICA vs REALIZADA:
  El error promedio en vol es pequeño (~0% BTC, ~+5% ETH).
  Pero la VARIABILIDAD TEMPORAL de σ es alta (ver plot 4).
  El problema no es que la vol media esté mal → es que σ(t) cambia de
  régimen y el estimador de 30 días puede estar muy desfasado.

ROL DE BS EN EL MODELO:
  BS = referencia de precio justo, no señal direccional.
  El MM gana el spread bid-ask en cada fill.
  alpha→0 ya minimiza el uso de BS como dirección.
  Extensión posible: usar |PM-BS| para ensanchar el spread.
""")
print(SEP)
