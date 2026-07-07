"""
Genera f3_01_contribucion_terminos.png con la nueva formula eta_eff.
Ejecutar desde cualquier directorio.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

# Parametros del modelo
GAMMA = 0.50
ETA   = 0.030
P_MIN = 0.005

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta = os.path.join(BASE, "03_Desarrollo", "datos", "oracle",
                    "1473072_Will_Bitcoin_dip_to_65000_in_March.csv")

df = pd.read_csv(ruta, encoding='utf-8-sig')
col_t    = next(c for c in df.columns if 'restante' in c.lower())
p_pm_col = next(c for c in df.columns if 'yes' in c.lower())

df = df.sort_values(col_t, ascending=False).reset_index(drop=True)

s_arr   = np.clip(df[p_pm_col].values.astype(float), 1e-6, 1 - 1e-6)
t_arr   = df[col_t].values.astype(float)
T_TOTAL = float(np.nanmax(t_arr))

q_rel    = 1.0
p_riesgo = 1.0 - s_arr
sigma2   = s_arr * (1.0 - s_arr)

term1   = s_arr
term2   = q_rel * GAMMA * sigma2 * t_arr
eta_eff = ETA / (1.0 + t_arr / T_TOTAL)
term3   = eta_eff * q_rel * p_riesgo
r_t     = term1 - term2 - term3
dias    = t_arr * 365

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

ax1 = axes[0]
ax1.plot(dias, term1, color='#1f77b4', lw=1.5, label='s(t) = p_PM  (precio oracle, alpha=0)')
ax1.plot(dias, r_t,   color='#d62728', lw=1.5, linestyle='--', label='r(t)  reserve price')
ax1.set_ylabel('Probabilidad', fontsize=11)
ax1.set_title('s(t) y reserve price r(t)  [q = Q_MAX, peor caso inventario]', fontsize=12)
ax1.legend(loc='upper right', fontsize=9)
ax1.set_ylim(-0.05, 1.05)
ax1.axhline(P_MIN, color='gray', lw=0.7, linestyle=':')
ax1.axhline(1 - P_MIN, color='gray', lw=0.7, linestyle=':')
ax1.invert_xaxis()

ax2 = axes[1]
ax2.plot(dias, term2 * 100, color='#ff7f0e', lw=1.5,
         label='T2: (q/Qmax)*gamma*sigma^2*(T-t)  [riesgo trayectoria, decrece]')
ax2.plot(dias, term3 * 100, color='#2ca02c', lw=1.5,
         label='T3: eta_eff*(q/Qmax)*p_riesgo  [riesgo resolucion, crece]')
ax2.plot(dias, (term2 + term3) * 100, color='#9467bd', lw=1.5, linestyle='--',
         label='T2 + T3  [ajuste total sobre r(t)]')
ax2.set_ylabel('Ajuste (puntos %)', fontsize=11)
ax2.set_title('Contribucion de T2 y T3 al ajuste del reserve price  (positivo = baja r)', fontsize=12)
ax2.legend(loc='upper left', fontsize=9)
ax2.invert_xaxis()
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

ax3 = axes[2]
ax3.plot(dias, eta_eff, color='#8c564b', lw=1.5,
         label='eta_eff = eta / (1 + (T-t)/T_TOTAL)')
ax3.axhline(ETA,   color='gray', lw=1, linestyle=':',  label=f'eta (max al vencer) = {ETA}')
ax3.axhline(ETA/2, color='gray', lw=1, linestyle='--', label=f'eta/2 (inicio mercado) = {ETA/2:.3f}')
ax3.set_ylabel('eta_eff', fontsize=11)
ax3.set_xlabel('Dias restantes hasta vencimiento', fontsize=11)
ax3.set_title('Evolucion de eta_eff  (creciente conforme se acerca el vencimiento)', fontsize=12)
ax3.legend(loc='upper left', fontsize=9)
ax3.invert_xaxis()

T_dias = T_TOTAL * 365
s_med  = float(np.nanmedian(s_arr))
fig.suptitle(
    f'Analisis de contribucion de terminos  —  BTC dip 65k Marzo\n'
    f'T_TOTAL={T_dias:.0f} dias | s mediana={s_med:.3f} | gamma={GAMMA} | eta={ETA}',
    fontsize=13, fontweight='bold'
)

plt.tight_layout()
out = os.path.join(BASE, "05_Resultados", "graficos", "f3_01_contribucion_terminos.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"OK: {out}")
print(f"T_TOTAL = {T_TOTAL:.4f} anos = {T_dias:.1f} dias")
print(f"s rango: [{s_arr.min():.3f}, {s_arr.max():.3f}]  mediana={s_med:.3f}")
print(f"eta_eff rango: [{eta_eff.min():.4f}, {eta_eff.max():.4f}]")
print(f"T2 max (inicio): {term2.max():.4f}   T2 min (fin): {term2[t_arr < 0.001].mean():.5f}")
print(f"T3 min (inicio): {term3[t_arr > T_TOTAL*0.95].mean():.4f}   T3 max (fin): {term3[t_arr < 0.001].mean():.4f}")
