# -*- coding: utf-8 -*-
"""
Diagrama de arquitectura funcional del sistema A-S.
Muestra las tres funciones principales y el flujo del bucle hora a hora.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis("off")

# ── Paleta ──────────────────────────────────────────────────────────────────
C_OUTER   = "#1a1a2e"   # fondo exterior (simular_mercado)
C_LOOP    = "#16213e"   # fondo bucle hora a hora
C_FUNC    = "#0f3460"   # cajas de funciones internas
C_DATA    = "#e94560"   # cajas de datos de entrada/salida
C_FILL    = "#533483"   # sub-bloque fills
C_ARROW   = "#c8c8c8"
C_TEXT    = "#ffffff"
C_TITLE   = "#f0c040"
C_BORDER  = "#e94560"

def rect(ax, x, y, w, h, color, alpha=1.0, radius=0.15, lw=0, ec="none"):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=lw, edgecolor=ec,
                         facecolor=color, alpha=alpha, zorder=2)
    ax.add_patch(box)

def label(ax, x, y, text, size=9, color=C_TEXT, bold=False, ha="center", va="center", zorder=5):
    weight = "bold" if bold else "normal"
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color,
            fontweight=weight, zorder=zorder,
            fontfamily="monospace" if not bold else "sans-serif")

def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5, style="->"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw),
                zorder=6)

# ── 1. Contenedor exterior: simular_mercado ──────────────────────────────────
rect(ax, 0.3, 0.3, 13.4, 9.4, C_OUTER, alpha=0.95, radius=0.3, lw=2, ec=C_BORDER)
label(ax, 7.0, 9.45, "simular_mercado(df_oracle, df_trades, market_id)",
      size=11, bold=True, color=C_TITLE)

# ── 2. Entradas externas ─────────────────────────────────────────────────────
rect(ax, 0.6, 7.6, 2.5, 1.5, C_DATA, alpha=0.85, radius=0.15)
label(ax, 1.85, 8.55, "df_oracle", size=9, bold=True)
label(ax, 1.85, 8.20, "serie horaria", size=8)
label(ax, 1.85, 7.88, "p_PM, t_restante", size=8)

rect(ax, 0.6, 5.9, 2.5, 1.5, C_DATA, alpha=0.85, radius=0.15)
label(ax, 1.85, 6.85, "df_trades", size=9, bold=True)
label(ax, 1.85, 6.50, "trades individuales", size=8)
label(ax, 1.85, 6.18, "timestamp, price, side", size=8)

# ── 3. Inicialización ─────────────────────────────────────────────────────────
rect(ax, 3.7, 7.6, 3.2, 1.5, C_FUNC, alpha=0.9, radius=0.15)
label(ax, 5.3, 8.55, "Inicialización", size=9, bold=True, color=C_TITLE)
label(ax, 5.3, 8.22, "q = 0 | cash = 0", size=8)
label(ax, 5.3, 7.90, "kappa = fallback (5 trades/h)", size=8)
label(ax, 5.3, 7.63, "t_total = max(t_restante)", size=8)

arrow(ax, 3.10, 8.35, 3.70, 8.35)
arrow(ax, 3.10, 6.65, 3.70, 7.80)

# ── 4. Bucle principal ────────────────────────────────────────────────────────
rect(ax, 3.7, 0.7, 9.7, 6.6, C_LOOP, alpha=0.9, radius=0.2, lw=1.5, ec="#3a5f8a")
label(ax, 8.55, 7.05, "Para cada hora t en df_oracle", size=9, bold=True, color="#90c8f0")

# flecha init → bucle
arrow(ax, 5.3, 7.60, 5.3, 7.07, color="#90c8f0")

# 4a. Calcular s(t) y sigma2
rect(ax, 3.95, 5.8, 3.5, 0.95, C_FUNC, alpha=0.9, radius=0.12)
label(ax, 5.70, 6.41, "Precio de referencia", size=8.5, bold=True, color=C_TITLE)
label(ax, 5.70, 6.10, "s(t) = p_PM(t)", size=8.5)
label(ax, 5.70, 5.88, "σ²(t) = s(t)·(1−s(t))", size=8.5)

arrow(ax, 5.70, 6.95, 5.70, 6.76, color="#90c8f0")

# 4b. calcular_kappa
rect(ax, 3.95, 4.55, 3.5, 1.05, "#1e4d6e", alpha=0.95, radius=0.12, lw=1.5, ec="#5ab4d6")
label(ax, 5.70, 5.27, "calcular_kappa()", size=8.5, bold=True, color="#5ab4d6")
label(ax, 5.70, 4.98, "trades últimas 6 h → κ (trades/h)", size=8)
label(ax, 5.70, 4.73, "si n < mínimo: conservar κ previo", size=8)

arrow(ax, 5.70, 5.80, 5.70, 5.60, color=C_ARROW)

# 4c. calcular_cotizaciones
rect(ax, 3.95, 2.85, 3.5, 1.50, "#1e4d6e", alpha=0.95, radius=0.12, lw=1.5, ec="#5ab4d6")
label(ax, 5.70, 4.10, "calcular_cotizaciones()", size=8.5, bold=True, color="#5ab4d6")
label(ax, 5.70, 3.80, "entradas: s, σ², T−t, q, κ, T_total", size=8)
label(ax, 5.70, 3.55, "salidas: r, δ, bid, ask, η_eff", size=8)
label(ax, 5.70, 3.20, "suprime lado si r_raw ∉ [P_MIN, 1−P_MIN]", size=7.8)
label(ax, 5.70, 2.97, "devuelve None si ambos lados suprimidos", size=7.8)

arrow(ax, 5.70, 4.55, 5.70, 4.36, color=C_ARROW)

# 4d. Sub-bloque fills
rect(ax, 7.85, 2.85, 5.3, 3.95, C_FILL, alpha=0.85, radius=0.15, lw=1.2, ec="#a080cc")
label(ax, 10.50, 6.55, "Procesamiento de fills (por trade)", size=8.5, bold=True, color="#d0b0ff")

# Condición BUY
rect(ax, 8.05, 5.25, 4.9, 0.85, "#6a45a0", alpha=0.9, radius=0.10)
label(ax, 10.50, 5.82, "trade.price ≤ bid  AND  side='sell'", size=8)
label(ax, 10.50, 5.52, "→ FILL COMPRA:  q += TAM_ORDEN  |  cash −= bid·TAM_ORDEN", size=7.8)

# Condición SELL
rect(ax, 8.05, 4.18, 4.9, 0.85, "#6a45a0", alpha=0.9, radius=0.10)
label(ax, 10.50, 4.75, "trade.price ≥ ask  AND  side='buy'", size=8)
label(ax, 10.50, 4.45, "→ FILL VENTA:  q −= TAM_ORDEN  |  cash += ask·TAM_ORDEN", size=7.8)

# Recalculo intra-hora
rect(ax, 8.05, 3.08, 4.9, 0.80, "#6a45a0", alpha=0.9, radius=0.10)
label(ax, 10.50, 3.60, "Tras cada fill: recalcular cotizaciones", size=8, bold=True)
label(ax, 10.50, 3.30, "con nuevo q  (protección intra-hora)", size=8)

# flecha cotizaciones → fills
arrow(ax, 7.45, 3.60, 7.85, 3.60, color="#a080cc")
# flecha entre secciones dentro del bucle
arrow(ax, 5.70, 2.85, 5.70, 2.55, color=C_ARROW)
arrow(ax, 10.50, 2.85, 10.50, 2.55, color=C_ARROW)

# 4e. Registro de fila
rect(ax, 3.95, 1.55, 9.2, 0.80, C_FUNC, alpha=0.9, radius=0.12)
label(ax, 8.55, 2.10, "Registro de fila:", size=8.5, bold=True, color=C_TITLE)
label(ax, 8.55, 1.78, "timestamp  |  s, σ², r, δ, bid, ask, κ  |  q, q_rel  |  fill  |  PnL marcado = cash + q·s", size=8)

# ── 5. Salida ────────────────────────────────────────────────────────────────
rect(ax, 9.8, 7.65, 3.3, 1.4, C_DATA, alpha=0.85, radius=0.15)
label(ax, 11.45, 8.62, "DataFrame resultado", size=9, bold=True)
label(ax, 11.45, 8.32, "1 fila por hora cotizada", size=8)
label(ax, 11.45, 8.02, "estado + fills + PnL", size=8)
label(ax, 11.45, 7.75, "→ análisis posterior", size=8)

# flecha bucle → salida
arrow(ax, 11.45, 7.35, 11.45, 7.65, color=C_ARROW)
rect(ax, 9.8, 7.10, 3.3, 0.45, C_FUNC, alpha=0.8, radius=0.10)
label(ax, 11.45, 7.33, "return DataFrame(filas)", size=8.5, bold=True, color=C_TITLE)

# Flecha de retorno del bucle (iteración)
ax.annotate("", xy=(3.95, 4.65), xytext=(3.70, 4.65),
            arrowprops=dict(arrowstyle="->", color="#90c8f0", lw=1.2), zorder=6)
ax.annotate("", xy=(3.70, 6.98), xytext=(3.70, 1.55),
            arrowprops=dict(arrowstyle="-", color="#90c8f0", lw=1.2,
                            connectionstyle="arc3,rad=0"), zorder=6)
ax.plot([3.70, 3.95], [6.98, 6.98], color="#90c8f0", lw=1.2, zorder=6)
ax.annotate("", xy=(3.95, 6.30), xytext=(3.70, 6.30),
            arrowprops=dict(arrowstyle="->", color="#90c8f0", lw=1.2), zorder=6)

# Leyenda funciones
rect(ax, 0.45, 1.20, 2.85, 2.20, "#0a0a1a", alpha=0.8, radius=0.12, lw=1, ec="#555")
label(ax, 1.87, 3.18, "Leyenda", size=8.5, bold=True, color="#aaa")
rect(ax, 0.65, 2.72, 0.35, 0.28, C_DATA, alpha=0.85, radius=0.05)
label(ax, 2.0, 2.86, "Datos entrada / salida", size=7.8, color="#ddd", ha="left")
rect(ax, 0.65, 2.28, 0.35, 0.28, "#1e4d6e", alpha=0.95, radius=0.05, lw=1.2, ec="#5ab4d6")
label(ax, 2.0, 2.42, "Función reutilizable", size=7.8, color="#ddd", ha="left")
rect(ax, 0.65, 1.84, 0.35, 0.28, C_FUNC, alpha=0.9, radius=0.05)
label(ax, 2.0, 1.98, "Lógica del bucle principal", size=7.8, color="#ddd", ha="left")
rect(ax, 0.65, 1.40, 0.35, 0.28, C_FILL, alpha=0.85, radius=0.05)
label(ax, 2.0, 1.54, "Sub-bloque fills", size=7.8, color="#ddd", ha="left")

fig.patch.set_facecolor("#0d0d1a")
plt.tight_layout(pad=0.5)
plt.savefig(
    r"C:\Users\nico\Desktop\TFM\05_Resultados\graficos\arquitectura_funcional.png",
    dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
)
print("Guardado: arquitectura_funcional.png")
plt.close()
