"""
Imprime tabla hora a hora de cotizaciones del mercado BTC dip 65k Marzo.
q fijo = 30 USDC (30% de Q_MAX) para mostrar todas las contribuciones.
"""
import pandas as pd
import numpy as np
import os

GAMMA      = 0.50
ETA        = 0.030
P_MIN      = 0.005
DELTA_MIN  = 0.020
KAPPA      = 1.0    # t/h (fallback sin trades)
Q_MAX      = 100.0
q          = 30.0   # inventario fijo representativo

BASE  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta  = os.path.join(BASE, "03_Desarrollo", "datos", "oracle",
                     "1473072_Will_Bitcoin_dip_to_65000_in_March.csv")

df    = pd.read_csv(ruta, encoding='utf-8-sig')
col_t = next(c for c in df.columns if 'restante' in c.lower())
s_col = next(c for c in df.columns if 'yes' in c.lower())
df    = df.sort_values(col_t, ascending=False).reset_index(drop=True)

T_TOTAL    = float(df[col_t].max())
kappa_year = KAPPA * 8760.0
q_rel      = q / Q_MAX

print(f"Mercado : BTC dip 65000 Marzo  (T_TOTAL = {T_TOTAL*365:.1f} dias)")
print(f"Params  : gamma={GAMMA}  eta={ETA}  delta_min={DELTA_MIN}  p_min={P_MIN}")
print(f"Inventario fijo: q={q} USDC ({q/Q_MAX*100:.0f}% Q_MAX)  =>  q_rel={q_rel:.2f}")
print()

HDR = (f"{'h':>4}  {'dia':>5}  {'s(t)':>6}  {'T2':>6}  {'etaEff':>7}  "
       f"{'T3':>6}  {'r(t)':>6}  {'delta':>6}  {'bid':>6}  {'ask':>6}")
SEP = "-" * len(HDR)
print(HDR)
print(SEP)

for _, row in df.iterrows():
    t_rest = row[col_t]
    s_raw  = row[s_col]
    if pd.isna(t_rest) or pd.isna(s_raw):
        continue

    s       = float(np.clip(s_raw, 1e-6, 1 - 1e-6))
    sigma2  = s * (1.0 - s)
    p_risk  = 1.0 - s          # q > 0: riesgo de resolucion NO
    eta_eff = ETA / (1.0 + t_rest / T_TOTAL)

    T2      = q_rel * GAMMA * sigma2 * t_rest
    T3      = eta_eff * q_rel * p_risk
    r_raw   = s - T2 - T3

    gk        = GAMMA / kappa_year
    delta_raw = GAMMA * sigma2 * t_rest + (2.0 / GAMMA) * np.log(1.0 + gk)
    delta     = max(delta_raw, DELTA_MIN)

    bid_raw = r_raw - delta / 2.0
    ask_raw = r_raw + delta / 2.0
    bid     = None if bid_raw < P_MIN  else max(P_MIN, min(1 - P_MIN, bid_raw))
    ask     = None if ask_raw > 1-P_MIN else max(P_MIN, min(1 - P_MIN, ask_raw))

    h   = round((T_TOTAL - t_rest) * 8760)
    dia = t_rest * 365
    b_s = f"{bid:.4f}" if bid is not None else "  ----"
    a_s = f"{ask:.4f}" if ask is not None else "  ----"

    print(f"{h:>4}  {dia:>5.2f}  {s:.4f}  {T2:.4f}  {eta_eff:.5f}  "
          f"{T3:.4f}  {r_raw:.4f}  {delta:.4f}  {b_s}  {a_s}")

print(SEP)
print(f"({len(df)} filas totales)")
