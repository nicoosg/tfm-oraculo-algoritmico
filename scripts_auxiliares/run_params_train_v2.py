"""
Simula todos los mercados de TRAIN (80%) con los parametros calibrados.
Usa la misma funcion simular_mercado del script 05 (logica identica).
Compara NEW formula (eta_eff, sigma2=s*(1-s)) vs OLD (eta estatico, sigma2=sigma_30d^2).

Ejecutar: python scripts_auxiliares/run_params_train_v2.py
"""
import sys
import os
import numpy as np
import pandas as pd

# Apunta al directorio de codigo
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODIGO  = os.path.join(BASE, "03_Desarrollo", "codigo")
DATOS   = os.path.join(BASE, "03_Desarrollo", "datos")

sys.path.insert(0, CODIGO)

# Parametros calibrados
GAMMA     = 0.50
ETA       = 0.030
DELTA_MIN = 0.020
P_MIN     = 0.005
ALPHA     = 0.00

# ─── CONSTANTES ────────────────────────────────────────────────────────────────

Q_MAX            = 100.0
TAM_ORDEN        = 10.0
KAPPA_VENTANA_H  = 6
KAPPA_MIN_TRADES = 3
KAPPA_FALLBACK   = 1.0
T_MIN_ANIOS      = 1 / 8760
T_MAX_ANIOS      = 2.0


def _calcular_cotizaciones(s, sigma2, t_restante, q, kappa, gamma, eta, p_min, delta_min, t_total, use_eta_eff):
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = (1 - s) if q > 0 else (s if q < 0 else 0.0)

    if use_eta_eff:
        _t_total = t_total if t_total > 0 else t_restante
        eta_term = eta / (1.0 + t_restante / _t_total)
    else:
        eta_term = eta   # OLD: estatico

    r_raw    = s - q_rel * gamma * sigma2 * t_restante - eta_term * q_rel * p_riesgo
    kappa_yr = kappa * 8760.0
    delta    = max(gamma * sigma2 * t_restante + (2.0 / gamma) * np.log(1.0 + gamma / kappa_yr),
                   delta_min)

    bid_raw = r_raw - delta / 2.0
    ask_raw = r_raw + delta / 2.0
    bid = None if bid_raw < p_min else max(p_min, min(1.0 - p_min, bid_raw))
    ask = None if ask_raw > 1.0 - p_min else max(p_min, min(1.0 - p_min, ask_raw))

    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {"bid": bid, "ask": ask}


def simular_mercado_completo(df_oracle, df_trades, gamma, eta, p_min, delta_min,
                              use_eta_eff=True, use_sigma2_bernoulli=True):
    col_t = next((c for c in df_oracle.columns if "restante" in c.lower()), None)
    if col_t is None:
        return None

    df_o = df_oracle.copy()
    df_o["ts"] = pd.to_datetime(df_o["timestamp"], utc=True)
    df_o = df_o.sort_values("ts").reset_index(drop=True)

    ts_oracle  = df_o["ts"].values.astype("int64")
    p_pm_arr   = df_o["precio_yes"].values
    p_bs_arr   = df_o["precio_bs"].values if "precio_bs" in df_o.columns else np.full(len(df_o), np.nan)
    s30d_arr   = df_o["sigma_30d"].values if "sigma_30d" in df_o.columns else None
    t_rest_arr = df_o[col_t].values
    t_total    = float(np.nanmax(t_rest_arr))
    hora_ns    = np.int64(3_600_000_000_000)
    ventana_ns = np.int64(KAPPA_VENTANA_H * hora_ns)

    if df_trades is not None and len(df_trades) > 0:
        orden       = np.argsort(df_trades["timestamp"].values)
        trade_ts_ns = (df_trades["timestamp"].values[orden] * 1_000_000_000).astype("int64")
        trade_price = df_trades["price"].values[orden]
        raw_side    = df_trades["side"].values[orden] if "side" in df_trades.columns else np.full(len(orden), "")
        trade_side  = np.array([str(x).lower() if x else "" for x in raw_side])
        tiene_trades = True
    else:
        trade_ts_ns, trade_price, trade_side = (np.array([], dtype="int64"),
                                                 np.array([], dtype="float64"),
                                                 np.array([], dtype=object))
        tiene_trades = False

    q, cash, kappa = 0.0, 0.0, KAPPA_FALLBACK
    pnl_serie    = []
    n_activas    = 0
    n_buy = n_sell = 0

    for i in range(len(df_o)):
        t_rest = t_rest_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm):
            continue

        ts_i = ts_oracle[i]
        p_bs = p_bs_arr[i]
        s_blend = ALPHA * p_bs + (1 - ALPHA) * p_pm if not np.isnan(p_bs) else p_pm
        if not np.isnan(p_bs):
            s_blend = max(s_blend, p_pm)
        s = float(np.clip(s_blend, 1e-6, 1 - 1e-6))

        if use_sigma2_bernoulli:
            sigma2 = s * (1.0 - s)
        else:
            # OLD: sigma_30d^2 del oracle
            s30 = s30d_arr[i] if s30d_arr is not None else np.nan
            sigma2 = float(s30 ** 2) if not np.isnan(s30) else s * (1.0 - s)

        if tiene_trades:
            i0 = np.searchsorted(trade_ts_ns, ts_i - ventana_ns, side="left")
            i1 = np.searchsorted(trade_ts_ns, ts_i,              side="left")
            if (i1 - i0) >= KAPPA_MIN_TRADES:
                kappa = (i1 - i0) / KAPPA_VENTANA_H

        cot = _calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total, use_eta_eff)
        if cot is None:
            pnl_serie.append(cash + q * s)
            continue

        n_activas += 1
        bid = cot["bid"]
        ask = cot["ask"]

        if tiene_trades:
            j0 = np.searchsorted(trade_ts_ns, ts_i,           side="left")
            j1 = np.searchsorted(trade_ts_ns, ts_i + hora_ns, side="left")
            for j in range(j0, j1):
                p   = trade_price[j]
                sdj = trade_side[j]
                es_venta  = (sdj == "sell") or (sdj == "")
                es_compra = (sdj == "buy")  or (sdj == "")

                if bid is not None and p <= bid and q < Q_MAX and s >= p_min and es_venta:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill
                    n_buy += 1
                    cot2 = _calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total, use_eta_eff)
                    bid = cot2["bid"] if cot2 else None
                    ask = cot2["ask"] if cot2 else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1.0 - p_min and es_compra:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill
                    n_sell += 1
                    cot2 = _calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, gamma, eta, p_min, delta_min, t_total, use_eta_eff)
                    bid = cot2["bid"] if cot2 else None
                    ask = cot2["ask"] if cot2 else None

        pnl_serie.append(cash + q * s)

    if not pnl_serie:
        return None

    # Marcar inventario al precio final real
    if "precio_yes" in df_o.columns:
        outcome = float(np.clip(df_o["precio_yes"].iloc[-1], 0.0, 1.0))
        pnl_serie[-1] = cash + q * outcome

    return {
        "pnl_final": float(pnl_serie[-1]),
        "n_fills":   n_buy + n_sell,
        "n_buy":     n_buy,
        "n_sell":    n_sell,
        "n_horas":   len(pnl_serie),
        "pct_activas": n_activas / max(len(pnl_serie), 1),
        "pnl_serie": pnl_serie,
    }


# ─── CARGA DE DATOS ────────────────────────────────────────────────────────────

ORACLE_DIR = os.path.join(DATOS, "oracle")
df_res = pd.read_csv(os.path.join(DATOS, "03_oracle_resumen.csv"))
df_val = df_res[df_res["oracle_disponible"] == True].copy()
if "fecha_limite" in df_val.columns:
    df_val = df_val.sort_values("fecha_limite").reset_index(drop=True)
n_dev  = int(len(df_val) * 0.80)
df_dev = df_val.iloc[:n_dev].copy()

print(f"Mercados en TRAIN (80%): {len(df_dev)}")
df_trades_all = pd.read_parquet(os.path.join(DATOS, "trades_raw.parquet"))
print(f"Trades en cache: {len(df_trades_all):,}")

# ─── SIMULACIONES ─────────────────────────────────────────────────────────────

def run_todos(label, use_eta_eff, use_sigma2_bernoulli):
    resultados = []
    for _, fila in df_dev.iterrows():
        mid    = str(fila["market_id"])
        fich   = fila.get("fichero_oracle", "")
        if not isinstance(fich, str) or not fich:
            continue
        ruta_o = os.path.join(ORACLE_DIR, fich)
        if not os.path.exists(ruta_o):
            continue
        df_o  = pd.read_csv(ruta_o, encoding="utf-8-sig")
        df_tr = df_trades_all[df_trades_all["market_id"] == mid].copy()

        res = simular_mercado_completo(df_o, df_tr if len(df_tr) > 0 else None,
                                        GAMMA, ETA, P_MIN, DELTA_MIN,
                                        use_eta_eff, use_sigma2_bernoulli)
        if res is None:
            continue
        res["market_id"] = mid
        res["question"]  = str(fila.get("question", ""))[:55]
        resultados.append({k: v for k, v in res.items() if k != "pnl_serie"})
        res_pnl = res["pnl_serie"]
    return pd.DataFrame(resultados)


def metricas(df_r, label):
    pnl = df_r["pnl_final"].values
    cvar_q   = np.percentile(pnl, 10)
    cvar_10  = pnl[pnl <= cvar_q].mean()
    score    = pnl.mean() + cvar_10
    print(f"\n{'='*62}")
    print(f"  {label}")
    print(f"{'='*62}")
    print(f"  Mercados          : {len(df_r)}")
    print(f"  Score (PnL+CVaR)  : {score:+.2f}")
    print(f"  PnL medio         : {pnl.mean():+.2f}")
    print(f"  CVaR(10%)         : {cvar_10:+.2f}")
    print(f"  % positivos       : {(pnl>0).mean():.1%}")
    print(f"  Fills medio       : {df_r['n_fills'].mean():.0f}")
    return {"score": score, "pnl_medio": pnl.mean(), "cvar_10": cvar_10,
            "pct_pos": (pnl>0).mean(), "fills": df_r["n_fills"].mean()}


print("\n[1/2] Simulando con formula ANTIGUA (eta estatico, sigma2=sigma_30d^2)...")
df_old = run_todos("OLD", use_eta_eff=False, use_sigma2_bernoulli=False)
m_old  = metricas(df_old, "OLD: eta=0.030 estatico  |  sigma2=sigma_30d^2")

print("\n[2/2] Simulando con formula NUEVA (eta_eff, sigma2=s*(1-s))...")
df_new = run_todos("NEW", use_eta_eff=True, use_sigma2_bernoulli=True)
m_new  = metricas(df_new, "NEW: eta_eff tiempo-variable  |  sigma2=s*(1-s)")

print(f"\n{'='*62}")
print("  COMPARACION OLD vs NEW")
print(f"{'='*62}")
for k in ["score", "pnl_medio", "cvar_10", "pct_pos", "fills"]:
    old_v = m_old[k]
    new_v = m_new[k]
    delta = new_v - old_v
    sign  = "+" if delta > 0 else ""
    pct   = f"{sign}{delta:.2f}" if abs(old_v) < 0.001 else f"{sign}{delta/abs(old_v)*100:.1f}%"
    fmt   = ".1%" if k == "pct_pos" else ".1f"
    print(f"  {k:12s}: OLD={old_v:{fmt}}  NEW={new_v:{fmt}}  Δ={pct}")

# Tabla mercado a mercado
df_comp = df_old[["market_id", "question", "pnl_final", "n_fills"]].rename(
    columns={"pnl_final": "pnl_old", "n_fills": "fills_old"})
df_comp = df_comp.merge(
    df_new[["market_id", "pnl_final", "n_fills"]].rename(
        columns={"pnl_final": "pnl_new", "n_fills": "fills_new"}),
    on="market_id", how="outer")
df_comp["delta_pnl"] = df_comp["pnl_new"] - df_comp["pnl_old"]
df_comp = df_comp.sort_values("delta_pnl")

print("\nTop 5 mercados donde NEW EMPEORA mas:")
print(df_comp.head(5)[["question","pnl_old","pnl_new","delta_pnl","fills_old","fills_new"]].to_string(index=False))
print("\nTop 5 mercados donde NEW MEJORA mas:")
print(df_comp.tail(5)[["question","pnl_old","pnl_new","delta_pnl","fills_old","fills_new"]].to_string(index=False))

# Guardar
df_comp.to_csv(os.path.join(DATOS, "comparacion_old_vs_new_formula.csv"), index=False)
print(f"\nGuardado: comparacion_old_vs_new_formula.csv")
