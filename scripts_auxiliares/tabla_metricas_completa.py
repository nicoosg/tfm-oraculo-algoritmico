"""
Genera tabla completa de metricas para TRAIN (80%) y TEST (20%).
Parametros: gamma=0.50, eta=0.050, delta_min=0.020, p_min=0.005, alpha=0.00
Formula: sigma2=s*(1-s), eta_eff tiempo-variable (nueva formula Fase 3).
"""
import numpy as np
import pandas as pd
import os

GAMMA     = 0.50
ETA       = 0.050
DELTA_MIN = 0.020
P_MIN     = 0.005
ALPHA     = 0.00   # se sobreescribe en el bucle

Q_MAX           = 100.0
TAM_ORDEN       = 10.0
KAPPA_VENTANA_H = 6
KAPPA_MIN       = 3
KAPPA_FB        = 1.0
T_MIN           = 1 / 8760
T_MAX           = 2.0

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS      = os.path.join(BASE, "03_Desarrollo", "datos")
ORACLE_DIR = os.path.join(DATOS, "oracle")


def calcular_cotizaciones(s, sigma2, t_rest, q, kappa, t_total, alpha_val=0.0):
    if t_rest < T_MIN or t_rest > T_MAX or sigma2 <= 0 or kappa <= 0:
        return None
    q_rel    = q / Q_MAX
    p_riesgo = (1 - s) if q > 0 else (s if q < 0 else 0.0)
    eta_eff  = ETA / (1.0 + t_rest / (t_total if t_total > 0 else t_rest))
    r_raw    = s - q_rel * GAMMA * sigma2 * t_rest - eta_eff * q_rel * p_riesgo
    delta    = max(GAMMA * sigma2 * t_rest + (2.0 / GAMMA) * np.log(1.0 + GAMMA / (kappa * 8760)),
                   DELTA_MIN)
    bid_raw, ask_raw = r_raw - delta / 2, r_raw + delta / 2
    bid = None if bid_raw < P_MIN else max(P_MIN, min(1 - P_MIN, bid_raw))
    ask = None if ask_raw > 1 - P_MIN else max(P_MIN, min(1 - P_MIN, ask_raw))
    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None
    return {"bid": bid, "ask": ask}


def simular(df_oracle, df_trades, alpha_val=0.0):
    df_o = df_oracle.copy()
    df_o["ts"] = pd.to_datetime(df_o["timestamp"], utc=True)
    df_o = df_o.sort_values("ts").reset_index(drop=True)
    col_t = next((c for c in df_o.columns if "restante" in c.lower()), None)
    if col_t is None:
        return None

    ts_arr   = df_o["ts"].values.astype("datetime64[ns]").astype("int64")
    p_pm_arr = df_o["precio_yes"].values
    p_bs_arr = df_o["precio_bs"].values if "precio_bs" in df_o.columns else np.full(len(df_o), np.nan)
    t_arr    = df_o[col_t].values
    t_total  = float(np.nanmax(t_arr))
    hora_ns  = np.int64(3_600_000_000_000)
    vent_ns  = np.int64(KAPPA_VENTANA_H * hora_ns)

    if df_trades is not None and len(df_trades) > 0:
        orden   = np.argsort(df_trades["timestamp"].values)
        tr_ts   = (df_trades["timestamp"].values[orden] * 1_000_000_000).astype("int64")
        tr_p    = df_trades["price"].values[orden]
        raw_sd  = df_trades["side"].values[orden] if "side" in df_trades.columns else np.full(len(orden), "")
        tr_sd   = np.array([str(x).lower() if x else "" for x in raw_sd])
        hay_tr  = True
    else:
        tr_ts, tr_p, tr_sd = np.array([], "int64"), np.array([], "float64"), np.array([], object)
        hay_tr = False

    q, cash, kappa = 0.0, 0.0, KAPPA_FB
    pnl_serie = []
    n_act = n_buy = n_sell = 0
    max_q = 0.0

    for i in range(len(df_o)):
        t_rest = t_arr[i]
        p_pm   = p_pm_arr[i]
        if np.isnan(t_rest) or np.isnan(p_pm):
            continue
        ts_i = ts_arr[i]
        p_bs = p_bs_arr[i]
        s_b  = alpha_val * p_bs + (1 - alpha_val) * p_pm if not np.isnan(p_bs) else p_pm
        if not np.isnan(p_bs):
            s_b = max(s_b, p_pm)
        s      = float(np.clip(s_b, 1e-6, 1 - 1e-6))
        sigma2 = s * (1.0 - s)
        max_q  = max(max_q, abs(q))

        if hay_tr:
            i0 = np.searchsorted(tr_ts, ts_i - vent_ns, "left")
            i1 = np.searchsorted(tr_ts, ts_i, "left")
            if (i1 - i0) >= KAPPA_MIN:
                kappa = (i1 - i0) / KAPPA_VENTANA_H

        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
        if cot is None:
            pnl_serie.append(cash + q * s)
            continue
        n_act += 1
        bid, ask = cot["bid"], cot["ask"]

        if hay_tr:
            j0 = np.searchsorted(tr_ts, ts_i, "left")
            j1 = np.searchsorted(tr_ts, ts_i + hora_ns, "left")
            for j in range(j0, j1):
                p, sdj = tr_p[j], tr_sd[j]
                ev = sdj == "sell" or sdj == ""
                ec = sdj == "buy"  or sdj == ""
                if bid is not None and p <= bid and q < Q_MAX and s >= P_MIN and ev:
                    fill = min(TAM_ORDEN, Q_MAX - q)
                    q += fill; cash -= bid * fill; n_buy += 1
                    c2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                    bid = c2["bid"] if c2 else None
                    ask = c2["ask"] if c2 else None
                elif ask is not None and p >= ask and q > -Q_MAX and s <= 1 - P_MIN and ec:
                    fill = min(TAM_ORDEN, Q_MAX + q)
                    q -= fill; cash += ask * fill; n_sell += 1
                    c2 = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                    bid = c2["bid"] if c2 else None
                    ask = c2["ask"] if c2 else None
        pnl_serie.append(cash + q * s)

    if not pnl_serie:
        return None
    if "precio_yes" in df_o.columns:
        outcome = float(np.clip(df_o["precio_yes"].iloc[-1], 0.0, 1.0))
        pnl_serie[-1] = cash + q * outcome

    arr  = np.array(pnl_serie)
    diff = np.diff(arr)
    max_dd = 0.0
    peak = arr[0]
    for v in arr:
        peak = max(peak, v)
        max_dd = max(max_dd, peak - v)

    return {
        "pnl_final":   float(arr[-1]),
        "pnl_serie":   arr,
        "n_fills":     n_buy + n_sell,
        "n_buy":       n_buy,
        "n_sell":      n_sell,
        "n_horas":     len(arr),
        "pct_activas": n_act / max(len(arr), 1),
        "max_dd":      max_dd,
        "max_q":       max_q,
        "ir_local":    float(np.mean(diff) / np.std(diff)) if np.std(diff) > 0 else 0.0,
    }


def run_conjunto(df_mercados, df_trades_all, label, alpha_val=0.0):
    resultados = []
    for _, fila in df_mercados.iterrows():
        mid  = str(fila["market_id"])
        fich = fila.get("fichero_oracle", "")
        if not isinstance(fich, str) or not fich:
            continue
        ruta = os.path.join(ORACLE_DIR, fich)
        if not os.path.exists(ruta):
            continue
        df_o  = pd.read_csv(ruta, encoding="utf-8-sig")
        df_tr = df_trades_all[df_trades_all["market_id"] == mid]
        res   = simular(df_o, df_tr if len(df_tr) > 0 else None, alpha_val=alpha_val)
        if res:
            res["market_id"] = mid
            res["question"]  = str(fila.get("question", ""))[:50]
            resultados.append(res)

    df_r = pd.DataFrame([{k: v for k, v in r.items() if k != "pnl_serie"} for r in resultados])
    pnl  = df_r["pnl_final"].values

    # Metricas
    cvar_q  = np.percentile(pnl, 10)
    cvar_10 = pnl[pnl <= cvar_q].mean()
    score   = pnl.mean() + cvar_10
    max_dd_global = df_r["max_dd"].max()

    # Sharpe: sobre la serie agregada de todos los mercados concatenada
    all_diff = np.concatenate([r["pnl_serie"] for r in resultados])
    all_diff = np.diff(all_diff)
    sharpe   = float(np.mean(all_diff) / np.std(all_diff)) if np.std(all_diff) > 0 else 0.0

    # Calmar
    calmar = abs(pnl.mean() / max_dd_global) if max_dd_global > 0 else np.inf

    metricas = {
        "Conjunto":            label,
        "N mercados":          len(df_r),
        "PnL medio (USDC)":    round(pnl.mean(), 2),
        "PnL mediana (USDC)":  round(np.median(pnl), 2),
        "PnL total (USDC)":    round(pnl.sum(), 2),
        "CVaR 10% (USDC)":     round(cvar_10, 2),
        "Score (PnL+CVaR)":    round(score, 2),
        "% mercados positivos":f"{(pnl > 0).mean():.1%}",
        "Max drawdown (USDC)": round(max_dd_global, 2),
        "Calmar ratio":        round(calmar, 2) if calmar != np.inf else "∞",
        "IR local":            round(df_r["ir_local"].mean(), 4),
        "Fills medio":         round(df_r["n_fills"].mean(), 0),
        "Ratio buy/(buy+sell)":round((df_r["n_buy"].sum() / max(df_r["n_fills"].sum(), 1)), 3),
        "% horas activas":     f"{df_r['pct_activas'].mean():.1%}",
    }
    return metricas, df_r


# ── Carga ──────────────────────────────────────────────────────────────────────
print("Cargando datos...")
df_res = pd.read_csv(os.path.join(DATOS, "03_oracle_resumen.csv"))
df_val = df_res[df_res["oracle_disponible"] == True].copy()
if "fecha_limite" in df_val.columns:
    df_val = df_val.sort_values("fecha_limite").reset_index(drop=True)
n_dev    = int(len(df_val) * 0.80)
df_train = df_val.iloc[:n_dev].copy()
df_test  = df_val.iloc[n_dev:].copy()

df_trades_all = pd.read_parquet(os.path.join(DATOS, "trades_raw.parquet"))
print(f"Train: {len(df_train)} mercados  |  Test: {len(df_test)} mercados")

print("\nSimulando TRAIN alpha=0.00...")
m_a0_tr, df_a0_tr = run_conjunto(df_train, df_trades_all, "TRAIN α=0",   alpha_val=0.00)
print("Simulando TEST  alpha=0.00...")
m_a0_ts, df_a0_ts = run_conjunto(df_test,  df_trades_all, "TEST  α=0",   alpha_val=0.00)
print("Simulando TRAIN alpha=0.25...")
m_a25_tr, df_a25_tr = run_conjunto(df_train, df_trades_all, "TRAIN α=0.25", alpha_val=0.25)
print("Simulando TEST  alpha=0.25...")
m_a25_ts, df_a25_ts = run_conjunto(df_test,  df_trades_all, "TEST  α=0.25", alpha_val=0.25)

# ── Tabla comparativa 4 columnas ───────────────────────────────────────────────
df_tabla = pd.DataFrame([m_a0_tr, m_a0_ts, m_a25_tr, m_a25_ts]).set_index("Conjunto").T

print(f"\n{'='*80}")
print(f"  gamma={GAMMA}  eta={ETA}  delta_min={DELTA_MIN}  p_min={P_MIN}")
print(f"  Formula: sigma2=s*(1-s)  |  eta_eff tiempo-variable")
print(f"{'='*80}")
print(df_tabla.to_string())
print(f"{'='*80}")

def score_de(df_r):
    pnl = df_r["pnl_final"].values
    cq  = np.percentile(pnl, 10)
    return pnl.mean() + pnl[pnl <= cq].mean()

print(f"\nDegradacion Score train→test:")
print(f"  α=0.00 : {(score_de(df_a0_ts)  - score_de(df_a0_tr))  / abs(score_de(df_a0_tr))  * 100:+.1f}%")
print(f"  α=0.25 : {(score_de(df_a25_ts) - score_de(df_a25_tr)) / abs(score_de(df_a25_tr)) * 100:+.1f}%")

# Guardar
out = os.path.join(DATOS, "tabla_metricas_completa.csv")
df_tabla.to_csv(out)
print(f"\nGuardado: {out}")
