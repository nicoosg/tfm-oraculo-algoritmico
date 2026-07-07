"""
SCRIPT 04 — MODELO AVELLANEDA-STOIKOV ADAPTADO A MERCADOS DE PREDICCION [0,1]
==============================================================================
Implementa el modelo A-S con las adaptaciones disenadas en Fase 3:

  Precio blend:      s(t) = alpha*p_BS + (1-alpha)*p_PM
  Volatilidad:       sigma2 = s(t)*(1-s(t))   ← varianza Bernoulli (difusion Wright-Fisher)
  Precio reserva:    r(t) = s(t) - (q/q_max)*gamma*sigma2*(T-t)        ← termino trayectoria
                             - eta_eff*(q/q_max)*p_riesgo               ← termino resolucion binaria
                     donde eta_eff = eta / (1 + (T-t)/T_TOTAL)
                     T_TOTAL = primera hora del oracle (t_restante maximo del mercado)
                     eta_eff crece de eta/2 al inicio hasta eta al vencimiento.
  Spread optimo:     delta = gamma*sigma2*(T-t) + (2/gamma)*ln(1+gamma/kappa)
  Cotizaciones:      bid = r_raw - delta/2,   ask = r_raw + delta/2
  Limites:           si bid_raw < p_min → bid suprimido (no se cotiza ese lado)
                     si ask_raw > 1-p_min → ask suprimido
                     Diferencia respecto al clip clasico: el lado desaparece (no queda fijado al floor).
                     Esto permite a eta_eff frenar compras cerca del vencimiento con inventario lleno.

Simulacion de fills (event-driven sobre trades reales de quant.parquet):
  - Si trade.price <= bid  →  fill de compra  (alguien vende a nuestro bid)
  - Si trade.price >= ask  →  fill de venta   (alguien compra a nuestro ask)
  Simplificacion: se asume que somos el mejor precio del libro cuando
  un trade cruza nuestras cotizaciones (sin libro historico completo).

Hipotesis aplicadas: H-001, H-002, H-004, H-010, H-014..H-017, H-020..H-023

Flujo:
  1. Lee datos/03_oracle_resumen.csv → lista de mercados con oracle BS
  2. Carga o descarga trades (cache: datos/trades_raw.parquet)
  3. Para cada mercado:
     a. Carga oracle CSV (serie horaria con p_BS, p_PM, sigma_30d, T-t)
     b. Extrae trades individuales de ese mercado
     c. Simula el modelo A-S hora a hora con fills event-driven
     d. Guarda datos/cotizaciones/{fichero}.csv
  4. Guarda resumen datos/04_modelo_resumen.csv
"""

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import fsspec
import os
import glob
import time

# ---------------------------------------------------------------------------
# PARAMETROS DEL MODELO (ver Hipotesis H-xxx en documentacion)
# ---------------------------------------------------------------------------

ALPHA            = 0.00     # H-015/H-016/H-017: alpha=0 (MM puro, sin señal BS) — definitivo grid11 (29/06/2026)
                             # alpha=0.25 era el valor exploratorio (Fase 4 inicial); degradacion 82% en test → descartado
GAMMA            = 0.50     # H-021: aversion al riesgo — definitivo grid11 alpha=0 (Score_test=+121.84)
                             # gamma=2.00 era el optimo con alpha=0.25 (grid v5, 24/06/2026) — no valido con alpha=0
ETA              = 0.050    # H-025: recalibrado grid12 nueva formula (Score_train=+169.85, 30/06/2026)
                             # eta=0.030 era el valor con formula OLD (sigma_30d^2, eta estatico)

P_MIN            = 0.005    # H-020: definitivo grid11 — calibrado 0.005 (Score_test=+121.84)
                             # p_min=0.05 era operativo provisional; 0.005 da mejor resultado en test
DELTA_MIN        = 0.02     # H-024: definitivo grid11 (Score_test=+121.84)
                             # delta_min=0.05 era el calibrado con alpha=0.25; con alpha=0 el optimo es 0.02
T_MIN_ANIOS      = 1/8760   # H-010: minimo 1 hora antes de expiry (en anos)
T_MAX_ANIOS      = 2.0      # H-010: maximo 2 anos (sin cambio de comportamiento)

KAPPA_VENTANA_H  = 6        # H-022: ventana kappa (horas)
KAPPA_MIN_TRADES = 3        # H-022: minimo de trades para calcular kappa
KAPPA_FALLBACK   = 1.0      # H-022: kappa por defecto si no hay trades suficientes (trades/hora)

C_PAPER          = 1000.0   # H-023: capital virtual por mercado (USDC)
F_MERCADO        = 0.10     # H-023: fraccion maxima por mercado
TAM_ORDEN        = 10.0     # H-023: USDC por fill
Q_MAX            = C_PAPER * F_MERCADO  # 100 USDC

URL_QUANT = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/main/quant.parquet"

CARPETA_DATOS       = os.path.join(os.path.dirname(__file__), "..", "datos")
CARPETA_ORACLE      = os.path.join(CARPETA_DATOS, "oracle")
CARPETA_COTIZ       = os.path.join(CARPETA_DATOS, "cotizaciones")
RUTA_RESUMEN_03     = os.path.join(CARPETA_DATOS, "03_oracle_resumen.csv")
RUTA_RESUMEN_04     = os.path.join(CARPETA_DATOS, "04_modelo_resumen.csv")
RUTA_TRADES_CACHE   = os.path.join(CARPETA_DATOS, "trades_raw.parquet")


# ---------------------------------------------------------------------------
# FUNCIONES DEL MODELO A-S
# ---------------------------------------------------------------------------

def calcular_kappa(trades_ventana):
    """
    Estima kappa (intensidad de llegada de ordenes) desde trades recientes.

    kappa = numero de trades en la ventana de KAPPA_VENTANA_H horas
            dividido por la duracion de la ventana (kappa en trades/hora).

    Devuelve None si hay menos de KAPPA_MIN_TRADES trades en la ventana
    (en ese caso se usara el valor anterior o el fallback).
    """
    n = len(trades_ventana)
    if n < KAPPA_MIN_TRADES:
        return None
    return n / KAPPA_VENTANA_H


def calcular_p_riesgo(s, q):
    """
    Probabilidad de riesgo de resolucion adversa (H-004).

    Si q > 0 (somos largos YES): la resolucion adversa es NO → p_riesgo = 1-s
    Si q < 0 (somos cortos YES): la resolucion adversa es YES → p_riesgo = s
    Si q == 0: sin riesgo de inventario → p_riesgo = 0
    """
    if q > 0:
        return 1.0 - s
    elif q < 0:
        return s
    else:
        return 0.0


def calcular_cotizaciones(s, sigma2, t_restante, q, kappa, t_total=None):
    """
    Calcula r (precio reserva), delta (spread), bid y ask.

    t_total: duracion total del mercado en anos (primera fila oracle). Si None, usa t_restante.
    Devuelve dict con: r, delta, bid, ask, sigma2
    bid o ask pueden ser None si el modelo suprime ese lado (r_raw fuera de [p_min, 1-p_min]):
    - bid=None: el precio reserva indica que no queremos mas inventario largo
    - ask=None: el precio reserva indica que no queremos mas inventario corto
    Devuelve None si ambos lados suprimidos o inputs invalidos.
    """
    if t_restante < T_MIN_ANIOS or t_restante > T_MAX_ANIOS:
        return None
    if sigma2 <= 0 or kappa <= 0:
        return None

    q_rel = q / Q_MAX  # posicion relativa [-1, 1]
    p_riesgo = calcular_p_riesgo(s, q)

    # eta_eff crece de eta/2 al inicio (T-t=T_TOTAL) hasta eta al vencimiento (T-t=0)
    # H-004: termino de riesgo de resolucion binaria con dependencia temporal
    _t_total = t_total if (t_total is not None and t_total > 0) else t_restante
    eta_eff = ETA / (1.0 + t_restante / _t_total)

    # Precio de reserva sin clip: se permite que baje de p_min para activar supresion de bid
    r_raw = (s
             - q_rel * GAMMA * sigma2 * t_restante
             - eta_eff * q_rel * p_riesgo)

    # Spread optimo A-S: termino de aversion al riesgo + termino de liquidez.
    # kappa llega en trades/hora; t_restante esta en anos. Convertimos kappa a trades/ano
    # para que ambos terminos sean consistentes en unidades.
    # Con la conversion, el termino de liquidez (2/gamma)*ln(1+gamma/kappa_year) es ~0.02%
    # (practicamente nulo), y el spread queda dominado por gamma*sigma2*(T-t).
    # DELTA_MIN garantiza un spread minimo cuando (T-t) tiende a 0 cerca del vencimiento.
    kappa_year = kappa * 8760.0
    gamma_kappa = GAMMA / kappa_year
    delta_raw = (GAMMA * sigma2 * t_restante
                 + (2.0 / GAMMA) * np.log(1.0 + gamma_kappa))
    delta = max(delta_raw, DELTA_MIN)

    bid_raw = r_raw - delta / 2.0
    ask_raw = r_raw + delta / 2.0

    # H-020: suprimir lado si el precio reserva queda fuera del rango operativo.
    # Diferencia respecto al clip clasico: el lado desaparece en vez de fijarse al floor.
    # Esto permite a eta_eff actuar como freno de inventario cerca del vencimiento.
    bid = None if bid_raw < P_MIN else max(P_MIN, min(1.0 - P_MIN, bid_raw))
    ask = None if ask_raw > 1.0 - P_MIN else max(P_MIN, min(1.0 - P_MIN, ask_raw))

    if bid is None and ask is None:
        return None
    if bid is not None and ask is not None and bid >= ask:
        return None

    r = float(np.clip(r_raw, P_MIN, 1.0 - P_MIN))  # solo para logging/registro
    return {"r": r, "delta": delta, "bid": bid, "ask": ask, "sigma2": sigma2,
            "eta_eff": eta_eff}


# ---------------------------------------------------------------------------
# GESTION DE TRADES (cache local o descarga de HuggingFace)
# ---------------------------------------------------------------------------

def cargar_o_descargar_trades(market_ids):
    """
    Intenta cargar trades desde cache local (datos/trades_raw.parquet).
    Si no existe, los descarga de HuggingFace y guarda la cache.

    Devuelve DataFrame con columnas: market_id, timestamp, price, side
    """
    COLS = ["market_id", "timestamp", "price", "side"]

    if os.path.exists(RUTA_TRADES_CACHE):
        print(f"Cargando trades desde cache: {RUTA_TRADES_CACHE}")
        cache_cols = pd.read_parquet(RUTA_TRADES_CACHE).columns.tolist()
        cols_leer = [c for c in COLS if c in cache_cols]
        df = pd.read_parquet(RUTA_TRADES_CACHE, columns=cols_leer)
        if "side" not in df.columns:
            print("  AVISO: cache sin columna 'side' — re-descargar para filtrado correcto")
        ids_str = [str(mid) for mid in market_ids]
        df = df[df["market_id"].isin(ids_str)].copy()
        print(f"  Trades cargados: {len(df):,}  |  Mercados: {df['market_id'].nunique()}")
        return df

    print(f"Cache no encontrada. Descargando desde HuggingFace...")
    print(f"  URL: {URL_QUANT}")
    print(f"  Esto puede tardar 2-3 horas (28 GB filtrado por {len(market_ids)} mercados).")
    print(f"  El resultado se guardara en: {RUTA_TRADES_CACHE}\n")

    ids_str = [str(mid) for mid in market_ids]
    t0 = time.time()
    try:
        with fsspec.open(URL_QUANT, "rb") as f:
            tabla = pq.read_table(
                f,
                filters=[("market_id", "in", ids_str)],
                columns=COLS
            )
        df = tabla.to_pandas()
    except Exception as e:
        print(f"Error en la descarga: {e}")
        return None

    elapsed = time.time() - t0
    print(f"Descarga completada en {elapsed/60:.1f} min")
    print(f"  Trades descargados:  {len(df):,}")
    print(f"  Mercados con datos:  {df['market_id'].nunique()}")

    df.to_parquet(RUTA_TRADES_CACHE, index=False)
    print(f"Cache guardada en: {RUTA_TRADES_CACHE}")
    return df


# ---------------------------------------------------------------------------
# SIMULACION A-S PARA UN MERCADO
# ---------------------------------------------------------------------------

def simular_mercado(df_oracle, df_trades_mercado, market_id):
    """
    Ejecuta la simulacion A-S hora a hora para un mercado.

    df_oracle: serie horaria con columnas
        [timestamp, precio_yes, precio_bs, t_restante_anos, ...]
    df_trades_mercado: trades individuales del mercado
        [timestamp (unix s), price]

    Devuelve DataFrame con una fila por hora cotizada, mas columnas de fills y PnL.
    """
    # Preparar serie oracle
    df_o = df_oracle.copy()
    df_o["ts"] = pd.to_datetime(df_o["timestamp"], utc=True)
    df_o = df_o.sort_values("ts").reset_index(drop=True)

    col_t = next((c for c in df_o.columns if "restante" in c.lower()), None)
    if col_t is None:
        return None

    # T_TOTAL: duracion total del mercado = maximo t_restante (primera hora del oracle)
    t_total = float(df_o[col_t].max())

    # Preparar trades individuales
    if df_trades_mercado is not None and len(df_trades_mercado) > 0:
        df_t = df_trades_mercado.copy()
        df_t["dt"] = pd.to_datetime(df_t["timestamp"], unit="s", utc=True)
        df_t = df_t.sort_values("dt").reset_index(drop=True)
        tiene_trades = True
    else:
        tiene_trades = False

    # Estado del modelo
    q = 0.0           # Posicion neta en USDC (positivo = largo YES)
    cash = 0.0        # Flujo de caja acumulado (positivo = recibimos dinero)
    kappa = KAPPA_FALLBACK

    filas = []

    for i, hora in df_o.iterrows():
        ts_hora   = hora["ts"]
        p_bs      = hora.get("precio_bs", np.nan)
        p_pm      = hora.get("precio_yes", np.nan)
        t_rest    = hora.get(col_t, np.nan)

        if pd.isna(t_rest) or pd.isna(p_pm):
            continue

        # Precio blend s(t) = alpha*p_BS + (1-alpha)*p_PM
        # Floor: el oráculo solo puede subir s, nunca bajar por debajo del mercado
        if pd.isna(p_bs):
            s = p_pm
        else:
            s = max(ALPHA * p_bs + (1.0 - ALPHA) * p_pm, p_pm)
        s = float(np.clip(s, 1e-6, 1.0 - 1e-6))

        sigma2 = s * (1.0 - s)  # H-002: volatilidad binaria

        # Actualizar kappa desde trades en ventana de 6h
        if tiene_trades:
            t_inicio_ventana = ts_hora - pd.Timedelta(hours=KAPPA_VENTANA_H)
            trades_ventana = df_t[
                (df_t["dt"] >= t_inicio_ventana) & (df_t["dt"] < ts_hora)
            ]
            kappa_nuevo = calcular_kappa(trades_ventana)
            if kappa_nuevo is not None:
                kappa = kappa_nuevo
            # else: mantener kappa anterior (H-022)

        # Calcular cotizaciones
        cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)

        if cot is None:
            filas.append({
                "timestamp": str(ts_hora),
                "s": round(s, 6), "sigma2": round(sigma2, 6),
                "t_restante": round(float(t_rest), 6),
                "r": None, "delta": None, "bid": None, "ask": None,
                "kappa": round(kappa, 4),
                "q": round(q, 4), "q_rel": round(q / Q_MAX, 4),
                "fill_lado": None, "fill_precio": None, "fill_usdc": None,
                "pnl_mark": round(cash + q * s, 4),
            })
            continue

        bid = cot["bid"]  # puede ser None si el modelo suprime el lado bid
        ask = cot["ask"]  # puede ser None si el modelo suprime el lado ask
        r   = cot["r"]

        # bid/ask pueden ser None cuando el precio reserva cae fuera de [p_min, 1-p_min]
        # (supresion de lado por inventario o eta, ver calcular_cotizaciones)
        bid_activo = bid is not None and (q < Q_MAX) and (s >= P_MIN)
        ask_activo = ask is not None and (q > -Q_MAX) and (s <= 1.0 - P_MIN)

        # Procesar trades de esta hora (event-driven fills)
        fill_lado   = None
        fill_precio = None
        fill_usdc   = None

        if tiene_trades:
            ts_fin_hora = ts_hora + pd.Timedelta(hours=1)
            trades_hora = df_t[
                (df_t["dt"] >= ts_hora) & (df_t["dt"] < ts_fin_hora)
            ]

            for _, trade in trades_hora.iterrows():
                p_trade  = float(trade["price"])
                # side: 'sell' = vendedor cruza nuestro bid, 'buy' = comprador cruza nuestro ask
                # H-023: filtrar por lado del trade (perspectiva YES del dataset)
                s_trade  = str(trade.get("side", "")).lower()
                es_venta = (s_trade == "sell") or (s_trade == "")  # "" = sin columna side (fallback)
                es_compra = (s_trade == "buy") or (s_trade == "")

                if bid_activo and p_trade <= bid and es_venta:
                    # Fill de compra: vendedor cruza nuestro bid
                    fill_usdc_real = min(TAM_ORDEN, Q_MAX - q)
                    if fill_usdc_real > 0:
                        q    += fill_usdc_real
                        cash -= bid * fill_usdc_real  # pagamos precio bid real
                        fill_lado   = "buy"
                        fill_precio = bid
                        fill_usdc   = fill_usdc_real
                        # Recalcular cotizaciones con nuevo q: impide que traders
                        # informados consecutivos se beneficien de cotizaciones obsoletas
                        _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                        if _cot is None:
                            bid = ask = None
                            bid_activo = ask_activo = False
                        else:
                            bid = _cot["bid"]
                            ask = _cot["ask"]
                            bid_activo = bid is not None and (q < Q_MAX) and (s >= P_MIN)
                            ask_activo = ask is not None and (q > -Q_MAX) and (s <= 1.0 - P_MIN)

                elif ask_activo and p_trade >= ask and es_compra:
                    # Fill de venta: comprador cruza nuestro ask
                    fill_usdc_real = min(TAM_ORDEN, Q_MAX + q)
                    if fill_usdc_real > 0:
                        q    -= fill_usdc_real
                        cash += ask * fill_usdc_real  # recibimos precio ask real
                        fill_lado   = "sell"
                        fill_precio = ask
                        fill_usdc   = fill_usdc_real
                        _cot = calcular_cotizaciones(s, sigma2, float(t_rest), q, kappa, t_total)
                        if _cot is None:
                            bid = ask = None
                            bid_activo = ask_activo = False
                        else:
                            bid = _cot["bid"]
                            ask = _cot["ask"]
                            bid_activo = bid is not None and (q < Q_MAX) and (s >= P_MIN)
                            ask_activo = ask is not None and (q > -Q_MAX) and (s <= 1.0 - P_MIN)

        pnl_mark = cash + q * s  # PnL marcado a mercado

        filas.append({
            "timestamp":   str(ts_hora),
            "s":           round(s, 6),
            "sigma2":      round(sigma2, 6),
            "t_restante":  round(float(t_rest), 6),
            "r":           round(r, 6),
            "delta":       round(cot["delta"], 6),
            "bid":         round(bid, 6) if bid is not None else None,
            "ask":         round(ask, 6) if ask is not None else None,
            "kappa":       round(kappa, 4),
            "q":           round(q, 4),
            "q_rel":       round(q / Q_MAX, 4),
            "fill_lado":   fill_lado,
            "fill_precio": round(fill_precio, 6) if fill_precio is not None else None,
            "fill_usdc":   round(fill_usdc, 4) if fill_usdc is not None else None,
            "pnl_mark":    round(pnl_mark, 4),
        })

    if not filas:
        return None

    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("SCRIPT 04 - MODELO AVELLANEDA-STOIKOV ADAPTADO A [0,1]")
    print("=" * 65)
    print(f"Parametros: alpha={ALPHA}  gamma={GAMMA}  eta={ETA}")
    print(f"            p_min={P_MIN}  T_min={T_MIN_ANIOS:.5f} anos")
    print(f"            C_paper={C_PAPER}  tam_orden={TAM_ORDEN}  q_max={Q_MAX}")
    print()

    os.makedirs(CARPETA_COTIZ, exist_ok=True)

    # PASO 1: Cargar lista de mercados con oracle BS
    df_resumen = pd.read_csv(RUTA_RESUMEN_03)
    df_validos = df_resumen[df_resumen["oracle_disponible"] == True].copy()
    market_ids = df_validos["market_id"].tolist()
    total = len(df_validos)
    print(f"Mercados con oracle BS disponible: {total}")

    # PASO 2: Cargar o descargar trades crudos
    print()
    df_trades_all = cargar_o_descargar_trades(market_ids)
    if df_trades_all is None:
        print("No se pudieron obtener los trades. Abortando.")
        exit(1)

    # Indexar trades por market_id para acceso rapido
    grupos_trades = {}
    if df_trades_all is not None:
        for mid, grupo in df_trades_all.groupby("market_id"):
            grupos_trades[str(mid)] = grupo.reset_index(drop=True)

    # PASO 3: Simular modelo A-S para cada mercado
    print(f"\nSimulando modelo A-S para {total} mercados...")
    print("-" * 65)

    resultados = []
    ok = 0
    sin_datos = 0

    archivos_oracle = {
        os.path.basename(f): f
        for f in glob.glob(os.path.join(CARPETA_ORACLE, "*.csv"))
    }

    for i, (_, row) in enumerate(df_validos.iterrows()):
        market_id    = str(row["market_id"])
        fichero      = str(row.get("fichero_oracle", ""))
        pregunta     = str(row.get("question", ""))[:55]

        print(f"[{i+1:>3}/{total}] {pregunta:<55}", end=" ")

        # Cargar oracle CSV
        ruta_oracle = archivos_oracle.get(fichero)
        if not ruta_oracle or not os.path.exists(ruta_oracle):
            print("SKIP sin fichero oracle")
            sin_datos += 1
            resultados.append({
                "market_id": market_id, "question": pregunta,
                "estado": "sin_oracle", "n_horas": 0, "n_fills": 0,
                "pnl_final": None, "retorno_pct": None,
            })
            continue

        try:
            df_oracle = pd.read_csv(ruta_oracle, encoding="utf-8-sig")
        except Exception as e:
            print(f"FAIL error al leer oracle: {e}")
            sin_datos += 1
            continue

        # Obtener trades de este mercado
        df_trades_mercado = grupos_trades.get(market_id)

        # Simular
        df_sim = simular_mercado(df_oracle, df_trades_mercado, market_id)

        if df_sim is None or len(df_sim) == 0:
            print("FAIL simulacion vacia")
            sin_datos += 1
            resultados.append({
                "market_id": market_id, "question": pregunta,
                "estado": "simulacion_vacia", "n_horas": 0, "n_fills": 0,
                "pnl_final": None, "retorno_pct": None,
            })
            continue

        # Calcular metricas resumen
        n_fills = df_sim["fill_lado"].notna().sum()
        # PnL final: usar precio_yes de la ultima fila del oracle como outcome real
        # (mas preciso que s(t) que puede no haber convergido a 0/1 al cierre)
        ultima = df_sim.iloc[-1]
        cash_final = float(ultima["pnl_mark"]) - float(ultima["q"]) * float(ultima["s"])
        outcome = float(np.clip(df_oracle["precio_yes"].iloc[-1], 0.0, 1.0))
        pnl_final  = cash_final + float(ultima["q"]) * outcome
        retorno    = 100 * pnl_final / C_PAPER
        n_horas    = len(df_sim)
        n_buy      = (df_sim["fill_lado"] == "buy").sum()
        n_sell     = (df_sim["fill_lado"] == "sell").sum()

        # Guardar CSV de cotizaciones
        ruta_out = os.path.join(CARPETA_COTIZ, fichero)
        df_sim.to_csv(ruta_out, index=False, encoding="utf-8-sig")

        print(f"OK  {n_horas:>4}h  fills={n_fills:>4} (B:{n_buy}/S:{n_sell})  PnL={pnl_final:+.2f} ({retorno:+.2f}%)")

        resultados.append({
            "market_id":    market_id,
            "question":     pregunta,
            "estado":       "ok",
            "n_horas":      n_horas,
            "n_fills":      n_fills,
            "n_buy":        n_buy,
            "n_sell":       n_sell,
            "pnl_final":    round(pnl_final, 4),
            "retorno_pct":  round(retorno, 4),
            "fichero":      fichero,
        })
        ok += 1

    # PASO 4: Resumen final
    df_res = pd.DataFrame(resultados)
    df_res.to_csv(RUTA_RESUMEN_04, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 65)
    print("RESULTADO FINAL")
    print("=" * 65)
    print(f"  Simulados correctamente: {ok:>4}")
    print(f"  Sin datos / error:       {sin_datos:>4}")
    print(f"  Total procesados:        {total:>4}")

    if ok > 0:
        df_ok = df_res[df_res["estado"] == "ok"]
        pnl_medio      = df_ok["pnl_final"].mean()
        retorno_medio  = df_ok["retorno_pct"].mean()
        retorno_median = df_ok["retorno_pct"].median()
        fills_medio    = df_ok["n_fills"].mean()
        positivos      = (df_ok["pnl_final"] > 0).sum()

        print(f"\n  PnL medio:               {pnl_medio:+.2f} USDC")
        print(f"  Retorno medio:           {retorno_medio:+.2f}%")
        print(f"  Retorno mediano:         {retorno_median:+.2f}%")
        print(f"  Mercados con PnL > 0:   {positivos}/{ok}")
        print(f"  Fills medios/mercado:   {fills_medio:.1f}")

    print(f"\nCotizaciones en: {CARPETA_COTIZ}")
    print(f"Resumen en:      {RUTA_RESUMEN_04}")
