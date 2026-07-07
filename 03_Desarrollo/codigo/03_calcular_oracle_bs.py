"""
SCRIPT 03 — ORÁCULO BLACK-SCHOLES
==================================
Para cada mercado Crypto YES/NO con serie histórica descargada, calcula la
probabilidad implícita Black-Scholes en cada instante t de la serie.

Qué es una opción binaria y por qué funciona aquí:
  Una pregunta del tipo "¿Llegará Bitcoin a $150.000 antes del 31 dic 2025?"
  es matemáticamente idéntica a una opción digital (binary call option):
  paga $1 si el precio S supera el nivel K en la fecha T, $0 en caso contrario.
  Bajo Black-Scholes, la probabilidad de ese evento es:
      P = N(d₂)
      d₂ = [ln(S/K) + (r − σ²/2)·(T−t)] / (σ·√(T−t))
  donde N(·) es la CDF de la normal estándar, S el precio spot actual, K el
  precio objetivo, T−t el tiempo restante en años y σ la volatilidad anualizada.
  Con r=0 (sin tasa libre de riesgo, apropiado para mercados de predicción) el
  resultado es la probabilidad física de que el evento ocurra según el modelo.

Por qué este precio es "verificable":
  Todos los inputs son públicos y objetivos:
    - S: precio spot de BTC/ETH/SOL en cualquier exchange (Yahoo Finance aquí)
    - K y T: extraídos directamente del texto de la pregunta del mercado
    - σ: calculada como desviación estándar de log-retornos diarios (30 días)
  Esto permite comparar el precio de Polymarket con una referencia fundamentada.
  Divergencias entre ambos pueden indicar oportunidades para el market maker.

Flujo:
  1. Lee datos/02_resumen_series_descargadas.csv (mercados con series válidas)
  2. Parsea cada pregunta con regex → (asset, K, T, dirección)
  3. Descarga precios diarios de cierre para cada activo (yfinance)
  4. Calcula σ como vol. histórica anualizada (ventana rodante 30 días)
  5. Para cada timestamp de cada serie: calcula d₂ y P = N(d₂)
  6. Guarda CSVs enriquecidos en datos/oracle/
  7. Guarda resumen datos/03_oracle_resumen.csv

Hipótesis: H-014 (ver documento de Hipótesis y Decisiones del Modelo)
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
import yfinance as yf
import re
import os
import time

# --- CONFIGURACIÓN ---

SIGMA_VENTANA_DIAS  = 30     # Ventana rodante para volatilidad histórica
TASA_LIBRE_RIESGO   = 0.0    # r = 0: probabilidad física, no risk-neutral
MIN_T_RESTANTE      = 1/365  # Mínimo 1 día restante para calcular BS

CARPETA_DATOS    = os.path.join(os.path.dirname(__file__), "..", "datos")
CARPETA_SERIES   = os.path.join(CARPETA_DATOS, "series_historicas")
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, "oracle")
RUTA_RESUMEN_02  = os.path.join(CARPETA_DATOS, "02_resumen_series_descargadas.csv")
RUTA_RESUMEN_03  = os.path.join(CARPETA_DATOS, "03_oracle_resumen.csv")

# Mapa de activos a tickers de Yahoo Finance
TICKERS_YF = {
    "BTC":  "BTC-USD",
    "ETH":  "ETH-USD",
    "SOL":  "SOL-USD",
    "BNB":  "BNB-USD",
    "XRP":  "XRP-USD",
    "DOGE": "DOGE-USD",
    "MATIC":"MATIC-USD",
    "LINK": "LINK-USD",
    "ADA":  "ADA-USD",
    "LUNA": "LUNA-USD",
}

MESES = {
    "january":1,"february":2,"march":3,"april":4,"may":5,"june":6,
    "july":7,"august":8,"september":9,"october":10,"november":11,"december":12,
    "jan":1,"feb":2,"mar":3,"apr":4,"jun":6,"jul":7,"aug":8,
    "sep":9,"oct":10,"nov":11,"dec":12,
}


# --- FUNCIONES ---

def parsear_pregunta(pregunta, end_date=None):
    """
    Extrae (asset, precio_objetivo, fecha_limite, direccion) de la pregunta.

    Devuelve un diccionario con los cuatro campos, o None si no es parseable.
    end_date se usa como fallback si no aparece fecha explícita en el texto.

    Ejemplos de preguntas parseables:
      "Will Bitcoin reach $150,000 by December 31, 2025?"
        → asset=BTC, K=150000, T=2025-12-31, direccion=above
      "Will ETH drop below $1,000 before March 2024?"
        → asset=ETH, K=1000, T=2024-03-31, direccion=below
      "Will Bitcoin reach $1,000,000 by December 31, 2025?"
        → asset=BTC, K=1000000, T=2025-12-31, direccion=above
    """
    q = pregunta.lower()

    # 1. Identificar activo (orden importa: MATIC antes que LUNA, etc.)
    ASSET_RE = [
        ("BTC",  r"bitcoin|\bbtc\b"),
        ("ETH",  r"ethereum|\beth\b"),
        ("SOL",  r"solana|\bsol\b"),
        ("BNB",  r"\bbnb\b|binance coin"),
        ("XRP",  r"\bxrp\b|ripple"),
        ("DOGE", r"dogecoin|\bdoge\b"),
        ("MATIC",r"polygon|\bmatic\b"),
        ("LINK", r"chainlink|\blink\b"),
        ("ADA",  r"\bada\b|cardano"),
        ("LUNA", r"\bluna\b"),
    ]
    asset = None
    for ticker, patron in ASSET_RE:
        if re.search(patron, q):
            asset = ticker
            break
    if asset is None:
        return None

    # 2. Extraer precio objetivo en USD
    # Soporta: $150,000 / $150000 / $150K / $1.5M / $1,500,000
    m_precio = re.search(r"\$\s*([\d,]+(?:\.\d+)?)\s*([kKmM]?)\b", pregunta)
    if not m_precio:
        return None
    precio_str = m_precio.group(1).replace(",", "")
    mult = m_precio.group(2).upper()
    try:
        precio = float(precio_str)
    except ValueError:
        return None
    if mult == "K":
        precio *= 1_000
    elif mult == "M":
        precio *= 1_000_000
    if precio <= 0:
        return None

    # 3. Extraer fecha límite
    import calendar as _cal
    fecha = None
    PATRON_MES = (
        r"(january|february|march|april|may|june|july|august|september|"
        r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
    )

    # Patrón A: "Month Day, Year" → ej. "December 31, 2025"
    m_a = re.search(PATRON_MES + r"\s+(\d{1,2})[,\s]+(\d{4})", q)
    if m_a:
        mes = MESES[m_a.group(1)]
        dia = int(m_a.group(2))
        año = int(m_a.group(3))
        try:
            fecha = pd.Timestamp(f"{año}-{mes:02d}-{dia:02d}", tz="UTC")
        except Exception:
            fecha = None

    # Patrón B: "Month Year" sin día → ej. "March 2024", "in February 2025"
    if fecha is None:
        m_b = re.search(PATRON_MES + r"\s+(\d{4})\b", q)
        if m_b:
            mes = MESES[m_b.group(1)]
            año = int(m_b.group(2))
            ultimo_dia = _cal.monthrange(año, mes)[1]
            try:
                fecha = pd.Timestamp(f"{año}-{mes:02d}-{ultimo_dia:02d}", tz="UTC")
            except Exception:
                fecha = None

    # Patrón C: solo año "in 2025" / "by 2025" / "end of 2025"
    if fecha is None:
        m_c = re.search(r"\b(202[0-9]|203[0-9])\b", pregunta)
        if m_c:
            fecha = pd.Timestamp(f"{m_c.group(1)}-12-31", tz="UTC")

    # Fallback: usar end_date del mercado
    if fecha is None and end_date is not None:
        try:
            fecha = pd.Timestamp(end_date).tz_localize("UTC") if pd.Timestamp(end_date).tzinfo is None else pd.Timestamp(end_date)
        except Exception:
            pass

    if fecha is None:
        return None

    # 4. Dirección: "above" (llegar a) o "below" (caer por debajo de)
    palabras_below = [
        "below", "drop below", "fall below", "under",
        "less than", "not reach", "fail to reach",
        "dip to", "dip below",
    ]
    direccion = "below" if any(w in q for w in palabras_below) else "above"

    return {
        "asset":           asset,
        "precio_objetivo": precio,
        "fecha_limite":    fecha,
        "direccion":       direccion,
    }


def descargar_precios_spot(assets, fecha_inicio, fecha_fin):
    """
    Descarga precios diarios de cierre para todos los activos necesarios.

    Devuelve DataFrame indexado por fecha con una columna por activo.
    Los activos sin datos disponibles en Yahoo Finance se omiten sin error.
    """
    tickers = [TICKERS_YF[a] for a in assets if a in TICKERS_YF]
    if not tickers:
        return pd.DataFrame()

    print(f"  Descargando precios spot de Yahoo Finance: {tickers}")
    # download puede devolver MultiIndex si son varios tickers
    raw = yf.download(tickers, start=fecha_inicio, end=fecha_fin,
                      auto_adjust=True, progress=False)

    if raw.empty:
        return pd.DataFrame()

    # Extraer solo la columna "Close"
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"].copy()
        # Renombrar columnas de "BTC-USD" a "BTC"
        inv_map = {v: k for k, v in TICKERS_YF.items()}
        df.columns = [inv_map.get(c, c) for c in df.columns]
    else:
        # Un solo ticker
        df = raw[["Close"]].copy()
        ticker = tickers[0]
        inv_map = {v: k for k, v in TICKERS_YF.items()}
        df.columns = [inv_map.get(ticker, ticker)]

    df.index = pd.to_datetime(df.index, utc=True)
    return df


def calcular_sigma(precios_diarios, ventana=SIGMA_VENTANA_DIAS):
    """
    Calcula la volatilidad histórica anualizada con ventana rodante.

    Método: desviación estándar de log-retornos diarios × √365.
    Devuelve Series con σ en cada fecha (NaN en las primeras `ventana` filas).
    """
    log_ret = np.log(precios_diarios / precios_diarios.shift(1))
    sigma_diaria = log_ret.rolling(window=ventana, min_periods=ventana).std()
    return sigma_diaria * np.sqrt(365)


def calcular_bs(S, K, t_restante, sigma, direccion="above", r=TASA_LIBRE_RIESGO):
    """
    Probabilidad implícita Black-Scholes para una opción binaria.

    S: precio spot actual
    K: precio objetivo (strike)
    t_restante: tiempo hasta vencimiento en años (T-t)
    sigma: volatilidad anualizada
    direccion: 'above' → P(S_T > K) = N(d₂)
               'below' → P(S_T < K) = N(-d₂)
    r: tasa libre de riesgo (0 por defecto)

    Devuelve float en [0, 1] o None si los inputs son inválidos.
    """
    if t_restante <= MIN_T_RESTANTE or sigma <= 0 or S <= 0 or K <= 0:
        return None
    try:
        d2 = (np.log(S / K) + (r - 0.5 * sigma**2) * t_restante) / (sigma * np.sqrt(t_restante))
        prob = float(norm.cdf(d2) if direccion == "above" else norm.cdf(-d2))
        return round(prob, 6)
    except Exception:
        return None


def enriquecer_serie(df_serie, precios_asset, sigma_asset, fecha_limite, precio_obj, direccion):
    """
    Añade columnas BS a la serie horaria de un mercado.

    Para cada timestamp en df_serie:
      1. Obtiene el precio spot del día (close diario)
      2. Obtiene la volatilidad del día
      3. Calcula T-t en años
      4. Calcula P = N(d₂)

    Devuelve df_serie con columnas adicionales:
      precio_spot, sigma_30d, t_restante_años, d2, precio_bs
    """
    df = df_serie.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Reindexar precios spot y sigma al calendario de la serie (forward-fill día anterior)
    precios_reind = precios_asset.reindex(df["timestamp"].dt.normalize(), method="ffill")
    sigma_reind   = sigma_asset.reindex(df["timestamp"].dt.normalize(), method="ffill")

    df["precio_spot"] = precios_reind.values
    df["sigma_30d"]   = sigma_reind.values

    # Calcular T-t en años para cada timestamp
    df["t_restante_años"] = (fecha_limite - df["timestamp"]).dt.total_seconds() / (365.25 * 24 * 3600)

    # Calcular BS para cada fila
    resultados_bs = []
    resultados_d2 = []
    for _, row in df.iterrows():
        S      = row["precio_spot"]
        sigma  = row["sigma_30d"]
        t_rest = row["t_restante_años"]
        if pd.isna(S) or pd.isna(sigma):
            resultados_bs.append(None)
            resultados_d2.append(None)
            continue
        if sigma > 0 and t_rest > MIN_T_RESTANTE and S > 0:
            d2 = (np.log(S / precio_obj) + (TASA_LIBRE_RIESGO - 0.5 * sigma**2) * t_rest) / (sigma * np.sqrt(t_rest))
            prob = float(norm.cdf(d2) if direccion == "above" else norm.cdf(-d2))
            resultados_bs.append(round(prob, 6))
            resultados_d2.append(round(d2, 4))
        else:
            resultados_bs.append(None)
            resultados_d2.append(None)

    df["d2"]       = resultados_d2
    df["precio_bs"] = resultados_bs

    return df


# --- PROGRAMA PRINCIPAL ---

if __name__ == "__main__":

    print("=" * 60)
    print("SCRIPT 03 - ORACULO BLACK-SCHOLES")
    print("=" * 60 + "\n")

    os.makedirs(CARPETA_ORACLE, exist_ok=True)

    # PASO 1: Leer resumen de series válidas
    df_resumen = pd.read_csv(RUTA_RESUMEN_02)
    df_validas = df_resumen[df_resumen["estado"] == "ok"].copy()
    total = len(df_validas)
    print(f"Series válidas disponibles: {total}")

    # PASO 2: Parsear preguntas
    print("\nParsando preguntas de los mercados...")
    parsed = []
    for _, row in df_validas.iterrows():
        resultado = parsear_pregunta(row["question"], end_date=row.get("end_date"))
        parsed.append(resultado)
    df_validas = df_validas.copy()
    df_validas["parsed"] = parsed

    parseables = df_validas["parsed"].notna().sum()
    print(f"  Parseables (tienen asset + precio + fecha): {parseables}/{total}")
    print(f"  No parseables (oracle_bs = NaN):            {total - parseables}/{total}")

    # PASO 3: Descargar precios spot para los activos necesarios
    assets_necesarios = set()
    for p in parsed:
        if p is not None:
            assets_necesarios.add(p["asset"])
    print(f"\nActivos necesarios: {sorted(assets_necesarios)}")

    # Rango de fechas: desde 60 días antes del inicio más antiguo hasta hoy
    fechas_inicio = []
    for _, row in df_validas[df_validas["parsed"].notna()].iterrows():
        try:
            f = pd.read_csv(
                os.path.join(CARPETA_SERIES, row["fichero"]),
                nrows=1
            )["timestamp"].iloc[0]
            fechas_inicio.append(pd.Timestamp(f))
        except Exception:
            pass

    fecha_inicio_global = (min(fechas_inicio) - pd.Timedelta(days=SIGMA_VENTANA_DIAS + 5)).strftime("%Y-%m-%d") if fechas_inicio else "2022-01-01"
    fecha_fin_global = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    print(f"  Rango descarga spot: {fecha_inicio_global} a {fecha_fin_global}")

    df_spot = descargar_precios_spot(assets_necesarios, fecha_inicio_global, fecha_fin_global)
    print(f"  Filas de precios spot descargadas: {len(df_spot)}")

    # Calcular σ para cada activo
    sigma_por_asset = {}
    for asset in assets_necesarios:
        if asset in df_spot.columns:
            sigma_por_asset[asset] = calcular_sigma(df_spot[asset].dropna())
        else:
            print(f"  AVISO: no hay datos spot para {asset}")

    # PASO 4: Enriquecer cada serie
    print(f"\nEnriqueciendo {total} series con Oracle BS...")
    print("-" * 60)

    resultados = []
    ok = 0
    sin_parse = 0
    sin_spot  = 0

    for i, (_, row) in enumerate(df_validas.iterrows()):
        pregunta = row["question"][:55]
        p = row["parsed"]

        print(f"[{i+1:>3}/{total}] {pregunta:<55}", end=" ")

        if p is None:
            print("SKIP no parseable")
            resultados.append({
                "market_id": row["market_id"], "question": row["question"][:80],
                "oracle_disponible": False, "motivo": "no_parseable",
                "asset": None, "precio_objetivo": None, "fecha_limite": None,
                "puntos_bs": 0, "fichero_oracle": "",
            })
            sin_parse += 1
            continue

        asset     = p["asset"]
        precio_k  = p["precio_objetivo"]
        fecha_t   = p["fecha_limite"]
        direccion = p["direccion"]

        if asset not in sigma_por_asset:
            print(f"SKIP sin spot para {asset}")
            resultados.append({
                "market_id": row["market_id"], "question": row["question"][:80],
                "oracle_disponible": False, "motivo": f"sin_spot_{asset}",
                "asset": asset, "precio_objetivo": precio_k,
                "fecha_limite": str(fecha_t)[:10],
                "puntos_bs": 0, "fichero_oracle": "",
            })
            sin_spot += 1
            continue

        # Leer serie histórica
        ruta_serie = os.path.join(CARPETA_SERIES, row["fichero"])
        try:
            df_serie = pd.read_csv(ruta_serie)
        except Exception as e:
            print(f"FAIL error al leer serie: {e}")
            sin_spot += 1
            continue

        # Enriquecer con BS
        precios_asset = df_spot[asset] if asset in df_spot.columns else pd.Series(dtype=float)
        sigma_asset   = sigma_por_asset[asset]

        df_enriq = enriquecer_serie(df_serie, precios_asset, sigma_asset, fecha_t, precio_k, direccion)

        puntos_bs = df_enriq["precio_bs"].notna().sum()

        # Guardar CSV en carpeta oracle
        nombre_out = row["fichero"]
        ruta_out   = os.path.join(CARPETA_ORACLE, nombre_out)
        df_enriq.to_csv(ruta_out, index=False, encoding="utf-8-sig")

        print(f"OK  {asset}  K=${precio_k:,.0f}  T={str(fecha_t)[:10]}  bs_pts={puntos_bs}")
        resultados.append({
            "market_id":       row["market_id"],
            "question":        row["question"][:80],
            "oracle_disponible": True,
            "motivo":          "ok",
            "asset":           asset,
            "precio_objetivo": precio_k,
            "fecha_limite":    str(fecha_t)[:10],
            "direccion":       direccion,
            "puntos_bs":       puntos_bs,
            "fichero_oracle":  nombre_out,
        })
        ok += 1

    # PASO 5: Guardar resumen
    df_res = pd.DataFrame(resultados)
    df_res.to_csv(RUTA_RESUMEN_03, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print("RESULTADO FINAL")
    print("=" * 60)
    print(f"  Oracle BS calculado:   {ok:>4}")
    print(f"  No parseables:         {sin_parse:>4}")
    print(f"  Sin datos spot:        {sin_spot:>4}")
    print(f"  Total procesados:      {total:>4}")
    print(f"\nCSVs guardados en: {CARPETA_ORACLE}")
    print(f"Resumen guardado en: {RUTA_RESUMEN_03}")
