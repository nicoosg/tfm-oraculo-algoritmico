"""
SCRIPT 02 — CONSTRUCCIÓN DE SERIES HISTÓRICAS DE PRECIOS
=========================================================
Para cada mercado Crypto YES/NO seleccionado, construye la evolución horaria
del precio (probabilidad del YES) a lo largo de toda la vida del contrato.

Fuente de datos: dataset académico SII-WANGZJ/Polymarket_data (HuggingFace)
  - markets.parquet  (165 MB, ya descargado en datos/hf_markets.parquet)
  - quant.parquet    (28 GB, acceso remoto vía HTTP con filtro por market_id)

Por qué este dataset en lugar de la CLOB API:
  La CLOB API (clob.polymarket.com/prices-history) solo devuelve historial
  para mercados actualmente abiertos. Los mercados cerrados no tienen historial
  accesible vía API pública (H-013). El dataset SII-WANGZJ contiene todos los
  trades on-chain desde el lanzamiento de Polymarket hasta 2026.

Flujo:
  1. Lee hf_markets.parquet (ya descargado) y selecciona mercados objetivo
  2. Descarga todos sus trades desde quant.parquet en una sola llamada HTTP
  3. Agrega los trades a series horarias (último precio de cada hora)
  4. Descarta series demasiado cortas (< 72 puntos = menos de 3 días)
  5. Guarda cada serie como CSV en datos/series_historicas/
  6. Guarda CSV de resumen

AVISO: el paso 2 puede tardar 2-3 horas dependiendo del número de mercados
y la velocidad de conexión. Se recomienda ejecutar overnight.
"""

import pandas as pd
import pyarrow.parquet as pq
import fsspec
import os
import time
import re
import json

# --- CONFIGURACIÓN ---

UMBRAL_VOLUMEN   = 10_000     # Umbral mínimo de volumen (sujeto a H-006 Actualización 3)
MIN_PUNTOS       = 72         # Mínimo de puntos horarios (3 días)
MAX_MERCADOS     = 200        # Máximo de mercados a descargar (limita tiempo de descarga)
FECHA_MIN_CLOB   = pd.Timestamp("2022-11-01", tz="UTC")  # Solo mercados cerrados en la era CLOB

# Palabras clave para identificar mercados de criptomonedas
CRYPTO_KEYWORDS = (
    r"btc|bitcoin|eth|ethereum|solana|\bsol\b|matic|polygon|doge|dogecoin|"
    r"chainlink|\blink\b|bnb|xrp|ripple|\bada\b|cardano|luna|ust|defi|"
    r"uniswap|aave|compound|arbitrum|optimism|layer.?2|nft|opensea"
)

URL_QUANT = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/main/quant.parquet"

CARPETA_DATOS     = os.path.join(os.path.dirname(__file__), "..", "datos")
CARPETA_SERIES    = os.path.join(CARPETA_DATOS, "series_historicas")
RUTA_HF_MARKETS   = os.path.join(CARPETA_DATOS, "hf_markets.parquet")
RUTA_CSV_MERCADOS = os.path.join(CARPETA_DATOS, "01_mercados_cerrados_binarios.csv")


# --- FUNCIONES ---

def seleccionar_mercados():
    """
    Lee hf_markets.parquet y devuelve los mercados Crypto YES/NO
    que cumplen los criterios de selección, ordenados por volumen.

    Criterios:
    - Respuesta binaria YES/NO
    - Contiene palabras clave de criptomonedas en la pregunta
    - Volumen >= UMBRAL_VOLUMEN
    - Mercado cerrado (resolved)
    - Fecha de cierre >= FECHA_MIN_CLOB (era CLOB)
    - Máximo MAX_MERCADOS mercados (los de mayor volumen)
    """
    print("Cargando catálogo de mercados (hf_markets.parquet)...")
    df = pd.read_parquet(RUTA_HF_MARKETS)

    df["end_date"] = pd.to_datetime(df["end_date"], utc=True, errors="coerce")

    mascara = (
        (df["answer1"].str.lower() == "yes") &
        (df["answer2"].str.lower() == "no") &
        (df["volume"] >= UMBRAL_VOLUMEN) &
        (df["closed"] == 1) &
        (df["end_date"] >= FECHA_MIN_CLOB) &
        (df["question"].str.lower().str.contains(CRYPTO_KEYWORDS, regex=True, na=False))
    )

    df_sel = df[mascara].sort_values("volume", ascending=False).head(MAX_MERCADOS).copy()
    df_sel["market_id_str"] = df_sel["id"].astype(str)

    print(f"  Total en catálogo:             {len(df):>8,}")
    print(f"  Crypto YES/NO >= ${UMBRAL_VOLUMEN:,} CLOB:  {mascara.sum():>8,}")
    print(f"  Seleccionados (top volumen):   {len(df_sel):>8,}")
    return df_sel


def descargar_trades_batch(market_ids):
    """
    Descarga los trades de todos los mercados en una sola llamada HTTP
    al archivo quant.parquet en HuggingFace.

    Usa pyarrow con filtro por market_id, lo que descarga únicamente los
    row groups que contienen nuestros mercados (no los 28 GB completos).

    Devuelve: DataFrame con todos los trades de todos los mercados,
              o None si la descarga falla.

    IMPORTANTE: la primera llamada lee los metadatos del fichero (28 GB)
    lo que puede tardar ~12 minutos. El tiempo total depende del número
    de mercados. Para 200 mercados, estimar 2-3 horas.
    """
    ids_str = [str(mid) for mid in market_ids]
    print(f"\nConectando a HuggingFace para descargar trades...")
    print(f"Mercados: {len(ids_str)}  |  URL: {URL_QUANT}")
    print("(La descarga puede tardar varias horas — se recomienda ejecutar overnight)\n")

    t0 = time.time()
    try:
        with fsspec.open(URL_QUANT, "rb") as f:
            tabla = pq.read_table(f, filters=[("market_id", "in", ids_str)])
        df = tabla.to_pandas()
        elapsed = time.time() - t0
        print(f"Descarga completada en {elapsed/60:.1f} min")
        print(f"  Trades totales descargados:  {len(df):>10,}")
        print(f"  Mercados con datos:          {df['market_id'].nunique():>10,}")
        return df
    except Exception as e:
        print(f"Error en la descarga: {e}")
        return None


def agregar_horario(df_trades, market_id):
    """
    Convierte los trades individuales de un mercado en una serie horaria.

    Para cada hora, toma el precio del último trade ejecutado en esa hora.
    Este precio representa la mejor estimación del mercado al final de la hora.

    Devuelve: DataFrame con columnas [timestamp, precio_yes, precio_no],
              o None si no hay suficientes datos.
    """
    df = df_trades[df_trades["market_id"] == str(market_id)].copy()
    if df.empty:
        return None

    # Convertimos el timestamp Unix a datetime
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)

    # Redondeamos hacia abajo a la hora (ej: 14:37 → 14:00)
    df["hora"] = df["datetime"].dt.floor("h")

    # Para cada hora: último precio negociado (precio de cierre horario)
    df_horario = (
        df.sort_values("timestamp")
        .groupby("hora")
        .agg(precio_yes=("price", "last"))
        .reset_index()
    )

    df_horario = df_horario.rename(columns={"hora": "timestamp"})
    df_horario["precio_no"] = (1 - df_horario["precio_yes"]).round(6)
    df_horario = df_horario[["timestamp", "precio_yes", "precio_no"]]
    df_horario = df_horario.sort_values("timestamp").reset_index(drop=True)

    return df_horario


def guardar_serie(df, market_id, pregunta):
    """
    Guarda la serie histórica de un mercado como CSV individual.
    """
    os.makedirs(CARPETA_SERIES, exist_ok=True)

    slug = "".join(c if c.isalnum() or c in " -" else "" for c in pregunta)
    slug = slug[:40].strip().replace(" ", "_")

    nombre = f"{market_id}_{slug}.csv"
    ruta = os.path.join(CARPETA_SERIES, nombre)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def generar_resumen(resultados):
    """
    Guarda un CSV de resumen con el estado de cada mercado procesado.
    """
    df_resumen = pd.DataFrame(resultados)
    ruta = os.path.join(CARPETA_DATOS, "02_resumen_series_descargadas.csv")
    df_resumen.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"Resumen guardado en: {ruta}")
    return df_resumen


# --- PROGRAMA PRINCIPAL ---

if __name__ == "__main__":

    print("=" * 60)
    print("SCRIPT 02 - CONSTRUCCION DE SERIES HISTORICAS")
    print("Fuente: SII-WANGZJ/Polymarket_data (HuggingFace)")
    print("=" * 60 + "\n")

    # PASO 1: Seleccionar mercados objetivo
    df_mercados = seleccionar_mercados()
    total = len(df_mercados)

    if total == 0:
        print("No hay mercados que cumplan los criterios. Revisa la configuracion.")
        exit(1)

    # PASO 2: Descargar todos los trades en una sola llamada
    df_trades = descargar_trades_batch(df_mercados["id"].tolist())

    if df_trades is None:
        print("Fallo en la descarga. Revisa la conexion e intentalo de nuevo.")
        exit(1)

    # PASO 3: Construir series horarias para cada mercado
    print(f"\nConstruyendo series horarias para {total} mercados...")
    print("-" * 60)

    resultados = []
    ok = 0
    sin_datos = 0
    muy_cortos = 0

    for i, (_, mercado) in enumerate(df_mercados.iterrows()):
        market_id = mercado["id"]
        pregunta  = str(mercado.get("question", ""))
        volumen   = mercado.get("volume", 0)

        print(f"[{i+1:>3}/{total}] {pregunta[:50]:<50}", end=" ")

        # Agregar trades a serie horaria
        df_serie = agregar_horario(df_trades, market_id)

        if df_serie is None or len(df_serie) == 0:
            print("FAIL Sin datos de trades")
            resultados.append({
                "market_id": market_id, "question": pregunta[:80],
                "estado": "sin_datos", "puntos": 0, "fichero": ""
            })
            sin_datos += 1
            continue

        # Descartar series demasiado cortas
        if len(df_serie) < MIN_PUNTOS:
            print(f"FAIL Serie corta ({len(df_serie)} puntos)")
            resultados.append({
                "market_id": market_id, "question": pregunta[:80],
                "estado": "serie_corta", "puntos": len(df_serie), "fichero": ""
            })
            muy_cortos += 1
            continue

        # Guardar la serie
        ruta = guardar_serie(df_serie, market_id, pregunta)
        precio_inicio = round(df_serie["precio_yes"].iloc[0], 4)
        precio_fin    = round(df_serie["precio_yes"].iloc[-1], 4)

        print(f"OK  {len(df_serie):>5} pts  p0={precio_inicio:.2f}  pT={precio_fin:.2f}")
        resultados.append({
            "market_id":    market_id,
            "question":     pregunta[:80],
            "estado":       "ok",
            "puntos":       len(df_serie),
            "precio_inicio": precio_inicio,
            "precio_fin":    precio_fin,
            "volumen":      round(volumen, 0),
            "end_date":     str(mercado.get("end_date", ""))[:10],
            "fichero":      os.path.basename(ruta)
        })
        ok += 1

    # PASO 4: Resumen final
    print("\n" + "=" * 60)
    print("RESULTADO FINAL")
    print("=" * 60)
    print(f"  Series descargadas correctamente: {ok:>4}")
    print(f"  Sin datos de trades:              {sin_datos:>4}")
    print(f"  Series demasiado cortas:          {muy_cortos:>4}")
    print(f"  Total procesados:                 {total:>4}")

    generar_resumen(resultados)
    print(f"\nSeries guardadas en: {CARPETA_SERIES}")
