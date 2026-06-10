"""
SCRIPT 01 — DESCARGA DEL CATÁLOGO DE MERCADOS CERRADOS DE POLYMARKET
=====================================================================
Descarga todos los mercados YES/NO ya resueltos (cerrados) de Polymarket
y los guarda en un CSV para el análisis exploratorio posterior.

Por qué solo cerrados: necesitamos mercados con outcome conocido (0 o 1)
para el backtesting. Un mercado cerrado tiene precio final = 1 (ocurrió)
o = 0 (no ocurrió), lo que nos permite calcular el P&L real del modelo.

API utilizada: Polymarket Gamma API (pública, sin clave de acceso)
Endpoint: https://gamma-api.polymarket.com/markets
"""

import requests
import pandas as pd
import json
import os

# --- CONFIGURACIÓN ---

URL_BASE = "https://gamma-api.polymarket.com"
TAMANO_PAGINA = 100  # La API devuelve como máximo 100 mercados por petición

# Ruta de la carpeta de datos relativa a este script
# os.path.dirname(__file__) = carpeta donde está este script
# ".." sube un nivel (de /codigo a /03_Desarrollo)
CARPETA_DATOS = os.path.join(os.path.dirname(__file__), "..", "datos")


# --- FUNCIONES ---

def descargar_mercados_cerrados():
    """
    Descarga todos los mercados cerrados (resueltos) de Polymarket.

    La API pagina los resultados de 100 en 100. Este bucle va pidiendo
    páginas hasta que recibe una vacía, señal de que ya no hay más.

    Devuelve: lista de diccionarios, cada uno es un mercado.
    """
    todos = []
    offset = 0

    print("Conectando a la API de Polymarket...")
    print("Descargando mercados cerrados (resueltos)...\n")

    while True:
        # Pedimos mercados cerrados: closed=true
        url = f"{URL_BASE}/markets?closed=true&limit={TAMANO_PAGINA}&offset={offset}"

        try:
            respuesta = requests.get(url, timeout=30)
        except requests.exceptions.ConnectionError:
            print("Error: no hay conexión a internet o la API no responde.")
            break

        if respuesta.status_code != 200:
            print(f"Error HTTP {respuesta.status_code} al pedir offset={offset}. Parando.")
            break

        mercados_pagina = respuesta.json()

        # Página vacía = hemos llegado al final
        if not mercados_pagina:
            break

        todos.extend(mercados_pagina)
        print(f"  Descargados {len(todos)} mercados...", end="\r")
        offset += TAMANO_PAGINA

    print(f"\nDescarga completa: {len(todos)} mercados cerrados en total.")
    return todos


def parsear_lista(valor):
    """
    La API a veces devuelve listas como texto JSON en lugar de como lista real.
    Esta función convierte cualquier formato a lista de Python.

    Ejemplo:  '["Yes","No"]'  →  ["Yes", "No"]
    """
    if isinstance(valor, list):
        return valor
    if isinstance(valor, str):
        try:
            resultado = json.loads(valor)
            if isinstance(resultado, list):
                return resultado
        except Exception:
            pass
    return []


def es_mercado_binario(mercado):
    """
    Comprueba si un mercado tiene exactamente dos opciones: Yes y No.
    Devuelve True si es binario YES/NO, False en caso contrario.
    """
    outcomes = parsear_lista(mercado.get("outcomes", []))
    outcomes_lower = [str(o).lower().strip() for o in outcomes]
    return len(outcomes_lower) == 2 and "yes" in outcomes_lower and "no" in outcomes_lower


def filtrar_binarios(mercados):
    """
    Filtra la lista completa y devuelve solo los mercados YES/NO.
    """
    binarios = [m for m in mercados if es_mercado_binario(m)]
    print(f"Mercados YES/NO: {len(binarios)} de {len(mercados)} totales.")
    return binarios


def construir_dataframe(mercados):
    """
    Convierte la lista de mercados a una tabla (DataFrame de pandas)
    con solo las columnas relevantes para el análisis.
    """
    df = pd.DataFrame(mercados)

    columnas_deseadas = [
        "id",            # Identificador interno de la Gamma API
        "conditionId",   # Identificador en la blockchain — necesario para la CLOB API (series de precios)
        "clobTokenIds",  # IDs de los tokens YES y NO en el CLOB — alternativa al conditionId
        "question",      # Pregunta del mercado
        "outcomes",      # Las dos opciones (Yes/No)
        "outcomePrices", # Precio final de cada opción al cierre
        "volume",        # Volumen total negociado en USDC (clave para el análisis del codo)
        "liquidity",     # Liquidez en el momento del cierre
        "startDate",     # Cuándo empezó el mercado
        "endDate",       # Cuándo se resolvió
        "category",      # Categoría: Crypto, Sports, Politics...
    ]

    # Nos quedamos solo con las columnas que realmente existan en la respuesta
    columnas_presentes = [c for c in columnas_deseadas if c in df.columns]
    df = df[columnas_presentes].copy()

    # Volumen y liquidez vienen como texto — los convertimos a número
    for col in ["volume", "liquidity"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Las fechas vienen como texto ISO — las convertimos a formato fecha
    for col in ["startDate", "endDate"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    return df


def guardar_csv(df, nombre_archivo):
    """
    Guarda el DataFrame en un fichero CSV dentro de la carpeta de datos.
    Crea la carpeta si no existe.
    """
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    ruta = os.path.join(CARPETA_DATOS, nombre_archivo)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"Guardado: {ruta}")
    return ruta


def mostrar_resumen(df):
    """
    Imprime un resumen básico de los datos descargados.
    """
    print("\n" + "="*55)
    print("RESUMEN DE MERCADOS YES/NO CERRADOS EN POLYMARKET")
    print("="*55)
    print(f"Total mercados:       {len(df):>8,}")

    if "volume" in df.columns:
        print(f"Volumen mínimo:       ${df['volume'].min():>12,.0f} USDC")
        print(f"Volumen mediano:      ${df['volume'].median():>12,.0f} USDC")
        print(f"Volumen máximo:       ${df['volume'].max():>12,.0f} USDC")
        sin_volumen = df["volume"].isna().sum() + (df["volume"] == 0).sum()
        print(f"Mercados sin volumen: {sin_volumen:>8,}")

    if "category" in df.columns:
        print("\nMercados por categoría:")
        for categoria, cantidad in df["category"].value_counts().items():
            print(f"  {categoria:<20} {cantidad:>6,}")

    if "endDate" in df.columns:
        fecha_min = df["endDate"].min()
        fecha_max = df["endDate"].max()
        print(f"\nRango temporal: {fecha_min.strftime('%Y-%m-%d')} → {fecha_max.strftime('%Y-%m-%d')}")

    print("\nEjemplo de mercados (primeros 5):")
    columnas_vista = [c for c in ["question", "volume", "category"] if c in df.columns]
    pd.set_option("display.max_colwidth", 60)
    print(df[columnas_vista].head(5).to_string(index=False))


# --- PROGRAMA PRINCIPAL ---

if __name__ == "__main__":

    # PASO 1: Descargar todos los mercados cerrados de la API
    mercados_raw = descargar_mercados_cerrados()

    # PASO 2: Quedarnos solo con los mercados YES/NO binarios
    mercados_binarios = filtrar_binarios(mercados_raw)

    # PASO 3: Organizar en una tabla y limpiar los datos
    df = construir_dataframe(mercados_binarios)

    # PASO 4: Guardar en CSV para análisis posterior
    guardar_csv(df, "01_mercados_cerrados_binarios.csv")

    # PASO 5: Mostrar resumen en pantalla
    mostrar_resumen(df)
