# El Oráculo Algorítmico
### Market Making Algorítmico en Mercados de Predicción

**Autor:** Nicolás Sánchez García  
**Director:** Miguel Zaballa Pardo  
**Institución:** ETSI ICAI, Universidad Pontificia Comillas  
**Programa:** Máster en Ingeniería Industrial (MII) + MTF — Curso 2025-26

---

## Descripción

Este TFM adapta el modelo de Avellaneda-Stoikov de market making algorítmico al contexto
de los mercados de predicción (Polymarket), donde los precios están acotados en [0, 1]
y los contratos resuelven a exactamente 0 o 1 al cierre del evento.

La señal de referencia proviene de un oráculo Black-Scholes que estima la probabilidad
teórica del evento usando el precio del activo subyacente (BTC/ETH vía yFinance).
El backtesting reproduce eventos reales del CLOB histórico de Polymarket sobre 146 mercados
(N=116 entrenamiento, N=30 test) con una métrica Score = PnL_medio + CVaR₁₀%.

---

## Instalación

```bash
git clone https://github.com/nicoosg/tfm-oraculo-algoritmico.git
cd tfm-oraculo-algoritmico
pip install -r 03_Desarrollo/requirements.txt
```

---

## Datos

Los archivos de datos grandes no están en este repositorio por su tamaño (>16 GB).
**Descargar desde Google Drive:** [https://drive.google.com/drive/folders/1mlIv7CGWeA67_libHA5oht2B5N5u4l4j](https://drive.google.com/drive/folders/1mlIv7CGWeA67_libHA5oht2B5N5u4l4j?usp=drive_link)

Una vez descargados, colocar el contenido dentro de `03_Desarrollo/datos/`:

```
03_Desarrollo/datos/
├── trades_raw.parquet          (16 GB)  ← trades históricos CLOB
├── hf_markets.parquet          (160 MB) ← metadatos de mercados
├── cotizaciones/               (146 CSVs, precio YES horario)
├── oracle/                     (146 CSVs, señal Black-Scholes)
└── series_historicas/          (197 CSVs, precio del subyacente)
```

---

## Ejecución rápida

Con los datos ya descargados, los scripts de análisis se pueden ejecutar directamente:

```bash
# Análisis completo train/test (parámetros óptimos, Q_MAX=200)
python scripts_auxiliares/run_analisis_test.py

# Dashboard interactivo
streamlit run 03_Desarrollo/codigo/08_dashboard.py
```

---

## Reproducción completa (desde cero)

Ejecutar los scripts en orden. Cada uno produce los datos que consume el siguiente:

```bash
# Fase 1 — Datos
python 03_Desarrollo/codigo/00_validacion_datos.py
python 03_Desarrollo/codigo/01_descargar_mercados.py
python 03_Desarrollo/codigo/02_descargar_series_historicas.py

# Fase 2 — Señal del oráculo
python 03_Desarrollo/codigo/03_calcular_oracle_bs.py

# Fase 3 — Modelo
python 03_Desarrollo/codigo/04_modelo_as.py

# Fase 4 — Calibración
python 03_Desarrollo/codigo/09_grid_definitivo.py       # ~2-4h, Q_MAX=100
python 03_Desarrollo/codigo/11_grid_extension_alpha00.py

# Fase 5 — Validación
python 03_Desarrollo/codigo/10_test_validacion_alpha00.py

# Análisis y figuras
python 03_Desarrollo/codigo/13_baseline_sigma_constante.py
python 03_Desarrollo/codigo/14_baseline_mercados_activos.py
python 03_Desarrollo/codigo/15_graficas_colas_bernoulli.py
python 03_Desarrollo/codigo/16_simulacion_diagnostico_10mercados.py
python scripts_auxiliares/generar_figuras_sensibilidad.py
python scripts_auxiliares/generar_figuras_traintest.py
```

---

## Dashboard

El dashboard muestra en tiempo real las cotizaciones bid/ask del modelo para
cualquier mercado del dataset, junto con el inventario, PnL acumulado y la
evolución de la señal del oráculo.

```bash
streamlit run 03_Desarrollo/codigo/08_dashboard.py
```

Se abrirá automáticamente en `http://localhost:8501`.

---

## Parámetros del modelo

| Parámetro | Valor | Descripción |
|---|---|---|
| γ | 1.5 | Aversión al riesgo de inventario |
| η | 0.05 | Penalización por riesgo de resolución |
| δ_min | 0.02 | Spread mínimo garantizado |
| p_min | 0.005 | Filtro de precios extremos |
| Q_MAX | 200 | Inventario máximo (contratos) |
| TAM_ORDEN | 10 | Tamaño por fill (contratos) |
| α | 0.0 | Peso del oráculo B-S (0 = solo precio de mercado) |

---

## Estructura del repositorio

```
TFM/
├── 03_Desarrollo/
│   ├── codigo/          17 scripts numerados (pipeline completo)
│   ├── datos/           datos procesados (parquets en Google Drive)
│   └── notebooks/       análisis exploratorio en Jupyter
├── 05_Resultados/
│   └── graficos/        58 figuras PNG del TFM
├── scripts_auxiliares/  25 scripts de análisis posterior y figuras
├── logs/                logs de ejecución de los grids
└── requirements.txt
```

---

## Contacto

- **Estudiante:** 201905623@alu.comillas.edu  
- **Director:** mzaballa@comillas.edu
