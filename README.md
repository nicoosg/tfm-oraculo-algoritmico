# El Oráculo Algorítmico
### Market Making Algorítmico en Mercados de Predicción

**Autor:** Nicolás Sánchez García  
**Director:** Miguel Zaballa Pardo  
**Institución:** ETSI ICAI, Universidad Pontificia Comillas  
**Programa:** Máster en Ingeniería Industrial (MII) + MTF — Curso 2025-26

---

## Descripción

Este TFM adapta el modelo clásico de Avellaneda-Stoikov de market making algorítmico
al contexto de los mercados de predicción (Polymarket), donde los precios están acotados
entre 0 y 1 y los contratos resuelven a exactamente 0 o 1 al cierre del evento.

El objetivo es diseñar un agente algorítmico que cotice precios de compra/venta de forma
óptima, gestionando el inventario y el riesgo de resolución del contrato.

---

## Estructura del repositorio

```
TFM/
├── 00_Referencias_Normativa/   # Normativa ICAI y guías del TFM
├── 01_Documentacion_Oficial/   # Anexo A (declaración) y Anexo B (memoria descriptiva)
│   ├── Anexo_A/
│   └── Anexo_B/
├── 02_Presentaciones/          # Presentaciones del proyecto
├── 03_Desarrollo/              # Código fuente, datos y notebooks
│   ├── codigo/                 # Scripts Python con la implementación
│   ├── datos/                  # Datos históricos de Polymarket (no versionados si son grandes)
│   └── notebooks/              # Jupyter notebooks de análisis y simulación
├── 04_Memoria_Final/           # Documento principal de la memoria del TFM
│   └── capitulos/
└── 05_Resultados/              # Outputs del modelo: gráficos, tablas, logs
    ├── graficos/
    ├── tablas/
    └── logs/
```

---

## Fases de desarrollo

- [ ] Fase 1: Revisión bibliográfica y estado del arte
- [ ] Fase 2: Modelización matemática (adaptación de Avellaneda-Stoikov a [0,1])
- [ ] Fase 3: Implementación del algoritmo base en Python
- [ ] Fase 4: Backtesting con datos históricos de Polymarket
- [ ] Fase 5: Análisis de resultados y comparativa de estrategias
- [ ] Fase 6: Redacción de la memoria final

---

## Requisitos

*(Se completará cuando empiece el desarrollo)*

```
Python >= 3.10
```

---

## Contacto

- **Estudiante:** 201905623@alu.comillas.edu
- **Director:** mzaballa@comillas.edu
