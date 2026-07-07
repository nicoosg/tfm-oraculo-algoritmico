"""
SCRIPT 08 — DASHBOARD STREAMLIT
================================
Simulador de trading algorítmico con replay paso a paso.

Modos:
  Histórico : re-simula con parámetros personalizados + trades reales
  Live      : conecta a Polymarket CLOB API, paper trading o órdenes reales

Ejecutar:
  cd C:\\Users\\nico\\Desktop\\TFM
  .venv\\Scripts\\streamlit.exe run 03_Desarrollo/codigo/08_dashboard.py
"""

import os, time, importlib.util
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone

# ── Importar TradingEngine (nombre de fichero con prefijo numérico) ──────
_DIR  = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location(
    "trading_engine", os.path.join(_DIR, "07_trading_engine.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TradingEngine = _mod.TradingEngine

# ── Configuración ────────────────────────────────────────────────────────
PARAMS_CALIB  = dict(alpha=0.00, gamma=0.50, eta=0.050, p_min=0.005, delta_min=0.02,
                     t_cierre_h=48.0)
VELOCIDAD_DEF = 30
VELOCIDAD_MAX = 200

st.set_page_config(
    page_title="El Oráculo Algorítmico",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
div[data-testid="stMetricValue"] { font-size: 1.2rem; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════════════

def _init():
    defaults = {
        "fase":             "setup",   # setup | corriendo | pausado | hecho
        "modo":             "Histórico",
        "t":                0,
        "velocidad":        VELOCIDAD_DEF,
        "sim_df":           None,
        "market_info":      None,
        "trades_global":    None,
        "mercados_hist":    None,
        "capital":          100.0,
        "params":           PARAMS_CALIB.copy(),
        # Live bot state
        "live_precio":      None,
        "live_ts":          None,
        "live_kappa":       1.0,
        "live_kappa_ts":    None,   # última vez que se consultó el CLOB para kappa
        "live_bot_fase":     "stopped",   # stopped | running | paused
        "live_history":     [],          # list of snapshot dicts
        "live_fills_live":  [],          # list of fill dicts
        "live_q":           0.0,         # inventory in actual USDC
        "live_cash":        0.0,         # cash in actual USDC
        "live_poll_secs":   30,
        "live_last_poll_ts": None,       # datetime del último ciclo completado
        "live_open_orders": {},          # for real orders: {side: order_id}
        "api_key":          "",
        "live_pbs":         None,        # último p_BS calculado (float o None)
        "live_pbs_desc":    "",          # descripción del cálculo (S, K, σ…)
        "live_prev_bid":    None,        # cotización BID del ciclo anterior (para fills)
        "live_prev_ask":    None,        # cotización ASK del ciclo anterior (para fills)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()
ss = st.session_state


# ════════════════════════════════════════════════════════════════════════
# SIDEBAR — PARÁMETROS Y MODO
# ════════════════════════════════════════════════════════════════════════

def sidebar() -> dict:
    with st.sidebar:
        st.title("El Oráculo Algorítmico")
        st.caption("Market Making A-S en Polymarket")
        st.divider()

        modo = st.radio(
            "Fuente de datos",
            ["Histórico", "Live"],
            index=0 if ss.modo == "Histórico" else 1,
            horizontal=True,
        )
        if modo != ss.modo:
            ss.modo   = modo
            ss.fase   = "setup"
            ss.sim_df = None
            ss.t      = 0
            st.rerun()

        st.divider()
        st.subheader("Capital")
        capital = st.number_input(
            "Capital inicial (USDC)",
            min_value=1.0, max_value=100_000.0,
            value=float(ss.capital), step=10.0, format="%.0f",
            help="Referencia calibrada a 1.000 USDC. Todo escala proporcionalmente.",
        )
        eng_tmp = TradingEngine(capital_usdc=capital)
        st.caption(
            f"Q_MAX = {eng_tmp.q_max:.1f} USDC  |  Orden = {eng_tmp.tam_orden:.2f} USDC  |"
            f"  Escala = {eng_tmp.escala:.3f}×"
        )
        if eng_tmp.aviso_live and modo == "Live":
            st.warning("Orden < 1 USDC (mínimo Polymarket). Capital recomendado ≥ 100 USDC.")

        st.divider()
        st.subheader("Parámetros del modelo")

        alpha = st.slider(
            "α — Peso del oráculo Black-Scholes",
            0.0, 1.0, float(ss.params["alpha"]), 0.05,
            help="α=0 → MM puro (precio de mercado como mid). α=1 → solo señal B-S.\n"
                 "Calibrado: 0.0. Score test: α=0 → +117.08 vs α=0.25 → +25.88.\n"
                 "El oráculo B-S degrada el resultado en test (−78% vs −31%).",
        )
        gamma = st.slider(
            "γ — Aversión al riesgo de inventario",
            0.1, 5.0, float(ss.params["gamma"]), 0.05,
            help="Controla cuánto se aleja el precio de reserva del mid cuando hay inventario.\n"
                 "Mayor γ → spread más ancho, menor riesgo de acumular posición.\n"
                 "Calibrado: 0.50 (grid γ×η sobre TRAIN 80%, σ²=s(1−s)).",
        )
        eta = st.slider(
            "η — Penalización por riesgo de resolución binaria",
            0.0, 0.5, float(ss.params["eta"]), 0.005,
            help="Penaliza el inventario según la probabilidad de pérdida al vencer (0 o 1).\n"
                 "Se aplica como η_eff = η/(1 + (T−t)/T_total): crece de η/2 al inicio a η al vencer.\n"
                 "Calibrado: 0.050 (grid γ×η sobre TRAIN 80%, fórmula nueva σ²=s(1−s)).",
        )
        delta_min = st.slider(
            "δ_min — Spread mínimo garantizado",
            0.005, 0.20, float(ss.params["delta_min"]), 0.005,
            help="Floor del spread bid-ask. Evita cotizaciones degeneradas cuando σ²→0 o κ→∞.\n"
                 "Parámetro operativo (no del modelo). Calibrado: 0.020.",
        )
        p_min = st.slider(
            "p_min — Precio mínimo de cotización",
            0.001, 0.15, float(ss.params["p_min"]), 0.001,
            help="Suprime el BID si bid_raw < p_min; suprime el ASK si ask_raw > 1−p_min.\n"
                 "Evita cotizar en mercados casi resueltos (p≈0 o p≈1).\n"
                 "Parámetro operativo (no del modelo). Calibrado: 0.005.",
        )
        t_cierre_h = st.slider(
            "Cierre inventario (horas antes del fin)",
            0.0, 168.0, float(ss.params.get("t_cierre_h", 48.0)), 12.0,
            help="Cuando queden menos de N horas para el vencimiento, el bot solo cotiza\n"
                 "el lado que REDUCE la posición abierta (cierre progresivo).\n"
                 "0 = sin cierre forzado. Default histórico: 48h. Default live: 12h.",
        )

        params = dict(alpha=alpha, gamma=gamma, eta=eta,
                      delta_min=delta_min, p_min=p_min, t_cierre_h=t_cierre_h)

        if params == PARAMS_CALIB:
            st.success("✓ Parámetros calibrados — grid γ×η TRAIN 80% | Score test α=0: +117.08")
        else:
            diffs = [k for k in PARAMS_CALIB if params[k] != PARAMS_CALIB[k]]
            st.info(f"Params modificados vs calibración: {', '.join(diffs)}")

        with st.expander("📐 Fórmula del modelo (A-S adaptado a [0,1])"):
            st.markdown("""
**Precio de reserva:**
```
r(t) = s(t) − (q/Q_MAX)·γ·σ²(s)·(T−t)    ← T2: riesgo de trayectoria
             − η_eff·(q/Q_MAX)·p_riesgo    ← T3: riesgo de resolución binaria
```
- **σ²(s) = s·(1−s)** — difusión de Bernoulli/Wright-Fisher; máxima en s=0.5, cero en certeza
- **η_eff = η / (1 + (T−t)/T_total)** — crece de η/2 al inicio hasta η al vencer
- **p_riesgo** = (1−s) si largo · s si corto · 0 si neutro

**Spread óptimo:**
```
δ*(t) = γ·σ²(s)·(T−t) + (2/γ)·ln(1 + γ/κ)    [mín. δ_min]
```
T2 decrece y T3 crece al acercarse el vencimiento; el ajuste total permanece estable (~1.5%).
            """)

        if modo == "Live":
            st.divider()
            st.subheader("Ejecución real (opcional)")
            api_key = st.text_input(
                "Clave privada Polymarket (0x...)",
                value=ss.api_key, type="password",
                help="Solo para órdenes reales. No se guarda en disco.",
            )
            ss.api_key = api_key

        # Actualizar capital y params SIN resetear la simulación en curso
        ss.capital = capital
        ss.params  = params

    return params


# ════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS (cacheados)
# ════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Cargando todos los trades (~160 MB)…")
def _load_trades_global():
    return TradingEngine().cargar_trades_global()


@st.cache_data(show_spinner="Cargando lista de mercados…")
def _load_mercados_hist():
    return TradingEngine().listar_mercados()


@st.cache_data(ttl=300, show_spinner="Consultando Polymarket API…")
def _load_mercados_live():
    return TradingEngine().obtener_mercados_live()


# ════════════════════════════════════════════════════════════════════════
# GRÁFICOS
# ════════════════════════════════════════════════════════════════════════

_LAYOUT = dict(
    template="plotly_dark",
    legend=dict(
        orientation="h", yanchor="bottom", y=1.02,
        xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
        font=dict(size=11),
    ),
    margin=dict(l=55, r=15, t=55, b=35),
)


def fig_cotizaciones(df: pd.DataFrame, t: int) -> go.Figure:
    sub = df.iloc[: t + 1]
    x   = pd.to_datetime(sub["timestamp"])
    bid = sub["bid"].where(sub["bid"].notna())
    ask = sub["ask"].where(sub["ask"].notna())

    fig = go.Figure()

    # Banda bid-ask sombreada (invisible en leyenda)
    fig.add_trace(go.Scatter(x=x, y=ask, mode="lines",
                             line=dict(width=0), showlegend=False, name="_af"))
    fig.add_trace(go.Scatter(x=x, y=bid, mode="lines",
                             fill="tonexty", fillcolor="rgba(100,180,255,0.08)",
                             line=dict(width=0), showlegend=False, name="_bf"))

    fig.add_trace(go.Scatter(x=x, y=sub["precio_yes"], mode="lines",
                             line=dict(color="#aaaaaa", dash="dot", width=1.5),
                             name="p_PM (mercado)"))
    fig.add_trace(go.Scatter(x=x, y=sub["s"], mode="lines",
                             line=dict(color="#4fc3f7", width=2.5),
                             name="s(t) midprice propio"))
    fig.add_trace(go.Scatter(x=x, y=sub["r"], mode="lines",
                             line=dict(color="#ffb74d", dash="dash", width=2),
                             name="r(t) precio de reserva"))
    fig.add_trace(go.Scatter(x=x, y=bid, mode="lines",
                             line=dict(color="#66bb6a", dash="dash", width=1.5),
                             name="bid", connectgaps=False))
    fig.add_trace(go.Scatter(x=x, y=ask, mode="lines",
                             line=dict(color="#ef5350", dash="dash", width=1.5),
                             name="ask", connectgaps=False))

    fills = sub[sub["fill_lado"].notna()]
    buys  = fills[fills["fill_lado"] == "buy"]
    sells = fills[fills["fill_lado"] == "sell"]
    if len(buys):
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(buys["timestamp"]), y=buys["fill_precio"],
            mode="markers", name="Fill compra (BUY)",
            marker=dict(symbol="triangle-up", color="#00e676", size=12,
                        line=dict(color="white", width=1)),
        ))
    if len(sells):
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(sells["timestamp"]), y=sells["fill_precio"],
            mode="markers", name="Fill venta (SELL)",
            marker=dict(symbol="triangle-down", color="#ff5252", size=12,
                        line=dict(color="white", width=1)),
        ))

    fig.update_layout(
        **_LAYOUT,
        title="Precios y cotizaciones bid/ask",
        yaxis=dict(title="Probabilidad implícita", range=[-0.02, 1.02]),
        height=380,
    )
    return fig


def fig_inventario(df: pd.DataFrame, t: int, q_max: float) -> go.Figure:
    sub   = df.iloc[: t + 1]
    x     = pd.to_datetime(sub["timestamp"])
    q_now = float(sub["q_scaled"].iloc[-1]) if t >= 0 else 0.0

    fig = go.Figure()

    # Relleno positivo (largo) y negativo (corto) con colores distintos
    q_pos = sub["q_scaled"].clip(lower=0)
    q_neg = sub["q_scaled"].clip(upper=0)

    fig.add_trace(go.Scatter(
        x=x, y=q_pos, mode="lines", fill="tozeroy",
        fillcolor="rgba(102,187,106,0.25)",
        line=dict(color="#66bb6a", width=0), showlegend=False, name="_pos",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=q_neg, mode="lines", fill="tozeroy",
        fillcolor="rgba(239,83,80,0.20)",
        line=dict(color="#ef5350", width=0), showlegend=False, name="_neg",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=sub["q_scaled"], mode="lines",
        line=dict(color="#e0e0e0", width=2),
        name=f"Posición neta ({q_now:+.1f} USDC ahora)",
    ))

    # Límites ±Q_MAX
    fig.add_hline(y=q_max,  line_dash="dot", line_color="#ef5350", line_width=1.5,
                  annotation_text=f"+Q_MAX ({q_max:.0f} USDC)",
                  annotation_position="top right", annotation_font_size=10)
    fig.add_hline(y=-q_max, line_dash="dot", line_color="#ef5350", line_width=1.5,
                  annotation_text=f"−Q_MAX ({-q_max:.0f} USDC)",
                  annotation_position="bottom right", annotation_font_size=10)
    fig.add_hline(y=0, line_color="white", line_width=0.8, opacity=0.3,
                  annotation_text="neutro", annotation_position="top left",
                  annotation_font_size=10, annotation_font_color="gray")

    fig.update_layout(
        **_LAYOUT,
        title="Posición neta en YES",
        yaxis=dict(title="USDC  (+ largo · − corto)"),
        height=260,
    )
    return fig


def fig_pnl(df: pd.DataFrame, t: int) -> go.Figure:
    sub = df.iloc[: t + 1]
    x   = pd.to_datetime(sub["timestamp"])

    fig = go.Figure()
    fig.add_hline(y=0, line_color="white", line_width=0.8, opacity=0.35)

    # PnL total = cash_ops + inventario (siempre)
    fig.add_trace(go.Scatter(x=x, y=sub["pnl_mark_scaled"], mode="lines",
                             line=dict(color="#4fc3f7", width=2.5),
                             name="PnL total"))
    # ① Spread: neto de operaciones (−mientras acumulas, +al vender, final = capturado)
    fig.add_trace(go.Scatter(x=x, y=sub["pnl_spread_acum"], mode="lines",
                             line=dict(color="#66bb6a", width=2.0),
                             name="① Spread cotizaciones  Σ(ask×sell) − Σ(bid×buy)"))
    # ② Inventario: valor mark-to-market de la posición abierta → resolución (0 o 1) al vencer
    fig.add_trace(go.Scatter(x=x, y=sub["pnl_inv_acum"], mode="lines",
                             line=dict(color="#ffb74d", dash="dash", width=2.0),
                             name="② Inventario abierto  q × s(t)  → q × {0,1} al vencer"))

    fig.update_layout(
        **_LAYOUT,
        title="Descomposición del PnL (USDC)<br>"
              "<sup>① Spread (cotizaciones) + ② Inventario (resolución) = PnL total</sup>",
        yaxis=dict(title="USDC"),
        height=310,
    )
    return fig


# ════════════════════════════════════════════════════════════════════════
# MÉTRICAS
# ════════════════════════════════════════════════════════════════════════

def panel_metricas(df: pd.DataFrame, t: int, capital: float):
    sub = df.iloc[: t + 1]

    pnl_now  = float(sub["pnl_mark_scaled"].iloc[-1])   if t >= 0 else 0.0
    spread_i = float(sub["pnl_spread_acum"].iloc[-1])   if t >= 0 else 0.0
    dir_i    = float(sub["pnl_dir_acum"].iloc[-1])      if t >= 0 else 0.0
    q_now    = float(sub["q_scaled"].iloc[-1])           if t >= 0 else 0.0
    t_rest_h = float(sub["t_restante"].iloc[-1] * 8760) if t >= 0 else 0.0
    n_fills  = int(sub["fill_lado"].notna().sum())
    n_buy    = int((sub["fill_lado"] == "buy").sum())
    n_sell   = int((sub["fill_lado"] == "sell").sum())

    c1, c2, c3, c4 = st.columns(4)
    inv_pnl_now = float(sub["pnl_inv_acum"].iloc[-1]) if t >= 0 else 0.0

    c1.metric("PnL total", f"{pnl_now:+.2f} USDC",
              delta=f"{100*pnl_now/capital:.1f}%" if capital else None)
    c2.metric("① Spread cotizaciones", f"{spread_i:+.2f} USDC",
              help="Σ(ask×qty vendidos) − Σ(bid×qty comprados). "
                   "Negativo mientras acumulamos posición; sube al vender. "
                   "Al final = dinero capturado por el spread.")
    c3.metric("② Inventario → resolución", f"{inv_pnl_now:+.2f} USDC",
              help="q × s(t): valor del inventario abierto a precio actual. "
                   "Al vencer: q × 1 si YES, q × 0 si NO. "
                   "El bot intenta reducirlo antes del fin (cierre progresivo).")
    c4.metric("Inventario actual", f"{q_now:+.1f} USDC")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Fills totales", str(n_fills))
    c6.metric("Ratio B/(B+S)",
              f"{n_buy/n_fills:.2f}" if n_fills else "—",
              help="≈ 0.50 = market making equilibrado")
    c7.metric("Tiempo restante", f"{t_rest_h:.1f} h")
    c8.metric("Paso", f"{t+1} / {len(df)}")

    with st.expander("¿Cómo se descompone el PnL?"):
        st.markdown("""
**Descomposición por flujos de caja** (identidad exacta en todo momento):

> PnL\_total = Cash\_ops + Valor\_inventario

**Cash acumulado** (verde) — efectivo capturado por operaciones:
> cash\_ops = Σ(ask × qty vendida) − Σ(bid × qty comprada)
>
> Crece cuando vendemos por encima de lo que compramos. Al cierre del mercado (inventario→0), todo el PnL es cash\_ops.

**Inventario abierto** (lila) — exposición direccional no realizada:
> inv\_valor = q × s(t)  (inventario × precio justo actual)
>
> Positivo si somos largos y el mercado sube; negativo si somos largos y el mercado baja. Se realiza cuando se cierra el inventario.

**Buen MM:** Cash acumulado > 0 y fills equilibrados (B/(B+S) ≈ 0.50).
        """)


# ════════════════════════════════════════════════════════════════════════
# CONTROLES DE REPRODUCCIÓN
# ════════════════════════════════════════════════════════════════════════

def controles_replay():
    max_t = len(ss.sim_df) - 1 if ss.sim_df is not None else 0

    c1, c2, c3 = st.columns([3, 1, 1])

    with c1:
        vel = st.slider("Velocidad (pasos/s)", 1, VELOCIDAD_MAX, ss.velocidad,
                        key="vel_slider")
        ss.velocidad = vel

    with c2:
        if ss.fase == "corriendo":
            if st.button("⏸ Pausa", use_container_width=True):
                ss.fase = "pausado"
                st.rerun()
        else:
            lbl = "▶ Play" if ss.fase in ("setup", "hecho") else "▶ Continuar"
            if st.button(lbl, use_container_width=True):
                ss.fase = "corriendo"
                st.rerun()

    with c3:
        if st.button("↺ Reset", use_container_width=True):
            ss.t = 0
            ss.fase = "pausado"
            # Sincronizar slider de paso al resetear
            st.session_state["t_slider"] = 0
            st.rerun()

    # Slider de paso: solo cuando está pausado o terminado para evitar conflicto con auto-avance
    if ss.fase in ("pausado", "hecho"):
        # Sincronizar posición del slider al valor actual de ss.t
        if st.session_state.get("t_slider", -1) != ss.t:
            st.session_state["t_slider"] = ss.t
        nuevo_t = st.slider(
            f"Navegar por el mercado (paso {ss.t+1} de {max_t+1})",
            0, max(max_t, 1), key="t_slider",
        )
        if nuevo_t != ss.t:
            ss.t = nuevo_t
            st.rerun()
    else:
        # Durante el replay mostrar barra de progreso
        if max_t > 0:
            st.progress(ss.t / max_t, text=f"Paso {ss.t+1} / {max_t+1}")


# ════════════════════════════════════════════════════════════════════════
# MODO HISTÓRICO — FASE SETUP
# ════════════════════════════════════════════════════════════════════════

def fase_setup_historico(params):
    st.header("Seleccionar mercado y ejecutar simulación")

    if ss.mercados_hist is None:
        ss.mercados_hist = _load_mercados_hist()

    df_m = ss.mercados_hist
    if df_m is None or df_m.empty:
        st.error("No se encontró 04_modelo_resumen.csv. Ejecuta primero el Script 04.")
        return

    escala  = ss.capital / 1000.0
    df_m    = df_m.copy()
    df_m["pnl_scaled"] = df_m["pnl_final"] * escala

    labels = [
        f"[{row['pnl_scaled']:+.1f} USDC | {row['n_fills']} fills]  "
        f"{str(row['question'])[:65]}"
        for _, row in df_m.iterrows()
    ]

    idx = st.selectbox(
        f"Mercado disponible ({len(df_m)} en dev-set 80%)",
        range(len(labels)), format_func=lambda i: labels[i],
    )

    row_sel   = df_m.iloc[idx]
    market_id = str(row_sel["market_id"])
    fichero   = str(row_sel["fichero"])
    question  = str(row_sel["question"])

    st.info(
        f"**{question}**  \n"
        f"Fills de referencia: {int(row_sel['n_fills'])}  |  "
        f"PnL de referencia (capital {ss.capital:.0f} USDC): "
        f"**{row_sel['pnl_scaled']:+.2f} USDC**"
    )

    with st.expander("⚙️ Parámetros activos en esta simulación", expanded=(params != PARAMS_CALIB)):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("γ (inventario)", f"{params['gamma']:.2f}",
                  delta="↑ spread" if params['gamma'] > PARAMS_CALIB['gamma']
                        else ("↓ spread" if params['gamma'] < PARAMS_CALIB['gamma'] else None))
        c2.metric("η (resolución)", f"{params['eta']:.3f}",
                  delta="↑ penaliz." if params['eta'] > PARAMS_CALIB['eta']
                        else ("↓ penaliz." if params['eta'] < PARAMS_CALIB['eta'] else None))
        c3.metric("δ_min (spread floor)", f"{params['delta_min']:.3f}")
        c4.metric("p_min (borde activo)", f"{params['p_min']:.3f}")
        c5.metric("α (oráculo B-S)", f"{params['alpha']:.2f}",
                  delta="MM puro ✓" if params['alpha'] == 0.0 else "señal B-S activa")
        if params != PARAMS_CALIB:
            diffs = {k: (PARAMS_CALIB[k], params[k]) for k in PARAMS_CALIB if params[k] != PARAMS_CALIB[k]}
            lines = [f"- **{k}**: calibrado={v[0]} → actual={v[1]}" for k, v in diffs.items()]
            st.warning("Parámetros modificados vs calibración:\n" + "\n".join(lines))

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        ejecutar = st.button("EJECUTAR SIMULACION", type="primary", use_container_width=True)

    if ejecutar:
        if ss.trades_global is None:
            ss.trades_global = _load_trades_global()

        with st.spinner(f"Simulando '{question[:50]}…'  (puede tardar unos segundos)"):
            eng = TradingEngine(capital_usdc=ss.capital)
            sdf = eng.simular_mercado_con_params(
                market_id=market_id, fichero=fichero,
                df_trades_global=ss.trades_global, **params,
            )

        if sdf is None or len(sdf) == 0:
            st.error("La simulación devolvió resultado vacío. Comprueba los archivos oracle.")
            return

        ss.sim_df      = sdf
        ss.market_info = {"id": market_id, "question": question,
                          "fichero": fichero, "params_usados": params.copy()}
        ss.t           = 0
        ss.fase        = "pausado"
        st.session_state["t_slider"] = 0
        st.rerun()


# ════════════════════════════════════════════════════════════════════════
# MODO HISTÓRICO — FASE EJECUCIÓN (REPLAY)
# ════════════════════════════════════════════════════════════════════════

def fase_ejecucion():
    df    = ss.sim_df
    t     = ss.t
    q_max = ss.capital * 0.10
    info  = ss.market_info or {}

    st.subheader(str(info.get("question", "Mercado"))[:90])

    # Aviso si los parámetros han cambiado respecto a los usados en la simulación actual
    if ss.market_info and ss.market_info.get("params_usados") != ss.params:
        st.warning(
            "Los parámetros han cambiado. Vuelve a selección y pulsa **EJECUTAR SIMULACION** "
            "para re-simular con los nuevos valores.",
            icon="⚠️",
        )

    _replay_fragment(df, q_max, ss.capital)

    if st.button("← Volver a selección de mercado"):
        ss.fase   = "setup"
        ss.sim_df = None
        ss.t      = 0
        st.rerun()


@st.fragment
def _replay_fragment(df, q_max, capital):
    """Fragment: solo esta sección se re-ejecuta en cada paso del replay (sin flash de página)."""
    t = ss.t

    panel_metricas(df, t, capital)
    st.divider()
    controles_replay()
    st.divider()

    # key= estable → Streamlit actualiza los datos en el gráfico existente sin destruirlo
    st.plotly_chart(fig_cotizaciones(df, t), use_container_width=True, key="ch_cotiz")

    col_inv, col_pnl = st.columns([1, 2])
    with col_inv:
        st.plotly_chart(fig_inventario(df, t, q_max), use_container_width=True, key="ch_inv")
    with col_pnl:
        st.plotly_chart(fig_pnl(df, t), use_container_width=True, key="ch_pnl")

    if ss.fase == "corriendo":
        if t < len(df) - 1:
            vel = ss.velocidad
            if vel <= 5:
                time.sleep(1.0 / vel)
                pasos = 1
            elif vel <= 20:
                time.sleep(max(0.02, 1.0 / vel))
                pasos = 1
            else:
                # Velocidades altas: avanzar varios pasos por rerun para compensar
                # el overhead de ~100ms por rerun de Streamlit
                pasos = max(1, vel // 10)
            ss.t = min(t + pasos, len(df) - 1)
            st.rerun()
        else:
            ss.fase = "hecho"
            st.rerun()
    elif ss.fase == "hecho":
        st.success("Simulación completada. Usa el slider para navegar o ↺ Reset.")


# ════════════════════════════════════════════════════════════════════════
# MODO LIVE — BOT AUTÓNOMO
# ════════════════════════════════════════════════════════════════════════

def modo_live(params):
    st.header("Modo Live — Polymarket")

    # La función ya tiene ttl=300: no necesitamos session_state como capa adicional.
    # Botón de refresco forzado (limpia la caché de Streamlit)
    col_hdr, col_ref = st.columns([6, 1])
    with col_ref:
        if st.button("↺ Actualizar lista", use_container_width=True):
            _load_mercados_live.clear()
            st.rerun()

    df_live = _load_mercados_live()
    if df_live is None or df_live.empty:
        st.warning("No se pudieron cargar mercados cripto de Polymarket. Verifica tu conexión.")
        return

    labels_live = [
        f"[Vol24h: {r['volume24hr']:,.0f} USDC | YES={float(r['precio_yes'] or 0):.3f}]  "
        f"{str(r['question'])[:65]}"
        for _, r in df_live.iterrows()
    ]
    idx_live = st.selectbox(
        f"Mercado cripto activo ({len(df_live)} binarios con vol24h > 10k USDC)",
        range(len(labels_live)), format_func=lambda i: labels_live[i],
        key="live_market_select",
    )
    sel          = df_live.iloc[idx_live]
    token_yes    = sel["token_yes"]
    condition_id = sel["condition_id"]

    t_rest = 0.0
    if sel.get("end_date"):
        try:
            end_dt = pd.to_datetime(sel["end_date"], utc=True)
            t_rest = max(0.0, (end_dt - pd.Timestamp.now(tz="UTC")).total_seconds()
                         / (365.25 * 24 * 3600))
        except Exception:
            pass

    st.info(
        f"**{sel['question']}**  \n"
        f"Vol 24h: {sel['volume24hr']:,.0f} USDC  |  "
        f"Liquidez: {sel['liquidity']:,.0f} USDC  |  "
        f"Vence en: {t_rest * 8760:.1f} h"
    )

    col_modo, col_api = st.columns([2, 2])
    with col_modo:
        modo_exec = st.radio("Modo", ["Paper trading", "Órdenes reales"], horizontal=True)
    with col_api:
        if modo_exec == "Órdenes reales":
            ss.api_key = st.text_input("Clave privada Polymarket", type="password",
                                       value=ss.api_key)
            st.warning("⚠️ Órdenes con FONDOS REALES en Polygon.")

    st.divider()
    _live_bot_fragment(params, token_yes, condition_id, t_rest, modo_exec,
                       question=str(sel["question"]))


@st.fragment
def _live_bot_fragment(params: dict, token_yes: str, condition_id: str,
                       t_rest: float, modo_exec: str, question: str = ""):
    """Bot autónomo: cotiza, simula/ejecuta fills, gráficas acumulándose en tiempo real."""
    eng        = TradingEngine(capital_usdc=ss.capital)

    # ── Controles ──────────────────────────────────────────────────────
    cb1, cb2, cb3, cb4 = st.columns([1, 1, 1, 3])
    fase = ss.live_bot_fase

    if fase == "stopped":
        if cb1.button("▶ Iniciar bot", use_container_width=True, type="primary"):
            ss.live_bot_fase     = "running"
            ss.live_history      = []
            ss.live_fills_live   = []
            ss.live_q            = 0.0
            ss.live_cash         = 0.0
            ss.live_open_orders  = {}
            ss.live_prev_bid     = None
            ss.live_prev_ask     = None
            st.rerun()
    elif fase == "running":
        if cb1.button("⏸ Pausar", use_container_width=True):
            ss.live_bot_fase = "paused"; st.rerun()
        if cb2.button("⏹ Detener", use_container_width=True):
            ss.live_bot_fase = "stopped"; st.rerun()
    else:
        if cb1.button("▶ Reanudar", use_container_width=True, type="primary"):
            ss.live_bot_fase = "running"; st.rerun()
        if cb2.button("⏹ Detener", use_container_width=True):
            ss.live_bot_fase = "stopped"; st.rerun()

    if cb3.button("🔄 Reiniciar", use_container_width=True):
        ss.live_bot_fase     = "stopped"
        ss.live_history      = []
        ss.live_fills_live   = []
        ss.live_q            = 0.0
        ss.live_cash         = 0.0
        ss.live_precio       = None
        ss.live_last_poll_ts = None
        ss.live_open_orders  = {}
        ss.live_prev_bid     = None
        ss.live_prev_ask     = None
        st.rerun()

    poll_secs = cb4.slider("Intervalo polling (s)", 10, 120, int(ss.live_poll_secs), 10,
                           key="live_poll_slider")
    ss.live_poll_secs = poll_secs

    label_fase = {"stopped": "⏹ Detenido", "running": "🤖 Bot activo",
                  "paused": "⏸ Pausado"}[ss.live_bot_fase]
    st.caption(f"{label_fase}  |  Ciclos: {len(ss.live_history)}  |  "
               f"Modo: {modo_exec}  |  Intervalo: {poll_secs}s")

    # ── Cotizaciones actuales ───────────────────────────────────────────
    p_now = float(ss.live_precio or 0)
    cotiz = (eng.cotizar_ahora(p_pm=p_now, t_restante=t_rest, q=ss.live_q,
                               kappa=ss.live_kappa, p_bs=ss.live_pbs, **params)
             if p_now > 0 else {})

    qc1, qc2, qc3, qc4, qc5, qc6, qc7 = st.columns(7)
    ts_str = ss.live_ts.strftime("%H:%M:%S UTC") if ss.live_ts else "—"
    avg_yes = float(np.mean([h["p_pm"] for h in ss.live_history])) if ss.live_history else p_now
    qc1.metric("Precio YES", f"{p_now:.4f}", help=f"Último: {ts_str}")
    qc2.metric("Media YES", f"{avg_yes:.4f}", delta=f"{p_now - avg_yes:+.4f}",
               help="Media temporal del precio YES en la sesión actual")
    qc3.metric("s(t)",  f"{cotiz['s']:.4f}"   if cotiz.get("s")   else "—")
    qc4.metric("r(t)",  f"{cotiz['r']:.4f}"   if cotiz.get("r")   else "—")
    qc5.metric("BID",   f"{cotiz['bid']:.4f}" if cotiz.get("bid") else "—",
               delta="activo" if cotiz.get("bid") else "suprimido",
               help="Precio al que compramos YES. Fill si precio de mercado ≤ BID en el ciclo siguiente.")
    qc6.metric("ASK",   f"{cotiz['ask']:.4f}" if cotiz.get("ask") else "—",
               delta="activo" if cotiz.get("ask") else "suprimido",
               help="Precio al que vendemos YES. Fill si precio de mercado ≥ ASK en el ciclo siguiente.")
    qc7.metric("p_BS",  f"{ss.live_pbs:.4f}"  if ss.live_pbs is not None else "—",
               help=ss.live_pbs_desc or "Black-Scholes (se calcula en el primer ciclo del bot)")

    # ── Métricas PnL ───────────────────────────────────────────────────
    q_usdc    = ss.live_q
    cash_usdc = ss.live_cash
    s_now     = cotiz.get("s", p_now) if cotiz else p_now
    pnl_total = cash_usdc + q_usdc * p_now
    inv_val   = q_usdc * s_now
    spread_val = pnl_total - inv_val

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Inventario", f"{q_usdc:+.2f} USDC")
    mc2.metric("① Spread cotizaciones", f"{spread_val:+.2f} USDC",
               help="Σ(ask×sell) − Σ(bid×buy)")
    mc3.metric("② Inventario → resolución", f"{inv_val:+.2f} USDC",
               help="q × s(t): vale q×1 si YES, q×0 si NO al vencer")
    mc4.metric("PnL total", f"{pnl_total:+.2f} USDC",
               delta=f"{100*pnl_total/ss.capital:.1f}%" if ss.capital else None)

    # ── Gráficas ───────────────────────────────────────────────────────
    if ss.live_history:
        df_h = pd.DataFrame(ss.live_history)
        df_h["ts"] = pd.to_datetime(df_h["ts"])

        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(x=df_h["ts"], y=df_h["p_pm"],
                                   name="Precio YES", line=dict(color="#1E90FF", width=2)))
        fig_q.add_trace(go.Scatter(x=df_h["ts"], y=df_h["bid"],
                                   name="BID bot", line=dict(color="#66bb6a", dash="dash"),
                                   connectgaps=False))
        fig_q.add_trace(go.Scatter(x=df_h["ts"], y=df_h["ask"],
                                   name="ASK bot", line=dict(color="#ef5350", dash="dash"),
                                   connectgaps=False))
        if ss.live_fills_live:
            fd = pd.DataFrame(ss.live_fills_live)
            fd["ts_dt"] = pd.to_datetime(fd["ts_dt"])
            buys  = fd[fd["lado"] == "BUY"]
            sells = fd[fd["lado"] == "SELL"]
            if not buys.empty:
                fig_q.add_trace(go.Scatter(
                    x=buys["ts_dt"], y=buys["precio"], mode="markers",
                    marker=dict(color="#66bb6a", size=12, symbol="triangle-up"),
                    name="Fill BUY"))
            if not sells.empty:
                fig_q.add_trace(go.Scatter(
                    x=sells["ts_dt"], y=sells["precio"], mode="markers",
                    marker=dict(color="#ef5350", size=12, symbol="triangle-down"),
                    name="Fill SELL"))
        fig_q.update_layout(**_LAYOUT, title="Precio vs cotizaciones del bot", height=280)
        st.plotly_chart(fig_q, use_container_width=True, key="live_ch_cotiz")

        col_inv, col_pnl = st.columns([1, 2])
        with col_inv:
            fig_inv = go.Figure()
            fig_inv.add_hline(y=0, line_color="white", opacity=0.3)
            fig_inv.add_trace(go.Scatter(
                x=df_h["ts"], y=df_h["q_usdc"], fill="tozeroy",
                line=dict(color="#4fc3f7"),
                fillcolor="rgba(79,195,247,0.20)", name="Inventario"))
            fig_inv.update_layout(**_LAYOUT, title="Inventario (USDC)",
                                  yaxis=dict(title="USDC"), height=240)
            st.plotly_chart(fig_inv, use_container_width=True, key="live_ch_inv")
        with col_pnl:
            fig_pnl_l = go.Figure()
            fig_pnl_l.add_hline(y=0, line_color="white", opacity=0.3)
            fig_pnl_l.add_trace(go.Scatter(x=df_h["ts"], y=df_h["pnl_total"],
                                           name="PnL total",
                                           line=dict(color="#4fc3f7", width=2.5)))
            fig_pnl_l.add_trace(go.Scatter(x=df_h["ts"], y=df_h["spread_acum"],
                                           name="① Spread  Σask−Σbid",
                                           line=dict(color="#66bb6a", width=2)))
            fig_pnl_l.add_trace(go.Scatter(x=df_h["ts"], y=df_h["inv_acum"],
                                           name="② Inventario  q×s",
                                           line=dict(color="#ffb74d", dash="dash", width=2)))
            fig_pnl_l.update_layout(**_LAYOUT,
                                    title="PnL: ① Spread + ② Inventario",
                                    yaxis=dict(title="USDC"), height=240)
            st.plotly_chart(fig_pnl_l, use_container_width=True, key="live_ch_pnl")

    if ss.live_fills_live:
        fd_all = pd.DataFrame(ss.live_fills_live)
        cols_show = [c for c in ["hora","lado","precio","usdc","trade_precio"] if c in fd_all.columns]
        st.caption(f"**Fills ({len(ss.live_fills_live)})**")
        st.dataframe(fd_all[cols_show].tail(15), use_container_width=True, hide_index=True)

    # ── Bot loop ────────────────────────────────────────────────────────
    if ss.live_bot_fase != "running":
        return

    # 1. Precio fresco
    p_new = eng.precio_live(token_yes)
    if p_new is not None:
        ss.live_precio = p_new
        ss.live_ts     = datetime.now(timezone.utc)
    p_poll = float(ss.live_precio or 0)
    if p_poll <= 0:
        st.warning("No se pudo obtener precio. Reintentando…")
        time.sleep(poll_secs); st.rerun(); return

    # Detectar precio estancado (API fallando durante mucho tiempo)
    if ss.live_ts is not None:
        age_secs = (datetime.now(timezone.utc) - ss.live_ts).total_seconds()
        if age_secs > 300:  # más de 5 minutos sin precio nuevo
            st.error(
                f"⚠️ Precio estancado: el último precio válido tiene "
                f"{age_secs/60:.0f} minutos ({ss.live_ts.strftime('%H:%M:%S UTC')}). "
                "La API de Polymarket no responde. Bot pausado automáticamente."
            )
            ss.live_bot_fase = "paused"
            st.rerun()
            return

    # Estimar kappa desde trades reales del CLOB (máx 1 vez cada 10 min)
    now_utc = datetime.now(timezone.utc)
    kappa_stale = (ss.live_kappa_ts is None or
                   (now_utc - ss.live_kappa_ts).total_seconds() > 600)
    if kappa_stale:
        kappa_est = eng.estimar_kappa_live(token_yes)
        ss.live_kappa    = kappa_est
        ss.live_kappa_ts = now_utc

    # 2. Cotizar con inventario actualizado
    ts_poll = datetime.now(timezone.utc)

    # 2.5. p_BS desde Yahoo Finance (usa datos diarios 30d; ~0.5–1s por ciclo)
    p_bs_val, p_bs_desc = eng.calcular_pbs_live(question, t_rest)
    if p_bs_val is not None:
        ss.live_pbs      = p_bs_val
        ss.live_pbs_desc = p_bs_desc

    cotiz2  = eng.cotizar_ahora(p_pm=p_poll, t_restante=t_rest,
                                q=ss.live_q, kappa=ss.live_kappa,
                                p_bs=ss.live_pbs, **params)

    # 3. Fills (paper trading por midpoint)
    # Usamos las cotizaciones del CICLO ANTERIOR para el check de fill:
    #   en t-1 publicamos bid_prev/ask_prev; en t comprobamos si el precio actual las cruza.
    # Si usáramos las cotizaciones del ciclo actual (calculadas con p_poll), el check
    # sería p_poll >= p_poll+δ/2 → siempre falso (bug estructural).
    if modo_exec == "Paper trading":
        prev_bid  = ss.live_prev_bid
        prev_ask  = ss.live_prev_ask
        bid_val   = cotiz2.get("bid")   # nuevas cotizaciones para el próximo ciclo
        ask_val   = cotiz2.get("ask")
        fill_lado = None

        if prev_ask is not None and p_poll >= prev_ask and ss.live_q > -eng.q_max:
            qty = eng.tam_orden
            ss.live_q    -= qty
            ss.live_cash += prev_ask * qty
            fill_lado = "SELL"
            ss.live_fills_live.append({
                "hora": ts_poll.strftime("%H:%M:%S"), "ts_dt": ts_poll,
                "lado": "SELL", "precio": prev_ask, "usdc": qty,
                "trade_precio": round(p_poll, 4),
            })
        elif prev_bid is not None and p_poll <= prev_bid and ss.live_q < eng.q_max:
            qty = eng.tam_orden
            ss.live_q    += qty
            ss.live_cash -= prev_bid * qty
            fill_lado = "BUY"
            ss.live_fills_live.append({
                "hora": ts_poll.strftime("%H:%M:%S"), "ts_dt": ts_poll,
                "lado": "BUY", "precio": prev_bid, "usdc": qty,
                "trade_precio": round(p_poll, 4),
            })

        # Guardar cotizaciones actuales para el check del próximo ciclo
        ss.live_prev_bid = bid_val
        ss.live_prev_ask = ask_val

        _pbs_str  = f"{ss.live_pbs:.4f}" if ss.live_pbs is not None else "—"
        fill_precio_str = f"{prev_ask:.4f}" if fill_lado == "SELL" else (f"{prev_bid:.4f}" if fill_lado == "BUY" else "")
        _fill_str = f"FILL {fill_lado} @ {fill_precio_str}" if fill_lado else "sin fill"
        st.caption(f"🤖 {_fill_str}  |  Mid={p_poll:.4f}  "
                   f"BID={bid_val or '—'}  ASK={ask_val or '—'}  |  p_BS={_pbs_str}")

    elif modo_exec == "Órdenes reales" and ss.api_key:
        # Bot real: cancela órdenes anteriores y publica nuevas cada ciclo.
        # Los fills se ejecutan en el CLOB de Polymarket automáticamente.
        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import OrderArgs
            client = ClobClient(host="https://clob.polymarket.com",
                                key=ss.api_key, chain_id=137)
            # Cancelar órdenes del ciclo anterior
            for oid in ss.live_open_orders.values():
                try: client.cancel_order(oid)
                except: pass
            new_orders = {}
            if cotiz2.get("bid"):
                o = client.create_order(OrderArgs(
                    price=cotiz2["bid"], size=eng.tam_orden,
                    side="BUY", token_id=token_yes))
                resp = client.post_order(o)
                new_orders["bid"] = resp.get("orderID", "")
            if cotiz2.get("ask"):
                o = client.create_order(OrderArgs(
                    price=cotiz2["ask"], size=eng.tam_orden,
                    side="SELL", token_id=token_yes))
                resp = client.post_order(o)
                new_orders["ask"] = resp.get("orderID", "")
            ss.live_open_orders = new_orders
            st.caption(f"Órdenes activas: BID={new_orders.get('bid','—')} | "
                       f"ASK={new_orders.get('ask','—')}")
        except Exception as e:
            st.error(f"Error CLOB: {e}")

    ss.live_last_poll_ts = ts_poll

    # 4. Snapshot
    q_u    = ss.live_q
    ca_u   = ss.live_cash
    s_p    = cotiz2.get("s", p_poll)
    pnl_t  = ca_u + q_u * p_poll
    inv_a  = q_u * s_p
    spr_a  = pnl_t - inv_a
    ss.live_history.append({
        "ts": ts_poll, "p_pm": p_poll,
        "bid": cotiz2.get("bid"), "ask": cotiz2.get("ask"),
        "q_usdc": q_u, "pnl_total": pnl_t,
        "spread_acum": spr_a, "inv_acum": inv_a,
    })
    if len(ss.live_history) > 500:
        ss.live_history = ss.live_history[-500:]

    # 5. Countdown y siguiente ciclo
    countdown = st.empty()
    for remaining in range(poll_secs, 0, -1):
        countdown.caption(f"🤖 Próxima actualización en {remaining}s…")
        time.sleep(1)
        if ss.live_bot_fase != "running":
            countdown.empty(); st.rerun(); return
    countdown.empty()
    st.rerun()


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

def main():
    params = sidebar()

    if ss.modo == "Histórico":
        if ss.fase == "setup":
            fase_setup_historico(params)
        else:
            fase_ejecucion()
    else:
        modo_live(params)


if __name__ == "__main__":
    main()
