"""
SCRIPT 07 — MOTOR DE TRADING (Trading Engine)
==============================================
Carga datos, re-simula con parámetros personalizados, conecta a Polymarket API.

Modos:
  'historico' : re-simula mercados del 80% dev usando trades reales
  'live'      : conecta a API Polymarket para mercados activos ahora mismo

Escalado de capital:
  Backtest de referencia usa C_PAPER_REF = 1.000 USDC.
  Todos los valores monetarios (q, pnl, fills) se escalan por capital/1000.
  Los precios (s, r, bid, ask) son adimensionales y NO se escalan.

Descomposición PnL:
  Spread income = Σ |fill_precio − s(t)| × fill_usdc   (exacto, por fill)
  Direccional   = PnL_total − Spread_income

Hipótesis: H-023 (capital/tamaños), H-025 (Score), H-004 (p_riesgo)
"""

import pandas as pd
import numpy as np
import os
import re
import requests

# ---------------------------------------------------------------------------
# CONSTANTES
# ---------------------------------------------------------------------------

C_PAPER_REF      = 1_000.0
F_MERCADO        = 0.10
F_ORDEN          = 0.01
TAM_MIN_SIM      = 0.01
TAM_MIN_LIVE     = 1.0
CAPITAL_DEFAULT  = 100.0

KAPPA_VENTANA_H  = 6
KAPPA_MIN_TRADES = 3
KAPPA_FALLBACK   = 1.0
T_MIN_ANIOS      = 1 / 8760
Q_MAX_REF        = 100.0
TAM_ORDEN_REF    = 10.0
T_CIERRE_H_DEF   = 48.0   # horas antes del vencimiento para cerrar inventario

_DIR             = os.path.dirname(__file__)
CARPETA_DATOS    = os.path.join(_DIR, "..", "datos")
CARPETA_COTIZ    = os.path.join(CARPETA_DATOS, "cotizaciones")
CARPETA_ORACLE   = os.path.join(CARPETA_DATOS, "oracle")
RUTA_RESUMEN_04  = os.path.join(CARPETA_DATOS, "04_modelo_resumen.csv")
RUTA_TRADES      = os.path.join(CARPETA_DATOS, "trades_raw.parquet")

POLYMARKET_CLOB  = "https://clob.polymarket.com"
POLYMARKET_GAMMA = "https://gamma-api.polymarket.com"
VOL_MIN_LIVE     = 10_000.0

CRYPTO_KEYWORDS  = frozenset({
    "btc", "bitcoin", "eth", "ethereum", "sol", "solana", "doge", "dogecoin",
    "xrp", "ripple", "bnb", "ada", "cardano", "avax", "avalanche", "matic",
    "polygon", "link", "chainlink", "ltc", "litecoin", "crypto", "bch",
    "bitcoin cash", "pepe", "shib", "shiba", "ton", "sui", "apt", "aptos",
})

# Mapa nombre→ticker Yahoo Finance para p_BS
_TICKER_MAP = [
    ("BITCOIN",   "BTC-USD"), ("BTC",       "BTC-USD"),
    ("ETHEREUM",  "ETH-USD"), ("ETH",       "ETH-USD"),
    ("SOLANA",    "SOL-USD"), ("SOL",       "SOL-USD"),
    ("DOGECOIN",  "DOGE-USD"),("DOGE",      "DOGE-USD"),
    ("RIPPLE",    "XRP-USD"), ("XRP",       "XRP-USD"),
    ("BNB",       "BNB-USD"),
    ("CARDANO",   "ADA-USD"), ("ADA",       "ADA-USD"),
    ("AVALANCHE", "AVAX-USD"),("AVAX",      "AVAX-USD"),
    ("POLYGON",   "MATIC-USD"),("MATIC",    "MATIC-USD"),
    ("CHAINLINK", "LINK-USD"),("LINK",      "LINK-USD"),
    ("LITECOIN",  "LTC-USD"), ("LTC",       "LTC-USD"),
    ("PEPE",      "PEPE-USD"),
    ("TON",       "TON11419-USD"),
    ("SUI",       "SUI20947-USD"),
    ("APTOS",     "APT21794-USD"),("APT",   "APT21794-USD"),
]


# ---------------------------------------------------------------------------
# CLASE PRINCIPAL
# ---------------------------------------------------------------------------

class TradingEngine:

    def __init__(self, capital_usdc: float = CAPITAL_DEFAULT, modo: str = "historico"):
        self.capital    = float(capital_usdc)
        self.modo       = modo
        self.escala     = self.capital / C_PAPER_REF
        self.q_max      = self.capital * F_MERCADO
        self.tam_orden  = max(self.capital * F_ORDEN, TAM_MIN_SIM)
        self.aviso_live = self.tam_orden < TAM_MIN_LIVE

    # ------------------------------------------------------------------
    # LISTADO DE MERCADOS HISTÓRICOS
    # ------------------------------------------------------------------

    def listar_mercados(self) -> pd.DataFrame:
        """Mercados del 80% dev con simulación completada."""
        if not os.path.exists(RUTA_RESUMEN_04):
            return pd.DataFrame()
        df = pd.read_csv(RUTA_RESUMEN_04)
        df = df[df["estado"] == "ok"].copy().reset_index(drop=True)
        df["pnl_final_scaled"] = df["pnl_final"] * self.escala
        return df

    # ------------------------------------------------------------------
    # CARGA DE TRADES (parquet global)
    # ------------------------------------------------------------------

    def cargar_trades_global(self) -> pd.DataFrame | None:
        """
        Carga trades_raw.parquet en memoria (~160 MB).
        Llamar una vez y pasar el resultado a simular_mercado_con_params.
        """
        if not os.path.exists(RUTA_TRADES):
            return None
        df = pd.read_parquet(RUTA_TRADES)
        df["market_id"] = df["market_id"].astype(str)
        df["dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        return df

    # ------------------------------------------------------------------
    # SIMULACIÓN COMPLETA CON PARÁMETROS PERSONALIZADOS
    # ------------------------------------------------------------------

    def simular_mercado_con_params(
        self,
        market_id: str,
        fichero: str,
        alpha: float = 0.00,
        gamma: float = 0.50,
        eta: float = 0.050,
        p_min: float = 0.005,
        delta_min: float = 0.02,
        t_cierre_h: float = T_CIERRE_H_DEF,
        df_trades_global: pd.DataFrame | None = None,
    ) -> pd.DataFrame | None:
        """
        Re-simula un mercado desde cero con parámetros personalizados.
        Usa el oracle CSV para precios y los trades reales para fills exactos.
        Devuelve DataFrame hora a hora con cotizaciones y fills reales.
        """
        ruta_oracle = os.path.join(CARPETA_ORACLE, fichero)
        if not os.path.exists(ruta_oracle):
            return None

        df_oracle = pd.read_csv(ruta_oracle, encoding="utf-8-sig")
        df_oracle["ts"] = pd.to_datetime(df_oracle["timestamp"], utc=True)
        df_oracle = df_oracle.sort_values("ts").reset_index(drop=True)

        col_t = next((c for c in df_oracle.columns if "restante" in c.lower()), None)
        if col_t is None:
            return None

        t_total = float(df_oracle[col_t].max())

        # Trades de este mercado
        if df_trades_global is not None:
            df_t = df_trades_global[
                df_trades_global["market_id"] == str(market_id)
            ].copy().sort_values("dt").reset_index(drop=True)
            tiene_trades = len(df_t) > 0
        else:
            df_t = pd.DataFrame()
            tiene_trades = False

        q    = 0.0
        cash = 0.0
        kappa = KAPPA_FALLBACK
        filas = []

        for _, hora in df_oracle.iterrows():
            ts_hora = hora["ts"]
            p_bs    = hora.get("precio_bs", np.nan)
            p_pm    = hora.get("precio_yes", np.nan)
            t_rest  = hora.get(col_t, np.nan)

            if pd.isna(t_rest) or pd.isna(p_pm) or t_rest < T_MIN_ANIOS:
                continue

            s = (alpha * float(p_bs) + (1 - alpha) * float(p_pm)
                 if not pd.isna(p_bs) else float(p_pm))
            if not pd.isna(p_bs):
                s = max(s, float(p_pm))
            s = float(np.clip(s, 1e-6, 1 - 1e-6))
            sigma2 = s * (1 - s)

            # Actualizar kappa desde ventana de 6 horas
            if tiene_trades:
                t0 = ts_hora - pd.Timedelta(hours=KAPPA_VENTANA_H)
                vent = df_t[(df_t["dt"] >= t0) & (df_t["dt"] < ts_hora)]
                if len(vent) >= KAPPA_MIN_TRADES:
                    kappa = len(vent) / KAPPA_VENTANA_H

            if sigma2 <= 0 or kappa <= 0:
                filas.append(self._fila_vacia(ts_hora, s, sigma2, t_rest, q, cash, kappa))
                continue

            bid, ask, r, delta = self._cotizar(s, sigma2, t_rest, q, kappa,
                                               gamma, eta, p_min, delta_min, t_total)

            # Cierre progresivo de inventario cerca del vencimiento:
            # solo cotizar el lado que REDUCE la posición abierta
            t_cierre_anios = t_cierre_h / 8760.0
            if t_rest < t_cierre_anios and q != 0:
                if q > 0:
                    bid = None   # largo: solo vender (ask), no comprar más
                else:
                    ask = None   # corto: solo comprar (bid), no vender más

            if bid is None and ask is None:
                filas.append(self._fila_vacia(ts_hora, s, sigma2, t_rest, q, cash, kappa,
                                              r=r, delta=delta))
                continue

            bid_act = bid is not None and q < self.q_max and s >= p_min
            ask_act = ask is not None and q > -self.q_max and s <= 1 - p_min

            fill_lado = fill_precio = fill_usdc = None

            if tiene_trades:
                ts_fin = ts_hora + pd.Timedelta(hours=1)
                trades_hora = df_t[(df_t["dt"] >= ts_hora) & (df_t["dt"] < ts_fin)]

                for _, trade in trades_hora.iterrows():
                    p_trade = float(trade["price"])
                    side    = str(trade.get("side", "")).upper()
                    es_sell = side in ("SELL", "")
                    es_buy  = side in ("BUY",  "")

                    if bid_act and p_trade <= bid and es_sell:
                        qty = min(self.tam_orden, self.q_max - q)
                        if qty > 0:
                            q    += qty;  cash -= bid * qty
                            fill_lado = "buy"; fill_precio = bid; fill_usdc = qty
                            bid, ask, r, delta = self._cotizar(
                                s, sigma2, t_rest, q, kappa, gamma, eta, p_min, delta_min,
                                t_total)
                            bid_act = bid is not None and q < self.q_max and s >= p_min
                            ask_act = ask is not None and q > -self.q_max and s <= 1 - p_min

                    elif ask_act and p_trade >= ask and es_buy:
                        qty = min(self.tam_orden, self.q_max + q)
                        if qty > 0:
                            q    -= qty;  cash += ask * qty
                            fill_lado = "sell"; fill_precio = ask; fill_usdc = qty
                            bid, ask, r, delta = self._cotizar(
                                s, sigma2, t_rest, q, kappa, gamma, eta, p_min, delta_min,
                                t_total)
                            bid_act = bid is not None and q < self.q_max and s >= p_min
                            ask_act = ask is not None and q > -self.q_max and s <= 1 - p_min

            filas.append({
                "timestamp":   ts_hora,
                "precio_yes":  float(p_pm),
                "s":           round(s, 6),
                "sigma2":      round(sigma2, 6),
                "t_restante":  round(float(t_rest), 6),
                "r":           round(float(r or s), 6),
                "delta":       round(float(delta or delta_min), 6),
                "bid":         round(bid, 6) if bid is not None else None,
                "ask":         round(ask, 6) if ask is not None else None,
                "kappa":       round(kappa, 4),
                "q":           round(q, 4),
                "fill_lado":   fill_lado,
                "fill_precio": round(fill_precio, 6) if fill_precio is not None else None,
                "fill_usdc":   round(fill_usdc, 4) if fill_usdc is not None else None,
                "pnl_mark":    round(cash + q * s, 4),
            })

        if not filas:
            return None

        df = pd.DataFrame(filas)
        df["q_scaled"]         = df["q"]            * self.escala
        df["pnl_mark_scaled"]  = df["pnl_mark"]     * self.escala
        df["fill_usdc_scaled"] = df["fill_usdc"].fillna(0) * self.escala

        df = self._descomponer_pnl(df, col_s="s")
        return df

    def _cotizar(self, s, sigma2, t_rest, q, kappa, gamma, eta, p_min, delta_min,
                 t_total=None):
        """Calcula r, delta, bid, ask con parámetros dados."""
        q_rel    = q / self.q_max
        p_riesgo = (1 - s) if q > 0 else (s if q < 0 else 0.0)
        _t_total = t_total if (t_total is not None and t_total > 0) else t_rest
        eta_eff  = eta / (1.0 + t_rest / _t_total)
        r_raw    = s - q_rel * gamma * sigma2 * t_rest - eta_eff * q_rel * p_riesgo

        kappa_year = kappa * 8760.0
        delta_raw  = gamma * sigma2 * t_rest + (2.0/gamma) * np.log(1 + gamma/kappa_year)
        delta      = max(delta_raw, delta_min)

        bid_raw = r_raw - delta / 2
        ask_raw = r_raw + delta / 2
        bid = None if bid_raw < p_min else max(p_min, min(1 - p_min, bid_raw))
        ask = None if ask_raw > 1 - p_min else max(p_min, min(1 - p_min, ask_raw))
        r   = float(np.clip(r_raw, p_min, 1 - p_min))
        return bid, ask, r, delta

    def _fila_vacia(self, ts, s, sigma2, t_rest, q, cash, kappa, r=None, delta=None):
        return {
            "timestamp": ts, "precio_yes": np.nan,
            "s": round(s, 6), "sigma2": round(sigma2, 6), "t_restante": round(t_rest, 6),
            "r": round(r, 6) if r is not None else None, "delta": round(delta, 6) if delta is not None else None,
            "bid": None, "ask": None, "kappa": round(kappa, 4),
            "q": round(q, 4), "fill_lado": None, "fill_precio": None,
            "fill_usdc": None, "pnl_mark": round(cash + q * s, 4),
        }

    def _descomponer_pnl(self, df: pd.DataFrame, col_s: str = "s") -> pd.DataFrame:
        """
        Descomposición por flujos de caja reales:

          cash_ops  = Σ(ask×qty para sells) − Σ(bid×qty para buys)   [efectivo capturado]
          inv_valor = q_scaled × s(t)                                  [valor inventario abierto]
          PnL_total = cash_ops + inv_valor                             [identidad exacta siempre]

        Al cierre del mercado (inventario→0): todo el PnL es cash_ops.
        No requiere FIFO ni matching: se deriva directamente de pnl_mark y q.

        Columnas añadidas:
          pnl_spread_acum : cash acumulado de operaciones (negativo mientras se acumula posición)
          pnl_inv_acum    : valor mark-to-market del inventario abierto
          pnl_dir_acum    : alias de pnl_inv_acum (inventario abierto = exposición direccional)
        """
        # cash_ops = pnl_mark_scaled − q_scaled × s(t)  [derivado exacto]
        df["pnl_inv_acum"]    = df["q_scaled"] * df[col_s].astype(float)
        df["pnl_spread_acum"] = df["pnl_mark_scaled"] - df["pnl_inv_acum"]
        df["pnl_dir_acum"]    = df["pnl_inv_acum"]   # exposición abierta = riesgo direccional
        return df

    # ------------------------------------------------------------------
    # COTIZACIÓN EN UN INSTANTE (para live)
    # ------------------------------------------------------------------

    def cotizar_ahora(
        self, p_pm: float, t_restante: float, q: float, kappa: float,
        alpha: float = 0.00, gamma: float = 0.50, eta: float = 0.050,
        p_min: float = 0.005, delta_min: float = 0.02,
        t_cierre_h: float = T_CIERRE_H_DEF,
        p_bs: float | None = None,
        t_total: float | None = None,
    ) -> dict:
        """Calcula cotizaciones para un instante del modo live.
        t_total: duracion total del mercado en anos. Si None, se usa t_restante (eta_eff=eta/2).
        """
        s = (alpha * p_bs + (1 - alpha) * p_pm if p_bs is not None else p_pm)
        # El oráculo BS solo puede SUBIR nuestra estimación de fair value, nunca bajarla
        # por debajo del precio de mercado: evita cotizar ambos lados por debajo del mid real.
        if p_bs is not None:
            s = max(s, p_pm)
        s = float(np.clip(s, 1e-6, 1 - 1e-6))
        sigma2 = s * (1 - s)
        if sigma2 <= 0 or kappa <= 0 or t_restante < T_MIN_ANIOS:
            return {"s": s, "r": None, "bid": None, "ask": None, "delta": None}
        bid, ask, r, delta = self._cotizar(s, sigma2, t_restante, q, kappa,
                                           gamma, eta, p_min, delta_min, t_total)
        # Cierre progresivo de inventario cerca del vencimiento
        t_cierre_anios = t_cierre_h / 8760.0
        if t_restante < t_cierre_anios and q != 0:
            if q > 0:
                bid = None
            else:
                ask = None
        return {"s": round(s, 4), "r": round(r, 4),
                "bid": round(bid, 4) if bid else None,
                "ask": round(ask, 4) if ask else None,
                "delta": round(delta, 4)}

    # ------------------------------------------------------------------
    # API POLYMARKET — mercados live
    # ------------------------------------------------------------------

    def obtener_mercados_live(self, max_paginas: int = 5) -> pd.DataFrame:
        """
        Obtiene mercados binarios activos de Polymarket usando la Gamma API.
        Gamma API devuelve volume, liquidity, precios actuales y token IDs correctos.
        Filtra: activos, no cerrados, enableOrderBook, outcomes=[Yes,No], vol > VOL_MIN_LIVE.
        """
        import json as _json
        mercados = []
        offset   = 0
        limit    = 100

        for _ in range(max_paginas):
            try:
                resp = requests.get(
                    f"{POLYMARKET_GAMMA}/markets",
                    params={
                        "limit":      limit,
                        "offset":     offset,
                        "active":     "true",
                        "closed":     "false",
                        "order":      "volume24hr",
                        "ascending":  "false",
                    },
                    timeout=12,
                )
                resp.raise_for_status()
                items = resp.json()
                if isinstance(items, dict):
                    items = items.get("data", items.get("markets", []))
            except Exception:
                break

            if not items:
                break

            for m in items:
                if not m.get("enableOrderBook", False):
                    continue
                if m.get("closed") or not m.get("active"):
                    continue

                # Solo mercados binarios YES/NO
                try:
                    outcomes = _json.loads(m.get("outcomes", "[]"))
                except Exception:
                    outcomes = []
                if sorted([o.upper() for o in outcomes]) != ["NO", "YES"]:
                    continue

                # Solo mercados cripto (necesario para calcular p_BS)
                # Usamos palabras completas para evitar falsos positivos
                # (ej: "ada" en "canada", "ton" en "questions", "sol" en "resolution")
                q_lower = m.get("question", "").lower()
                q_words = set(re.split(r"[^a-z0-9]+", q_lower))
                if not (q_words & CRYPTO_KEYWORDS):
                    continue

                # Token YES (índice 0)
                try:
                    token_ids = _json.loads(m.get("clobTokenIds", "[]"))
                    token_yes = token_ids[0] if token_ids else None
                except Exception:
                    token_yes = None
                if not token_yes:
                    continue

                # Precio actual del YES
                try:
                    prices = _json.loads(m.get("outcomePrices", "[]"))
                    precio_yes = float(prices[0]) if prices else None
                except Exception:
                    precio_yes = None

                try:
                    vol = float(m.get("volume24hr") or m.get("volume") or 0)
                except (ValueError, TypeError):
                    vol = 0.0
                if vol < VOL_MIN_LIVE:
                    continue

                mercados.append({
                    "condition_id": m.get("conditionId", ""),
                    "question":     m.get("question", ""),
                    "token_yes":    token_yes,
                    "precio_yes":   precio_yes,
                    "volume24hr":   vol,
                    "volume_total": float(m.get("volume") or 0),
                    "liquidity":    float(m.get("liquidity") or 0),
                    "end_date":     m.get("endDateIso", m.get("endDate", "")),
                })

            if len(items) < limit:
                break
            offset += limit

        if not mercados:
            return pd.DataFrame()
        df = pd.DataFrame(mercados)
        df = df.sort_values("volume24hr", ascending=False).reset_index(drop=True)
        return df

    def precio_live(self, token_id: str) -> float | None:
        """Precio YES actual: intenta midpoint, con fallback a last-trade-price."""
        # Intento 1: midpoint del order book (más estable)
        try:
            r = requests.get(
                f"{POLYMARKET_CLOB}/midpoint",
                params={"token_id": token_id}, timeout=5,
            )
            r.raise_for_status()
            val = r.json().get("mid")
            if val is not None:
                return float(val)
        except Exception:
            pass
        # Intento 2: último precio de trade (fallback)
        try:
            r = requests.get(
                f"{POLYMARKET_CLOB}/last-trade-price",
                params={"token_id": token_id}, timeout=5,
            )
            r.raise_for_status()
            val = r.json().get("price")
            if val is not None:
                return float(val)
        except Exception:
            pass
        return None

    def orderbook_live(self, token_id: str) -> tuple:
        """
        Retorna (best_bid, best_ask, mid) del order book real del CLOB.
          best_bid: máximo precio comprador en el book (lado bid)
          best_ask: mínimo precio vendedor en el book  (lado ask)
          mid     : (best_bid + best_ask) / 2
        Fallback a midpoint endpoint si /book falla.
        Retorna (None, None, None) si ambos fallan.

        Uso para fills:
          SELL fill si book_bid >= nuestro_ask  (comprador dispuesto a pagar nuestro precio)
          BUY  fill si book_ask <= nuestro_bid  (vendedor dispuesto a aceptar nuestro precio)
        """
        try:
            r = requests.get(
                f"{POLYMARKET_CLOB}/book",
                params={"token_id": token_id},
                timeout=5,
            )
            r.raise_for_status()
            data     = r.json()
            bids     = data.get("bids", [])
            asks     = data.get("asks", [])
            best_bid = max(float(b["price"]) for b in bids) if bids else None
            best_ask = min(float(a["price"]) for a in asks) if asks else None
            if best_bid is not None and best_ask is not None:
                mid = (best_bid + best_ask) / 2
            else:
                mid = best_bid if best_bid is not None else best_ask
            return best_bid, best_ask, mid
        except Exception:
            pass
        # Fallback: midpoint endpoint (sin best_bid/best_ask individuales)
        try:
            r = requests.get(
                f"{POLYMARKET_CLOB}/midpoint",
                params={"token_id": token_id}, timeout=5,
            )
            r.raise_for_status()
            val = r.json().get("mid")
            if val is not None:
                return None, None, float(val)
        except Exception:
            pass
        return None, None, None

    def trades_recientes_live(self, token_id: str,
                              since_dt, limit: int = 50) -> list:
        """
        Trades del CLOB ocurridos desde since_dt.
        No usa el parámetro `after` (requiere API key); en su lugar descarga
        los últimos `limit` trades sin autenticación y filtra por timestamp.
        Retorna lista de dicts {"price": float, "side": str}.
        """
        for key in ("asset_id", "token_id"):
            try:
                r = requests.get(
                    f"{POLYMARKET_CLOB}/trades",
                    params={key: token_id, "limit": limit},
                    timeout=4,
                )
                if r.status_code != 200:
                    continue
                body = r.json()
                data = body if isinstance(body, list) else body.get("data", [])
                if not data:
                    continue
                rows = []
                for t in data:
                    try:
                        ts_raw = (t.get("timestamp") or t.get("match_time")
                                  or t.get("created_at") or "")
                        ts = pd.to_datetime(ts_raw, utc=True)
                        if ts < pd.Timestamp(since_dt, tz="UTC"):
                            continue  # trade anterior a la ventana
                        rows.append({
                            "price": float(t.get("price") or t.get("outcome_price") or 0),
                            "side":  str(t.get("side") or "").upper(),
                        })
                    except Exception:
                        continue
                return rows  # puede ser lista vacía si no hay trades recientes
            except Exception:
                continue
        return []

    def trades_desde_live(self, token_id: str,
                          since_dt=None, limit: int = 200) -> tuple:
        """
        Trades del token YES desde `since_dt`.
        Prueba varios parámetros del CLOB hasta obtener datos.
        Devuelve (DataFrame con columnas timestamp/price/side, str diagnóstico).
        """
        import math
        after_str = str(math.floor(since_dt.timestamp())) if since_dt else None

        # Lista de combinaciones a probar (endpoint, params)
        intentos = [
            # 1. asset_id es el nombre canónico en el CLOB v2
            {"asset_id": token_id, "limit": limit},
            # 2. token_id alternativo
            {"token_id": token_id, "limit": limit},
            # 3. Sin filtro temporal si after falla
            {"asset_id": token_id, "limit": limit},
        ]
        if after_str:
            # Añadir after a los dos primeros intentos
            intentos[0] = {"asset_id": token_id, "limit": limit, "after": after_str}
            intentos[1] = {"token_id": token_id, "limit": limit, "after": after_str}

        last_status = ""
        for params in intentos:
            try:
                r = requests.get(f"{POLYMARKET_CLOB}/trades", params=params, timeout=8)
                last_status = f"HTTP {r.status_code} params={list(params.keys())}"
                if r.status_code != 200:
                    continue
                body = r.json()
                # El endpoint puede devolver lista directa o {"data": [...]}
                data = body if isinstance(body, list) else body.get("data", [])
                if not data:
                    last_status += " → 0 trades"
                    continue
                rows = []
                for t in data:
                    try:
                        price_raw = (t.get("price") or t.get("outcome_price")
                                     or t.get("trade_price") or 0)
                        side_raw  = str(t.get("side") or t.get("type") or "").upper()
                        ts_raw    = (t.get("timestamp") or t.get("match_time")
                                     or t.get("created_at") or "")
                        rows.append({
                            "timestamp": pd.to_datetime(ts_raw),
                            "price":     float(price_raw),
                            "side":      side_raw,
                        })
                    except Exception:
                        continue
                if rows:
                    df = pd.DataFrame(rows)
                    diag = f"OK: {len(df)} trades ({list(params.keys())[0]}={token_id[:12]}…)"
                    return df, diag
                last_status += f" → lista vacía después de parse ({len(data)} raw)"
            except Exception as ex:
                last_status = f"Exception: {ex}"
                continue

        return pd.DataFrame(), f"Sin datos: {last_status}"

    def estimar_kappa_live(self, token_id: str,
                           ventana_h: float = KAPPA_VENTANA_H) -> float:
        """Estima κ (trades/hora) contando trades reales del CLOB en la última ventana."""
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=ventana_h)
        df, _ = self.trades_desde_live(token_id, since_dt=since, limit=500)
        if df.empty or len(df) < KAPPA_MIN_TRADES:
            return KAPPA_FALLBACK
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            n_recent = int((df["timestamp"] >= since).sum())
        except Exception:
            n_recent = len(df)
        if n_recent < KAPPA_MIN_TRADES:
            return KAPPA_FALLBACK
        return float(n_recent) / ventana_h

    # ------------------------------------------------------------------
    # BLACK-SCHOLES DESDE YAHOO FINANCE (modo live)
    # ------------------------------------------------------------------

    def calcular_pbs_live(self, question: str, t_restante: float) -> tuple:
        """
        Calcula p_BS interpretando el texto de la pregunta del mercado.
        Descarga el precio actual y volatilidad histórica 30d desde Yahoo Finance.
        Retorna (p_bs: float | None, descripcion: str).
        p_bs=None si no se puede parsear la pregunta o faltan datos.
        """
        import re, math

        q_up = question.upper()
        yf_ticker = None
        for name, ticker in _TICKER_MAP:
            if name in q_up:
                yf_ticker = ticker
                break
        if yf_ticker is None:
            return None, "Criptomoneda no reconocida en la pregunta"

        # Precio strike K: busca "$150,000", "$150K", "$1.5M"
        K = None
        for hit in re.finditer(r'\$\s*([\d,]+(?:\.\d+)?)\s*([KkMm]?)', question):
            num = float(hit.group(1).replace(",", ""))
            suf = hit.group(2).upper()
            if suf == "K": num *= 1_000
            elif suf == "M": num *= 1_000_000
            K = num
            break
        if K is None or K <= 0:
            return None, "Sin precio objetivo ($X) en la pregunta"

        # Dirección: ¿YES = precio SUBE (call) o BAJA (put)?
        q_low = question.lower()
        is_put = any(kw in q_low for kw in
                     ["below", "under", "fall", "drop", "stay below", "not reach"])

        try:
            import yfinance as yf
            hist = yf.download(yf_ticker, period="35d", interval="1d",
                               auto_adjust=True, progress=False)
            if hist.empty or len(hist) < 5:
                return None, f"yfinance: sin datos para {yf_ticker}"
            close = hist["Close"].squeeze()
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            S = float(close.iloc[-1])
            rets = np.log(close / close.shift(1)).dropna()
            sigma = float(rets.std()) * math.sqrt(365)
        except Exception as ex:
            return None, f"yfinance error: {ex}"

        if S <= 0 or sigma <= 0 or t_restante <= 1e-6:
            return None, f"Datos inválidos: S={S:.0f} σ={sigma:.4f} T={t_restante:.6f}"

        # Black-Scholes d2 con r=0 (mercado de predicción, sin tipo libre de riesgo)
        try:
            d2 = (math.log(S / K) - 0.5 * sigma**2 * t_restante) / (
                sigma * math.sqrt(t_restante)
            )
            p_call = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
            p_bs   = float(np.clip(1 - p_call if is_put else p_call, 1e-4, 1 - 1e-4))
        except Exception as ex:
            return None, f"BS cálculo error: {ex}"

        sym   = yf_ticker.split("-")[0]
        desc  = (f"{sym} S={S:,.0f}  K={K:,.0f}  σ={sigma:.1%}  "
                 f"d2={d2:.3f}  → p_BS={p_bs:.4f}  ({'put' if is_put else 'call'})")
        return round(p_bs, 6), desc

    # ------------------------------------------------------------------
    # MÉTRICAS PORTFOLIO
    # ------------------------------------------------------------------

    def metricas_portfolio(self) -> dict:
        df   = self.listar_mercados()
        if df.empty:
            return {}
        pnls = df["pnl_final_scaled"].dropna()
        if len(pnls) == 0:
            return {}
        pnl_medio   = float(pnls.mean())
        n_tail      = max(1, int(np.ceil(len(pnls) * 0.10)))
        cvar_10     = float(np.sort(pnls.values)[:n_tail].mean())
        score       = pnl_medio + cvar_10
        calmar      = pnl_medio / abs(cvar_10) if abs(cvar_10) > 1e-6 else None
        return {
            "n_mercados":   int(len(pnls)),
            "pnl_medio":    round(pnl_medio,  4),
            "pnl_mediana":  round(float(pnls.median()), 4),
            "cvar_10":      round(cvar_10,    4),
            "score":        round(score,      4),
            "calmar":       round(calmar, 4)  if calmar else None,
            "pct_positivo": round(100.0 * (pnls > 0).sum() / len(pnls), 1),
            "fills_total":  int(df["n_fills"].sum()) if "n_fills" in df.columns else 0,
            "capital":      self.capital,
        }
