"""
SCRIPT 12 — BOT DE PAPER TRADING AUTÓNOMO (sin Streamlit)
==========================================================
Ejecuta el loop de market making sin depender del navegador.
Se puede dejar corriendo en una terminal durante horas sin riesgo de desconexión.

Uso rápido:
    cd C:\\Users\\nico\\Desktop\\TFM
    python 03_Desarrollo/codigo/12_bot_standalone.py --list
    python 03_Desarrollo/codigo/12_bot_standalone.py --market 0 --hours 10

Con token específico:
    python 03_Desarrollo/codigo/12_bot_standalone.py \\
        --token <token_id> \\
        --end-date "2026-08-01T00:00:00Z" \\
        --question "Will BTC exceed $150,000?" \\
        --hours 10 --poll 30

Archivos de salida (en directorio de trabajo):
    bot_fills.csv    — fill por fill
    bot_history.csv  — snapshot de cada ciclo
"""

import sys
import os

# Forzar UTF-8 en stdout/stderr para compatibilidad con Windows (consola cp1252)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import time
import signal
import argparse
import csv
import importlib.util
from datetime import datetime, timezone

import pandas as pd

# ── Importar TradingEngine desde 07_trading_engine.py ────────────────────
_DIR  = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location(
    "trading_engine", os.path.join(_DIR, "07_trading_engine.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TradingEngine = _mod.TradingEngine

# ── Parámetros calibrados (grid definitivo α=0) ───────────────────────────
PARAMS_CALIB = dict(
    alpha=0.00, gamma=0.50, eta=0.030,
    p_min=0.005, delta_min=0.02, t_cierre_h=12.0,
)

KAPPA_UPDATE_SECS = 600  # actualizar kappa cada 10 min
STALE_PRICE_SECS  = 300  # precio estancado: >5 min → warning


# ── Señal Ctrl+C: terminar limpiamente ───────────────────────────────────
_shutdown = False

def _handler(sig, frame):
    global _shutdown
    print("\n[BOT] Ctrl+C recibido — terminando al final del ciclo actual…")
    _shutdown = True

signal.signal(signal.SIGINT, _handler)
signal.signal(signal.SIGTERM, _handler)


# ── Helpers ───────────────────────────────────────────────────────────────

_T_FALLBACK_H = 24.0  # horas por defecto si end_date no está disponible

def _t_rest_anios(end_date_str: str) -> float:
    """Convierte fecha ISO en tiempo restante en años. Fallback: 24h si falta la fecha."""
    if end_date_str:
        try:
            end_dt = pd.to_datetime(end_date_str, utc=True)
            secs = (end_dt - pd.Timestamp.now(tz="UTC")).total_seconds()
            t = max(0.0, secs / (365.25 * 24 * 3600))
            if t > 0:
                return t
        except Exception:
            pass
    return _T_FALLBACK_H / 8760.0


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _write_fill(writer, fill: dict):
    writer.writerow(fill)


def _write_snapshot(writer, snap: dict):
    writer.writerow(snap)


# ── Listado de mercados ───────────────────────────────────────────────────

def _hours_remaining(end_date_str: str) -> float:
    """Horas restantes hasta vencimiento. -1 si no hay fecha."""
    if not end_date_str:
        return -1.0
    try:
        end_dt = pd.to_datetime(end_date_str, utc=True)
        secs = (end_dt - pd.Timestamp.now(tz="UTC")).total_seconds()
        return max(0.0, secs / 3600)
    except Exception:
        return -1.0


def cmd_list(min_hours: float = 0.0):
    print("Cargando mercados activos de Polymarket…")
    eng = TradingEngine(modo="live")
    df = eng.obtener_mercados_live()
    if df.empty:
        print("No se pudieron obtener mercados. Comprueba la conexión.")
        return
    print(f"\n{'#':>3}  {'Vol24h':>10}  {'YES':>6}  {'Resta':>7}  Pregunta")
    print("-" * 90)
    shown = 0
    for i, row in df.iterrows():
        h_rest = _hours_remaining(str(row.get("end_date", "")))
        if min_hours > 0 and h_rest >= 0 and h_rest < min_hours:
            continue
        q    = str(row.get("question", ""))[:55]
        vol  = row.get("volume24hr", 0)
        yes  = float(row.get("precio_yes") or 0)
        rest = f"{h_rest:.0f}h" if h_rest >= 0 else "?"
        print(f"{i:>3}  {vol:>10,.0f}  {yes:>6.3f}  {rest:>7}  {q}")
        shown += 1
    print(f"\nTotal mostrados: {shown}. Usa --market N para ejecutar el número N.")


# ── Loop principal ─────────────────────────────────────────────────────────

def run_bot(
    token_id: str,
    end_date_str: str,
    question: str,
    hours: float,
    poll_secs: int,
    capital: float,
    fills_csv: str,
    history_csv: str,
    t_cierre_h: float = 12.0,
):
    global _shutdown

    eng = TradingEngine(capital_usdc=capital, modo="live")

    # Sobreescribir t_cierre_h en los params operativos
    params_bot = {**PARAMS_CALIB, "t_cierre_h": t_cierre_h}

    # Estado del bot
    q        = 0.0         # inventario YES (USDC)
    cash     = 0.0         # cash neto acumulado
    prev_bid = None
    prev_ask = None
    kappa    = 1.0         # trades/hora (default fallback)
    kappa_ts = None
    p_bs     = None

    end_utc     = datetime.now(timezone.utc)
    run_secs    = hours * 3600
    price_ts    = None     # cuándo obtuvimos el último precio válido
    cycle       = 0
    fills_total = 0

    print(f"\n{'='*60}")
    print(f"BOT PAPER TRADING — El Oráculo Algorítmico")
    print(f"Token   : {token_id[:20]}…")
    print(f"Pregunta: {question[:60]}")
    print(f"Horas   : {hours}  |  Poll: {poll_secs}s  |  Capital: {capital} USDC")
    t_rest_init = _t_rest_anios(end_date_str)
    print(f"Params  : gamma={params_bot['gamma']} eta={params_bot['eta']} "
          f"delta_min={params_bot['delta_min']} alpha={params_bot['alpha']}")
    print(f"T cierre: {t_cierre_h}h (sin bid/ask cuando queden menos de {t_cierre_h}h)")
    print(f"T rest  : {t_rest_init*8760:.1f}h  ({end_date_str or 'sin fecha → fallback 24h'})")
    print(f"Fills → {fills_csv}")
    print(f"History → {history_csv}")
    print(f"{'='*60}\n")
    print("Pulsa Ctrl+C para detener limpiamente.\n")

    # Abrir CSVs de salida
    fills_fh   = open(fills_csv,   "a", newline="", encoding="utf-8")
    history_fh = open(history_csv, "a", newline="", encoding="utf-8")

    fill_fields    = ["ts", "cycle", "lado", "precio", "qty", "p_market", "q_post", "cash_post"]
    history_fields = ["ts", "cycle", "p_pm", "bid", "ask", "r", "kappa", "q", "cash", "pnl_mark"]

    fill_writer    = csv.DictWriter(fills_fh,   fieldnames=fill_fields,   extrasaction="ignore")
    history_writer = csv.DictWriter(history_fh, fieldnames=history_fields, extrasaction="ignore")

    # Escribir cabeceras solo si el fichero estaba vacío
    if os.path.getsize(fills_csv) == 0 if os.path.exists(fills_csv) else True:
        fill_writer.writeheader()
    if os.path.getsize(history_csv) == 0 if os.path.exists(history_csv) else True:
        history_writer.writeheader()

    t_start = time.monotonic()
    p_poll  = 0.0  # último precio válido; 0 antes del primer ciclo exitoso

    try:
        while not _shutdown:
            elapsed = time.monotonic() - t_start
            if elapsed >= run_secs:
                print(f"\n[BOT] Tiempo límite alcanzado ({hours}h). Terminando.")
                break

            cycle += 1
            now_utc = datetime.now(timezone.utc)

            # ── 1. Precio actual ──────────────────────────────────────────
            p_new = None
            for attempt in range(3):
                try:
                    p_new = eng.precio_live(token_id)
                    if p_new is not None:
                        break
                except Exception as ex:
                    print(f"  [W] precio_live intento {attempt+1}: {ex}")
                if attempt < 2:
                    time.sleep(2)

            if p_new is not None:
                p_poll   = float(p_new)
                price_ts = now_utc
            elif price_ts is not None:
                # mantener último p_poll (ya inicializado)
                age_secs = (now_utc - price_ts).total_seconds()
                if age_secs > STALE_PRICE_SECS:
                    print(f"  [W] Precio estancado {age_secs/60:.0f} min. API caída. "
                          f"Esperando {poll_secs}s…")
                    time.sleep(poll_secs)
                    continue
            else:
                print(f"  [W] Sin precio en ciclo {cycle}. Reintentando en {poll_secs}s…")
                time.sleep(poll_secs)
                continue

            # ── 2. Kappa (cada 10 min) ────────────────────────────────────
            kappa_stale = (kappa_ts is None or
                           (now_utc - kappa_ts).total_seconds() > KAPPA_UPDATE_SECS)
            if kappa_stale:
                try:
                    kappa_new = eng.estimar_kappa_live(token_id)
                    kappa     = kappa_new
                    kappa_ts  = now_utc
                    print(f"  [κ] kappa actualizado: {kappa:.2f} trades/h")
                except Exception as ex:
                    print(f"  [W] estimar_kappa_live: {ex}")

            # ── 3. p_BS (Black-Scholes, solo mercados cripto) ─────────────
            # t_rest se recalcula en cada ciclo para que vaya decreciendo
            t_rest = _t_rest_anios(end_date_str)
            if question:
                try:
                    p_bs_new, desc = eng.calcular_pbs_live(question, t_rest)
                    if p_bs_new is not None:
                        p_bs = p_bs_new
                except Exception as ex:
                    print(f"  [W] calcular_pbs_live: {ex}")

            # ── 4. Cotizar ────────────────────────────────────────────────
            try:
                cotiz = eng.cotizar_ahora(
                    p_pm=p_poll, t_restante=t_rest, q=q,
                    kappa=kappa, p_bs=p_bs, **params_bot,
                )
            except Exception as ex:
                print(f"  [E] cotizar_ahora: {ex}")
                time.sleep(poll_secs)
                continue

            bid_val = cotiz.get("bid")
            ask_val = cotiz.get("ask")
            r_val   = cotiz.get("r")

            # ── 5. Fills (lógica idéntica al dashboard) ───────────────────
            fill_lado = None
            qty = eng.tam_orden

            if prev_ask is not None and p_poll >= prev_ask and q > -eng.q_max:
                q    -= qty
                cash += prev_ask * qty
                fill_lado = "SELL"
                fills_total += 1
                fill_writer.writerow({
                    "ts": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "cycle": cycle, "lado": "SELL",
                    "precio": round(prev_ask, 4), "qty": round(qty, 4),
                    "p_market": round(p_poll, 4),
                    "q_post": round(q, 4), "cash_post": round(cash, 4),
                })
                fills_fh.flush()
            elif prev_bid is not None and p_poll <= prev_bid and q < eng.q_max:
                q    += qty
                cash -= prev_bid * qty
                fill_lado = "BUY"
                fills_total += 1
                fill_writer.writerow({
                    "ts": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "cycle": cycle, "lado": "BUY",
                    "precio": round(prev_bid, 4), "qty": round(qty, 4),
                    "p_market": round(p_poll, 4),
                    "q_post": round(q, 4), "cash_post": round(cash, 4),
                })
                fills_fh.flush()

            # Guardar cotizaciones actuales para el check del próximo ciclo
            prev_bid = bid_val
            prev_ask = ask_val

            # ── 6. Snapshot histórico ─────────────────────────────────────
            pnl_mark = round(cash + q * p_poll, 4)
            history_writer.writerow({
                "ts":      now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cycle":   cycle,
                "p_pm":    round(p_poll, 4),
                "bid":     round(bid_val, 4) if bid_val else "",
                "ask":     round(ask_val, 4) if ask_val else "",
                "r":       round(r_val, 4) if r_val else "",
                "kappa":   round(kappa, 3),
                "q":       round(q, 4),
                "cash":    round(cash, 4),
                "pnl_mark": pnl_mark,
            })
            history_fh.flush()

            # ── 7. Consola ────────────────────────────────────────────────
            fill_str = f"FILL {fill_lado}" if fill_lado else "sin fill"
            bid_str  = f"{bid_val:.4f}" if bid_val else "None"
            ask_str  = f"{ask_val:.4f}" if ask_val else "None"
            remain_h = (run_secs - elapsed) / 3600
            print(
                f"[{_now_str()}] ciclo={cycle:4d}  mid={p_poll:.4f}  "
                f"BID={bid_str}  ASK={ask_str}  "
                f"q={q:+.2f}  PnL={pnl_mark:+.2f}  "
                f"fills={fills_total}  resta={remain_h:.1f}h  {fill_str}"
            )

            # ── 8. Esperar al próximo ciclo ───────────────────────────────
            for _ in range(poll_secs):
                if _shutdown:
                    break
                time.sleep(1)

    finally:
        fills_fh.close()
        history_fh.close()

    # Resumen final
    pnl_final = round(cash + q * (p_poll if cycle > 0 else 0), 4)
    print(f"\n{'='*60}")
    print(f"SESIÓN TERMINADA  —  {cycle} ciclos  |  {fills_total} fills")
    print(f"Inventario final : {q:+.4f} YES-USDC")
    print(f"Cash neto        : {cash:+.4f} USDC")
    print(f"PnL mark-to-mkt  : {pnl_final:+.4f} USDC")
    print(f"Resultados en    : {fills_csv}  |  {history_csv}")
    print("=" * 60)


# ── Punto de entrada ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bot de paper trading autónomo — El Oráculo Algorítmico"
    )
    parser.add_argument("--list", action="store_true",
                        help="Lista mercados disponibles y sale")
    parser.add_argument("--market", type=int, default=None, metavar="N",
                        help="Usa el mercado número N de la lista (--list)")
    parser.add_argument("--token",    type=str, default=None,
                        help="Token ID del YES (alternativa a --market)")
    parser.add_argument("--end-date", type=str, default=None, dest="end_date",
                        help="Fecha de vencimiento ISO, ej: '2026-08-01T00:00:00Z'")
    parser.add_argument("--question", type=str, default="",
                        help="Texto de la pregunta (para p_BS; solo mercados cripto)")
    parser.add_argument("--hours",   type=float, default=10.0,
                        help="Horas de ejecución (default: 10)")
    parser.add_argument("--poll",    type=int,   default=30,
                        help="Segundos entre ciclos (default: 30)")
    parser.add_argument("--capital", type=float, default=100.0,
                        help="Capital en USDC (default: 100)")
    parser.add_argument("--t-cierre",  type=float, default=12.0, dest="t_cierre",
                        help="Horas antes del vencimiento para dejar de cotizar (default: 12)")
    parser.add_argument("--min-hours", type=float, default=0.0, dest="min_hours",
                        help="Filtro --list: mostrar solo mercados con >N horas restantes")
    parser.add_argument("--fills-csv",   type=str, default="bot_fills.csv",
                        dest="fills_csv")
    parser.add_argument("--history-csv", type=str, default="bot_history.csv",
                        dest="history_csv")
    args = parser.parse_args()

    if args.list:
        cmd_list(min_hours=args.min_hours)
        return

    # Resolver token / end_date desde --market N si no se dio --token
    if args.token is None:
        if args.market is None:
            parser.error("Especifica --token <id> o --market N (usa --list para ver opciones)")
        print(f"Cargando mercados para seleccionar #{args.market}…")
        eng = TradingEngine(modo="live")
        df  = eng.obtener_mercados_live()
        if df.empty or args.market >= len(df):
            print(f"Error: no hay mercado #{args.market}. Usa --list para ver disponibles.")
            sys.exit(1)
        row          = df.iloc[args.market]
        token_id     = row["token_yes"]
        end_date_str = row.get("end_date", "")
        question     = args.question or str(row.get("question", ""))
    else:
        token_id     = args.token
        end_date_str = args.end_date or ""
        question     = args.question

    if not end_date_str:
        print("Aviso: --end-date no especificado. t_rest=0 → sin skew de inventario.")

    run_bot(
        token_id     = token_id,
        end_date_str = end_date_str,
        question     = question,
        hours        = args.hours,
        poll_secs    = args.poll,
        capital      = args.capital,
        fills_csv    = args.fills_csv,
        history_csv  = args.history_csv,
        t_cierre_h   = args.t_cierre,
    )


if __name__ == "__main__":
    main()
