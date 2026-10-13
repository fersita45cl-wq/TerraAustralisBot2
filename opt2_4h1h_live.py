import os
import json
import csv
import time
from datetime import datetime, timezone

import requests
import numpy as np

# ------------------------------- CONFIG -------------------------------
QUOTE_ASSET        = "USDT"
RSI_PERIOD         = 14
EMA_PERIOD         = 33
EMA_THRESHOLD      = 60.0
WEEKLY_RSI_FILTER  = 50.0
EXIT_RSI_4H        = 50.0
EXIT_RSI_1H        = 50.0

MARGIN_C1          = 3.0
COOLDOWN_HOURS_C2  = 24.0

START_CAPITAL      = 1000.0
FRACTION           = 0.05
FEE_PCT            = 0.05

DAILY_LIMIT        = 500
WEEKLY_LIMIT       = 200
FOURH_LIMIT        = 260
ONEH_LIMIT         = 260
REQUEST_SLEEP      = 0.12

BASE_URL      = "https://data-api.binance.vision"
EXCHANGE_INFO = "/api/v3/exchangeInfo"
KLINES        = "/api/v3/klines"

EXCLUDE_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP",
    "EUR", "GBP", "AEUR", "EURI"
}

TG_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT  = os.environ.get("TELEGRAM_CHAT_ID", "")


def _get(url, params):
    r = requests.get(url, params=params, timeout=30)
    if r.status_code in (429, 418):
        retry = int(r.headers.get("Retry-After", 5))
        time.sleep(max(retry, 1))
        r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def get_symbols():
    out = []
    data = _get(f"{BASE_URL}{EXCHANGE_INFO}", {})
    for s in data["symbols"]:
        if s["status"] != "TRADING" or s["quoteAsset"] != QUOTE_ASSET:
            continue
        base = s["baseAsset"]
        if base in EXCLUDE_BASES:
            continue
        if not s.get("isSpotTradingAllowed", False):
            continue
        if base.endswith("UP") or base.endswith("DOWN"):
            continue
        if "BULL" in base or "BEAR" in base:
            continue
        out.append(s["symbol"])
    return sorted(out)


def get_klines(symbol, interval, limit):
    return _get(
        f"{BASE_URL}{KLINES}",
        {"symbol": symbol, "interval": interval, "limit": limit}
    )


def arrays_from(klines, drop_last=True):
    if drop_last and klines:
        klines = klines[:-1]
    ot = np.array([int(x[0]) for x in klines], dtype=np.int64)
    cl = np.array([float(x[4]) for x in klines], dtype=float)
    return ot, cl


def wilder_rsi_series(closes, period=14):
    n = len(closes)
    rsi = np.full(n, np.nan)
    if n < period + 1:
        return rsi

    d = np.diff(closes)
    g = np.where(d > 0, d, 0.0)
    l = np.where(d < 0, -d, 0.0)

    ag = g[:period].mean()
    al = l[:period].mean()

    rsi[period] = (
        100.0 if al == 0
        else 100.0 - 100.0 / (1.0 + ag / al)
    )

    for i in range(period, len(d)):
        ag = (ag * (period - 1) + g[i]) / period
        al = (al * (period - 1) + l[i]) / period
        rsi[i + 1] = (
            100.0 if al == 0
            else 100.0 - 100.0 / (1.0 + ag / al)
        )
    return rsi


def ema_of_series(values, period):
    out = np.full(len(values), np.nan)
    alpha = 2.0 / (period + 1)
    prev = None

    for i, v in enumerate(values):
        if np.isnan(v):
            continue
        if prev is None:
            prev = v
        else:
            prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev

    return out


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def send_telegram(text):
    if not TG_TOKEN or not TG_CHAT:
        print("[aviso] faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID; solo imprimo.")
        print(text)
        return False

    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"

    chunks = []
    buf = ""
    for line in text.split("\n"):
        if len(buf) + len(line) + 1 > 3500:
            if buf.strip():
                chunks.append(buf)
            buf = ""
        buf += line + "\n"
    if buf.strip():
        chunks.append(buf)

    ok = True
    for ch in chunks:
        try:
            r = requests.post(
                url,
                data={"chat_id": TG_CHAT, "text": ch},
                timeout=30
            )
            r.raise_for_status()
        except Exception as e:
            ok = False
            print(f"[aviso] error Telegram: {e}")
    return ok


def load_state(filename):
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(filename, state):
    tmp = filename + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, filename)


def append_log(filename, row):
    fields = [
        "variante", "symbol", "pierna", "es_reingreso",
        "entry_date", "entry_price", "exit_date", "exit_price",
        "net_pct", "dias"
    ]
    is_new = not os.path.exists(filename)
    with open(filename, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            w.writeheader()
        w.writerow(row)


def crossed_up(prev_diff, curr_diff):
    return (
        not np.isnan(prev_diff)
        and not np.isnan(curr_diff)
        and prev_diff <= 0
        and curr_diff > 0
    )


def equity_of(st):
    total = st["cash"]
    for p in st["positions"].values():
        entry = p["entry_px"]
        last = p.get("last_px", entry)
        if entry > 0:
            total += p["cost"] * (last / entry)
    return total


def update_risk_stats(st):
    equity = equity_of(st)
    st["peak_equity"] = max(float(st.get("peak_equity", START_CAPITAL)), equity)
    if st["peak_equity"] > 0:
        dd = (st["peak_equity"] - equity) / st["peak_equity"] * 100.0
    else:
        dd = 0.0
    ret = (equity / START_CAPITAL - 1.0) * 100.0
    return equity, ret, dd


def safe_hours_since(iso_ts, now):
    try:
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (now - dt).total_seconds() / 3600.0
    except Exception:
        return 0.0

# ================================================================
# OPCION 2: ENTRADA 4H / SALIDA 1H, SIN REINGRESO
# ================================================================

STATE_FILE = "opt2_4h1h_state.json"
LOG_FILE   = "opt2_4h1h_trades_log.csv"
NAME       = "Opcion 2 (4H/1H, sin reingreso)"


def main():
    state = load_state(STATE_FILE)
    first_run = not state.get("initialized", False)

    now = datetime.now(timezone.utc)
    hoy = now.strftime("%Y-%m-%d")

    cash = float(state.get("cash", START_CAPITAL))
    positions = state.get("positions", {})
    above = state.get("above", {})
    last_entry_candle = state.get("last_entry_candle", {})
    start_date = state.get("start_date", hoy)
    peak_equity = float(state.get("peak_equity", START_CAPITAL))
    last_summary_date = state.get("last_summary_date")

    opened = []
    realized = []
    skipped = 0

    # ============================================================
    # 1) ENTRADAS: solo con nuevas velas 4H cerradas
    # ============================================================
    symbols = get_symbols()
    print(f"{NAME} | {len(symbols)} pares | primera corrida: {first_run}")

    min_4h = RSI_PERIOD + EMA_PERIOD + 5

    for i, sym in enumerate(symbols, 1):
        try:
            ot4, cl4 = arrays_from(
                get_klines(sym, "4h", FOURH_LIMIT),
                drop_last=True
            )
            if len(cl4) < min_4h:
                continue

            rsi4 = wilder_rsi_series(cl4, RSI_PERIOD)
            ema_rsi4 = ema_of_series(rsi4, EMA_PERIOD)

            if np.isnan(ema_rsi4[-1]):
                continue

            candle_ts = int(ot4[-1])
            curr_above = bool(ema_rsi4[-1] > EMA_THRESHOLD)
            prev_above = above.get(sym)

            fresh_cross = (
                not first_run
                and prev_above is not None
                and (not bool(prev_above))
                and curr_above
                and last_entry_candle.get(sym) != candle_ts
            )

            wcl = arrays_from(
                get_klines(sym, "1w", WEEKLY_LIMIT),
                drop_last=True
            )[1]

            weekly_ok = False
            wrsi = np.nan
            if len(wcl) >= RSI_PERIOD + 1:
                wrsi = wilder_rsi_series(wcl, RSI_PERIOD)[-1]
                weekly_ok = bool(
                    not np.isnan(wrsi) and wrsi > WEEKLY_RSI_FILTER
                )

            if fresh_cross:
                # Marcamos la vela aunque no pueda abrir por falta de efectivo,
                # para no repetir indefinidamente la misma señal.
                last_entry_candle[sym] = candle_ts

                if weekly_ok and sym not in positions:
                    px = float(cl4[-1])

                    equity_now = cash + sum(
                        p["cost"] * (
                            p.get("last_px", p["entry_px"]) / p["entry_px"]
                        )
                        for p in positions.values()
                    )
                    amount = FRACTION * equity_now

                    if cash >= amount and amount > 0:
                        cash -= amount
                        positions[sym] = {
                            "entry_date": hoy,
                            "entry_px": px,
                            "cost": amount,
                            "last_px": px,
                            "entry_candle": candle_ts
                        }
                        opened.append((sym, px, wrsi))
                    else:
                        skipped += 1

            above[sym] = curr_above

        except Exception as e:
            print(f"  [aviso entrada] {sym}: {e}")

        time.sleep(REQUEST_SLEEP)
        if i % 50 == 0:
            print(f"  ...{i}/{len(symbols)}")

    # ============================================================
    # 2) SALIDAS: RSI 1H < 50
    # ============================================================
    print(f"  posiciones abiertas a revisar en 1H: {len(positions)}")

    for sym in list(positions.keys()):
        try:
            cl1 = arrays_from(
                get_klines(sym, "1h", ONEH_LIMIT),
                drop_last=True
            )[1]

            if len(cl1) < RSI_PERIOD + 5:
                continue

            rsi1 = wilder_rsi_series(cl1, RSI_PERIOD)
            px = float(cl1[-1])
            positions[sym]["last_px"] = px

            if not np.isnan(rsi1[-1]) and rsi1[-1] < EXIT_RSI_1H:
                p = positions.pop(sym)
                net = (px / p["entry_px"] - 1.0) - 2 * FEE_PCT / 100.0
                cash += p["cost"] * (1.0 + net)

                dias = (
                    datetime.strptime(hoy, "%Y-%m-%d")
                    - datetime.strptime(p["entry_date"], "%Y-%m-%d")
                ).days

                append_log(LOG_FILE, {
                    "variante": "O2",
                    "symbol": sym,
                    "pierna": 1,
                    "es_reingreso": False,
                    "entry_date": p["entry_date"],
                    "entry_price": p["entry_px"],
                    "exit_date": hoy,
                    "exit_price": px,
                    "net_pct": round(net * 100.0, 2),
                    "dias": dias
                })

                realized.append((sym, net * 100.0, p["entry_date"]))

        except Exception as e:
            print(f"  [aviso salida] {sym}: {e}")

        time.sleep(REQUEST_SLEEP)

    state = {
        "initialized": True,
        "start_date": start_date,
        "cash": cash,
        "positions": positions,
        "above": above,
        "last_entry_candle": last_entry_candle,
        "peak_equity": peak_equity,
        "last_summary_date": last_summary_date
    }

    equity, ret, dd = update_risk_stats(state)

    lines = []
    if opened or realized or skipped:
        lines.append(f"📕 {NAME} — novedades ({hoy} {now.strftime('%H:%M')} UTC)")
        for sym, px, wr in opened:
            lines.append(
                f"  🟢 entrada {sym} @ {px:g} (RSI 1W {wr:.0f})"
            )
        for sym, pnl, edt in realized:
            lines.append(
                f"  🔴 salida {sym} P/L {pnl:+.1f}% (desde {edt})"
            )
        if skipped:
            lines.append(f"  ⚠ {skipped} señal(es) sin efectivo libre")

    if last_summary_date != hoy:
        lines.append("" if lines else "")
        lines.append(f"📊 Resumen {NAME} ({hoy})")
        lines.append(f"Capital: ${equity:,.0f} ({ret:+.1f}% desde {start_date})")
        lines.append(
            f"Efectivo: ${cash:,.0f} | {len(positions)} posiciones | "
            f"DD actual {dd:.0f}%"
        )
        state["last_summary_date"] = hoy

    save_state(STATE_FILE, state)

    if lines:
        send_telegram("\n".join(lines))

    print(
        f"Listo. equity=${equity:,.0f} cash=${cash:,.0f} "
        f"pos={len(positions)} entradas={len(opened)} "
        f"salidas={len(realized)}"
    )


if __name__ == "__main__":
    main()
