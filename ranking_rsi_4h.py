
import os, json, csv, time
from datetime import datetime, timezone
from pathlib import Path
import requests
import numpy as np

# Ranking independiente Binance Spot + Binance Alpha en 4H
# RSI(14) de 4H y EMA(33) aplicada al RSI; filtro EMA > 50.

BASE_URL = "https://data-api.binance.vision"
ALPHA_BASE_URL = "https://www.binance.com"
INTERVAL = "4h"
RSI_PERIOD, EMA_PERIOD, THRESHOLD = 14, 33, 50.0

STATE_FILE = "ranking_rsi_4h_state.json"
LOG_FILE = "ranking_rsi_4h.csv"
ALPHA_LOG_FILE = "ranking_alpha_4h.csv"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "RSI-4H-Ranking/1.0"})

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI",
    "USDP", "EUR", "GBP", "AEUR", "EURI"
}


def request_json(url, params=None, headers=None):
    for attempt in range(5):
        r = SESSION.get(
            url,
            params=params or {},
            headers=headers or {},
            timeout=35
        )

        if r.status_code in (418, 429):
            try:
                wait = max(
                    int(float(r.headers.get("Retry-After", "5"))),
                    2
                )
            except (ValueError, TypeError):
                wait = 5 * (attempt + 1)

            time.sleep(wait)
            continue

        r.raise_for_status()
        return r.json()

    raise RuntimeError(
        f"Request sin respuesta tras reintentos: {url}"
    )


def spot_json(path, params=None):
    return request_json(BASE_URL + path, params)


def alpha_json(path, params=None):
    payload = request_json(
        ALPHA_BASE_URL + path,
        params,
        {
            "Referer": "https://www.binance.com/",
            "clienttype": "web"
        }
    )

    if isinstance(payload, dict):
        if (
            payload.get("success") is False
            or payload.get("code") not in (
                None, "000000", 0, "0"
            )
        ):
            raise RuntimeError(
                f"Alpha API: {payload.get('message', payload)}"
            )

        return payload.get("data", payload)

    return payload


# ============================================================
# BINANCE SPOT
# ============================================================

def get_spot_symbols():
    info = spot_json("/api/v3/exchangeInfo")

    return sorted({
        x["symbol"]
        for x in info.get("symbols", [])
        if (
            x.get("status") == "TRADING"
            and x.get("isSpotTradingAllowed", True)
            and x.get("quoteAsset") == "USDT"
            and x.get("baseAsset") not in EXCLUDED_BASES
            and x.get("baseAsset") != "USDT"
        )
    })


# ============================================================
# BINANCE ALPHA
# ============================================================

def get_alpha_symbols():
    info = alpha_json(
        "/bapi/defi/v1/public/alpha-trade/get-exchange-info"
    )

    if not isinstance(info, dict):
        return []

    return sorted({
        x["symbol"]
        for x in info.get("symbols", [])
        if (
            x.get("status") == "TRADING"
            and x.get("quoteAsset") == "USDT"
        )
    })


def get_alpha_names():
    data = alpha_json(
        "/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    )

    if isinstance(data, dict):
        for k in ("list", "tokens", "tokenList", "data"):
            if isinstance(data.get(k), list):
                data = data[k]
                break

    names = {}

    if isinstance(data, list):
        for t in data:
            if not isinstance(t, dict):
                continue

            aid = str(t.get("alphaId", "")).strip()
            ticker = str(t.get("symbol", "")).strip()
            name = str(t.get("name", "")).strip()

            if aid:
                names[aid + "USDT"] = (
                    ticker or name or aid
                )

    return names


# ============================================================
# VELAS 4H
# ============================================================

def get_spot_klines(symbol):
    return spot_json(
        "/api/v3/klines",
        {
            "symbol": symbol,
            "interval": INTERVAL,
            "limit": 250
        }
    )


def get_alpha_klines(symbol):
    return alpha_json(
        "/bapi/defi/v1/public/alpha-trade/klines",
        {
            "symbol": symbol,
            "interval": INTERVAL,
            "limit": 250
        }
    )


# ============================================================
# RSI(14) WILDER
# ============================================================

def rsi_wilder(closes, period=14):
    closes = np.asarray(closes, dtype=float)

    if len(closes) <= period:
        return np.array([])

    delta = np.diff(closes)

    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    ag = float(np.mean(gains[:period]))
    al = float(np.mean(losses[:period]))

    out = [np.nan] * period

    def calc(g, l):
        if l == 0:
            return 100.0 if g > 0 else 50.0

        if g == 0:
            return 0.0

        return 100.0 - 100.0 / (1.0 + g / l)

    out.append(calc(ag, al))

    for i in range(period, len(gains)):
        ag = (
            (period - 1) * ag + gains[i]
        ) / period

        al = (
            (period - 1) * al + losses[i]
        ) / period

        out.append(calc(ag, al))

    return np.asarray(out, dtype=float)


# ============================================================
# EMA(33) SOBRE RSI
# ============================================================

def ema(values, period=33):
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)

    valid = np.flatnonzero(np.isfinite(values))

    if len(valid) < period:
        return out

    first = valid[0]
    seed_end = first + period

    if (
        seed_end > len(values)
        or not np.all(
            np.isfinite(values[first:seed_end])
        )
    ):
        return out

    out[seed_end - 1] = float(
        np.mean(values[first:seed_end])
    )

    alpha = 2.0 / (period + 1.0)

    for i in range(seed_end, len(values)):
        if np.isfinite(values[i]):
            out[i] = (
                alpha * values[i]
                + (1 - alpha) * out[i - 1]
            )

    return out


# ============================================================
# ANALISIS DE CADA PAR
# ============================================================

def analyze(klines, symbol, now_ms):
    if not isinstance(klines, list):
        return None

    # Excluir la vela 4H que todavía está abierta.
    closed = [
        k for k in klines
        if len(k) > 6 and int(k[6]) < now_ms
    ]

    if len(closed) < RSI_PERIOD + EMA_PERIOD + 5:
        return None

    closes = [float(k[4]) for k in closed]

    r = rsi_wilder(closes, RSI_PERIOD)
    e = ema(r, EMA_PERIOD)

    if (
        not len(r)
        or not np.isfinite(r[-1])
        or not np.isfinite(e[-1])
    ):
        return None

    return {
        "symbol": symbol,
        "ema33_rsi14_4h": float(e[-1]),
        "rsi14_4h": float(r[-1]),
        "candle_close_ms": int(closed[-1][6])
    }


# ============================================================
# ESCANEO Y RANKING
# ============================================================

def scan(symbols, fetch, now_ms, errors, names=None):
    rows = []

    for i, symbol in enumerate(symbols, 1):
        try:
            row = analyze(
                fetch(symbol),
                symbol,
                now_ms
            )

            if row and row["ema33_rsi14_4h"] > THRESHOLD:

                if names is not None:
                    row["ticker"] = names.get(
                        symbol,
                        symbol
                    )

                rows.append(row)

        except Exception as ex:
            errors.append(
                f"{symbol}: {str(ex)[:120]}"
            )

        if i % 25 == 0:
            print(
                f"Analizados {i}/{len(symbols)}"
            )

        time.sleep(
            0.08 if fetch == get_spot_klines else 0.12
        )

    rows.sort(
        key=lambda x: x["ema33_rsi14_4h"],
        reverse=True
    )

    return rows


# ============================================================
# FORMATO TELEGRAM
# ============================================================

def fmt(title, subtitle, rows, errors, alpha=False):
    lines = [
        title,
        subtitle,
        "Filtro: EMA(33) del RSI(14) 4H > 50",
        "Orden: EMA33 RSI de mayor a menor",
        f"Activos que cumplen: {len(rows)}",
        "",
        "N°  PAR/ACTIVO       EMA33 RSI   RSI14"
    ]

    for rank, row in enumerate(rows, 1):
        label = (
            row.get("ticker", row["symbol"])
            if alpha
            else row["symbol"]
        )

        label = str(label)[:16]

        lines.append(
            f"{rank:>3} {label:<16} "
            f"{row['ema33_rsi14_4h']:>8.2f} "
            f"{row['rsi14_4h']:>8.2f}"
        )

    if not rows:
        lines.append(
            "Ningún activo cumple la condición."
        )

    if errors:
        lines.extend([
            "",
            f"Consultas con error: {len(errors)}"
        ] + errors[:5])

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        raise RuntimeError(
            "Faltan secretos Telegram"
        )

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_TOKEN}/sendMessage"
    )

    chunks = []
    current = ""

    for line in message.splitlines():
        candidate = (
            current + ("\n" if current else "") + line
        )

        if len(candidate) > 3800 and current:
            chunks.append(current)
            current = line
        else:
            current = candidate

    if current:
        chunks.append(current)

    for chunk in chunks:
        r = SESSION.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk
            },
            timeout=25
        )

        r.raise_for_status()

        result = r.json()

        if not result.get("ok"):
            raise RuntimeError(
                f"Telegram: {result}"
            )


# ============================================================
# ESTADO
# ============================================================

def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)

    except (OSError, ValueError):
        return {}


def save_state(state):
    tmp = STATE_FILE + ".tmp"

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            state,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(tmp, STATE_FILE)


# ============================================================
# HISTORICOS CSV
# ============================================================

def append_csv(filename, rows, candle_key):
    fields = [
        "candle_close_utc",
        "rank",
        "symbol",
        "ema33_rsi14_4h",
        "rsi14_4h"
    ]

    exists = Path(filename).exists()

    with open(
        filename,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=fields
        )

        if not exists:
            w.writeheader()

        for rank, row in enumerate(rows, 1):
            w.writerow({
                "candle_close_utc": candle_key,
                "rank": rank,
                "symbol": row["symbol"],
                "ema33_rsi14_4h": round(
                    row["ema33_rsi14_4h"], 4
                ),
                "rsi14_4h": round(
                    row["rsi14_4h"], 4
                )
            })


# ============================================================
# PROCESO PRINCIPAL
# ============================================================

def main():
    now_ms = int(
        datetime.now(timezone.utc).timestamp() * 1000
    )

    # Identificar la última vela 4H cerrada.
    probe = spot_json(
        "/api/v3/klines",
        {
            "symbol": "BTCUSDT",
            "interval": INTERVAL,
            "limit": 3
        }
    )

    closed_probe = [
        k for k in probe
        if int(k[6]) < now_ms
    ]

    if not closed_probe:
        raise RuntimeError(
            "No se encontró una vela 4H cerrada"
        )

    candle_key = datetime.fromtimestamp(
        int(closed_probe[-1][6]) / 1000,
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M UTC")

    state = load_state()

    if state.get("last_candle_close_utc") == candle_key:
        print(
            f"Ranking para {candle_key} ya enviado."
        )
        return

    # --------------------------------------------------------
    # BINANCE SPOT
    # --------------------------------------------------------

    print("Escaneando Binance Spot 4H...")

    spot_symbols = get_spot_symbols()
    spot_errors = []

    spot_rows = scan(
        spot_symbols,
        get_spot_klines,
        now_ms,
        spot_errors
    )

    # --------------------------------------------------------
    # BINANCE ALPHA
    # --------------------------------------------------------

    print("Consultando catálogo Binance Alpha...")

    alpha_names = get_alpha_names()

    print("Escaneando Binance Alpha 4H...")

    alpha_symbols = get_alpha_symbols()
    alpha_errors = []

    alpha_rows = scan(
        alpha_symbols,
        get_alpha_klines,
        now_ms,
        alpha_errors,
        alpha_names
    )

    # --------------------------------------------------------
    # MENSAJE
    # --------------------------------------------------------

    message = "\n\n".join([
        f"Cierre de vela 4H: {candle_key}",

        fmt(
            "RANKING 4H — BINANCE SPOT",
            "Pares cotizados en USDT",
            spot_rows,
            spot_errors
        ),

        fmt(
            "RANKING 4H — BINANCE ALPHA",
            "Ticker Alpha cotizado en USDT",
            alpha_rows,
            alpha_errors,
            alpha=True
        )
    ])

    # --------------------------------------------------------
    # ENVIAR
    # --------------------------------------------------------

    send_telegram(message)

    # --------------------------------------------------------
    # GUARDAR HISTORICOS
    # --------------------------------------------------------

    append_csv(
        LOG_FILE,
        spot_rows,
        candle_key
    )

    append_csv(
        ALPHA_LOG_FILE,
        alpha_rows,
        candle_key
    )

    # --------------------------------------------------------
    # GUARDAR ESTADO
    # --------------------------------------------------------

    state.update({
        "last_candle_close_utc": candle_key,
        "spot_symbols_scanned": len(spot_symbols),
        "spot_errors": len(spot_errors),
        "alpha_symbols_scanned": len(alpha_symbols),
        "alpha_errors": len(alpha_errors)
    })

    save_state(state)

    print(
        f"Ranking 4H enviado: "
        f"Spot {len(spot_rows)}, "
        f"Alpha {len(alpha_rows)}"
    )


if __name__ == "__main__":
    main()
