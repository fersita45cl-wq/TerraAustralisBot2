import os
import csv
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
import numpy as np


# ============================================================
# MOTOR MACD + MA50 — 8H
# BINANCE SPOT + BINANCE ALPHA
#
# ENTRADA LONG:
# 1. Cierre de vela 8H > SMA(50).
# 2. MACD cruza de abajo hacia arriba su Signal.
# 3. Se utilizan exclusivamente velas cerradas.
#
# MACD: EMA(12) - EMA(26)
# Signal: EMA(9) del MACD
# ============================================================

SPOT_URL = "https://data-api.binance.vision"
ALPHA_URL = "https://www.binance.com"

INTERVAL = "8h"
QUOTE_ASSET = "USDT"

FAST_PERIOD = 12
SLOW_PERIOD = 26
SIGNAL_PERIOD = 9
MA_PERIOD = 50

STATE_FILE = "macd_ma50_8h_state.json"
CSV_FILE = "macd_ma50_8h_signals.csv"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "MACD-MA50-8H/1.0"
})

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI",
    "USDP", "EUR", "GBP", "AEUR", "EURI"
}


# ============================================================
# HTTP
# ============================================================

def request_json(url, params=None, headers=None):

    for attempt in range(5):

        response = SESSION.get(
            url,
            params=params or {},
            headers=headers or {},
            timeout=35
        )

        if response.status_code in (418, 429):

            retry_after = response.headers.get(
                "Retry-After", "5"
            )

            try:
                wait = max(
                    int(float(retry_after)), 2
                )
            except (ValueError, TypeError):
                wait = 5 * (attempt + 1)

            print(
                f"Rate limit. Esperando {wait} segundos..."
            )

            time.sleep(wait)
            continue

        response.raise_for_status()

        return response.json()

    raise RuntimeError(
        f"Error HTTP después de 5 intentos: {url}"
    )


def spot_json(path, params=None):

    return request_json(
        SPOT_URL + path,
        params
    )


def alpha_json(path, params=None):

    payload = request_json(
        ALPHA_URL + path,
        params,
        {
            "Referer": "https://www.binance.com/",
            "clienttype": "web"
        }
    )

    if isinstance(payload, dict):

        if payload.get("success") is False:
            raise RuntimeError(
                f"Alpha API: {payload.get('message', payload)}"
            )

        code = payload.get("code")

        if code not in (
            None, "000000", 0, "0"
        ):
            raise RuntimeError(
                f"Alpha API código {code}: "
                f"{payload.get('message', '')}"
            )

        return payload.get("data", payload)

    return payload


# ============================================================
# UNIVERSO BINANCE SPOT
# ============================================================

def get_spot_symbols():

    info = spot_json(
        "/api/v3/exchangeInfo"
    )

    symbols = []

    for item in info.get("symbols", []):

        if (
            item.get("status") == "TRADING"
            and item.get("isSpotTradingAllowed", True)
            and item.get("quoteAsset") == QUOTE_ASSET
            and item.get("baseAsset") not in EXCLUDED_BASES
            and item.get("baseAsset") != QUOTE_ASSET
        ):

            symbols.append(item["symbol"])

    return sorted(set(symbols))


def get_spot_klines(symbol):

    return spot_json(
        "/api/v3/klines",
        {
            "symbol": symbol,
            "interval": INTERVAL,
            "limit": 250
        }
    )


# ============================================================
# UNIVERSO BINANCE ALPHA
# ============================================================

def get_alpha_symbols():

    info = alpha_json(
        "/bapi/defi/v1/public/alpha-trade/get-exchange-info"
    )

    if not isinstance(info, dict):
        raise RuntimeError(
            "Formato inesperado de exchangeInfo Alpha"
        )

    symbols = []

    for item in info.get("symbols", []):

        if (
            item.get("status") == "TRADING"
            and item.get("quoteAsset") == QUOTE_ASSET
        ):

            symbols.append(item["symbol"])

    return sorted(set(symbols))


def get_alpha_names():

    data = alpha_json(
        "/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    )

    if isinstance(data, dict):

        for key in (
            "list", "tokens", "tokenList", "data"
        ):

            if isinstance(data.get(key), list):
                data = data[key]
                break

    names = {}

    if isinstance(data, list):

        for token in data:

            if not isinstance(token, dict):
                continue

            alpha_id = str(
                token.get("alphaId", "")
            ).strip()

            ticker = str(
                token.get("symbol", "")
            ).strip()

            if alpha_id:

                names[alpha_id + "USDT"] = (
                    ticker or alpha_id
                )

    return names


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
# INDICADORES
# ============================================================

def calculate_ema(values, period):

    values = np.asarray(
        values,
        dtype=float
    )

    result = np.full(
        len(values),
        np.nan
    )

    if len(values) < period:
        return result

    # Inicialización mediante SMA.
    result[period - 1] = np.mean(
        values[:period]
    )

    alpha = 2.0 / (period + 1.0)

    for i in range(period, len(values)):

        result[i] = (
            alpha * values[i]
            + (1.0 - alpha) * result[i - 1]
        )

    return result


def calculate_sma(values, period):

    values = np.asarray(
        values,
        dtype=float
    )

    result = np.full(
        len(values),
        np.nan
    )

    if len(values) < period:
        return result

    for i in range(period - 1, len(values)):

        result[i] = np.mean(
            values[i - period + 1:i + 1]
        )

    return result


def calculate_macd(closes):

    closes = np.asarray(
        closes,
        dtype=float
    )

    ema_fast = calculate_ema(
        closes,
        FAST_PERIOD
    )

    ema_slow = calculate_ema(
        closes,
        SLOW_PERIOD
    )

    macd_line = ema_fast - ema_slow

    signal_line = np.full(
        len(closes),
        np.nan
    )

    valid_start = SLOW_PERIOD - 1

    macd_valid = macd_line[valid_start:]

    signal_valid = calculate_ema(
        macd_valid,
        SIGNAL_PERIOD
    )

    signal_line[valid_start:] = signal_valid

    histogram = macd_line - signal_line

    return (
        macd_line,
        signal_line,
        histogram
    )


# ============================================================
# NORMALIZAR Y FILTRAR VELAS CERRADAS
# ============================================================

def get_closed_candles(klines, now_ms):

    if not isinstance(klines, list):
        return []

    closed = []

    for candle in klines:

        try:

            if len(candle) < 7:
                continue

            close_time = int(candle[6])

            if close_time < now_ms:
                closed.append(candle)

        except (
            ValueError,
            TypeError,
            IndexError
        ):
            continue

    return closed


# ============================================================
# EVALUAR SEÑAL
# ============================================================

def analyze_symbol(
    symbol,
    klines,
    now_ms,
    market,
    ticker=None
):

    closed = get_closed_candles(
        klines,
        now_ms
    )

    minimum = SLOW_PERIOD + SIGNAL_PERIOD + MA_PERIOD + 5

    if len(closed) < minimum:
        return None

    closes = np.array(
        [float(k[4]) for k in closed],
        dtype=float
    )

    macd_line, signal_line, histogram = (
        calculate_macd(closes)
    )

    ma50 = calculate_sma(
        closes,
        MA_PERIOD
    )

    current = len(closes) - 1
    previous = current - 1

    values = [
        macd_line[current],
        signal_line[current],
        histogram[current],
        histogram[previous],
        ma50[current]
    ]

    if not all(
        np.isfinite(x) for x in values
    ):
        return None

    # Precio por encima de MA50.
    above_ma50 = (
        closes[current] > ma50[current]
    )

    # Cruce del histograma de negativo/cero a positivo.
    macd_turns_green = (
        histogram[previous] <= 0
        and histogram[current] > 0
    )

    if not (
        above_ma50
        and macd_turns_green
    ):
        return None

    close_time = int(
        closed[current][6]
    )

    return {
        "market": market,
        "symbol": symbol,
        "ticker": ticker or symbol,
        "price": float(closes[current]),
        "ma50": float(ma50[current]),
        "macd": float(macd_line[current]),
        "signal": float(signal_line[current]),
        "histogram": float(histogram[current]),
        "previous_histogram": float(
            histogram[previous]
        ),
        "candle_close_ms": close_time,
        "candle_close_utc": datetime.fromtimestamp(
            close_time / 1000,
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
    }


# ============================================================
# ESTADO
# ============================================================

def load_state():

    try:

        with open(
            STATE_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (
        FileNotFoundError,
        json.JSONDecodeError
    ):

        return {
            "last_candle_close_utc": None,
            "last_signals": {}
        }


def save_state(state):

    temp_file = STATE_FILE + ".tmp"

    with open(
        temp_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            state,
            file,
            indent=2,
            ensure_ascii=False
        )

    os.replace(
        temp_file,
        STATE_FILE
    )


# ============================================================
# ESCANEAR MERCADO
# ============================================================

def scan_market(
    symbols,
    fetch_klines,
    now_ms,
    market,
    errors,
    alpha_names=None
):

    signals = []

    total = len(symbols)

    for index, symbol in enumerate(
        symbols,
        start=1
    ):

        try:

            klines = fetch_klines(symbol)

            ticker = None

            if alpha_names is not None:
                ticker = alpha_names.get(
                    symbol,
                    symbol
                )

            signal = analyze_symbol(
                symbol,
                klines,
                now_ms,
                market,
                ticker
            )

            if signal:
                signals.append(signal)

        except Exception as exc:

            errors.append(
                f"{symbol}: {str(exc)[:150]}"
            )

        if index % 25 == 0:

            print(
                f"{market}: {index}/{total} analizados"
            )

        time.sleep(
            0.08 if market == "SPOT" else 0.12
        )

    return signals


# ============================================================
# FORMATO TELEGRAM
# ============================================================

def format_signal(signal, number):

    return (
        f"{number}. {signal['ticker']}\n"
        f"   Precio: {signal['price']:.10g}\n"
        f"   MA50: {signal['ma50']:.10g}\n"
        f"   MACD: {signal['macd']:.10g}\n"
        f"   Signal: {signal['signal']:.10g}\n"
        f"   Histograma: +{signal['histogram']:.10g}\n"
        f"   Cierre: {signal['candle_close_utc']}"
    )


def build_message(
    candle_key,
    spot_signals,
    alpha_signals
):

    lines = [
        "🚀 MOTOR MACD + MA50 — 8H",
        f"Cierre de vela: {candle_key}",
        "",
        "CONDICIONES:",
        "• Precio de cierre > MA50",
        "• MACD cruza de rojo a verde",
        "• Vela 8H cerrada",
        "",
        "━━━━━━━━━━━━━━━━━━",
        "BINANCE SPOT",
        f"Señales LONG: {len(spot_signals)}",
        ""
    ]

    if spot_signals:

        for i, signal in enumerate(
            spot_signals,
            start=1
        ):

            lines.append(
                format_signal(signal, i)
            )
            lines.append("")

    else:

        lines.append(
            "No se detectaron señales nuevas."
        )

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "BINANCE ALPHA",
        f"Señales LONG: {len(alpha_signals)}",
        ""
    ])

    if alpha_signals:

        for i, signal in enumerate(
            alpha_signals,
            start=1
        ):

            lines.append(
                format_signal(signal, i)
            )
            lines.append("")

    else:

        lines.append(
            "No se detectaron señales nuevas."
        )

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):

    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:

        raise RuntimeError(
            "Faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID"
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

        response = SESSION.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk
            },
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):

            raise RuntimeError(
                f"Error Telegram: {result}"
            )


# ============================================================
# HISTÓRICO CSV
# ============================================================

CSV_FIELDS = [
    "candle_close_utc",
    "market",
    "symbol",
    "ticker",
    "price",
    "ma50",
    "macd",
    "signal",
    "histogram"
]


def append_signals_csv(signals):

    exists = Path(CSV_FILE).exists()

    with open(
        CSV_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        if not exists:
            writer.writeheader()

        for signal in signals:

            writer.writerow({
                "candle_close_utc": signal[
                    "candle_close_utc"
                ],
                "market": signal["market"],
                "symbol": signal["symbol"],
                "ticker": signal["ticker"],
                "price": signal["price"],
                "ma50": signal["ma50"],
                "macd": signal["macd"],
                "signal": signal["signal"],
                "histogram": signal["histogram"]
            })


# ============================================================
# IDENTIFICAR ÚLTIMA VELA 8H CERRADA
# ============================================================

def get_reference_candle(now_ms):

    candles = spot_json(
        "/api/v3/klines",
        {
            "symbol": "BTCUSDT",
            "interval": INTERVAL,
            "limit": 3
        }
    )

    closed = get_closed_candles(
        candles,
        now_ms
    )

    if not closed:

        raise RuntimeError(
            "No se encontró una vela 8H cerrada"
        )

    close_time = int(
        closed[-1][6]
    )

    return datetime.fromtimestamp(
        close_time / 1000,
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M UTC")


# ============================================================
# MAIN
# ============================================================

def main():

    now_ms = int(
        datetime.now(timezone.utc).timestamp() * 1000
    )

    state = load_state()

    candle_key = get_reference_candle(
        now_ms
    )

    if state.get(
        "last_candle_close_utc"
    ) == candle_key:

        print(
            f"La vela {candle_key} ya fue procesada."
        )

        return

    print(
        f"Procesando vela 8H: {candle_key}"
    )

    # --------------------------------------------------------
    # BINANCE SPOT
    # --------------------------------------------------------

    print("Obteniendo pares Binance Spot...")

    spot_symbols = get_spot_symbols()

    print(
        f"Pares Spot encontrados: {len(spot_symbols)}"
    )

    spot_errors = []

    spot_signals = scan_market(
        spot_symbols,
        get_spot_klines,
        now_ms,
        "SPOT",
        spot_errors
    )

    # --------------------------------------------------------
    # BINANCE ALPHA
    # --------------------------------------------------------

    print("Obteniendo catálogo Binance Alpha...")

    alpha_names = get_alpha_names()

    alpha_symbols = get_alpha_symbols()

    print(
        f"Pares Alpha encontrados: {len(alpha_symbols)}"
    )

    alpha_errors = []

    alpha_signals = scan_market(
        alpha_symbols,
        get_alpha_klines,
        now_ms,
        "ALPHA",
        alpha_errors,
        alpha_names
    )

    # --------------------------------------------------------
    # ELIMINAR DUPLICADOS POR VELA Y PAR
    # --------------------------------------------------------

    last_signals = state.get(
        "last_signals", {}
    )

    all_signals = []

    for signal in (
        spot_signals + alpha_signals
    ):

        key = (
            signal["market"]
            + ":"
            + signal["symbol"]
        )

        if (
            last_signals.get(key)
            == signal["candle_close_utc"]
        ):
            continue

        all_signals.append(signal)

    spot_signals = [
        x for x in all_signals
        if x["market"] == "SPOT"
    ]

    alpha_signals = [
        x for x in all_signals
        if x["market"] == "ALPHA"
    ]

    # --------------------------------------------------------
    # SI NO HAY SEÑALES, GUARDAR VELA PROCESADA
    # --------------------------------------------------------

    if not all_signals:

        print(
            "No hay nuevas señales LONG."
        )

        state["last_candle_close_utc"] = candle_key

        save_state(state)

        return

    # --------------------------------------------------------
    # ENVIAR TELEGRAM
    # --------------------------------------------------------

    message = build_message(
        candle_key,
        spot_signals,
        alpha_signals
    )

    send_telegram(message)

    # --------------------------------------------------------
    # GUARDAR CSV Y ESTADO TRAS ENVÍO EXITOSO
    # --------------------------------------------------------

    append_signals_csv(
        all_signals
    )

    for signal in all_signals:

        key = (
            signal["market"]
            + ":"
            + signal["symbol"]
        )

        last_signals[key] = (
            signal["candle_close_utc"]
        )

    state["last_signals"] = last_signals
    state["last_candle_close_utc"] = candle_key

    state["spot_symbols_scanned"] = len(
        spot_symbols
    )

    state["alpha_symbols_scanned"] = len(
        alpha_symbols
    )

    state["spot_errors"] = len(
        spot_errors
    )

    state["alpha_errors"] = len(
        alpha_errors
    )

    save_state(state)

    print(
        "Motor finalizado. "
        f"Señales Spot: {len(spot_signals)}. "
        f"Señales Alpha: {len(alpha_signals)}. "
        f"Errores Spot: {len(spot_errors)}. "
        f"Errores Alpha: {len(alpha_errors)}."
    )


if __name__ == "__main__":
    main()
