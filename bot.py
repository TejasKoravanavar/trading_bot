"""
╔══════════════════════════════════════════════════════════════════════╗
║  ADAPTIVE MOMENTUM ENGINE  v2.0                                     ║
║  EMA Ribbon + RSI Pullback · ADX Filter · VWAP Confirmation        ║
║  Binance USDT-M Futures  ·  5m Execution  ·  15m Trend Frame       ║
║                                                                      ║
║  Stack: FastAPI · aiohttp · pandas · ta                              ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import hashlib
import hmac
import json
import logging
import math
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlencode

import aiohttp
import motor.motor_asyncio
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange
import uvicorn

import os
from dotenv import load_dotenv

# Load secret variables from .env file
load_dotenv()

# ═════════════════════════════════════════════════════════════════════
#  § 1  ·  CONFIGURATION
# ═════════════════════════════════════════════════════════════════════

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")
BINANCE_API_KEY    = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")
MONGO_URI          = os.getenv("MONGO_URI", "")

BINANCE_FAPI       = "https://testnet.binancefuture.com"
TG_API             = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

WATCHLIST           = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LINKUSDT"]
LEVERAGE            = 3
RISK_PCT            = 0.01        # 1 % wallet risk per setup
SCAN_INTERVAL_SEC   = 15          # seconds between scans
POS_CHECK_SEC       = 5           # seconds between position checks

# ── Indicator parameters ──────────────────────────────────────────────
EMA_F, EMA_M, EMA_S = 8, 21, 50            # ribbon periods
ADX_LEN             = 14
ADX_GATE            = 25                     # minimum ADX for entry
RSI_LEN             = 14
RSI_L_LO, RSI_L_HI  = 38, 48               # long pullback band
RSI_S_LO, RSI_S_HI  = 52, 62               # short pullback band
ATR_LEN             = 14
SL_MULT             = 1.5                    # stop-loss  = 1.5 × ATR
TP_MULT             = 3.75                   # take-profit = 3.75 × ATR  (1 : 2.5 R:R)
MAX_CONSEC_LOSS     = 3                      # circuit breaker threshold

# ── Exchange precision maps ───────────────────────────────────────────
QTY_PREC  = {"BTCUSDT": 3, "ETHUSDT": 3, "SOLUSDT": 1, "LINKUSDT": 1}
PX_PREC   = {"BTCUSDT": 1, "ETHUSDT": 2, "SOLUSDT": 2, "LINKUSDT": 3}

# ═════════════════════════════════════════════════════════════════════
#  § 2  ·  RUNTIME STATE
# ═════════════════════════════════════════════════════════════════════

class EngineState:
    """Mutable singleton holding all runtime data."""
    def __init__(self):
        self.running: bool          = False
        self.session: Optional[aiohttp.ClientSession] = None
        self.db_client = None
        self.db = None
        self.candles_5m: Dict[str, pd.DataFrame]  = {}
        self.candles_15m: Dict[str, pd.DataFrame] = {}
        self.open_positions: Dict[str, dict]      = {}   # symbol -> trade record
        self.trade_log: deque                      = deque(maxlen=50)
        self.consec_losses: int     = 0
        self.circuit_break: bool    = False
        self.balance: float         = 0.0
        self.unrealized_pnl: float  = 0.0
        self.tg_offset: int         = 0
        self.last_signals: Dict[str, str] = {}   # symbol -> last signal for dedup

S = EngineState()

# ═════════════════════════════════════════════════════════════════════
#  § 3  ·  LOGGING
# ═════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("engine")

# ═════════════════════════════════════════════════════════════════════
#  § 4  ·  UTILITY HELPERS
# ═════════════════════════════════════════════════════════════════════

def truncate(value: float, decimals: int) -> float:
    """Floor-truncate a float to *decimals* places (no rounding up)."""
    factor = 10 ** decimals
    return math.floor(value * factor) / factor


def round_price(price: float, symbol: str) -> float:
    """Round a price to the exchange's tick size."""
    return round(price, PX_PREC.get(symbol, 2))


def ts_ms() -> int:
    """Current UTC timestamp in milliseconds."""
    return int(time.time() * 1000)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def today_start_ms() -> int:
    """Millisecond timestamp for 00:00 UTC today."""
    now = utc_now()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)

# ═════════════════════════════════════════════════════════════════════
#  § 5  ·  BINANCE FUTURES API LAYER
# ═════════════════════════════════════════════════════════════════════

def _sign(params: dict) -> dict:
    """Append timestamp + HMAC-SHA256 signature to request params."""
    params["timestamp"] = ts_ms()
    query = urlencode(params)
    sig = hmac.new(
        BINANCE_API_SECRET.encode(), query.encode(), hashlib.sha256
    ).hexdigest()
    params["signature"] = sig
    return params


async def _request(
    method: str,
    path: str,
    params: Optional[dict] = None,
    signed: bool = False,
) -> Optional[dict]:
    """Send a request to Binance FAPI and return parsed JSON."""
    params = params or {}
    if signed:
        params = _sign(params)
    url = f"{BINANCE_FAPI}{path}"
    headers = {"X-MBX-APIKEY": BINANCE_API_KEY}
    try:
        async with S.session.request(method, url, params=params, headers=headers) as r:
            data = await r.json()
            if isinstance(data, dict) and "code" in data and data["code"] != 200:
                log.warning("Binance API error %s: %s", path, data)
            return data
    except Exception as exc:
        log.error("HTTP %s %s failed: %s", method, path, exc)
        return None


async def fetch_klines(
    symbol: str, interval: str, limit: int = 100
) -> Optional[pd.DataFrame]:
    """Fetch historical klines and return a clean DataFrame."""
    data = await _request(
        "GET", "/fapi/v1/klines",
        {"symbol": symbol, "interval": interval, "limit": limit},
    )
    if not data or not isinstance(data, list):
        return None
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(data, columns=cols)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    return df


async def get_balance() -> float:
    """Return total USDT wallet balance from futures account."""
    data = await _request("GET", "/fapi/v2/account", signed=True)
    if not data:
        return S.balance  # fallback to cached
    try:
        for asset in data.get("assets", []):
            if asset["asset"] == "USDT":
                S.balance = float(asset["walletBalance"])
                return S.balance
    except Exception:
        pass
    return S.balance


async def get_all_positions() -> List[dict]:
    """Return non-zero position risk entries."""
    data = await _request("GET", "/fapi/v2/positionRisk", signed=True)
    if not data or not isinstance(data, list):
        return []
    return [
        p for p in data
        if float(p.get("positionAmt", 0)) != 0
    ]


async def get_open_orders(symbol: str) -> List[dict]:
    """Fetch all open orders for a specific symbol."""
    data = await _request("GET", "/fapi/v1/openOrders", {"symbol": symbol}, signed=True)
    if isinstance(data, list):
        return data
    return []


async def set_leverage(symbol: str, lev: int) -> bool:
    resp = await _request(
        "POST", "/fapi/v1/leverage",
        {"symbol": symbol, "leverage": lev}, signed=True,
    )
    ok = resp is not None and "leverage" in (resp or {})
    log.info("Leverage %s → %dx  %s", symbol, lev, "✓" if ok else "✗")
    return ok


async def set_margin_type(symbol: str, margin_type: str = "CROSSED") -> bool:
    """Set margin type; silently ignore 'already set' errors."""
    resp = await _request(
        "POST", "/fapi/v1/marginType",
        {"symbol": symbol, "marginType": margin_type}, signed=True,
    )
    if isinstance(resp, dict) and resp.get("code") == -4046:
        return True  # already set
    return resp is not None


async def place_market_order(
    symbol: str, side: str, qty: float, reduce_only: bool = False
) -> Optional[dict]:
    """Place a MARKET order. side = 'BUY' | 'SELL'."""
    params = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "quantity": qty,
    }
    if reduce_only:
        params["reduceOnly"] = "true"
    return await _request("POST", "/fapi/v1/order", params, signed=True)


async def place_stop_market(
    symbol: str, side: str, stop_price: float, qty: float
) -> Optional[dict]:
    """Place a STOP_MARKET order (used for stop-loss)."""
    params = {
        "symbol": symbol,
        "side": side,
        "type": "STOP_MARKET",
        "stopPrice": round_price(stop_price, symbol),
        "quantity": qty,
        "reduceOnly": "true",
        "workingType": "MARK_PRICE",
        "timeInForce": "GTC",
    }
    return await _request("POST", "/fapi/v1/order", params, signed=True)


async def place_tp_market(
    symbol: str, side: str, stop_price: float, qty: float
) -> Optional[dict]:
    """Place a TAKE_PROFIT_MARKET order."""
    params = {
        "symbol": symbol,
        "side": side,
        "type": "TAKE_PROFIT_MARKET",
        "stopPrice": round_price(stop_price, symbol),
        "quantity": qty,
        "reduceOnly": "true",
        "workingType": "MARK_PRICE",
        "timeInForce": "GTC",
    }
    return await _request("POST", "/fapi/v1/order", params, signed=True)


async def cancel_all_orders(symbol: str) -> bool:
    resp = await _request(
        "DELETE", "/fapi/v1/allOpenOrders",
        {"symbol": symbol}, signed=True,
    )
    return resp is not None


async def get_ticker_price(symbol: str) -> float:
    data = await _request("GET", "/fapi/v1/ticker/price", {"symbol": symbol})
    if data and "price" in data:
        return float(data["price"])
    return 0.0

# ═════════════════════════════════════════════════════════════════════
#  § 6  ·  STRATEGY ENGINE — EMA RIBBON + RSI PULLBACK + ADX + VWAP
# ═════════════════════════════════════════════════════════════════════

def compute_indicators(
    df_15m: pd.DataFrame, df_5m: pd.DataFrame
) -> Optional[dict]:
    """
    Compute the full indicator stack.
    Uses only *completed* candles (excludes live bar) for all indicators.
    """
    if df_15m is None or df_5m is None:
        return None
    if len(df_15m) < EMA_S + 5 or len(df_5m) < 30:
        return None

    # ── Exclude live (unclosed) candle ──
    c15 = df_15m.iloc[:-1].copy()
    c5  = df_5m.iloc[:-1].copy()

    # ── 15 m  Trend Layer: EMA Ribbon ──
    ema8  = EMAIndicator(c15["close"], window=EMA_F).ema_indicator()
    ema21 = EMAIndicator(c15["close"], window=EMA_M).ema_indicator()
    ema50 = EMAIndicator(c15["close"], window=EMA_S).ema_indicator()

    ema8_val  = ema8.iloc[-1]
    ema21_val = ema21.iloc[-1]
    ema50_val = ema50.iloc[-1]

    # ── 15 m  Strength Filter: ADX-14 ──
    adx_ind = ADXIndicator(c15["high"], c15["low"], c15["close"], window=ADX_LEN)
    adx_val = adx_ind.adx().iloc[-1]

    # ── 5 m  Entry Trigger: RSI-14 ──
    rsi_val = RSIIndicator(c5["close"], window=RSI_LEN).rsi().iloc[-1]

    # ── 5 m  ATR-14 (for risk management) ──
    atr_val = AverageTrueRange(
        c5["high"], c5["low"], c5["close"], window=ATR_LEN
    ).average_true_range().iloc[-1]

    # ── 5 m  Session VWAP (resets 00:00 UTC daily) ──
    day_start = today_start_ms()
    session = c5[c5["open_time"] >= day_start]
    if len(session) >= 1:
        tp = (session["high"] + session["low"] + session["close"]) / 3.0
        cum_tpv = (tp * session["volume"]).cumsum()
        cum_vol = session["volume"].cumsum()
        vwap_val = float((cum_tpv / cum_vol).iloc[-1])
    else:
        vwap_val = float(c5["close"].iloc[-1])

    # guard against NaN
    vals = [ema8_val, ema21_val, ema50_val, adx_val, rsi_val, atr_val, vwap_val]
    if any(pd.isna(v) for v in vals):
        return None

    return {
        "ema8": ema8_val, "ema21": ema21_val, "ema50": ema50_val,
        "adx": adx_val, "rsi": rsi_val, "atr": atr_val, "vwap": vwap_val,
    }


def generate_signal(indicators: dict, live_price: float) -> str:
    """
    ALL 4 conditions must be TRUE simultaneously.

    LONG  ─ EMA 8 > 21 > 50 (bullish ribbon on 15m)
          ─ ADX > 25 on 15m
          ─ RSI-14 ∈ [38, 48] on 5m  (pullback zone)
          ─ Price > session VWAP on 5m

    SHORT ─ EMA 8 < 21 < 50 (bearish ribbon on 15m)
          ─ ADX > 25 on 15m
          ─ RSI-14 ∈ [52, 62] on 5m  (bounce zone)
          ─ Price < session VWAP on 5m
    """
    ema8  = indicators["ema8"]
    ema21 = indicators["ema21"]
    ema50 = indicators["ema50"]
    adx   = indicators["adx"]
    rsi   = indicators["rsi"]
    vwap  = indicators["vwap"]

    # ── ADX gate (applies to both directions) ──
    if adx < ADX_GATE:
        return "HOLD"

    # ── LONG checklist ──
    bullish_ribbon = (ema8 > ema21 > ema50)
    rsi_long_zone  = (RSI_L_LO <= rsi <= RSI_L_HI)
    above_vwap     = (live_price > vwap)

    if bullish_ribbon and rsi_long_zone and above_vwap:
        return "LONG"

    # ── SHORT checklist ──
    bearish_ribbon = (ema8 < ema21 < ema50)
    rsi_short_zone = (RSI_S_LO <= rsi <= RSI_S_HI)
    below_vwap     = (live_price < vwap)

    if bearish_ribbon and rsi_short_zone and below_vwap:
        return "SHORT"

    return "HOLD"

# ═════════════════════════════════════════════════════════════════════
#  § 7  ·  RISK MANAGEMENT
# ═════════════════════════════════════════════════════════════════════

def calc_sl_tp(
    entry: float, atr: float, side: str, symbol: str
) -> Tuple[float, float]:
    """
    SL = 1.5 × ATR from entry
    TP = 3.75 × ATR from entry   (1 : 2.5 risk : reward)
    """
    sl_dist = SL_MULT * atr
    tp_dist = TP_MULT * atr
    if side == "LONG":
        sl = round_price(entry - sl_dist, symbol)
        tp = round_price(entry + tp_dist, symbol)
    else:
        sl = round_price(entry + sl_dist, symbol)
        tp = round_price(entry - tp_dist, symbol)
    return sl, tp


def calc_qty(balance: float, atr: float, symbol: str) -> float:
    """
    Position size = (balance × 1 %) / (1.5 × ATR)
    Capped so notional never exceeds balance × leverage.
    """
    sl_dist = SL_MULT * atr
    if sl_dist <= 0:
        return 0.0
    risk_usd = balance * RISK_PCT
    qty = risk_usd / sl_dist
    # safety cap: do not exceed max notional
    # (not using live_price here as a param, so we'll check post-calc)
    return truncate(qty, QTY_PREC.get(symbol, 1))

# ═════════════════════════════════════════════════════════════════════
#  § 8  ·  TELEGRAM INTERFACE
# ═════════════════════════════════════════════════════════════════════

async def tg_send(text: str) -> None:
    """Send a Telegram message with MarkdownV2-safe text."""
    if TELEGRAM_CHAT_ID == "YOUR_CHAT_ID":
        log.warning("TELEGRAM_CHAT_ID not set — skipping message")
        return
    try:
        url = f"{TG_API}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "Markdown",
        }
        async with S.session.post(url, json=payload) as r:
            if r.status != 200:
                body = await r.text()
                log.warning("TG send failed %d: %s", r.status, body[:200])
    except Exception as exc:
        log.error("TG send error: %s", exc)


async def tg_send_entry_alert(
    symbol: str, side: str, qty: float,
    entry: float, sl: float, tp: float, indicators: dict,
) -> None:
    msg = (
        f"⚡ *ENTRY SIGNAL*\n\n"
        f"*{symbol}*  →  *{side}*\n"
        f"Qty: `{qty}`\n"
        f"Entry: `{entry}`\n"
        f"SL: `{sl}`  ({SL_MULT}× ATR)\n"
        f"TP: `{tp}`  ({TP_MULT}× ATR)\n\n"
        f"EMA Ribbon:  `{indicators['ema8']:.2f}` / `{indicators['ema21']:.2f}` / `{indicators['ema50']:.2f}`\n"
        f"ADX: `{indicators['adx']:.1f}`  RSI: `{indicators['rsi']:.1f}`\n"
        f"VWAP: `{indicators['vwap']:.2f}`  ATR: `{indicators['atr']:.4f}`"
    )
    await tg_send(msg)


async def tg_send_exit_alert(
    symbol: str, side: str, entry: float,
    exit_price: float, pnl_pct: float, reason: str,
) -> None:
    emoji = "🟢" if pnl_pct >= 0 else "🔴"
    msg = (
        f"{emoji} *POSITION CLOSED*\n\n"
        f"*{symbol}*  {side}\n"
        f"Entry: `{entry}`  →  Exit: `{exit_price}`\n"
        f"PnL: `{pnl_pct:+.2f}%`\n"
        f"Reason: {reason}"
    )
    await tg_send(msg)


async def handle_tg_command(text: str) -> None:
    """Process inbound Telegram commands."""
    cmd = text.strip().lower()

    if cmd == "/start":
        S.running = True
        S.circuit_break = False
        S.consec_losses = 0
        await tg_send("▶️ *Engine STARTED* — scanning active")
        log.info("Engine started via Telegram")

    elif cmd == "/stop":
        S.running = False
        await tg_send("⏸ *Engine PAUSED* — positions preserved")
        log.info("Engine paused via Telegram")

    elif cmd == "/status":
        await get_balance()
        positions = await get_all_positions()
        pos_lines = ""
        if positions:
            for p in positions:
                sym = p.get("symbol", "?")
                amt = float(p.get("positionAmt", 0))
                upnl = float(p.get("unRealizedProfit", 0))
                eprice = float(p.get("entryPrice", 0))
                side_str = "LONG" if amt > 0 else "SHORT"
                pos_lines += (
                    f"  • {sym} {side_str}  qty=`{abs(amt)}`  "
                    f"entry=`{eprice}`  uPnL=`{upnl:+.2f}`\n"
                )
        else:
            pos_lines = "  _None_\n"

        msg = (
            f"📊 *STATUS REPORT*\n\n"
            f"Mode: *{'RUNNING' if S.running else 'PAUSED'}*\n"
            f"Circuit Breaker: *{'ACTIVE 🛑' if S.circuit_break else 'OFF'}*\n"
            f"Consecutive Losses: `{S.consec_losses}`\n"
            f"Balance: `{S.balance:.2f} USDT`\n\n"
            f"*Open Positions:*\n{pos_lines}\n"
            f"*Recent Trades (from DB):*\n"
        )
        
        if S.db is not None:
            try:
                cursor = S.db.trades.find().sort("_id", -1).limit(5)
                recent_trades = await cursor.to_list(length=5)
                recent_trades.reverse()
                if not recent_trades:
                    msg += "  _No trades in database yet_\n"
                for t in recent_trades:
                    msg += f"  `{t['time']}`  {t['symbol']} {t['side']}  {t['pnl_pct']:+.2f}%\n"
            except Exception as e:
                msg += f"  _DB Error: {e}_\n"
        else:
            for t in list(S.trade_log)[-5:]:
                msg += f"  `{t['time']}`  {t['symbol']} {t['side']}  {t['pnl_pct']:+.2f}%\n"

        await tg_send(msg)

    elif cmd == "/reset":
        S.consec_losses = 0
        S.circuit_break = False
        await tg_send("🔄 *Circuit breaker RESET* — losses counter cleared")

    elif cmd == "/closeall":
        positions = await get_all_positions()
        count = 0
        for p in positions:
            sym = p.get("symbol")
            amt = float(p.get("positionAmt", 0))
            if amt != 0:
                side = "SELL" if amt > 0 else "BUY"
                qty = abs(amt)
                await cancel_all_orders(sym)
                await place_market_order(sym, side, qty, reduce_only=True)
                count += 1
        
        await tg_send(f"⚠️ *EMERGENCY CLOSE*\n`{count}` open positions have been closed at market price.")
        log.info("Closed %d positions via /closeall", count)


async def telegram_poll_loop() -> None:
    """Long-poll Telegram getUpdates for inbound commands."""
    log.info("Telegram polling loop started")
    while True:
        try:
            url = f"{TG_API}/getUpdates"
            params = {"offset": S.tg_offset, "timeout": 30}
            async with S.session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=45)) as r:
                data = await r.json()
            if not data.get("ok"):
                await asyncio.sleep(5)
                continue
            for update in data.get("result", []):
                S.tg_offset = update["update_id"] + 1
                msg = update.get("message", {})
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = msg.get("text", "")
                # only accept from verified chat
                if chat_id == TELEGRAM_CHAT_ID and text.startswith("/"):
                    await handle_tg_command(text)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error("TG poll error: %s", exc)
            await asyncio.sleep(5)

# ═════════════════════════════════════════════════════════════════════
#  § 9  ·  TRADE EXECUTION
# ═════════════════════════════════════════════════════════════════════

async def execute_entry(
    symbol: str, signal: str, live_price: float, indicators: dict
) -> bool:
    """
    Open a new position with server-side SL + TP bracket orders.
    Returns True if entry succeeded.
    """
    # ── Pre-flight checks ──
    if symbol in S.open_positions:
        return False
    if S.circuit_break:
        log.info("Circuit breaker active — skipping %s %s", symbol, signal)
        return False

    atr = indicators["atr"]
    balance = await get_balance()
    qty = calc_qty(balance, atr, symbol)
    if qty <= 0:
        log.warning("Calculated qty=0 for %s — skipping", symbol)
        return False

    # Notional cap check (split max margin equally across watchlist)
    notional = qty * live_price
    max_notional = (balance * LEVERAGE * 0.95) / len(WATCHLIST)
    if notional > max_notional:
        qty = truncate(max_notional / live_price, QTY_PREC.get(symbol, 1))
        if qty <= 0:
            return False

    entry_side = "BUY" if signal == "LONG" else "SELL"
    close_side = "SELL" if signal == "LONG" else "BUY"
    sl, tp = calc_sl_tp(live_price, atr, signal, symbol)

    log.info(
        "ENTRY  %s %s  qty=%s  entry≈%s  SL=%s  TP=%s",
        symbol, signal, qty, live_price, sl, tp,
    )

    # ── 1. Market entry ──
    entry_resp = await place_market_order(symbol, entry_side, qty)
    if not entry_resp or "orderId" not in entry_resp:
        log.error("Market order failed for %s: %s", symbol, entry_resp)
        return False

    # Resolve actual fill price
    actual_entry = live_price
    if "avgPrice" in entry_resp and float(entry_resp["avgPrice"]) > 0:
        actual_entry = float(entry_resp["avgPrice"])

    # Recalculate SL/TP with actual entry
    sl, tp = calc_sl_tp(actual_entry, atr, signal, symbol)

    # ── 2. Stop-loss bracket ──
    sl_resp = await place_stop_market(symbol, close_side, sl, qty)
    if not sl_resp or "orderId" not in (sl_resp or {}):
        log.warning("SL order failed for %s — will monitor manually", symbol)

    # ── 3. Take-profit bracket ──
    tp_resp = await place_tp_market(symbol, close_side, tp, qty)
    if not tp_resp or "orderId" not in (tp_resp or {}):
        log.warning("TP order failed for %s — will monitor manually", symbol)

    # ── Record position ──
    S.open_positions[symbol] = {
        "side": signal,
        "entry": actual_entry,
        "qty": qty,
        "sl": sl,
        "tp": tp,
        "atr": atr,
        "time": utc_now().strftime("%Y-%m-%d %H:%M"),
    }

    await tg_send_entry_alert(symbol, signal, qty, actual_entry, sl, tp, indicators)
    return True

# ═════════════════════════════════════════════════════════════════════
#  § 10  ·  POSITION MONITOR
# ═════════════════════════════════════════════════════════════════════

async def check_positions() -> None:
    """
    Poll open positions on exchange; detect SL/TP exits.
    When a position closes, cancel residual orders and log the trade.
    """
    if not S.open_positions:
        return

    live_positions = await get_all_positions()
    live_syms = {p["symbol"] for p in live_positions}

    closed = []
    for symbol, rec in list(S.open_positions.items()):
        if symbol not in live_syms:
            closed.append(symbol)

    total_upnl = 0.0
    for p in live_positions:
        total_upnl += float(p.get("unRealizedProfit", 0))
    S.unrealized_pnl = total_upnl

    for symbol in closed:
        rec = S.open_positions.pop(symbol)
        # Determine exit price
        exit_price = await get_ticker_price(symbol)
        entry = rec["entry"]
        side = rec["side"]

        if side == "LONG":
            pnl_pct = ((exit_price - entry) / entry) * 100.0
        else:
            pnl_pct = ((entry - exit_price) / entry) * 100.0

        # Determine reason
        if pnl_pct >= 0:
            reason = "✅ Take Profit hit"
            S.consec_losses = 0
        else:
            reason = "❌ Stop Loss hit"
            S.consec_losses += 1
            if S.consec_losses >= MAX_CONSEC_LOSS:
                S.circuit_break = True
                await tg_send(
                    f"🛑 *CIRCUIT BREAKER ENGAGED*\n"
                    f"`{MAX_CONSEC_LOSS}` consecutive losses reached.\n"
                    f"Trading halted. Use /reset to re-enable."
                )

        # Cancel residual bracket orders
        await cancel_all_orders(symbol)

        # Log trade
        trade_rec = {
            "symbol": symbol,
            "side": side,
            "entry": entry,
            "exit": exit_price,
            "pnl_pct": round(pnl_pct, 2),
            "reason": reason,
            "time": utc_now().strftime("%Y-%m-%d %H:%M"),
        }
        S.trade_log.append(trade_rec)
        
        if S.db is not None:
            try:
                await S.db.trades.insert_one(trade_rec.copy())
            except Exception as e:
                log.error("Failed to save trade to MongoDB: %s", e)

        log.info("EXIT  %s %s  pnl=%.2f%%  %s", symbol, side, pnl_pct, reason)

        await tg_send_exit_alert(symbol, side, entry, exit_price, pnl_pct, reason)


async def position_monitor_loop() -> None:
    """Background loop: poll exchange positions every few seconds."""
    log.info("Position monitor loop started")
    while True:
        try:
            await check_positions()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error("Position monitor error: %s", exc)
        await asyncio.sleep(POS_CHECK_SEC)

# ═════════════════════════════════════════════════════════════════════
#  § 11  ·  MAIN SCANNER LOOP
# ═════════════════════════════════════════════════════════════════════

async def refresh_candles() -> None:
    """Fetch latest candle data for all watchlist symbols."""
    tasks_5m = {
        sym: fetch_klines(sym, "5m", 350)   # ~29 h, covers full session VWAP
        for sym in WATCHLIST
    }
    tasks_15m = {
        sym: fetch_klines(sym, "15m", 120)  # ~30 h, warms up EMA-50
        for sym in WATCHLIST
    }
    for sym in WATCHLIST:
        df = await tasks_5m[sym]
        if df is not None:
            S.candles_5m[sym] = df
        df = await tasks_15m[sym]
        if df is not None:
            S.candles_15m[sym] = df


async def scanner_loop() -> None:
    """Core scanning loop — runs every SCAN_INTERVAL_SEC seconds."""
    log.info("Scanner loop started (interval=%ds)", SCAN_INTERVAL_SEC)
    while True:
        try:
            if S.running and not S.circuit_break:
                await refresh_candles()
                await get_balance()

                for symbol in WATCHLIST:
                    if symbol in S.open_positions:
                        continue  # already in a trade

                    df_5m  = S.candles_5m.get(symbol)
                    df_15m = S.candles_15m.get(symbol)
                    if df_5m is None or df_15m is None:
                        continue

                    indicators = compute_indicators(df_15m, df_5m)
                    if indicators is None:
                        continue

                    live_price = await get_ticker_price(symbol)
                    if live_price <= 0:
                        continue

                    signal = generate_signal(indicators, live_price)

                    # de-duplicate: only act on fresh signals
                    prev = S.last_signals.get(symbol, "HOLD")
                    S.last_signals[symbol] = signal

                    if signal != "HOLD" and prev == "HOLD":
                        log.info(
                            "SIGNAL  %s  %s  price=%s  ADX=%.1f  RSI=%.1f  VWAP=%.2f",
                            symbol, signal, live_price,
                            indicators["adx"], indicators["rsi"], indicators["vwap"],
                        )
                        await execute_entry(symbol, signal, live_price, indicators)

            elif S.circuit_break:
                # check if new UTC day → auto-reset
                pass

        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error("Scanner error: %s", exc)

        await asyncio.sleep(SCAN_INTERVAL_SEC)

# ═════════════════════════════════════════════════════════════════════
#  § 12  ·  SYSTEM INITIALISATION
# ═════════════════════════════════════════════════════════════════════

async def initialize() -> None:
    """One-time setup: set leverage, prime candle history, fetch balance."""
    log.info("═" * 60)
    log.info("  ADAPTIVE MOMENTUM ENGINE  v2.0")
    log.info("  EMA Ribbon + RSI Pullback · ADX · VWAP")
    log.info("═" * 60)

    # Set leverage + margin type for all symbols
    for sym in WATCHLIST:
        await set_margin_type(sym, "CROSSED")
        await set_leverage(sym, LEVERAGE)

    # Prime historical candles
    log.info("Priming candle data for %d symbols ...", len(WATCHLIST))
    await refresh_candles()
    loaded = sum(1 for s in WATCHLIST if s in S.candles_5m and s in S.candles_15m)
    log.info("Candle data loaded: %d / %d symbols", loaded, len(WATCHLIST))

    # Fetch initial balance
    await get_balance()
    log.info("Wallet balance: %.2f USDT", S.balance)

    # Sync open positions from Binance to RAM on startup (recovers state after server restart)
    live_pos = await get_all_positions()
    if live_pos:
        for p in live_pos:
            sym = p.get("symbol")
            amt = float(p.get("positionAmt", 0))
            if amt != 0 and sym:
                eprice = float(p.get("entryPrice", 0))
                
                # Fetch open orders to find the real SL and TP
                open_orders = await get_open_orders(sym)
                sl_val = "Unknown"
                tp_val = "Unknown"
                
                for order in open_orders:
                    if order.get("type") == "STOP_MARKET":
                        sl_val = float(order.get("stopPrice", 0))
                    elif order.get("type") == "TAKE_PROFIT_MARKET":
                        tp_val = float(order.get("stopPrice", 0))

                S.open_positions[sym] = {
                    "side": "LONG" if amt > 0 else "SHORT",
                    "entry": eprice,
                    "qty": abs(amt),
                    "sl": sl_val,
                    "tp": tp_val,
                    "atr": 0.0,
                    "time": "Re-synced on restart",
                }
        if S.open_positions:
            log.info("Synchronised %d open positions from exchange", len(S.open_positions))

    # Startup telegram notification
    await tg_send(
        f"🚀 *Engine Initialised*\n"
        f"Balance: `{S.balance:.2f} USDT`\n"
        f"Watchlist: `{', '.join(WATCHLIST)}`\n"
        f"Leverage: `{LEVERAGE}x`  Risk: `{RISK_PCT*100:.0f}%`\n\n"
        f"Send /start to begin scanning."
    )
    log.info("Engine initialised — awaiting /start command")

# ═════════════════════════════════════════════════════════════════════
#  § 13  ·  FASTAPI APPLICATION & DASHBOARD
# ═════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    S.session = aiohttp.ClientSession()
    S.db_client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URI)
    S.db = S.db_client.crypto_bot
    log.info("MongoDB client connected")
    
    await initialize()
    t1 = asyncio.create_task(scanner_loop())
    t2 = asyncio.create_task(telegram_poll_loop())
    t3 = asyncio.create_task(position_monitor_loop())
    yield
    t1.cancel()
    t2.cancel()
    t3.cancel()
    if S.db_client:
        S.db_client.close()
    await S.session.close()

app = FastAPI(title="Adaptive Momentum Engine", lifespan=lifespan)


def build_dashboard_html() -> str:
    """Render the live dashboard as a single-page HTML string."""
    mode = "RUNNING" if S.running else "PAUSED"
    mode_color = "#00e676" if S.running else "#ff9100"
    cb_badge = (
        '<span class="badge badge-danger">CIRCUIT BREAK</span>'
        if S.circuit_break else ""
    )

    # ── Position rows ──
    pos_rows = ""
    for sym, rec in S.open_positions.items():
        side_cls = "long" if rec["side"] == "LONG" else "short"
        pos_rows += f"""
        <tr>
            <td>{sym}</td>
            <td class="{side_cls}">{rec['side']}</td>
            <td>{rec['qty']}</td>
            <td>{rec['entry']}</td>
            <td>{rec['sl']}</td>
            <td>{rec['tp']}</td>
            <td class="dim">{rec['time']}</td>
        </tr>"""
    if not pos_rows:
        pos_rows = '<tr><td colspan="7" class="empty">No open positions</td></tr>'

    # ── Trade log rows ──
    log_rows = ""
    for t in list(S.trade_log)[-10:]:
        pnl_cls = "profit" if t["pnl_pct"] >= 0 else "loss"
        log_rows += f"""
        <tr>
            <td class="dim">{t['time']}</td>
            <td>{t['symbol']}</td>
            <td>{t['side']}</td>
            <td>{t['entry']}</td>
            <td>{t['exit']}</td>
            <td class="{pnl_cls}">{t['pnl_pct']:+.2f}%</td>
        </tr>"""
    if not log_rows:
        log_rows = '<tr><td colspan="6" class="empty">No trades yet</td></tr>'

    pnl_cls = "profit" if S.unrealized_pnl >= 0 else "loss"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="refresh" content="5">
    <title>Adaptive Momentum Engine</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #0a0e17;
            --bg-card: rgba(15, 20, 35, 0.85);
            --bg-card-hover: rgba(20, 28, 50, 0.9);
            --border: rgba(99, 115, 155, 0.15);
            --text-primary: #e2e8f0;
            --text-secondary: #8892a8;
            --text-dim: #5a6478;
            --accent-blue: #3b82f6;
            --accent-purple: #8b5cf6;
            --accent-cyan: #06b6d4;
            --green: #10b981;
            --red: #ef4444;
            --orange: #f59e0b;
            --gradient-1: linear-gradient(135deg, #3b82f6, #8b5cf6);
            --gradient-2: linear-gradient(135deg, #06b6d4, #3b82f6);
            --glow-blue: 0 0 20px rgba(59, 130, 246, 0.3);
            --glow-purple: 0 0 20px rgba(139, 92, 246, 0.3);
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }}
        body::before {{
            content: '';
            position: fixed;
            top: -50%; left: -50%;
            width: 200%; height: 200%;
            background:
                radial-gradient(ellipse at 20% 20%, rgba(59, 130, 246, 0.06) 0%, transparent 50%),
                radial-gradient(ellipse at 80% 80%, rgba(139, 92, 246, 0.05) 0%, transparent 50%),
                radial-gradient(ellipse at 50% 50%, rgba(6, 182, 212, 0.03) 0%, transparent 60%);
            z-index: -1;
            animation: bgShift 20s ease-in-out infinite alternate;
        }}
        @keyframes bgShift {{
            0% {{ transform: translate(0, 0) rotate(0deg); }}
            100% {{ transform: translate(-2%, -1%) rotate(1deg); }}
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 24px 20px;
        }}
        /* ── Header ────────────────────────── */
        .header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 28px;
            flex-wrap: wrap;
            gap: 16px;
        }}
        .header h1 {{
            font-size: 1.5rem;
            font-weight: 800;
            background: var(--gradient-1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            letter-spacing: -0.5px;
        }}
        .header-meta {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 16px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 1px;
            background: rgba(255,255,255,0.04);
            border: 1px solid {mode_color}44;
            color: {mode_color};
            box-shadow: 0 0 12px {mode_color}22;
        }}
        .status-pill .dot {{
            width: 8px; height: 8px;
            border-radius: 50%;
            background: {mode_color};
            animation: pulse 2s ease-in-out infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.5; transform: scale(0.8); }}
        }}
        .badge {{ font-size: 0.7rem; padding: 3px 10px; border-radius: 10px; font-weight: 600; }}
        .badge-danger {{ background: rgba(239,68,68,0.15); color: var(--red); border: 1px solid rgba(239,68,68,0.3); }}
        /* ── Metric Cards ──────────────────── */
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 28px;
        }}
        .metric-card {{
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            transition: all 0.3s ease;
        }}
        .metric-card:hover {{
            background: var(--bg-card-hover);
            border-color: rgba(59,130,246,0.25);
            box-shadow: var(--glow-blue);
            transform: translateY(-2px);
        }}
        .metric-card .label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }}
        .metric-card .value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
        }}
        .metric-card .value.profit {{ color: var(--green); }}
        .metric-card .value.loss {{ color: var(--red); }}
        /* ── Cards / Tables ────────────────── */
        .card {{
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 20px;
            overflow-x: auto;
        }}
        .card h2 {{
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: var(--text-secondary);
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .card h2::before {{
            content: '';
            width: 3px; height: 14px;
            border-radius: 2px;
            background: var(--gradient-1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }}
        thead th {{
            text-align: left;
            padding: 10px 12px;
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-dim);
            border-bottom: 1px solid var(--border);
            font-weight: 600;
        }}
        tbody td {{
            padding: 10px 12px;
            border-bottom: 1px solid rgba(99,115,155,0.06);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
        }}
        tbody tr:hover {{ background: rgba(59,130,246,0.03); }}
        .long {{ color: var(--green); font-weight: 600; }}
        .short {{ color: var(--red); font-weight: 600; }}
        .profit {{ color: var(--green); font-weight: 600; }}
        .loss {{ color: var(--red); font-weight: 600; }}
        .dim {{ color: var(--text-dim); }}
        .empty {{ color: var(--text-dim); text-align: center; font-style: italic; font-family: 'Inter', sans-serif; }}
        /* ── Footer ────────────────────────── */
        .footer {{
            text-align: center;
            padding: 20px;
            font-size: 0.7rem;
            color: var(--text-dim);
            letter-spacing: 0.5px;
        }}
        /* ── Strategy Pill Row ──────────────── */
        .strat-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 24px;
        }}
        .strat-pill {{
            font-size: 0.68rem;
            padding: 4px 12px;
            border-radius: 8px;
            background: rgba(139,92,246,0.08);
            border: 1px solid rgba(139,92,246,0.2);
            color: #c4b5fd;
            font-weight: 500;
            letter-spacing: 0.5px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚡ Adaptive Momentum Engine</h1>
            <div class="header-meta">
                <span class="status-pill"><span class="dot"></span>{mode}</span>
                {cb_badge}
            </div>
        </div>

        <div class="strat-pills">
            <span class="strat-pill">EMA Ribbon 8 / 21 / 50</span>
            <span class="strat-pill">ADX-14 Gate &gt; 25</span>
            <span class="strat-pill">RSI-14 Pullback</span>
            <span class="strat-pill">Session VWAP</span>
            <span class="strat-pill">ATR Risk Mgmt</span>
            <span class="strat-pill">5m + 15m MTF</span>
        </div>

        <div style="margin-bottom: 24px; display: flex; gap: 12px; flex-wrap: wrap;">
            <button onclick="fetch('/api/start', {{method: 'POST'}}).then(() => location.reload())" style="padding: 10px 20px; border-radius: 8px; border: none; background: rgba(16, 185, 129, 0.2); color: #10b981; font-weight: 600; cursor: pointer; border: 1px solid rgba(16, 185, 129, 0.4); font-family: 'Inter', sans-serif; transition: all 0.2s;">▶ Start Engine</button>
            <button onclick="fetch('/api/stop', {{method: 'POST'}}).then(() => location.reload())" style="padding: 10px 20px; border-radius: 8px; border: none; background: rgba(245, 158, 11, 0.2); color: #f59e0b; font-weight: 600; cursor: pointer; border: 1px solid rgba(245, 158, 11, 0.4); font-family: 'Inter', sans-serif; transition: all 0.2s;">⏸ Pause Engine</button>
            <button onclick="if(confirm('EMERGENCY: Close ALL open positions right now?')) fetch('/api/closeall', {{method: 'POST'}}).then(() => location.reload())" style="padding: 10px 20px; border-radius: 8px; border: none; background: rgba(239, 68, 68, 0.2); color: #ef4444; font-weight: 600; cursor: pointer; border: 1px solid rgba(239, 68, 68, 0.4); font-family: 'Inter', sans-serif; transition: all 0.2s;">⚠️ Emergency Close All</button>
        </div>

        <div class="metrics">
            <div class="metric-card">
                <div class="label">Wallet Balance</div>
                <div class="value">{S.balance:,.2f} <span style="font-size:0.8rem;color:var(--text-dim)">USDT</span></div>
            </div>
            <div class="metric-card">
                <div class="label">Unrealised PnL</div>
                <div class="value {pnl_cls}">{S.unrealized_pnl:+,.2f} <span style="font-size:0.8rem">USDT</span></div>
            </div>
            <div class="metric-card">
                <div class="label">Open Positions</div>
                <div class="value">{len(S.open_positions)}</div>
            </div>
            <div class="metric-card">
                <div class="label">Consec. Losses</div>
                <div class="value {'loss' if S.consec_losses >= 2 else ''}">{S.consec_losses} / {MAX_CONSEC_LOSS}</div>
            </div>
        </div>

        <div class="card">
            <h2>Open Positions</h2>
            <table>
                <thead>
                    <tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Entry</th><th>SL</th><th>TP</th><th>Time</th></tr>
                </thead>
                <tbody>{pos_rows}</tbody>
            </table>
        </div>

        <div class="card">
            <h2>Trade History (Last 10)</h2>
            <table>
                <thead>
                    <tr><th>Time</th><th>Symbol</th><th>Side</th><th>Entry</th><th>Exit</th><th>PnL</th></tr>
                </thead>
                <tbody>{log_rows}</tbody>
            </table>
        </div>

        <div class="footer">
            Auto-refresh 5s &nbsp;·&nbsp; Leverage {LEVERAGE}x &nbsp;·&nbsp; Risk {RISK_PCT*100:.0f}% &nbsp;·&nbsp; {', '.join(WATCHLIST)}
        </div>
    </div>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return build_dashboard_html()


@app.get("/api/status")
async def api_status():
    return {
        "running": S.running,
        "circuit_break": S.circuit_break,
        "balance": S.balance,
        "unrealized_pnl": S.unrealized_pnl,
        "open_positions": dict(S.open_positions),
        "consec_losses": S.consec_losses,
        "trade_count": len(S.trade_log),
    }

@app.post("/api/start")
async def api_start():
    S.running = True
    S.circuit_break = False
    S.consec_losses = 0
    await tg_send("▶️ *Engine STARTED* via Web Dashboard")
    log.info("Engine started via Web Dashboard")
    return {"status": "started"}

@app.post("/api/stop")
async def api_stop():
    S.running = False
    await tg_send("⏸ *Engine PAUSED* via Web Dashboard")
    log.info("Engine paused via Web Dashboard")
    return {"status": "stopped"}

@app.post("/api/closeall")
async def api_closeall():
    positions = await get_all_positions()
    count = 0
    for p in positions:
        sym = p.get("symbol")
        amt = float(p.get("positionAmt", 0))
        if amt != 0:
            side = "SELL" if amt > 0 else "BUY"
            qty = abs(amt)
            await cancel_all_orders(sym)
            await place_market_order(sym, side, qty, reduce_only=True)
            count += 1
    
    await tg_send(f"⚠️ *EMERGENCY CLOSE*\n`{count}` positions closed via Web Dashboard.")
    log.info("Closed %d positions via /closeall from Web Dashboard", count)
    return {"status": "closed_all", "count": count}

# ═════════════════════════════════════════════════════════════════════
#  § 14  ·  ENTRY POINT
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    uvicorn.run(
        "bot:app",
        host="0.0.0.0",
        port=8888,
        log_level="info",
    )
