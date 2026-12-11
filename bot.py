import os
import json
import time
import pytz
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# ==========================================
# 1. CONFIGURATION & SECRETS
# ==========================================
DHAN_CLIENT_ID     = os.environ.get("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN  = os.environ.get("DHAN_ACCESS_TOKEN", "")
TG_BOT_TOKEN       = os.environ.get("TG_BOT_TOKEN", "")
TG_CHAT_ID         = os.environ.get("TG_CHAT_ID", "")
SEND_TEST          = os.environ.get("SEND_TEST", "false").lower() == "true"

STATE_FILE         = Path("alert_state.json")
SYMBOLS_FILE       = Path("symbols.csv")
IST                = pytz.timezone("Asia/Kolkata")

# Strategy Parameters (Matches Strict Backtest + 14:15 Cutoff)
MAX_TRADES_PER_DAY = 2
LAST_ENTRY_HOUR    = 14
LAST_ENTRY_MIN     = 15

ST_PERIOD          = 10
ST_FACTOR          = 2.0
C1_MIN_ATR         = 0.8
C1_BODY_RATIO      = 0.55
RETEST_BASE        = "Full Range"

USE_ADX            = True
ADX_LEN            = 14
ADX_MIN            = 22.0
ADX_RISING         = True

USE_EMA            = True
EMA_LEN            = 20

USE_VOL            = True
VOL_MULT           = 1.1

USE_CPR            = True
TARGET_PCT         = 0.7
SL_TYPE            = "Candle Extreme"
ATR_SL_MULT        = 0.5


# ==========================================
# 2. STATE MANAGEMENT (ANTI-DUPLICATE & 2/DAY CAP)
# ==========================================
def load_state(today_str: str) -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text())
            if data.get("date") == today_str:
                return data
        except Exception:
            pass
    return {"date": today_str, "counts": {}, "sent_keys": []}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2))


# ==========================================
# 3. TELEGRAM ALERT SENDER
# ==========================================
def send_telegram(message: str) -> bool:
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("[WARN] Telegram credentials missing. Message:\n", message)
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=15)
    if not resp.ok:
        print(f"[ERROR] Telegram API failed: {resp.status_code} {resp.text}")
        return False
    return True


# ==========================================
# 4. DHANHQ V2 HISTORICAL & INTRADAY DATA
# ==========================================
def dhan_headers() -> dict:
    return {
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def fetch_prev_day_cpr(sec_id: str, seg: str, instr: str, today_dt: datetime) -> tuple:
    """Fetches last 10 days of daily candles to extract previous session High/Low/Close."""
    from_date = (today_dt - timedelta(days=10)).strftime("%Y-%m-%d")
    to_date   = today_dt.strftime("%Y-%m-%d")
    payload = {
        "securityId": str(sec_id),
        "exchangeSegment": seg,
        "instrument": instr,
        "expiryCode": 0,
        "fromDate": from_date,
        "toDate": to_date,
    }
    resp = requests.post("https://api.dhan.co/v2/charts/historical", headers=dhan_headers(), json=payload, timeout=15)
    data = resp.json()
    if "timestamp" not in data or len(data["timestamp"]) == 0:
        return np.nan, np.nan

    df_d = pd.DataFrame({
        "ts": pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert(IST),
        "high": data["high"],
        "low": data["low"],
        "close": data["close"],
    })
    df_d["date_str"] = df_d["ts"].dt.strftime("%Y-%m-%d")
    today_str = today_dt.strftime("%Y-%m-%d")
    prev_days = df_d[df_d["date_str"] < today_str]
    if prev_days.empty:
        return np.nan, np.nan

    last = prev_days.iloc[-1]
    pivot = (last["high"] + last["low"] + last["close"]) / 3.0
    bc    = (last["high"] + last["low"]) / 2.0
    tc    = (pivot - bc) + pivot
    return max(tc, bc), min(tc, bc)


def fetch_intraday_5m(sec_id: str, seg: str, instr: str, today_dt: datetime) -> pd.DataFrame:
    """Fetches 7 days of 5-minute candles so ATR, EMA, ADX, and Supertrend are fully warmed up."""
    from_date = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d 09:15:00")
    to_date   = today_dt.strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "securityId": str(sec_id),
        "exchangeSegment": seg,
        "instrument": instr,
        "interval": "5",
        "fromDate": from_date,
        "toDate": to_date,
    }
    resp = requests.post("https://api.dhan.co/v2/charts/intraday", headers=dhan_headers(), json=payload, timeout=15)
    data = resp.json()
    if "timestamp" not in data or len(data["timestamp"]) < 30:
        return pd.DataFrame()

    df = pd.DataFrame({
        "datetime": pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert(IST),
        "open": data["open"],
        "high": data["high"],
        "low": data["low"],
        "close": data["close"],
        "volume": data.get("volume", [0] * len(data["timestamp"])),
    })
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


# ==========================================
# 5. INDICATOR ENGINE (MATCHES PINE & BACKTEST)
# ==========================================
def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def calc_supertrend(high: pd.Series, low: pd.Series, close: pd.Series, period: int, factor: float):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = wilder_rma(tr, period)
    hl2 = (high + low) / 2.0
    upper_band = (hl2 + factor * atr).to_numpy().copy()
    lower_band = (hl2 - factor * atr).to_numpy().copy()
    close_arr  = close.to_numpy()
    atr_arr    = atr.to_numpy()

    n = len(close)
    st_val = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        if np.isnan(atr_arr[i]):
            continue
        if np.isnan(atr_arr[i - 1]):
            st_dir[i] = -1
            st_val[i] = lower_band[i]
            continue

        if not (lower_band[i] > lower_band[i - 1] or close_arr[i - 1] < lower_band[i - 1]):
            lower_band[i] = lower_band[i - 1]
        if not (upper_band[i] < upper_band[i - 1] or close_arr[i - 1] > upper_band[i - 1]):
            upper_band[i] = upper_band[i - 1]

        if st_dir[i - 1] == -1:
            if close_arr[i] < lower_band[i]:
                st_dir[i], st_val[i] = 1, upper_band[i]
            else:
                st_dir[i], st_val[i] = -1, lower_band[i]
        else:
            if close_arr[i] > upper_band[i]:
                st_dir[i], st_val[i] = -1, lower_band[i]
            else:
                st_dir[i], st_val[i] = 1, upper_band[i]

    return st_val, st_dir


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int):
    prev_high, prev_low, prev_close = high.shift(1), low.shift(1), close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move, down_move = high - prev_high, prev_low - low

    plus_dm  = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    tr_rma   = wilder_rma(tr, length)
    di_plus  = 100.0 * wilder_rma(plus_dm, length) / tr_rma.replace(0, np.nan)
    di_minus = 100.0 * wilder_rma(minus_dm, length) / tr_rma.replace(0, np.nan)
    dx       = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx      = wilder_rma(dx, length)
    return di_plus, di_minus, adx


def evaluate_signal(symbol: str, df: pd.DataFrame, cpr_top: float, cpr_bot: float, now_ist: datetime):
    df["date"] = df["datetime"].dt.date

    # Drop currently forming incomplete 5-min bar so we evaluate ONLY closed Candle 1 & Candle 2
    current_slot_start = now_ist.replace(minute=(now_ist.minute // 5) * 5, second=0, microsecond=0)
    df = df[df["datetime"] < current_slot_start].reset_index(drop=True)
    if len(df) < 30:
        return None

    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = wilder_rma(tr, 14)
    df["ema"] = df["close"].ewm(span=EMA_LEN, adjust=False).mean()
    df["di_plus"], df["di_minus"], df["adx"] = calc_adx(df["high"], df["low"], df["close"], ADX_LEN)
    df["st_val"], df["st_dir"] = calc_supertrend(df["high"], df["low"], df["close"], ST_PERIOD, ST_FACTOR)

    has_vol = df["volume"].sum() > 0
    if has_vol:
        df["vol_sma"] = df["volume"].rolling(20).mean()
        hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
        df["vwap"] = (hlc3 * df["volume"]).groupby(df["date"]).cumsum() / df["volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    else:
        df["vol_sma"] = np.nan
        hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
        df["vwap"] = hlc3.groupby(df["date"]).expanding().mean().reset_index(level=0, drop=True)

    # Index -2 = Candle 1 (Impulse), Index -1 = Candle 2 (Retest Hold), Now = Candle 3 Open
    c1 = df.iloc[-2]
    c2 = df.iloc[-1]

    # Must belong to today's session (no overnight gap setups)
    today_date = now_ist.date()
    if c1["date"] != today_date or c2["date"] != today_date:
        return None

    if np.isnan(c2["atr"]) or np.isnan(c2["st_val"]) or np.isnan(cpr_top):
        return None

    c1_range = c1["high"] - c1["low"]
    c1_body  = abs(c1["close"] - c1["open"])
    c1_mid   = ((c1["high"] + c1["low"]) / 2.0) if RETEST_BASE == "Full Range" else ((c1["open"] + c1["close"]) / 2.0)

    vol_pass = (not USE_VOL) or (not has_vol) or (c1["volume"] >= c1["vol_sma"] * VOL_MULT)

    c1_imp_ce = (c1["close"] > c1["open"]) and (c1["close"] > c1["st_val"]) and (c1_body >= c1["atr"] * C1_MIN_ATR) and (c1_body >= c1_range * C1_BODY_RATIO) and vol_pass
    c1_imp_pe = (c1["close"] < c1["open"]) and (c1["close"] < c1["st_val"]) and (c1_body >= c1["atr"] * C1_MIN_ATR) and (c1_body >= c1_range * C1_BODY_RATIO) and vol_pass

    c2_holds_ce = (c2["close"] >= c1_mid) and (c2["low"] >= c1["low"])
    c2_holds_pe = (c2["close"] <= c1_mid) and (c2["high"] <= c1["high"])

    adx_base = (c2["adx"] >= ADX_MIN) and (not ADX_RISING or c2["adx"] > c1["adx"])
    adx_ce   = (not USE_ADX) or (adx_base and c2["di_plus"] > c2["di_minus"])
    adx_pe   = (not USE_ADX) or (adx_base and c2["di_minus"] > c2["di_plus"])

    ema_ce   = (not USE_EMA) or (c2["close"] > c2["ema"] and c2["ema"] > c1["ema"])
    ema_pe   = (not USE_EMA) or (c2["close"] < c2["ema"] and c2["ema"] < c1["ema"])

    cpr_ce   = (not USE_CPR) or (c2["close"] > cpr_top)
    cpr_pe   = (not USE_CPR) or (c2["close"] < cpr_bot)

    vwap_ce  = c2["close"] > c2["vwap"]
    vwap_pe  = c2["close"] < c2["vwap"]

    setup_ce = c1_imp_ce and c2_holds_ce and (c2["st_dir"] == -1) and cpr_ce and vwap_ce and adx_ce and ema_ce
    setup_pe = c1_imp_pe and c2_holds_pe and (c2["st_dir"] == 1) and cpr_pe and vwap_pe and adx_pe and ema_pe

    if not (setup_ce or setup_pe):
        return None

    side = "CE" if setup_ce else "PE"
    entry_est = float(c2["close"])
    buffer = float(c2["atr"]) * ATR_SL_MULT

    if side == "CE":
        sl_price = (float(c2["st_val"]) - buffer) if SL_TYPE == "Supertrend" else (min(float(c2["low"]), float(c1["low"])) - buffer)
        if sl_price >= entry_est:
            sl_price = entry_est - (float(c2["atr"]) * 0.75)
        tp_price = entry_est * (1.0 + TARGET_PCT / 100.0)
    else:
        sl_price = (float(c2["st_val"]) + buffer) if SL_TYPE == "Supertrend" else (max(float(c2["high"]), float(c1["high"])) + buffer)
        if sl_price <= entry_est:
            sl_price = entry_est + (float(c2["atr"]) * 0.75)
        tp_price = entry_est * (1.0 - TARGET_PCT / 100.0)

    c2_bar_time = c2["datetime"].strftime("%H:%M")
    return {
        "symbol": symbol,
        "side": side,
        "c2_time": c2_bar_time,
        "entry": round(entry_est, 2),
        "sl": round(sl_price, 2),
        "tp": round(tp_price, 2),
        "adx": round(float(c2["adx"]), 1),
        "vwap": round(float(c2["vwap"]), 2),
    }


# ==========================================
# 6. TEST DIAGNOSTIC CHECK
# ==========================================
def run_test_check(now_ist: datetime):
    print("[TEST MODE] Verifying Telegram & DhanHQ API connectivity...")
    cpr_top, cpr_bot = fetch_prev_day_cpr("13", "IDX_I", "INDEX", now_ist)
    df_nifty = fetch_intraday_5m("13", "IDX_I", "INDEX", now_ist)

    dhan_ok = (not np.isnan(cpr_top)) and (not df_nifty.empty)
    nifty_last = round(float(df_nifty.iloc[-1]["close"]), 2) if not df_nifty.empty else "N/A"
    cpr_str = f"TC: {round(cpr_top, 2)} | BC: {round(cpr_bot, 2)}" if not np.isnan(cpr_top) else "Failed (Check Token)"

    lines = [
        "🧪 <b>TEST ALERT — Supertrend 50% Retest Scanner</b>",
        f"🕒 <b>Time:</b> {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}",
        f"📡 <b>DhanHQ API:</b> {'✅ Connected' if dhan_ok else '❌ Error (Check DHAN_ACCESS_TOKEN)'}",
        f"📈 <b>NIFTY Last 5m Close:</b> {nifty_last}",
        f"📐 <b>NIFTY Prev-Day CPR:</b> {cpr_str}",
        f"⚙️ <b>Rules:</b> Max {MAX_TRADES_PER_DAY}/stock/day | Cutoff 14:15 IST | Target 0.7%",
        "✅ <i>Telegram delivery confirmed!</i>",
    ]
    sent = send_telegram("\n".join(lines))
    print(f"[TEST MODE] Telegram sent={sent}, DhanHQ connected={dhan_ok}")


# ==========================================
# 7. MAIN SCANNER LOOP
# ==========================================
def main():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Starting Supertrend 50% Retest Scanner...")

    if SEND_TEST:
        run_test_check(now_ist)
        return

    # Enforce 09:25 to 14:15 IST entry window (needs at least 2 closed 5m bars: 09:15 & 09:20)
    if now_ist.weekday() >= 5:
        print("Weekend detected. Exiting.")
        return

    minutes_since_midnight = now_ist.hour * 60 + now_ist.minute
    if minutes_since_midnight < (9 * 60 + 25) or minutes_since_midnight > (LAST_ENTRY_HOUR * 60 + LAST_ENTRY_MIN):
        print("Outside active entry window (09:25 - 14:15 IST). Exiting.")
        return

    state = load_state(today_str)
    if not SYMBOLS_FILE.exists():
        raise FileNotFoundError("symbols.csv not found.")

    watchlist = pd.read_csv(SYMBOLS_FILE)
    for _, row in watchlist.iterrows():
        sym = str(row["symbol"]).strip()
        sec_id = str(row["security_id"]).strip()
        seg = str(row["exchange_segment"]).strip()
        instr = str(row["instrument"]).strip()

        if state["counts"].get(sym, 0) >= MAX_TRADES_PER_DAY:
            print(f"[{sym}] Daily cap ({MAX_TRADES_PER_DAY}) reached. Skipping.")
            continue

        try:
            cpr_top, cpr_bot = fetch_prev_day_cpr(sec_id, seg, instr, now_ist)
            time.sleep(0.25)  # Respect DhanHQ rate limit
            df_5m = fetch_intraday_5m(sec_id, seg, instr, now_ist)
            time.sleep(0.25)

            if df_5m.empty:
                print(f"[{sym}] No intraday data returned.")
                continue

            sig = evaluate_signal(sym, df_5m, cpr_top, cpr_bot, now_ist)
            if sig:
                dedup_key = f"{today_str}_{sym}_{sig['side']}_{sig['c2_time']}"
                if dedup_key in state["sent_keys"]:
                    continue

                trade_num = state["counts"].get(sym, 0) + 1
                state["counts"][sym] = trade_num
                state["sent_keys"].append(dedup_key)

                icon = "🟢" if sig["side"] == "CE" else "🔴"
                lines = [
                    f"{icon} <b>BUY {sig['side']} — {sym}</b> (Trade #{trade_num}/{MAX_TRADES_PER_DAY})",
                    f"⏱ <b>Setup Confirmed:</b> {sig['c2_time']} IST bar",
                    f"🎯 <b>Ref Entry:</b> {sig['entry']}",
                    f"✅ <b>Target (0.7%):</b> {sig['tp']}",
                    f"🛑 <b>Stop Loss:</b> {sig['sl']}",
                    f"📊 <b>ADX(14):</b> {sig['adx']} | <b>VWAP:</b> {sig['vwap']}",
                    "⚠️ <i>Square off by 15:15 IST or on Supertrend flip</i>",
                ]
                send_telegram("\n".join(lines))
                print(f"[ALERT SENT] {sym} {sig['side']} @ {sig['entry']}")

        except Exception as e:
            print(f"[ERROR] Failed processing {sym}: {e}")

    save_state(state)
    print("Scan complete.")


if __name__ == "__main__":
    main()
