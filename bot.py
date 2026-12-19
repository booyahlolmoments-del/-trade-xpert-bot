import os
import time
import hmac
import json
import hashlib
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import google.generativeai as genai

# --- কনফিগারেশন লোড ---
with open("config.json", "r") as f:
    CONFIG = json.load(f)

API_KEY = os.getenv("DELTA_API_KEY", "")
API_SECRET = os.getenv("DELTA_API_SECRET", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
BASE_URL = CONFIG["exchange_base_url"]

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# --- ডেল্টা এক্সচেঞ্জ API সিগনেচার ---
def generate_signature(method, endpoint, payload=""):
    timestamp = str(int(time.time()))
    signature_data = method + timestamp + endpoint + payload
    signature = hmac.new(
        API_SECRET.encode("utf-8"),
        signature_data.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()
    return {
        "api-key": API_KEY,
        "timestamp": timestamp,
        "signature": signature,
        "Content-Type": "application/json"
    }

def delta_request(method, endpoint, params=None, body=None):
    url = BASE_URL + endpoint
    payload = json.dumps(body) if body else ""
    headers = generate_signature(method, endpoint, payload)
    try:
        if method == "GET":
            res = requests.get(url, headers=headers, params=params, timeout=15)
        elif method == "POST":
            res = requests.post(url, headers=headers, data=payload, timeout=15)
        elif method == "PUT":
            res = requests.put(url, headers=headers, data=payload, timeout=15)
        return res.json()
    except Exception as e:
        print(f"[API Error] {e}")
        return None

# --- ক্যান্ডেল ডেটা আনা ---
def fetch_candles(symbol, resolution="15m", limit=100):
    end_time = int(time.time())
    start_time = end_time - (limit * 15 * 60)
    url = f"{BASE_URL}/v2/history/candles"
    params = {
        "resolution": resolution,
        "symbol": symbol,
        "start": start_time,
        "end": end_time
    }
    res = requests.get(url, params=params, timeout=15).json()
    if not res.get("success") or not res.get("result"):
        return pd.DataFrame()
    df = pd.DataFrame(res["result"])
    df = df.sort_values("time").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df

# --- কিল জোন চেক ---
def get_session_status():
    hour = datetime.now(timezone.utc).hour
    for name, (start, end) in CONFIG["kill_zones_utc"].items():
        if start <= hour <= end:
            return f"KILL_ZONE_{name.upper()}"
    return "NORMAL_24_7"

# --- SMC স্ট্র্যাটেজি লজিক (Sweep + MSS + FVG) ---
def detect_smc_setup(df):
    if len(df) < 25:
        return None

    recent = df.tail(20).reset_index(drop=True)
    curr = recent.iloc[-1]
    prev = recent.iloc[-2]
    prev2 = recent.iloc[-3]

    swing_high = recent["high"].iloc[:-3].max()
    swing_low = recent["low"].iloc[:-3].min()

    # Bullish Setup: Liquidity Sweep below swing low + Bullish close / FVG
    bullish_sweep = (prev["low"] < swing_low or curr["low"] < swing_low) and curr["close"] > swing_low
    bullish_fvg = curr["low"] > prev2["high"]

    # Bearish Setup: Liquidity Sweep above swing high + Bearish close / FVG
    bearish_sweep = (prev["high"] > swing_high or curr["high"] > swing_high) and curr["close"] < swing_high
    bearish_fvg = curr["high"] < prev2["low"]

    entry = curr["close"]

    if bullish_sweep or (curr["close"] > prev["high"] and bullish_fvg):
        sl = min(prev["low"], curr["low"]) * 0.999
        risk_dist = abs(entry - sl)
        if risk_dist == 0:
            return None
        tp = entry + (risk_dist * CONFIG["target_rr_ratio"])
        return {
            "side": "buy",
            "entry": round(entry, 4),
            "sl": round(sl, 4),
            "tp": round(tp, 4),
            "reason": "Bullish SMC (Sweep/FVG)"
        }

    if bearish_sweep or (curr["close"] < prev["low"] and bearish_fvg):
        sl = max(prev["high"], curr["high"]) * 1.001
        risk_dist = abs(sl - entry)
        if risk_dist == 0:
            return None
        tp = entry - (risk_dist * CONFIG["target_rr_ratio"])
        return {
            "side": "sell",
            "entry": round(entry, 4),
            "sl": round(sl, 4),
            "tp": round(tp, 4),
            "reason": "Bearish SMC (Sweep/FVG)"
        }

    return None

# --- AI কাউন্সিল ফিল্টার ---
def ai_council_filter(setup, session, df):
    if not GEMINI_API_KEY:
        return True, "No AI Key - Rule Based Approved"

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        last_5 = df.tail(5)[["open", "high", "low", "close"]].to_dict(orient="records")
        prompt = f"""
        You are an SMC Trading AI Council. Evaluate this trade setup quickly.
        Symbol: {CONFIG['symbol']} | Session: {session}
        Setup: {json.dumps(setup)}
        Last 5 Candles: {json.dumps(last_5)}
        Rule: Keep quality balanced so 1-2 good trades happen daily. Do not reject valid SMC setups unnecessarily.
        Reply ONLY in JSON: {{"approve": true/false, "confidence": 1-10, "note": "short reason"}}
        """
        response = model.generate_content(prompt)
        text = response.text.strip().replace("```json", "").replace("```", "")
        result = json.loads(text)
        return result.get("approve", True), result.get("note", "AI Checked")
    except Exception as e:
        print(f"[AI Fallback] {e}")
        return True, "AI Error - Fallback to SMC Rule"

# --- লট সাইজ ক্যালকুলেশন ---
def calculate_lot_size(symbol, entry, sl):
    if symbol.upper() == "LINKUSD":
        return CONFIG["linkusd_fixed_lot"]

    risk_usd = CONFIG["risk_per_trade_inr"] / CONFIG["usd_to_inr"]
    price_diff = abs(entry - sl)
    if price_diff <= 0:
        return 1
    lot = max(1, int(risk_usd / price_diff))
    return lot

# --- প্রোডাক্ট আইডি বের করা ---
def get_product_id(symbol):
    res = requests.get(f"{BASE_URL}/v2/products/{symbol}", timeout=15).json()
    if res.get("success"):
        return res["result"]["id"]
    return None

# --- ওপেন পজিশন ও ট্রেলিং স্টপ লস ---
def manage_open_positions(product_id, current_price):
    res = delta_request("GET", "/v2/positions", params={"product_id": product_id})
    if not res or not res.get("success") or not res.get("result"):
        return False

    pos = res["result"]
    size = float(pos.get("size", 0))
    if size == 0:
        return False

    entry_price = float(pos.get("entry_price", 0))
    is_long = size > 0
    print(f"[Open Position] Size: {size} | Entry: {entry_price} | Current: {current_price}")

    # ট্রেলিং স্টপ লস লজিক (১:১ রিওয়ার্ড পার হলে ব্রেক-ইভেনে বা প্রফিটে ট্রেইল)
    if CONFIG["trailing_sl"]["enabled"]:
        profit_pct = ((current_price - entry_price) / entry_price) if is_long else ((entry_price - current_price) / entry_price)
        if profit_pct > 0.004:  # ০.৪% মুভ করলে SL ট্রেইল হবে
            new_sl = round(entry_price * (1.001 if is_long else 0.999), 4)
            print(f"[Trailing SL] Moving SL to {new_sl}")
            # এখানে ডেল্টা এক্সচেঞ্জের ব্র্যাকেট অর্ডার এডিট এপিআই কল হবে
            delta_request("PUT", "/v2/orders/bracket", body={
                "product_id": product_id,
                "stop_loss_order": {"stop_price": str(new_sl)}
            })
    return True

# --- ট্রেড লগ সেভ (ড্যাশবোর্ডের জন্য) ---
def save_log(status, details):
    log_entry = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "symbol": CONFIG["symbol"],
        "status": status,
        "details": details
    }
    logs = []
    if os.path.exists("trade_log.json"):
        try:
            with open("trade_log.json", "r") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.insert(0, log_entry)
    with open("trade_log.json", "w") as f:
        json.dump(logs[:30], f, indent=2)

# --- মেইন ফাংশন ---
def run_bot():
    symbol = CONFIG["symbol"]
    df = fetch_candles(symbol, CONFIG["timeframe"])
    if df.empty:
        save_log("ERROR", "Failed to fetch candles")
        return

    current_price = df.iloc[-1]["close"]
    product_id = get_product_id(symbol)
    if not product_id:
        save_log("ERROR", f"Product ID not found for {symbol}")
        return

    # আগে থেকে পজিশন ওপেন থাকলে শুধু ট্রেলিং SL ম্যানেজ করবে
    if API_KEY and API_SECRET:
        has_position = manage_open_positions(product_id, current_price)
        if has_position:
            save_log("TRAILING", f"Managing open position at {current_price}")
            return

    # নতুন SMC সেটআপ খোঁজা
    setup = detect_smc_setup(df)
    if not setup:
        save_log("SCANNING", f"No SMC setup at {current_price}")
        return

    session = get_session_status()
    approved, ai_note = ai_council_filter(setup, session, df)

    if not approved:
        save_log("REJECTED_BY_AI", f"{setup['reason']} | {ai_note}")
        return

    lot_size = calculate_lot_size(symbol, setup["entry"], setup["sl"])

    if not API_KEY or not API_SECRET:
        save_log("PAPER_SIGNAL", f"{setup['side'].upper()} {lot_size} lot @ {setup['entry']} | SL: {setup['sl']} | TP: {setup['tp']} | {ai_note}")
        return

    # ডেল্টা এক্সচেঞ্জে অর্ডার প্লেস
    order_body = {
        "product_id": product_id,
        "size": lot_size,
        "side": setup["side"],
        "order_type": "market_order",
        "bracket_stop_loss_price": str(setup["sl"]),
        "bracket_take_profit_price": str(setup["tp"])
    }
    res = delta_request("POST", "/v2/orders", body=order_body)
    save_log("TRADE_EXECUTED", f"{setup['side'].upper()} {lot_size} lot | Resp: {str(res)[:120]}")

if __name__ == "__main__":
    run_bot()
