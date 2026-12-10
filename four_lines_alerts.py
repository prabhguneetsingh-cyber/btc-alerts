#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

np.seterr(divide="ignore", invalid="ignore")

# ==================================================
# SETTINGS
# ==================================================

LEN1, LEN2, LEN3, LEN4 = 5, 11, 14, 33
ADX_LEN = 20
MIN_ADX = 22.0
USE_HTF = True
USE_ADX = True
TP_PCT = 1.0
SL_PCT = 1.0
COOLDOWN = 4
LOOKBACK = 6
DRY_RUN = False
DEBUG_ROWS = 12
TAG = ""
BARS = 1000

# Only the run with this tag talks to the Delta bridge (name kept on purpose,
# it is the same name on the bridge server).
LIVE_TAG = "DO-NOT-TRADE"
MAX_AGE_MIN = 7        # only open a new order if the signal candle closed this recently
BRIDGE_TIMEOUT = 30    # seconds to wait for ONE answer from the bridge
BRIDGE_RETRIES = 2     # extra tries when the bridge gives no clear answer (safe: the bridge never orders the same signal twice)
BRIDGE_RETRY_WAIT = 4  # seconds between those tries
ERRORS = 0             # counts failed checks so the workflow run can go red

UNITS = {"m": 60, "h": 3600, "d": 86400}


def px(x: float) -> str:
    return f"{x:.2f}" if x >= 100 else f"{x:.5g}"


def tf_seconds(tf: str) -> int:
    return int(tf[:-1]) * UNITS[tf[-1]]


# ==================================================
# INDICATOR CALCULATIONS
# ==================================================

def adaptive(close: pd.Series, length: int) -> pd.Series:
    change = (close - close.shift(length)).abs()
    vol = close.diff().abs().rolling(length).sum()
    eff = (change / vol.where(vol > 0)).fillna(0.0)

    fast, slow = 2.0 / 3.0, 2.0 / 31.0

    sc = ((eff * (fast - slow) + slow) ** 2).to_numpy(float)

    c = close.to_numpy(float)
    out = np.empty(len(c))
    out[0] = c[0]

    for i in range(1, len(c)):
        out[i] = out[i - 1] + sc[i] * (c[i] - out[i - 1])

    return pd.Series(out, index=close.index)


def rma(x, n: int) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)

    valid = np.flatnonzero(~np.isnan(x))

    if len(valid) < n:
        return out

    start = valid[0] + n - 1
    out[start] = x[valid[0]:start + 1].mean()

    for i in range(start + 1, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n

    return out


def dmi(df: pd.DataFrame, n: int):
    h, l, c = df["high"], df["low"], df["close"]

    up, down = h.diff(), -l.diff()

    plus_dm = np.where(
        up.isna(),
        np.nan,
        np.where((up > down) & (up > 0), up, 0.0)
    )

    minus_dm = np.where(
        down.isna(),
        np.nan,
        np.where((down > up) & (down > 0), down, 0.0)
    )

    pc = c.shift()

    tr = pd.concat(
        [h - l, (h - pc).abs(), (l - pc).abs()],
        axis=1
    ).max(axis=1)

    trur = rma(tr, n)

    plus = pd.Series(
        100 * rma(plus_dm, n) / trur,
        index=df.index
    ).ffill()

    minus = pd.Series(
        100 * rma(minus_dm, n) / trur,
        index=df.index
    ).ffill()

    s = plus + minus

    dx = (plus - minus).abs() / s.where(s != 0, 1.0)

    adx = 100 * rma(dx.to_numpy(), n)

    return plus.to_numpy(), minus.to_numpy(), adx


def compute(
    df: pd.DataFrame,
    htf: pd.DataFrame,
    htf_sec: int,
    details: dict = None
):
    c = df["close"]

    l1, l2, l3, l4 = (
        adaptive(c, n)
        for n in (LEN1, LEN2, LEN3, LEN4)
    )

    bull_stack = (
        (l1 > l2) &
        (l2 > l3) &
        (l3 > l4)
    ).to_numpy()

    bear_stack = (
        (l1 < l2) &
        (l2 < l3) &
        (l3 < l4)
    ).to_numpy()

    bull_slope = (
        (l1 > l1.shift()) &
        (l2 > l2.shift()) &
        (l3 > l3.shift()) &
        (l4 > l4.shift())
    ).to_numpy()

    bear_slope = (
        (l1 < l1.shift()) &
        (l2 < l2.shift()) &
        (l3 < l3.shift()) &
        (l4 < l4.shift())
    ).to_numpy()

    h = htf.copy()
    h["line"] = adaptive(h["close"], LEN4)
    h["avail"] = (h["time"] + pd.Timedelta(seconds=htf_sec))

    left = pd.DataFrame({
        "time": df["time"].astype("datetime64[ns, UTC]")
    })

    right = h[["avail", "close", "line"]].copy()
    right["avail"] = right["avail"].astype("datetime64[ns, UTC]")

    m = pd.merge_asof(
        left,
        right,
        left_on="time",
        right_on="avail",
        direction="backward"
    )

    htf_bull = (m["close"] > m["line"]).to_numpy()
    htf_bear = (m["close"] < m["line"]).to_numpy()

    htf_buy_ok = (not USE_HTF) | htf_bull
    htf_sell_ok = (not USE_HTF) | htf_bear

    plus, minus, adx = dmi(df, ADX_LEN)
    adx_ok = (not USE_ADX) | (adx >= MIN_ADX)

    cross_up = ((c > l2) & (c.shift() <= l2.shift())).to_numpy()
    cross_dn = ((c < l2) & (c.shift() >= l2.shift())).to_numpy()

    buy_setup = (
        cross_up &
        bull_stack &
        bull_slope &
        (plus > minus) &
        adx_ok &
        htf_buy_ok
    )

    sell_setup = (
        cross_dn &
        bear_stack &
        bear_slope &
        (minus > plus) &
        adx_ok &
        htf_sell_ok
    )

    n = len(df)
    buy = np.zeros(n, bool)
    sell = np.zeros(n, bool)
    last = None

    for i in np.flatnonzero(buy_setup | sell_setup):
        if last is None or i - last > COOLDOWN:
            if buy_setup[i]:
                buy[i] = True
            else:
                sell[i] = True
            last = i

    if details is not None:
        details.update(
            l2=l2.to_numpy(),
            cross_up=cross_up,
            cross_dn=cross_dn,
            bull_stack=bull_stack,
            bear_stack=bear_stack,
            bull_slope=bull_slope,
            bear_slope=bear_slope,
            plus=plus,
            minus=minus,
            adx=adx,
            htf_bull=htf_bull,
            htf_bear=htf_bear,
            htf_close=m["close"].to_numpy(),
            htf_line=m["line"].to_numpy()
        )

    return buy, sell


# ==================================================
# DATA SOURCES
# ==================================================

def closed_only(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    keep = (df["time"] + pd.Timedelta(seconds=tf_seconds(tf)) <= now)
    return df[keep].reset_index(drop=True)


def aggregate_3m(df: pd.DataFrame) -> pd.DataFrame:
    d = closed_only(df, "1m")
    d = d.sort_values("time").drop_duplicates("time")
    d = d.set_index("time")
    groups = d.resample("3min", origin="epoch")
    bars = groups.agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    })
    bars = bars.loc[groups["close"].count() == 3].dropna().reset_index()
    bars = closed_only(bars, "3m")

    if len(bars) < 150:
        raise RuntimeError("Insufficient complete 3-minute history")
    return bars


def fetch_ccxt(exchange: str, symbol: str, tf: str) -> pd.DataFrame:
    import ccxt
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    native_tf = "1m" if tf == "3m" and exchange == "kraken" else tf
    limit = 720 if native_tf == "1m" and tf == "3m" else BARS

    raw = ex.fetch_ohlcv(symbol, native_tf, limit=limit)
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)

    if tf == "3m" and exchange == "kraken":
        return aggregate_3m(df)
    return df


def fetch_yf(symbol: str, tf: str) -> pd.DataFrame:
    import yfinance as yf
    interval = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1d": "1d"}[tf]
    period = {"1m": "7d", "5m": "59d", "15m": "59d", "30m": "59d", "60m": "730d", "1d": "5y"}[interval]

    df = yf.download(symbol, interval=interval, period=period, auto_adjust=False, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower).reset_index()
    df["time"] = pd.to_datetime(df.iloc[:, 0], utc=True)

    return df[["time", "open", "high", "low", "close"]].dropna().tail(BARS)


def fetch_twelvedata(symbol: str, tf: str) -> pd.DataFrame:
    key = os.environ.get("TWELVEDATA_API_KEY")
    if not key:
        raise RuntimeError("TWELVEDATA_API_KEY is not set")

    interval = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1day"}[tf]

    try:
        r = requests.get(
            "https://api.twelvedata.com/time_series",
            params={"symbol": symbol, "interval": interval, "outputsize": BARS, "timezone": "UTC", "apikey": key},
            timeout=20
        )
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        raise RuntimeError(f"Twelve Data request failed ({type(e).__name__})") from None

    if data.get("status") == "error" or "values" not in data:
        raise RuntimeError(f"Twelve Data: {data.get('message', 'no data returned')}")

    df = pd.DataFrame(data["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    return df[["time", "open", "high", "low", "close"]].sort_values("time").reset_index(drop=True)


_CACHE = {}

def fetch(args, symbol: str, tf: str) -> pd.DataFrame:
    k = (args.source, args.exchange, symbol, tf)
    if k not in _CACHE:
        if args.source == "ccxt":
            df = fetch_ccxt(args.exchange, symbol, tf)
        elif args.source == "twelvedata":
            df = fetch_twelvedata(symbol, tf)
        else:
            df = fetch_yf(symbol, tf)
        _CACHE[k] = closed_only(df, tf)
    return _CACHE[k]


# ==================================================
# TELEGRAM NOTIFICATIONS
# ==================================================

def telegram(text: str) -> None:
    if DRY_RUN:
        print("[dry run] would send:\n" + text.replace("\n", "\n    "))
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chats = os.environ.get("TELEGRAM_CHAT_ID", "")
    chat_ids = [c.strip() for c in chats.split(",") if c.strip()]

    if not token or not chat_ids:
        print("[Telegram not configured]\n" + text)
        return

    delivered = 0
    for chat in chat_ids:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat, "text": text},
                timeout=15
            )
            if r.ok:
                delivered += 1
            else:
                print(f"Telegram: could not send to chat ending ...{chat[-3:]} (HTTP {r.status_code})")
        except requests.RequestException as e:
            print(f"Telegram: could not send to chat ending ...{chat[-3:]} ({type(e).__name__})")

    if delivered == 0:
        raise RuntimeError("Telegram: the message could not be delivered to any chat")


def telegram_safe(text: str) -> None:
    """Telegram must never be able to stop an order or a state save."""
    try:
        telegram(text)
    except Exception as e:
        print(f"Telegram failed: {e}")


# ==================================================
# STATE LOCKING (so a crash can never cause a repeat order)
# ==================================================

def persist_state() -> bool:
    """On GitHub Actions: commit and push the .state_*.json files RIGHT NOW.
    Returns True if the state is safely stored (or we are not on Actions)."""
    if DRY_RUN or os.environ.get("GITHUB_ACTIONS") != "true":
        return True

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, timeout=60)

    try:
        files = [str(p) for p in Path(".").glob(".state_*.json")]
        if not files:
            return True

        git("config", "user.name", "alerts-bot")
        git("config", "user.email", "alerts-bot@users.noreply.github.com")
        git("add", "--", *files)

        if git("diff", "--cached", "--quiet").returncode == 0:
            return True  # nothing new to store

        if git("commit", "-m", "update alert state").returncode != 0:
            return False

        for _ in range(3):
            git("pull", "--rebase")
            if git("push").returncode == 0:
                return True
            time.sleep(2)
    except Exception as e:
        print(f"State lock failed: {type(e).__name__}")
    return False


# ==================================================
# DELTA BRIDGE
# ==================================================
# The bridge (bridge.py on the server) never orders the same signal_id twice once an order MAY exist,
# so asking again after a timeout is safe. Every answer is boiled down to one of three results:
#   "ok"       the order/close was handled (now or earlier)
#   "rejected" the bridge said no, nothing was ordered
#   "unknown"  no clear answer (timeout / server error): an order MAY exist

def bridge_base(url: str) -> str:
    """BRIDGE_URL ends in /trade; the other bridge endpoints live next to it."""
    u = url.rstrip("/")
    return u[: -len("/trade")] if u.endswith("/trade") else u


def bridge_post(url: str, token: str, payload: dict) -> dict:
    """One call to the bridge. Returns {"result": "ok" | "rejected" | "unknown", "msg": text for Telegram}.
    The run log is public, so only the HTTP code and a one-word status are printed here;
    the bridge's own message goes to Telegram only."""
    try:
        r = requests.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=BRIDGE_TIMEOUT,
        )
    except requests.RequestException as e:
        print(f"Delta bridge error: {type(e).__name__}")
        return {"result": "unknown", "msg": f"no answer from the bridge ({type(e).__name__})"}

    try:
        body = r.json() if r.content else {}
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    status = "".join(ch for ch in str(body.get("status", "")) if ch.isalnum())[:20]
    msg = str(body.get("message", ""))[:200]
    print(f"Delta bridge: HTTP {r.status_code} status={status or '-'}")

    if r.status_code == 409:
        # the bridge has seen this signal_id before: use what it stored about it
        if body.get("stage") == "done":
            stored = body.get("result") or {}
            st = str(stored.get("status", "success"))
            if st in ("success", "flat"):
                return {"result": "ok", "msg": "already handled earlier"}
            return {"result": "rejected", "msg": str(stored.get("message", ""))[:200]}
        return {"result": "unknown", "msg": "an order for this signal may exist, outcome not known"}
    if r.ok:
        return {"result": "ok", "msg": msg}
    if 400 <= r.status_code < 500:
        return {"result": "rejected", "msg": msg or f"HTTP {r.status_code}"}
    return {"result": "unknown", "msg": msg or f"HTTP {r.status_code}"}


def bridge_send(url: str, token: str, payload: dict) -> dict:
    """bridge_post, asked again a couple of times while the answer is 'unknown'."""
    out = bridge_post(url, token, payload)
    for n in range(BRIDGE_RETRIES):
        if out["result"] != "unknown":
            break
        print(f"Delta bridge: no clear answer, asking again in {BRIDGE_RETRY_WAIT}s ({n + 1}/{BRIDGE_RETRIES})")
        time.sleep(BRIDGE_RETRY_WAIT)
        out = bridge_post(url, token, payload)
    return out


def bridge_position(url: str, token: str):
    """What Delta really holds right now. Returns {"size": signed int, "protected": bool} or None if unreachable.
    "protected" = the bridge is tracking TP/SL orders for it."""
    try:
        r = requests.get(
            bridge_base(url) + "/position",
            headers={"Authorization": f"Bearer {token}"},
            timeout=BRIDGE_TIMEOUT,
        )
        if not r.ok:
            print(f"Delta bridge position check: HTTP {r.status_code}")
            return None
        b = r.json()
        return {"size": int(b["size"]), "protected": int(b.get("tracked_orders", 0)) > 0}
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        print(f"Delta bridge position check failed: {type(e).__name__}")
        return None


def after_failed_open(url: str, token: str, side: str, out: dict, signal_id: str):
    """The open order did not come back 'ok'. Ask Delta what really happened.
    Returns (live, telegram_text): live False = no real position (forget the trade),
    True = a real position exists, None = could not find out (keep the trade so an opposite signal still closes it)."""
    kind = "rejected the order" if out["result"] == "rejected" else "gave no clear answer"
    why = f" ({out['msg']})" if out["msg"] else ""
    head = f"ORDER {side} on Delta: the bridge {kind}{why}."

    pos = bridge_position(url, token)
    if pos is None:
        return None, head + "\nCould not check Delta either. CHECK DELTA before doing anything. Not retried."
    if pos["size"] == 0:
        return False, head + "\nDelta is FLAT: no order exists. A later signal can still enter."

    held = f"{'long' if pos['size'] > 0 else 'short'} of {abs(pos['size'])}"
    if (pos["size"] > 0) != (side == "BUY"):
        return False, head + f"\nWARNING: Delta holds a {held}, the OPPOSITE side. Check it manually."
    if pos["protected"]:
        return True, head + f"\nBut Delta shows the {held} IS open, with its TP/SL orders in place."

    # the position exists but the bridge has no TP/SL for it: ask the bridge to add them now
    prot = bridge_send(url, token, {
        "action": "protect",
        "signal_id": f"{signal_id}-protect",
        "tp_pct": TP_PCT,
        "sl_pct": SL_PCT,
    })
    if prot["result"] == "ok":
        return True, head + f"\nDelta shows the {held} IS open. It had no TP/SL, so the bridge added them now."
    return True, head + f"\nDelta shows the {held} IS open WITHOUT TP/SL and adding them failed. CHECK DELTA NOW."


# ==================================================
# DEBUG LOGS
# ==================================================

def print_debug(symbol: str, tf: str, ltf: pd.DataFrame, d: dict, buy, sell, rows: int = 12) -> None:
    tf_sec = tf_seconds(tf)
    n = len(ltf)

    print(f"--- debug {symbol} {tf}: candle CLOSE time in UTC ---")
    print("close | price | line2 | cross | stack | slope | DI | adx | htf | htfClose | htfLine | signal")

    for i in range(max(0, n - rows), n):
        t = ltf["time"].iloc[i] + pd.Timedelta(seconds=tf_sec)
        cross = "UP" if d["cross_up"][i] else "DN" if d["cross_dn"][i] else "-"
        stack = "B" if d["bull_stack"][i] else "S" if d["bear_stack"][i] else "-"
        slope = "B" if d["bull_slope"][i] else "S" if d["bear_slope"][i] else "-"
        di = "P>M" if d["plus"][i] > d["minus"][i] else "M>P"
        htf = "B" if d["htf_bull"][i] else "S" if d["htf_bear"][i] else "-"
        sig = "BUY" if buy[i] else "SELL" if sell[i] else "-"

        print(
            f"{t:%H:%M} | {ltf['close'].iloc[i]:<9.1f} | {d['l2'][i]:<9.1f} | "
            f"{cross:<5} | {stack:<5} | {slope:<5} | {di} | {d['adx'][i]:<4.1f} | "
            f"{htf:<3} | {d['htf_close'][i]:<9.1f} | {d['htf_line'][i]:<9.1f} | {sig}"
        )


# ==================================================
# SIGNAL AND TRADE TRACKING
# ==================================================

def check(args, symbol: str, tf: str, htf_tf: str) -> None:
    tag_txt = f" {TAG}" if TAG else ""
    state_file = Path(f".state_{symbol.replace('/', '_')}_{tf}{'_' + TAG if TAG else ''}.json")

    ltf = fetch(args, symbol, tf)
    htf = fetch(args, symbol, htf_tf)
    dbg = {}

    buy, sell = compute(ltf, htf, tf_seconds(htf_tf), dbg)
    print_debug(symbol, tf, ltf, dbg, buy, sell, DEBUG_ROWS)

    state = {} if DRY_RUN or not state_file.exists() else json.loads(state_file.read_text())
    sent = set(state.get("sent", []))
    if state.get("last"):
        sent.add(state["last"])

    trade = state.get("trade")

    def save():
        if DRY_RUN:
            return
        state_file.write_text(json.dumps({"sent": sorted(sent)[-20:], "trade": trade}))

    def lock() -> bool:
        """Save the state and push it to GitHub before any order goes out."""
        save()
        return persist_state()

    is_live_run = (TAG == LIVE_TAG)
    bridge_url = os.environ.get("BRIDGE_URL", "")
    bridge_token = os.environ.get("BRIDGE_TOKEN", "")
    bridge_ready = is_live_run and not DRY_RUN and bool(bridge_url) and bool(bridge_token)

    tf_sec = tf_seconds(tf)
    now = pd.Timestamp.now(tz="UTC")
    n = len(ltf)
    price_now = float(ltf["close"].iloc[-1])
    keys = [str(t) for t in ltf["time"]]

    hi = ltf["high"].to_numpy(float)
    lo = ltf["low"].to_numpy(float)
    cl = ltf["close"].to_numpy(float)

    start = max(0, n - LOOKBACK)
    trade_idx = -1

    if trade:
        if trade["bar"] in keys:
            trade_idx = keys.index(trade["bar"])
            start = min(start, trade_idx + 1)
        else:
            print("Open trade dropped: its entry candle is no longer in the loaded data")
            trade = None
            save()

    for i in range(start, n):
        bar_open = ltf["time"].iloc[i]
        bar_close = bar_open + pd.Timedelta(seconds=tf_sec)
        age_min = max(0.0, (now - bar_close).total_seconds() / 60)
        when = f"candle closed {age_min:.0f} min ago ({bar_close:%H:%M} UTC)"

        # ------------------------------------------
        # CHECK TAKE PROFIT AND STOP LOSS
        # (the real TP/SL live on Delta; this only updates the script's own record)
        # ------------------------------------------
        if trade is not None and i > trade_idx:
            is_long = trade["side"] == "BUY"
            hit_tp = hi[i] >= trade["tp"] if is_long else lo[i] <= trade["tp"]
            hit_sl = lo[i] <= trade["sl"] if is_long else hi[i] >= trade["sl"]

            if hit_tp or hit_sl:
                if hit_tp and hit_sl:
                    head = "TP AND SL BOTH TOUCHED IN ONE CANDLE (order unknown, check your chart)"
                    result = ""
                elif hit_tp:
                    head = "TAKE PROFIT HIT"
                    result = f"\nResult: +{TP_PCT}%"
                else:
                    head = "STOP LOSS HIT"
                    result = f"\nResult: -{SL_PCT}%"

                telegram_safe(
                    f"{head} ({trade['side']})\n"
                    f"{symbol} ({tf}{tag_txt})\n"
                    f"Entry {px(trade['entry'])} | TP {px(trade['tp'])} | SL {px(trade['sl'])}\n"
                    f"Hit on the {when}{result}"
                )
                trade = None
                save()

        # ------------------------------------------
        # CHECK NEW SIGNAL
        # ------------------------------------------
        side = "BUY" if buy[i] else "SELL" if sell[i] else None
        if side is None:
            continue

        # ------------------------------------------
        # OPPOSITE SIGNAL EXIT
        # ------------------------------------------
        if trade is not None and i > trade_idx and trade["side"] != side:
            old = trade
            pnl = (cl[i] / old["entry"] - 1) * 100
            if old["side"] == "SELL":
                pnl = -pnl

            # forget the old trade and lock that BEFORE any close order goes out
            trade = None
            locked = lock()

            telegram_safe(
                f"OPPOSITE SIGNAL - strategy closes the {old['side']} ({symbol} {tf}{tag_txt})\n"
                f"Entry {px(old['entry'])}, closed at {px(cl[i])}\n"
                f"Result: {pnl:+.2f}%\n"
                f"{when[0].upper() + when[1:]}"
            )

            # close the real Delta position, only if this script really opened one
            if bridge_ready and old.get("live"):
                if not locked:
                    telegram_safe(
                        f"CLOSE NOT SENT to Delta for the {old['side']}: could not lock state. "
                        f"Close it manually."
                    )
                else:
                    close_side = "sell" if old["side"] == "BUY" else "buy"
                    out = bridge_send(bridge_url, bridge_token, {
                        "action": "close",
                        "side": close_side,
                        "size": 1,
                        "reduce_only": True,
                        "signal_id": f"{symbol}-{tf}-{TAG}-{bar_open}-close",
                    })
                    if out["result"] == "ok":
                        telegram_safe(f"CLOSE SENT to Delta for the {old['side']} ({symbol} {tf}).")
                    else:
                        why = f" ({out['msg']})" if out["msg"] else ""
                        pos = bridge_position(bridge_url, bridge_token)
                        if pos is not None and pos["size"] == 0:
                            telegram_safe(
                                f"CLOSE for the {old['side']}: the bridge gave no clear answer{why}, "
                                f"but Delta is FLAT now, so it is closed."
                            )
                        elif pos is not None:
                            held = f"{'long' if pos['size'] > 0 else 'short'} of {abs(pos['size'])}"
                            telegram_safe(
                                f"CLOSE NOT CONFIRMED for the {old['side']}{why}: Delta still holds a {held}. "
                                f"CLOSE IT MANUALLY."
                            )
                        else:
                            telegram_safe(
                                f"CLOSE STATUS UNKNOWN for the {old['side']}{why}, and Delta could not be checked. "
                                f"Check Delta manually before trusting the next order."
                            )

        # ------------------------------------------
        # DUPLICATE ALERT PROTECTION
        # ------------------------------------------
        key = str(bar_open)
        if key in sent or i < n - LOOKBACK:
            continue

        price = cl[i]

        if side == "BUY":
            tp = price * (1 + TP_PCT / 100)
            sl = price * (1 - SL_PCT / 100)
        else:
            tp = price * (1 - TP_PCT / 100)
            sl = price * (1 + SL_PCT / 100)

        moved = (price_now / price - 1) * 100
        note = ""
        if trade is not None:
            note = f"\nNote: a {trade['side']} from earlier is still open (the strategy ignores repeat signals)"

        # ------------------------------------------
        # SEND TELEGRAM ALERT (a Telegram failure must not block the order)
        # ------------------------------------------
        telegram_safe(
            f"FOUR LINE SYSTEM {side}\n"
            f"{symbol} ({tf}{tag_txt})\n"
            f"Signal {when}\n"
            f"Entry ~ {px(price)}\n"
            f"Price now ~ {px(price_now)} ({moved:+.2f}% since entry)\n"
            f"TP {px(tp)} (+{TP_PCT}%)\n"
            f"SL {px(sl)} (-{SL_PCT}%){note}"
        )

        # ------------------------------------------
        # DECIDE IF A DELTA ORDER SHOULD GO OUT
        # ------------------------------------------
        skip = None
        if is_live_run:
            if DRY_RUN:
                skip = "dry run"
            elif not bridge_url or not bridge_token:
                skip = "bridge is not configured"
            elif trade is not None:
                skip = f"a {trade['side']} is already open, so the strategy ignores this repeat"
            elif age_min > MAX_AGE_MIN:
                skip = f"the signal is {age_min:.0f} min old"

        # mark this signal as handled first, so it can never fire twice
        sent.add(key)
        opened_here = False
        if trade is None:
            trade = {
                "side": side,
                "entry": price,
                "tp": tp,
                "sl": sl,
                "bar": key,
                "live": False,
            }
            trade_idx = i
            opened_here = True

        if not is_live_run:
            save()
            continue

        if skip is None:
            # lock state to GitHub BEFORE the order, so a crash can't repeat it
            if not lock():
                skip = "could not lock state, so the order was not risked"

        if skip is not None:
            print(f"Delta bridge: no order ({skip})")
            if opened_here and bridge_ready:
                # no order went out, so there is no real trade: do not let a phantom trade block later signals
                trade = None
                skip += ". A later signal can still enter"
            save()
            if not DRY_RUN and bridge_url and bridge_token:
                telegram_safe(f"NO ORDER placed on Delta for this {side}: {skip}.")
            continue

        sig_id = f"{symbol}-{tf}-{TAG}-{key}"
        out = bridge_send(bridge_url, bridge_token, {
            "side": "buy" if side == "BUY" else "sell",
            "size": 1,
            "signal_id": sig_id,
            "tp_pct": TP_PCT,
            "sl_pct": SL_PCT,
        })

        if out["result"] == "ok":
            if opened_here:
                trade["live"] = True
            telegram_safe(f"ORDER SENT to Delta: {side} (size 1) for {symbol} {tf}.")
        else:
            # no clear "ok": ask Delta what really happened instead of guessing
            live, text = after_failed_open(bridge_url, bridge_token, side, out, sig_id)
            if live is False:
                if opened_here:
                    trade = None  # nothing real is open: later signals may enter
            elif opened_here:
                trade["live"] = True  # open, or not known: keep it so an opposite signal still tries to close it
            telegram_safe(text)

        save()


# ==================================================
# MAIN CONFIGURATION
# ==================================================

def main() -> None:
    global LEN1, LEN2, LEN3, LEN4
    global ADX_LEN, MIN_ADX, TP_PCT, SL_PCT
    global COOLDOWN, LOOKBACK, USE_HTF, USE_ADX
    global DRY_RUN, DEBUG_ROWS, TAG, ERRORS

    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["ccxt", "twelvedata", "yf"], default="ccxt")
    p.add_argument("--exchange", default="binance")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--tf", default="5m,15m")
    p.add_argument("--htf", default="15m")
    p.add_argument("--lens", default="5,11,14,33")
    p.add_argument("--adx-len", type=int, default=20)
    p.add_argument("--min-adx", type=float, default=22.0)
    p.add_argument("--tp", type=float, default=1.0)
    p.add_argument("--sl", type=float, default=1.0)
    p.add_argument("--cooldown", type=int, default=4)
    p.add_argument("--lookback", type=int, default=6)
    p.add_argument("--no-htf", action="store_true")
    p.add_argument("--no-adx", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--debug-rows", type=int, default=12)
    p.add_argument("--poll", type=int, default=60)
    p.add_argument("--once", action="store_true")
    p.add_argument("--ping", action="store_true")

    args = p.parse_args()

    LEN1, LEN2, LEN3, LEN4 = [int(x) for x in args.lens.split(",")]
    ADX_LEN = args.adx_len
    MIN_ADX = args.min_adx
    TP_PCT = args.tp
    SL_PCT = args.sl
    COOLDOWN = args.cooldown
    LOOKBACK = args.lookback
    USE_HTF = not args.no_htf
    USE_ADX = not args.no_adx
    DRY_RUN = args.dry_run
    DEBUG_ROWS = args.debug_rows
    TAG = args.tag.strip()

    if args.ping:
        telegram("Four Line alerts: test message OK")
        return

    symbols = [x.strip() for x in args.symbol.split(",")]
    tfs = [x.strip() for x in args.tf.split(",")]

    print(f"Watching {symbols} on {tfs} (HTF {args.htf}) via {args.source}. Ctrl+C to stop.")

    while True:
        _CACHE.clear()
        for symbol in symbols:
            for tf in tfs:
                try:
                    check(args, symbol, tf, args.htf)
                except Exception as e:
                    ERRORS += 1
                    print(f"error {symbol} {tf}:", e)

        if args.once:
            break

        time.sleep(args.poll)

    # make failures visible: the run goes red instead of looking like "no signals"
    if ERRORS:
        sys.exit(1)


if __name__ == "__main__":
    main()
