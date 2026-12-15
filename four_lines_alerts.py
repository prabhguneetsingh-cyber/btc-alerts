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

    if exchange == "bitstamp":
        # Equal wall-clock history for both timeframes, plus warm-up.
        step = tf_seconds(native_tf) * 1000
        end = (ex.milliseconds() // step) * step
        start = ((end - 14 * 86400 * 1000) // step) * step
        raw = []
        cursor = start
        # Bound retry waiting across the entire fetch, not each page.
        deadline = time.monotonic() + 65
        tail_ok = 3 if native_tf == "3m" else 0
        while cursor < end:
            count = min(1000, (end - cursor) // step)
            rows = []
            last_error = None
            for attempt in range(7):
                page_size = min(count, (1000, 1000, 500, 100, 100, 100, 100)[attempt])
                try:
                    batch = ex.fetch_ohlcv(symbol, native_tf, since=cursor, limit=page_size)
                    candidates = sorted({r[0]: r for r in batch if cursor <= r[0] < end}.values(), key=lambda r: r[0])
                    rows = []
                    for row in candidates:
                        if row[0] != cursor + len(rows) * step:
                            break
                        rows.append(row)
                    if rows:
                        break
                    last_error = RuntimeError("No contiguous candle returned")
                except Exception as exc:
                    last_error = exc
                print(f"Bitstamp {native_tf} retry {attempt + 1}/7 at {cursor}: {last_error}", flush=True)
                delay = (2, 4, 8, 10, 10, 10)[min(attempt, 5)]
                if attempt == 6 or time.monotonic() + delay > deadline:
                    break
                time.sleep(delay)
            if not rows:
                missing = (end - cursor) // step
                if raw and 0 < missing <= tail_ok:
                    print(f"Bitstamp {native_tf}: {missing} newest candle(s) unavailable; checking confirmation freshness")
                    break
                raise RuntimeError(f"Incomplete Bitstamp history: {native_tf} at {cursor}") from last_error
            raw.extend(rows)
            cursor = rows[-1][0] + step
        if not raw or any(b[0] - a[0] != step for a, b in zip(raw, raw[1:])):
            raise RuntimeError(f"Gap in Bitstamp {native_tf} history")
        print(f"Bitstamp {native_tf}: {len(raw)} closed candles fetched")
    else:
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

def strategy_entries(df, buy, sell, exits=None):
    """Replay Pine's single-position model; exits are submitted at the close
    after entry, since Pine does not enable calc_on_order_fills.
    Both-hit candles are treated as flat; their P&L is not inferred.
    """
    side = None
    entry = 0.0
    entry_i = -1
    events = []
    for i, row in enumerate(df.itertuples(index=False)):
        if side is not None and i >= entry_i + 2:
            tp = entry * (1 + TP_PCT / 100 if side == "BUY" else 1 - TP_PCT / 100)
            sl = entry * (1 - SL_PCT / 100 if side == "BUY" else 1 + SL_PCT / 100)
            hit_tp = row.high >= tp if side == "BUY" else row.low <= tp
            hit_sl = row.low <= sl if side == "BUY" else row.high >= sl
            if hit_tp or hit_sl:
                if exits is not None:
                    reason = "TP/SL both touched (order unknown)" if hit_tp and hit_sl else "TP" if hit_tp else "SL"
                    exits.append((i, side, entry_i, entry, tp, sl, reason))
                side = None
        signal = "BUY" if buy[i] else "SELL" if sell[i] else None
        if signal is not None and signal != side:
            events.append((i, signal, side))
            side, entry, entry_i = signal, float(row.close), i
    return events


def check(args, symbol: str, tf: str, htf_tf: str) -> None:
    state_file = Path(f".state_{symbol.replace('/', '_')}_{tf}{'_' + TAG if TAG else ''}.json")
    ltf, htf = fetch(args, symbol, tf), fetch(args, symbol, htf_tf)
    if args.source == "ccxt" and args.exchange == "bitstamp":
        if ltf.empty or htf.empty:
            raise RuntimeError("Empty Bitstamp history; no order sent")
        now = pd.Timestamp.now(tz="UTC")
        expected = now.floor(f"{tf_seconds(tf)}s") - pd.Timedelta(seconds=tf_seconds(tf))
        if ltf["time"].iloc[-1] != expected:
            raise RuntimeError("Latest signal candle unavailable or superseded; no order sent")
        if USE_HTF:
            required = ltf["time"].iloc[-1].floor(f"{tf_seconds(htf_tf)}s") - pd.Timedelta(seconds=tf_seconds(htf_tf))
            if htf["time"].iloc[-1] < required:
                raise RuntimeError("Confirmation candles do not reach latest signal candle; no order sent")
    dbg = {}
    buy, sell = compute(ltf, htf, tf_seconds(htf_tf), dbg)
    if args.source == "ccxt" and args.exchange == "bitstamp" and USE_HTF:
        missing = int(np.isnan(dbg["htf_close"][-1000:]).sum())
        print(f"Missing confirmation values in latest 1000 candles: {missing}")
        if missing:
            raise RuntimeError("Incomplete confirmation coverage; no order sent")
    print_debug(symbol, tf, ltf, dbg, buy, sell, DEBUG_ROWS)
    exits = []
    events = strategy_entries(ltf, buy, sell, exits)
    state = {} if DRY_RUN or not state_file.exists() else json.loads(state_file.read_text())
    sent = set(state.get("sent", []))
    exit_sent = set(state.get("exit_sent", []))
    if state.get("last"):
        sent.add(state["last"])
    url, token = os.environ.get("BRIDGE_URL", ""), os.environ.get("BRIDGE_TOKEN", "")
    live = TAG == LIVE_TAG and not DRY_RUN
    now = pd.Timestamp.now(tz="UTC")
    def save():
        if not DRY_RUN:
            state_file.write_text(json.dumps({**state, "sent": sorted(sent)[-100:], "exit_sent": sorted(exit_sent)[-200:], "trade": None}))
    for i, side, previous in events[-10:]:
        print(f"Strategy entry: {ltf['time'].iloc[i]} {side} previous={previous} price={ltf['close'].iloc[i]:.2f}")
    # Replay only confirmed candles for entries. For notifications only,
    # append the current Bitstamp candle with both entry signals disabled.
    exit_frame = ltf
    if args.source == "ccxt" and args.exchange == "bitstamp" and events:
        try:
            import ccxt
            ex = ccxt.bitstamp({"enableRateLimit": True, "timeout": 10000})
            step = tf_seconds(tf) * 1000
            current = (ex.milliseconds() // step) * step
            expected_next = int(ltf["time"].iloc[-1].timestamp() * 1000) + step
            if current == expected_next:
                rows = ex.fetch_ohlcv(symbol, tf, since=current, limit=2)
                row = next((r for r in rows if r[0] == current), None)
                if row is not None:
                    forming = pd.DataFrame([row], columns=["ts", "open", "high", "low", "close", "volume"])
                    forming["time"] = pd.to_datetime(forming["ts"], unit="ms", utc=True)
                    exit_frame = pd.concat([ltf, forming], ignore_index=True)
                    exits = []
                    strategy_entries(exit_frame, np.append(buy, False), np.append(sell, False), exits)
        except Exception as exc:
            print(f"Intrabar exit data unavailable; using closed candles: {type(exc).__name__}")
    exit_now = pd.Timestamp.now(tz="UTC")
    # Notify simulated exits separately; never send an exchange order here.
    # A one-hour catch-up window covers delayed scheduled runs without replaying old history.
    for i, exit_side, entry_i, entry, tp, sl, reason in exits:
        closed = exit_frame["time"].iloc[i] + pd.Timedelta(seconds=tf_seconds(tf))
        forming_exit = i >= len(ltf)
        age_min = (exit_now - closed).total_seconds() / 60
        exit_key = f"{closed.isoformat()}|{exit_side}|{ltf['time'].iloc[entry_i].isoformat()}"
        if not (forming_exit or 0 <= age_min <= 60) or exit_key in exit_sent:
            continue
        msg = (f"STRATEGY {reason} | {exit_side} {symbol} {tf}\n"
               f"Simulated entry: {entry:.2f}\nTP: {tp:.2f} | SL: {sl:.2f}\n"
               f"Candle {'still forming; touch detected' if forming_exit else 'closed'}: {exit_frame['time'].iloc[i].tz_convert('Asia/Kolkata'):%Y-%m-%d %H:%M IST} (open time)\n"
               "Bitstamp candle touch only; NOT a confirmed Delta fill.")
        print(msg)
        if DRY_RUN:
            continue
        if not os.environ.get("TELEGRAM_BOT_TOKEN") or not os.environ.get("TELEGRAM_CHAT_ID"):
            print("Exit alert not sent: Telegram not configured")
            continue
        try:
            telegram(msg)
        except Exception as exc:
            print(f"Exit alert failed: {type(exc).__name__}")
            continue
        exit_sent.add(exit_key)
        save()
    if live:
        if not url or not token:
            raise RuntimeError("Live bridge not configured")
        pos = bridge_position(url, token)
        if pos is None:
            raise RuntimeError("Cannot verify Delta position; no order sent")
        if pos["size"] and not pos["protected"]:
            telegram_safe("WARNING: Delta position has no tracked protection. Check Delta manually.")
            raise RuntimeError("Unprotected position; no new order sent")
        if abs(pos["size"]) > 1:
            raise RuntimeError("Unexpected Delta size; no order sent")
    if not events:
        return
    i, side, previous = events[-1]
    bar = ltf["time"].iloc[i]
    key = str(bar)
    age = (now - bar - pd.Timedelta(seconds=tf_seconds(tf))).total_seconds() / 60
    # Never execute an old entry, or an entry superseded by a later candle.
    if key in sent or age < 0 or age > MAX_AGE_MIN or i != len(ltf) - 1:
        return
    if DRY_RUN:
        print(f"[dry run] actionable strategy entry: {side} {bar}")
        return
    if not live:
        telegram_safe(f"STRATEGY ENTRY {side} {symbol} {tf} {bar}")
        sent.add(key)
        save()
        return
    wanted = 1 if side == "BUY" else -1
    sent.add(key)
    save()
    if not persist_state():
        raise RuntimeError("Could not persist signal; no order sent")
    if pos["size"] == wanted:
        print("Delta already holds requested direction; no order sent")
        return
    sig_id = f"{symbol}-{tf}-{TAG}-{key}"
    if pos["size"]:
        out = bridge_send(url, token, {"action": "close", "side": "sell" if pos["size"] > 0 else "buy", "size": 1, "signal_id": sig_id + "-close"})
        pos = bridge_position(url, token)
        if out["result"] != "ok" or pos is None or pos["size"] != 0:
            telegram_safe("Reversal stopped: Delta closure not confirmed. Check Delta.")
            raise RuntimeError("Closure not confirmed; no new entry")
    out = bridge_send(url, token, {"action": "open", "side": side.lower(), "size": 1, "signal_id": sig_id, "tp_pct": TP_PCT, "sl_pct": SL_PCT})
    pos = bridge_position(url, token)
    if out["result"] == "ok" and pos is not None and pos["size"] == wanted and pos["protected"]:
        telegram_safe(f"STRATEGY ENTRY {side}: Delta position confirmed, size 1, protection tracked. {symbol} {tf}")
    else:
        telegram_safe(f"STRATEGY ENTRY {side}: order/protection not confirmed. Check Delta manually. {out['msg']}")
        raise RuntimeError("Entry or protection not confirmed")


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
