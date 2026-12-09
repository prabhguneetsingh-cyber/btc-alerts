"""
Kraken has no 3-minute candles, so this builds them from 1-minute candles,
then runs your normal four_lines_alerts.py. Keep both files in the same folder.
"""
import four_lines_alerts as alerts

original_fetch = alerts.fetch_ccxt


def fetch_with_3m(exchange, symbol, tf):
    if exchange != "kraken" or tf != "3m":
        return original_fetch(exchange, symbol, tf)
    one_min = original_fetch(exchange, symbol, "1m")
    three_min = (one_min.set_index("time")
                 .resample("3min")
                 .agg({"open": "first", "high": "max", "low": "min",
                       "close": "last", "volume": "sum"})
                 .dropna()
                 .reset_index())
    return three_min.iloc[1:].reset_index(drop=True)  # first candle may be incomplete


alerts.fetch_ccxt = fetch_with_3m

if __name__ == "__main__":
    alerts.main()
