"""Build the Session 6 (trading rules and risk) student data kits -> data/kits/

    py scripts/build_kit_s6.py            # from the latest monthly refresh in data/ (default)
    py scripts/build_kit_s6.py --class    # from the frozen class snapshot

rules_data_s6.csv   daily adjusted closes (dividends reinvested), US dollars, from 1993, on the
                    New York Stock Exchange calendar (Bitcoin is sampled on those days, so its
                    weekend moves land on Monday), plus a T-bill value index and the T-bill rate.
us_market_1926_s6.csv  the whole US stock market with dividends (Ken French / CRSP, daily from
                    July 1926) and one-month T-bills: the 100-year "how much can I lose" file.

Both are rebuilt by the monthly data-refresh job and served by GitHub raw with permissive CORS
headers, so a page that students build with their AI can fetch them directly:
    https://raw.githubusercontent.com/jose-suarezlledo/dis_lab/main/data/kits/rules_data_s6.csv
    https://raw.githubusercontent.com/jose-suarezlledo/dis_lab/main/data/kits/us_market_1926_s6.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import data  # noqa: E402
from engine.portfolio import cash_from_rate  # noqa: E402

ASSETS = {
    "SPY": "US large caps (SPDR S&P 500 ETF, from Jan 1993)",
    "QQQ": "US tech / growth (Invesco Nasdaq-100, from Mar 1999)",
    "IWM": "US small caps (iShares Russell 2000, from May 2000)",
    "EFA": "Developed markets ex-US (iShares MSCI EAFE, from Aug 2001)",
    "EEM": "Emerging markets (iShares MSCI EM, from Apr 2003)",
    "TLT": "US Treasuries 20y+ (iShares, from Jul 2002)",
    "GLD": "Gold (SPDR Gold Shares, from Nov 2004)",
    "BTC-USD": "Bitcoin in US dollars (from Sep 2014; sampled on NYSE days)",
    "AAPL": "Apple shares (a single stock chosen with hindsight: the trap)",
}
KITS = Path(__file__).resolve().parents[1] / "data" / "kits"
OUT = KITS / "rules_data_s6.csv"
OUT_LONG = KITS / "us_market_1926_s6.csv"
DISCLAIMER = "# Educational use only. Not investment advice. https://github.com/jose-suarezlledo/dis_lab"


def build(data_dir: Path) -> pd.DataFrame:
    px = data.load_prices(list(ASSETS), data_dir=data_dir)
    nyse = px["SPY"].dropna().index
    kit = px.reindex(px.index.union(nyse)).ffill(limit=3).reindex(nyse)  # BTC: last price on or before each NYSE day
    # never fill before an asset existed
    for c in kit.columns:
        first = px[c].first_valid_index()
        kit.loc[kit.index < first, c] = float("nan")
    for c in [c for c in kit.columns if c != "BTC-USD"]:
        kit[c] = px[c].reindex(nyse)  # ETFs and AAPL: exact closes, no filling
    kit = kit.loc["1993-01-29":]
    rate = data.load_fred("DTB3", data_dir=data_dir)
    kit["TBILL"] = cash_from_rate(rate, kit.index)
    kit["TBILL_RATE_PCT"] = rate.reindex(rate.index.union(kit.index)).ffill().reindex(kit.index)
    kit.index.name = "date"
    return kit


def build_long(data_dir: Path) -> pd.DataFrame:
    u = data.us_market_daily(data_dir=data_dir)
    out = pd.DataFrame({"US_MARKET": u["MARKET"], "TBILL": u["CASH_LEVEL"]})
    out.index.name = "date"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="use_class", action="store_true", help="build from the frozen class snapshot")
    args = ap.parse_args()
    folder = data.snapshot_dir() if args.use_class else data.DATA_DIR
    kit = build(folder)
    header = [
        "# DIS Session 6 student data kit: DAILY adjusted closes in US dollars (dividends reinvested), NYSE trading days.",
        f"# Source: Yahoo Finance via the dis_lab engine (to {kit.index[-1]:%Y-%m-%d}); FRED DTB3 for the T-bill rate.",
        "# Columns: " + "; ".join(f"{k} = {v}" for k, v in ASSETS.items())
        + "; TBILL = value of cash earning the 3-month T-bill rate (base 100); TBILL_RATE_PCT = that rate, % per year.",
        "# Blank = the asset did not exist yet. Never read a blank as a 0% return.",
        "# A signal computed from the close in row t is known after the close of day t: it can only earn the return of day t+1 onward.",
        DISCLAIMER,
    ]
    KITS.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(header) + "\n")
        kit.to_csv(f, float_format="%.4f", date_format="%Y-%m-%d")
    print(f"wrote {OUT} ({len(kit)} rows, {kit.index[0]:%Y-%m-%d} to {kit.index[-1]:%Y-%m-%d})")
    long = build_long(folder)
    header_long = [
        "# DIS Session 6: the whole US stock market since July 1926, DAILY, dividends reinvested (base 100).",
        f"# Source: Kenneth French data library (CRSP value-weighted market = Mkt-RF + RF; one-month T-bills = RF), to {long.index[-1]:%Y-%m-%d}.",
        "# Columns: US_MARKET = value of the market; TBILL = value of cash. Use it to see how much you could have lost in 1929-32, 1973-74, 1987, 2008, 2020.",
        DISCLAIMER,
    ]
    with OUT_LONG.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(header_long) + "\n")
        long.to_csv(f, float_format="%.4f", date_format="%Y-%m-%d")
    print(f"wrote {OUT_LONG} ({len(long)} rows, {long.index[0]:%Y-%m-%d} to {long.index[-1]:%Y-%m-%d})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
