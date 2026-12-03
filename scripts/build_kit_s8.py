"""Session 8 kit: weekly EUR prices of real funds, cheap ETF building blocks and macro drivers.

    py scripts/build_kit_s8.py

Writes data/kits/xray_data_s8.csv (Friday closes, EUR, each series rebased to 100
at its first price; empty before launch) and data/kits/xray_meta_s8.csv
(name, group, role, currency of the share class, Yahoo id, first date).
Fund NAVs come from Yahoo (Morningstar ids); a fund with a flat run of 10+ days
is cut to start after it (pre-launch placeholders, see engine.xray.flat_runs).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from engine import data as d

# key, yahoo id, name, group, role, currency
SERIES = [
    ("AZVALOR", "0P00016YQ5.F", "azValor Internacional", "Spanish value", "fund", "EUR"),
    ("COBAS", "0P00019W2R.F", "Cobas Internacional (C)", "Spanish value", "fund", "EUR"),
    ("BESTINVER", "0P00000P2M.F", "Bestinver Internacional", "Spanish value", "fund", "EUR"),
    ("MAGALLANES", "0P0001572X.F", "Magallanes European Equity (M)", "Spanish value", "fund", "EUR"),
    ("HOROS", "0P0001DFE8.F", "Horos Value Internacional", "Spanish value", "fund", "EUR"),
    ("TRUEVALUE", "0P00011MD7.F", "True Value", "Spanish value", "fund", "EUR"),
    ("AVANTAGE", "0P00013TV9.F", "Avantage Fund (A)", "Spanish value", "fund", "EUR"),
    ("HAMCO", "0P0001YE64.F", "Hamco Global Value (I)", "Spanish value", "fund", "EUR"),
    ("TERCIO", "0P0001OR4G.F", "Cinvest Tercio Capital (A)", "Spanish value", "fund", "EUR"),
    ("PERMANENTE", "0P0001BODO.F", "MyInvestor Cartera Permanente", "Spanish multi-asset", "fund", "EUR"),
    ("FUNDSMITH", "0P0000WEK5.F", "Fundsmith Equity (T EUR)", "Famous global", "fund", "EUR"),
    ("LINDSELL", "0P0001CKME.F", "Lindsell Train Global Equity (E EUR)", "Famous global", "fund", "EUR"),
    ("SEILERN", "0P0000GACH.F", "Seilern World Growth (EUR)", "Famous global", "fund", "EUR"),
    ("CONTRAFUND", "FCNTX", "Fidelity Contrafund", "Famous global", "fund", "USD"),
    ("DODGECOX", "DODGX", "Dodge & Cox Stock", "Famous global", "fund", "USD"),
    # cheap building blocks (what the copy is made of)
    ("IWDA", "IWDA.AS", "iShares Core MSCI World (benchmark)", "ETF", "block", "EUR"),
    ("SP500", "SXR8.DE", "iShares Core S&P 500", "ETF", "block", "EUR"),
    ("EUROPE", "EXSA.DE", "iShares STOXX Europe 600", "ETF", "block", "EUR"),
    ("EUSMALLVAL", "ZPRX.DE", "SPDR MSCI Europe Small Cap Value Weighted", "ETF", "block", "EUR"),
    ("WVALUE", "IWVL.L", "iShares MSCI World Value Factor", "ETF", "block", "USD"),
    ("WQUALITY", "IWQU.L", "iShares MSCI World Quality Factor", "ETF", "block", "USD"),
    ("EM", "IS3N.DE", "iShares Core MSCI EM IMI", "ETF", "block", "EUR"),
    ("EUROGOV", "EUNH.DE", "iShares Core Euro Government Bond", "ETF", "block", "EUR"),
    ("GOLD", "4GLD.DE", "Xetra-Gold", "ETF", "block", "EUR"),
    ("CASH", "XEON.DE", "Xtrackers EUR Overnight Rate", "ETF", "block", "EUR"),
    # macro drivers (USD returns; spreads are currency-neutral)
    ("D_UST", "IEF", "US Treasuries 7-10y (rates)", "Driver", "driver", "USD"),
    ("D_HY", "HYG", "US high yield (credit)", "Driver", "driver", "USD"),
    ("D_VAL", "IVE", "S&P 500 Value", "Driver", "driver", "USD"),
    ("D_GRO", "IVW", "S&P 500 Growth", "Driver", "driver", "USD"),
    ("D_COMM", "DBC", "Commodities (oil-heavy)", "Driver", "driver", "USD"),
]


def main() -> None:
    ids = [s[1] for s in SERIES]
    raw = d.download_prices(ids, start="2014-01-01")
    failed = raw.attrs.get("failed", [])
    if failed:
        print("failed:", failed)
    usd_cols = [s[1] for s in SERIES if s[5] == "USD" and s[1] not in failed]
    keep = [i for i in ids if i not in failed]
    px = raw[keep]
    # funds: cut pre-launch placeholders (flat runs at the start)
    for key, yid, name, group, role, cur in SERIES:
        if yid in failed or role != "fund":
            continue
        s = px[yid].dropna()
        moved = s.ne(s.shift()).cumsum()
        runs = s.groupby(moved).size()
        first_run = runs.iloc[0]
        if first_run >= 10:
            start = s.index[first_run - 1]
            px.loc[:start - pd.Timedelta(days=1), yid] = np.nan
            print(f"{key}: dropped a flat start of {first_run} days, starts {start.date()}")
    eur = d.convert_currency(px, to="EUR", currencies={c: ("USD" if c in usd_cols else "EUR") for c in keep})
    # euro vs dollar driver: EUR price of one dollar, inverted = euro strength
    fx = d.load_fred("DEXUSEU").dropna()
    # daily file: every date with at least one price; a fund is blank on days without a NAV
    ren0 = {s[1]: s[0] for s in SERIES}
    daily = eur.rename(columns=ren0).loc["2015-01-01":].dropna(how="all")
    daily["D_EURUSD"] = fx.reindex(daily.index)
    for c in daily.columns:
        first = daily[c].first_valid_index()
        if first is not None and c != "D_EURUSD":
            daily[c] = daily[c] / daily[c].loc[first] * 100
    daily.index.name = "date"
    daily.round(4).to_csv(ROOT / "data" / "kits" / "xray_daily_s8.csv")
    print("daily", daily.shape, daily.index.min().date(), daily.index.max().date())
    weekly = eur.resample("W-FRI").last()
    weekly["D_EURUSD"] = fx.resample("W-FRI").last().reindex(weekly.index)
    ren = {s[1]: s[0] for s in SERIES}
    weekly = weekly.rename(columns=ren)
    weekly = weekly.loc["2015-01-01":]
    # drop a trailing partial week if the last row is not complete for the ETFs
    weekly = weekly.dropna(how="all")
    # rebase each series to 100 at its first value
    for c in weekly.columns:
        s = weekly[c]
        first = s.first_valid_index()
        if first is not None and c != "D_EURUSD":
            weekly[c] = s / s.loc[first] * 100
    # bad-tick scan
    wr = weekly.pct_change(fill_method=None)
    worst = wr.abs().max().sort_values(ascending=False).head(6)
    print("largest weekly moves:\n", worst.round(3))
    weekly.index.name = "date"
    out = ROOT / "data" / "kits" / "xray_data_s8.csv"
    weekly.round(4).to_csv(out)
    meta = pd.DataFrame([{"key": k, "yahoo_id": y, "name": n, "group": g, "role": r, "share_class_currency": c,
                          "first_date": (weekly[k].first_valid_index().date().isoformat()
                                         if k in weekly and weekly[k].first_valid_index() is not None else "")}
                         for k, y, n, g, r, c in SERIES if y not in failed])
    meta = pd.concat([meta, pd.DataFrame([{"key": "D_EURUSD", "yahoo_id": "FRED DEXUSEU", "name": "US dollars per euro",
                                            "group": "Driver", "role": "driver", "share_class_currency": "",
                                            "first_date": weekly["D_EURUSD"].first_valid_index().date().isoformat()}])])
    meta.to_csv(ROOT / "data" / "kits" / "xray_meta_s8.csv", index=False)
    print(out, weekly.shape, weekly.index.min().date(), weekly.index.max().date())
    print(meta[["key", "first_date"]].to_string(index=False))


if __name__ == "__main__":
    main()
