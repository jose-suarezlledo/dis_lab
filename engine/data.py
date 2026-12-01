"""Data loading and caching.

Class never depends on a live download: every app reads the CSV snapshots in
`data/`, and `scripts/refresh_data.py` is the only thing that downloads.

Layout
------
data/universe.csv           tickers offered in the apps (name, asset class, currency, UCITS flag)
data/prices/<TICKER>.csv    date, close   (adjusted = total-return close, from yfinance)
data/macro/<SERIES>.csv     date, value   (FRED, as published today, not vintage data)
data/indexa/...csv          Indexa Capital published profile returns (base 100)
data/factors/<NAME>.csv     Kenneth French data library: monthly long-short factor returns
data/manifest.csv           one row per cached file: source, first/last date, download date
data/snapshots/<TAG>/...    frozen copies of prices, macro, factors and manifest (never refreshed)

`data/` holds the latest refresh (a scheduled GitHub Actions job reruns
`scripts/refresh_data.py`). The class materials are built on the frozen copy in
`data/snapshots/2026-10-13/` (see `snapshot_dir`), so their numbers never move.

Prices are never forward-filled or zero-filled here: a ticker has NaN before
its first trading day and on days its exchange was closed. Use
`engine.metrics.align` to compare series on their common dates.
"""

from __future__ import annotations

import datetime as dt
import io
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# The frozen copy the 2026 class materials were built on (S1-S3 decks, exercise briefs, the S3 kit).
# The apps' class scenarios read it, so the numbers on screen match the slides even after Yahoo
# revises its adjusted prices. `data/` itself is the latest refresh.
CLASS_SNAPSHOT = "2026-10-13"

# Largest believable one-day move, by asset class (anything bigger is flagged for a human to check).
# Real crashes do exceed 10-15% (12 Mar 2020: IWDE.L -9.8%, Bitcoin -37%), so the limits are generous:
# they catch Yahoo's bad ticks (a spike and its reversal), not volatility.
MAX_DAILY_MOVE = {"default": 0.25, "Crypto": 0.45}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"

__all__ = [
    "DATA_DIR",
    "CLASS_SNAPSHOT",
    "MAX_DAILY_MOVE",
    "snapshot_dir",
    "snapshot_tags",
    "load_universe",
    "load_manifest",
    "cached_tickers",
    "load_prices",
    "download_prices",
    "save_prices",
    "suspicious_moves",
    "return_revision",
    "load_fred",
    "download_fred",
    "save_fred",
    "risk_free_rate",
    "EURO_RF_SERIES",
    "FX_SERIES",
    "CURRENCIES",
    "convert_currency",
    "load_indexa",
    "FRENCH_FACTORS",
    "parse_french_csv",
    "download_french",
    "save_french",
    "load_french",
]


def _dir(data_dir: Path | str | None) -> Path:
    return Path(data_dir) if data_dir is not None else DATA_DIR


def _file_stem(ticker: str) -> str:
    return ticker.replace("/", "_")


# --------------------------------------------------------------------------- snapshots


def snapshot_dir(tag: str = CLASS_SNAPSHOT, data_dir: Path | str | None = None) -> Path:
    """Folder of a frozen copy of the cache, usable as `data_dir` in every loader.

    A snapshot holds prices, macro, factors and its own manifest. It has no
    `indexa/` folder: the Indexa file is a published series that is never
    refreshed, so it is read from `data/` whichever snapshot is in use.
    """
    folder = _dir(data_dir) / "snapshots" / tag
    if not (folder / "manifest.csv").exists():
        raise KeyError(f"no data snapshot {tag!r} in {folder.parent}")
    return folder


def snapshot_tags(data_dir: Path | str | None = None) -> list[str]:
    root = _dir(data_dir) / "snapshots"
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "manifest.csv").exists())


# --------------------------------------------------------------------------- catalogue


def load_universe(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Tickers offered in the apps, indexed by ticker."""
    return pd.read_csv(_dir(data_dir) / "universe.csv", dtype=str).set_index("ticker")


def load_manifest(data_dir: Path | str | None = None) -> pd.DataFrame:
    path = _dir(data_dir) / "manifest.csv"
    if not path.exists():
        return pd.DataFrame(
            columns=["kind", "id", "source", "first_date", "last_date", "rows", "downloaded"]
        )
    return pd.read_csv(path, dtype=str)


def _update_manifest(rows: list[dict], data_dir: Path) -> None:
    man = load_manifest(data_dir)
    new = pd.DataFrame(rows).astype(str)
    keys = set(zip(new["kind"], new["id"]))
    keep = man[[(k, i) not in keys for k, i in zip(man["kind"], man["id"])]]
    out = pd.concat([keep, new], ignore_index=True).sort_values(["kind", "id"])
    out.to_csv(data_dir / "manifest.csv", index=False)


def cached_tickers(data_dir: Path | str | None = None) -> list[str]:
    man = load_manifest(data_dir)
    return sorted(man.loc[man["kind"] == "price", "id"])


# --------------------------------------------------------------------------- prices


def load_prices(
    tickers: str | Iterable[str],
    start: str | None = None,
    end: str | None = None,
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Wide table of cached adjusted closes, one column per ticker, union of dates.

    No filling: each column is NaN before its inception and on market holidays.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    folder = _dir(data_dir) / "prices"
    missing = [t for t in tickers if not (folder / f"{_file_stem(t)}.csv").exists()]
    if missing:
        raise KeyError(
            f"not in the data cache: {missing}. Add them to data/universe.csv and run "
            "`py scripts/refresh_data.py`, or fetch them live with download_prices()."
        )
    cols = []
    for t in tickers:
        s = pd.read_csv(folder / f"{_file_stem(t)}.csv", index_col="date", parse_dates=True)
        cols.append(s["close"].rename(t))
    df = pd.concat(cols, axis=1, sort=True).sort_index()
    df.index.name = "date"
    return df.loc[start:end]


def _windows_ca_bundle() -> str | None:
    """certifi + the Windows root store, as one PEM file (Windows only).

    yfinance downloads through curl, which trusts only certifi's bundle. Antivirus
    HTTPS scanning (e.g. Norton) and corporate proxies re-sign traffic with a root
    certificate that lives in the Windows store, so curl rejects it while browsers
    and Python's own ssl accept it. Merging the two keeps verification on.
    """
    import ssl
    import sys
    import tempfile

    if sys.platform != "win32":
        return None
    import certifi

    path = Path(tempfile.gettempdir()) / "dis_lab_ca_bundle.pem"
    pems = [Path(certifi.where()).read_text(encoding="ascii")]
    for cert, encoding, _trust in ssl.enum_certificates("ROOT"):
        if encoding == "x509_asn":
            pems.append(ssl.DER_cert_to_PEM_cert(cert))
    path.write_text("\n".join(pems), encoding="ascii")
    return str(path)


def download_prices(tickers: str | Iterable[str], start: str | None = None) -> pd.DataFrame:
    """Live download of adjusted (total-return) daily closes from Yahoo Finance.

    Tickers that return no data are dropped and listed in `df.attrs["failed"]`.
    """
    import yfinance as yf  # imported lazily: apps reading the cache don't need it

    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = list(tickers)
    kwargs = {"start": start} if start else {"period": "max"}
    bundle = _windows_ca_bundle()
    if bundle:
        from curl_cffi import requests as curl_requests

        kwargs["session"] = curl_requests.Session(impersonate="chrome", verify=bundle)
    raw = yf.download(
        tickers, auto_adjust=True, progress=False, threads=True, group_by="column", **kwargs
    )
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.reindex(columns=tickers)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "date"
    close = close.loc[close.index < pd.Timestamp.today().normalize()]  # today's bar may be intraday
    failed = [t for t in tickers if close[t].dropna().empty]
    close = close.drop(columns=failed)
    close.attrs["failed"] = failed
    return close


def save_prices(
    prices: pd.DataFrame,
    source: str = "yfinance (auto_adjust=True)",
    data_dir: Path | str | None = None,
    downloaded: dt.date | None = None,
) -> None:
    """Write one CSV per column into data/prices and record it in the manifest."""
    data_dir = _dir(data_dir)
    folder = data_dir / "prices"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = (downloaded or dt.date.today()).isoformat()
    rows = []
    for t in prices.columns:
        s = prices[t].dropna().rename("close")
        if s.empty:
            continue
        s.index.name = "date"
        s.to_csv(folder / f"{_file_stem(t)}.csv", float_format="%.6f", date_format="%Y-%m-%d")
        rows.append(
            {
                "kind": "price",
                "id": t,
                "source": source,
                "first_date": s.index[0].date(),
                "last_date": s.index[-1].date(),
                "rows": len(s),
                "downloaded": stamp,
            }
        )
    if rows:
        _update_manifest(rows, data_dir)


def suspicious_moves(
    prices: pd.DataFrame,
    asset_class: dict[str, str] | None = None,
    after: dict[str, pd.Timestamp | str] | None = None,
    limits: dict[str, float] | None = None,
) -> pd.DataFrame:
    """One-day moves larger than the limit for the column's asset class: ticker, date, return.

    `after` restricts each ticker to the dates after a timestamp (e.g. what a
    refresh adds), `limits` overrides MAX_DAILY_MOVE. The result is a list for a
    human to check, not an automatic filter: a real crash day can appear in it.
    """
    limits = {**MAX_DAILY_MOVE, **(limits or {})}
    asset_class = asset_class or {}
    rows = []
    for t in prices.columns:
        s = prices[t].dropna()
        if after and t in after and after[t] is not None:
            cut = pd.Timestamp(after[t])
            s = s.loc[s.index >= cut]  # keep the cut date so that the first new return is checked
        r = s.pct_change().dropna()
        if after and t in after and after[t] is not None:
            r = r.loc[r.index > cut]
        lim = limits.get(asset_class.get(t, ""), limits["default"])
        for d, v in r[r.abs() > lim].items():
            rows.append({"ticker": t, "date": d, "return": float(v)})
    return pd.DataFrame(rows, columns=["ticker", "date", "return"])


def return_revision(old: pd.Series, new: pd.Series) -> float:
    """Largest difference between old and new daily returns on their common dates.

    A re-adjustment for a dividend rescales every earlier price by the same
    factor, so returns stay put; a value above ~0.001 means Yahoo corrected a
    past print (or fixed a bad tick), which is worth a note, not a rejection.
    """
    common = old.dropna().index.intersection(new.dropna().index)
    if len(common) < 2:
        return 0.0
    ro, rn = old.loc[common].pct_change(), new.loc[common].pct_change()
    return float((rn - ro).abs().max())


# --------------------------------------------------------------------------- macro (FRED)


def load_fred(series_id: str, data_dir: Path | str | None = None) -> pd.Series:
    path = _dir(data_dir) / "macro" / f"{series_id}.csv"
    if not path.exists():
        raise KeyError(f"FRED series {series_id} not cached; run `py scripts/refresh_data.py`")
    s = pd.read_csv(path, index_col="date", parse_dates=True)["value"]
    return s.rename(series_id)


def download_fred(series_id: str) -> pd.Series:
    """Latest-vintage series from FRED's public CSV endpoint (no API key needed).

    For real-time (vintage) data use ALFRED with the FRED_API_KEY environment
    variable; this function is for current-vintage snapshots only.
    """
    with urllib.request.urlopen(FRED_CSV_URL.format(series_id=series_id), timeout=60) as resp:
        text = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    df.columns = ["date", "value"]
    s = df.set_index(pd.to_datetime(df["date"]))["value"].astype(float).dropna()
    s.index.name = "date"
    return s.rename(series_id)


def save_fred(series: pd.Series, data_dir: Path | str | None = None) -> None:
    data_dir = _dir(data_dir)
    folder = data_dir / "macro"
    folder.mkdir(parents=True, exist_ok=True)
    s = series.dropna().rename("value")
    s.index.name = "date"
    s.to_csv(folder / f"{series.name}.csv", date_format="%Y-%m-%d")
    _update_manifest(
        [
            {
                "kind": "fred",
                "id": series.name,
                "source": "FRED fredgraph.csv (latest vintage)",
                "first_date": s.index[0].date(),
                "last_date": s.index[-1].date(),
                "rows": len(s),
                "downloaded": dt.date.today().isoformat(),
            }
        ],
        data_dir,
    )


def risk_free_rate(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    series_id: str = "DTB3",
    data_dir: Path | str | None = None,
) -> float:
    """Average annual risk-free rate over a window, as a decimal (0.02 = 2%).

    Default: 3-month US Treasury bill, secondary market (FRED DTB3, in percent).
    """
    s = load_fred(series_id, data_dir).loc[start:end]
    if s.empty:
        raise ValueError(f"no {series_id} data between {start} and {end}")
    return float(s.mean() / 100)


EURO_RF_SERIES = "IR3TIB01EZM156N"  # euro-area 3-month interbank rate, % (OECD, monthly)


# --------------------------------------------------------------------------- currency


FX_SERIES = "DEXUSEU"  # USD per 1 EUR, Federal Reserve H.10 noon New York rate (FRED)
CURRENCIES = ("USD", "EUR")


def convert_currency(
    prices: pd.DataFrame,
    to: str,
    currencies: dict[str, str] | None = None,
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Express every column in one currency (USD or EUR), as an unhedged investor sees it.

    currencies: listing currency per column; by default from data/universe.csv.
    The FX rate is the Fed's daily DEXUSEU (Yahoo's EURUSD=X has bad ticks, up to
    15% off in 2008). Dates are matched exactly: on a date with no Fed rate (US
    holidays) a converted column is NaN, never filled. The Fed fixes at noon New
    York while European ETFs close at 17:30 CET, a small timing mismatch that
    shows up as daily noise, not as a bias.
    """
    if to not in CURRENCIES:
        raise ValueError(f"to must be one of {CURRENCIES}")
    if currencies is None:
        currencies = load_universe(data_dir)["currency"].to_dict()
    unknown = [c for c in prices.columns if c not in currencies]
    if unknown:
        raise KeyError(f"listing currency unknown for {unknown}")
    bad = {c: currencies[c] for c in prices.columns if currencies[c] not in CURRENCIES}
    if bad:
        raise ValueError(f"only USD and EUR listings can be converted, got {bad}")
    fx = load_fred(FX_SERIES, data_dir).reindex(prices.index)
    out = prices.copy()
    for c in prices.columns:
        if currencies[c] == to:
            continue
        out[c] = prices[c] / fx if to == "EUR" else prices[c] * fx
    return out


# --------------------------------------------------------------------------- Indexa Capital


INDEXA_TIERS = ("<10k€", "10-100k€", ">100k€")


def load_indexa(
    tier: str = "10-100k€",
    freq: str | None = "ME",
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Indexa Capital published returns for risk profiles 1-10 (base 100), EUR.

    The file has one row per *calendar* day, with weekend values repeated, so by
    default it is resampled to month-end (freq="ME"). Pass freq=None for the raw
    daily rows. Columns are the profile numbers 1..10.
    """
    if tier not in INDEXA_TIERS:
        raise ValueError(f"tier must be one of {INDEXA_TIERS}")
    path = _dir(data_dir) / "indexa" / "indexa_stats_returns_mutual.csv"
    raw = pd.read_csv(path, sep=";", decimal=",", index_col="Fecha", parse_dates=True)
    cols = [c for c in raw.columns if c.startswith(f"{tier} - ")]
    df = raw[cols].copy()
    df.columns = [int(c.rsplit("- ", 1)[1]) for c in cols]
    df.index.name = "date"
    df = df.dropna(how="all")
    if freq:
        df = df.resample(freq).last()
    return df


# --------------------------------------------------------------------------- factors (Ken French)

# Monthly US factor returns from the Kenneth French data library. Each factor is a
# long-short (zero-investment) portfolio, so its return is an excess return: compound
# (1 + r) for a "growth of 1" line, and do not subtract the risk-free rate again.
FRENCH_FACTORS = {
    "MKT_RF": "Market minus T-bills",
    "SMB": "Size: small minus big",
    "HML": "Value: high minus low book-to-market",
    "RMW": "Profitability: robust minus weak",
    "CMA": "Investment: conservative minus aggressive",
    "MOM": "Momentum: past winners minus past losers",
    "RF": "1-month T-bill return",
}

# file -> {column in the file: our name}. HML/SMB come from the 3-factor file (from 1926);
# RMW/CMA only exist in the 5-factor file (from 1963).
_FRENCH_FILES = {
    "F-F_Research_Data_Factors": {"Mkt-RF": "MKT_RF", "SMB": "SMB", "HML": "HML", "RF": "RF"},
    "F-F_Research_Data_5_Factors_2x3": {"RMW": "RMW", "CMA": "CMA"},
    "F-F_Momentum_Factor": {"Mom": "MOM"},
}


def parse_french_csv(text: str) -> pd.DataFrame:
    """The monthly block of a Ken French CSV, as decimals with a month-end index.

    The files start with notes, then a header line beginning with a comma, then
    rows like `192607,   2.89, ...` (percent), then a blank line before the
    annual block, which is ignored. -99.99 / -999 mean missing.
    """
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(","))
    header = [c.strip() for c in lines[start].split(",")[1:]]
    rows = []
    for line in lines[start + 1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break  # end of the monthly block
        rows.append([parts[0]] + [float(x) for x in parts[1:]])
    df = pd.DataFrame(rows, columns=["yyyymm"] + header)
    df.index = pd.PeriodIndex(df.pop("yyyymm"), freq="M").to_timestamp(how="end").normalize()
    df.index.name = "date"
    return df.mask(df <= -99.99) / 100.0


def download_french() -> pd.DataFrame:
    """Monthly MKT_RF, SMB, HML, RMW, CMA, MOM, RF (decimals) from the Ken French library."""
    import zipfile

    out = []
    for name, cols in _FRENCH_FILES.items():
        with urllib.request.urlopen(FRENCH_URL.format(name=name), timeout=60) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
        text = z.read(z.namelist()[0]).decode("latin-1")
        out.append(parse_french_csv(text)[list(cols)].rename(columns=cols))
    return pd.concat(out, axis=1)[list(FRENCH_FACTORS)]


def save_french(df: pd.DataFrame, name: str = "french_us_monthly", data_dir: Path | str | None = None) -> None:
    data_dir = _dir(data_dir)
    folder = data_dir / "factors"
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", date_format="%Y-%m-%d", float_format="%.6f")
    _update_manifest(
        [
            {
                "kind": "factors",
                "id": name,
                "source": "Kenneth French data library (monthly, US)",
                "first_date": df.index[0].date(),
                "last_date": df.index[-1].date(),
                "rows": len(df),
                "downloaded": dt.date.today().isoformat(),
            }
        ],
        data_dir,
    )


FRENCH_DAILY_FILE = "F-F_Research_Data_Factors_daily"
FRENCH_DAILY_NAME = "french_us_daily"


def parse_french_daily_csv(text: str) -> pd.DataFrame:
    """The daily Ken French factor file (rows like `19260701,  0.09, ...`, percent) as decimals."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(","))
    header = [c.strip() for c in lines[start].split(",")[1:]]
    rows = []
    for line in lines[start + 1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts[0]) != 8 or not parts[0].isdigit():
            break
        rows.append([parts[0]] + [float(x) for x in parts[1:]])
    df = pd.DataFrame(rows, columns=["yyyymmdd"] + header)
    df.index = pd.to_datetime(df.pop("yyyymmdd"), format="%Y%m%d")
    df.index.name = "date"
    df = df.rename(columns={"Mkt-RF": "MKT_RF", "SMB": "SMB", "HML": "HML", "RF": "RF"})
    return df.mask(df <= -99.99) / 100.0


def download_french_daily() -> pd.DataFrame:
    """Daily MKT_RF, SMB, HML, RF (decimals) from the Ken French library, July 1926 onwards."""
    import zipfile

    with urllib.request.urlopen(FRENCH_URL.format(name=FRENCH_DAILY_FILE), timeout=120) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    text = z.read(z.namelist()[0]).decode("latin-1")
    return parse_french_daily_csv(text)


def us_market_daily(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Long-history daily US stock market, dividends included, and cash (Session 6).

    Columns: MARKET = value of the CRSP value-weighted US market (all NYSE/AMEX/NASDAQ stocks,
    dividends reinvested; Ken French MKT_RF + RF), CASH_LEVEL = value of one-month T-bills (RF),
    both base 100 on the first day; RF = the daily T-bill return. From July 1926.
    """
    f = load_french(FRENCH_DAILY_NAME, data_dir)
    out = pd.DataFrame(index=f.index)
    out["MARKET"] = 100 * (1 + f["MKT_RF"] + f["RF"]).cumprod()
    out["CASH_LEVEL"] = 100 * (1 + f["RF"]).cumprod()
    out["RF"] = f["RF"]
    return out


def load_french(name: str = "french_us_monthly", data_dir: Path | str | None = None) -> pd.DataFrame:
    """Cached monthly factor returns (decimals), columns as in FRENCH_FACTORS.

    MKT_RF, SMB, HML, MOM, RF start in 1926-27; RMW and CMA in 1963 (NaN before).
    """
    path = _dir(data_dir) / "factors" / f"{name}.csv"
    if not path.exists():
        raise KeyError(f"{name} not cached; run `py scripts/refresh_data.py`")
    return pd.read_csv(path, index_col="date", parse_dates=True)
