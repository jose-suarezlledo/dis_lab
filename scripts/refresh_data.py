"""Refresh the latest data in data/ (the only script that downloads anything).

    py scripts/refresh_data.py                   # every ticker in data/universe.csv + FRED series + Ken French factors
    py scripts/refresh_data.py SPY AGG           # just these tickers (must be in universe.csv)
    py scripts/refresh_data.py --summary out.md  # also append a Markdown report (GitHub Actions job summary)

Safety net, per series: a ticker that returns no data, comes back shorter than
the cached file, or shows a one-day move beyond engine.data.MAX_DAILY_MOVE
keeps its cached file and is flagged in the report. Everything else is saved.
Exit code 0 = all refreshed; 3 = only minor problems (a few prices kept data
at most MINOR_LAG_DAYS behind the other prices: they catch up next run; the
workflow shows a warning); 2 = some series kept their old data for a reason
that needs a look (read the report; the workflow fails); 1 = a usage error.

The scheduled job in .github/workflows/refresh-data.yml runs this monthly, runs
the tests and commits only if they pass. The frozen class snapshot in
data/snapshots/ is never touched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import data  # noqa: E402

FRED_SERIES = {
    "DTB3": "3-month Treasury bill rate, % (risk-free rate)",
    "DGS10": "10-year Treasury constant-maturity yield, %",
    "DEXUSEU": "USD per EUR, Fed H.10 noon rate (currency conversion)",
    "IR3TIB01EZM156N": "Euro-area 3-month interbank rate, %, monthly (EUR risk-free rate)",
    # Session 5 (regimes); the ALFRED first releases (ALFRED_*_first) are frozen and not refreshed here
    "INDPRO": "Industrial production index (monthly)",
    "CPIAUCSL": "Consumer price index, all urban (monthly)",
    "UNRATE": "Unemployment rate, % (monthly)",
    "PAYEMS": "Nonfarm payrolls, thousands (monthly)",
    "T10Y2Y": "10y minus 2y Treasury yield (daily)",
    "T10Y3M": "10y minus 3m Treasury yield (daily)",
    "DGS2": "2-year Treasury yield, % (daily)",
    "GS10": "10-year Treasury yield, % (monthly average)",
    "TB3MS": "3-month T-bill rate, % (monthly average)",
    "BAA": "Moody's Baa corporate bond yield, % (monthly)",
    "BAA10Y": "Baa minus 10-year Treasury (daily)",
    "SAHMREALTIME": "Sahm rule recession indicator, real time (monthly)",
    "USREC": "NBER recession indicator (monthly)",
    "RECPROUSM156N": "Smoothed US recession probabilities, Chauvet-Piger (monthly)",
}
REVISION_NOTE = 0.001  # a past daily return that moved by more than this is worth a note
MINOR_LAG_DAYS = 7  # a price that kept old data at most this many calendar days behind the others is a minor problem


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, kind: str, sid: str, status: str, last: object = "", note: str = "") -> None:
        self.rows.append({"kind": kind, "id": sid, "status": status, "last_date": str(last), "note": note})
        flag = "" if status == "refreshed" else " <-- "
        print(f"  {kind:7s} {sid:16s} {status:10s} {str(last):10s} {note}{flag}")

    @property
    def problems(self) -> list[dict]:
        return [r for r in self.rows if r["status"] != "refreshed"]

    def is_minor(self, r: dict) -> bool:
        """A price that failed or came back short (not a suspicious move: that needs a human), whose cached file ends
        at most MINOR_LAG_DAYS before the newest refreshed price. Yahoo's intermittent blocking usually looks like this."""
        if r["kind"] != "price" or r["status"] not in ("failed", "shorter") or not r["last_date"]:
            return False
        fresh = [pd.Timestamp(x["last_date"]) for x in self.rows
                 if x["kind"] == "price" and x["status"] == "refreshed" and x["last_date"]]
        return bool(fresh) and (max(fresh) - pd.Timestamp(r["last_date"])).days <= MINOR_LAG_DAYS

    @property
    def serious(self) -> list[dict]:
        return [r for r in self.problems if not self.is_minor(r)]

    def markdown(self) -> str:
        n = len(self.rows)
        head = f"## Data refresh {dt.date.today().isoformat()}\n\n"
        head += f"**{n - len(self.problems)} of {n} series refreshed.** "
        if not self.problems:
            head += "No problems."
        elif not self.serious:
            head += (f"{len(self.problems)} kept data that is at most {MINOR_LAG_DAYS} days behind (usually Yahoo "
                     "blocking for a moment). Nothing to do: they catch up at the next refresh.")
        else:
            head += f"**{len(self.serious)} need a look**" + (
                f" (and {len(self.problems) - len(self.serious)} are only a few days behind)" if len(self.serious) < len(self.problems) else "")
            head += "."
        head += "\n\n"
        lines = ["| Kind | Series | Status | Last date | Note |", "|---|---|---|---|---|"]
        for r in sorted(self.rows, key=lambda r: (r["status"] == "refreshed", self.is_minor(r), r["kind"], r["id"])):
            status = r["status"] + (" (minor)" if self.is_minor(r) else "")
            lines.append(f"| {r['kind']} | {r['id']} | {status} | {r['last_date']} | {r['note']} |")
        return head + "\n".join(lines) + "\n"


def _old_price(t: str) -> pd.Series | None:
    try:
        return data.load_prices(t)[t].dropna()
    except KeyError:
        return None


def refresh_prices(tickers: list[str], universe: pd.DataFrame, rep: Report) -> None:
    print(f"Downloading {len(tickers)} tickers from Yahoo Finance...")
    try:
        new = data.download_prices(tickers)
    except Exception as e:  # network down, Yahoo blocking: keep everything
        for t in tickers:
            old = _old_price(t)
            rep.add("price", t, "failed", "" if old is None else old.index[-1].date(), f"download error: {e}")
        return
    failed = set(new.attrs.get("failed", []))
    asset_class = universe["asset_class"].to_dict()
    good = []
    for t in tickers:
        old = _old_price(t)
        old_last = None if old is None else old.index[-1]
        if t in failed:
            rep.add("price", t, "failed", "" if old is None else old_last.date(), "no data from Yahoo")
            continue
        s = new[t].dropna()
        if old is not None and s.index[-1] < old_last:
            rep.add("price", t, "shorter", old_last.date(), f"download ends {s.index[-1].date()}, before the cached file")
            continue
        moves = data.suspicious_moves(s.to_frame(t), asset_class={t: asset_class.get(t, "")},
                                      after={t: old_last} if old is not None else None)
        if not moves.empty:
            what = ", ".join(f"{d:%Y-%m-%d} {v:+.1%}" for d, v in zip(moves["date"], moves["return"]))
            rep.add("price", t, "suspicious", "" if old is None else old_last.date(), f"one-day move(s) {what}")
            continue
        note = ""
        if old is not None:
            rev = data.return_revision(old, s)
            if rev > REVISION_NOTE:
                note = f"past returns revised by up to {rev:.2%}"
        rep.add("price", t, "refreshed", s.index[-1].date(), note)
        good.append(t)
    if good:
        data.save_prices(new[good])


def refresh_fred(rep: Report) -> None:
    for sid, label in FRED_SERIES.items():
        try:
            old_last = data.load_fred(sid).index[-1]
        except KeyError:
            old_last = None
        try:
            s = data.download_fred(sid)
            if s.empty or (old_last is not None and s.index[-1] < old_last):
                raise ValueError(f"download ends {s.index[-1].date() if len(s) else 'empty'}, before the cached file")
        except Exception as e:
            rep.add("fred", sid, "failed", "" if old_last is None else old_last.date(), str(e))
            continue
        data.save_fred(s)
        rep.add("fred", sid, "refreshed", s.index[-1].date(), label)


def refresh_french(rep: Report) -> None:
    try:
        old_last = data.load_french().index[-1]
    except KeyError:
        old_last = None
    try:
        f = data.download_french()
        if f.empty or (old_last is not None and f.index[-1] < old_last):
            raise ValueError("download ends before the cached file")
    except Exception as e:
        rep.add("factors", "french_us_monthly", "failed", "" if old_last is None else old_last.date(), str(e))
        return
    data.save_french(f)
    rep.add("factors", "french_us_monthly", "refreshed", f.index[-1].date(), ", ".join(f.columns))
    # Session 6: the daily file (US market with dividends + T-bills since 1926)
    name = data.FRENCH_DAILY_NAME
    try:
        old_last = data.load_french(name).index[-1]
    except KeyError:
        old_last = None
    try:
        d = data.download_french_daily()
        if d.empty or (old_last is not None and d.index[-1] < old_last):
            raise ValueError("download ends before the cached file")
    except Exception as e:
        rep.add("factors", name, "failed", "" if old_last is None else old_last.date(), str(e))
        return
    data.save_french(d, name=name)
    rep.add("factors", name, "refreshed", d.index[-1].date(), ", ".join(d.columns))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tickers", nargs="*", help="only these tickers (default: everything, plus FRED and Ken French)")
    ap.add_argument("--summary", metavar="FILE", help="append a Markdown report to this file")
    args = ap.parse_args(argv)

    universe = data.load_universe()
    tickers = args.tickers or list(universe.index)
    unknown = [t for t in tickers if t not in universe.index]
    if unknown:
        print(f"Not in data/universe.csv (add them first): {unknown}")
        return 1

    rep = Report()
    refresh_prices(tickers, universe, rep)
    if not args.tickers:
        refresh_fred(rep)
        refresh_french(rep)

    print()
    print(rep.markdown())
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(rep.markdown())
    if rep.serious:
        return 2
    return 3 if rep.problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
