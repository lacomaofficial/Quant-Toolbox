"""11 — Liquidity-cycle panel (Michael Howell / CrossBorder framework).

Market-price version of the liquidity cycle: we can't replicate the
90-central-bank nowcast, but liquidity shows up in prices first.
Computes the indicators Howell's framework says to watch, in his
sensitivity order (monetary assets -> credit -> equities):

  - Gold/silver ratio + silver-vs-gold momentum  (bull confirmation:
    silver outperforming gold = monetary bull market)
  - Copper/gold ratio                          (growth vs fear)
  - HYG/LQD relative strength + 52w drawdown   (credit risk appetite)
  - BTC vs gold 90d relative                   (digital monetary hedge)
  - Defensive vs cyclical sector spread        (late-cycle rotation,
    from subsector_heat.csv — no extra fetch)

Writes outputs/latest/liquidity.md — a regime label + indicator table
+ interpretation lines for the analyst.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from quant_lab.common import LATEST_DIR, save_text, timestamp

import yfinance as yf  # noqa: E402

# yfinance symbols -> label
TICKERS = {
    "GC=F": "Gold", "SI=F": "Silver", "HG=F": "Copper",
    "HYG": "High-yield credit (HYG)", "LQD": "IG credit (LQD)",
    "BTC-USD": "Bitcoin", "^TNX": "10Y Treasury yield",
}

DEFENSIVE = {"Consumer", "Healthcare", "Real Estate & Utilities"}
CYCLICAL = {"Technology", "Industrials & Defense", "Energy & Materials",
            "Financials"}


def fetch_history() -> dict[str, pd.Series]:
    """1y daily closes for all tickers, one batch download."""
    end = datetime.now()
    start = end - timedelta(days=400)
    df = yf.download(list(TICKERS), start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
    out = {}
    for sym, label in TICKERS.items():
        if sym in df.columns:
            s = df[sym].dropna()
            if len(s):
                out[label] = s
    return out


def ret(s: pd.Series, days: int) -> float:
    """% return over `days` trading days (approx)."""
    if len(s) <= days:
        return float("nan")
    return (s.iloc[-1] / s.iloc[-1 - days] - 1) * 100


def drawdown_52w(s: pd.Series) -> float:
    if s.empty:
        return float("nan")
    return (s.iloc[-1] / s.tail(252).max() - 1) * 100


def ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """Align two series on date and divide."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return j["a"] / j["b"]


def regime_label(signals: dict[str, float]) -> str:
    """Simple composite: +1 easing, -1 tightening, 0 neutral.

    signals: positive = easing/risk-on reading, negative = tightening.
    """
    score = 0.0

    def _ok(key):
        v = signals.get(key)
        return v is not None and v == v  # not None, not NaN

    # credit appetite: HYG/LQD 3M up = easing
    if _ok("hyg_lqd_3m"):
        score += 1 if signals["hyg_lqd_3m"] > 2 else (-1 if signals["hyg_lqd_3m"] < -2 else 0)
    # metals bid: gold 3M up = monetary ease (Howell: metals first)
    if _ok("gold_3m"):
        score += 1 if signals["gold_3m"] > 3 else (-1 if signals["gold_3m"] < -3 else 0)
    # defensives leading = late-cycle tightening (negative for risk)
    if _ok("def_cyc_1m"):
        score += -1 if signals["def_cyc_1m"] > 4 else (1 if signals["def_cyc_1m"] < -4 else 0)
    # VIX proxy via 10Y? skip — keep 3 signals
    if score >= 2:
        return "EASING (liquidity expanding)"
    if score <= -2:
        return "TIGHTENING (liquidity contracting)"
    return "NEUTRAL / MIXED"


def build_liquidity_panel(base: Path = LATEST_DIR) -> tuple[str, dict] | None:
    """Build the liquidity panel. Returns (markdown_text, info) or None."""
    px = fetch_history()
    if not px:
        print("liquidity: no price data fetched — skipping")
        return None

    g = px.get("Gold"); s = px.get("Silver"); c = px.get("Copper")
    hyg = px.get("High-yield credit (HYG)"); lqd = px.get("IG credit (LQD)")
    btc = px.get("Bitcoin"); tnx = px.get("10Y Treasury yield")

    lines = ["# Liquidity Cycle Panel",
             f"*Generated {timestamp()} — market-price proxies for the "
             "global liquidity cycle (Howell/CrossBorder framework). "
             "Interpretation rules: `agent/liquidity_framework.md`.*\n",
             "## Indicators\n"]
    lines.append("| Indicator | Value | Read |")
    lines.append("|---|---|---|")

    signals = {}

    # ── Gold/silver ────────────────────────────────────────────────
    if g is not None and s is not None:
        gs_ratio = ratio(g, s)
        lvl = gs_ratio.iloc[-1]
        chg20 = ret(gs_ratio, 20)
        # silver vs gold relative momentum (Howell's bull confirm)
        rel20 = ret(s, 20) - ret(g, 20)
        signals["gold_3m"] = ret(g, 63)
        read = ("silver outperforming — monetary bull confirm"
                if rel20 > 2 else
                "gold outperforming — silver lagging, no bull confirm"
                if rel20 < -2 else "in line")
        lines.append(f"| Gold/Silver ratio | {lvl:.1f} | 20d {chg20:+.1f}% | "
                     f"Ag/Au 20d rel {rel20:+.1f}% — {read} |")

    # ── Copper/gold ────────────────────────────────────────────────
    if c is not None and g is not None:
        cg = ratio(c, g)
        rel3m = ret(c, 63) - ret(g, 63)
        lines.append(f"| Copper/Gold ({cg.iloc[-1]*1000:.2f}e-3) | "
                     f"20d {ret(cg, 20):+.1f}% | 3M rel {rel3m:+.1f}% "
                     "— growth vs fear |")

    # ── Credit (HYG/LQD) ───────────────────────────────────────────
    if hyg is not None and lqd is not None:
        hl = ratio(hyg, lqd)
        dd = drawdown_52w(hyg)
        signals["hyg_lqd_3m"] = ret(hl, 63)
        lines.append(f"| HYG/LQD ratio | {hl.iloc[-1]:.3f} | "
                     f"3M {ret(hl, 63):+.1f}% | HYG 52w dd {dd:+.1f}% "
                     "— credit risk appetite |")

    # ── BTC vs gold ────────────────────────────────────────────────
    if btc is not None and g is not None:
        rel90 = ret(btc, 63) - ret(g, 63)
        lines.append(f"| BTC vs Gold 90d rel | {rel90:+.1f}% — "
                     "digital vs physical monetary hedge |")

    # ── 10Y yield ──────────────────────────────────────────────────
    if tnx is not None:
        lines.append(f"| 10Y Treasury yield | {tnx.iloc[-1]:.2f}% | "
                     f"20d {ret(tnx, 20):+.0f}bp — rate direction |")

    # ── Defensive vs cyclical (from subsector_heat, no fetch) ──────
    heat_path = base / "subsector_heat.csv"
    if heat_path.exists():
        heat = pd.read_csv(heat_path)
        sec = heat[heat["level"] == "sector"]
        def_ret = sec[sec["name"].isin(DEFENSIVE)]["ret_1m_med"].mean()
        cyc_ret = sec[sec["name"].isin(CYCLICAL)]["ret_1m_med"].mean()
        spread = def_ret - cyc_ret
        signals["def_cyc_1m"] = spread
        read = ("defensives leading — late-cycle rotation"
                if spread > 4 else
                "cyclicals leading — early/mid-cycle" if spread < -4
                else "mixed")
        lines.append(f"| Defensives vs cyclicals 1M | {spread:+.1f}% — {read} |")

    # ── Regime ─────────────────────────────────────────────────────
    regime = regime_label(signals)
    lines += ["", "## Regime", "",
              f"**{regime}** — composite of credit appetite, metals bid, "
              "and defensive rotation. This is a heuristic read of "
              "price action, NOT the CrossBorder liquidity nowcast.\n",
              "## How to read it (Howell order)",
              "",
              "Assets respond to liquidity in sensitivity order:",
              "1. **Precious metals / BTC** — first responders; they're",
              "   down = tightening already transmitted",
              "2. **Credit (HYG/LQD)** — spreads widen as stress builds",
              "3. **Equities** — last to move; defensive rotation",
              "   (Consumer/Healthcare leading) = late-cycle warning",
              "",
              "Bull confirmation for metals: **silver outperforming",
              "gold** (Ag/Au relative momentum positive). Gold up with",
              "silver lagging = no confirmed monetary bull.",
              ""]
    info = {"regime": regime, "signals": signals}
    return "\n".join(lines), info


def main() -> int:
    result = build_liquidity_panel()
    if result is None:
        return 0
    text, info = result
    save_text(text, "liquidity")
    print(f"liquidity panel written — regime: {info['regime']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
