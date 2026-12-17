"""10 — Daily digest: the condensed state of latest/ for the analyst agent.

Reads the outputs of steps 01-09 and writes digest.md (~5KB): every layer
measured and pre-joined so a small model reads ONE file instead of thirty.
Raw files remain in latest/ for drill-down. Deterministic — no LLM, no
network. Run last in run_daily.py.
"""

import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from quant_lab.common import LATEST_DIR, sector_maps, save_text

# Valence for the plain-language chaos ratio names (must match yft_macro.py).
# up_text = what it means when the ratio RISES; dn_text = when it FALLS.
RATIO_VALENCE = {
    "People buying bonds over stocks": ("fear rising — hiding in bonds", "fear easing — rotating to stocks"),
    "People chasing risky debt": ("risk appetite rising", "credit stress rising"),
    "People betting on inflation": ("inflation bets rising", "disinflation bets"),
    "People betting on growth": ("growth bid — risk-on", "caution — defensives"),
    "Ships vs factories (trade)": ("trade demand optimism", "trade weakness"),
    "China tech vs US tech": ("China tech leading", "US tech leading"),
    "People betting on risky countries": ("global risk appetite", "hiding in rich countries"),
    "People excited about nuclear": ("uranium/nuclear speculation", "fading"),
    "Chip stocks vs big tech": ("chip leadership", "megacap-led tech"),
    "Clean energy vs oil": ("energy-transition bid", "traditional energy bid"),
    "Small companies vs big companies": ("small-cap speculation", "mega-cap safety bid"),
    "Copper vs gold (growth vs fear)": ("growth/reflation bid", "fear/safety bid — gold winning"),
    "Copper vs oil (industry vs energy)": ("industrial demand bid", "energy bid"),
}

# Keyword themes for movers outside the 192-ticker universe — the dominant
# tape story usually lives in these, not in the classified buckets.
# Heuristic: names that don't self-describe get SYMBOL_THEME_HINTS.
THEMES = [
    ("gold/silver miners", r"gold|silver|precious|bullion|miner"),
    ("copper/base metals", r"copper|mining|metals"),
    ("uranium/nuclear", r"uranium|nuclear|oklo|nexgen|x-energy|nukewaste|\bsmr\b|nuscale"),
    ("oil & gas", r"\boil\b|petroleum|drilling|refin|crude|opec|shale|offshore"),
    ("alt-energy", r"geothermal|renewable|solar|\bwind\b|fuel cell|alternative energy|clean energy|\bbloom\b|\bfervo\b"),
    ("semis/chips", r"semiconductor|chip|silicon|memory|ssd|flash"),
    ("AI/datacenter", r"artificial intelligence|\bAI\b|data ?center|nvidia|supermicro"),
    ("biotech/pharma", r"therapeutics|biotech|pharma|biosciences|medicines|oncology"),
    ("crypto", r"crypto|bitcoin|blockchain|coinbase"),
    ("defense/aerospace", r"defense|aerospace|military|missile|space"),
    ("banks/fintech", r"bank|financial|fintech|payments|insurance"),
    ("retail/consumer", r"retail|restaurant|apparel|consumer"),
    ("software/cloud", r"software|cloud|saas|cyber|security|internet"),
]

# Tickers whose names don't reveal their theme.
SYMBOL_THEME_HINTS = {
    "DVN": "oil & gas", "FANG": "oil & gas", "HAL": "oil & gas",
    "BKR": "oil & gas", "OXY": "oil & gas", "COP": "oil & gas",
    "EOG": "oil & gas", "SLB": "oil & gas", "HES": "oil & gas",
    "XE": "uranium/nuclear", "SMR": "uranium/nuclear", "OKLO": "uranium/nuclear",
    "BE": "alt-energy", "FRVO": "alt-energy", "ENLT": "alt-energy",
    "SEI": "alt-energy", "NEE": "alt-energy", "CEG": "alt-energy",
}

# Headlines that are clearly not market-moving — keeps the news section useful.
NON_MARKET = re.compile(
    r"recipe|mom\b|dad\b|doctor|smartwatch|holiday (plan|gift|decor)|"
    r"401\(k\)|personal finance|fashion|celebrity|movie|tv show|"
    r"retirement|annuity|pottery|nurse|who'?s to blame|should i |"
    r"how to|why you should|tips for", re.I)

# Feed priority — market-dedicated feeds first; lifestyle-heavy feeds last.
# Matched by prefix: actual feed names carry suffixes ("Investing.com — News").
FEED_PRIORITY = ["CNBC — Markets", "CNBC — Top News", "Investing.com",
                 "MarketWatch — Pulse", "Al Jazeera",
                 "MarketWatch — Top Stories"]

# Market-moving topics — matching headlines are boosted to the top of
# the digest's news section regardless of which feed they came from.
MARKET_BOOST = re.compile(
    r"\b(iran|hormuz|strait of hormuz|oil|opec|crude|brent|wti|"
    r"federal reserve|\bfed\b|fomc|powell|inflation|\bpce\b|\bcpi\b|"
    r"tariffs?|rate cuts?|rate hikes?|interest rates?|treasur\w*|"
    r"yields?|jobs report|nonfarm|payrolls?|\bgdp\b|recession|"
    r"earnings|s&p|nasdaq|\bdow\b|wall street|stock market|\bvix\b|"
    r"bitcoin|crypto|\bwar\b|ceasefire|missile|sanctions?|ukraine|"
    r"russia|semiconductors?|nvidia|artificial intelligence|"
    r"\bai\b|shutdown|debt ceiling)\b", re.I)


def read_csv(name, base: Path = LATEST_DIR):
    p = base / name
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def pct(s):
    """'+23.88%' / '-5.24%' / 8.9 -> float percent or nan."""
    if pd.isna(s):
        return float("nan")
    try:
        return float(str(s).replace("%", "").replace(",", ""))
    except ValueError:
        return float("nan")


def md_tables(text):
    """Yield (header_cols, rows) for each markdown table in text."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            i += 1
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= {"-", ":", " "} for c in cells):
                    rows.append(cells)
                i += 1
            yield header, rows
        else:
            i += 1


def section(text, start_pat, end_pats=("## ", "# ")):
    """Return lines of the section starting at a heading matching start_pat."""
    out, inside = [], False
    for line in text.splitlines():
        if re.match(start_pat, line):
            inside = True
            continue
        if inside and any(re.match(p, line) for p in end_pats if p != start_pat):
            break
        if inside:
            out.append(line)
    return out


def parse_macro(path):
    """Pull regime vitals, commodities, chaos ratios from macro_briefing.md."""
    res = {"regime": {}, "commodities": {}, "currencies": {}, "chaos": []}
    if not path.exists():
        return res
    text = path.read_text(encoding="utf-8", errors="replace")

    for header, rows in md_tables(text):
        h = [x.lower() for x in header]
        if "metric" in h and "value" in h:
            for r in rows:
                if len(r) >= 2:
                    res["regime"][r[0]] = r[1]
        elif "commodity" in h and "price" in h:
            for r in rows:
                if len(r) >= 4:
                    res["commodities"][r[0]] = {
                        "price": r[1], "w": pct(r[2]), "m": pct(r[3])}
        elif "pair" in h and "price" in h:
            for r in rows:
                if len(r) >= 4:
                    res["currencies"][r[0]] = {
                        "price": r[1], "w": pct(r[2]), "m": pct(r[3])}
        elif "ratio" in h and "current" in h:
            for r in rows:
                if len(r) >= 5:
                    res["chaos"].append({
                        "name": r[0], "cur": r[1],
                        "w": pct(r[2]), "m": pct(r[3]),
                        "q": pct(r[4]) if len(r) > 4 else float("nan")})
    return res


def movers_block(df, top_n, sign):
    """Group top movers by Subsector -> compact 'sub: SYM +x%, ...' lines."""
    if df.empty:
        return ["_(no data)_"]
    d = df.copy()
    col = "Change %" if "Change %" in d.columns else "Change%"
    if col not in d.columns:
        for c in d.columns:
            if "change" in c.lower() and "%" in c:
                col = c
                break
    d["_pct"] = d[col].map(pct)
    d = d.dropna(subset=["_pct"])
    d = d.sort_values("_pct", ascending=(sign < 0))
    if "Subsector" not in d.columns:
        sub_of, _ = sector_maps()
        symcol = "Symbol" if "Symbol" in d.columns else d.columns[0]
        d["Subsector"] = d[symcol].astype(str).str.upper().map(sub_of).fillna("unclassified")
    symcol = "Symbol" if "Symbol" in d.columns else d.columns[0]

    groups = d.groupby("Subsector")[symcol].apply(
        lambda s: ", ".join(f"{t} {d.set_index(symcol).loc[t, '_pct']:+.1f}%"
                            for t in s.head(4))).to_dict()
    counts = d["Subsector"].value_counts().to_dict()
    order = sorted(groups, key=lambda k: -counts[k])
    lines = []
    shown = 0
    overflow = []
    for sub in order:
        if sub == "unclassified":
            continue
        n = counts[sub]
        if shown >= top_n:
            overflow.append(f"{sub} ({n})")
            continue
        lines.append(f"- **{sub}** ({n}): {groups[sub]}")
        shown += 1
    if overflow:
        lines.append(f"- _other classified ({len(overflow)} subsectors): "
                     f"{', '.join(overflow)}_")
    uncl = d[d["Subsector"] == "unclassified"]
    if len(uncl):
        # Most of today's tape is small caps outside the universe — surface
        # the dominant THEMES so the agent sees the real story.
        namecol = "Name" if "Name" in uncl.columns else symcol
        themed, rest = {}, []
        for _, r in uncl.iterrows():
            sym = str(r[symcol]).upper()
            text = f"{r.get(namecol, '')} {sym}".lower()
            hit = SYMBOL_THEME_HINTS.get(sym) or next(
                (t for t, pat in THEMES if re.search(pat, text)), None)
            (themed.setdefault(hit, []) if hit else rest).append(
                f"{r[symcol]} {r['_pct']:+.1f}%")
        shown_themes = sorted(themed.items(), key=lambda kv: -len(kv[1]))[:5]
        shown_members = {m for _, ms in shown_themes for m in ms}
        for theme, members in shown_themes:
            lines.append(f"- _theme: {theme} ({len(members)}): "
                         f"{', '.join(members[:5])}_")
        leftover = [m for _, ms in sorted(themed.items(), key=lambda kv: -len(kv[1]))[5:]
                    for m in ms] + rest
        if leftover:
            lines.append(f"- _other unclassified ({len(leftover)}): "
                         f"{', '.join(leftover[:6])}_")
    return lines


def _news_item_date(when, pull_date):
    """'11-28 14:34' -> date anchored to the pull year. Items stamped
    after the pull date are from the previous year."""
    m = re.match(r"(\d{2})-(\d{2})", when or "")
    if not m or pull_date is None:
        return None
    mo, dy = int(m.group(1)), int(m.group(2))
    try:
        d = date(pull_date.year, mo, dy)
    except ValueError:
        return None
    if d > pull_date:
        d = date(pull_date.year - 1, mo, dy)
    return d


def news_headlines(path, cap=15, max_age_days=4):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    pm = re.search(r"Pulled (\d{4})-(\d{2})-(\d{2})", text)
    pull_date = date(*map(int, pm.groups())) if pm else None
    items, feed, seen = [], "", set()
    for line in text.splitlines():
        if line.startswith("## "):
            feed = line[3:].strip()
        m = re.match(r"- \*\*([^*]+)\*\*\s*(.+?)\s*\[http", line)
        if m:
            when, title = m.group(1).strip(), m.group(2).strip()
            if title not in seen and not NON_MARKET.search(title):
                seen.add(title)
                items.append((feed, when, title))
    # Drop stale headlines — RSS feeds sometimes serve old items
    # (e.g. MarketWatch Pulse shows months-old stories). Keep items
    # within max_age_days of the pull date; undated items are kept.
    if pull_date is not None:
        dated = [(_news_item_date(w, pull_date), it)
                 for it in items for w in [it[1]]]
        dated = [(d, it) for d, it in dated if d is not None]
        if dated:
            newest = max(d for d, _ in dated)
            keep_dates = {id(it) for d, it in dated
                          if -1 <= (newest - d).days <= max_age_days}
            undated = {id(it) for it in items
                       if _news_item_date(it[1], pull_date) is None}
            items = [it for it in items if id(it) in keep_dates | undated]
    # Group by feed, then round-robin within each group so no single
    # feed crowds out the others. Market-moving headlines
    # (MARKET_BOOST) go first regardless of feed.
    by_feed = {}
    for f, w, t in items:
        by_feed.setdefault(f, []).append((w, t))
    # Priority feeds match by prefix ("Investing.com" ~ "Investing.com — News")
    ordered = []
    for pref in FEED_PRIORITY:
        ordered += [f for f in by_feed if f.startswith(pref) and f not in ordered]
    ordered += [f for f in by_feed if f not in ordered]

    def round_robin(pred):
        queues = [[x for x in by_feed[f] if pred(x[1])] for f in ordered]
        out = []
        while len(out) < cap and any(queues):
            for i, q in enumerate(queues):
                if q and len(out) < cap:
                    w, t = q.pop(0)
                    out.append(f"- [{ordered[i]}] {w} {t}")
        return out

    boosted = round_robin(lambda t: MARKET_BOOST.search(t))
    rest = round_robin(lambda t: not MARKET_BOOST.search(t))
    return (boosted + rest)[:cap]


def build_digest_text(base: Path = LATEST_DIR) -> str:
    """Build the digest markdown from a latest/ directory. Pure — no writes."""
    out = ["# Daily Digest",
           f"*Condensed state of latest/ — read this first; raw files for drill-down.*\n"]

    # ── 1. Regime ──────────────────────────────────────────────────────
    macro = parse_macro(base / "macro_briefing.md")
    out.append("## 1. Regime (macro vitals)\n")
    reg = macro["regime"]
    if reg:
        keep = ["VIX", "S&P 500", "13W T-Bill (^IRX)", "Long Bond (TLT)", "DXY Proxy (UUP)"]
        for k in keep:
            for rk, rv in reg.items():
                if rk.lower().startswith(k.split(" ")[0].lower()) or rk == k:
                    out.append(f"- {rk}: {rv}")
                    break
    comm = macro["commodities"]
    for name, c in comm.items():
        line = f"- {name}: {c['price']}"
        if c["w"] == c["w"]:
            line += f" (w/w {c['w']:+.1f}%, m/m {c['m']:+.1f}%)"
        out.append(line)
    cur = macro.get("currencies", {})
    if cur:
        out.append("\nCurrencies (w/w, m/m):")
        for name, c in cur.items():
            if c["w"] == c["w"]:
                out.append(f"- {name}: {c['price']} ({c['w']:+.1f}%, {c['m']:+.1f}%)")
            else:
                out.append(f"- {name}: {c['price']}")
    if "Oil WTI" in comm and "Oil Brent" in comm:
        try:
            wti = float(comm["Oil WTI"]["price"].replace("$", "").replace(",", ""))
            brent = float(comm["Oil Brent"]["price"].replace("$", "").replace(",", ""))
            out.append(f"- Brent-WTI spread: ${brent - wti:.2f} (war/geopolitical premium)")
        except Exception:
            pass
    chaos = [c for c in macro["chaos"] if c["w"] == c["w"]]
    chaos.sort(key=lambda c: -abs(c["w"]))
    if chaos:
        out.append("\nChaos ratios — biggest weekly moves (UP = that behavior rising):\n")
        for c in chaos[:5]:
            up, dn = RATIO_VALENCE.get(c["name"], ("behavior rising", "behavior falling"))
            meaning = up if c["w"] > 0 else dn
            q = f", q/q {c['q']:+.1f}%" if c.get("q") == c.get("q") else ""
            out.append(f"- {c['name']}: w/w {c['w']:+.1f}%, m/m {c['m']:+.1f}%{q} → {meaning}")

    # Liquidity-cycle panel (Howell framework) — regime + key reads
    liq_path = base / "liquidity.md"
    if liq_path.exists():
        liq = liq_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"\*\*([^*]+)\*\* — composite", liq)
        if m:
            out.append(f"\nLiquidity cycle: **{m.group(1).strip()}**")
        for key in ("Gold/Silver ratio", "HYG/LQD ratio",
                    "Defensives vs cyclicals"):
            for ln in liq.splitlines():
                if key in ln and ln.strip().startswith("|"):
                    cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                    if cells:
                        out.append(f"- {cells[-1]}")
                    break
        out.append("_(detail: liquidity.md)_")
    out.append("")

    # ── 2. Rotation map ────────────────────────────────────────────────
    heat = read_csv("subsector_heat.csv", base)
    out.append("## 2. Rotation map (subsector heat)\n")
    if not heat.empty:
        sec = heat[heat["level"] == "sector"].sort_values("ret_1m_med", ascending=False)
        sub = heat[heat["level"] == "subsector"].sort_values("ret_1m_med", ascending=False)
        out.append("Sectors (1W / 1M / 3M medians, %pos):")
        for _, r in sec.iterrows():
            out.append(f"- {r['name']}: {r['ret_1w_med']:+.1f}% / {r['ret_1m_med']:+.1f}% / "
                       f"{r['ret_3m_med']:+.1f}% | {r['pct_pos_1m']:.0f}% pos")
        out.append("\nSubsectors — leaders by 1M:")
        for _, r in sub.head(6).iterrows():
            flag = " ⚠️1W-vs-1M reversal" if (r["ret_1w_med"] > 0) != (r["ret_1m_med"] > 0) and abs(r["ret_1m_med"]) > 3 else ""
            out.append(f"- {r['name']} ({r['sector']}): 1W {r['ret_1w_med']:+.1f}% / "
                       f"1M {r['ret_1m_med']:+.1f}% / 3M {r['ret_3m_med']:+.1f}%{flag}")
        out.append("\nSubsectors — laggards by 1M:")
        for _, r in sub.tail(6).iloc[::-1].iterrows():
            out.append(f"- {r['name']} ({r['sector']}): 1W {r['ret_1w_med']:+.1f}% / "
                       f"1M {r['ret_1m_med']:+.1f}% / 3M {r['ret_3m_med']:+.1f}%")
        wk = sub.sort_values("ret_1w_med", ascending=False).head(4)
        out.append("\nSubsectors — leaders by 1W (fresh this week):")
        for _, r in wk.iterrows():
            out.append(f"- {r['name']} ({r['sector']}): 1W {r['ret_1w_med']:+.1f}% / "
                       f"1M {r['ret_1m_med']:+.1f}%")
    out.append("")

    # ── 3. Movers ──────────────────────────────────────────────────────
    gainers = read_csv("top_gainers.csv", base)
    losers = read_csv("top_losers.csv", base)
    out.append("## 3. Today's movers (grouped by subsector)\n")
    out.append("_(theme tags are keyword heuristics — spot-check before citing)_\n")
    out.append("**Top gainers:**")
    out += movers_block(gainers, 8, +1)
    out.append("\n**Top losers:**")
    out += movers_block(losers, 6, -1)
    out.append("")

    # ── 4. News ────────────────────────────────────────────────────────
    out.append("## 4. News — top headlines\n")
    out += news_headlines(base / "news.md") or ["_(no news.md)_"]
    out.append("")

    # ── 5. Fundamentals flags ───────────────────────────────────────────
    sfund = read_csv("subsector_fundamentals.csv", base)
    fund = read_csv("fundamentals.csv", base)
    out.append("## 5. Fundamentals flags\n")
    if not sfund.empty and not heat.empty:
        m = sfund[sfund["level"] == "subsector"].merge(
            heat[heat["level"] == "subsector"][["name", "ret_1m_med"]],
            on="name", how="inner")
        flags = []
        for _, r in m.iterrows():
            ret, score = r["ret_1m_med"], r["score_mean"]
            if ret > 3 and score < 4.5:
                flags.append(f"- {r['name']}: price +{ret:.1f}%/1M but fund score {score:.1f} — hollow rally?")
            elif ret < -5 and score > 5.5:
                flags.append(f"- {r['name']}: price {ret:.1f}%/1M but fund score {score:.1f} — beaten-down quality?")
        if flags:
            out.append("Bucket divergences (flags for ticker-level check, not bucket theses):")
            out += flags[:8]
        else:
            out.append("_(no strong bucket divergences)_")
        top_f = sfund[sfund["level"] == "subsector"].nlargest(4, "score_mean")
        bot_f = sfund[sfund["level"] == "subsector"].nsmallest(4, "score_mean")
        out.append("\nFundamental leaders: " +
                   ", ".join(f"{r['name']} {r['score_mean']:.1f}" for _, r in top_f.iterrows()))
        out.append("Fundamental laggards: " +
                   ", ".join(f"{r['name']} {r['score_mean']:.1f}" for _, r in bot_f.iterrows()))
    if not fund.empty and "Total_Score" in fund.columns:
        scored = fund.dropna(subset=["Total_Score"]).sort_values("Total_Score", ascending=False)
        def fmt(r):
            roe = r.get("ROE", float("nan"))
            roe_s = f"{roe * 100:.0f}%" if isinstance(roe, (int, float)) and roe == roe else "?"
            pe = r.get("PE_Ratio", float("nan"))
            pe_s = f"{pe:.0f}" if isinstance(pe, (int, float)) and pe == pe else "?"
            return (f"{r['Ticker']} {r['Total_Score']:.1f} "
                    f"({r.get('Subsector', '?')}, P/E {pe_s}, ROE {roe_s})")
        out.append("\nScored tickers — strongest:")
        for _, r in scored.head(5).iterrows():
            out.append(f"- {fmt(r)}")
        out.append("weakest:")
        for _, r in scored.tail(5).iloc[::-1].iterrows():
            out.append(f"- {fmt(r)}")
    out.append("")

    # ── 6. Cross-flagged names ─────────────────────────────────────────
    out.append("## 6. Cross-flagged names (appear in ≥2 sources — research leads)\n")
    sets = {}
    if not gainers.empty:
        sets["gainers"] = set(gainers.get("Symbol", pd.Series(dtype=str)).astype(str).str.upper())
    if not losers.empty:
        sets["losers"] = set(losers.get("Symbol", pd.Series(dtype=str)).astype(str).str.upper())
    nt52 = read_csv("new_tickers_52w.csv", base)
    if not nt52.empty:
        sets["52w"] = set(nt52["Symbol"].astype(str).str.upper())
    # Fundamentals membership = score EXTREMES only (top/bottom 10) —
    # the full scored set is derived from today's movers, so flagging
    # every scored name would just restate "gainer + 52w".
    if not fund.empty and "Total_Score" in fund.columns:
        scored_f = fund.dropna(subset=["Total_Score"]).sort_values("Total_Score")
        extremes = set(scored_f.head(10)["Ticker"].astype(str).str.upper()) | \
                   set(scored_f.tail(10)["Ticker"].astype(str).str.upper())
        sets["fund_extremes"] = extremes
    from collections import Counter
    cnt = Counter()
    where = {}
    for k, s in sets.items():
        for t in s:
            cnt[t] += 1
            where.setdefault(t, []).append(k)
    leads = [(t, c, where[t]) for t, c in cnt.most_common() if c >= 2]
    if leads:
        sub_of, _ = sector_maps()
        for t, c, srcs in leads[:15]:
            out.append(f"- {t} ({sub_of.get(t, 'unclassified')}): {', '.join(srcs)}")
    else:
        out.append("_(none)_")
    out.append("")

    return "\n".join(out)


def main() -> int:
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    text = build_digest_text()
    path = save_text(text, "digest")
    print(f"Digest written: {path} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
