#!/usr/bin/env python3
"""Polymarket "obvious BUY NO" screener.

Goal
- Find long-horizon, path-dependent crypto price questions ("hit $X by date")
  where a conservative Deribit-implied touch probability suggests NO should be
  much closer to 1 than the current NO ask.

This is a SCREEN, not a mechanical arb strategy.

Outputs
- Writes (prepends) a markdown section to --out
- Writes a JSON snapshot alongside it (same path + .json)

Model
- Underlying follows GBM with r=0.
- P(touch upper barrier H by time T) via reflection principle.
- Uses Deribit ATM IV for nearest listed expiry to the market end date.

Limitations
- Ignores smile/skew, jumps/fat tails, discrete monitoring, oracle/settlement nuances.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

DERIBIT = "https://www.deribit.com/api/v2"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = os.environ.get("POLYMARKET_CLOB_HOST", "https://clob.polymarket.com")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_ts() -> str:
    return utcnow().isoformat(timespec="seconds")


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_prob_touch_up(S: float, H: float, T: float, sigma: float) -> float | None:
    """Approx probability that S_t touches H (>S) at any time before T.

    GBM with r=0, q=0.
    """
    if S <= 0 or H <= 0 or H <= S or T <= 0 or sigma <= 0:
        return None

    d = math.log(H / S)
    m = -0.5 * sigma * sigma
    srt = sigma * math.sqrt(T)

    z1 = (-d + m * T) / srt
    z2 = (-d - m * T) / srt

    try:
        p = norm_cdf(z1) + math.exp(2.0 * m * d / (sigma * sigma)) * norm_cdf(z2)
    except OverflowError:
        p = norm_cdf(z1)

    return max(0.0, min(1.0, p))


def _rq(session: requests.Session, url: str, params: dict[str, Any] | None = None) -> Any:
    r = session.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


@dataclass
class PMarket:
    id: str
    question: str
    slug: str | None
    url: str | None
    end_dt: dt.datetime
    token_yes: str
    token_no: str
    strike: float
    asset: str  # BTC or ETH

    yes_bid: float | None = None
    yes_ask: float | None = None
    no_bid: float | None = None
    no_ask: float | None = None


_Q_HIT = re.compile(
    r"\b(?:will\s+)?(?:(bitcoin|btc)|(ethereum|eth))\b.*?\bhit\s*\$?([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\b",
    re.IGNORECASE,
)


def _parse_number(num: str, suffix: str | None) -> float:
    x = float(num.replace(",", ""))
    if not suffix:
        return x
    s = suffix.lower()
    if s == "k":
        return x * 1_000.0
    if s == "m":
        return x * 1_000_000.0
    return x


def parse_hit_market(question: str) -> tuple[str, float] | None:
    m = _Q_HIT.search(question or "")
    if not m:
        return None

    # Regex groups:
    # 1: bitcoin|btc (optional)
    # 2: ethereum|eth (optional)
    # 3: number
    # 4: suffix k/m (optional)
    if m.group(1):
        asset = "BTC"
    elif m.group(2):
        asset = "ETH"
    else:
        return None

    strike = _parse_number(m.group(3), m.group(4))
    return asset, strike


def parse_clob_token_ids(v: Any) -> list[str] | None:
    if v is None:
        return None
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                arr = json.loads(s)
                if isinstance(arr, list):
                    return [str(x) for x in arr]
            except Exception:
                return None
    return None


def parse_end_dt(m: dict[str, Any]) -> dt.datetime | None:
    for k in (
        "endDate",
        "end_date",
        "resolveDate",
        "resolutionDate",
        "endDateIso",
        "end_date_iso",
        "end_date_iso8601",
    ):
        v = m.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().replace("Z", "+00:00")
            try:
                return dt.datetime.fromisoformat(s).astimezone(dt.timezone.utc)
            except Exception:
                continue
    return None


def gamma_fetch_markets(session: requests.Session, limit: int, offset: int) -> list[dict[str, Any]]:
    r = session.get(
        f"{GAMMA}/markets",
        params={"active": "true", "closed": "false", "limit": str(limit), "offset": str(offset)},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def clob_best_bid_ask(session: requests.Session, token_id: str) -> tuple[float | None, float | None]:
    r = session.get(f"{CLOB}/book", params={"token_id": token_id}, timeout=20)
    r.raise_for_status()
    ob = r.json()
    if isinstance(ob, list):
        ob = ob[0] if ob else {}
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []

    def _prices(levels: Any) -> list[float]:
        out: list[float] = []
        if not isinstance(levels, list):
            return out
        for lv in levels:
            p = None
            if isinstance(lv, dict):
                p = lv.get("price")
            elif isinstance(lv, (list, tuple)) and lv:
                p = lv[0]
            try:
                if p is not None:
                    out.append(float(p))
            except Exception:
                pass
        return out

    bp = _prices(bids)
    ap = _prices(asks)
    return (max(bp) if bp else None), (min(ap) if ap else None)


def deribit_instruments(session: requests.Session, asset: str) -> list[dict[str, Any]]:
    data = _rq(
        session,
        f"{DERIBIT}/public/get_instruments",
        params={"currency": asset, "kind": "option", "expired": "false"},
    )
    return data.get("result") or []


def deribit_ticker(session: requests.Session, instrument_name: str) -> tuple[float | None, float | None]:
    data = _rq(session, f"{DERIBIT}/public/ticker", params={"instrument_name": instrument_name})
    r = data.get("result") or {}
    u = r.get("underlying_price")
    iv = r.get("mark_iv")
    try:
        underlying = float(u) if u is not None else None
    except Exception:
        underlying = None
    try:
        mark_iv = float(iv) / 100.0 if iv is not None else None
    except Exception:
        mark_iv = None
    return underlying, mark_iv


def nearest_deribit_expiry(atm_iv_by_exp: dict[dt.datetime, float], target: dt.datetime) -> dt.datetime | None:
    if not atm_iv_by_exp:
        return None
    return min(atm_iv_by_exp.keys(), key=lambda e: abs((e - target).total_seconds()))


def build_atm_iv_curve(session: requests.Session, asset: str) -> tuple[float, dict[dt.datetime, float]]:
    inst = deribit_instruments(session, asset)
    now = utcnow()

    # pick any future call to get underlying
    call_any = next((x for x in inst if x.get("option_type") == "call" and int(x.get("expiration_timestamp", 0)) > int(now.timestamp() * 1000)), None)
    if not call_any:
        raise RuntimeError(f"No future Deribit {asset} call instruments found")

    spot, _ = deribit_ticker(session, call_any["instrument_name"])
    if spot is None:
        raise RuntimeError(f"Failed reading Deribit {asset} underlying_price")

    # group calls by expiry
    by_exp: dict[dt.datetime, list[dict[str, Any]]] = {}
    for it in inst:
        if it.get("option_type") != "call":
            continue
        try:
            exp_ms = int(it["expiration_timestamp"])
            expiry = dt.datetime.fromtimestamp(exp_ms / 1000, tz=dt.timezone.utc)
            if expiry <= now:
                continue
            by_exp.setdefault(expiry, []).append(it)
        except Exception:
            continue

    atm_iv_by_exp: dict[dt.datetime, float] = {}
    for expiry, calls in by_exp.items():
        # nearest strike to spot
        try:
            atm = min(calls, key=lambda x: abs(float(x["strike"]) - spot))
        except Exception:
            continue
        u, iv = deribit_ticker(session, atm["instrument_name"])
        if u is None or iv is None:
            continue
        atm_iv_by_exp[expiry] = iv

    return spot, atm_iv_by_exp


def discover_hit_markets(limit_total: int) -> list[PMarket]:
    session = requests.Session()
    out: list[PMarket] = []
    step = 100

    for offset in range(0, limit_total, step):
        markets = gamma_fetch_markets(session, limit=step, offset=offset)
        if not markets:
            break
        for m in markets:
            q = m.get("question") or ""
            parsed = parse_hit_market(q)
            if not parsed:
                continue
            asset, strike = parsed
            end_dt = parse_end_dt(m)
            if end_dt is None:
                continue
            token_ids = parse_clob_token_ids(m.get("clobTokenIds"))
            if not token_ids or len(token_ids) != 2:
                continue

            slug = m.get("slug")
            out.append(
                PMarket(
                    id=str(m.get("id")),
                    question=q,
                    slug=slug,
                    url=f"https://polymarket.com/event/{slug}" if slug else None,
                    end_dt=end_dt,
                    token_yes=str(token_ids[0]),
                    token_no=str(token_ids[1]),
                    strike=float(strike),
                    asset=asset,
                )
            )

    return out


def prepend_section(path: str, section: str) -> None:
    try:
        old = open(path, "r", encoding="utf-8").read()
    except FileNotFoundError:
        old = "# Polymarket long-horizon obvious-NO screen\n\n"

    if old.startswith("#"):
        parts = old.split("\n", 2)
        header = parts[0] + "\n" + (parts[1] if len(parts) > 1 else "") + "\n"
        rest = parts[2] if len(parts) == 3 else ""
        new = header + "\n" + section.strip() + "\n\n" + rest.lstrip()
    else:
        new = section.strip() + "\n\n" + old

    with open(path, "w", encoding="utf-8") as f:
        f.write(new)


def render_md(ts: str, rows: list[dict[str, Any]], min_edge: float) -> str:
    lines: list[str] = []
    lines.append(f"## {ts} — long-horizon BUY NO screen (min edge {min_edge:.2f})")
    lines.append("")
    if not rows:
        lines.append("No candidates met the min-edge threshold this run.")
        lines.append("")
        return "\n".join(lines)

    lines.append("| Market | Asset | Strike | End (UTC) | YES bid/ask | NO bid/ask | Deribit spot | Deribit ATM IV | P(touch) | Edge BUY NO vs ask |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        q = (r["question"] or "").replace("|", "\\|")
        url = r.get("url")
        mcell = f"[{q}]({url})" if url else q
        lines.append(
            "| "
            + " | ".join(
                [
                    mcell,
                    r["asset"],
                    f"{r['strike']:,.0f}",
                    r["end_dt"],
                    f"{r['yes_bid']:.3f}/{r['yes_ask']:.3f}",
                    f"{r['no_bid']:.3f}/{r['no_ask']:.3f}",
                    f"{r['spot']:,.0f}",
                    f"{r['atm_iv']:.2%}",
                    f"{r['p_touch']:.4f}",
                    f"{r['edge_buy_no']:+.3f}",
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("Notes: rough GBM touch approximation; ignores jumps/smile and Polymarket settlement nuances. Screen only.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50000, help="Gamma markets to scan (upper bound)")
    ap.add_argument("--min-edge", type=float, default=0.02, help="Minimum edge vs NO ask (absolute probability points)")
    ap.add_argument("--max-spread", type=float, default=0.20, help="Max allowed spread per outcome")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=str, default="/home/openclaw/ai-workspace/results/polymarket-obvious-no.md")
    args = ap.parse_args()

    ts = iso_ts()

    # discover Polymarket hit markets
    pm = discover_hit_markets(limit_total=args.limit)

    # fetch quotes
    clob = requests.Session()
    quoted: list[PMarket] = []
    for m in pm:
        try:
            m.yes_bid, m.yes_ask = clob_best_bid_ask(clob, m.token_yes)
            m.no_bid, m.no_ask = clob_best_bid_ask(clob, m.token_no)
        except Exception:
            continue
        if (
            m.yes_bid is None
            or m.yes_ask is None
            or m.no_bid is None
            or m.no_ask is None
            or m.yes_ask < m.yes_bid
            or m.no_ask < m.no_bid
        ):
            continue
        if (m.yes_ask - m.yes_bid) > args.max_spread or (m.no_ask - m.no_bid) > args.max_spread:
            continue
        quoted.append(m)

    # build Deribit curves per asset once
    dsession = requests.Session()
    curves: dict[str, tuple[float, dict[dt.datetime, float]]] = {}
    for asset in sorted({m.asset for m in quoted}):
        try:
            curves[asset] = build_atm_iv_curve(dsession, asset)
        except Exception:
            continue

    now = utcnow()
    rows: list[dict[str, Any]] = []

    for m in quoted:
        if m.asset not in curves:
            continue
        spot, atm_iv_by_exp = curves[m.asset]
        expiry = nearest_deribit_expiry(atm_iv_by_exp, m.end_dt)
        if expiry is None:
            continue
        T = max(1e-9, (expiry - now).total_seconds() / (365.0 * 86400.0))
        sigma = atm_iv_by_exp[expiry]

        p_touch = bs_prob_touch_up(spot, m.strike, T, sigma)
        if p_touch is None:
            continue

        edge_buy_no = (1.0 - p_touch) - float(m.no_ask)
        if edge_buy_no < args.min_edge:
            continue

        rows.append(
            {
                "question": m.question,
                "url": m.url,
                "asset": m.asset,
                "strike": m.strike,
                "end_dt": m.end_dt.isoformat(timespec="seconds"),
                "yes_bid": float(m.yes_bid),
                "yes_ask": float(m.yes_ask),
                "no_bid": float(m.no_bid),
                "no_ask": float(m.no_ask),
                "spot": float(spot),
                "atm_iv": float(sigma),
                "deribit_expiry_used": expiry.isoformat(timespec="seconds"),
                "p_touch": float(p_touch),
                "edge_buy_no": float(edge_buy_no),
            }
        )

    rows = sorted(rows, key=lambda r: r["edge_buy_no"], reverse=True)[: args.top]

    md = render_md(ts, rows, args.min_edge)
    prepend_section(args.out, md)

    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"ts": ts, "min_edge": args.min_edge, "n_discovered": len(pm), "n_quoted": len(quoted), "top": rows}, f, indent=2)

    # stdout summary
    print(json.dumps({"ts": ts, "n_discovered": len(pm), "n_quoted": len(quoted), "top": rows[:2]}, indent=2))


if __name__ == "__main__":
    main()
