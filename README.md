# polymarket-obvious-no-scanner

Screen Polymarket CLOB markets for **long-horizon “BUY NO” candidates** where the outcome looks extremely unlikely *under conservative Deribit-implied (risk-neutral) approximations*, but the Polymarket **NO ask** is still cheap enough to clear a minimum edge threshold.

This is **not** mechanical arb and **not** trading advice.

## What it does
- Pulls active Polymarket markets via Gamma
- Filters for crypto price path-dependent questions like:
  - “Will Bitcoin hit $150k by <date>?”
  - “Will Ethereum hit $X by <date>?”
- Maps the end date to the nearest Deribit options expiry
- Uses a rough GBM touch probability (reflection principle) with Deribit ATM IV
- Computes:
  - `edge_buy_no = (1 - P_touch) - NO_ask`
- Emits a small markdown report and JSON.

## Quick start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

python scan.py --min-edge 0.02 --limit 50000 --out ../..//results/polymarket-obvious-no.md
```

Environment:
- `POLYMARKET_CLOB_HOST` (optional): defaults to `https://clob.polymarket.com`

## Notes
- Touch markets are path-dependent; this uses a simplified model.
- Fees/spreads are not modeled; enforce a min edge (default 2 cents) as a crude buffer.
