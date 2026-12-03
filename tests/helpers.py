"""Build small synthetic raw files in the same layout as the course CSVs."""

from __future__ import annotations

from pathlib import Path


def _block_rows(rows):
    """rows: list of (timestamp_string, close) -> list of 8-field lists."""
    out = []
    for ts, close in rows:
        out.append([ts, close - 0.5, close, close + 1.0, close - 1.0, 1000.0, 10, 5])
    return out


def write_raw_csv(path: Path, asset: str, trade, bid, ask) -> Path:
    """trade, bid, ask: lists of (timestamp_string, close_price).

    The three blocks may have different lengths, like the real files.
    """
    t, b, a = _block_rows(trade), _block_rows(bid), _block_rows(ask)
    n = max(len(t), len(b), len(a))
    lines = [
        "BarTp,Trade,,,,,,,,BarTp,Bid,,,,,,,,BarTp,Ask,,,,,,",
        "," * 25,
        f"{asset} US Equity,,,,,,,,,{asset} US Equity,,,,,,,,,{asset} US Equity,,,,,,,",
        "Dates,Open,Close,High,Low,Value,Volume,Number Ticks,,"
        "Dates,Open,Close,High,Low,Value,Volume,Number Ticks,,"
        "Dates,Open,Close,High,Low,Value,Volume,Number Ticks",
    ]
    empty = [""] * 8
    for i in range(n):
        tr = t[i] if i < len(t) else empty
        bi = b[i] if i < len(b) else empty
        ak = a[i] if i < len(a) else empty
        cells = list(map(str, tr)) + [""] + list(map(str, bi)) + [""] + list(map(str, ak))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")
    return path
