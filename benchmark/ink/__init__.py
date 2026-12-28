"""Downstream ink ranking on simulated extensions from real scrolls."""

from pathlib import Path
import json

TABLE = Path(__file__).resolve().parents[1] / "metrics" / "ink-windows.json"


def windows(path=TABLE):
    rows = json.loads(path.read_text())
    if [r["ix"] for r in rows] != list(range(351)):
        raise ValueError("Expected the 351 ordered candidate IDs")
    return rows
