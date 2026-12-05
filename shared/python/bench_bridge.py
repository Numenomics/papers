"""Shared bridge to Harlequin targets/gates/metrics and APIN benchmark models."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
HARLEQUIN_ROOT = WORKSPACE_ROOT / "harlequin"
APIN_ROOT = WORKSPACE_ROOT / "apin"


def ensure_harlequin_on_path() -> Path:
    """Add harlequin root to sys.path so `shared.targets`, `shared.gates`, `shared.metrics` import cleanly."""
    if HARLEQUIN_ROOT.exists() and str(HARLEQUIN_ROOT) not in sys.path:
        sys.path.insert(0, str(HARLEQUIN_ROOT))
    return HARLEQUIN_ROOT


def load_apin_manifest() -> dict[str, Any]:
    """Load the APIN model manifest if present."""
    manifest_path = APIN_ROOT / "models" / "manifest.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def write_results_csv(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Write a standardized flat benchmark table for R consumption."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return out_path
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_results_json(payload: dict[str, Any], out_path: Path) -> Path:
    """Write structured benchmark metadata and raw diagnostics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out_path
