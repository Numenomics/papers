"""Populate the manuscript bake-off table from verified ``apin`` run artifacts.

Reads ``manuscript/bakeoff_pending.json`` (nine engine rows, three hardware
lanes) and fills the ``cpu-1``, ``cpu-N`` and ``gpu-T4`` columns directly from
``apin`` run documents, with no manual copy-pasting:

* ``apin.run.v1`` (``apin_eval.colab_orchestrator.collect`` output), where the
  headline Bias-ESS for a case is
  ``per_case[case_id][method]["bias_ess"]["bias_ess"]``; or
* a ``gpu-T4`` scorecard bundle/payload (``scripts/colab_bench_gpu_t4.py``
  ``_scorecard_to_payload``), where the same value is carried per case under
  ``metrics.cases[*]`` (``bias_ess``, or the ``min_ess_bulk`` ESS proxy).

Each populated cell is the paired median, across identical scorable cases,
of ``method Bias-ESS / numenomics Bias-ESS`` on that lane.  The incumbent row
reads ``1.00`` when present, a measured-but-failed method reads ``0.00``, and
a method unmeasured on the lane (absent from the run, or without a paired
scorable incumbent case) keeps ``--``.  Values are formatted to three
significant digits.  Rows, lane columns and every other key of the input
document are preserved exactly; only the supplied lanes and ``--status``
change.  Standard library only, deterministic (cases are visited in sorted
order and method aliases resolve in a fixed priority order).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping

RUN_SCHEMA = "apin.run.v1"
MISSING = "--"

LANES = ("cpu-1", "cpu-N", "gpu-T4")

# The exact nine engine row names in manuscript/bakeoff_pending.json, in order.
ROW_NAMES = (
    "numenomics (this engine)",
    "nutpie 0.16.11 (C-ABI)",
    "CmdStan 2.40.0 (diag_e)",
    "CmdStan 2.40.0 (dense_e)",
    "CmdStan 2.40.0 (Pathfinder-8)",
    "walnutpie",
    "BlackJAX 1.7.1 (NUTS)",
    "BlackJAX 1.7.1 (Tempered SMC)",
    "NumPyro 0.22.0",
)
REFERENCE_ROW = ROW_NAMES[0]

# Canonical apin method IDs -> bake-off row, in alias-priority order.
METHOD_TO_ROW = {
    "numenomics": "numenomics (this engine)",
    "numenomics_gpu_t4": "numenomics (this engine)",
    "nutpie": "nutpie 0.16.11 (C-ABI)",
    "cmdstan_diag_e": "CmdStan 2.40.0 (diag_e)",
    "cmdstan_nuts_diag_e_cold": "CmdStan 2.40.0 (diag_e)",
    "cmdstan_nuts_diag_e_warm": "CmdStan 2.40.0 (diag_e)",
    "cmdstan_dense_e": "CmdStan 2.40.0 (dense_e)",
    "cmdstan_nuts_dense_e_cold": "CmdStan 2.40.0 (dense_e)",
    "cmdstan_nuts_dense_e_warm": "CmdStan 2.40.0 (dense_e)",
    "cmdstan_pathfinder": "CmdStan 2.40.0 (Pathfinder-8)",
    "pathfinder": "CmdStan 2.40.0 (Pathfinder-8)",
    "walnutpie": "walnutpie",
    "blackjax_nuts": "BlackJAX 1.7.1 (NUTS)",
    "blackjax_nuts_t4": "BlackJAX 1.7.1 (NUTS)",
    "blackjax_smc": "BlackJAX 1.7.1 (Tempered SMC)",
    "numpyro": "NumPyro 0.22.0",
}
ROW_TO_METHODS: dict[str, tuple[str, ...]] = {
    row: tuple(m for m, r in METHOD_TO_ROW.items() if r == row) for row in ROW_NAMES
}
# Incumbent method per lane: the GPU lane reports numenomics_gpu_t4.
REFERENCE_METHODS_BY_LANE = {
    "cpu-1": ("numenomics", "numenomics_gpu_t4"),
    "cpu-N": ("numenomics", "numenomics_gpu_t4"),
    "gpu-T4": ("numenomics_gpu_t4", "numenomics"),
}

# Keys carrying a per-case Bias-ESS (headline first), then the GPU scorecard
# ESS proxy.  ``bias_ess`` itself may be a number or the collect() sub-dict.
_BIAS_KEYS = (
    "bias_ess",
    "headline_bias_ess",
    "bias_ess_median",
    "min_bias_ess",
    "case_bias_ess",
    "bias_ess_value",
)
_VALUE_KEYS = _BIAS_KEYS + ("min_ess_bulk", "min_ess")


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text == MISSING:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _bias_ess_value(value: Any) -> float | None:
    """Headline Bias-ESS from a ``bias_ess`` field (number or collect() dict)."""
    if isinstance(value, Mapping):
        for key in ("bias_ess", "headline_bias_ess", "bias_ess_median", "min_bias_ess"):
            if key in value:
                number = _finite_float(value[key])
                if number is not None:
                    return number
        return None
    return _finite_float(value)


def _value_from_mapping(entry: Mapping[str, Any]) -> float | None:
    if "bias_ess" in entry:
        number = _bias_ess_value(entry["bias_ess"])
        if number is not None:
            return number
    for key in _VALUE_KEYS[1:]:
        if key in entry:
            raw = entry[key]
            number = _bias_ess_value(raw) if isinstance(raw, Mapping) else _finite_float(raw)
            if number is not None:
                return number
    return None


def _value_from_entry(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        return _value_from_mapping(entry)
    return _finite_float(entry)


def _has_value_key(entry: Mapping[str, Any]) -> bool:
    return any(key in entry for key in _VALUE_KEYS)


def _is_unavailable(entry: Any) -> bool:
    """True for collect() cells that were never measured (status unavailable)."""
    if not isinstance(entry, Mapping):
        return False
    status = entry.get("status")
    if status == "unavailable":
        return True
    return isinstance(status, Mapping) and bool(status) and set(status) <= {"unavailable"}


def _normalise_method(method: Any) -> str:
    text = str(method).strip().lower()
    if text.startswith("snap:") and ":" in text:
        text = text.rsplit(":", 1)[-1].strip()
    if text.startswith(("numenomics:", "bridgestan:")):
        return "numenomics"
    if text.startswith("native:") and text.endswith("numenomics-worker"):
        return "numenomics"
    return text


def _extract_per_case_dict(per_case: Mapping[str, Any]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for case_id, methods in per_case.items():
        if not isinstance(methods, Mapping):
            continue
        for method, entry in methods.items():
            if _is_unavailable(entry):
                continue
            out.setdefault(str(case_id), {})[str(method)] = _value_from_entry(entry)
    return out


def _extract_per_case_list(rows: Any) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or _is_unavailable(row):
            continue
        case_id = row.get("case_id") or row.get("case")
        method = row.get("method") or row.get("method_id")
        if isinstance(case_id, str) and case_id and method:
            out.setdefault(case_id, {})[str(method)] = _value_from_mapping(row)
    return out


def _payload_method(payload: Mapping[str, Any]) -> str | None:
    for key in ("method", "method_id", "method_family"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    snap_id = payload.get("id")
    if isinstance(snap_id, str) and ":" in snap_id and snap_id.strip():
        return snap_id.rsplit(":", 1)[-1].strip() or None
    return None


def _payload_hardware(payload: Mapping[str, Any]) -> str | None:
    for key in ("hardware_profile", "hardware", "profile", "lane"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    snap_id = payload.get("id")
    if isinstance(snap_id, str):
        for part in snap_id.split(":"):
            if part in LANES:
                return part
    return None


def _add_scorecard_payload(
    payload: Any, out: dict[str, dict[str, float | None]], lane: str | None
) -> None:
    if not isinstance(payload, Mapping):
        return
    hardware = _payload_hardware(payload)
    if lane is not None and hardware is not None and hardware != lane:
        return
    method = _payload_method(payload)
    if not method:
        return
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}

    added = False
    # Scorer-style per-case maps, e.g. metrics.case_bias_ess == {case: value}.
    for source in (metrics, payload):
        for key in ("case_bias_ess", "bias_ess_by_case", "bias_ess_per_case"):
            per_case = source.get(key)
            if isinstance(per_case, Mapping):
                for case_id, raw in per_case.items():
                    value = _bias_ess_value(raw)
                    if value is not None:
                        out.setdefault(str(case_id), {})[method] = value
                        added = True

    rows: Any = None
    for source in (metrics, payload):
        for key in ("cases", "per_case"):
            if isinstance(source.get(key), list):
                rows = source[key]
                break
        if rows is not None:
            break
    if rows:
        for row in rows:
            if not isinstance(row, Mapping) or _is_unavailable(row):
                continue
            case_id = row.get("case") or row.get("case_id") or row.get("name")
            # Only rows carrying a Bias-ESS/ESS value count as measured; older
            # scorecards without one leave the cell as "--", not as a failure.
            if not (isinstance(case_id, str) and case_id) or not _has_value_key(row):
                continue
            out.setdefault(case_id, {})[method] = _value_from_mapping(row)
            added = True
    if added:
        return

    # Payload-level Bias-ESS fallback: one pseudo-case shared by every method
    # in the bundle, so methods in the same bundle still pair against each
    # other.  (primary_score / rung scores are a different metric: not used.)
    for source in (payload, metrics):
        value = _value_from_mapping(source)
        if value is not None:
            out.setdefault("", {})[method] = value
            return


def _scorecard_payloads(doc: Any) -> list[Any] | None:
    if isinstance(doc, list):
        return [item for item in doc if isinstance(item, Mapping)] or None
    if isinstance(doc, Mapping):
        if isinstance(doc.get("runs"), list):
            return doc["runs"]
        if any(key in doc for key in ("method", "method_id", "method_family")):
            return [doc]
        posterior = doc.get("posterior_gpu_t4")
        if isinstance(posterior, Mapping):
            return [posterior]
        snap_id = doc.get("id")
        if isinstance(snap_id, str) and ":" in snap_id and ("metrics" in doc or "cases" in doc):
            return [doc]
    return None


def extract_bias_ess(doc: Any, lane: str | None = None) -> dict[str, dict[str, float | None]]:
    """Normalise a run document to ``{case_id: {method_id: Bias-ESS | None}}``.

    Accepts an ``apin.run.v1`` document (``per_case`` mapping or list), a
    ``gpu-T4`` scorecard bundle (``runs`` list), a single scorecard payload,
    or a bare list of scorecard payloads.  ``None`` marks a measured cell
    with no scorable Bias-ESS; ``unavailable`` cells are omitted entirely.
    When ``lane`` is given, scorecard payloads stamped with a different
    hardware profile are skipped (never pooled across hardware profiles).
    """
    if isinstance(doc, tuple):
        merged: dict[str, dict[str, float | None]] = {}
        for item in doc:
            for cid, methods in extract_bias_ess(item, lane=lane).items():
                merged.setdefault(cid, {}).update(methods)
        return merged
    if isinstance(doc, Mapping) and "schema" in doc and doc["schema"] != RUN_SCHEMA:
        raise ValueError(f"expected schema {RUN_SCHEMA!r}, got {doc['schema']!r}")
    if isinstance(doc, Mapping) and "per_case" in doc:
        per_case = doc["per_case"]
        if isinstance(per_case, Mapping):
            return _extract_per_case_dict(per_case)
        if isinstance(per_case, list):
            return _extract_per_case_list(per_case)
        raise ValueError("per_case must be an object or a list")
    payloads = _scorecard_payloads(doc)
    if payloads is not None:
        out: dict[str, dict[str, float | None]] = {}
        for payload in payloads:
            _add_scorecard_payload(payload, out, lane)
        return out
    raise ValueError(
        "unrecognized run.json shape: expected an apin.run.v1 document with "
        "per_case, or a gpu-T4 scorecard with runs/method payloads"
    )


# Backwards-friendly alias.
collect_bias_ess = extract_bias_ess


def format_ratio(value: float) -> str:
    """Format a ratio to three significant digits (``1.00``, ``0.00``)."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"cannot format non-finite ratio {value!r}")
    if number == 0.0:
        return "0.00"
    text = format(number, ".3g")
    mantissa, separator, exponent = text.partition("e")
    digits = mantissa.lstrip("-").replace(".", "").lstrip("0")
    missing = 3 - len(digits)
    if missing > 0:
        mantissa += "." if "." not in mantissa else ""
        mantissa += "0" * missing
    return mantissa + separator + exponent if separator else mantissa


def _row_entry(
    normalised: Mapping[str, float | None], row: str
) -> tuple[bool, float | None]:
    for method in ROW_TO_METHODS[row]:
        if method in normalised:
            return True, normalised[method]
    return False, None


def paired_median_ratios(
    per_case: Mapping[str, Mapping[str, Any]], lane: str = "cpu-1"
) -> dict[str, float | None]:
    """Paired median Bias-ESS ratio vs the incumbent, per engine row.

    Only identical scorable cases count: both the method and the incumbent
    must carry a finite Bias-ESS, the incumbent's must be positive, and the
    method's may be zero (a measured failure contributes a 0 ratio).  Rows
    with no such case map to ``None``.
    """
    if lane not in LANES:
        raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}")
    reference_methods = REFERENCE_METHODS_BY_LANE[lane]
    ratios: dict[str, list[float]] = {row: [] for row in ROW_NAMES}
    for case_id in sorted(per_case, key=str):
        methods = per_case[case_id]
        if not isinstance(methods, Mapping):
            continue
        normalised = {_normalise_method(m): _finite_float(v) for m, v in methods.items()}
        ref_present, ref_value = False, None
        for method in reference_methods:
            if method in normalised:
                ref_present, ref_value = True, normalised[method]
                break
        ref_scorable = ref_present and ref_value is not None and ref_value > 0
        for row in ROW_NAMES:
            present, value = _row_entry(normalised, row)
            if not present:
                continue
            if row == REFERENCE_ROW:
                if ref_scorable:
                    ratios[row].append(1.0)
            elif ref_scorable and value is not None and value >= 0:
                ratios[row].append(value / ref_value)  # type: ignore[operator]
    return {
        row: (float(statistics.median(values)) if values else None)
        for row, values in ratios.items()
    }


def compute_column(
    per_case: Mapping[str, Mapping[str, Any]], lane: str = "cpu-1"
) -> dict[str, str]:
    """Bake-off cells for one lane: ``{engine row name: formatted cell}``."""
    if lane not in LANES:
        raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}")
    medians = paired_median_ratios(per_case, lane=lane)
    reference_methods = REFERENCE_METHODS_BY_LANE[lane]

    present_any = {row: False for row in ROW_NAMES}
    present_with_scorable_ref = {row: False for row in ROW_NAMES}
    reference_present = False
    for case_id in sorted(per_case, key=str):
        methods = per_case[case_id]
        if not isinstance(methods, Mapping):
            continue
        normalised = {_normalise_method(m): _finite_float(v) for m, v in methods.items()}
        ref_value = None
        ref_scorable = False
        for method in reference_methods:
            if method in normalised:
                reference_present = True
                ref_value = normalised[method]
                ref_scorable = ref_value is not None and ref_value > 0
                break
        for row in ROW_NAMES:
            present, _value = _row_entry(normalised, row)
            if not present:
                continue
            present_any[row] = True
            if ref_scorable:
                present_with_scorable_ref[row] = True

    cells: dict[str, str] = {}
    for row in ROW_NAMES:
        median = medians[row]
        if median is not None:
            cells[row] = format_ratio(median)
        elif row == REFERENCE_ROW:
            # Incumbent measured but failed (zero / unscorable) on this lane.
            cells[row] = "0.00" if reference_present else MISSING
        elif present_with_scorable_ref[row]:
            # Measured against a scorable incumbent but yielded no Bias-ESS.
            cells[row] = "0.00"
        else:
            cells[row] = MISSING
    return cells


def populate(
    doc: Mapping[str, Any],
    lane_docs: Mapping[str, Any] | None = None,
    *,
    status: str | None = None,
) -> dict[str, Any]:
    """Return a copy of the bake-off document with the given lanes populated.

    ``lane_docs`` maps lane names (``cpu-1``/``cpu-N``/``gpu-T4``) to raw run
    documents.  Only those lanes are recomputed; every other cell, row and
    top-level key is preserved exactly, and the input is not mutated.
    """
    if not isinstance(doc, Mapping) or not isinstance(doc.get("engines"), list):
        raise ValueError("bakeoff JSON must be an object with an engines list")
    out = copy.deepcopy(dict(doc))
    for lane, run_doc in (lane_docs or {}).items():
        if lane not in LANES:
            raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}")
        if run_doc is None:
            continue
        cells = compute_column(extract_bias_ess(run_doc, lane=lane), lane=lane)
        for engine in out["engines"]:
            if isinstance(engine, dict) and engine.get("name") in cells:
                engine[lane] = cells[engine["name"]]
    if status is not None:
        out["status"] = status
    return out


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    default_in = Path(__file__).resolve().parent / "manuscript" / "bakeoff_pending.json"
    parser = argparse.ArgumentParser(
        description="Populate manuscript/bakeoff_pending.json from apin run.json artifacts."
    )
    parser.add_argument("--cpu1", "--cpu-1", dest="cpu1", type=Path, nargs="+", default=None,
                        help="one or more apin.run.v1 run.json files for the cpu-1 lane")
    parser.add_argument("--cpuN", "--cpu-N", dest="cpuN", type=Path, nargs="+", default=None,
                        help="one or more apin.run.v1 run.json files for the cpu-N lane")
    parser.add_argument("--gpuT4", "--gpu-T4", dest="gpuT4", type=Path, nargs="+", default=None,
                        help="one or more apin.run.v1 or gpu-T4 scorecard run.json files for the gpu-T4 lane")
    parser.add_argument("--in-json", "--in_json", dest="in_json", type=Path, default=default_in,
                        help="bake-off JSON to populate (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write the populated JSON (default: the --in-json path)")
    parser.add_argument("--status", default=None,
                        help="replacement status string for the output document")
    args = parser.parse_args(argv)

    doc = _load_json(args.in_json)
    def _load_one_or_many(paths: list[Path]) -> Any:
        return _load_json(paths[0]) if len(paths) == 1 else tuple(_load_json(p) for p in paths)

    lane_docs: dict[str, Any] = {}
    if args.cpu1 is not None:
        lane_docs["cpu-1"] = _load_one_or_many(args.cpu1)
    if args.cpuN is not None:
        lane_docs["cpu-N"] = _load_one_or_many(args.cpuN)
    if args.gpuT4 is not None:
        lane_docs["gpu-T4"] = _load_one_or_many(args.gpuT4)

    populated = populate(doc, lane_docs, status=args.status)
    out_path = args.out if args.out is not None else args.in_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(populated, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
