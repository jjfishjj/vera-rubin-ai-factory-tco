"""Helpers for keeping public measurements and modeled scenarios distinct."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from models.common import PROJECT_ROOT


DATA_DIR = PROJECT_ROOT / "data"


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_public_datasets(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load normalized public datasets, returning empty frames when absent."""
    root = Path(data_dir) if data_dir else DATA_DIR
    processed = root / "processed"
    return {
        "mlperf_v61": _read_csv(processed / "mlperf_v6_1_datacenter_performance.csv"),
        "mlperf_v51": _read_csv(processed / "mlperf_v5_1_datacenter.csv"),
        "mlperf_power": _read_csv(processed / "mlperf_v5_1_power_records.csv"),
        "manual_power_import": _read_csv(processed / "mlperf_manual_power_import.csv"),
        "exgentic_aggregates": _read_csv(processed / "exgentic_v1_trace_aggregates.csv"),
        "exgentic_trace_sample": _read_csv(processed / "exgentic_v1_trace_sample_metrics.csv"),
    }


def get_trace_profile(
    aggregates: pd.DataFrame,
    group_type: str,
    group_name: str,
) -> dict[str, Any] | None:
    """Return a trace-derived workload profile for a model, harness, or benchmark."""
    if aggregates.empty:
        return None
    rows = aggregates[
        (aggregates["group_type"].astype(str) == group_type)
        & (aggregates["group_name"].astype(str) == group_name)
    ]
    if rows.empty:
        return None
    row = rows.iloc[0].to_dict()
    calls = _number(row.get("avg_llm_calls_per_trace"))
    tokens_per_call = _number(row.get("avg_total_tokens_per_successful_span"))
    if not tokens_per_call:
        input_tokens = _number(row.get("avg_input_tokens_per_successful_span")) or 0.0
        output_tokens = _number(row.get("avg_output_tokens_per_successful_span")) or 0.0
        tokens_per_call = input_tokens + output_tokens or None
    if not calls or not tokens_per_call:
        return None
    return {
        "group_type": group_type,
        "group_name": group_name,
        "trace_count": _number(row.get("trace_count")),
        "agent_steps": calls,
        "tokens_per_agent_step": tokens_per_call,
        "avg_input_tokens_per_call": _number(row.get("avg_input_tokens_per_successful_span")),
        "avg_output_tokens_per_call": _number(row.get("avg_output_tokens_per_successful_span")),
        "avg_tokens_per_trace": _number(row.get("avg_total_tokens_per_trace")),
        "avg_tool_calls_per_trace": _number(row.get("avg_tool_calls_per_trace")),
        "avg_duration_s_per_trace": _number(row.get("avg_duration_s_per_trace")),
        "failed_percent": _number(row.get("failed_percent")),
        "source": f"Exgentic/agent-llm-traces v1 ({row.get('source_revision', '')})",
        "status": "dataset_card_aggregate_not_rubin_measurement",
        "token_note": "input/output tokens per successful span; failed spans excluded by the source card",
    }


def mlperf_energy_references(power_rows: pd.DataFrame) -> pd.DataFrame:
    """Return system-level measured-AC rows with a derived J/token reference."""
    if power_rows.empty:
        return pd.DataFrame()
    rows = power_rows.copy()
    rows["energy_kwh_per_million_tokens_derived"] = (
        pd.to_numeric(rows.get("energy_per_token_j_derived"), errors="coerce")
        * 1_000_000.0
        / 3_600_000.0
    )
    rows = rows[
        rows.get("power_status", pd.Series(dtype=str)).astype(str).eq("official_measured_wall_ac_power")
        & rows.get("suite", pd.Series(dtype=str)).astype(str).str.lower().eq("datacenter")
        & rows.get("performance_units", pd.Series(dtype=str)).astype(str).str.lower().isin(
            ["tokens/s", "token/s", "tokens per second"]
        )
        & rows["energy_kwh_per_million_tokens_derived"].notna()
    ]
    return rows.reset_index(drop=True)


def mlperf_stream_energy_records(power_rows: pd.DataFrame) -> pd.DataFrame:
    """Return directly reported Energy Per Stream records, kept in their own suite."""
    if power_rows.empty:
        return pd.DataFrame()
    rows = power_rows.copy()
    rows = rows[
        rows.get("energy_per_stream_j", pd.Series(dtype=float)).notna()
        & rows.get("power_status", pd.Series(dtype=str)).astype(str).eq(
            "official_measured_energy_per_stream"
        )
    ]
    return rows.reset_index(drop=True)


def _number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if pd.notna(result) else None
