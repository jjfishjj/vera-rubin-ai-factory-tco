from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from models.data_calibration import (
    get_trace_profile,
    mlperf_energy_references,
    mlperf_stream_energy_records,
)
from scripts.ingest_public_data import (
    normalize_power_import,
    parse_mlperf_v51,
    parse_mlperf_v61,
    summarize_exgentic_trace,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_fixed_mlperf_snapshots_keep_rounds_and_suites_separate():
    v51, power = parse_mlperf_v51(PROJECT_ROOT / "data/raw/mlperf/v5.1/summary_results.json")
    v61 = parse_mlperf_v61(PROJECT_ROOT / "data/raw/mlperf/v6.1/summary.xlsx")

    assert len(v51) == 586
    assert len(v61) == 226
    assert v51["round"].eq("v5.1").all()
    assert v61["round"].eq("v6.1").all()
    assert v61["system_power_w"].isna().all()
    assert v61["performance_units"].str.lower().str.contains("latency").sum() == 15

    assert len(power) == 24
    datacenter = power[power["suite"].eq("datacenter")]
    edge = power[power["suite"].eq("edge")]
    assert datacenter["system_power_w"].notna().sum() == 12
    assert edge["system_power_w"].notna().sum() == 4
    assert edge["energy_per_stream_mj"].notna().sum() == 8


def test_trace_sample_discards_session_and_message_payloads():
    row = {
        "session_id": "sensitive-session-id",
        "harness": "test_harness",
        "benchmark": "test_benchmark",
        "models": ["example/model"],
        "prompt": "must not be copied",
        "spans": [
            {
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-01-01T00:00:02Z",
                "attributes": {
                    "gen_ai.usage.input_tokens": 12,
                    "gen_ai.usage.output_tokens": 7,
                    "gen_ai.output.messages": [{"tool_calls": [{"args": "private"}, {}]}],
                },
            }
        ],
    }
    summary = summarize_exgentic_trace(row, offset=42)

    assert summary["input_token_sum_over_spans"] == 12
    assert summary["output_token_sum_over_spans"] == 7
    assert summary["tool_call_count_from_output_messages"] == 2
    assert summary["span_envelope_duration_s"] == pytest.approx(2.0)
    assert "session_id" not in summary
    assert "prompt" not in summary
    assert "private" not in repr(summary)


def test_trace_profile_uses_success_span_tokens_and_call_count():
    aggregates = pd.DataFrame(
        [
            {
                "group_type": "harness",
                "group_name": "example",
                "trace_count": 5,
                "avg_llm_calls_per_trace": 4.5,
                "avg_input_tokens_per_successful_span": 800,
                "avg_output_tokens_per_successful_span": 200,
                "avg_total_tokens_per_successful_span": 1000,
                "avg_total_tokens_per_trace": 4000,
                "avg_tool_calls_per_trace": 2.0,
                "avg_duration_s_per_trace": 30,
                "failed_percent": 10,
                "source_revision": "test-revision",
            }
        ]
    )

    profile = get_trace_profile(aggregates, "harness", "example")
    assert profile is not None
    assert profile["agent_steps"] == pytest.approx(4.5)
    assert profile["tokens_per_agent_step"] == pytest.approx(1000)
    assert profile["avg_tool_calls_per_trace"] == pytest.approx(2)
    assert profile["status"] == "dataset_card_aggregate_not_rubin_measurement"
    assert get_trace_profile(aggregates, "harness", "missing") is None


def test_energy_helpers_filter_measurements_by_suite_and_status():
    rows = pd.DataFrame(
        [
            {
                "suite": "datacenter",
                "performance_units": "Tokens/s",
                "power_status": "official_measured_wall_ac_power",
                "energy_per_token_j_derived": 0.05,
                "system_power_w": 1000,
            },
            {
                "suite": "edge",
                "performance_units": "Tokens/s",
                "power_status": "official_measured_wall_ac_power",
                "energy_per_token_j_derived": 0.2,
                "system_power_w": 200,
                "energy_per_stream_mj": None,
            },
            {
                "suite": "edge",
                "performance_units": "Samples/s",
                "power_status": "official_measured_energy_per_stream",
                "energy_per_token_j_derived": None,
                "energy_per_stream_mj": 25,
                "energy_per_stream_j": 0.025,
            },
        ]
    )

    measured = mlperf_energy_references(rows)
    streams = mlperf_stream_energy_records(rows)
    assert len(measured) == 1
    assert measured.iloc[0]["energy_kwh_per_million_tokens_derived"] == pytest.approx(
        0.05 * 1_000_000 / 3_600_000
    )
    assert len(streams) == 1
    assert streams.iloc[0]["suite"] == "edge"
    assert streams.iloc[0]["energy_per_stream_mj"] == pytest.approx(25)


def test_manual_power_import_normalizes_units_without_merging_suites(tmp_path):
    source = tmp_path / "official_power.csv"
    pd.DataFrame(
        [
            {
                "round": "v6.1-manual",
                "suite": "datacenter",
                "result_id": "dc-1",
                "model": "llama-test",
                "scenario": "Server",
                "performance_result": 10000,
                "performance_units": "Tokens/s",
                "power_result": 1000,
                "power_units": "Watts",
                "source_url": "https://example.invalid/dc-1",
            },
            {
                "round": "edge-manual",
                "suite": "edge",
                "result_id": "edge-1",
                "model": "image-test",
                "scenario": "SingleStream",
                "performance_result": 20,
                "performance_units": "Samples/s",
                "power_result": 25,
                "power_units": "millijoules",
                "source_url": "https://example.invalid/edge-1",
            },
        ]
    ).to_csv(source, index=False)

    imported = normalize_power_import(source)
    assert len(imported) == 2
    dc = imported[imported["suite"].eq("datacenter")].iloc[0]
    edge = imported[imported["suite"].eq("edge")].iloc[0]
    assert dc["system_power_w"] == pytest.approx(1000)
    assert dc["energy_per_token_j_derived"] == pytest.approx(0.1)
    assert edge["energy_per_stream_mj"] == pytest.approx(25)
    assert edge["energy_per_stream_j"] == pytest.approx(0.025)
