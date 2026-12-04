from __future__ import annotations

import pandas as pd
import pytest

from models.nim_observability import (
    normalize_benchmark_csv,
    parse_nim_snapshots,
    parse_prometheus_text,
    summarize_nim_runs,
)


def _scrape(*, prompt, output, success, failure, ttft_buckets, ttft_sum, ttft_count,
            tpot_buckets, tpot_sum, tpot_count, e2e_buckets, e2e_sum, e2e_count,
            prompt_hist_buckets, prompt_hist_sum, prompt_hist_count,
            output_hist_buckets, output_hist_sum, output_hist_count,
            waiting, running, cache):
    lines = [
        f'prompt_tokens_total{{model="test-model"}} {prompt}',
        f'generation_tokens_total{{model="test-model"}} {output}',
        f'request_success_total{{model="test-model"}} {success}',
        f'request_failure_total{{model="test-model"}} {failure}',
        f'num_requests_waiting{{model="test-model"}} {waiting}',
        f'num_requests_running{{model="test-model"}} {running}',
        f'gpu_cache_usage_perc{{model="test-model"}} {cache}',
    ]
    histograms = [
        ("time_to_first_token_seconds", ttft_buckets, ttft_sum, ttft_count),
        ("time_per_output_token_seconds", tpot_buckets, tpot_sum, tpot_count),
        ("e2e_request_latency_seconds", e2e_buckets, e2e_sum, e2e_count),
        ("request_prompt_tokens", prompt_hist_buckets, prompt_hist_sum, prompt_hist_count),
        ("request_generation_tokens", output_hist_buckets, output_hist_sum, output_hist_count),
    ]
    for family, buckets, total, count in histograms:
        for upper, value in buckets:
            lines.append(f'{family}_bucket{{model="test-model",le="{upper}"}} {value}')
        lines.extend([
            f'{family}_sum{{model="test-model"}} {total}',
            f'{family}_count{{model="test-model"}} {count}',
        ])
    return "\n".join(lines)


@pytest.fixture
def snapshots():
    start = _scrape(
        prompt=100, output=40, success=10, failure=1,
        ttft_buckets=[("0.1", 1), ("0.5", 5), ("1.0", 10), ("+Inf", 10)], ttft_sum=2, ttft_count=10,
        tpot_buckets=[("0.05", 1), ("0.1", 8), ("0.5", 10), ("+Inf", 10)], tpot_sum=0.6, tpot_count=10,
        e2e_buckets=[("1", 2), ("2", 8), ("5", 10), ("+Inf", 10)], e2e_sum=12, e2e_count=10,
        prompt_hist_buckets=[("128", 2), ("512", 8), ("+Inf", 10)], prompt_hist_sum=2000, prompt_hist_count=10,
        output_hist_buckets=[("32", 2), ("128", 8), ("+Inf", 10)], output_hist_sum=600, output_hist_count=10,
        waiting=0, running=1, cache=0.2,
    )
    end = _scrape(
        prompt=300, output=140, success=20, failure=2,
        ttft_buckets=[("0.1", 3), ("0.5", 11), ("1.0", 20), ("+Inf", 20)], ttft_sum=8, ttft_count=20,
        tpot_buckets=[("0.05", 3), ("0.1", 18), ("0.5", 20), ("+Inf", 20)], tpot_sum=1.5, tpot_count=20,
        e2e_buckets=[("1", 5), ("2", 17), ("5", 20), ("+Inf", 20)], e2e_sum=38, e2e_count=20,
        prompt_hist_buckets=[("128", 5), ("512", 17), ("+Inf", 20)], prompt_hist_sum=5000, prompt_hist_count=20,
        output_hist_buckets=[("32", 5), ("128", 17), ("+Inf", 20)], output_hist_sum=1600, output_hist_count=20,
        waiting=3, running=4, cache=0.75,
    )
    return start, end


def test_prometheus_parser_handles_labels_and_skips_comments():
    samples = parse_prometheus_text('# TYPE example gauge\nexample{model="m\\\"1",zone="a"} 2.5 123')
    assert samples == [{"name": "example", "labels": {"model": 'm"1', "zone": "a"}, "value": 2.5}]


def test_snapshot_import_differences_counters_histograms_and_gauges(snapshots):
    start, end = snapshots
    metadata = {
        "run_id": "trial-1", "workload_id": "anonymous-A", "batch_size": 8,
        "quantization": "FP8", "cache_strategy": "prefix-cache-on", "gpu_count": 2,
        "duration_seconds": 120, "gpu_power_w": 900,
    }
    row = parse_nim_snapshots(start, end, metadata)[0]
    assert row["model"] == "test-model"
    assert row["prompt_tokens"] == pytest.approx(200)
    assert row["output_tokens"] == pytest.approx(100)
    assert row["completed_tasks"] == pytest.approx(10)
    assert row["avg_prompt_tokens_per_request"] == pytest.approx(300)
    assert row["avg_output_tokens_per_request"] == pytest.approx(100)
    assert row["ttft_p95_seconds"] == pytest.approx(0.9375)
    assert row["time_per_output_token_p95_seconds"] == pytest.approx(0.096875)
    assert row["queue_depth_waiting"] == 3
    assert row["queue_depth_running"] == 4
    assert row["kv_cache_usage_pct"] == pytest.approx(75)


def test_cost_per_successful_task_and_tokens_per_watt(snapshots):
    start, end = snapshots
    row = parse_nim_snapshots(start, end, {
        "run_id": "trial-1", "workload_id": "anonymous-A", "batch_size": 8,
        "quantization": "FP8", "cache_strategy": "prefix-cache-on", "gpu_count": 2,
        "duration_seconds": 3600, "gpu_power_w": 1000,
    })[0]
    summary = summarize_nim_runs(
        [row], electricity_price_usd_per_kwh=0.1, pue=1.2,
        non_energy_usd_per_gpu_hour=3.0,
    ).iloc[0]
    assert summary["tokens_per_watt_facility"] == pytest.approx(300 / 3600 / 1200)
    assert summary["electricity_cost_usd"] == pytest.approx(0.12)
    assert summary["non_energy_compute_cost_usd"] == pytest.approx(6.0)
    assert summary["cost_per_completed_task_usd"] == pytest.approx(0.612)


def test_counter_reset_is_rejected(snapshots):
    start, end = snapshots
    reset = end.replace('prompt_tokens_total{model="test-model"} 300', 'prompt_tokens_total{model="test-model"} 2')
    with pytest.raises(ValueError, match="counter reset"):
        parse_nim_snapshots(start, reset, {
            "run_id": "trial-1", "workload_id": "anonymous-A", "batch_size": 1,
            "quantization": "FP8", "cache_strategy": "default", "gpu_count": 1,
            "duration_seconds": 60, "gpu_power_w": 100,
        })


def test_missing_core_nim_counter_is_rejected(snapshots):
    start, end = snapshots
    end_without_success = end.replace('request_success_total{model="test-model"} 20\n', "")
    with pytest.raises(ValueError, match="缺少必要 NIM 指標"):
        parse_nim_snapshots(start, end_without_success, {
            "run_id": "trial-1", "workload_id": "anonymous-A", "batch_size": 1,
            "quantization": "FP8", "cache_strategy": "default", "gpu_count": 1,
            "duration_seconds": 60, "gpu_power_w": 100,
        })


def test_normalized_csv_requires_fields_and_ignores_unapproved_extra_columns():
    frame = pd.DataFrame([{
        "run_id": "r1", "workload_id": "anon", "model": "m1", "batch_size": 4,
        "quantization": "FP8", "cache_strategy": "default", "gpu_count": 1,
        "duration_seconds": 60, "completed_tasks": 2, "prompt_tokens": 100,
        "output_tokens": 50, "gpu_power_w": 500, "e2e_p95_seconds": 4.0,
        "raw_prompt": "must not be retained",
    }])
    row = normalize_benchmark_csv(frame)[0]
    assert row["e2e_p95_seconds"] == 4.0
    assert "raw_prompt" not in row
    with pytest.raises(ValueError, match="缺少必要欄位"):
        normalize_benchmark_csv(frame.drop(columns=["gpu_power_w"]))


def test_power_must_be_measured_and_positive():
    frame = pd.DataFrame([{
        "run_id": "r1", "workload_id": "anon", "model": "m1", "batch_size": 1,
        "quantization": "FP8", "cache_strategy": "default", "gpu_count": 1,
        "duration_seconds": 10, "completed_tasks": 1, "prompt_tokens": 10,
        "output_tokens": 10, "gpu_power_w": 0,
    }])
    with pytest.raises(ValueError, match="外部量測功率"):
        normalize_benchmark_csv(frame)
