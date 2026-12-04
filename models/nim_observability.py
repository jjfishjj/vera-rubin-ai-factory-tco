"""NVIDIA NIM Prometheus import and anonymized workload comparison helpers.

NIM counters and classic histograms are differenced between two scrapes so the
result describes an experiment window rather than process-lifetime totals.
Power and deployment configuration are explicit metadata: NIM does not expose
measured power or batch/quantization/cache-strategy labels by default.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Iterable

import pandas as pd


RUN_COLUMNS = [
    "run_id",
    "workload_id",
    "model",
    "batch_size",
    "quantization",
    "cache_strategy",
    "gpu_count",
    "duration_seconds",
    "completed_tasks",
    "prompt_tokens",
    "output_tokens",
    "avg_prompt_tokens_per_request",
    "avg_output_tokens_per_request",
    "ttft_p95_seconds",
    "time_per_output_token_p95_seconds",
    "e2e_p95_seconds",
    "queue_depth_waiting",
    "queue_depth_running",
    "kv_cache_usage_pct",
    "gpu_power_w",
]

REQUIRED_CSV_COLUMNS = [
    "run_id", "workload_id", "model", "batch_size", "quantization",
    "cache_strategy", "gpu_count", "duration_seconds", "completed_tasks",
    "prompt_tokens", "output_tokens", "gpu_power_w",
]
OPTIONAL_NUMERIC_COLUMNS = [
    "avg_prompt_tokens_per_request", "avg_output_tokens_per_request",
    "ttft_p95_seconds", "time_per_output_token_p95_seconds", "e2e_p95_seconds",
    "queue_depth_waiting", "queue_depth_running", "kv_cache_usage_pct",
]

_COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
    "request_failure_total",
)
_GAUGES = (
    "num_requests_waiting",
    "num_requests_running",
    "gpu_cache_usage_perc",
)
_HISTOGRAMS = (
    "time_to_first_token_seconds",
    "time_per_output_token_seconds",
    "e2e_request_latency_seconds",
    "request_prompt_tokens",
    "request_generation_tokens",
)
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def parse_prometheus_text(text: str) -> list[dict[str, Any]]:
    """Parse Prometheus text exposition samples without an extra dependency."""
    samples: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        match = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(.*)$", line)
        if not match:
            raise ValueError(f"Prometheus 第 {line_number} 行格式無效。")
        name, remainder = match.groups()
        labels: dict[str, str] = {}
        remainder = remainder.lstrip()
        if remainder.startswith("{"):
            close = _find_closing_brace(remainder)
            if close < 0:
                raise ValueError(f"Prometheus 第 {line_number} 行標籤括號未關閉。")
            label_text = remainder[1:close]
            labels = _parse_labels(label_text, line_number)
            remainder = remainder[close + 1 :].lstrip()
        pieces = remainder.split()
        if not pieces:
            raise ValueError(f"Prometheus 第 {line_number} 行缺少數值。")
        try:
            value = float(pieces[0])
        except ValueError as exc:
            raise ValueError(f"Prometheus 第 {line_number} 行數值無效。") from exc
        samples.append({"name": name, "labels": labels, "value": value})
    return samples


def _find_closing_brace(text: str) -> int:
    in_quotes = False
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_quotes:
            escaped = True
            continue
        if char == '"':
            in_quotes = not in_quotes
        elif char == "}" and not in_quotes:
            return index
    return -1


def _parse_labels(text: str, line_number: int) -> dict[str, str]:
    labels: dict[str, str] = {}
    pos = 0
    while pos < len(text):
        while pos < len(text) and (text[pos].isspace() or text[pos] == ","):
            pos += 1
        if pos >= len(text):
            break
        match = _LABEL.match(text, pos)
        if not match:
            raise ValueError(f"Prometheus 第 {line_number} 行標籤格式無效。")
        key, value = match.groups()
        value = value.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")
        labels[key] = value
        pos = match.end()
        if pos < len(text) and text[pos] != ",":
            raise ValueError(f"Prometheus 第 {line_number} 行標籤分隔符無效。")
    return labels


def parse_nim_snapshots(
    start_text: str,
    end_text: str,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Convert two NIM /v1/metrics snapshots into one row per model.

    Counter and histogram deltas are bounded to the imported interval. Gauges
    use the ending scrape. Histograms are classic Prometheus buckets; reported
    P95 values are bucket-interpolated estimates, not exact request latencies.
    """
    missing = [key for key in ("workload_id", "batch_size", "quantization", "cache_strategy", "gpu_count", "duration_seconds", "gpu_power_w") if metadata.get(key) in (None, "")]
    if missing:
        raise ValueError("缺少匯入中繼資料：" + ", ".join(missing))
    start = parse_prometheus_text(start_text)
    end = parse_prometheus_text(end_text)
    end_metric_names = {sample["name"] for sample in end}
    required_metrics = {"prompt_tokens_total", "generation_tokens_total", "request_success_total"}
    missing_metrics = sorted(required_metrics - end_metric_names)
    if missing_metrics:
        raise ValueError("結束快照缺少必要 NIM 指標：" + ", ".join(missing_metrics))
    start_index = {_series_key(sample): sample["value"] for sample in start}

    model_names = {
        _model_name(sample["labels"], metadata)
        for sample in end
        if sample["name"] in _COUNTERS + _GAUGES
        or any(sample["name"].startswith(f"{hist}_") for hist in _HISTOGRAMS)
    }
    model_names.discard("")
    if not model_names:
        fallback = str(metadata.get("model", "")).strip()
        if not fallback:
            raise ValueError("快照沒有可辨識的 NIM 指標；請確認使用 NIM 的 /v1/metrics 內容並填入模型名稱。")
        model_names = {fallback}

    output: list[dict[str, Any]] = []
    for model in sorted(model_names):
        counters: dict[str, float] = {}
        for metric in _COUNTERS:
            counters[metric] = sum(
                _delta(sample, start_index)
                for sample in end
                if sample["name"] == metric and _model_name(sample["labels"], metadata) == model
            )

        gauges: dict[str, float | None] = {}
        for metric in _GAUGES:
            values = [
                sample["value"]
                for sample in end
                if sample["name"] == metric and _model_name(sample["labels"], metadata) == model
            ]
            gauges[metric] = max(values) if values else None

        histograms: dict[str, dict[str, Any]] = {}
        for family in _HISTOGRAMS:
            histograms[family] = _histogram_for_model(family, model, end, start_index, metadata)

        completed = counters["request_success_total"]
        prompt_tokens = counters["prompt_tokens_total"]
        output_tokens = counters["generation_tokens_total"]
        prompt_hist = histograms["request_prompt_tokens"]
        output_hist = histograms["request_generation_tokens"]
        avg_prompt = prompt_hist["average"]
        avg_output = output_hist["average"]
        if avg_prompt is None and completed > 0:
            avg_prompt = prompt_tokens / completed
        if avg_output is None and completed > 0:
            avg_output = output_tokens / completed

        base_run_id = str(metadata.get("run_id") or "nim-prometheus-import")
        run_id = base_run_id if len(model_names) == 1 else f"{base_run_id}:{model}"
        cache = gauges["gpu_cache_usage_perc"]
        cache_pct = _cache_percent(cache)
        record = {
            "run_id": run_id,
            "workload_id": str(metadata["workload_id"]).strip(),
            "model": model,
            "batch_size": _number(metadata["batch_size"]),
            "quantization": str(metadata["quantization"]).strip(),
            "cache_strategy": str(metadata["cache_strategy"]).strip(),
            "gpu_count": _number(metadata["gpu_count"]),
            "duration_seconds": _number(metadata["duration_seconds"]),
            "completed_tasks": completed,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "avg_prompt_tokens_per_request": avg_prompt,
            "avg_output_tokens_per_request": avg_output,
            "ttft_p95_seconds": histograms["time_to_first_token_seconds"]["p95"],
            "time_per_output_token_p95_seconds": histograms["time_per_output_token_seconds"]["p95"],
            "e2e_p95_seconds": histograms["e2e_request_latency_seconds"]["p95"],
            "queue_depth_waiting": gauges["num_requests_waiting"],
            "queue_depth_running": gauges["num_requests_running"],
            "kv_cache_usage_pct": cache_pct,
            "gpu_power_w": _number(metadata["gpu_power_w"]),
        }
        _validate_run_record(record, source="Prometheus")
        output.append(record)
    return output


def normalize_benchmark_csv(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate a one-row-per-run anonymized benchmark CSV; ignore other columns."""
    if frame.empty:
        raise ValueError("CSV 沒有資料列。")
    missing = [column for column in REQUIRED_CSV_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("CSV 缺少必要欄位：" + ", ".join(missing))

    records: list[dict[str, Any]] = []
    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        record: dict[str, Any] = {}
        for column in RUN_COLUMNS:
            value = row.get(column)
            if column in {"run_id", "workload_id", "model", "quantization", "cache_strategy"}:
                record[column] = "" if _is_missing(value) else str(value).strip()
            else:
                record[column] = _number(value)
        try:
            _validate_run_record(record, source=f"CSV 第 {row_number} 列")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        records.append(record)
    return records


def empty_run_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=RUN_COLUMNS)


def summarize_nim_runs(
    runs: pd.DataFrame | Iterable[dict[str, Any]],
    *,
    electricity_price_usd_per_kwh: float,
    pue: float,
    non_energy_usd_per_gpu_hour: float = 0.0,
) -> pd.DataFrame:
    """Add comparable energy efficiency and cost-per-successful-task outputs."""
    frame = runs.copy() if isinstance(runs, pd.DataFrame) else pd.DataFrame(list(runs))
    if frame.empty:
        return frame
    for column in RUN_COLUMNS:
        if column not in frame:
            frame[column] = None
    electricity_price = float(electricity_price_usd_per_kwh)
    pue = float(pue)
    non_energy_rate = float(non_energy_usd_per_gpu_hour)
    if electricity_price < 0 or not math.isfinite(electricity_price):
        raise ValueError("電價必須是有限的非負數。")
    if pue < 1 or not math.isfinite(pue):
        raise ValueError("PUE 必須是至少 1.0 的有限數值。")
    if non_energy_rate < 0 or not math.isfinite(non_energy_rate):
        raise ValueError("非電力 GPU 成本必須是有限的非負數。")

    numeric_columns = [
        "duration_seconds", "completed_tasks", "prompt_tokens", "output_tokens",
        "gpu_count", "gpu_power_w",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["total_tokens"] = frame["prompt_tokens"].fillna(0) + frame["output_tokens"].fillna(0)
    frame["total_tokens_per_second"] = frame["total_tokens"] / frame["duration_seconds"].where(frame["duration_seconds"] > 0)
    frame["output_tokens_per_second"] = frame["output_tokens"] / frame["duration_seconds"].where(frame["duration_seconds"] > 0)
    frame["tokens_per_watt_it"] = frame["total_tokens_per_second"] / frame["gpu_power_w"].where(frame["gpu_power_w"] > 0)
    facility_power_w = frame["gpu_power_w"] * pue
    frame["tokens_per_watt_facility"] = frame["total_tokens_per_second"] / facility_power_w.where(facility_power_w > 0)
    frame["output_tokens_per_watt_facility"] = frame["output_tokens_per_second"] / facility_power_w.where(facility_power_w > 0)
    frame["energy_kwh_facility"] = facility_power_w * frame["duration_seconds"] / 3_600_000
    frame["electricity_cost_usd"] = frame["energy_kwh_facility"] * electricity_price
    frame["non_energy_compute_cost_usd"] = (
        frame["gpu_count"] * non_energy_rate * frame["duration_seconds"] / 3600
    )
    frame["total_run_cost_usd"] = frame["electricity_cost_usd"] + frame["non_energy_compute_cost_usd"]
    frame["cost_per_completed_task_usd"] = frame["total_run_cost_usd"] / frame["completed_tasks"].where(frame["completed_tasks"] > 0)
    return frame


def _histogram_for_model(
    family: str,
    model: str,
    end: list[dict[str, Any]],
    start_index: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    metadata: dict[str, Any],
) -> dict[str, float | None]:
    buckets: dict[float, float] = defaultdict(float)
    for sample in end:
        if sample["name"] != f"{family}_bucket" or _model_name(sample["labels"], metadata) != model:
            continue
        bound_text = sample["labels"].get("le")
        if bound_text is None:
            continue
        try:
            bound = float(bound_text)
        except ValueError:
            continue
        buckets[bound] += _delta(sample, start_index)
    p95 = _histogram_quantile(buckets, 0.95) if buckets else None

    sum_delta = 0.0
    count_delta = 0.0
    has_sum = False
    has_count = False
    for sample in end:
        if _model_name(sample["labels"], metadata) != model:
            continue
        if sample["name"] == f"{family}_sum":
            sum_delta += _delta(sample, start_index)
            has_sum = True
        elif sample["name"] == f"{family}_count":
            count_delta += _delta(sample, start_index)
            has_count = True
    average = sum_delta / count_delta if has_sum and has_count and count_delta > 0 else None
    return {"p95": p95, "average": average, "count": count_delta if has_count else 0.0}


def _histogram_quantile(buckets: dict[float, float], quantile: float) -> float | None:
    positive = [(bound, count) for bound, count in buckets.items() if count >= 0]
    positive.sort(key=lambda item: item[0])
    if not positive:
        return None
    if any(current[1] < previous[1] for previous, current in zip(positive, positive[1:])):
        raise ValueError("NIM histogram 的累積 bucket 數不單調，無法估算 P95。")
    total = positive[-1][1]
    if total <= 0:
        return None
    target = quantile * total
    previous_bound = 0.0
    previous_count = 0.0
    for bound, cumulative in positive:
        if cumulative >= target:
            if math.isinf(bound):
                return None
            if cumulative <= previous_count:
                return bound
            fraction = (target - previous_count) / (cumulative - previous_count)
            lower = previous_bound if math.isfinite(previous_bound) else bound
            return lower + (bound - lower) * fraction
        previous_bound = bound
        previous_count = cumulative
    return None


def _delta(sample: dict[str, Any], start_index: dict[tuple[str, tuple[tuple[str, str], ...]], float]) -> float:
    end_value = float(sample["value"])
    start_value = start_index.get(_series_key(sample), 0.0)
    delta = end_value - start_value
    if delta < -1e-9:
        raise ValueError(
            f"計數器 {sample['name']} 在匯入區間內下降，可能遇到 NIM 重啟或 counter reset；請使用同一程序的前後快照。"
        )
    return max(0.0, delta)


def _series_key(sample: dict[str, Any]) -> tuple[str, tuple[tuple[str, str], ...]]:
    return sample["name"], tuple(sorted((str(k), str(v)) for k, v in sample["labels"].items()))


def _model_name(labels: dict[str, str], metadata: dict[str, Any]) -> str:
    for key in ("model", "model_name", "model_id", "served_model_name"):
        if labels.get(key):
            return str(labels[key])
    return str(metadata.get("model", "")).strip()


def _cache_percent(value: float | None) -> float | None:
    if value is None:
        return None
    return value * 100 if 0 <= value <= 1.5 else value


def _validate_run_record(record: dict[str, Any], *, source: str) -> None:
    text_required = ("run_id", "workload_id", "model", "quantization", "cache_strategy")
    for column in text_required:
        if not str(record.get(column, "")).strip():
            raise ValueError(f"{source} 缺少 {column}。")
    numeric_required = ("batch_size", "gpu_count", "duration_seconds", "completed_tasks", "prompt_tokens", "output_tokens", "gpu_power_w")
    for column in numeric_required:
        value = record.get(column)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"{source} 的 {column} 必須是有限數值。")
        if float(value) < 0:
            raise ValueError(f"{source} 的 {column} 不可為負數。")
    if float(record["batch_size"]) < 1 or float(record["gpu_count"]) < 1:
        raise ValueError(f"{source} 的 batch_size 與 gpu_count 必須至少為 1。")
    if float(record["duration_seconds"]) <= 0:
        raise ValueError(f"{source} 的 duration_seconds 必須大於 0。")
    if float(record["gpu_power_w"]) <= 0:
        raise ValueError(f"{source} 的 gpu_power_w 必須大於 0，請提供外部量測功率。")
    for column in OPTIONAL_NUMERIC_COLUMNS:
        value = record.get(column)
        if value is not None and not _is_missing(value):
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"{source} 的 {column} 必須是有限的非負數值。")
    cache_pct = record.get("kv_cache_usage_pct")
    if cache_pct is not None and not _is_missing(cache_pct) and float(cache_pct) > 100:
        raise ValueError(f"{source} 的 kv_cache_usage_pct 不可大於 100。")


def _number(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
