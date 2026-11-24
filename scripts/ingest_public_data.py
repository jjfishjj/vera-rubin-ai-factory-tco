from __future__ import annotations

"""Download and normalize pinned public benchmark / agent-trace sources.

The default run downloads small source snapshots only. Individual Exgentic trace
rows contain full prompt/tool content and can be several megabytes each, so they
are fetched only when --trace-sample-count is explicitly set.
"""

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

MLPERF_V51_COMMIT = "5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a"
MLPERF_V61_COMMIT = "6623c6c8bac460c46a8768ac261bc0889c9c7f13"
EXGENTIC_V1_REVISION = "70036b93a04e61b0ea2706a68b962f4f26774587"
EXGENTIC_DATASET = "Exgentic/agent-llm-traces"
EXGENTIC_TRACE_COUNT = 1781

MLPERF_V51_JSON_URL = (
    "https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/"
    f"{MLPERF_V51_COMMIT}/summary_results.json"
)
MLPERF_V61_XLSX_URL = (
    "https://raw.githubusercontent.com/mlcommons/inference_results_v6.1/"
    f"{MLPERF_V61_COMMIT}/summary.xlsx"
)
EXGENTIC_README_URL = (
    "https://huggingface.co/datasets/Exgentic/agent-llm-traces/resolve/"
    f"{EXGENTIC_V1_REVISION}/README.md"
)
EXGENTIC_ROWS_URL = "https://datasets-server.huggingface.co/rows"

NORMALIZED_COLUMNS = [
    "round",
    "suite",
    "division",
    "result_id",
    "submitter",
    "availability",
    "system",
    "nodes",
    "processor",
    "accelerator",
    "accelerator_count",
    "model",
    "scenario",
    "performance_result",
    "performance_units",
    "system_power_w",
    "energy_per_stream_mj",
    "energy_per_stream_j",
    "energy_per_token_j_derived",
    "energy_per_sample_j_derived",
    "power_units_reported",
    "power_status",
    "source_url",
    "source_snapshot",
    "notes",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(20, 180)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    temporary.replace(destination)
    return destination


def _num(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _base_mlperf_row(
    *,
    round_name: str,
    suite: str,
    division: str,
    result_id: str,
    submitter: str,
    availability: str,
    system: str,
    nodes: Any,
    processor: str,
    accelerator: str,
    accelerator_count: Any,
    model: str,
    scenario: str,
    performance_result: Any,
    performance_units: str,
    power_result: Any = None,
    power_units: str = "",
    source_url: str,
    source_snapshot: str,
    notes: str = "",
) -> dict[str, Any]:
    performance = _num(performance_result)
    power = _num(power_result)
    units = power_units.strip().lower()
    system_power_w: float | None = None
    stream_mj: float | None = None
    stream_j: float | None = None
    power_status = "performance_only_no_power_measurement_in_source"
    if power is not None and units in {"watt", "watts", "w"}:
        system_power_w = power
        power_status = "official_measured_wall_ac_power"
    elif power is not None and units in {"millijoule", "millijoules", "mj"}:
        stream_mj = power
        stream_j = power / 1000.0
        power_status = "official_measured_energy_per_stream"
    elif power is not None:
        power_status = "reported_power_unit_not_normalized"

    performance_unit = performance_units.strip().lower()
    energy_per_token = None
    energy_per_sample = None
    if system_power_w is not None and performance and performance > 0:
        if performance_unit in {"token/s", "tokens/s", "tokens per second"}:
            energy_per_token = system_power_w / performance
        elif performance_unit in {"sample/s", "samples/s", "samples per second"}:
            energy_per_sample = system_power_w / performance

    return {
        "round": round_name,
        "suite": suite,
        "division": division,
        "result_id": result_id,
        "submitter": submitter,
        "availability": availability,
        "system": system,
        "nodes": _num(nodes),
        "processor": processor,
        "accelerator": accelerator,
        "accelerator_count": _num(accelerator_count),
        "model": model,
        "scenario": scenario,
        "performance_result": performance,
        "performance_units": performance_units,
        "system_power_w": system_power_w,
        "energy_per_stream_mj": stream_mj,
        "energy_per_stream_j": stream_j,
        "energy_per_token_j_derived": energy_per_token,
        "energy_per_sample_j_derived": energy_per_sample,
        "power_units_reported": power_units,
        "power_status": power_status,
        "source_url": source_url,
        "source_snapshot": source_snapshot,
        "notes": notes,
    }


def parse_mlperf_v51(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize v5.1 Datacenter results and all published power records.

    The small v5.1 Energy Per Stream subset is in the Edge suite; keeping the
    full power subset lets the dashboard show it without treating it as DC data.
    """
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("MLPerf v5.1 summary_results.json must contain a list")

    source_base = (
        "https://github.com/mlcommons/inference_results_v5.1/tree/"
        f"{MLPERF_V51_COMMIT}"
    )
    normalized: list[dict[str, Any]] = []
    power_rows: list[dict[str, Any]] = []
    for item in raw:
        suite = _text(item.get("Suite"))
        if suite.lower() not in {"datacenter", "edge"}:
            continue
        row = _base_mlperf_row(
            round_name="v5.1",
            suite=_text(item.get("Suite")),
            division=_text(item.get("Category")),
            result_id=_text(item.get("ID")),
            submitter=_text(item.get("Submitter")),
            availability=_text(item.get("Availability")),
            system=_text(item.get("System")),
            nodes=item.get("Nodes"),
            processor=_text(item.get("Processor")),
            accelerator=_text(item.get("Accelerator")),
            accelerator_count=item.get("a#"),
            model=_text(item.get("Model")),
            scenario=_text(item.get("Scenario")),
            performance_result=item.get("Performance_Result"),
            performance_units=_text(item.get("Performance_Units")),
            power_result=item.get("Power_Result") if item.get("has_power") else None,
            power_units=_text(item.get("Power_Units")) if item.get("has_power") else "",
            source_url=f"{source_base}/{_text(item.get('Location'))}",
            source_snapshot=f"summary_results.json@{MLPERF_V51_COMMIT}",
            notes=_text(item.get("Notes")),
        )
        if suite.lower() == "datacenter":
            normalized.append(row)
        if row["power_status"] in {
            "official_measured_wall_ac_power",
            "official_measured_energy_per_stream",
        }:
            power_rows.append(row.copy())

    return (
        pd.DataFrame(normalized, columns=NORMALIZED_COLUMNS),
        pd.DataFrame(power_rows, columns=NORMALIZED_COLUMNS),
    )


def parse_mlperf_v61(path: Path) -> pd.DataFrame:
    """Flatten v6.1 workbook performance cells; the source workbook has no power columns."""
    rows: list[dict[str, Any]] = []
    excel = pd.ExcelFile(path)
    for sheet in ("datacenter - closed", "datacenter - open"):
        if sheet not in excel.sheet_names:
            continue
        table = pd.read_excel(path, sheet_name=sheet, header=None)
        if len(table) < 5 or len(table.columns) <= 17:
            continue
        # Workbook uses five-row headers and merged system cells; fill only the
        # system metadata columns so continuation rows keep their own values.
        metadata = table.iloc[5:, :16].astype("string").ffill()
        for col in range(17, len(table.columns)):
            model = _text(table.iat[1, col])
            scenario = _text(table.iat[2, col])
            units = _text(table.iat[3, col])
            if not model or not scenario or not units:
                continue
            for data_pos, source_pos in enumerate(range(5, len(table))):
                value = _num(table.iat[source_pos, col])
                if value is None:
                    continue
                meta = metadata.iloc[data_pos]
                result_id = _text(meta.iloc[0])
                if not result_id:
                    continue
                rows.append(
                    _base_mlperf_row(
                        round_name="v6.1",
                        suite="datacenter",
                        division="closed" if "closed" in sheet else "open",
                        result_id=result_id,
                        submitter=_text(meta.iloc[4]),
                        availability=_text(meta.iloc[5]),
                        system=_text(meta.iloc[6]),
                        nodes=meta.iloc[7],
                        processor=_text(meta.iloc[8]),
                        accelerator=_text(meta.iloc[10]),
                        accelerator_count=meta.iloc[11],
                        model=model,
                        scenario=scenario,
                        performance_result=value,
                        performance_units=units,
                        power_result=None,
                        source_url=(
                            "https://github.com/mlcommons/inference_results_v6.1/blob/"
                            f"{MLPERF_V61_COMMIT}/summary.xlsx"
                        ),
                        source_snapshot=f"summary.xlsx@{MLPERF_V61_COMMIT}",
                        notes=_text(meta.iloc[14]),
                    )
                )
    return pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)


def _markdown_table(text: str, heading: str) -> list[dict[str, str]]:
    match = re.search(re.escape(heading), text, flags=re.IGNORECASE)
    if not match:
        return []
    lines: list[str] = []
    for line in text[match.end() :].splitlines():
        if line.strip().startswith("|"):
            lines.append(line.strip())
        elif lines:
            break
    if len(lines) < 2:
        return []

    def cells(line: str) -> list[str]:
        return [part.strip() for part in line.strip().strip("|").split("|")]

    header = cells(lines[0])
    result = []
    for line in lines[1:]:
        values = cells(line)
        if values and all(re.fullmatch(r":?-{3,}:?", value.replace(" ", "")) for value in values):
            continue
        if len(values) != len(header):
            continue
        result.append(dict(zip(header, values)))
    return result


def _parse_markdown_number(value: Any) -> float | None:
    text = _text(value).replace(",", "")
    if text.endswith("%"):
        text = text[:-1]
    return _num(text)


def _index_rows(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {row.get(key, "").strip(): row for row in rows if row.get(key, "").strip()}


def parse_exgentic_aggregates(readme_path: Path) -> tuple[pd.DataFrame, int, str]:
    """Parse compact full-dataset aggregates from the pinned Hugging Face card."""
    text = readme_path.read_text(encoding="utf-8")
    trace_match = re.search(r"Total Traces\s*:?\s*\*\*(\d[\d,]*)\*\*", text, re.I)
    total_traces = int(trace_match.group(1).replace(",", "")) if trace_match else EXGENTIC_TRACE_COUNT
    license_match = re.search(r"^license:\s*([^\s]+)", text, flags=re.MULTILINE)
    license_id = license_match.group(1) if license_match else "not-stated"

    groups: list[dict[str, Any]] = []
    for group_type, stats_heading, token_heading, key_name in [
        ("model", "#### By Model", "###### Token Usage by Model", "Model"),
        ("harness", "#### By Harness", "###### Token Usage by Harness", "Harness"),
    ]:
        stats = _index_rows(_markdown_table(text, stats_heading), key_name)
        tokens = _index_rows(_markdown_table(text, token_heading), key_name)
        for name, stats_row in stats.items():
            token_row = tokens.get(name, {})
            call_count = _parse_markdown_number(stats_row.get("Avg LLM Calls"))
            trace_total = _parse_markdown_number(token_row.get("Avg. Total Tokens/Trace"))
            groups.append(
                {
                    "group_type": group_type,
                    "group_name": name,
                    "trace_count": _parse_markdown_number(stats_row.get("#Traces")),
                    "avg_llm_calls_per_trace": call_count,
                    "failed_percent": _parse_markdown_number(stats_row.get("Failed (%)")),
                    "avg_input_messages_per_trace": _parse_markdown_number(stats_row.get("Avg Input Messages")),
                    "avg_tool_calls_per_trace": _parse_markdown_number(stats_row.get("Avg Tool Use Calls")),
                    "avg_duration_s_per_trace": _parse_markdown_number(stats_row.get("Avg Duration (s)")),
                    "avg_input_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Request Tokens/Span")),
                    "avg_output_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Response Tokens/Span")),
                    "avg_total_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Total Tokens/Span")),
                    "avg_total_tokens_per_trace": trace_total,
                    "derived_avg_tokens_per_call": trace_total / call_count if trace_total and call_count else None,
                    "source_dataset": EXGENTIC_DATASET,
                    "source_revision": EXGENTIC_V1_REVISION,
                    "license": license_id,
                    "statistics_scope": "dataset-card aggregate; token tables use successful LLM spans only",
                }
            )

    benchmark_stats = _index_rows(_markdown_table(text, "#### By Benchmark"), "Benchmark")
    benchmark_tokens = _index_rows(_markdown_table(text, "###### Token Usage by Benchmark"), "Benchmark")
    for name, stats_row in benchmark_stats.items():
        token_row = benchmark_tokens.get(name, {})
        turns_match = re.search(r"([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)", stats_row.get("Turns (med/mean/max)", ""))
        mean_turns = _num(turns_match.group(2)) if turns_match else None
        groups.append(
            {
                "group_type": "benchmark",
                "group_name": name,
                "trace_count": _parse_markdown_number(stats_row.get("Traces (Sessions)")),
                "avg_llm_calls_per_trace": mean_turns,
                "failed_percent": None,
                "avg_input_messages_per_trace": None,
                "avg_tool_calls_per_trace": None,
                "avg_duration_s_per_trace": None,
                "avg_input_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Request Tokens/Span")),
                "avg_output_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Response Tokens/Span")),
                "avg_total_tokens_per_successful_span": _parse_markdown_number(token_row.get("Avg. Total Tokens/Span")),
                "avg_total_tokens_per_trace": _parse_markdown_number(token_row.get("Avg. Total Tokens/Trace")),
                "derived_avg_tokens_per_call": None,
                "source_dataset": EXGENTIC_DATASET,
                "source_revision": EXGENTIC_V1_REVISION,
                "license": license_id,
                "statistics_scope": "dataset-card aggregate; benchmark mean turns is not guaranteed to equal successful LLM calls",
            }
        )

    return pd.DataFrame(groups), total_traces, license_id


def _count_tool_calls(value: Any) -> int:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return 0
    if isinstance(value, list):
        return sum(_count_tool_calls(item) for item in value)
    if isinstance(value, dict):
        total = 1 if value.get("type") == "tool_call" else 0
        tool_calls = value.get("tool_calls")
        if isinstance(tool_calls, list):
            total += len(tool_calls)
        for key, child in value.items():
            if key != "tool_calls":
                total += _count_tool_calls(child)
        return total
    return 0


def summarize_exgentic_trace(row: dict[str, Any], *, offset: int) -> dict[str, Any]:
    """Drop prompt/tool payloads and retain only trace-level numeric telemetry."""
    spans = row.get("spans") or []
    input_tokens = 0
    output_tokens = 0
    input_token_spans = 0
    output_token_spans = 0
    tool_calls = 0
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    for span in spans:
        attrs = span.get("attributes") or {}
        input_value = _num(attrs.get("gen_ai.usage.input_tokens"))
        output_value = _num(attrs.get("gen_ai.usage.output_tokens"))
        if input_value is not None:
            input_tokens += int(input_value)
            input_token_spans += 1
        if output_value is not None:
            output_tokens += int(output_value)
            output_token_spans += 1
        tool_calls += _count_tool_calls(attrs.get("gen_ai.output.messages"))
        for name, bucket in (("start_time", starts), ("end_time", ends)):
            timestamp = span.get(name)
            if timestamp:
                parsed = pd.to_datetime(timestamp, utc=True, errors="coerce")
                if not pd.isna(parsed):
                    bucket.append(parsed)
    duration = None
    if starts and ends:
        duration = max(ends).timestamp() - min(starts).timestamp()
    return {
        "sample_offset": offset,
        "harness": _text(row.get("harness")),
        "benchmark": _text(row.get("benchmark")),
        "models": ", ".join(row.get("models") or []),
        "span_count": len(spans),
        "input_token_sum_over_spans": input_tokens,
        "output_token_sum_over_spans": output_tokens,
        "total_token_sum_over_spans": input_tokens + output_tokens,
        "input_token_span_count": input_token_spans,
        "output_token_span_count": output_token_spans,
        "tool_call_count_from_output_messages": tool_calls,
        "span_envelope_duration_s": duration,
        "source_dataset": EXGENTIC_DATASET,
        "source_revision": EXGENTIC_V1_REVISION,
        "content_policy": "prompt, output text, tool arguments and results intentionally discarded",
    }


def fetch_exgentic_trace_sample(count: int, *, total_traces: int = EXGENTIC_TRACE_COUNT) -> pd.DataFrame:
    if count < 0:
        raise ValueError("trace sample count must be non-negative")
    if count == 0:
        return pd.DataFrame()
    count = min(count, total_traces)
    offsets = (
        [total_traces // 2]
        if count == 1
        else [round(i * (total_traces - 1) / (count - 1)) for i in range(count)]
    )
    samples: list[dict[str, Any]] = []
    session = requests.Session()
    for offset in offsets:
        params = {
            "dataset": EXGENTIC_DATASET,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": 1,
            "revision": EXGENTIC_V1_REVISION,
        }
        response = None
        for attempt in range(3):
            try:
                response = session.get(EXGENTIC_ROWS_URL, params=params, timeout=(20, 180))
                response.raise_for_status()
                payload = response.json()
                row_items = payload.get("rows", [])
                if not row_items:
                    raise RuntimeError(f"Hugging Face returned no trace row at offset {offset}")
                samples.append(summarize_exgentic_trace(row_items[0]["row"], offset=offset))
                print(f"Summarized Exgentic trace offset {offset} ({len(samples)}/{len(offsets)})")
                break
            except (requests.RequestException, ValueError, RuntimeError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Unable to fetch trace offset {offset}: {error}") from error
                time.sleep(2**attempt)
    return pd.DataFrame(samples)


def normalize_power_import(path: Path) -> pd.DataFrame:
    """Normalize a manually exported official Power CSV using the supplied template."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(path)
    else:
        raw = pd.read_csv(path)
    required = {"result_id", "model", "scenario", "power_result", "power_units", "source_url"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Power import missing required columns: {', '.join(sorted(missing))}")
    rows = []
    for _, item in raw.iterrows():
        rows.append(
            _base_mlperf_row(
                round_name=_text(item.get("round")) or "manual-import",
                suite=_text(item.get("suite")) or "datacenter",
                division=_text(item.get("division")) or "",
                result_id=_text(item.get("result_id")),
                submitter=_text(item.get("submitter")),
                availability=_text(item.get("availability")),
                system=_text(item.get("system")),
                nodes=item.get("nodes"),
                processor=_text(item.get("processor")),
                accelerator=_text(item.get("accelerator")),
                accelerator_count=item.get("accelerator_count"),
                model=_text(item.get("model")),
                scenario=_text(item.get("scenario")),
                performance_result=item.get("performance_result"),
                performance_units=_text(item.get("performance_units")),
                power_result=item.get("power_result"),
                power_units=_text(item.get("power_units")),
                source_url=_text(item.get("source_url")),
                source_snapshot=f"manual-import:{path.name}",
                notes=_text(item.get("measurement_notes")),
            )
        )
    return pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)


def _write_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "round",
        "suite",
        "division",
        "result_id",
        "submitter",
        "availability",
        "system",
        "nodes",
        "processor",
        "accelerator",
        "accelerator_count",
        "model",
        "scenario",
        "performance_result",
        "performance_units",
        "power_result",
        "power_units",
        "source_url",
        "measurement_notes",
    ]
    if not path.exists():
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def run(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data_dir).resolve()
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_mlperf = raw_dir / "mlperf"
    raw_hf = raw_dir / "exgentic" / "v1"
    for directory in (raw_mlperf, raw_hf, processed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source_files = {
        "mlperf_v51": (MLPERF_V51_JSON_URL, raw_mlperf / "v5.1" / "summary_results.json"),
        "mlperf_v61": (MLPERF_V61_XLSX_URL, raw_mlperf / "v6.1" / "summary.xlsx"),
        "exgentic_v1_card": (EXGENTIC_README_URL, raw_hf / "README.md"),
    }
    for url, path in source_files.values():
        if args.offline:
            if not path.exists():
                raise FileNotFoundError(f"Missing source snapshot in --offline mode: {path}")
        else:
            download_file(url, path, force=args.force)

    v51_all, v51_power = parse_mlperf_v51(source_files["mlperf_v51"][1])
    v61 = parse_mlperf_v61(source_files["mlperf_v61"][1])
    aggregates, total_traces, license_id = parse_exgentic_aggregates(source_files["exgentic_v1_card"][1])

    v51_path = processed_dir / "mlperf_v5_1_datacenter.csv"
    power_path = processed_dir / "mlperf_v5_1_power_records.csv"
    v61_path = processed_dir / "mlperf_v6_1_datacenter_performance.csv"
    aggregate_path = processed_dir / "exgentic_v1_trace_aggregates.csv"
    v51_all.to_csv(v51_path, index=False)
    v51_power.to_csv(power_path, index=False)
    v61.to_csv(v61_path, index=False)
    aggregates.to_csv(aggregate_path, index=False)

    trace_sample_count = int(args.trace_sample_count)
    trace_sample_path = processed_dir / "exgentic_v1_trace_sample_metrics.csv"
    if trace_sample_count:
        if args.offline:
            if not trace_sample_path.exists():
                raise FileNotFoundError(
                    "Offline trace sampling requires an existing sample snapshot: "
                    f"{trace_sample_path}; omit --trace-sample-count or run online once."
                )
            trace_samples = pd.read_csv(trace_sample_path)
            if len(trace_samples) != min(trace_sample_count, total_traces):
                raise ValueError(
                    f"Offline sample has {len(trace_samples)} rows, but "
                    f"{trace_sample_count} were requested. Re-run online to refresh it."
                )
        else:
            trace_samples = fetch_exgentic_trace_sample(trace_sample_count, total_traces=total_traces)
            trace_samples.to_csv(trace_sample_path, index=False)
    elif trace_sample_path.exists() and args.force:
        trace_sample_path.unlink()

    template_path = data_dir / "templates" / "mlperf_power_import_template.csv"
    _write_template(template_path)
    manual_path = None
    if args.mlperf_power_import:
        imported = normalize_power_import(Path(args.mlperf_power_import))
        manual_path = processed_dir / "mlperf_manual_power_import.csv"
        imported.to_csv(manual_path, index=False)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "normalizer": "scripts/ingest_public_data.py",
        "normalizer_version": 1,
        "source_policy": "pinned_public_snapshots; MLPerf rounds stay separate; Rubin scenario assumptions are never overwritten",
        "sources": {
            name: {
                "url": url,
                "local_path": str(path.relative_to(data_dir)),
                "sha256": sha256_file(path),
            }
            for name, (url, path) in source_files.items()
        },
        "source_revisions": {
            "mlperf_v5.1": MLPERF_V51_COMMIT,
            "mlperf_v6.1": MLPERF_V61_COMMIT,
            "exgentic_v1": EXGENTIC_V1_REVISION,
        },
        "counts": {
            "mlperf_v5_1_datacenter_rows": len(v51_all),
            "mlperf_v5_1_power_rows": len(v51_power),
            "mlperf_v5_1_datacenter_wall_power_rows": int(
                (v51_power["suite"].str.lower().eq("datacenter") & v51_power["system_power_w"].notna()).sum()
            ) if len(v51_power) else 0,
            "mlperf_v5_1_edge_wall_power_rows": int(
                (v51_power["suite"].str.lower().eq("edge") & v51_power["system_power_w"].notna()).sum()
            ) if len(v51_power) else 0,
            "mlperf_v5_1_edge_energy_per_stream_rows": int(
                (v51_power["suite"].str.lower().eq("edge") & v51_power["energy_per_stream_j"].notna()).sum()
            ) if len(v51_power) else 0,
            "mlperf_v6_1_datacenter_performance_rows": len(v61),
            "mlperf_v6_1_power_rows_in_source": 0,
            "exgentic_v1_card_total_traces": total_traces,
            "exgentic_v1_aggregate_groups": len(aggregates),
            "exgentic_v1_raw_trace_sample_rows": trace_sample_count,
        },
        "exgentic_license": license_id,
        "notes": [
            "MLPerf v5.1 summary_results.json includes 12 Datacenter power records; W is the submitted system-level AC-at-wall power under the MLPerf Power rules.",
            "MLPerf v5.1 Energy Per Stream records are millijoules in the Edge suite and are kept separate from Datacenter Watts.",
            "Energy per token/sample is derived only where a measured Watt value and matching throughput unit exist; it is not a separate MLCommons reported metric.",
            "MLPerf v6.1 workbook is performance-only; no power values are inferred from TDP, throughput, supply ratings, or older rounds.",
            "The Exgentic v1 README contains aggregate tables; input/output-token table statistics are for successful spans only.",
            "Raw trace sample, when requested, retains counts and timestamps only; message text, outputs, tool arguments and results are discarded.",
        ],
        "manual_power_import": str(manual_path) if manual_path else None,
    }
    manifest_path = processed_dir / "ingestion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Project data directory")
    parser.add_argument("--offline", action="store_true", help="Normalize only already-downloaded pinned snapshots")
    parser.add_argument("--force", action="store_true", help="Re-download source snapshots and replace outputs")
    parser.add_argument(
        "--trace-sample-count",
        type=int,
        default=0,
        help="Fetch this many deterministic, de-contented trace summaries from HF (each raw row may be several MB; default: 0)",
    )
    parser.add_argument("--mlperf-power-import", help="Optional official Power CSV/XLSX converted to the included template")
    args = parser.parse_args(argv)
    try:
        manifest = run(args)
    except Exception as error:
        print(f"Data ingestion failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"Manifest: {Path(args.data_dir).resolve() / 'processed' / 'ingestion_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
