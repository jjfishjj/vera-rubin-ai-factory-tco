#!/usr/bin/env python3
"""Second hosted NIM pilot; no retries, no request IDs, outputs stay local."""
from __future__ import annotations
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import requests

API_BASE = "https://integrate.api.nvidia.com/v1"
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
MAX_TOKENS = int(os.environ.get("NIM_MAX_TOKENS", "256"))
ENABLE_THINKING = os.environ.get("NIM_ENABLE_THINKING", "true").lower() in ("1", "true", "yes")
TIMEOUT_SECONDS = 90
N_REQUESTS_PER_CONDITION = 12
MAX_CONCURRENCY = 4
OUT_DIR = Path(__file__).resolve().parent / os.environ.get("NIM_RUN_SUBDIR", "attempt1_reasoning_default")
SOURCE_RUNNER = OUT_DIR.parent.parent / "hosted_nim_pilot_2026-12-08" / "run_pilot.py"

spec = importlib.util.spec_from_file_location("pilot1_source", SOURCE_RUNNER)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load baseline prompt source: {SOURCE_RUNNER}")
pilot1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot1)
PROMPTS = pilot1.PROMPTS


def now_local() -> str:
    return datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def send_one(prompt: str, label: str, prompt_id: str, condition: str, api_key: str, *, warmup: bool = False) -> tuple[dict, dict]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8 if warmup else MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
    }
    start_wall = now_local()
    start = time.perf_counter()
    try:
        response = requests.post(
            f"{API_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            json=payload,
            timeout=TIMEOUT_SECONDS,
        )
        elapsed = time.perf_counter() - start
        row = {
            "started_at_taipei": start_wall,
            "condition": condition,
            "request_label": label,
            "prompt_id": prompt_id,
            "http_status": response.status_code,
            "latency_seconds": round(elapsed, 6),
            "model_returned": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
            "finish_reason": None,
            "output_truncated_by_cap": None,
            "error": None,
            "warmup_excluded": warmup,
        }
        answer = {"condition": condition, "request_label": label, "prompt_id": prompt_id, "response_text": "", "warmup_excluded": warmup}
        if response.status_code == 200:
            body = response.json()
            if body.get("error"):
                row["error"] = "provider error object in HTTP 200 response; details not retained"
                return row, answer
            usage = body.get("usage") or {}
            choices = body.get("choices") or []
            choice = choices[0] if choices else {}
            message = choice.get("message") or {}
            text = message.get("content") or ""
            finish_reason = choice.get("finish_reason")
            completion_tokens = usage.get("completion_tokens")
            completion_details = usage.get("completion_tokens_details") or {}
            row.update({
                "model_returned": body.get("model"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": completion_tokens,
                "total_tokens": usage.get("total_tokens"),
                "reasoning_tokens": completion_details.get("reasoning_tokens"),
                "finish_reason": finish_reason,
                "output_truncated_by_cap": (finish_reason == "length" or (completion_tokens is not None and int(completion_tokens) >= payload["max_tokens"])),
            })
            answer["response_text"] = text
            return row, answer
        # Do not retain provider error bodies; they can contain diagnostics or account data.
        row["error"] = "HTTP error; response body intentionally not retained"
        return row, answer
    except requests.RequestException as exc:
        return {
            "started_at_taipei": start_wall,
            "condition": condition,
            "request_label": label,
            "prompt_id": prompt_id,
            "http_status": None,
            "latency_seconds": round(time.perf_counter() - start, 6),
            "model_returned": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
            "finish_reason": None,
            "output_truncated_by_cap": None,
            "error": type(exc).__name__,
            "warmup_excluded": warmup,
        }, {"condition": condition, "request_label": label, "prompt_id": prompt_id, "response_text": "", "warmup_excluded": warmup}


def should_stop(rows: list[dict]) -> bool:
    # Any failed request stops this run; no retries, and no additional waves are sent.
    return any(r.get("http_status") != 200 or r.get("error") for r in rows)


def run_serial(prompts: list[str], labels: list[str], ids: list[str], api_key: str) -> tuple[list[dict], list[dict], float]:
    started = time.perf_counter()
    rows, answers = [], []
    for prompt, label, prompt_id in zip(prompts, labels, ids):
        row, answer = send_one(prompt, label, prompt_id, "concurrency_1", api_key)
        rows.append(row)
        answers.append(answer)
        if should_stop([row]):
            break
    return rows, answers, time.perf_counter() - started


def run_parallel(prompts: list[str], labels: list[str], ids: list[str], api_key: str) -> tuple[list[dict], list[dict], float]:
    started = time.perf_counter()
    rows, answers = [], []
    for offset in range(0, len(prompts), MAX_CONCURRENCY):
        wave_prompts = prompts[offset:offset + MAX_CONCURRENCY]
        wave_labels = labels[offset:offset + MAX_CONCURRENCY]
        wave_ids = ids[offset:offset + MAX_CONCURRENCY]
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as pool:
            futures = [pool.submit(send_one, p, l, i, "concurrency_4", api_key)
                       for p, l, i in zip(wave_prompts, wave_labels, wave_ids)]
            results = [f.result() for f in futures]
        rows.extend(item[0] for item in results)
        answers.extend(item[1] for item in results)
        if should_stop(rows):
            break
    return rows, answers, time.perf_counter() - started


def summarize(rows: list[dict], wall_seconds: float) -> dict:
    ok = [r for r in rows if r["http_status"] == 200 and not r.get("error")]
    latencies = [float(r["latency_seconds"]) for r in ok if r.get("latency_seconds") is not None]
    prompt_tokens = [int(r["prompt_tokens"]) for r in ok if r.get("prompt_tokens") is not None]
    completion_tokens = [int(r["completion_tokens"]) for r in ok if r.get("completion_tokens") is not None]
    total_tokens = [int(r["total_tokens"]) for r in ok if r.get("total_tokens") is not None]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "requests_sent": len(rows),
        "successful_requests": len(ok),
        "failed_requests": len(rows) - len(ok),
        "wall_seconds": round(wall_seconds, 6),
        "requests_per_second": round(len(ok) / wall_seconds, 6) if wall_seconds > 0 else None,
        "latency_p50_seconds": round(percentile(latencies, 0.50), 6) if latencies else None,
        "latency_p95_seconds": round(percentile(latencies, 0.95), 6) if latencies else None,
        "latency_mean_seconds": round(statistics.mean(latencies), 6) if latencies else None,
        "latency_min_seconds": round(min(latencies), 6) if latencies else None,
        "latency_max_seconds": round(max(latencies), 6) if latencies else None,
        "prompt_tokens": sum(prompt_tokens) if prompt_tokens else None,
        "completion_tokens": sum(completion_tokens) if completion_tokens else None,
        "total_tokens": sum(total_tokens) if total_tokens else None,
        "completion_tokens_per_second_wall": round(sum(completion_tokens) / wall_seconds, 6) if completion_tokens and wall_seconds > 0 else None,
        "total_tokens_per_second_wall": round(sum(total_tokens) / wall_seconds, 6) if total_tokens and wall_seconds > 0 else None,
        "outputs_at_cap": sum(bool(r.get("output_truncated_by_cap")) for r in ok),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    api_key = os.environ.get("NVIDIA_API_KEY", "")
    if not api_key:
        print("Missing NVIDIA_API_KEY", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = now_local()
    prompt_sha256 = hashlib.sha256("\n".join(PROMPTS).encode("utf-8")).hexdigest()
    all_rows: list[dict] = []
    all_answers: list[dict] = []
    warm_row, warm_answer = send_one("請用繁體中文簡短回答：測試開始。", "warmup", "warmup", "warmup", api_key, warmup=True)
    all_rows.append(warm_row)
    all_answers.append(warm_answer)
    serial_rows, serial_answers, serial_wall = [], [], 0.0
    parallel_rows, parallel_answers, parallel_wall = [], [], 0.0
    stop_reason = None
    if should_stop([warm_row]):
        stop_reason = f"warmup failed (HTTP {warm_row.get('http_status')}); stopped before measured requests"
    else:
        labels = [f"r{i:02d}" for i in range(1, N_REQUESTS_PER_CONDITION + 1)]
        prompt_ids = [f"p{i:02d}" for i in range(1, N_REQUESTS_PER_CONDITION + 1)]
        for chunk_index, offset in enumerate(range(0, N_REQUESTS_PER_CONDITION, MAX_CONCURRENCY)):
            chunk_prompts = PROMPTS[offset:offset + MAX_CONCURRENCY]
            chunk_labels = labels[offset:offset + MAX_CONCURRENCY]
            chunk_ids = prompt_ids[offset:offset + MAX_CONCURRENCY]
            order = ("serial", "parallel") if chunk_index % 2 == 0 else ("parallel", "serial")
            for condition in order:
                if condition == "serial":
                    rows, answers, wall = run_serial(chunk_prompts, chunk_labels, chunk_ids, api_key)
                    serial_rows.extend(rows)
                    serial_answers.extend(answers)
                    serial_wall += wall
                else:
                    rows, answers, wall = run_parallel(chunk_prompts, chunk_labels, chunk_ids, api_key)
                    parallel_rows.extend(rows)
                    parallel_answers.extend(answers)
                    parallel_wall += wall
                all_rows.extend(rows)
                all_answers.extend(answers)
                if should_stop(rows):
                    bad = next(r for r in rows if r.get("http_status") != 200 or r.get("error"))
                    status = bad.get("http_status")
                    stop_reason = f"HTTP/API/transport error at {bad['condition']} {bad['request_label']} (HTTP {status}); stopped immediately without retry"
                    break
            if stop_reason:
                break
    summaries = [summarize(serial_rows, serial_wall), summarize(parallel_rows, parallel_wall)]
    successful = [r for r in all_rows if r.get("http_status") == 200 and not r.get("error") and not r.get("warmup_excluded")]
    errors = [r for r in all_rows if r.get("http_status") != 200 or r.get("error")]
    metadata = {
        "format": "hosted_nim_pilot_round2/v1",
        "started_at_taipei": started_at,
        "finished_at_taipei": now_local(),
        "provider": "NVIDIA API Catalog hosted NIM",
        "pricing_label_at_test_time": "NVIDIA official model catalog currently labels this model as a Free Endpoint; testing stops on any HTTP/API/transport error, with no retries or purchases.",
        "pricing_source": "https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b",
        "api_base": API_BASE,
        "model_requested": MODEL,
        "run_label": OUT_DIR.name,
        "model_returned": next((r.get("model_returned") for r in all_rows if r.get("model_returned")), None),
        "test_design": {
            "requests_per_condition_target": N_REQUESTS_PER_CONDITION,
            "conditions": ["concurrency_1", "concurrency_4"],
            "max_tokens_measured": MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
            "warmup_max_tokens": 8,
            "temperature": 0,
            "warmup_requests_excluded": 1,
            "matched_synthetic_prompts": True,
            "prompt_source": "../hosted_nim_pilot_2026-12-08/run_pilot.py",
            "prompt_set_sha256": prompt_sha256,
            "response_text_saved_locally": True,
            "provider_request_ids_saved": False,
            "retries": 0,
            "stop_on_any_error": True,
        },
        "condition_summaries": summaries,
        "quality_assessment": {
            "measured_successful_requests": len(successful),
            "output_cap": MAX_TOKENS,
            "outputs_at_cap": sum(bool(r.get("output_truncated_by_cap")) for r in successful),
            "completeness_and_quality_checked": False,
            "status": "Pending manual review of local responses.csv",
        },
        "energy_measured": False,
        "power_w": None,
        "energy_kwh": None,
        "energy_status": "未測量；hosted API 未提供本測試可用的 GPU/IT 功率遙測",
        "latency_scope": "Client-observed request-to-complete-response; includes network/provider queue and model generation, not isolated server inference latency.",
        "p95_note": "Empirical interpolated P95 from at most 12 observations per condition; a small pilot sample, not a high-confidence service-level estimate.",
        "errors": [{"condition": r.get("condition"), "label": r.get("request_label"), "http_status": r.get("http_status"), "error": r.get("error")} for r in errors],
        "stop_reason": stop_reason,
    }
    write_csv(OUT_DIR / "requests.csv", all_rows, [
        "started_at_taipei", "condition", "request_label", "prompt_id", "http_status", "latency_seconds",
        "model_returned", "prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "finish_reason",
        "output_truncated_by_cap", "error", "warmup_excluded",
    ])
    write_csv(OUT_DIR / "responses.csv", all_answers, ["condition", "request_label", "prompt_id", "response_text", "warmup_excluded"])
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"finished_at_taipei": metadata["finished_at_taipei"], "summaries": summaries, "successful_measured_requests": len(successful), "errors": metadata["errors"], "stop_reason": stop_reason, "outputs_at_cap": metadata["quality_assessment"]["outputs_at_cap"]}, ensure_ascii=False, indent=2))
    return 0 if not errors else 1

if __name__ == "__main__":
    raise SystemExit(main())
