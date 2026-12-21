#!/usr/bin/env python3
"""Small, no-retry NVIDIA API Catalog NIM pilot. Does not store prompt/output text."""
from __future__ import annotations

import concurrent.futures
import csv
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
MAX_TOKENS = 48
TIMEOUT_SECONDS = 90
N_REQUESTS_PER_CONDITION = 12
MAX_CONCURRENCY = 4
OUT_DIR = Path(__file__).resolve().parent / "rerun-output"

# Synthetic, non-sensitive short summaries. The same set is used in each condition.
PROMPTS = [
    "請用繁體中文一句話摘要（最多20字）：圖書館週末提前一小時開館，上午訪客增加，晚班人力不變。",
    "請用繁體中文一句話摘要（最多20字）：診所改在前一晚發送預約提醒，未到診比例下降，排班不變。",
    "請用繁體中文一句話摘要（最多20字）：倉庫把每週盤點改至週四上午，讓主管能在週末前處理差異。",
    "請用繁體中文一句話摘要（最多20字）：公車尖峰時段增加一班車，平均候車時間縮短，路線與票價不變。",
    "請用繁體中文一句話摘要（最多20字）：農場改在清晨灌溉以避開高溫，用水量下降，產量穩定。",
    "請用繁體中文一句話摘要（最多20字）：學校把家長通知集中到每週一寄送，重複訊息減少，緊急公告照常即時發出。",
    "請用繁體中文一句話摘要（最多20字）：咖啡店改用預約取餐時段，午餐尖峰等待縮短，菜單與價格未變。",
    "請用繁體中文一句話摘要（最多20字）：博物館增加週三晚間導覽，平日入館人數上升，週末場次保持原樣。",
    "請用繁體中文一句話摘要（最多20字）：物流中心把紙本交接改成掃碼紀錄，漏填事件減少，工作流程不變。",
    "請用繁體中文一句話摘要（最多20字）：社區將回收日提醒提前一天發送，錯過收運的住戶變少，收運路線不變。",
    "請用繁體中文一句話摘要（最多20字）：健身中心在熱門課程增加候補通知，空位更快補上，教練與課表不變。",
    "請用繁體中文一句話摘要（最多20字）：零售店將補貨檢查改到開店前，缺貨情況減少，營業時間沒有改變。",
]


def now_local() -> str:
    return datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def send_one(prompt: str, label: str, condition: str, api_key: str, *, warmup: bool = False) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8 if warmup else MAX_TOKENS,
        "stream": False,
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
            "http_status": response.status_code,
            "latency_seconds": round(elapsed, 6),
            "model_returned": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "error": None,
            "warmup_excluded": warmup,
        }
        if response.status_code == 200:
            body = response.json()
            usage = body.get("usage") or {}
            row.update({
                "model_returned": body.get("model"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            })
            return row
        # Do not retain the response body; it can contain provider diagnostics.
        row["error"] = "HTTP error; body intentionally not retained"
        return row
    except requests.RequestException as exc:
        return {
            "started_at_taipei": start_wall,
            "condition": condition,
            "request_label": label,
            "http_status": None,
            "latency_seconds": round(time.perf_counter() - start, 6),
            "model_returned": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "error": type(exc).__name__,
            "warmup_excluded": warmup,
        }


def run_serial(prompts: list[str], labels: list[str], api_key: str) -> tuple[list[dict], float]:
    started = time.perf_counter()
    rows = []
    for prompt, label in zip(prompts, labels):
        row = send_one(prompt, label, "concurrency_1", api_key)
        rows.append(row)
        if row["http_status"] in (401, 402, 403, 429) or row["http_status"] is None:
            break
    return rows, time.perf_counter() - started


def run_parallel(prompts: list[str], labels: list[str], api_key: str) -> tuple[list[dict], float]:
    started = time.perf_counter()
    rows = []
    # Small waves let us stop before sending subsequent waves on quota/auth errors.
    for offset in range(0, len(prompts), MAX_CONCURRENCY):
        wave_prompts = prompts[offset : offset + MAX_CONCURRENCY]
        wave_labels = labels[offset : offset + MAX_CONCURRENCY]
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as pool:
            futures = [
                pool.submit(send_one, prompt, label, "concurrency_4", api_key)
                for prompt, label in zip(wave_prompts, wave_labels)
            ]
            wave_rows = [future.result() for future in futures]
        rows.extend(wave_rows)
        if any(r["http_status"] in (401, 402, 403, 429) or r["http_status"] is None for r in wave_rows):
            break
    return rows, time.perf_counter() - started


def summarize(rows: list[dict], wall_seconds: float) -> dict:
    ok = [r for r in rows if r["http_status"] == 200]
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
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "started_at_taipei", "condition", "request_label", "http_status", "latency_seconds",
        "model_returned", "prompt_tokens", "completion_tokens", "total_tokens",
        "error", "warmup_excluded",
    ]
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
    all_rows: list[dict] = []

    # One tiny warm-up request is excluded from both conditions' statistics.
    warmup = send_one(
        "請用繁體中文簡短回答：測試開始。", "warmup", "warmup", api_key, warmup=True
    )
    all_rows.append(warmup)
    if warmup["http_status"] != 200:
        metadata = {
            "started_at_taipei": started_at,
            "finished_at_taipei": now_local(),
            "provider": "NVIDIA API Catalog hosted NIM",
            "api_base": API_BASE,
            "model": MODEL,
            "warmup": warmup,
            "conditions": [],
            "energy_measured": False,
            "stop_reason": f"warmup failed with HTTP {warmup['http_status']}",
        }
        (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        write_csv(OUT_DIR / "requests.csv", all_rows)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 1

    labels = [f"r{i:02d}" for i in range(1, N_REQUESTS_PER_CONDITION + 1)]
    all_summaries = []
    serial_rows: list[dict] = []
    parallel_rows: list[dict] = []
    serial_wall_total = 0.0
    parallel_wall_total = 0.0

    # Pair conditions on matched prompts and alternate their order to reduce order/time bias.
    for chunk_index, offset in enumerate(range(0, N_REQUESTS_PER_CONDITION, MAX_CONCURRENCY)):
        chunk_prompts = PROMPTS[offset : offset + MAX_CONCURRENCY]
        chunk_labels = labels[offset : offset + MAX_CONCURRENCY]
        if chunk_index % 2 == 0:
            order = ("serial", "parallel")
        else:
            order = ("parallel", "serial")
        for condition in order:
            if condition == "serial":
                rows, wall = run_serial(chunk_prompts, chunk_labels, api_key)
                serial_rows.extend(rows)
                serial_wall_total += wall
            else:
                rows, wall = run_parallel(chunk_prompts, chunk_labels, api_key)
                parallel_rows.extend(rows)
                parallel_wall_total += wall
            all_rows.extend(rows)
            if any(r["http_status"] in (401, 402, 403, 429) or r["http_status"] is None for r in rows):
                break
        if any(r["http_status"] in (401, 402, 403, 429) or r["http_status"] is None for r in all_rows[1:]):
            break

    serial_summary = summarize(serial_rows, serial_wall_total)
    parallel_summary = summarize(parallel_rows, parallel_wall_total)
    all_summaries = [serial_summary, parallel_summary]
    errors = [r for r in all_rows if r["http_status"] != 200]
    metadata = {
        "started_at_taipei": started_at,
        "finished_at_taipei": now_local(),
        "provider": "NVIDIA API Catalog hosted NIM",
        "api_base": API_BASE,
        "model_requested": MODEL,
        "model_returned": next((r.get("model_returned") for r in all_rows if r.get("model_returned")), None),
        "test_design": {
            "requests_per_condition_target": N_REQUESTS_PER_CONDITION,
            "conditions": ["concurrency_1", "concurrency_4"],
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "warmup_requests_excluded": 1,
            "matched_synthetic_prompts": True,
            "response_text_saved": False,
            "retries": 0,
        },
        "condition_summaries": all_summaries,
        "energy_measured": False,
        "power_w": None,
        "energy_kwh": None,
        "energy_status": "未測量；hosted API 不提供本測試可用的 GPU/IT 功率遙測",
        "latency_scope": "Client-observed request-to-complete-response; includes network/provider queue and model generation, not isolated server inference latency",
        "p95_note": "Empirical interpolated P95 from a small pilot sample; not a high-confidence service-level estimate.",
        "errors": [{"condition": r["condition"], "label": r["request_label"], "http_status": r["http_status"], "error": r["error"]} for r in errors],
        "stop_reason": "Stopped on auth/quota/rate-limit/transport error; no retry." if errors else None,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT_DIR / "requests.csv", all_rows)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
