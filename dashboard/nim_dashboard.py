"""Streamlit UI for importing and comparing anonymized NVIDIA NIM runs."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from models.nim_observability import (
    RUN_COLUMNS,
    normalize_benchmark_csv,
    parse_nim_snapshots,
    summarize_nim_runs,
)


def render_nim_tab(*, electricity_price_usd_per_kwh: float, pue: float) -> None:
    st.subheader("NVIDIA NIM Prometheus｜匿名 workload 實測比較")
    st.caption(
        "匯入前後兩份 NIM /v1/metrics 快照，或匯入整理好的每次測試一列 CSV。"
        "只保存匿名 workload 標籤與數值摘要；不要匯入 prompt、回答、使用者 ID 或工具參數。"
    )
    st.info(
        "NIM 原生指標包含 prompt／generation token、TTFT／每輸出 Token／端到端延遲直方圖、"
        "等待／執行請求數及 GPU KV cache 使用率；預設不含實測功率，也不保證提供 batch、量化或快取策略標籤。"
        "功率與實驗設定需由你提供；功率應填該次測試期間的平均 IT 端功率（如 DCGM 或電表），PUE 另行套用。"
    )

    if "nim_runs" not in st.session_state:
        st.session_state.nim_runs = []
    if "nim_import_status" not in st.session_state:
        st.session_state.nim_import_status = ""

    import_tab, prom_tab = st.tabs(["整理後 CSV 匯入", "NIM Prometheus 快照匯入"])
    with import_tab:
        template = pd.DataFrame(columns=RUN_COLUMNS).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "下載空白 CSV 欄位模板",
            data=template,
            file_name="nim_benchmark_import_template.csv",
            mime="text/csv",
            key="nim_template_download",
        )
        st.caption(
            "每列代表一個測試 run；必要欄位含 workload/model、batch、量化、快取策略、"
            "測試時長、成功任務數、token 總數、GPU 數與平均 IT 功率。P95 延遲、佇列及 KV cache 欄位可留白。"
        )
        csv_file = st.file_uploader("選取匿名化 benchmark CSV", type=["csv"], key="nim_runs_csv")
        if st.button("驗證並加入 CSV 測試列", key="nim_import_csv", disabled=csv_file is None):
            try:
                frame = pd.read_csv(csv_file)
                records = normalize_benchmark_csv(frame)
                _append_unique_runs(records)
                st.session_state.nim_import_status = f"CSV 匯入完成：讀入 {len(records)} 列。"
            except Exception as exc:
                st.session_state.nim_import_status = f"CSV 匯入失敗：{exc}"

    with prom_tab:
        st.markdown("**前後兩次 scrape 差分**：成功請求、prompt／generation tokens 與 histogram 依計數器差值計算；佇列與 KV cache 使用結尾快照。")
        start_col, end_col = st.columns(2)
        with start_col:
            start_file = st.file_uploader("測試開始時的 NIM metrics", type=["prom", "txt"], key="nim_prom_start")
        with end_col:
            end_file = st.file_uploader("測試結束時的 NIM metrics", type=["prom", "txt"], key="nim_prom_end")

        with st.expander("此 run 的匿名設定與外部量測", expanded=True):
            row1 = st.columns(3)
            run_id = row1[0].text_input("測試 run ID", value=f"nim-run-{len(st.session_state.nim_runs) + 1}", key="nim_prom_run_id")
            workload_id = row1[1].text_input("匿名 workload ID", value="workload-A", key="nim_prom_workload")
            model = row1[2].text_input("模型名稱（若 metrics 沒 model label）", value="", key="nim_prom_model")
            row2 = st.columns(3)
            batch_size = row2[0].number_input("Batch size", min_value=1, value=1, step=1, key="nim_prom_batch")
            quantization = row2[1].text_input("量化格式", value="未指定", key="nim_prom_quant")
            cache_strategy = row2[2].text_input("KV cache 策略", value="預設／未指定", key="nim_prom_cache")
            row3 = st.columns(3)
            gpu_count = row3[0].number_input("GPU 數", min_value=1, value=1, step=1, key="nim_prom_gpu_count")
            duration_seconds = row3[1].number_input("測試區間（秒）", min_value=1.0, value=300.0, step=30.0, key="nim_prom_duration")
            gpu_power_w = row3[2].number_input(
                "平均 IT 功率（W）",
                min_value=0.0,
                value=0.0,
                step=100.0,
                help="請填涵蓋比較對象的平均 IT 電表功率；若只有 DCGM GPU 板卡功率，結果不含主機耗電。NIM metrics 不提供此值。",
                key="nim_prom_power",
            )
        if st.button(
            "解析快照並加入比較",
            key="nim_import_prom",
            disabled=start_file is None or end_file is None,
            type="primary",
        ):
            try:
                metadata = {
                    "run_id": run_id,
                    "workload_id": workload_id,
                    "model": model,
                    "batch_size": batch_size,
                    "quantization": quantization,
                    "cache_strategy": cache_strategy,
                    "gpu_count": gpu_count,
                    "duration_seconds": duration_seconds,
                    "gpu_power_w": gpu_power_w,
                }
                records = parse_nim_snapshots(
                    start_file.getvalue().decode("utf-8"),
                    end_file.getvalue().decode("utf-8"),
                    metadata,
                )
                _append_unique_runs(records)
                st.session_state.nim_import_status = f"NIM 快照匯入完成：建立 {len(records)} 個模型／run 結果。"
            except Exception as exc:
                st.session_state.nim_import_status = f"NIM 快照匯入失敗：{exc}"

    if st.session_state.nim_import_status:
        if "失敗" in st.session_state.nim_import_status:
            st.error(st.session_state.nim_import_status)
        else:
            st.success(st.session_state.nim_import_status)

    if not st.session_state.nim_runs:
        st.info("尚無匯入的測試 run；資料只保存在目前 Streamlit session，重新連線後請重新匯入或先下載 CSV。")
        return

    st.divider()
    st.markdown("**成本假設**")
    cost_col1, cost_col2 = st.columns(2)
    non_energy_rate = cost_col1.number_input(
        "非電力成本（USD／GPU·小時）",
        min_value=0.0,
        value=0.0,
        step=0.25,
        help="填入 GPU 折舊、維運或租用成本，且不含電費；預設 0，因此成本只計電費。",
        key="nim_non_energy_rate",
    )
    cost_col2.caption(f"目前共用側欄假設：電價 ${electricity_price_usd_per_kwh:.3f}/kWh、PUE {pue:.2f}。")
    try:
        summary = summarize_nim_runs(
            st.session_state.nim_runs,
            electricity_price_usd_per_kwh=electricity_price_usd_per_kwh,
            pue=pue,
            non_energy_usd_per_gpu_hour=non_energy_rate,
        )
    except ValueError as exc:
        st.error(f"無法計算比較指標：{exc}")
        return

    display_columns = [
        "run_id", "workload_id", "model", "batch_size", "quantization", "cache_strategy",
        "prompt_tokens", "output_tokens", "completed_tasks", "ttft_p95_seconds",
        "time_per_output_token_p95_seconds", "e2e_p95_seconds", "queue_depth_waiting",
        "queue_depth_running", "kv_cache_usage_pct", "tokens_per_watt_facility",
        "cost_per_completed_task_usd", "gpu_power_w",
    ]
    shown = summary[display_columns].rename(columns={
        "run_id": "Run", "workload_id": "Workload", "model": "Model", "batch_size": "Batch",
        "quantization": "Quantization", "cache_strategy": "KV cache strategy",
        "prompt_tokens": "Prompt tokens", "output_tokens": "Output tokens",
        "completed_tasks": "Successful tasks", "ttft_p95_seconds": "TTFT P95 (s)",
        "time_per_output_token_p95_seconds": "Time/output token P95 (s)",
        "e2e_p95_seconds": "E2E P95 (s)", "queue_depth_waiting": "Waiting queue (end)",
        "queue_depth_running": "Running (end)", "kv_cache_usage_pct": "KV cache (%)",
        "tokens_per_watt_facility": "Facility tokens/s/W", "cost_per_completed_task_usd": "Cost/success (USD)",
        "gpu_power_w": "IT power (W)",
    })
    st.dataframe(shown, width="stretch", hide_index=True)
    st.caption(
        "Facility tokens/s/W = (prompt + output tokens) ÷ 測試秒數 ÷ (IT 功率 × PUE)。"
        "每次成功任務成本 =（設施電費 + 非電力 GPU 成本）÷ 成功請求數；"
        "NIM histogram 的 P95 為 bucket 內插估算，佇列與 KV cache 是結束快照，不是整段最大值。"
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        cost_plot = summary.dropna(subset=["cost_per_completed_task_usd"])
        if not cost_plot.empty:
            fig = px.scatter(
                cost_plot,
                x="e2e_p95_seconds",
                y="cost_per_completed_task_usd",
                color="quantization",
                symbol="cache_strategy",
                hover_name="run_id",
                hover_data=["model", "batch_size", "workload_id", "tokens_per_watt_facility"],
                title="每次成功任務成本 vs E2E P95 延遲",
                labels={"e2e_p95_seconds": "E2E P95（秒）", "cost_per_completed_task_usd": "USD／成功任務", "quantization": "量化", "cache_strategy": "KV cache"},
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("沒有成功請求或有效成本資料，暫無法繪製每任務成本比較。")
    with chart_col2:
        eff_plot = summary.dropna(subset=["tokens_per_watt_facility"])
        if not eff_plot.empty:
            fig = px.bar(
                eff_plot,
                x="run_id",
                y="tokens_per_watt_facility",
                color="quantization",
                hover_data=["model", "batch_size", "cache_strategy", "workload_id"],
                title="設施口徑 Token 能效",
                labels={"run_id": "測試 run", "tokens_per_watt_facility": "tokens/s/W", "quantization": "量化"},
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("沒有有效的平均 IT 功率，暫無法計算 tokens/W。")

    export = summary.to_csv(index=False).encode("utf-8-sig")
    d1, d2 = st.columns([1, 5])
    d1.download_button(
        "下載比較 CSV",
        data=export,
        file_name="nim_workload_comparison.csv",
        mime="text/csv",
        key="nim_export_csv",
    )
    if d2.button("清除目前 session 的 NIM 測試資料", key="nim_clear_runs"):
        st.session_state.nim_runs = []
        st.session_state.nim_import_status = ""
        st.rerun()


def _append_unique_runs(records: list[dict]) -> None:
    existing_ids = {str(row.get("run_id", "")) for row in st.session_state.nim_runs}
    incoming_ids = [str(row.get("run_id", "")) for row in records]
    duplicates = sorted({run_id for run_id in incoming_ids if run_id in existing_ids or incoming_ids.count(run_id) > 1})
    if duplicates:
        raise ValueError("run_id 已存在，請更改識別碼避免覆蓋或重複計算：" + ", ".join(duplicates))
    st.session_state.nim_runs.extend(records)
