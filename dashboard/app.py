from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from models.ai_factory_economics import simulate_ai_factory  # noqa: E402
from models.common import load_scenarios  # noqa: E402
from models.data_calibration import (  # noqa: E402
    get_trace_profile,
    load_public_datasets,
    mlperf_energy_references,
    mlperf_stream_energy_records,
)
from models.edge_cloud_distillation_tco import simulate_edge_cloud_tco  # noqa: E402
from models.jevons_agent_workload import simulate_jevons_agent_workload  # noqa: E402
from dashboard.nim_dashboard import render_nim_tab  # noqa: E402

st.set_page_config(page_title="Vera Rubin AI Factory TCO Simulator", layout="wide")

@st.cache_data
def get_config() -> dict:
    return load_scenarios(PROJECT_ROOT / "scenarios.json")


@st.cache_data
def get_public_data() -> dict[str, pd.DataFrame]:
    return load_public_datasets(PROJECT_ROOT / "data")

cfg = get_config()
public_data = get_public_data()
defaults = cfg["defaults"]
factory = cfg["factory"]
generations = list(factory["hardware_generations"].keys())

st.title("Vera Rubin AI Factory：Tokens/W 與雙層算力 TCO 模擬器")
st.caption("以可編輯假設模擬電力受限的 AI 工廠、Agent 需求反彈，以及雲端蒸餾／標註到邊緣推論的成本分布。")

with st.sidebar:
    st.header("全域情境")
    power_limit = st.select_slider(
        "設施電力上限（MW）",
        options=cfg["factory"]["standard_power_limits_mw"],
        value=float(defaults["facility_power_mw"]),
        help="將 PUE 納入，視為包括冷卻在內的設施總供電上限。",
    )
    pue = st.slider("PUE", min_value=1.05, max_value=1.80, value=float(defaults["pue"]), step=0.01)
    electricity_price = st.slider(
        "電價（USD/kWh）", min_value=0.03, max_value=0.60,
        value=float(defaults["electricity_price_usd_per_kwh"]), step=0.01,
    )
    amortization_years = st.slider(
        "硬體攤銷年限（年）", min_value=1.0, max_value=8.0,
        value=float(defaults["hardware_amortization_years"]), step=0.5,
    )
    selected_generation = st.selectbox("主分析算力世代", generations, index=generations.index("Vera Rubin"))
    st.divider()
    st.caption("可用 scenarios.json 編輯預留率、利用率、機櫃功耗／吞吐與成本假設。")

factory_rows = [
    simulate_ai_factory(
        generation,
        power_limit,
        electricity_price_usd_per_kwh=electricity_price,
        pue=pue,
        amortization_years=amortization_years,
        scenarios=cfg,
    )
    for generation in generations
]
factory_df = pd.DataFrame(factory_rows)
selected_factory = next(row for row in factory_rows if row["generation"] == selected_generation)
energy_per_million = (
    selected_factory["facility_energy_kwh_per_day"]
    / selected_factory["maximum_daily_tokens"]
    * 1_000_000
    if selected_factory["maximum_daily_tokens"]
    else 0.0
)

factory_tab, jevons_tab, edge_tab, data_tab, nim_tab = st.tabs([
    "1｜電力受限 AI Factory", "2｜Agent 與傑文斯效應", "3｜雲端 × 邊緣 TCO", "4｜公開資料與校準", "5｜NIM 實測比較"
])

with factory_tab:
    st.subheader(f"{selected_generation}｜{power_limit:g} MW 設施供電情境")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("有效可用機櫃", f"{selected_factory['rack_count']:,}")
    m2.metric("設施口徑 Tokens/W", f"{selected_factory['tokens_per_watt_facility_normalized']:.3f}")
    m3.metric("每日最大 Token", f"{selected_factory['maximum_daily_tokens'] / 1e12:,.2f} T")
    m4.metric("每百萬 Token 損益平衡價", f"${selected_factory['break_even_revenue_usd_per_million_tokens']:.4f}")
    st.caption(
        f"每日模型收入情境：${selected_factory['potential_revenue_usd_per_day']:,.0f}；"
        f"每日估算 TCO：${selected_factory['total_tco_usd_per_day']:,.0f}。"
        "收入按全數產能以 sidebar 的每百萬 Token 價格變現計，不是營收預測。"
    )

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            factory_df,
            x="generation",
            y="maximum_daily_tokens",
            color="generation",
            title="固定設施供電下的每日 Token 產能",
            labels={"generation": "算力世代", "maximum_daily_tokens": "Token／日"},
        )
        fig.update_layout(showlegend=False, yaxis_tickformat=".2s")
        st.plotly_chart(fig, width="stretch")
    with right:
        breakeven_df = factory_df[["generation", "cost_usd_per_million_tokens"]].copy()
        breakeven_df["設定營收單價"] = float(defaults["revenue_usd_per_million_tokens"])
        fig = go.Figure()
        fig.add_bar(x=breakeven_df["generation"], y=breakeven_df["cost_usd_per_million_tokens"], name="TCO 損益平衡單價")
        fig.add_scatter(x=breakeven_df["generation"], y=breakeven_df["設定營收單價"], name="示範營收單價", mode="lines+markers")
        fig.update_layout(title="每百萬 Token：損益平衡價 vs 示範售價", xaxis_title="算力世代", yaxis_title="USD／百萬 Token")
        st.plotly_chart(fig, width="stretch")

    sensitivity = []
    for cap in np.linspace(10, 100, 19):
        for gen in generations:
            row = simulate_ai_factory(
                gen, float(cap), electricity_price_usd_per_kwh=electricity_price,
                pue=pue, amortization_years=amortization_years, scenarios=cfg,
            )
            sensitivity.append({"power_limit_mw": cap, "generation": gen, "unit_cost": row["cost_usd_per_million_tokens"]})
    sens_df = pd.DataFrame(sensitivity)
    fig = px.line(
        sens_df, x="power_limit_mw", y="unit_cost", color="generation", markers=True,
        title="供電上限敏感度：每百萬 Token TCO",
        labels={"power_limit_mw": "設施供電上限（MW）", "unit_cost": "USD／百萬 Token", "generation": "算力世代"},
    )
    st.plotly_chart(fig, width="stretch")

    cost_items = {
        "IT 電費": selected_factory["it_electricity_cost_usd_per_day"],
        "冷卻電費": selected_factory["cooling_electricity_cost_usd_per_day"],
        "硬體攤銷": selected_factory["hardware_amortization_usd_per_day"],
        "維護": selected_factory["maintenance_usd_per_day"],
        "維運": selected_factory["operations_usd_per_day"],
    }
    cost_df = pd.DataFrame({"成本項目": list(cost_items), "USD/日": list(cost_items.values())})
    fig = px.bar(cost_df, x="成本項目", y="USD/日", title="主分析情境每日成本拆分", color="成本項目")
    st.plotly_chart(fig, width="stretch")
    with st.expander("假設與來源標記"):
        st.write(selected_factory["assumption_notes"])
        st.write("機櫃吞吐為可替換工作負載假設；不由 PFLOPS 換算。Vera Rubin 的機櫃功耗值取自 Lenovo OEM MaxQ 參考，而非通用 NVIDIA TDP。")

with jevons_tab:
    st.subheader("更長的推理鏈 + 更低的 Token 價格，會不會把電費推高？")
    trace_aggregates = public_data["exgentic_aggregates"]
    profile_labels = {"Rubin／scenarios.json 示意假設（預設）": None}
    if not trace_aggregates.empty:
        for _, row in trace_aggregates[trace_aggregates["group_type"].isin(["harness", "model"])].iterrows():
            label = f"Exgentic v1｜{row['group_type']}: {row['group_name']}"
            profile_labels[label] = (str(row["group_type"]), str(row["group_name"]))
    selected_profile_label = st.selectbox("Agent 工作負載 profile", list(profile_labels))
    selected_profile = None
    if profile_labels[selected_profile_label]:
        group_type, group_name = profile_labels[selected_profile_label]
        selected_profile = get_trace_profile(trace_aggregates, group_type, group_name)

    energy_power_rows = pd.concat(
        [public_data["mlperf_power"], public_data["manual_power_import"]], ignore_index=True
    )
    power_references = mlperf_energy_references(energy_power_rows)
    energy_label_to_index = {}
    for idx, row in power_references.iterrows():
        origin = "手動匯入" if str(row.get("source_snapshot", "")).startswith("manual-import:") else "官方快照"
        label = f"{origin} {row['round']}｜{row['result_id']}｜{row['system']}｜{row['model']}｜{row['scenario']}｜{row['performance_result']:,.0f} tokens/s"
        energy_label_to_index[label] = idx
    energy_options = ["Rubin 工廠模型能耗估算（預設）", *energy_label_to_index.keys()]
    selected_energy_label = st.selectbox("每百萬 Token 能耗基準", energy_options)
    energy_source = "Rubin modeled facility-normalized estimate (not measured on Rubin)"
    if selected_energy_label in energy_label_to_index:
        reference = power_references.loc[energy_label_to_index[selected_energy_label]]
        measured_ac_kwh_per_million = float(reference["energy_kwh_per_million_tokens_derived"])
        energy_per_million = measured_ac_kwh_per_million * pue
        energy_source = (
            f"MLPerf v5.1 measured wall-AC power divided by same-result throughput; "
            f"{reference['system']} / {reference['model']} / {reference['scenario']}; "
            f"{measured_ac_kwh_per_million:.4f} kWh/1M at AC × PUE {pue:.2f}"
        )
        st.info("此參照先以 MLPerf v5.1 系統插座端實測瓦數 ÷ 同筆 tokens/s 推導，再乘目前側邊欄 PUE 作設施口徑模型換算；非 Rubin 實測，原始 AC 值與 PUE 換算值都會列入匯出。")
    else:
        energy_per_million = (
            selected_factory["facility_energy_kwh_per_day"]
            / selected_factory["maximum_daily_tokens"]
            * 1_000_000
            if selected_factory["maximum_daily_tokens"]
            else 0.0
        )
        st.info("預設沿用 scenarios.json 的 Rubin 模擬假設；機櫃吞吐非實測 Rubin 數據，亦不會被公開資料自動覆寫。")

    c1, c2, c3 = st.columns(3)
    default_steps = int(round(selected_profile["agent_steps"])) if selected_profile else 12
    default_steps = min(80, max(1, default_steps))
    agent_steps = c1.slider("每任務 LLM 呼叫數／步數", min_value=1, max_value=80, value=default_steps, step=1)
    price_drop_pct = c2.slider("Token 單價降幅（%）", min_value=0, max_value=90, value=50, step=5)
    route_share_pct = c3.slider("例行任務路由至輕量模型（%）", min_value=0, max_value=100, value=65, step=5)
    default_tokens = int(round(selected_profile["tokens_per_agent_step"])) if selected_profile else int(cfg["jevons"].get("tokens_per_agent_step", 2000))
    tokens_per_agent_step = st.number_input(
        "每個成功 LLM span 平均 Token（輸入＋輸出）",
        min_value=100, max_value=1_000_000, value=min(1_000_000, max(100, default_tokens)), step=100,
        help="Exgentic token 均值只統計成功 span；此值用作每次 LLM 呼叫的校準代理，不是 Rubin 硬體指標。",
    )
    if selected_profile:
        st.caption(
            f"Exgentic card 統計：{selected_profile['trace_count']:,.0f} traces；"
            f"平均 {selected_profile['agent_steps']:.2f} 次 LLM calls／trace；"
            f"平均工具呼叫 {selected_profile['avg_tool_calls_per_trace'] or 0:.2f} 次／trace；"
            f"平均耗時 {selected_profile['avg_duration_s_per_trace'] or 0:.1f} 秒。"
            "以上為公開資料集特定模型／Harness 聚合，不是目標部署或 Rubin 的測量。"
        )
    jevons_result = simulate_jevons_agent_workload(
        agent_steps=agent_steps,
        unit_price_drop_fraction=price_drop_pct / 100.0,
        energy_kwh_per_million_tokens=energy_per_million,
        facility_power_limit_mw=power_limit,
        electricity_price_usd_per_kwh=electricity_price,
        route_share=route_share_pct / 100.0,
        tokens_per_agent_step=float(tokens_per_agent_step),
        workload_profile=selected_profile_label,
        scenarios=cfg,
    )
    all_heavy = jevons_result["all_heavy"]
    routed = jevons_result["budget_aware_routing"]
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("每任務 Token 倍數", f"{jevons_result['tokens_per_task_multiplier_from_agent_steps']:.1f}×")
    j2.metric("未路由需求電力", f"{all_heavy['required_facility_power_mw']:.2f} MW")
    j3.metric("路由後電力需求", f"{routed['required_facility_power_mw']:.2f} MW", delta=f"{(routed['required_facility_power_mw']/all_heavy['required_facility_power_mw']-1)*100:.1f}%" if all_heavy['required_facility_power_mw'] else None)
    j4.metric("路由後未服務需求", f"{routed['unserved_tokens_per_day']/1e9:,.2f} B Token/日")
    st.caption(
        f"需求價格彈性採 scenarios.json 的 {jevons_result['price_elasticity']:.2f}。"
        "市場單價下跌只影響需求彈性；每 Token 能耗不會自動下降。路由可能減少每 Token 能耗，也可能因更低的混合價格帶來額外用量。"
        f" 能耗來源：{energy_source}。"
    )

    compare = pd.DataFrame([
        {"情境": "基準單輪問答", "Token/日": jevons_result["baseline_tokens_per_day"], "電費 USD/日": jevons_result["baseline_electricity_cost_usd_per_day"]},
        {"情境": "Agent 全部重型模型", "Token/日": all_heavy["projected_tokens_per_day"], "電費 USD/日": all_heavy["electricity_cost_usd_per_day"]},
        {"情境": "Token 預算感知路由", "Token/日": routed["projected_tokens_per_day"], "電費 USD/日": routed["electricity_cost_usd_per_day"]},
    ])
    lcol, rcol = st.columns(2)
    with lcol:
        fig = px.bar(compare, x="情境", y="Token/日", color="情境", title="需求量與電力上限情境", labels={"Token/日": "Token／日"})
        fig.update_layout(yaxis_tickformat=".2s", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with rcol:
        fig = px.bar(compare, x="情境", y="電費 USD/日", color="情境", title="受供電上限約束後的電費", labels={"電費 USD/日": "USD／日"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    step_sensitivity = []
    for steps in np.arange(1, 81, 1):
        result = simulate_jevons_agent_workload(
            agent_steps=float(steps), unit_price_drop_fraction=price_drop_pct / 100.0,
            energy_kwh_per_million_tokens=energy_per_million,
            facility_power_limit_mw=power_limit,
            electricity_price_usd_per_kwh=electricity_price,
            route_share=route_share_pct / 100.0,
            tokens_per_agent_step=float(tokens_per_agent_step),
            workload_profile=selected_profile_label, scenarios=cfg,
        )
        step_sensitivity.extend([
            {"agent_steps": steps, "情境": "全重型", "需求電力 MW": result["all_heavy"]["required_facility_power_mw"]},
            {"agent_steps": steps, "情境": "預算感知路由", "需求電力 MW": result["budget_aware_routing"]["required_facility_power_mw"]},
        ])
    fig = px.line(pd.DataFrame(step_sensitivity), x="agent_steps", y="需求電力 MW", color="情境", title="Agent 步數與需求電力敏感度", labels={"agent_steps": "每任務步數", "需求電力 MW": "未受限需求電力（MW）"})
    fig.add_hline(y=power_limit, line_dash="dash", annotation_text="設施供電上限")
    st.plotly_chart(fig, width="stretch")

with edge_tab:
    st.subheader("雲端模型建置 × 裝置端即時推論")
    fleet_devices = st.number_input(
        "車隊／終端裝置數", min_value=1000, max_value=2_000_000,
        value=int(cfg["edge_cloud"]["fleet_devices"]), step=1000,
    )
    edge_result = simulate_edge_cloud_tco(
        fleet_devices=int(fleet_devices),
        electricity_price_usd_per_kwh=electricity_price,
        scenarios=cfg,
    )
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("年度總 TCO", f"${edge_result['total_tco_usd_per_year']/1e6:,.2f}M")
    e2.metric("雲端年度能耗", f"{edge_result['cloud_facility_energy_kwh_per_year']/1e6:,.2f} GWh")
    e3.metric("邊緣年度能耗", f"{edge_result['edge_total_energy_kwh_per_year']/1e6:,.2f} GWh")
    e4.metric("每裝置年度 TCO", f"${edge_result['total_tco_usd_per_device_year']:,.2f}")

    energy_mix = pd.DataFrame([
        {"層級／項目": "雲端教師訓練", "kWh/年": edge_result["cloud_it_energy_kwh_per_year"]},
        {"層級／項目": "雲端含 PUE 能耗", "kWh/年": edge_result["cloud_facility_energy_kwh_per_year"] - edge_result["cloud_it_energy_kwh_per_year"]},
        {"層級／項目": "邊緣推論", "kWh/年": edge_result["edge_inference_energy_kwh_per_year"]},
        {"層級／項目": "邊緣待機", "kWh/年": edge_result["edge_idle_energy_kwh_per_year"]},
    ])
    cost_mix = pd.DataFrame([
        {"層級／成本": "雲端電費", "USD/年": edge_result["cloud_electricity_usd_per_year"]},
        {"層級／成本": "雲端平台計算（不含電）", "USD/年": edge_result["cloud_platform_usd_per_year_ex_energy"]},
        {"層級／成本": "模型維運", "USD/年": edge_result["cloud_model_operations_usd_per_year"]},
        {"層級／成本": "邊緣電費", "USD/年": edge_result["edge_electricity_usd_per_year"]},
        {"層級／成本": "裝置折舊", "USD/年": edge_result["edge_device_amortization_usd_per_year"]},
        {"層級／成本": "邊緣營運", "USD/年": edge_result["edge_operations_usd_per_year"]},
    ])
    ecol1, ecol2 = st.columns(2)
    with ecol1:
        fig = px.pie(energy_mix, values="kWh/年", names="層級／項目", title="年度能耗分布")
        st.plotly_chart(fig, width="stretch")
    with ecol2:
        fig = px.bar(cost_mix, x="層級／成本", y="USD/年", color="層級／成本", title="年度 TCO 成本組成")
        fig.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig, width="stretch")

    fleet_sensitivity = []
    for fleet in [1000, 10000, 50000, 100000, 250000, 500000, 1000000]:
        result = simulate_edge_cloud_tco(fleet_devices=fleet, electricity_price_usd_per_kwh=electricity_price, scenarios=cfg)
        fleet_sensitivity.append({
            "裝置數": fleet,
            "年度 TCO USD": result["total_tco_usd_per_year"],
            "雲端能耗 kWh": result["cloud_facility_energy_kwh_per_year"],
            "邊緣能耗 kWh": result["edge_total_energy_kwh_per_year"],
        })
    fleet_df = pd.DataFrame(fleet_sensitivity)
    fig = px.line(fleet_df, x="裝置數", y=["雲端能耗 kWh", "邊緣能耗 kWh"], markers=True, title="車隊規模與雲端／邊緣能源分布", labels={"value": "kWh／年", "variable": "能耗層級"})
    st.plotly_chart(fig, width="stretch")
    st.caption(edge_result["assumption_note"])

with data_tab:
    st.subheader("固定版本的公開基準資料；不覆寫 Rubin 模擬假設")
    manifest_path = PROJECT_ROOT / "data" / "processed" / "ingestion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    counts = manifest.get("counts", {})
    v61 = public_data["mlperf_v61"]
    power_rows = public_data["mlperf_power"]
    manual_power = public_data["manual_power_import"]
    dc_power = power_rows[
        power_rows["suite"].astype(str).str.lower().eq("datacenter")
        & pd.to_numeric(power_rows["system_power_w"], errors="coerce").notna()
    ] if not power_rows.empty else pd.DataFrame()
    edge_stream = mlperf_stream_energy_records(power_rows)
    trace_aggregates = public_data["exgentic_aggregates"]
    trace_sample = public_data["exgentic_trace_sample"]

    latency_rows = v61[v61["performance_units"].astype(str).str.lower().str.contains("latency", na=False)] if not v61.empty else pd.DataFrame()
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("MLPerf v6.1 Datacenter 效能列", f"{len(v61):,}")
    k2.metric("v6.1 延遲指標列（Latency）", f"{len(latency_rows):,}")
    k3.metric("MLPerf v5.1 Datacenter AC 功率列", f"{len(dc_power):,}")
    k4.metric("MLPerf v5.1 Edge 每串流能耗列", f"{len(edge_stream):,}")
    k5.metric("Exgentic v1 traces（資料卡）", f"{counts.get('exgentic_v1_card_total_traces', 1781):,}")
    k6.metric("手動 Power 匯入列", f"{len(manual_power):,}")
    st.warning(
        "MLPerf v6.1 僅有本頁列出的 Datacenter 效能結果，來源工作簿沒有功率欄；"
        "v5.1 功率是另一輪的資料，絕不與 v6.1 效能拼成同一筆系統結果。"
        " Rubin throughput、機櫃功率及 TCO 仍是 scenarios.json 的獨立估算。"
    )

    with st.expander("MLPerf Inference v6.1｜Datacenter 效能（不含功率）", expanded=True):
        st.markdown(
            "[官方固定版本 summary.xlsx](https://github.com/mlcommons/inference_results_v6.1/blob/"
            "6623c6c8bac460c46a8768ac261bc0889c9c7f13/summary.xlsx)"
        )
        if v61.empty:
            st.info("尚無 v6.1 快照；可執行 `python scripts/ingest_public_data.py`。")
        else:
            models = ["全部模型", *sorted(v61["model"].dropna().astype(str).unique())]
            model_filter = st.selectbox("v6.1 模型篩選", models)
            shown = v61 if model_filter == "全部模型" else v61[v61["model"].astype(str).eq(model_filter)]
            cols = ["division", "result_id", "submitter", "system", "accelerator", "model", "scenario", "performance_result", "performance_units", "power_status"]
            st.dataframe(shown[cols], width="stretch", hide_index=True)
            st.caption("該公開 summary 的 Performance_Units 包含 Tokens/s、Samples/s、Queries/s、Tasks/s 及 15 筆 Latency (s)；沒有功率欄，不以 TDP 或 v5.1 數字推算功率。v5.1 summary_results.json 沒有單獨延遲欄位。")

    with st.expander("MLPerf Inference v5.1｜Datacenter 插座端 AC 實測功率", expanded=True):
        st.markdown(
            "[官方固定版本 summary_results.json](https://github.com/mlcommons/inference_results_v5.1/blob/"
            "5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/summary_results.json)"
        )
        if dc_power.empty:
            st.info("尚無可用的 Datacenter AC 功率列。")
        else:
            cols = ["result_id", "submitter", "system", "model", "scenario", "performance_result", "performance_units", "system_power_w", "energy_per_token_j_derived"]
            st.dataframe(dc_power[cols], width="stretch", hide_index=True)
            st.caption("W 為 MLPerf Power 規則下的整機插座端 AC 實測值；J/token 與 kWh/百萬 Token 為同一列 W ÷ tokens/s 的推導值，不是來源獨立報告指標，也不含 Rubin 機房 PUE。")

    with st.expander("MLPerf v5.1｜Edge 每串流能耗（不同 suite，獨立呈現）"):
        if edge_stream.empty:
            st.info("快照未包含 Edge 每串流能耗結果。")
        else:
            cols = ["result_id", "submitter", "system", "model", "scenario", "performance_result", "performance_units", "energy_per_stream_mj", "energy_per_stream_j"]
            st.dataframe(edge_stream[cols], width="stretch", hide_index=True)
            st.caption("來源直接報告 mJ/stream；資料保留 Edge suite 標記，不與 Datacenter W/token 能耗混算。")

    with st.expander("人工補充的官方 Power 結果（與自動快照分開）"):
        if manual_power.empty:
            st.info("目前沒有手動匯入資料。請依 docs/data_calibration.md 的模板與命令整理官方來源；匯入列不會覆寫 MLPerf 自動快照。")
        else:
            cols = ["round", "suite", "result_id", "system", "model", "scenario", "performance_result", "performance_units", "system_power_w", "energy_per_stream_mj", "source_url"]
            st.dataframe(manual_power[cols], width="stretch", hide_index=True)
            st.caption("手動匯入列可能成為能耗參考選項；使用前請自行核實原始來源及 suite/量測口徑。")

    with st.expander("Hugging Face Exgentic v1｜Agent trace 匯總與匿名數值樣本", expanded=True):
        st.markdown(
            "[Exgentic/agent-llm-traces 固定 revision](https://huggingface.co/datasets/Exgentic/agent-llm-traces/tree/"
            "70036b93a04e61b0ea2706a68b962f4f26774587)"
        )
        if trace_aggregates.empty:
            st.info("尚無 Exgentic card 匯總。")
        else:
            agg = trace_aggregates[trace_aggregates["group_type"].isin(["model", "harness", "benchmark"])].copy()
            cols = ["group_type", "group_name", "trace_count", "avg_llm_calls_per_trace", "avg_input_tokens_per_successful_span", "avg_output_tokens_per_successful_span", "avg_total_tokens_per_trace", "avg_tool_calls_per_trace", "avg_duration_s_per_trace", "failed_percent"]
            st.dataframe(agg[cols], width="stretch", hide_index=True)
            st.caption("來源 README 的 Token 表只統計成功 LLM spans。此處為資料卡分組統計；不同模型、Harness、benchmark 是彼此重疊的切面，不能把 trace_count 相加當作唯一總數。")
        if not trace_sample.empty:
            st.markdown("固定 offsets 的原始 trace 數值摘要樣本（不含 prompt、回覆、工具參數或結果）：")
            cols = ["sample_offset", "harness", "benchmark", "span_count", "input_token_sum_over_spans", "output_token_sum_over_spans", "tool_call_count_from_output_messages", "span_envelope_duration_s"]
            st.dataframe(trace_sample[cols], width="stretch", hide_index=True)

    st.markdown("**可重現匯入：** `python scripts/ingest_public_data.py`；含固定 Exgentic offsets 的樣本：`python scripts/ingest_public_data.py --trace-sample-count 5`。詳見 [docs/data_calibration.md](../docs/data_calibration.md)。")

with nim_tab:
    render_nim_tab(electricity_price_usd_per_kwh=electricity_price, pue=pue)

st.divider()
export_summary = {
    "global_settings": {
        "facility_power_limit_mw": power_limit,
        "pue": pue,
        "electricity_price_usd_per_kwh": electricity_price,
        "hardware_amortization_years": amortization_years,
        "selected_generation": selected_generation,
    },
    "factory_comparison": factory_rows,
    "jevons": jevons_result,
    "calibration": {"energy_source": energy_source, "workload_profile": selected_profile_label},
    "edge_cloud": edge_result,
    "assumption_policy": cfg["metadata"]["assumption_policy"],
}
export_bytes = json.dumps(export_summary, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
export_csv = factory_df.to_csv(index=False).encode("utf-8-sig")
d1, d2, _ = st.columns([1, 1, 4])
d1.download_button("下載情境 JSON", data=export_bytes, file_name="vera_rubin_scenario.json", mime="application/json")
d2.download_button("下載工廠比較 CSV", data=export_csv, file_name="factory_comparison.csv", mime="text/csv")
st.caption("研究來源與執行決策建議：docs/executive_brief.md；所有估算皆為規劃情境，不等同供應商報價或 SLA。")
