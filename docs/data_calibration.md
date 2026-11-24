# 公開基準資料與工作負載校準

這套資料接入將 MLPerf Inference 的系統效能／功率結果及 Hugging Face Exgentic Agent traces 整理成可重現快照，供比較與情境校準。**這些資料不是 Vera Rubin 實測，也不會自動改寫 `scenarios.json`。** 儀表板預設仍使用 Rubin 模擬假設；使用者必須在 Agent 分頁明確選擇其他 profile 或能耗參照。

## 可重現接入

在專案根目錄執行：

```bash
python scripts/ingest_public_data.py
```

這會下載固定版本來源快照，產生標準化 CSV、`data/processed/ingestion_manifest.json`，並建立手動匯入模板。預設不下載 Exgentic 個別 trace rows。若需產生 5 筆固定 offset 的數值摘要樣本：

```bash
python scripts/ingest_public_data.py --trace-sample-count 5
```

重跑時要強制更新來源快照可加 `--force`；revision 仍由程式碼固定，不追蹤浮動的 `main` 分支。已取得原始快照和 5 列 trace 摘要時，可完全離線重跑解析：

```bash
python scripts/ingest_public_data.py --offline --trace-sample-count 5
```

離線模式不呼叫任何下載端點；指定 trace sample 數時，必須已存在相同列數的本機摘要。SHA-256、revision、輸入列數及限制記錄在 manifest 中。

## 固定來源與涵蓋範圍

| 來源 | 固定版本 | 接入結果 | 可用範圍 |
|---|---|---|---|
| [MLCommons Inference v6.1 `summary.xlsx`](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/summary.xlsx) | `6623c6c8bac460c46a8768ac261bc0889c9c7f13` | 226 筆 Datacenter 效能列；其中 15 筆 `Latency (s)`，其餘包括 `Tokens/s`、`Samples/s`、`Queries/s`、`Tasks/s` | 效能與工作負載結果；來源 workbook 沒有功率欄，不能據此估算或聲稱量測功率 |
| [MLCommons Inference v5.1 `summary_results.json`](https://github.com/mlcommons/inference_results_v5.1/blob/5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a/summary_results.json) | `5ea4f62ef62536e6bf4d78a9b440fb9035ddfb4a` | 586 筆 Datacenter 效能列；24 筆功率／能耗列：12 筆 Datacenter 插座端 W、4 筆 Edge W、8 筆 Edge `Energy Per Stream` mJ | 官方摘要沒有獨立 latency 欄。每個結果留在原 suite／round，不與 v6.1 合併 |
| [Hugging Face Exgentic `agent-llm-traces`](https://huggingface.co/datasets/Exgentic/agent-llm-traces/tree/70036b93a04e61b0ea2706a68b962f4f26774587) | `70036b93a04e61b0ea2706a68b962f4f26774587` | 資料卡列出 1,781 traces；16 個 model／harness／benchmark 彙總群組；可選擇 5 個固定 offset 的匿名數值摘要 | 公開資料卡統計及少量範例，不代表任何特定使用者或 Rubin 系統；資料卡授權欄為 `cdla-permissive-2.0` |

來源快照放在 `data/raw/`，正規化資料放在 `data/processed/`。Exgentic 的 16 個分組是不同切面（model、harness、benchmark），彼此可能重疊，不能把各列 trace 數加總成唯一 trace 數。

## 單位和校準口徑

### MLPerf 效能、延遲及功率

`mlperf_v6_1_datacenter_performance.csv` 保留來源單位：`Tokens/s`、`Samples/s`、`Queries/s`、`Tasks/s` 或 `Latency (s)`。Latency 列是 benchmark 結果，不是服務端到端延遲保證；目前只在公開資料分頁展示，沒有用來推算 Rubin SLA。

`mlperf_v5_1_power_records.csv` 保留 `suite`、`round`、`scenario`、結果識別碼及來源 URL。Datacenter 的 `system_power_w` 是 MLPerf Power 規則下報告的整機 AC-at-wall 瓦數。對同一筆 `Tokens/s` 結果，程式推導：

- `energy_per_token_j_derived = system_power_w / performance_result`
- `energy_kwh_per_million_tokens = energy_per_token_j_derived × 1,000,000 / 3,600,000`

這是由功率與吞吐量計算出的參考值，不是 MLPerf 額外報告的量測欄位。Agent 分頁若選用它，會再乘上當前 PUE，轉為設施口徑模型輸入；UI 與 JSON 匯出均標示原始 AC 基礎及 PUE 換算。此參照仍是 v5.1 實測系統的比較值，不是 Rubin 實測。Edge 的 8 筆每串流 mJ 是來源直接報告，另有 4 筆 Edge 瓦數；兩者分開展示，不混作 Datacenter tokens/J。

**禁止的推導：** 不將 v5.1 功率拼接到 v6.1 效能、不從 GPU TDP／供電額定值推測瓦數，也不把任一供應商或其他系統 benchmark 冒充 Rubin 數據。不同模型、量化、batch、scenario、硬體、軟體與電表邊界都會影響結果。

### Exgentic Agent traces

資料卡聚合提供 trace 數、平均 LLM calls、成功 span 的輸入／輸出 tokens、每 trace 平均 token、工具呼叫／耗時（資料卡有提供時）與失敗百分比。**資料卡的輸入／輸出 Token 表只統計成功 spans。** 儀表板的 profile 下拉選項限 model／harness 群組，不把 benchmark 的 mean turns 假定成實際 LLM calls。

選擇 Exgentic profile 時，模擬器將平均 LLM calls／trace 作為 Agent 步數預設值，將成功 span 的平均 input+output tokens 作為每次呼叫 Token 校準值；兩項都可以在 UI 手動改。這是公開 Agent trace 的工作量代理，不是 Rubin 吞吐、能耗或部署遙測。`base_tasks_per_day`、價格彈性、輕量模型比例和路由節能比仍為 `scenarios.json` 情境假設。

可選 trace 樣本只保留固定 offsets 的 token 數、span 數、工具呼叫數、耗時和 benchmark／harness 等必要欄位；不保存 prompt、回覆文字、工具參數、工具結果或 session ID。樣本數少且固定抽樣，不能當作整個資料集的統計分布。

## 手動匯入 Power 結果

自動快照沒有涵蓋某一輪或某一提交的資料時，可先把官方結果整理成 `data/templates/mlperf_power_import_template.csv` 欄位格式；必要欄位為 `result_id`、`model`、`scenario`、`power_result`、`power_units`、`source_url`。保留官方 round、suite、系統組態、效能數字與量測備註，且 `power_units` 必須據實填入 `Watts` 或 `millijoules` 等來源單位。執行：

```bash
python scripts/ingest_public_data.py --mlperf-power-import path/to/official_power.csv
```

輸出會寫到 `data/processed/mlperf_manual_power_import.csv`，與官方自動快照分開，不會改寫或補填 v5.1／v6.1 官方列。必須人工確認原始連結、suite 與量測邊界；沒有官方瓦數時，不可用 TDP 或預估值填入功率欄。

## 專案檔案

- `scripts/ingest_public_data.py`：下載固定快照、正規化、manifest、固定 offset 的 trace 摘要和 Power 匯入模板。
- `models/data_calibration.py`：載入資料、產生 Exgentic profile 及 Datacenter 能耗／Edge 串流能耗參照。
- `data/processed/`：可直接用於 dashboard／分析的標準 CSV 與 manifest。
- `data/templates/mlperf_power_import_template.csv`：人工補充官方功率資料的模板。
- `dashboard/app.py`：公開資料表、來源限制、Agent profile 與可選能耗校準。
