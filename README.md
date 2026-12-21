# Vera Rubin AI Factory — Tokens-per-Watt & Dual-Tier Compute TCO Simulator

以 Python 3.11+、Pandas/NumPy、Streamlit 與 JSON 建立可重現的算力經濟分析工具，涵蓋電力受限 AI Factory、Agent 工作負載與傑文斯效應、雲端蒸餾／評估至邊緣推論的年度 TCO。

## 快速啟動

```bash
cd vera-rubin-ai-factory-tco
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

預設 Streamlit 位址為 `http://localhost:8501`。

下載／解析固定版本的公開資料快照：

```bash
python scripts/ingest_public_data.py
```

若需另外取得 5 筆固定 offset 的 Exgentic trace 數值摘要，可加 `--trace-sample-count 5`；後續已有快照時可用 `--offline` 完全離線重新解析。來源 revision、SHA-256、資料單位、手動 Power 匯入和適用限制請見 [`docs/data_calibration.md`](docs/data_calibration.md)。

## 測試與匯出

```bash
pytest -q
python scripts/export_scenarios.py --out outputs
```

匯出工具會建立 `factory_scenarios.csv`、`scenario_summary.json`，並可用 `--config path/to/scenarios.json` 指定另一份參數檔。儀表板也可下載目前情境的 JSON 與 CSV。

## 專案結構

- `scenarios.json`：集中管理機櫃功率、工作負載吞吐、資本支出、電價、PUE、價格彈性、邊雲能耗及來源網址。
- `models/ai_factory_economics.py`：電力上限 → 預留容量 → 可裝機櫃數、Token/s、Tokens/W、每日 Token、營收與每百萬 Token 成本。
- `models/jevons_agent_workload.py`：Agent 每任務步數、價格彈性、例行工作路由至輕量模型後的需求反彈、電費及受限供電下的未服務需求。
- `models/data_calibration.py`：載入固定版 MLPerf／Exgentic 標準化資料，提供 Agent workload profile 與能耗參照，不覆寫 Rubin 假設。
- `models/nim_observability.py`：差分解析 NVIDIA NIM Prometheus 前後快照，或驗證匿名 benchmark CSV；比較 token、P95 延遲、佇列、KV cache、tokens/W 與每次成功任務成本。
- `dashboard/nim_dashboard.py`：NIM 快照／CSV 匯入介面與 workload 比較圖表；功率須由外部量測提供。
- `models/edge_cloud_distillation_tco.py`：雲端訓練／合成標註／RL 評估與裝置端推論、待機能耗、電費和年度 TCO。
- `scripts/ingest_public_data.py`：下載固定 source revisions、整理資料、產生 manifest 和 trace 數值摘要；支援手動 Power CSV 匯入。
- `data/processed/`：MLPerf v5.1／v6.1 效能與功率、Exgentic 匯總／樣本，以及固定來源 manifest。
- `dashboard/app.py`：五分頁互動儀表板，新增 NIM 實測比較；含公開資料、來源限制、Exgentic profile、敏感度曲線及 JSON/CSV 匯出。
- `docs/data_calibration.md`：固定來源、重現指令、校準單位、資料限制與人工匯入說明。
- `docs/hosted_nim_pilot_2026-12-08.md`、`data/hosted_nim_pilot_2026-12-08/`：2026-12-08 hosted NIM API 試跑報告、去識別逐次資料及重跑程式；本次沒有 GPU/IT 功率量測，不能用於 tokens/W 或能效排名。
- `docs/executive_brief.md`：封裝／載板、散熱、電力、企業 ROI 與風險決策摘要。
- `tests/test_models.py`、`tests/test_public_data.py`、`tests/test_nim_observability.py`：模型單調性、公開快照解析、資料最小化、NIM counter/histogram 差分與成本能效計算。

## 建模口徑與限制

模型不將 FLOPS 直接換算成 tokens/s。請用目標模型的實測服務吞吐量替換 `tokens_per_second_per_rack`，並記錄模型版本、量化格式、輸入／輸出長度、批次、KV cache、互動延遲、軟體堆疊和電表功耗。`Hopper` 與 `Blackwell Ultra` 的功耗／吞吐／價格，以及大多數營運與雲端／邊緣能耗，均為可編輯的規劃假設，不是供應商 SKU 報價或跨模型保證值。

`Vera Rubin` 的 187 kW 使用 Lenovo 對其 NVL72 OEM 方案列出的 MaxQ 機櫃 TDP；這不是 NVIDIA 對所有系統的通用 TDP。NVIDIA 現行產品頁的 Rubin GPU 規格列 288 GB HBM4、19.2 TB/s HBM4 頻寬與 3 TB/s NVLink 6；NVIDIA 的高達 10x tokens/MW 宣稱依指定模型與條件比較，不能直接外推為任意部署的輸出速度。

MLPerf v6.1 提供 Datacenter throughput 與 latency 效能列，但沒有功率欄；v5.1 的 Datacenter 插座端 AC 功率、Edge 瓦數、Edge 每串流 mJ 分開保存，不跨版本拼接。由 W ÷ 同筆 tokens/s 計算的 J/token 是推導值。Exgentic 的 Agent 統計限特定資料集和成功 spans，不能視為 Rubin 遙測或通用任務分布。Dashboard 預設保留 `scenarios.json` 的 Rubin 模擬值，選擇公開能耗時會明確標示來源，並只把 PUE 作模型換算；資料匯入不會自動更改 Rubin 參數。

NIM 第五分頁使用 `/v1/metrics` 前後快照差分 token 與 latency histogram，並以外部平均 IT 功率計算設施口徑能效；NIM 不提供功耗或預設的 batch／量化／cache 策略標籤。詳細步驟、假設與限制見 [`docs/data_calibration.md`](docs/data_calibration.md)。

2026-12-08 的 NVIDIA hosted NIM 小型試跑比較併發 1 與 4，報告及逐次紀錄見 [`docs/hosted_nim_pilot_2026-12-08.md`](docs/hosted_nim_pilot_2026-12-08.md)。它只量到 client-side API 延遲、Token 與吞吐，沒有功率讀數，和需功率輸入的能效比較分開保存。

### 核心公式

- 可用 IT 功率 = 設施功率上限 ÷ PUE × (1 − 保留率)
- 可用機櫃 = floor(可用 IT kW ÷ 每櫃 IT kW)
- 每日 Token = 每櫃實測 Token/s × 機櫃數 × 服務利用率 × 86,400
- 每百萬 Token 成本 = (硬體折舊 + 維護 + 維運 + IT 電費 + PUE 推導冷卻電費) ÷ 每日 Token × 1,000,000
- Jevons 需求反應 = 價格比率 ^ (−價格彈性)；價格下降不被假設為單 Token 能耗自動下降。
- 邊緣年度能耗 = 推論 Token × J/Token ÷ 3,600,000 + 裝置待機功率 × 小時數。

每個預設值都可在 `scenarios.json` 編輯；部署前應以報價、設備遙測與目標 workload benchmark 更新假設。
