# Vera Rubin AI Factory：決策摘要

## 先看結論

電力受限下，評估重點應從「單顆 GPU 峰值算力」轉為「每 MW 可交付的有效 Token、服務延遲、利用率與每項有用任務成本」。Vera Rubin 把 HBM4、NVLink 6 與機架級整合視為一個系統；但公開的 Tokens/MW 改善是特定模型與配置比較，不能直接套用到任意企業工作負載。這個專案因此把供應商規格、OEM 機櫃功率、部署量測與模型假設分開保存，並把 Token/s、電價、PUE、機櫃成本與利用率設成可替換參數。

**決策建議：先以現有工作負載做端到端量測，再以功率／冷卻／封裝交期設硬約束，最後才比較每百萬 Token 成本。** 同時測試 Agent 用量反彈情境，避免單位成本下降被當成總電費下降。

## Vera Rubin 公開資料與使用口徑

NVIDIA 現行 [Vera Rubin NVL72 產品頁](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)列出單 GPU 288 GB HBM4、19.2 TB/s HBM4 頻寬與 3 TB/s NVLink 6；NVL72 規格表列 72 顆 Rubin GPU、36 顆 Vera CPU、20.7 TB HBM4 及 1,400 TB/s HBM4 頻寬。該頁宣稱在特定 Kimi-K2-Thinking、32K/8K 輸入／輸出長度比較中，每 MW 最高可多產出 10 倍 Token、每百萬 Token 成本可降至十分之一；頁面也提醒推論效能仍可能變動。這是特定條件下的供應商比較，不是每個模型或客戶都可得到的保證。

公開規格有版本差異：較早的 [NVIDIA Rubin GPU 架構文章](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)寫 HBM4 頻寬最高 22 TB/s，而現行產品頁列 19.2 TB/s；專案以現行產品頁為規格預設，保留版本差異說明，不混用不同表格口徑。

機櫃功耗也要標清口徑。[Lenovo 的 NVL72 OEM 產品指南](https://lenovopress.lenovo.com/lp2527-lenovo-nvidia-vera-rubin-nvl72)列 MaxP 最高 227 kW、MaxQ 187 kW，並稱約 96% 熱量由液體捕捉、4% 由空氣捕捉。這是 Lenovo 的方案資料，**不是 NVIDIA 對所有 NVL72 實作的通用 TDP**。模型採用 187 kW 作可調的 MaxQ 參考點，並把 Hopper、Blackwell Ultra、Vera Rubin 的每櫃 Token/s 設為示例假設；必須以實際模型、精度、上下文長度、批次、延遲與軟體堆疊的量測取代。

## 封裝、載板與散熱：瓶頸是協同交付

HBM4 堆疊、GPU、互連與大型封裝要一起量產，先進封裝不是普通的零件採購。[TSMC CoWoS 官方頁](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm)指出 CoWoS 透過 2.5D 封裝整合多顆 SoC 與 HBM 堆疊，以支援 AI/HPC；生成式 AI 需求增長後，公司持續擴充先進封裝產能。這使大型 interposer、封裝尺寸／良率、載板交期與 HBM 配額成為投資評估要確認的供應鏈風險項目。上述是風險檢查清單，不代表每一項目前都已造成實際短缺。

散熱與電力需在機房土建前先定案。以 Lenovo OEM 的 MaxQ 187 kW 機櫃為例，50 MW 設施不等於可供 50 MW IT 設備：若 PUE=1.25，理論 IT 功率上限約 40 MW，還需預留備援與操作餘裕。液冷冷卻液回路、CDU、泵浦與熱排放能力、供電母線、備援容量和設備維修窗口都要一起規劃。ASHRAE 的 [AI 資料中心能源與熱效率指引](https://www.ashrae.org/technical-resources/topics-and-initiatives/ai-data-center/energy-and-thermal-efficiency)建議冷卻架構對齊 AI 機櫃密度、採用液冷和整體監控，並以 PUE、WUE、CUE 等指標追蹤，而不是只比較 IT 設備規格。

電網容量與能源合約是需求側風險。美國 LBNL 的 [2025 資料中心能源更新](https://eta.lbl.gov/publications/united-states-data-center-energy-2025)估計資料中心用電可能達 2030 年美國總用電的 11.8%，敏感度區間為 9.5%–15.3%；這是美國總體情境，不應直接外推到台灣或單一專案，但說明排程、併網與電力合約值得納入投資門檻。

## 企業導入 ROI：以有用工作量損益平衡

儀表板將硬體攤銷、維護、營運、IT 電費及 PUE 推導的冷卻電費合併，計算每百萬 Token TCO；損益平衡單價即「每百萬 Token 成本」。企業應進一步把它換成「每個完成任務／每次成功交易」成本，因為 Token 數量不代表答案品質或任務完成率。效能上升不必然讓總成本下降：若需求因價格降低、推理步數增加或 24/7 Agent 擴張而超過效率增益，總電費與供電需求仍會上升。

建議 ROI 評估採三步：

1. **建立同條件基準**：同一模型品質門檻、輸入／輸出長度、上下文、互動延遲和安全率，記錄 tokens/s、J/Token、實際利用率與每個成功任務成本。
2. **檢查損益平衡**：比較自建機櫃折舊與維運、雲端單價、電力、PUE、液冷改造費與替換週期；對設備成本、利用率、電價和硬體攤銷年限做上下行情境。
3. **限制需求反彈**：將 Agent 步數、Token 預算、重試和長上下文設上限；例行任務以輕量模型處理，依價值與風險升級至重型推理。儀表板的路由模型也會讓更低的混合價格帶來額外需求，不把路由節省誤當成總電費必然下降。

CoreWeave 在 [部署量測文章](https://www.coreweave.com/blog/nvidia-vera-rubin-nvl72-on-coreweave-10x-more-tokens-per-megawatt-than-blackwell)表示，DeepSeek R1、相近互動目標及啟用其列出的 TensorRT-LLM/Dynamo 最佳化下，Vera Rubin NVL72 相較 GB200 NVL72 達 10 倍 tokens/s per MW。這是供應商部署者的自述量測，且作者表示軟體調校仍會演進；作為實驗參照有用，但不取代企業自己的壓測。

## 雲端 × 邊緣／車端分工

雲端集群適合教師模型訓練、合成資料、自動標註、蒸餾與大規模 RL 評估，因為可彈性集中高算力並共用模型更新成本。邊緣／車端適合低延遲、離線可用、資料留在裝置或需要穩定即時回應的推論。當 fleet 擴大時，雲端模型建置 Token 通常包含較固定的基礎工作與依裝置量擴張的合成／評估工作；邊緣端則隨請求量、Token 數、裝置待機功率與硬體攤銷增加。模擬器會把雲端服務成本與電費分開，避免重複計價。

建議先按資料敏感度、回應延遲、斷線韌性和單位任務成本分流；不必將所有推論塞進雲端，也不應把所有模型建置工作放到車端。車端更新頻率、模型回滾、硬體異質性、長期維護與遠端診斷能力，應納入裝置 TCO。

## 建議儀表板持續監控的風險指標

- **電力**：可用 firm MW、備援率、尖峰需量、併網里程碑、電價區間，以及每 MW 可交付的有效任務量。
- **熱與水**：每櫃 kW、液冷捕熱率、CDU／泵浦冗餘、供回水條件、冷卻水可用量與熱排放限制；同時監控 PUE 與 WUE。
- **供應鏈**：HBM4 配額、CoWoS／interposer／載板交期與良率、系統整櫃驗證、替代來源及維修備品；把公告數字和供應商正式報價分開。
- **經濟性**：實測每百萬 Token 成本、硬體利用率、成本／成功任務、推理步數、單價彈性、服務延遲與未服務需求。
- **軟體與品質**：量化精度對答案品質的影響、推論框架成熟度、排程與 KV cache 效率、模型升級的回歸測試與可觀測性。

## 專案假設與使用方式

專案預設將 Vera Rubin 的 187 kW 機櫃值標記為 Lenovo OEM MaxQ；Tokens/s、capex、維護率、電價、PUE、價格彈性、雲端／邊緣 J/Token 等都在 `scenarios.json`，其中不少是示例假設。不要將預設估算當作採購報價、能源保證、售價預測或通用效能承諾。啟動方式、公式、測試與匯出命令請見專案 `README.md`。
