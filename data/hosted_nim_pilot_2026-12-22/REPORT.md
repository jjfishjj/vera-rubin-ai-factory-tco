# NVIDIA Hosted NIM Pilot 第二輪（2026-12-22）

## 結論先看

第二輪確認了輸出上限失效的真正原因：Nemotron 3.5 Lightning 預設先產生 reasoning，推理與可見答案共用 `max_tokens`；只把上限從 48 提到 256，仍讓 24/24 筆都以 `finish_reason=length` 結束，沒有可見摘要。NVIDIA 官方文件建議簡短摘要等不需推理的工作傳入 `chat_template_kwargs.enable_thinking=false`。修正後以 `max_tokens=128` 重跑，24/24 筆都有完整、非空答案，沒有一筆碰到上限。參考 [NVIDIA API Reference](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/apireference) 與 [Nemotron 3.5 Lightning 使用說明](https://docs.nvidia.com/nim/large-language-models/2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning)。

修正版的併發 4 請求吞吐是併發 1 的 **3.33 倍**；中位延遲增加 **6.9%**。不過內容評分顯示仍有事實表述與字數遵循問題：完整度 **42/48**、事實忠實度 **40/48**；將標點也算入 20 字時僅 **11/24** 符合，僅計漢字則 **18/24** 符合。

## 修正版效能

同一組 12 個合成繁體中文摘要題，各以併發 1、併發 4 測試 12 次；溫度 0、`max_tokens=128`、停用 thinking，無重試。時間是用戶端完整往返觀測值，包含網路、服務端排隊與生成時間。

| 條件 | 成功 | 測試牆鐘 | 請求/秒 | 輸出 tokens/秒 | 中位延遲 | P95 延遲 | 用滿上限 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 併發 1 | 12/12 | 14.193 s | 0.846 | 22.899 | 1.076 s | 1.926 s | 0/12 |
| 併發 4 | 12/12 | 4.266 s | 2.813 | 72.426 | 1.150 s | 1.488 s | 0/12 |

兩條件的逐次延遲各只有 12 筆，P95 是小樣本的插值觀察，不能當成服務水準保證。併發 4 的吞吐提升不是 GPU 效能或容量保證。

## 輸出品質檢查

逐筆對照原始情境，完整度與事實忠實度各以 0–2 分評估；2 表示核心變化、效果及限制忠實完整，1 表示有遺漏或輕微措辭偏差，0 表示重大失真或核心缺漏。答案句數 24/24 均為一句；修正版 24/24 皆非空且以 `finish_reason=stop` 結束，回報的 reasoning tokens 合計為 0。

| 條件 | 完整度 | 忠實度 | ≤20 非空白字元（含標點） | ≤20 漢字（不含標點） |
|---|---:|---:|---:|---:|
| 併發 1 | 22/24 | 20/24 | 5/12 | 8/12 |
| 併發 4 | 20/24 | 20/24 | 6/12 | 10/12 |
| 合計 | **42/48** | **40/48** | **11/24** | **18/24** |

最明顯的事實錯誤在兩個併發條件都出現：來源說「晚班人力不變」，輸出卻寫成「人力不足」。此外，「增加一班公車」被概括成「尖峰加班」，「平日人數上升」被加強成「顯著增加」；部分答案也漏了「提前一天」等限定。逐次答案、字數、評分和備註均在 `quality.csv`。

20 字檢查採兩種明確口徑：嚴格口徑把標點也納入非空白字元；另一欄只計漢字。後續若要使用此摘要題，建議在提示明定字數口徑，並保留原文中的否定/不變條件以降低反向誤述。

## 免費端點與量測界線

NVIDIA 官方模型目錄在測試時仍將 [Nemotron 3.5 Lightning](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b) 標示為 **Free Endpoint**。本次只呼叫該 hosted endpoint；24 筆修正版呼叫均成功，未收到 402、額度或付費錯誤，未購買或加值。第一個錯誤設定的嘗試也全部成功回應，但因上限耗盡沒有摘要正文。

Host API 沒有可用的 GPU/IT 功率遙測，因此能耗、瓦數、焦耳、Token/W、J/Token 與能源/TCO 排名均**未量測**。本報告只列用戶端延遲與 Token/請求吞吐，不代表伺服器純推論延遲。

## 資料與公開範圍

- `attempt1_reasoning_default/`：封存第一次 256-token 預設 thinking 嘗試；24/24 筆 `finish_reason=length`，可見正文為空，未混入修正版統計，也未納入本次公開檔案。
- `attempt2_thinking_disabled/`：本次公開的修正版逐次資料、回覆文字、品質評分與結構化 metadata。
- `run_round2.py`：本次公開的重跑器，讀取 repo 內上一輪相同的合成提示；用 `NIM_MAX_TOKENS`、`NIM_ENABLE_THINKING`、`NIM_RUN_SUBDIR` 控制測試設定和輸出子目錄。

本報告與第二輪去識別化資料公開於 [vera-rubin-ai-factory-tco 的第二輪資料夾](https://github.com/jjfishjj/vera-rubin-ai-factory-tco/tree/main/data/hosted_nim_pilot_2026-12-22)，未送入線上儀表板。
